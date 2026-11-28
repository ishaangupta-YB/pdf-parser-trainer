"""Fine-tune D-FINE on DocLayNet (HF transformers implementation of arXiv 2410.13842).

  python src/train.py --config configs/repro_author.yaml          # reproduce the video's v2 run
  python src/train.py --config configs/improved_n.yaml            # our improved recipe
  python src/train.py --config configs/improved_n.yaml train.epochs=2 data.limit_train=64   # overrides

What the model computes (all inside DFineForObjectDetection, we only feed labels):
  §3   RT-DETR-style hybrid encoder (AIFI on stride-32 map + CCFF fusion) and a 3-layer decoder
       with multi-scale deformable cross-attention over strides 16/32 [VERIFIED config].
  §4.1 FDR: boxes are 4 edge distributions (max_num_bins=32) refined layer by layer.
  §4.2 GO-LSD: last layer's distributions distil into earlier layers (DDF loss).
  §5   Loss = 1*VFL + 5*L1 + 2*GIoU + 0.15*FGL + 1.5*DDF, Hungarian matching with costs class 2 /
       bbox 5 / giou 2, plus contrastive denoising queries (num_denoising=100) and auxiliary losses.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from common import ID2LABEL, LABEL2ID, cosine_flat_lr, load_config
from dataset import Collate, DocLayNetDetection
from evaluate import evaluate_model, print_report
from sampler import AuthorRepeatSampler, RepeatFactorSampler, describe


class ModelEMA:
    """[FROM_OFFICIAL_CODE] D-FINE ModelEMA: decay_t = decay * (1 - exp(-updates / warmups))."""

    def __init__(self, model, decay=0.9999, warmups=1000):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.warmups, self.updates = decay, warmups, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.warmups))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def param_groups(model, lr, backbone_lr_mult, wd):
    """[FROM_OFFICIAL_CODE] D-FINE optimizer groups: backbone at a lower LR; no weight decay on
    norm / bn / bias parameters of encoder and decoder."""
    groups = {"bb": [], "bb_nowd": [], "rest": [], "rest_nowd": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        nowd = p.ndim <= 1 or "norm" in n or ".bn" in n or n.endswith(".bias")
        key = ("bb" if ".backbone." in n or n.startswith("model.backbone") else "rest") + ("_nowd" if nowd else "")
        groups[key].append(p)
    blr = lr * backbone_lr_mult
    return [
        {"params": groups["bb"], "lr": blr, "weight_decay": wd, "base_lr": blr},
        {"params": groups["bb_nowd"], "lr": blr, "weight_decay": 0.0, "base_lr": blr},
        {"params": groups["rest"], "lr": lr, "weight_decay": wd, "base_lr": lr},
        {"params": groups["rest_nowd"], "lr": lr, "weight_decay": 0.0, "base_lr": lr},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    D, M, TR, A = cfg["data"], cfg["model"], cfg["train"], cfg.get("aug", {})
    out = Path(TR["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    torch.manual_seed(TR.get("seed", 0))
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    # ---- data
    ds = DocLayNetDetection(D["train_json"], D["train_images"], M["imgsz"], train=True, aug=A)
    if D.get("limit_train"):
        ds.images = ds.images[: D["limit_train"]]
    cpi = ds.classes_per_image()
    samp_cfg = TR.get("sampler", {"type": "none"})
    if samp_cfg["type"] == "author":
        sampler = AuthorRepeatSampler(cpi, samp_cfg.get("rare", ["Footnote", "Formula", "Title"]), samp_cfg.get("repeat", 3))
    elif samp_cfg["type"] == "rfs":
        sampler = RepeatFactorSampler(cpi, t=samp_cfg.get("t", 0.2))
        print("RFS class factors:", sampler.class_factors)
    else:
        sampler = None
    if sampler is not None:
        print(describe(sampler, cpi))
    ms = TR.get("multiscale")  # e.g. [768, 832, 896, 960, 1024, 1088, 1152, 1216, 1280]
    collate = Collate(ms)
    dl = DataLoader(ds, batch_size=TR["batch"], sampler=sampler, shuffle=sampler is None,
                    num_workers=TR.get("workers", 8), pin_memory=dev == "cuda", drop_last=True,
                    collate_fn=collate, persistent_workers=TR.get("workers", 8) > 0)

    # ---- model
    from transformers import DFineForObjectDetection
    model = DFineForObjectDetection.from_pretrained(
        M["init"], id2label=ID2LABEL, label2id=LABEL2ID, ignore_mismatched_sizes=True,
        # [FROM_OFFICIAL_CODE] original D-FINE-N trains backbone BN (freeze_norm False); HF default
        # config sets freeze_backbone_batch_norms=True. Exposed as a knob, default = official.
        freeze_backbone_batch_norms=M.get("freeze_backbone_batch_norms", False),
    ).to(dev)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.3f}M on {dev}")
    ema = ModelEMA(model, TR.get("ema_decay", 0.9999), TR.get("ema_warmups", 1000)) if TR.get("ema", True) else None
    opt = torch.optim.AdamW(param_groups(model, TR["lr"], TR.get("backbone_lr_mult", 0.5), TR.get("weight_decay", 1e-4)),
                            betas=(0.9, 0.999))
    steps_per_epoch = len(dl) // TR.get("accum", 1)
    total = TR["epochs"] * steps_per_epoch
    warmup = TR.get("warmup_steps", min(2000, total // 10))
    # [FROM_OFFICIAL_CODE issue #361] fp16 autocast corrupts FGL/DDF losses -> use bf16 on CUDA.
    amp_dtype = torch.bfloat16 if dev == "cuda" and TR.get("amp", True) else None
    if TR.get("compile"):
        model = torch.compile(model)

    stop_aug_epoch = TR.get("stop_aug_epoch", TR["epochs"])  # [FROM_OFFICIAL_CODE] e.g. 148/160 for N
    best, step, log = -1.0, 0, open(out / "log.jsonl", "a")
    for epoch in range(TR["epochs"]):
        if epoch == stop_aug_epoch:
            ds.set_aug(False)
            collate.enabled = False
            print(f"epoch {epoch}: augmentation and multi-scale disabled (final clean epochs)")
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        t0, seen = time.time(), 0
        for it, (x, targets) in enumerate(dl):
            x = x.to(dev, non_blocking=True)
            labels = [{"class_labels": t["class_labels"].to(dev), "boxes": t["boxes"].to(dev)} for t in targets]
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                o = model(pixel_values=x, labels=labels)
            loss = o.loss / TR.get("accum", 1)
            if not torch.isfinite(loss):
                print(f"non-finite loss at step {step}, skipping batch")
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            seen += x.shape[0]
            if (it + 1) % TR.get("accum", 1):
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), TR.get("clip", 0.1))  # [FROM_OFFICIAL_CODE] 0.1
            mult = cosine_flat_lr(step, total, warmup, TR.get("flat_frac", 0.5), TR.get("min_lr_ratio", 0.05))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * mult
            opt.step()
            opt.zero_grad(set_to_none=True)
            if ema:
                ema.update(model)
            step += 1
            if step % TR.get("log_every", 50) == 0:
                # final-layer terms are un-suffixed; FGL/DDF and aux/dn/enc terms carry suffixes -> sum by family
                ld = {}
                for k, v in o.loss_dict.items():
                    fam = next((f for f in ("loss_vfl", "loss_bbox", "loss_giou", "loss_fgl", "loss_ddf") if k.startswith(f)), None)
                    if fam:
                        ld[fam + "_sum"] = round(ld.get(fam + "_sum", 0.0) + float(v.detach()), 4)
                rec = {"epoch": epoch, "step": step, "loss": round(float(o.loss), 4), **ld,
                       "lr": opt.param_groups[2]["lr"], "img_s": round(seen / (time.time() - t0), 1)}
                print(rec)
                log.write(json.dumps(rec) + "\n")
                log.flush()
        # ---- eval (EMA weights, val split)
        if (epoch + 1) % TR.get("eval_every", 1) == 0 or epoch + 1 == TR["epochs"]:
            em = (ema.module if ema else model).eval()

            @torch.no_grad()
            def fn(xb):
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    r = em(pixel_values=xb.to(dev))
                return r.logits, r.pred_boxes
            r = evaluate_model(fn, D["val_json"], D["val_images"], M["imgsz"], batch=TR.get("eval_batch", 16),
                               limit=D.get("limit_val", 0))
            print_report(r, f"val epoch {epoch}")
            log.write(json.dumps({"epoch": epoch, "val": r}) + "\n")
            log.flush()
            em.save_pretrained(out / "last")
            if r["mAP50_95"] > best:
                best = r["mAP50_95"]
                em.save_pretrained(out / "best")
                print(f"new best val mAP50-95 {best:.4f}")
    print(f"done. best val mAP50-95 {best:.4f}; weights in {out / 'best'}")


if __name__ == "__main__":
    main()
