"""Shared constants and helpers.

Citation tags (paper2code convention):
  §X.Y               D-FINE paper (arXiv 2410.13842) section
  [DOCLAYNET §X]     DocLayNet paper (arXiv 2206.01062)
  [FROM_OFFICIAL_CODE]  Peterande/D-FINE or HF transformers implementation
  [FROM_VIDEO]       Avishek Biswas video / HF model card avbiswas/dfine-nano-doclaynet
  [VERIFIED]         checked by running code in this repo (docs/01_verified_model_facts.md)
  [UNSPECIFIED] / [ASSUMPTION]  our choice, alternatives listed
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml

# [DOCLAYNET §3] 11 classes; [VERIFIED] DocLayNet-v1.2 category_id 1..11 in this alphabetical order.
CLASS_NAMES = [
    "Caption", "Footnote", "Formula", "List-item", "Page-footer", "Page-header",
    "Picture", "Section-header", "Table", "Text", "Title",
]
# Model label = COCO category_id - 1. We keep 1..11 in the COCO JSON (as the official files do)
# so pycocotools never sees a category id of 0.
ID2LABEL = dict(enumerate(CLASS_NAMES))
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    base = cfg.pop("_base_", None)
    if base:
        parent = load_config(Path(path).parent / base)
        cfg = _deep_merge(parent, cfg)
    for ov in overrides or []:  # e.g. train.epochs=2
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def pil_to_tensor_stretch(img, size: int) -> torch.Tensor:
    """Preprocessing used at train-eval-export time.

    [VERIFIED] DocLayNet PNGs are pages *stretched* to 1025x1025 (not letterboxed), so a plain
    resize to (size, size) matches the training distribution. [FROM_VIDEO] author does the same:
    resize((1024,1024)), /255, no mean/std normalisation. [FROM_OFFICIAL_CODE] HF
    RTDetrImageProcessor for dfine-nano-coco: do_rescale=1/255, do_normalize=False.
    """
    arr = np.asarray(img.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


@torch.no_grad()
def postprocess(logits: torch.Tensor, boxes: torch.Tensor, sizes_wh: list[tuple[int, int]],
                num_top: int = 300, mode: str = "topk") -> list[dict]:
    """Turn raw (B, Q, C) logits + (B, Q, 4) cxcywh boxes into per-image detections.

    mode="topk"  [FROM_OFFICIAL_CODE] D-FINE PostProcessor (use_focal_loss): sigmoid, then
                 top-k over the flattened Q*C scores, so one query may yield several classes.
                 This is what COCO mAP numbers in the paper use. Gives higher mAP than "max".
    mode="max"   [FROM_VIDEO] author's usage snippet: sigmoid().max(-1), one class per query.
                 Use for the Markdown pipeline where each region must have one label.
    """
    prob = logits.sigmoid()
    B, Q, C = prob.shape
    cx, cy, w, h = boxes.unbind(-1)
    xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
    out = []
    for b in range(B):
        W, H = sizes_wh[b]
        scale = torch.tensor([W, H, W, H], dtype=xyxy.dtype, device=xyxy.device)
        if mode == "topk":
            scores, idx = prob[b].flatten().topk(min(num_top, Q * C))
            labels = idx % C
            qidx = idx // C
        else:
            scores, labels = prob[b].max(-1)
            qidx = torch.arange(Q, device=prob.device)
        bx = (xyxy[b, qidx] * scale).clamp(min=0)
        bx[:, 0::2] = bx[:, 0::2].clamp(max=W)
        bx[:, 1::2] = bx[:, 1::2].clamp(max=H)
        out.append({"scores": scores, "labels": labels, "boxes": bx})
    return out


def write_json(obj, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))


def cosine_flat_lr(step: int, total: int, warmup: int, flat_frac: float, min_ratio: float) -> float:
    """LR multiplier: linear warm-up -> flat -> cosine decay.

    [FROM_OFFICIAL_CODE] D-FINE uses linear warm-up + constant LR (MultiStepLR with no decay in most
    configs); DEIM introduced "flat-cosine". [ASSUMPTION] we default to flat 50% then cosine to
    min_ratio; set flat_frac=1.0 to reproduce constant-LR D-FINE behaviour.
    """
    if step < warmup:
        return (step + 1) / max(1, warmup)
    flat_end = warmup + flat_frac * (total - warmup)
    if step < flat_end:
        return 1.0
    t = (step - flat_end) / max(1, total - flat_end)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
