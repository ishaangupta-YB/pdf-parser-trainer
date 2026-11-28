"""COCO mAP evaluation (pycocotools) for PyTorch or ONNX models, overall + per class + per doc category.

One evaluator for everything. The video compared a pycocotools val number (D-FINE 0.70) with
Ultralytics-validator test numbers (YOLO 0.74 / 0.76), which is not apples to apples.

  python src/evaluate.py --weights runs/exp/best --coco data/doclaynet/test.json \
      --images data/doclaynet/test/images --imgsz 1024
  python src/evaluate.py --onnx export/layout_fp16.onnx --coco ... --images ...
  python src/evaluate.py --weights avbiswas/dfine-nano-doclaynet ...   # author's released model
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

from common import CLASS_NAMES, pil_to_tensor_stretch, postprocess


def _coco_eval(gt: COCO, dets: list, img_ids=None, max_dets=100):
    if not dets:
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        if img_ids is not None:
            ev.params.imgIds = img_ids
        # [ASSUMPTION] COCO default maxDets [1,10,100]. DocLayNet pages rarely exceed 100 regions;
        # we also report 300 so dense pages are not truncated. Paper numbers use the COCO API defaults.
        ev.params.maxDets = [1, 10, max_dets]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev


def per_class_ap(ev: COCOeval) -> dict:
    # precision: [T(iou), R(recall), K(class), A(area), M(maxdets)]
    p = ev.eval["precision"]
    out = {}
    for k, cid in enumerate(ev.params.catIds):
        pk = p[:, :, k, 0, -1]
        pk = pk[pk > -1]
        name = CLASS_NAMES[cid - 1]
        out[name] = float(pk.mean()) if pk.size else float("nan")
    return out


def evaluate_model(predict_fn, coco_json: str, image_dir: str, imgsz: int, batch: int = 8,
                   mode: str = "topk", max_dets: int = 100, limit: int = 0) -> dict:
    """predict_fn(images: FloatTensor[B,3,S,S]) -> (logits[B,Q,C], boxes[B,Q,4]) as torch tensors."""
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(coco_json)
    imgs = gt.dataset["images"][: limit or None]
    dets = []
    for i in tqdm(range(0, len(imgs), batch), desc="eval", leave=False):
        chunk = imgs[i:i + batch]
        x = torch.stack([pil_to_tensor_stretch(Image.open(Path(image_dir) / im["file_name"]), imgsz) for im in chunk])
        logits, boxes = predict_fn(x)
        res = postprocess(logits.float().cpu(), boxes.float().cpu(), [(im["width"], im["height"]) for im in chunk],
                          num_top=max_dets if mode == "topk" else 300, mode=mode)
        for im, r in zip(chunk, res):
            for s, l, b in zip(r["scores"].tolist(), r["labels"].tolist(), r["boxes"].tolist()):
                if s < 0.001:  # [ASSUMPTION] drop near-zero scores; does not change mAP materially
                    continue
                dets.append({"image_id": im["id"], "category_id": int(l) + 1,
                             "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": float(s)})
    img_ids = [im["id"] for im in imgs]
    ev = _coco_eval(gt, dets, img_ids, max_dets)
    if ev is None:
        return {"mAP50_95": 0.0, "mAP50": 0.0}
    result = {"mAP50_95": float(ev.stats[0]), "mAP50": float(ev.stats[1]), "mAP75": float(ev.stats[2]),
              "AP_small": float(ev.stats[3]), "AP_medium": float(ev.stats[4]), "AP_large": float(ev.stats[5]),
              "per_class": per_class_ap(ev), "num_images": len(imgs), "mode": mode, "max_dets": max_dets}
    # per document category (financial_reports, manuals, scientific_articles, laws_and_regulations, patents, government_tenders)
    by_cat = defaultdict(list)
    for im in imgs:
        by_cat[im.get("doc_category", "unknown")].append(im["id"])
    result["per_doc_category"] = {}
    for cat, ids in sorted(by_cat.items()):
        e = _coco_eval(gt, [d for d in dets if d["image_id"] in set(ids)], ids, max_dets)
        result["per_doc_category"][cat] = float(e.stats[0]) if e else float("nan")
    return result


def torch_predictor(weights: str, device: str):
    from transformers import DFineForObjectDetection
    model = DFineForObjectDetection.from_pretrained(weights).eval().to(device)

    @torch.no_grad()
    def fn(x):
        o = model(pixel_values=x.to(device))
        return o.logits, o.pred_boxes
    return fn


def onnx_predictor(path: str, providers=("CPUExecutionProvider",)):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=list(providers))
    name = sess.get_inputs()[0].name
    static_b = sess.get_inputs()[0].shape[0]

    def fn(x):
        outs_l, outs_b = [], []
        xs = [x[i:i + 1] for i in range(len(x))] if static_b == 1 else [x]
        for xi in xs:
            lo, bo = sess.run(None, {name: xi.numpy().astype(np.float32)})
            outs_l.append(torch.from_numpy(lo))
            outs_b.append(torch.from_numpy(bo))
        return torch.cat(outs_l), torch.cat(outs_b)
    return fn


def print_report(r: dict, title: str = ""):
    print(f"\n== {title} ({r['num_images']} images, mode={r['mode']}, maxDets={r['max_dets']})")
    print(f"mAP50-95 {r['mAP50_95']:.4f} | mAP50 {r['mAP50']:.4f} | mAP75 {r['mAP75']:.4f} | "
          f"S {r['AP_small']:.3f} M {r['AP_medium']:.3f} L {r['AP_large']:.3f}")
    print("per class:   " + "  ".join(f"{k} {v:.3f}" for k, v in r["per_class"].items()))
    print("per doc cat: " + "  ".join(f"{k} {v:.3f}" for k, v in r["per_doc_category"].items()))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--weights")
    g.add_argument("--onnx")
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--mode", choices=["topk", "max"], default="topk")
    ap.add_argument("--max-dets", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    fn = torch_predictor(a.weights, a.device) if a.weights else onnx_predictor(a.onnx)
    r = evaluate_model(fn, a.coco, a.images, a.imgsz, a.batch, a.mode, a.max_dets, a.limit)
    print_report(r, a.weights or a.onnx)
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
