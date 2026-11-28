"""Score Ultralytics YOLO DocLayNet models with the SAME pycocotools scorer used for D-FINE.

Why: the video compared a pycocotools number (D-FINE) with Ultralytics-validator numbers (YOLO), and the
public hantian/yolo-doclaynet table may be validation numbers labelled "test". One scorer settles it.
Ultralytics is AGPL-3.0; using it locally for evaluation is fine, shipping its weights in a closed app is not.

  pip install ultralytics
  python src/eval_yolo.py --hf hantian/yolo-doclaynet --file yolov11s-doclaynet.pt \
      --coco ../data/doclaynet_t024/test.json --images ../data/doclaynet_t024/test/images --imgsz 1024

Class mapping: we read model.names and map by NAME to DocLayNet category ids 1..11, so a different class
order inside a checkpoint cannot silently corrupt the score.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download
from pycocotools.coco import COCO

from common import CLASS_NAMES
from evaluate import _coco_eval, per_class_ap, print_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.001)  # near-zero threshold for mAP
    ap.add_argument("--max-dets", type=int, default=100)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(hf_hub_download(a.hf, a.file))
    norm = lambda s: s.lower().replace("_", "-").replace(" ", "-")
    name2cat = {norm(n): i + 1 for i, n in enumerate(CLASS_NAMES)}
    cls2cat = {int(k): name2cat[norm(v)] for k, v in model.names.items()}
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(a.coco)
    imgs = gt.dataset["images"]
    dets = []
    for i in range(0, len(imgs), 16):
        chunk = imgs[i:i + 16]
        res = model.predict([str(Path(a.images) / im["file_name"]) for im in chunk], imgsz=a.imgsz, conf=a.conf,
                            max_det=a.max_dets, device=a.device, verbose=False)
        for im, r in zip(chunk, res):
            for (x0, y0, x1, y1), s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                dets.append({"image_id": im["id"], "category_id": cls2cat[int(c)],
                             "bbox": [x0, y0, x1 - x0, y1 - y0], "score": float(s)})
    ids = [im["id"] for im in imgs]
    ev = _coco_eval(gt, dets, ids, a.max_dets)
    r = {"mAP50_95": float(ev.stats[0]), "mAP50": float(ev.stats[1]), "mAP75": float(ev.stats[2]),
         "AP_small": float(ev.stats[3]), "AP_medium": float(ev.stats[4]), "AP_large": float(ev.stats[5]),
         "per_class": per_class_ap(ev), "num_images": len(imgs), "mode": f"yolo conf={a.conf}", "max_dets": a.max_dets}
    by_cat = defaultdict(list)
    for im in imgs:
        by_cat[im.get("doc_category", "unknown")].append(im["id"])
    r["per_doc_category"] = {}
    for cat, cids in sorted(by_cat.items()):
        s = set(cids)
        e = _coco_eval(gt, [d for d in dets if d["image_id"] in s], cids, a.max_dets)
        r["per_doc_category"][cat] = float(e.stats[0]) if e else float("nan")
    print_report(r, f"{a.hf}/{a.file}")
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
