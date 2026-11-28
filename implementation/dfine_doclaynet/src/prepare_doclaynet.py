"""Convert docling-project/DocLayNet-v1.2 (Parquet on the HF Hub) into JPEG + COCO JSON.

[VERIFIED] Parquet columns: image{bytes}, bboxes [[x,y,w,h]] in 1025-px coords, category_id 1..11,
pdf_cells, metadata{coco_width, coco_height, doc_category, original_width, original_height, ...},
pdf (single-page PDF bytes). 72 train / 7 validation / 6 test shards, ~39.8 GB in total.

Output layout:
  <out>/<split>/images/<image_id>.jpg
  <out>/<split>.json                      COCO detection JSON (category ids 1..11)
  <out>/<split>/pdfs/<image_id>.pdf       only with --save-pdf (needed for end-to-end eval)
  <out>/<split>/cells.jsonl               only with --save-pdf: ground-truth text cells per page

Usage:
  python src/prepare_doclaynet.py --out data/doclaynet --splits train validation test \
      --save-pdf-splits validation test --delete-shards
  # smoke test: --max-rows 64 --splits test
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from common import CLASS_NAMES, write_json

REPO = "docling-project/DocLayNet-v1.2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/doclaynet")
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    ap.add_argument("--save-pdf-splits", nargs="*", default=["test"])
    ap.add_argument("--jpeg-quality", type=int, default=95)  # [ASSUMPTION] q95 ~ visually lossless; PNG decode is the CPU bottleneck
    ap.add_argument("--max-rows", type=int, default=0, help="per split, 0 = all")
    ap.add_argument("--shards", default="", help="comma list of shard indices to keep, e.g. 0,2,4 (author's test subset)")
    ap.add_argument("--delete-shards", action="store_true", help="free disk after each shard")
    args = ap.parse_args()

    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    keep_shards = {int(s) for s in args.shards.split(",")} if args.shards else None
    out = Path(args.out)
    for split in args.splits:
        shards = sorted(f for f in files if f.startswith(f"data/{split}-") and f.endswith(".parquet"))
        if keep_shards is not None:
            shards = [s for i, s in enumerate(shards) if i in keep_shards]
        img_dir = out / split / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        save_pdf = split in args.save_pdf_splits
        if save_pdf:
            (out / split / "pdfs").mkdir(parents=True, exist_ok=True)
            cells_f = open(out / split / "cells.jsonl", "w")
        images, anns, n_clipped, ann_id = [], [], 0, 1
        done = False
        for shard in shards:
            local = hf_hub_download(REPO, shard, repo_type="dataset")
            pf = pq.ParquetFile(local)
            cols = ["image", "bboxes", "category_id", "metadata"] + (["pdf", "pdf_cells"] if save_pdf else [])
            for rg in range(pf.num_row_groups):
                for row in pf.read_row_group(rg, columns=cols).to_pylist():
                    m = row["metadata"]
                    iid = int(m["image_id"])
                    # image_id is unique within a split in v1.2 [ASSUMPTION: verify uniqueness below]
                    im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                    W, H = im.size
                    im.save(img_dir / f"{iid}.jpg", quality=args.jpeg_quality)
                    images.append({
                        "id": iid, "file_name": f"{iid}.jpg", "width": W, "height": H,
                        "doc_category": m["doc_category"], "collection": m["collection"],
                        "original_width": m["original_width"], "original_height": m["original_height"],
                        "page_hash": m["page_hash"],
                    })
                    for (x, y, w, h), c in zip(row["bboxes"], row["category_id"]):
                        # [VERIFIED] some boxes exceed the canvas (y=-0.49, x+w=1024.79): clip.
                        x0, y0 = max(0.0, x), max(0.0, y)
                        x1, y1 = min(float(W), x + w), min(float(H), y + h)
                        if (x0, y0, x1, y1) != (x, y, x + w, y + h):
                            n_clipped += 1
                        if x1 - x0 < 1 or y1 - y0 < 1:
                            continue
                        anns.append({"id": ann_id, "image_id": iid, "category_id": int(c),
                                     "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0),
                                     "iscrowd": 0})
                        ann_id += 1
                    if save_pdf:
                        (out / split / "pdfs" / f"{iid}.pdf").write_bytes(row["pdf"])
                        cells = [{"category_id": int(c), "bbox": bb, "cells": cl}
                                 for bb, c, cl in zip(row["bboxes"], row["category_id"], row["pdf_cells"])]
                        cells_f.write(json.dumps({"image_id": iid, "regions": cells}) + "\n")
                    if args.max_rows and len(images) >= args.max_rows:
                        done = True
                        break
                if done:
                    break
            if args.delete_shards:
                os.remove(os.path.realpath(local))
            if done:
                break
        ids = [i["id"] for i in images]
        assert len(ids) == len(set(ids)), f"duplicate image_id in {split}: fix file naming"
        coco = {"images": images, "annotations": anns,
                "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASS_NAMES)]}
        write_json(coco, out / f"{split}.json")
        if save_pdf:
            cells_f.close()
        print(f"{split}: {len(images)} images, {len(anns)} boxes, {n_clipped} clipped")


if __name__ == "__main__":
    main()
