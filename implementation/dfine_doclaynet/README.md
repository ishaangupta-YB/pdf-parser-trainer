# dfine_doclaynet

Train, evaluate and export D-FINE layout detectors on DocLayNet for in-browser PDF parsing. Every non-obvious choice in the code carries a citation tag (§paper, [FROM_OFFICIAL_CODE], [FROM_VIDEO], [VERIFIED], [UNSPECIFIED]); see `REPRODUCTION_NOTES.md`.

## Files

| File | Purpose |
|---|---|
| `src/prepare_doclaynet.py` | DocLayNet-v1.2 Parquet (HF Hub) → JPEG + COCO JSON; optionally keeps single-page PDFs + text cells for end-to-end eval |
| `src/dataset.py` | dataset, document-safe augmentations, multi-scale collate |
| `src/sampler.py` | author's 3× rare-page sampler and LVIS repeat-factor sampler |
| `src/train.py` | training loop (HF `DFineForObjectDetection`, EMA, bf16, flat-cosine LR, aug stop) |
| `src/evaluate.py` | pycocotools mAP for PyTorch or ONNX models; per class and per document category |
| `src/export_onnx.py` | ONNX fp32/fp16 export + fidelity check against PyTorch |
| `configs/repro_author.yaml` | reproduce the video's v2 run |
| `configs/improved_n.yaml` | improved D-FINE-N recipe (Phase 3) |

## Quick start

```bash
pip install -r requirements.txt
cd src
# 1. data (full: ~40 GB download; add --max-rows 64 for a smoke test)
python prepare_doclaynet.py --out ../data/doclaynet --splits train validation test --save-pdf-splits validation test --delete-shards
# 2. score the author's released model
python evaluate.py --weights avbiswas/dfine-nano-doclaynet --coco ../data/doclaynet/test.json --images ../data/doclaynet/test/images
# 3. reproduce, then improve
python train.py --config ../configs/repro_author.yaml
python train.py --config ../configs/improved_n.yaml
# 4. export for the browser and check fidelity + mAP
python export_onnx.py --weights ../runs/improved_n/best --out ../export --check-images ../data/doclaynet/test/images
python evaluate.py --onnx ../export/layout_fp16.onnx --coco ../data/doclaynet/test.json --images ../data/doclaynet/test/images
```

Config overrides use `key.sub=value`, e.g. `python train.py --config ../configs/improved_n.yaml train.epochs=24 train.sampler.t=0.1`.

## Status

All scripts were smoke-tested on CPU (torch 2.15, transformers 5.24.1) with real DocLayNet test pages: data prep, a 2-epoch training run with RFS sampling, EMA eval and checkpointing, ONNX export with fidelity check, and ONNX evaluation. No full GPU training has been run yet (Phase 2 of `docs/03_implementation_plan.md`).
