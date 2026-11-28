# 05. Benchmarks on one protocol, and the numbers to beat

All numbers in §1 were produced in this repo's sandbox on 2026-11-28 with **one evaluator** (`implementation/dfine_doclaynet/src/evaluate.py` / `eval_yolo.py`, pycocotools, maxDets 100, score threshold 0.001, 1024-px stretched input, DocLayNet-v1.2). Raw JSON results live in `implementation/dfine_doclaynet/data/` (not committed); the tables are copied here.

## 1. Re-scored baselines

### 1a. Full official test split (4,999 pages, 66,531 boxes)

| Model | Params | Post-proc | mAP50-95 | mAP50 | mAP75 | AP S / M / L |
|---|---|---|---|---|---|---|
| avbiswas D-FINE-N (video v2) | 3.73M | top-k | **0.6596** | 0.8392 | 0.7251 | 0.412 / 0.548 / 0.668 |
| hantian YOLO11s (the video's "public YOLO") | 9.43M | Ultralytics NMS, conf 0.001 | _running_ | | | |
| avbiswas YOLO11n | 2.61M | Ultralytics NMS, conf 0.001 | _queued_ | | | |
| hantian YOLO26n | 2.51M | NMS-free head | _queued_ | | | |

### 1b. The model card's 2,500-page subset (test shards 0, 2, 4)

| Model | Post-proc | mAP50-95 | mAP50 | Card says |
|---|---|---|---|---|
| avbiswas D-FINE-N | top-k (official D-FINE) | **0.6512** | 0.8247 | 0.652 / 0.828 → reproduced within 0.001 |
| avbiswas D-FINE-N | max (one class per query, as in the author's demo) | 0.6333 | 0.7992 | — |

Post-processing alone moves the score by 1.8 points; always state it.

### 1c. Per class, D-FINE-N, full test split

| Caption | Footnote | Formula | List-item | Page-footer | Page-header | Picture | Section-header | Table | Text | Title |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.603 | 0.556 | 0.577 | 0.711 | 0.614 | 0.647 | 0.660 | 0.631 | 0.742 | 0.795 | 0.719 |

### 1d. Per document category, D-FINE-N, full test split

| financial_reports | government_tenders | laws_and_regulations | manuals | patents | scientific_articles |
|---|---|---|---|---|---|
| **0.479** | 0.556 | 0.526 | 0.584 | 0.718 | **0.795** |

The model is strong on scientific papers and weak on financial reports, tenders and legal documents. DocLayNet's human agreement is also lowest on financial (71 to 74) and tenders, so part of this is label ambiguity, but the gap to scientific (0.80) is the clearest target for data work (Phase 5).

## 2. Published reference points (not re-scored here)

| System | Params | mAP50-95 | Protocol | Source |
|---|---|---|---|---|
| hantian YOLO11n / 11s / 26n / 26s | 2.6M / 9.4M / 2.5M / ~10M | 0.735 / 0.767 / 0.774 / 0.803 | full test split, Ultralytics validator (box counts match test, see `01_verified_model_facts.md` §8) | ppaanngggg/yolo-doclaynet README |
| avbiswas YOLO11n | 2.6M | 0.760 | 2,500-page subset, Ultralytics validator | HF card |
| Mask R-CNN R50 / R101, Faster R-CNN R101, YOLOv5x6 | large | 72.4 / 73.5 / 73.4 / 76.8 | full test, COCO API, 1025 px | DocLayNet paper |
| DocLayout-YOLO (DocSynth-300K pretrain) | ~20M | 79.7 | test, 1120 px | arXiv 2410.12628 |
| Docling heron (RT-DETRv2) | 42.9M | 0.699 raw | 17-class head, 640 px | arXiv 2509.11720 |
| RoDLA / HybriDLA / DLAFormer | 300M+ | 80.5 / 83.5 / 83.8 | test | papers |
| Human inter-annotator agreement | — | 82 to 83 | triple-annotated pages | DocLayNet paper |

## 3. Targets for this project (full test split, our evaluator, top-k)

| Milestone | Model | Target | Why it matters |
|---|---|---|---|
| Phase 2 | D-FINE-N, video recipe | 0.66 ± 0.01 | our trainer reproduces the author |
| Phase 3 | D-FINE-N, improved recipe | **≥ 0.74** | matches public 9.4M YOLO11s-class accuracy at 3.7M params, Apache-2.0 |
| Phase 3 stretch | D-FINE-N | ≥ 0.76 | beats the author's YOLO11n |
| Phase 4 | D-FINE-S (stride 8) | **≥ 0.77** | above the DocLayNet paper's YOLOv5x6 (76.8) in ~21 MB fp16 |
| Phase 5 | best ≤ 25 MB model + data work | ≥ 0.79 to 0.80 | DocLayout-YOLO territory without AGPL or NC data |

Browser constraints for every milestone: fp16 ONNX drop ≤ 0.005 mAP, WebGPU detection < 50 ms/page for N.

## 4. End-to-end targets (Phases 7 to 9)

| Benchmark | First target | Stretch | Reference points |
|---|---|---|---|
| DocLayNet-e2e (our evaluator over the bundled test PDFs) | dropped-text rate ≈ 0 on digital pages | reading-order Kendall tau ≥ 0.95 | none published; we define it |
| olmOCR-bench | > 61 (beats OCRia-nano-1's 60.9, vendor-run) | ≥ 76 (Marker 1.10.1 on AllenAI's board) | top systems 86 to 88 (VLMs) |
| OmniDocBench v1.6 (if usable) | report honestly | > 86.5 (MinerU pipeline) | VLM SOTA ~97 |
