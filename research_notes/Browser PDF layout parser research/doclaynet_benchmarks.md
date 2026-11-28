# DocLayNet and Document Layout Detection Benchmarks (focus: small models)

Research date: 2026-11-28. Every number below comes from the source linked next to it. Anything I could not verify, or that I inferred, is marked as such.

## Q1. The creator's video, released models, and the "public YOLO baseline"

### Takeaway
The creator is Avishek Biswas ("Neural Breakdown with AVB"). His Hugging Face account has **avbiswas/dfine-nano-doclaynet** (D-FINE nano, ~3.75M params, Apache-2.0) and **avbiswas/yolo11n-doclaynet** (YOLO11n, ~2.6M params, AGPL-3.0). His "public YOLO (DocLayNet)" baseline is **hantian/yolo-doclaynet, YOLO11s (9.4M params)**, which scores 0.744 mAP50-95 on his 2,500-page test subset. hantian's own README reports 0.767 for the same model, and those numbers almost certainly come from the validation split (see Inferences). The video's ~0.70 for D-FINE is a validation number. On the test subset the D-FINE model card reports **0.652**.

### Cited Findings
- **avbiswas/dfine-nano-doclaynet**
  - 11 classes, ~3.75M params, fine-tuned from `ustc-community/dfine-nano-coco` on the full train split of `docling-project/DocLayNet-v1.2`. — [HF model card](https://huggingface.co/avbiswas/dfine-nano-doclaynet)
  - Training: pages containing Footnote, Formula or Title repeated 3x; 12 epochs at 1024x1024 on one A100. — [HF model card](https://huggingface.co/avbiswas/dfine-nano-doclaynet)
  - Preprocessing: render PDF at ~144 DPI, resize to 1024x1024, divide by 255, no mean/std normalisation. — [HF model card](https://huggingface.co/avbiswas/dfine-nano-doclaynet)
  - Inference: 300 queries, no NMS, example keeps scores ≥0.5. — [HF model card](https://huggingface.co/avbiswas/dfine-nano-doclaynet)
  - Browser: `onnx/layout_fp16.onnx` (8 MB) runs in onnxruntime-web on WebGPU at ~40 ms/page. — [HF model card](https://huggingface.co/avbiswas/dfine-nano-doclaynet)
  - Files: `model.safetensors` 15.1 MB; repo total 23.3 MB. — [HF files tab](https://huggingface.co/avbiswas/dfine-nano-doclaynet/tree/main)
  - Licence: Apache-2.0. — [HF model card](https://huggingface.co/avbiswas/dfine-nano-doclaynet)
  - Evaluation: mAP50-95 on a **2,500-page DocLayNet v1.2 test subset (shards 0, 2 and 4 of the official test split) at 1024 px**. D-FINE nano scores **0.652** (mAP50 0.828) vs hantian YOLO11s at 0.744 (mAP50 0.906). The card warns that the YOLO numbers came from Ultralytics' validator, a different script, so the comparison is only approximate. — [HF model card](https://huggingface.co/avbiswas/dfine-nano-doclaynet)
  - Per-class mAP50-95, D-FINE-n vs YOLO11s: Caption 0.614/0.793, Footnote 0.454/0.620, Formula 0.597/0.714, List-item 0.706/0.816, Page-footer 0.666/0.569, Page-header 0.704/0.698, Picture 0.657/0.787, Section-header 0.620/0.711, Table 0.671/0.819, Text 0.793/0.852, Title 0.686/0.803. — [HF model card](https://huggingface.co/avbiswas/dfine-nano-doclaynet)
- **avbiswas/yolo11n-doclaynet**
  - Base: Ultralytics YOLO11n from COCO-pretrained `yolo11n.pt`, ~2.6M params. Trained on all 69,375 train pages of DocLayNet-v1.2. — [HF model card](https://huggingface.co/avbiswas/yolo11n-doclaynet)
  - Training config: imgsz 1024, batch 64, 22 epochs (best validation epoch kept), cosine LR, one A100, ~3 h. — [HF model card](https://huggingface.co/avbiswas/yolo11n-doclaynet)
  - Oversampling: pages with Title, Footnote or Formula repeated 3x, giving 88,463 entries per epoch. — [HF model card](https://huggingface.co/avbiswas/yolo11n-doclaynet)
  - Augmentation: no flips or rotation, light colour jitter, mosaic on, scale ±25%. — [HF model card](https://huggingface.co/avbiswas/yolo11n-doclaynet)
  - Evaluation: same 2,500 test pages (shards 0, 2, 4), mAP50-95 at 1024 px with Ultralytics' validator. Both models were scored by the same script. Result: **0.760** (mAP50 0.903) vs hantian YOLO11s **0.744** (mAP50 0.906). — [HF model card](https://huggingface.co/avbiswas/yolo11n-doclaynet)
  - Per-class mAP50-95, yolo11n vs hantian YOLO11s: Caption 0.785/0.793, Footnote 0.642/0.620, Formula 0.746/0.714, List-item 0.819/0.816, Page-footer 0.699/0.569, Page-header 0.761/0.698, Picture 0.758/0.787, Section-header 0.708/0.711, Table 0.789/0.819, Text 0.851/0.852, Title 0.802/0.803. — [HF model card](https://huggingface.co/avbiswas/yolo11n-doclaynet)
  - ONNX exports on the same pages: fp32 0.7545, fp16 0.7534, int8 0.7476. The card blames the 0.760 → 0.7545 drop on fixed square padding in ONNX evaluation, not on the export itself. — [HF model card](https://huggingface.co/avbiswas/yolo11n-doclaynet)
  - Licence: AGPL-3.0, because the model is an Ultralytics fine-tune. — [HF model card](https://huggingface.co/avbiswas/yolo11n-doclaynet)
- **Baseline identity:** hantian/yolo-doclaynet (AGPL-3.0, 11 DocLayNet labels, trained from `docling-project/DocLayNet`). — [HF card](https://huggingface.co/hantian/yolo-doclaynet)
  - hantian's README lists YOLO11s at **9.4M params, 0.767 mAP50-95**. YOLOv12s is 9.3M / 0.782, YOLOv8s is 11.2M / 0.752, and YOLO26s is 9.5M / 0.803. — [GitHub ppaanngggg/yolo-doclaynet](https://github.com/ppaanngggg/yolo-doclaynet)
  - The 9.4M figure in the narration matches YOLO11s exactly. The 9.8M on screen matches no hantian variant. Both avbiswas cards say the baseline is YOLO11s (~9.4M).
- **Video:** No web search found the YouTube video itself, by channel name or by topic. The model cards do not link to a GitHub repo or to YouTube. — [dfine card](https://huggingface.co/avbiswas/dfine-nano-doclaynet); [yolo11n card](https://huggingface.co/avbiswas/yolo11n-doclaynet)

### Inferences
- **[CORRECTED 2026-11-28 by repo verification: this inference is WRONG. The Test % and Val % columns of the class table below are swapped; the official v1.2 test split has 4,999 pages and 66,531 boxes, so hantian's 66,454 boxes match TEST. See docs/01_verified_model_facts.md §8.]** Original note: hantian's README numbers are almost certainly validation-split numbers, even though its plot caption says "test".** Its per-class tables list 66,454 boxes in total. The DocLayNet paper gives 66,531 instances for Val and 99,816 for Test. The per-class counts line up with Val too:
  - Title: hantian 334; Val would be 0.50% × 66,531 ≈ 333.
  - Text: hantian 29,917; Val would be 45.00% × 66,531 ≈ 29,939; Test would be ≈ 49,189.

  This explains why YOLO11s scores 0.767 in hantian's README but 0.744 on avbiswas's test subset. Sources: [hantian README](https://github.com/ppaanngggg/yolo-doclaynet), [DocLayNet paper Table 1](https://arxiv.org/pdf/2206.01062).
- The video compares D-FINE's ~0.70 validation mAP against test-set baselines, so the comparison mixes splits. The test-subset figure is 0.652. Val tends to score higher than test on DocLayNet; hantian's 0.767 val vs 0.744 test for the same model is one example.
- The 2,500-page "test subset" is about half of the 4,999-page official test split. Numbers on it are not exactly comparable to full-test-set numbers from papers.

### Gaps
- I could not locate the YouTube video page, its exact title or date, or any companion GitHub repo.
- The ONNX file sizes in the yolo11n repo are not listed in the card.
- hantian's training imgsz and epochs are not stated in its README.

## Q2. DocLayNet dataset facts (splits, classes, format, licence, class distribution, IAA, paper baselines)

### Takeaway
DocLayNet has 80,863 human-annotated pages: train 69,375, val 6,489, test 4,999, split by **document** (no document contributes pages to more than one split). There are 11 classes and 6 document categories. Images are 1025x1025 PNGs with COCO JSON annotations, licensed CDLA-Permissive-1.0. The paper's mAP is COCO mAP@0.5:0.95, computed with the COCO API. Test-set baselines: Mask R-CNN R50 72.4, R101 73.5, Faster R-CNN R101 73.4, YOLOv5x6 76.8. Human inter-annotator agreement is 82-83 overall.

### Cited Findings
- **Splits:** train 69,375, val 6,489, test 4,999, total 80,863 unique pages. — [DS4SD/DocLayNet GitHub](https://github.com/DS4SD/DocLayNet)
- **Redundant annotations:** 7,059 pages have two human annotations and 1,591 have three, for 91,104 annotation instances in total. — [DocLayNet paper (arXiv 2206.01062)](https://arxiv.org/abs/2206.01062)
- **Classes (11):** Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture, Section-header, Table, Text, Title. — [paper](https://arxiv.org/abs/2206.01062)
  - Category IDs 1-11 in that alphabetical order in DocLayNet-v1.2. — [HF v1.2 card](https://huggingface.co/datasets/docling-project/DocLayNet-v1.2)
- **Document categories (6):** financial_reports, scientific_articles, laws_and_regulations, government_tenders, manuals, patents. — [GitHub](https://github.com/DS4SD/DocLayNet)
  - The paper says the two largest categories are Financial Reports and Manuals. — [paper](https://arxiv.org/pdf/2206.01062)
  - Figure 2 pie chart (my reading of the extracted text): Financial ~32%, Manuals ~21%, Scientific ~17%, Laws ~16%, Patents ~8%, Tenders ~6%. The pairing of labels with percentages beyond the two largest is my inference from text-layout extraction; verify against the figure.
- **Language:** about 95% English, plus German 2.5%, French 1.0%, Japanese 1.0%. — [paper](https://arxiv.org/pdf/2206.01062)
- **Format:** PNG pages resized to 1025x1025 with COCO JSON (train.json / val.json / test.json).
  - Custom image fields: doc_category, collection, doc_name, page_no, precedence.
  - The extra archive has single-page PDFs and per-page JSON text cells.
  - Core zip is 28 GiB; extra zip is 7.5 GiB.

  — [GitHub](https://github.com/DS4SD/DocLayNet)
  - The `precedence` field is non-zero for redundant double or triple annotations. — [HF ds4sd/DocLayNet card](https://huggingface.co/datasets/ds4sd/DocLayNet)
  - The paper's baselines "only used one annotation in case of redundantly annotated pages". — [paper](https://arxiv.org/pdf/2206.01062)
- **HF dataset repos:**
  - `ds4sd/DocLayNet`: COCO format, but the loader is a dataset script and the viewer reports "Dataset scripts are no longer supported". — [HF](https://huggingface.co/datasets/ds4sd/DocLayNet)
  - `docling-project/DocLayNet-v1.2`: Parquet; fields image, bboxes, category_id, segmentation, area, pdf_cells, metadata (coco_width/height 1025, doc_category…), and the original PDF as a binary column; ~39.8 GB; splits 69.4k / 6.49k / 5k; CDLA-Permissive-1.0. — [HF v1.2](https://huggingface.co/datasets/docling-project/DocLayNet-v1.2)
  - `docling-project/DocLayNet-v1.1`: Parquet with PDF cells, COCO format dropped. Its viewer shows train ~52k rows, which looks incomplete compared with v1.2's 69.4k. — [HF v1.1](https://huggingface.co/datasets/docling-project/DocLayNet-v1.1)
  - None of these cards include a changelog for v1.0 → v1.1 → v1.2.
- **Licence:** CDLA-Permissive-1.0. — [HF ds4sd/DocLayNet](https://huggingface.co/datasets/ds4sd/DocLayNet); [HF v1.2](https://huggingface.co/datasets/docling-project/DocLayNet-v1.2)
- **Class distribution** (paper Table 1). Count is over all splits; percentages are share of each split's instances.

  > CORRECTION: the two middle columns below are swapped. Direct count of the v1.2 test split matches the column labelled "Val %" (and the 66,531 total). Read them as Train % | Val % | Test %.

  | Class | Count | Train % | Test % | Val % | Human IAA mAP (All) |
  |---|---|---|---|---|---|
  | Caption | 22,524 | 2.04 | 1.77 | 2.32 | 84-89 |
  | Footnote | 6,318 | 0.60 | 0.31 | 0.58 | 83-91 |
  | Formula | 25,027 | 2.25 | 1.90 | 2.96 | 83-85 |
  | List-item | 185,660 | 17.19 | 13.34 | 15.82 | 87-88 |
  | Page-footer | 70,878 | 6.51 | 5.58 | 6.00 | 93-94 |
  | Page-header | 58,022 | 5.10 | 6.70 | 5.06 | 85-89 |
  | Picture | 45,976 | 4.21 | 2.78 | 5.31 | 69-71 |
  | Section-header | 142,884 | 12.60 | 15.77 | 12.85 | 83-84 |
  | Table | 34,733 | 3.20 | 2.27 | 3.60 | 77-81 |
  | Text | 510,377 | 45.82 | 49.28 | 45.00 | 84-86 |
  | Title | 5,071 | 0.47 | 0.30 | 0.50 | 60-72 |
  | **Total instances** | 1,107,470 | 941,123 | 99,816 | 66,531 | 82-83 |

  — [DocLayNet paper, Table 1](https://arxiv.org/pdf/2206.01062)
- **IAA by document category** (All classes): Fin 71-74, Man 79-81, Sci 89-94, Law 86-91, Pat 71-76, Ten 68-85.
  - Weakest cells: Title in Financial 24-63 and in Tenders 24-56; Caption in Financial 40-61.
  - IAA is computed as mAP@0.5-0.95 between pairwise annotations on triple-annotated pages.

  — [paper Table 1](https://arxiv.org/pdf/2206.01062)
- **Paper baselines** (Table 2, test set, mAP@0.5-0.95, 1025x1025, COCO-pretrained).

  | Class | Human | MRCNN R50 | MRCNN R101 | FRCNN R101 | YOLOv5x6 |
  |---|---|---|---|---|---|
  | Caption | 84-89 | 68.4 | 71.5 | 70.1 | 77.7 |
  | Footnote | 83-91 | 70.9 | 71.8 | 73.7 | 77.2 |
  | Formula | 83-85 | 60.1 | 63.4 | 63.5 | 66.2 |
  | List-item | 87-88 | 81.2 | 80.8 | 81.0 | 86.2 |
  | Page-footer | 93-94 | 61.6 | 59.3 | 58.9 | 61.1 |
  | Page-header | 85-89 | 71.9 | 70.0 | 72.0 | 67.9 |
  | Picture | 69-71 | 71.7 | 72.7 | 72.0 | 77.1 |
  | Section-header | 83-84 | 67.6 | 69.3 | 68.4 | 74.6 |
  | Table | 77-81 | 82.2 | 82.9 | 82.2 | 86.3 |
  | Text | 84-86 | 84.6 | 85.8 | 85.4 | 88.1 |
  | Title | 60-72 | 76.7 | 80.4 | 79.9 | 82.7 |
  | **All** | 82-83 | 72.4 | 73.5 | 73.4 | **76.8** |

  — [paper Table 2](https://arxiv.org/pdf/2206.01062)
- **Metric definition:** "mean average precision (mAP) with 10 overlaps that range from 0.5 to 0.95 in steps of 0.05 (mAP@0.5-0.95) … computed by leveraging the evaluation code provided by the COCO API". Training and evaluation used 1025x1025 RGB images. Mask R-CNN and Faster R-CNN came from the detectron2 model zoo with default configs. — [paper](https://arxiv.org/pdf/2206.01062)
- **Ablations:**
  - Doc-wise vs page-wise split (Table 4): a random page-wise split inflates mAP by ~10 points (72 → 84 with 11 classes).
  - Reduced label sets (Table 3): 72 with 11 classes, 73 with 6, 78 with 5, 77 with 4.
  - Learning curve: flattens at around 80% of the training set, with a ~1% error bar over 5 runs.

  — [paper](https://arxiv.org/pdf/2206.01062)
- **Cross-dataset (Table 5, Mask R-CNN R50):** trained on PubLayNet and tested on DocLayNet gives 30 total. Trained on DocLayNet, the model gets 59 on PubLayNet and 78 on DocLayNet. — [paper](https://arxiv.org/pdf/2206.01062)

### Inferences
- **Rare classes:** Title (5,071 instances, ~0.46%), Footnote (6,318, ~0.57%), Caption and Formula (~2% each). Text alone is ~46% of instances.
- **Classes where humans disagree:** Picture (69-71), Title (60-72) and Table (77-81) have low human IAA, so mAP there is capped by label noise.
- **Classes models find hard despite good IAA:** Page-footer and Page-header (IAA 93-94 and 85-89) score low for every model, at 59-72.
- YOLOv5x6's 76.8 (paper, full test set, 1025 px) remains a meaningful target. hantian YOLO11s (9.4M) at 0.744 on a test subset is below it. avbiswas YOLO11n (2.6M) at 0.760 approaches it.

### Gaps
- There are no official per-class instance counts for each v1.2 split, and no changelog for v1.1/v1.2.
- I could not confirm whether v1.2 drops or changes any annotations compared with v1.0.

## Q3. Published DocLayNet results (overall and per-class): Docling, DocLayout-YOLO, PP-DocLayout, YOLO-on-HF, large research models

### Takeaway
- **Small models (<10M params):** the comparable public reference is hantian's YOLO family. Nano: YOLO11n 0.735, YOLOv12n 0.756, YOLO26n 0.774. Small: YOLO11s 0.767, YOLO26s 0.803. These are most likely val-split numbers at Ultralytics defaults.
- **Medium models:** DocLayout-YOLO (YOLOv10m++) reaches 79.7 mAP on the test set at 1120 px with DocSynth-300K pretraining.
- **Docling Heron (42.9M):** 0.699 COCO mAP on DocLayNet without post-processing and 0.776 on its filtered "canonical" DocLayNet, but with a 17-class head.
- **Research SOTA (300M+ params):** RoDLA 80.5, DLAFormer 83.8 (multimodal), HybriDLA 83.5.
- **PaddlePaddle models** (PP-DocLayout, V2, V3) are not evaluated on DocLayNet.

### Cited Findings
**Docling models** ([arXiv 2509.11720](https://arxiv.org/html/2509.11720))

- Models and parameter counts:

  | Model | Architecture | Params |
  |---|---|---|
  | egret-m | DFINE-m | 19.5M |
  | egret-l | DFINE-l | 31.2M |
  | egret-x | DFINE-x | 62.7M |
  | old-docling | RT-DETRv1-r50vd | 42.9M |
  | heron (Docling v2.50.0 default) | RT-DETRv2-r50vd | 42.9M |
  | heron-101 | RT-DETRv2-r101vd | 76.7M |

  — [arXiv 2509.11720](https://arxiv.org/html/2509.11720)
- Training: images resized to 640x640, PNG input at 150 dpi. Data: ~150k pages with 2.3M elements, mixing:
  - canonical-DocLayNet (filtered: 22,101 train / 2,804 val / 1,574 test)
  - proprietary DocLayNet-v2 (7,613-page test split)
  - WordScape

  — [arXiv 2509.11720](https://arxiv.org/html/2509.11720)
- COCO mAP@[.50:.95] on DocLayNet, raw predictions (th0) vs with Docling post-processing: egret-m 0.686/0.549, egret-l 0.672/0.553, egret-x 0.671/0.558, old-docling 0.505/0.454, heron 0.699/0.564, heron-101 0.696/0.571. — [arXiv 2509.11720](https://arxiv.org/html/2509.11720)
- On canonical DocLayNet (th0): egret-m 0.765, egret-l 0.747, egret-x 0.753, old 0.541, heron 0.776, heron-101 0.780. heron-101 also reports AP50 0.916, AP75 0.825, AP-small 0.589. — [arXiv 2509.11720](https://arxiv.org/html/2509.11720)
- The paper reports **no per-class AP** and excludes YOLO "for licensing reasons". — [arXiv 2509.11720](https://arxiv.org/html/2509.11720)
- `docling-eval` mAP (with post-processing): heron 0.61, egret-x 0.60. That protocol keeps boxes with conf >0.5, sets their scores to 1.0, and skips samples whose box counts differ, so it is not COCO mAP. — [arXiv 2509.11720](https://arxiv.org/html/2509.11720)
- docling-layout-heron model card: RT-DETRv2, 42.9M params, Apache-2.0. 17 classes: the 11 DocLayNet classes plus Document Index, Code, Checkbox-Selected, Checkbox-Unselected, Form, Key-Value Region. — [HF heron](https://huggingface.co/docling-project/docling-layout-heron)

**DocLayout-YOLO** ([arXiv 2410.12628](https://arxiv.org/html/2410.12628v1); [GitHub](https://github.com/opendatalab/DocLayout-YOLO))

- DocLayNet test results (paper Table 2), mAP / AP50:

  | Model | mAP | AP50 |
  |---|---|---|
  | YOLOv10m | 76.2 | 93.0 |
  | DINO-4scale R50 | 77.7 | 93.5 |
  | LayoutLMv3-B | 75.4 | 92.1 |
  | DiT-Cascade-B | 73.2 | 87.6 |
  | DiT-Cascade-L | 72.6 | 84.9 |
  | DocLayout-YOLO (v10m++, DocSynth-300K pretrain) | **79.7** | **93.4** |

  — [arXiv 2410.12628](https://arxiv.org/html/2410.12628v1)
- D4LA results: DocLayout-YOLO 70.3, VGT 68.8. — [arXiv 2410.12628](https://arxiv.org/html/2410.12628v1)
- Without DocSynth-300K pretraining: the paper's ablation baseline is 76.7, and the GitHub README says 77.7 mAP / 93.0 AP50 "from scratch". These conflict with each other and with the YOLOv10m row (76.2). — [paper](https://arxiv.org/html/2410.12628v1); [GitHub](https://github.com/opendatalab/DocLayout-YOLO)
- DocLayNet fine-tuning used a 1120 longer side, lr 0.02, 8x A100. DocSynth-300K pretraining used 1600 px, batch 128, 30 epochs. — [paper](https://arxiv.org/html/2410.12628v1); [GitHub](https://github.com/opendatalab/DocLayout-YOLO)
- Speed: 85.5 FPS on an A100 vs 144.9 FPS for YOLOv10m. — [paper](https://arxiv.org/html/2410.12628v1)
- Licence: code is AGPL-3.0. DocSynth-300K is on HF as `juliozhao/DocSynth300K` (~113 GB, Parquet, with a YOLO-format converter script), with no dataset licence stated. — [GitHub](https://github.com/opendatalab/DocLayout-YOLO)
- About 20M params according to the RT-DocLayout paper's comparison. — [RT-DocLayout](https://huggingface.co/papers/2606.23344)

**PP-DocLayout / V2 / V3 (PaddlePaddle)**

- PP-DocLayout:
  - L: 90.4 mAP@0.5, ~30.94M params, RT-DETR-L.
  - M: 75.2 mAP@0.5, ~5.65M params.
  - S: 70.9 mAP@0.5, ~1.21M params, 8.11 ms/page on T4.

  These are measured on PaddlePaddle's **self-built** dataset, not DocLayNet. — [arXiv 2503.17213](https://arxiv.org/abs/2503.17213); [PaddleX docs](https://paddlepaddle.github.io/PaddleX/latest/module_usage/tutorials/ocr_modules/layout_detection.html)
- PP-DocLayoutV2: RT-DETR plus a 6-layer pointer network for reading order. It is the layout stage of PaddleOCR-VL. — [PaddleOCR-VL paper](https://arxiv.org/html/2510.14528v1)
- PP-DocLayoutV3 = "RT-DocLayout" (arXiv 2606.23344):
  - 33M params, 132.1 FPS on A100 (batch 32), 25 classes.
  - Trained on an in-house set of ~38k images.
  - Reports no mAP and no DocLayNet evaluation; only downstream OmniDocBench v1.5 Overall 94.50.
  - Comparisons in the paper: PP-DocLayoutV2 is 53M params / 93.56 Overall; DocLayout-YOLO is 20M / 87.29.
  - Licence: Apache-2.0.

  — [HF paper page](https://huggingface.co/papers/2606.23344); [HF PP-DocLayoutV3](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3)

**hantian YOLO family** (mAP50-95, params; split most likely val, see Q1)

| Size | YOLO26 | YOLOv12 | YOLO11 | YOLOv10 | YOLOv9 | YOLOv8 |
|---|---|---|---|---|---|---|
| n | 2.4M / 0.774 | 2.6M / 0.756 | 2.6M / 0.735 | 2.3M / 0.730 | 2.0M (t) / 0.737 | 3.2M / 0.718 |
| s | 9.5M / 0.803 | 9.3M / 0.782 | 9.4M / 0.767 | 7.2M / 0.762 | 7.2M / 0.766 | 11.2M / 0.752 |
| m | 20.4M / 0.81 | 20.2M / 0.788 | 20.1M / 0.781 | 15.4M / 0.780 | 20.1M / 0.775 | 25.9M / 0.775 |
| l | 24.8M / 0.82 | 26.4M / 0.792 | 25.3M / 0.793 | 24.4M / 0.790 | 25.5M (c) / 0.782 | 43.7M / 0.783 |
| x | 55.7M / 0.819 | 59.1M / 0.794 | 56.9M / 0.794 | 29.5M / 0.793 | - | 68.2M / 0.787 |

— [GitHub ppaanngggg/yolo-doclaynet](https://github.com/ppaanngggg/yolo-doclaynet)

- Per-class mAP50-95 for the nano models:
  - **YOLO11n:** Caption 0.717, Footnote 0.634, Formula 0.673, List-item 0.81, Page-footer 0.591, Page-header 0.704, Picture 0.758, Section-header 0.713, Table 0.846, Text 0.851, Title 0.793.
  - **YOLO26n:** Caption 0.745, Footnote 0.774, Formula 0.70, List-item 0.855, Page-footer 0.616, Page-header 0.744, Picture 0.77, Section-header 0.742, Table 0.867, Text 0.882, Title 0.824.
  - **YOLOv8n:** All 0.718, Page-footer 0.588, Footnote 0.614.

  — [GitHub](https://github.com/ppaanngggg/yolo-doclaynet)
- The `x` weights for several families sit behind a buymeacoffee link. Training data is the HF dataset `hantian/doclaynet-for-yolo`. — [GitHub](https://github.com/ppaanngggg/yolo-doclaynet)

**Large research models** (DocLayNet mAP@[.5:.95], official COCO script) — [HybriDLA, arXiv 2511.19919, Table 1](https://arxiv.org/html/2511.19919)

| Model | Backbone / params | mAP |
|---|---|---|
| Mask R-CNN | R101, 63M | 73.5 |
| Faster R-CNN | R101, 61M | 73.4 |
| DocSegTr | 103M | 69.3 |
| DiT + Cascade R-CNN | 304M | 62.1 |
| LayoutLMv3 + Cascade | 368M, V+L+T | 75.1 |
| DETR (InternImage) | 352M | 74.3 |
| Deformable DETR (InternImage) | 353M | 76.1 |
| DINO (InternImage) | 358M | 75.7 |
| Co-DINO | 363M | 77.2 |
| SwinDocSegmenter | Swin-L, 223M | 76.9 |
| RoDLA | InternImage, 323M | 80.5 |
| DLAFormer | R50, multimodal | 83.8 |
| DiffusionDet | Swin-L, 283M | 76.3 |
| HybriDLA (InternImage) | 392M | 83.5 |
| HybriDLA (R50) | 95M | 74.4 |

- HybriDLA was accepted at AAAI 2026. — [search result, arXiv abs](https://arxiv.org/abs/2511.19919)
- RoDLA (CVPR 2024) reports 80.5 on clean DocLayNet and introduces the DocLayNet-P robustness benchmark. — [RoDLA](https://arxiv.org/abs/2403.14442)
- Note that DiT and LayoutLMv3 numbers differ between sources: DocLayout-YOLO reports LayoutLMv3-B 75.4 and DiT-Cascade-B 73.2, while HybriDLA reports 75.1 and 62.1.

### Inferences
- **Realistic targets for a ≤4M-param browser model** (test split, 1024 px, mAP50-95):
  - ~0.74-0.76 matches YOLO11s / avbiswas YOLO11n.
  - ~0.77 matches the paper's YOLOv5x6 (140M-class) and hantian's YOLO26n on val.
  - 0.80+ would be research-SOTA territory, reached only by much larger models.
- **Docling Heron numbers are not apples-to-apples with DocLayNet-11 results.** It has 17 classes, 640 px inputs, mixed training data, and a filtered canonical test set of 1,574 pages. It is not a small model either (42.9M+).
- D-FINE-N and egret-m (DFINE-m, 19.5M) share an architecture family. egret-m at 0.686 (full DocLayNet, raw) suggests D-FINE's family can reach ~0.69 at 640 px with mixed data.

### Gaps
- None of the large-model papers above publish per-class DocLayNet AP.
- No public DocLayNet result exists for D-FINE-N/S except avbiswas's card.
- PP-DocLayout(+L) has no published DocLayNet mAP.
- I found no reliable VGT DocLayNet number.
- keremberke and DILHTWD DocLayNet models were not checked within the tool budget.

## Q4. Other layout datasets that could be added (licences, class mapping)

### Takeaway
Licence-clean additions: PubLayNet (PMC OA commercial-use subset, COCO), DocBank (Apache-2.0, 500k pages, token-level), and DocSynth-300K (synthetic, licence unstated). M6Doc is CC BY-NC-ND and requires an application, so avoid it for a permissive model. Docling's own extra training data (DocLayNet-v2, WordScape) is partly proprietary.

### Cited Findings
- **PubLayNet:** pages from the PubMed Central OA Subset "commercial use collection"; annotations generated automatically by PDF-XML matching; COCO JSON. — [GitHub](https://github.com/ibm-aur-nlp/PubLayNet)
  - Licence text is in LICENSE.md and was not shown on the fetched page.
  - DocLayNet authors note PubLayNet has 5 labels and its lists are grouped (List → Text when mapping). — [DocLayNet paper](https://arxiv.org/pdf/2206.01062)
- **DocBank:** 500,000 pages (400k / 50k / 50k), token-level annotations, licence Apache-2.0.
  - Labels: Abstract, Author, Caption, Date, Equation, Figure, Footer, List, Paragraph, Reference, Section, Table, Title.
  - A COCO-format download exists.

  — [GitHub](https://github.com/doc-analysis/DocBank)
  - It groups successive paragraphs into one object, which is incompatible with DocLayNet's per-paragraph Text. — [DocLayNet paper](https://arxiv.org/pdf/2206.01062)
- **M6Doc:** CC BY-NC-ND 4.0, non-commercial research only, access by application form. — [GitHub HCIILAB/M6Doc](https://github.com/HCIILAB/M6Doc)
- **D4LA:** 11,092 manually annotated images from RVL-CDIP, 27 categories. Licence not found. — [search result referencing VGT/D4LA paper](https://arxiv.org/pdf/2308.14978)
- **DocSynth-300K:** synthesised from M6Doc's test set elements (~2,800 pages, 74 element types) using a Mesh-candidate BestFit bin-packing algorithm. ~113 GB on HF. — [DocLayout-YOLO paper](https://arxiv.org/html/2410.12628v1); [GitHub](https://github.com/opendatalab/DocLayout-YOLO)
- **Transfer evidence (DocLayNet paper):** PubLayNet-trained models score only 30 on DocLayNet, and DocBank-trained models 27. — [paper Table 5](https://arxiv.org/pdf/2206.01062)
- **Docling's extra data:** canonical-DocLayNet, proprietary DocLayNet-v2, and WordScape (CommonCrawl 2013, table-containing docs removed). — [arXiv 2509.11720](https://arxiv.org/html/2509.11720)

### Inferences
- **DocSynth-300K licence risk:** it is derived from M6Doc, whose licence is NC-ND. Treat it as a licence risk for a permissive release until its licence is confirmed.
- **Mapping PubLayNet to DocLayNet:** Text→Text, Title→Section-header (PubLayNet "title" means section headings), List→ (cannot be split into List-item without re-annotation), Table→Table, Figure→Picture.
- **Mapping DocBank to DocLayNet:** Figure→Picture, Table→Table, Caption→Caption, Equation→Formula, Footer→Page-footer, Section→Section-header, Title→Title; Paragraph and List only with care.
- Because domain transfer is poor, extra datasets probably help more as pretraining than as mixed-in training data, which is the approach DocLayout-YOLO took.

### Gaps
- I did not verify licences for PubLayNet (CDLA-Permissive is commonly reported but unconfirmed here), D4LA, DocSynth-300K, DocGenome, IIIT-AR-13K, TableBank or PubTables-1M within the tool budget.

## Q5. Class imbalance, augmentation and resolution choices for DocLayNet

### Takeaway
The only documented DocLayNet-specific imbalance trick in a small-model recipe is image-level oversampling of pages containing rare classes (3x for Title, Footnote, Formula), used in both avbiswas models. Resolution in the literature ranges from 640 (Docling) through 1024-1025 (paper, avbiswas) to 1120 (DocLayout-YOLO) and 1280-1333 (DINO, DiT, LayoutLMv3 baselines).

### Cited Findings
- avbiswas YOLO11n: rare-class pages repeated 3x (88,463 entries per epoch); no flips or rotation; light colour jitter; mosaic on; scale ±25%; imgsz 1024. — [HF card](https://huggingface.co/avbiswas/yolo11n-doclaynet)
- avbiswas D-FINE-n: the same 3x repeat, 1024x1024, 12 epochs. — [HF card](https://huggingface.co/avbiswas/dfine-nano-doclaynet)
- Resolutions used by others:
  - DocLayNet paper: 1025x1025. — [paper](https://arxiv.org/pdf/2206.01062)
  - Docling egret/heron: 640x640. — [arXiv 2509.11720](https://arxiv.org/html/2509.11720)
  - DocLayout-YOLO: longer side 1120 for DocLayNet, 1600 for D4LA. — [GitHub](https://github.com/opendatalab/DocLayout-YOLO)
  - DINO baseline: 1280 multi-scale. — [DocLayout-YOLO paper](https://arxiv.org/html/2410.12628v1)
  - LayoutLMv3/DiT baselines: 1333. — [DocLayout-YOLO paper](https://arxiv.org/html/2410.12628v1)
- Per-class gains from avbiswas's recipe: YOLO11n with oversampling beats the 3.5x-larger YOLO11s on Footnote (0.642 vs 0.620), Formula (0.746 vs 0.714) and Page-footer (0.699 vs 0.569). It loses on Picture and Table. — [HF card](https://huggingface.co/avbiswas/yolo11n-doclaynet)
- The DocLayNet paper suggests the model "would probably benefit more from improved data consistency …, data augmentation methods, or the addition of more document categories" than from more similar data. — [paper](https://arxiv.org/pdf/2206.01062)

### Inferences
- **Small objects favour 1024 over 640.** The AP-small for heron-101 is only 0.589 at 640 px. Footnotes, page-footers and formulas are small and thin, which argues for ≥1024 for small models. — based on [arXiv 2509.11720](https://arxiv.org/html/2509.11720)
- **Avoid geometry-breaking augmentation.** Flips and rotations change the semantics of headers and footers, which depend on position.
- **Mosaic is contested for documents.** It cuts pages at arbitrary points, creating partial paragraphs and destroying page-position cues such as header/footer location. avbiswas kept it on. Disabling mosaic for the last epochs (Ultralytics `close_mosaic`) is a common mitigation, but I found no DocLayNet-specific ablation.
- **Repeat-factor sampling (LVIS-style)** generalises the 3x heuristic. I found no published DocLayNet ablation of it.

### Gaps
- I found no published DocLayNet ablations on mosaic, copy-paste, or repeat-factor sampling, and no 640-vs-1024 ablation for nano models.

## Q6. How evaluation is done, and common pitfalls

### Takeaway
Report COCO mAP@[.50:.95] with pycocotools (or faster-coco-eval) on the official **test** split (4,999 pages). For pages with redundant annotations, use one annotation (the paper did). State the image size and the eval tool. Ultralytics' validator differs from pycocotools in several defaults, and padding and letterboxing alone shift scores by ~0.5 point.

### Cited Findings
- **Paper protocol:** COCO API mAP@0.5-0.95 on the test set at 1025x1025, one annotation per redundantly annotated page. — [paper](https://arxiv.org/pdf/2206.01062)
- **Ultralytics val defaults:**
  - imgsz 640, conf 0.001, NMS iou 0.7, max_det 300.
  - `rect=True` (rectangular batching, which "can change metrics versus predict()").
  - `split='val'`.
  - `save_json=True` additionally runs `faster-coco-eval`.

  — [Ultralytics val docs](https://docs.ultralytics.com/modes/val/)
- **Padding effect:** avbiswas's ONNX fp32 model scores 0.7545 vs 0.760 for the PyTorch model on identical pages, which the card attributes to fixed square padding. — [HF card](https://huggingface.co/avbiswas/yolo11n-doclaynet)
- **Cross-validator comparisons are approximate:** avbiswas flags that comparing a D-FINE evaluator against YOLO numbers from Ultralytics' validator is only approximate. — [HF card](https://huggingface.co/avbiswas/dfine-nano-doclaynet)
- **Post-processing matters a lot:** Docling heron drops from 0.699 to 0.564 COCO mAP when Docling post-processing is applied, because confidence thresholding removes low-score boxes that COCO AP rewards. — [arXiv 2509.11720](https://arxiv.org/html/2509.11720)
- **Page-wise splits inflate mAP by ~10 points.** Always keep the official document-wise splits. — [paper Table 4](https://arxiv.org/pdf/2206.01062)

### Inferences
- **Pitfalls checklist:**
  - (a) Report test, not val. Val scored higher in the hantian vs avbiswas comparison.
  - (b) Report the full 4,999-page test split, or state the subset.
  - (c) Use the same image size for train and eval, and state it.
  - (d) Use conf ~0.001 at eval and no score threshold.
  - (e) pycocotools' default maxDets is 100, while Ultralytics uses 300 and D-FINE has 300 queries. Dense DocLayNet pages can exceed 100 boxes, so state maxDets. The pycocotools default comes from prior knowledge and was not verified this session.
  - (f) Map class IDs carefully: DocLayNet COCO IDs are 1-11, YOLO uses 0-10.
  - (g) Letterbox vs plain resize: DocLayNet images are already square (1025), so resizing to 1024 adds negligible distortion. The original page aspect ratio, 612x792, was already squashed into the square during dataset creation ([GitHub](https://github.com/DS4SD/DocLayNet)). So at inference on real PDFs, either render to a square in the same way (as avbiswas does) or expect a domain shift.

### Gaps
- I did not verify how Ultralytics' internal mAP differs numerically from pycocotools on DocLayNet.
- I did not verify whether the COCO JSONs contain duplicate image entries for redundantly annotated pages (check `precedence`).

## Q7. What Voxel51 FiftyOne offers for evaluating detections, and loading DocLayNet

### Takeaway
FiftyOne's `evaluate_detections()` does COCO-style evaluation that matches pycocotools. With `compute_mAP=True` it gives mAP and mAR, per-class reports, PR curves, confusion matrices, per-sample TP/FP/FN counts, and evaluation patches for browsing errors. FiftyOne Brain adds hardness and mistakenness, and `fiftyone-mcp-server` exposes FiftyOne operators to agents. Voxel51 has published no DocLayNet dataset on the Hub, so you load it yourself from the COCO JSON or the Parquet repos.

### Cited Findings
- `evaluate_detections()`:
  - Uses COCO-style evaluation by default (Open Images style also supported) and returns `DetectionResults`.
  - `iou` defaults to 0.50.
  - `classwise=True` by default; set it to False for cross-class matching in confusion matrices.
  - `compute_mAP=True` runs the IoU sweep for mAP, mAR and PR curves.
  - The implementation "matches the reference pycocotools implementation".

  — [FiftyOne docs](https://docs.voxel51.com/user_guide/evaluation/detections.html)
- Results methods: `mAP()`, `mAR()`, `print_report(classes=...)` (per-class P/R/F1), `plot_pr_curves()`, `plot_confusion_matrix()`. — [FiftyOne docs](https://docs.voxel51.com/user_guide/evaluation/detections.html)
- With an `eval_key`, FiftyOne writes per-sample `<eval_key>_tp/_fp/_fn` fields and per-object TP/FP/FN status with matched ID and IoU. `to_evaluation_patches(eval_key)` gives one sample per TP, FP or FN. — [FiftyOne docs](https://docs.voxel51.com/user_guide/evaluation/detections.html)
- FiftyOne Brain:
  - `compute_hardness` measures how difficult a sample is for the model.
  - `compute_mistakenness` finds likely label mistakes; logits give better results.
  - Both are available as App operators via the `@voxel51/brain` plugin.

  — [FiftyOne Brain](https://docs.voxel51.com/user_guide/brain.html); [Brain plugin](https://docs.voxel51.com/plugins/plugins_ecosystem/brain.html)
- `fiftyone-mcp-server` exposes FiftyOne's operator framework (80+ operators) through 16 MCP tools. — [PyPI](https://pypi.org/project/fiftyone-mcp-server/)
- FiftyOne integrates with the HF Hub via `load_from_hub` / `push_to_hub`. No Voxel51 DocLayNet upload was found. — [FiftyOne HF integration](https://docs.voxel51.com/integrations/huggingface.html)

### Inferences
- **Loading:** the simplest path is `fo.Dataset.from_dir(dataset_type=fo.types.COCODetectionDataset, data_path=<PNG dir>, labels_path=<test.json>)` on the DocLayNet_core COCO files. This is the standard FiftyOne API, from prior knowledge, not fetched this session. Alternatively, convert the v1.2 Parquet rows, which hold bboxes in [x, y, w, h] on 1025 px images (inferred from the v1.1 sample rows).
- **Useful document-specific diagnostics:**
  - Per-class `print_report` on Footnote, Title and Page-footer.
  - `classwise=False` confusion matrices to catch Text↔List-item and Section-header↔Title confusion.
  - Mistakenness to find DocLayNet label noise, especially for Picture and Title, where human IAA is only 60-72.
  - Filtering by `doc_category` to get per-domain mAP.

### Gaps
- I did not confirm whether the MCP server can trigger Brain hardness or mistakenness directly, or which operator IDs it would use.
- I did not confirm FiftyOne's `max_preds` default or `iou_threshs` options from the fetched page; they are in the `COCOEvaluationConfig` reference.
