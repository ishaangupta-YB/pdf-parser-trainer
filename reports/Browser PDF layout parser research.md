# Squeezing PDF parsing into a browser tab

Avishek Biswas's project works end to end, but its accuracy claims fall apart once everything is scored on one protocol. He fine-tuned a 3.73M-parameter D-FINE-N detector on DocLayNet for 12 epochs at 1024 px, exported it to an 8.2 MB fp16 ONNX file, and ran it on WebGPU through onnxruntime-web, with PDF.js supplying the text for each detected box. On his own model card's 2,500-page test subset it scores **0.652 mAP50-95**. The 0.70 in the video is a validation number. The test score is about 9 points below the public YOLO11s baseline (0.744), 11 below his own YOLO11n (0.760), and below the 2022 DocLayNet paper's Mask R-CNN (72.4). Browser-runnable parsing has split into two camps. Small pixel detectors run 5–60 MB: D-FINE, PP-DocLayout, and Docling's Heron via docling.rs. VLMs of 0.25–1.4B parameters cost 1–2 GB to load in a browser, and models of that size lead OmniDocBench (about 97 Overall) and olmOCR-bench (about 88). A hobbyist with one H100 or RTX PRO 6000 can likely beat the nano-YOLO baselines for roughly $100–$230 of GPU time per full run. The levers are a schedule of 100+ epochs instead of 12, an evaluation on the full test split, repeat-factor sampling, label cleaning and pseudo-labels; a new architecture matters less. LlamaIndex's OCRia-nano-1 attacks the same problem from the other side. It is an 8.1M-parameter stack of seven CPU models, and its 4.3M-parameter LayoutNet labels PDF text units, not pixels. Its weights are not open source: the license caps use by revenue and funding.

## An 8 MB detector turns PDF.js text into Markdown

The project starts from a correct premise. A digital PDF already stores its text as positioned glyphs (`TJ` operators). What it lacks is structure: which run is a title, where a table starts, what order to read in. That makes the task layout detection, not OCR ([docs/00_video_breakdown.md](../docs/00_video_breakdown.md)).

### The model: RT-DETR's skeleton plus distribution refinement

The model is D-FINE-N, a member of the RT-DETR family. RT-DETR contributed four ideas: a hybrid encoder that runs transformer self-attention (AIFI) only on the coarsest feature map; convolutional cross-scale fusion (CCFF); selecting the top 300 encoder tokens as decoder queries; and one-to-one Hungarian matching, which removes NMS entirely ([RT-DETR](https://arxiv.org/html/2304.08069)).

D-FINE keeps that skeleton and changes how boxes are predicted. Its Fine-grained Distribution Refinement (FDR) has each decoder layer refine four per-edge probability distributions over 33 bins, instead of regressing coordinates directly. Its GO-LSD method distills the final layer's distributions into earlier layers through a KL-divergence "DDF" loss. The full loss weights VFL at 1, L1 at 5, GIoU at 2, FGL at 0.15 and DDF at 1.5 ([D-FINE paper](https://arxiv.org/html/2410.13842), [HF D-FINE docs](https://huggingface.co/docs/transformers/model_doc/d_fine)).

The video's on-screen loss shows only the first three terms. The Hugging Face `DFineForObjectDetection` that the author actually trained implements all five, plus denoising queries and auxiliary outputs ([repo verification, docs/01_verified_model_facts.md](../docs/01_verified_model_facts.md)).

Loading the released `avbiswas/dfine-nano-doclaynet` confirms the exact Nano configuration ([repo verification, docs/01_verified_model_facts.md](../docs/01_verified_model_facts.md)):

| Component | Configuration |
|---|---|
| Backbone | HGNetv2-B0, returning only stage 3 and stage 4 (512 and 1,024 channels at strides 16 and 32). A 1024 px page yields 64×64 and 32×32 maps. |
| Encoder | AIFI on the stride-32 map only; d_model 128 |
| Decoder | 3 layers, 300 queries, deformable attention sampling 6 points per level |
| Box head | 32 FDR bins, reg_scale 4 |
| Training extras | 100 denoising queries |
| Size | **3,725,985 parameters**, 49% of them in the backbone |

The video draws decoder cross-attention as dense lines to all 5,120 tokens. That is a teaching simplification: each query really samples a handful of points around its reference box ([docs/00_video_breakdown.md](../docs/00_video_breakdown.md)).

### The data: DocLayNet, stretched to square

The data is DocLayNet: 80,863 human-annotated pages, split by document into train (69,375), validation (6,489) and test (4,999). It has 11 classes, six document domains and a CDLA-Permissive-1.0 license. Human inter-annotator agreement is 82–83 mAP ([DocLayNet GitHub](https://github.com/DS4SD/DocLayNet), [DocLayNet paper](https://arxiv.org/pdf/2206.01062)).

Running code against the DocLayNet-v1.2 Parquet release established three things that matter downstream. The release has 72/7/6 train/val/test shards, with COCO `[x,y,w,h]` boxes in 1025 px coordinates and category IDs 1–11 in alphabetical order. Every page image is **stretched** to 1025×1025 rather than letterboxed, so inference must stretch too. And every row carries the original single-page PDF bytes, which means the complete render → detect → text-assignment → Markdown pipeline can be scored on the official test pages against ground-truth `pdf_cells`, a measurement the video never made ([repo verification, docs/01_verified_model_facts.md](../docs/01_verified_model_facts.md)).

### Training: a Mac pilot, then 3.2 hours on an A100

The first run (v1) used 9,635 pages on Apple MPS: 602 steps per epoch at batch 16, about 13 img/s, roughly four hours. The second run (v2) used the full training split, with rare-class pages repeated three times, for **88,463 pages per epoch**. It ran 12 epochs at 1024 px in 3.2 hours on one A100 40GB rented from datacrunch, and validation mAP50-95 rose from about 0.672 to about 0.70 ([docs/00_video_breakdown.md](../docs/00_video_breakdown.md)).

The sources disagree on which classes counted as rare. The on-screen code reads `RARE = {Footnote, Formula, Title, Table}`, and the narration also mentions tables. The HF card names only Footnote, Formula and Title ([dfine card](https://huggingface.co/avbiswas/dfine-nano-doclaynet), [docs/00_video_breakdown.md](../docs/00_video_breakdown.md)).

The arithmetic favours the card. The extra 19,088 entries (88,463 − 69,375) imply about 9,544 tripled pages. DocLayNet's training split holds about 30,000 table instances, so including Table would almost certainly have tripled more pages than that. This is my inference; nobody has run the count.

### Export and the WebGPU graph

The model was exported with `torch.onnx.export` at opset 17, then converted with `convert_float_to_float16(keep_io_types=True)`, taking the file from 16.1 MB to 8.2 MB. It runs in onnxruntime-web 1.31.1 on the WebGPU execution provider ([docs/00_video_breakdown.md](../docs/00_video_breakdown.md)).

The verified fp16 graph has a static `[1,3,1024,1024]` input and raw `logits [1,300,11]` and `pred_boxes [1,300,4]` outputs. It has 790 nodes, including **six GridSample** and **two TopK** operators. Sigmoid, thresholding and box scaling happen in JavaScript ([repo verification, docs/01_verified_model_facts.md](../docs/01_verified_model_facts.md)).

That operator mix matters for the browser runtime. The WebGPU kernel table in onnxruntime-web 1.31.1 registers GridSample only for opsets 16–19, so opset 17 is safe. The table does not list TopK, so the encoder's query selection probably falls back to the WASM CPU provider mid-graph, with GPU↔CPU copies, and graph capture cannot apply ([ORT WebGPU operators](https://unpkg.com/onnxruntime-web@1.31.1/docs/webgpu-operators.md)). That fallback is an inference from the table, not a measurement. Without COOP/COEP cross-origin isolation, any WASM fallback runs single-threaded ([ORT env flags](https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html)).

The export is faithful. On page 1 of the ResNet paper, PyTorch fp32 and ONNX fp16 agree on 19 of 19 detections and 19 of 19 classes, with mean box IoU 0.982 and a maximum score difference of 0.005. The fp16 model takes 160–200 ms on a 4-core CPU under onnxruntime.

Comparing the 300 raw query slots index by index looks alarming (max |Δlogit| 4.4), but only because fp16 changes which encoder tokens win TopK, which permutes the slots. **Validate exports by matched detections, never by raw tensors** ([repo verification, docs/01_verified_model_facts.md](../docs/01_verified_model_facts.md)).

The demo reports "20 regions in 164 ms (webgpu)", with the model ready in 0.3 s and a default confidence of 0.50 ([docs/00_video_breakdown.md](../docs/00_video_breakdown.md)). The model card separately quotes about 40 ms per page on WebGPU ([dfine card](https://huggingface.co/avbiswas/dfine-nano-doclaynet)). The two figures evidently measure different spans of the pipeline.

### Text, reading order and OCR: where the demo breaks

PDF.js supplies the text. In pdfjs-dist 6.5.438, `getTextContent()` returns items with `str`, a six-element `transform`, `width`, `height` and `hasEOL`. Mapping them into render space takes `Util.transform(viewport.transform, item.transform)` ([pdfjs-dist api.d.ts](https://unpkg.com/pdfjs-dist@6.5.438/types/src/display/api.d.ts)). Each word then goes to the detected box it overlaps most.

Reading order is a naive geometric sort, and it visibly fails. The demo's Markdown prints "Xiangyu Zhang Shaoqing Ren / Kaiming He / *Jian Sun*", putting the first author after the next two ([docs/00_video_breakdown.md](../docs/00_video_breakdown.md)). Running the released model on the same page shows why the output also loses text ([repo verification, docs/01_verified_model_facts.md](../docs/01_verified_model_facts.md)):

| Region | Model output | Consequence |
|---|---|---|
| Middle-author line | best query Text at **0.44** | dropped by the 0.50 threshold |
| "Jian Sun" | **Caption at 0.62** | rendered in italics |
| Continuation line under the figure | Section-header | promoted to a heading |

A single global threshold therefore deletes text from a digital PDF without any warning. Any pipeline built this way needs a fallback that re-attaches PDF text no kept box covers.

The video's final segment adds IBM's Granite-Docling-258M. It reads table crops with the prompt "Convert table to OTSL." to recover the structure PDF.js flattens into a run of numbers, and reads scanned pages that have no text layer. That demo ran in Python on MPS in bf16, **not in the browser** ([docs/00_video_breakdown.md](../docs/00_video_breakdown.md)).

Granite-Docling can run in a browser: IBM hosts an official Transformers.js WebGPU demo. That demo loads about 1.15 GB of weights (fp16 embeddings, fp32 vision encoder, fp32 decoder). Its own code comment warns that the 105 MB q4 decoder "sometimes [runs] into repetition issues" ([Granite-Docling WebGPU Space](https://huggingface.co/spaces/ibm-granite/granite-docling-258M-WebGPU/blob/main/index.html)).

## The real test score is 0.652, and the baselines disagree with each other

The video's comparison ("about 0.70 against a 0.74 baseline, while 2.5× smaller") mixes three protocols. The 0.70 is validation mAP. The 0.74 is the public hantian YOLO11s, which the author re-scored on a 2,500-page test subset (shards 0, 2 and 4) with Ultralytics' validator. The D-FINE card's own test number comes from a different, pycocotools-style script, and the card flags that comparison as "approximate" ([dfine card](https://huggingface.co/avbiswas/dfine-nano-doclaynet)).

| Model | Params | mAP50-95 | Split / protocol | Source |
|---|---|---|---|---|
| avbiswas D-FINE-N (v2) | 3.73M | 0.70 | validation, own script | [video breakdown](../docs/00_video_breakdown.md) |
| avbiswas D-FINE-N (v2) | 3.73M | **0.652** (mAP50 0.828) | 2,500-page test subset, D-FINE evaluator | [dfine card](https://huggingface.co/avbiswas/dfine-nano-doclaynet) |
| hantian YOLO11s | 9.4M | 0.744 | same 2,500 pages, Ultralytics at 1024 px | [yolo11n card](https://huggingface.co/avbiswas/yolo11n-doclaynet) |
| avbiswas YOLO11n | 2.6M | **0.760** | same 2,500 pages, same Ultralytics script | [yolo11n card](https://huggingface.co/avbiswas/yolo11n-doclaynet) |
| hantian YOLO11n / YOLO11s / YOLO26n | 2.6M / 9.4M / 2.4M | 0.735 / 0.767 / 0.774 | full test split (Ultralytics validator); verified by box counts | [hantian repo](https://github.com/ppaanngggg/yolo-doclaynet) |
| Mask R-CNN R50 / YOLOv5x6 | large | 72.4 / 76.8 | full 4,999-page test, COCO API, 1025 px | [DocLayNet paper](https://arxiv.org/pdf/2206.01062) |
| Human agreement | — | 82–83 | triple-annotated pages | [DocLayNet paper](https://arxiv.org/pdf/2206.01062) |

### Conflict 1: is hantian's table on test or validation? (resolved: test)

> **Correction (2026-11-28, repo verification).** An earlier version of this section argued the table was probably validation. That argument rested on swapped columns: the research notes read the DocLayNet paper's Table 1 as val = 66,531 instances and test = 99,816. Counting the official DocLayNet-v1.2 test split directly gives **4,999 pages and 66,531 boxes**, with per-class shares identical to the column the notes had labelled "Val" (Text 45.00%, Title 0.50%, Caption 2.32%, Footnote 0.58%, Formula 2.96%). See `docs/01_verified_model_facts.md` §8.

hantian's per-class tables total **66,454 boxes** against 66,531 in the real test split (Title 334 vs 335, Text 29,917 vs 29,940), and the repo's `eval.py` calls Ultralytics `val(split="test", batch=8)` ([eval.py](https://raw.githubusercontent.com/ppaanngggg/yolo-doclaynet/main/eval.py)). Both point to the **test split**. The ~77 missing boxes are consistent with tiny boxes lost in YOLO-format conversion.

The YOLO11s drop from 0.767 (hantian) to 0.744 (avbiswas card) is therefore a subset-and-settings effect (2,500 of 4,999 pages, a different `imgsz`/validator configuration), not a val-to-test gap. `docs/05_benchmarks_and_targets.md` re-scores these weights on the full test split with one pycocotools evaluator.

### Conflict 2: is YOLO11n worth 0.735 or 0.760?

The two numbers come from different training runs and different evaluations ([train.py](https://raw.githubusercontent.com/ppaanngggg/yolo-doclaynet/main/train.py), [yolo11n card](https://huggingface.co/avbiswas/yolo11n-doclaynet)):

| | hantian YOLO11n (0.735) | avbiswas YOLO11n (0.760) |
|---|---|---|
| Training | 40 epochs, batch 8, Ultralytics defaults (horizontal flips and mosaic included, assuming the published numbers used the script defaults, which the README doesn't confirm) | 22 epochs, batch 64, 3× rare-page oversampling, no flips |
| Evaluation set | full 4,999-page test split | 2,500 test pages |
| Validator setup | Ultralytics, `eval.py` passes no image size | Ultralytics at 1024 px |

The 0.025 gap could come from the recipe, the page set or the validator configuration, and the data cannot separate them. The only clean head-to-head in the table is the author's own: on one script and one page set, his YOLO11n (0.760) beats hantian's 3.5×-larger YOLO11s (0.744).

### Where D-FINE-N as trained falls short

D-FINE-N as trained is the weakest model in the comparison. Even allowing for the subset-versus-full-split difference, its 0.652 sits below the 2022 paper's full-test Mask R-CNN baselines (72.4–73.5). The per-class numbers show where the deficit lives ([dfine card](https://huggingface.co/avbiswas/dfine-nano-doclaynet)):

| Class (test subset) | D-FINE-N | YOLO11s |
|---|---|---|
| Footnote | 0.454 | 0.620 |
| Caption | 0.614 | 0.793 |
| Table | 0.671 | 0.819 |
| Picture | 0.657 | 0.787 |
| Page-footer | 0.666 | 0.569 |
| Page-header | 0.704 | 0.698 |

It wins only on Page-footer and Page-header. Two causes are plausible, and both can be tested.

The first is training length. The official N recipe runs 160 epochs on COCO and 220 on custom data at batch 128 ([N custom config](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/custom/dfine_hgnetv2_n_custom.yml)). This run had 12, and its validation curve was still rising.

The second is architecture. Nano has no stride-8 feature map, which hurts tiny footnotes and captions; its COCO AP_small is just 22.9 against 62.1 AP_large ([DEIM paper](https://arxiv.org/html/2412.04234)).

The architecture is probably not the main problem. Docling's D-FINE-M "egret-m" (19.5M parameters) scores 0.686 COCO mAP on full DocLayNet at 640 px, though with a 17-class head and mixed training data ([Docling layout paper](https://arxiv.org/html/2509.11720)). That suggests D-FINE is not intrinsically weaker than YOLO on documents, and that the gap is mostly training budget.

## Browser state of the art splits into 8 MB detectors and gigabyte VLMs

Which system counts as best depends on the benchmark, and the main benchmarks measure different things.

**DocLayNet mAP** measures box detection only. Research systems top out around 80–84 with 300M+ parameter models: RoDLA 80.5, HybriDLA 83.5, and the multimodal DLAFormer 83.8 ([HybriDLA](https://arxiv.org/html/2511.19919)). DocLayout-YOLO reaches **79.7** on test at about 20M parameters, after pretraining on the synthetic DocSynth-300K ([DocLayout-YOLO](https://arxiv.org/html/2410.12628v1)). These scores sit just under the 82–83 human-agreement ceiling. Label noise in Picture (69–71) and Title (60–72) caps what any model can show ([DocLayNet paper](https://arxiv.org/pdf/2206.01062)).

**OmniDocBench** is the end-to-end leaderboard nearly everyone reports. It has 1,651 pages. Its Overall score averages (1 − text edit distance) × 100, table TEDS and formula CDM, and it reports reading order separately. The data is licensed for research only. On the v1.6_full table ([OmniDocBench](https://github.com/opendatalab/OmniDocBench)):

| System | Overall |
|---|---|
| Sangfor-OCR (1.2B) | **97.12** |
| PaddleOCR-VL-1.6 (0.9B) | 96.34 |
| Gemini 3 Pro | 92.91 |
| GPT-5.2 | 86.59 |
| MinerU-Pipeline | 86.47 |
| Marker | 78.44 |

**olmOCR-bench** runs 7,010 pass/fail unit tests over 1,403 PDFs, under ODC-BY. OXR-1.0 leads with **87.84**, followed by Infinity-Parser2-Pro (87.6), LightOnOCR-3-4B (86.3) and Chandra-OCR-2 (85.8) ([olmOCR-bench card](https://huggingface.co/datasets/allenai/olmOCR-bench)). Marker 1.10.1 scores 76.1 and Mistral OCR 72.0 ([olmOCR bench](https://github.com/allenai/olmocr/tree/main/olmocr/bench)). The benchmark has a known blind spot: empty output passes its "text absent" tests ([LightOnOCR-2 card](https://huggingface.co/lightonai/LightOnOCR-2-1B)).

**ParseBench** covers about 2,000 enterprise pages and more than 167,000 rules across tables, charts, faithfulness, formatting and visual grounding. LlamaIndex built it, and the top method at launch was its own LlamaParse Agentic, at 84.88 ([ParseBench](https://arxiv.org/abs/2604.08538), [LlamaIndex blog](https://www.llamaindex.ai/blog/parsebench)). That conflict of interest argues for giving it less weight.

The gap between pipelines and VLMs comes mostly from tables and formulas. MinerU's own pipeline and VLM differ by 6.6 Overall points on OmniDocBench (86.47 vs 93.04). Most of it is formula CDM (83.07 vs 95.77) and table TEDS (81.88 vs 87.88); text edit distance is nearly even, 0.055 vs 0.045 ([OmniDocBench](https://github.com/opendatalab/OmniDocBench)).

A D-FINE + PDF.js design is therefore already competitive on text. Its ceiling depends on tables, formulas and reading order, which are exactly the parts the author left in Python or handled with a heuristic. No D-FINE pipeline has been scored on OmniDocBench or olmOCR-bench, so where this project would land is unknown.

### What actually runs in a browser today

| System | Type | Browser size | Runtime evidence | Accuracy evidence | License |
|---|---|---|---|---|---|
| avbiswas D-FINE-N | pixel detector | 8.2 MB fp16 | WebGPU, 164 ms for 20 regions | 0.652 DocLayNet test subset | Apache-2.0 ([card](https://huggingface.co/avbiswas/dfine-nano-doclaynet)) |
| onnx-community D-FINE-N / S (COCO) | pixel detector | 7.9 / 21.0 MB fp16 | Transformers.js 4.3.2 supports D-FINE | COCO only | Apache-2.0 ([HF](https://huggingface.co/onnx-community/dfine_n_coco-ONNX)) |
| PP-DocLayoutV3 | detector + reading order | ~60 MB | EmbedPDF on ORT WASM/WebGPU; fp16 WebGPU 7.3× CPU | no DocLayNet mAP; 94.50 OmniDocBench inside PaddleOCR-VL | Apache-2.0 ([EmbedPDF](https://v2.embedpdf.com/layout-analysis), [fp16 export](https://huggingface.co/stefanj0/PP-DocLayoutV3-FP16-ONNX)) |
| docling.rs (Heron + PP-OCR + TableFormer) | full pipeline in WASM | 68–172 MB layout, ~380 MB tables | fully client-side, experimental WebGPU | Heron 0.699 raw DocLayNet (17 classes) | Heron weights Apache-2.0; docling.rs license unchecked ([docling.rs](https://docling-project.github.io/docling.rs/), [Heron card](https://huggingface.co/docling-project/docling-layout-heron)) |
| Granite-Docling-258M | VLM | ~1.15 GB demo mix; ~400 MB at q4, with repetition risk | official WebGPU Space | table TEDS 0.97; no OmniDocBench | Apache-2.0 ([card](https://huggingface.co/ibm-granite/granite-docling-258M)) |
| TeleOCR-1.4B ONNX | VLM | 1.77 GB q4f16 | 65–90 tok/s on a Radeon 8060S iGPU | 96.91 OmniDocBench (original model) | Apache-2.0 ([TeleOCR-ONNX](https://huggingface.co/stefanj0/TeleOCR-ONNX)) |
| OCRia-nano-1 | 7-model CPU stack | ~30 MB (1.5 MB Latin-only) | WASM SIMD, single thread, 1–4 s per scanned page | 60.9 olmOCR-bench, 59.2 ParseBench-2 | modified RAIL-M, revenue-gated ([HF](https://huggingface.co/llamaindex/OCRia-nano-1)) |

The table hides an empty slot. Nobody has demonstrated a sub-500 MB browser system with a competitive OmniDocBench score. The smallest strong entries, OpenDoc-0.1B (90.67) and Dolphin-1.5 (0.3B, 86.52), have no demonstrated browser build ([OmniDocBench](https://github.com/opendatalab/OmniDocBench)).

VLMs resist shrinking in the browser because of their vision encoders. TeleOCR's port kept its 1.33 GB encoder in fp16, because an int4 test pushed normalized edit distance on a sample table to 0.12 ([TeleOCR-ONNX](https://huggingface.co/stefanj0/TeleOCR-ONNX)).

Three engineering lessons transfer directly. First, post-hoc fp16 conversion can fail on DETR-style layout models. One PP-DocLayoutV3 port had to re-export from PyTorch in half precision and constant-fold the graph to fix WebGPU partitioning ([PP-DocLayoutV3 fp16](https://huggingface.co/stefanj0/PP-DocLayoutV3-FP16-ONNX)). Second, docling.rs found that int8 RT-DETR graphs produce different detections on GPU, so it ships fp32 for its GPU path ([docling.rs](https://docling-project.github.io/docling.rs/)). Third, learned reading order has license traps. LayoutReader is CC-BY-NC-SA ([hantian/layoutreader](https://huggingface.co/hantian/layoutreader)), while PP-DocLayoutV3 emits a reading-order index per box straight from the detector ([PP-DocLayoutV3 fp16](https://huggingface.co/stefanj0/PP-DocLayoutV3-FP16-ONNX)). That makes PP-DocLayoutV3 the most browser-friendly learned option, and a serious alternative to D-FINE plus heuristics.

## About $100–$230 per run should clear the nano baselines

### The compute anchor

The author's own run is the best compute anchor available. 88,463 pages × 12 epochs in 3.2 hours works out to about **92 images per second for D-FINE-N at 1024 px on one A100 40GB**. The datacrunch billing screen implies about $1.85 per hour, so the whole v2 training cost roughly $6 ([docs/00_video_breakdown.md](../docs/00_video_breakdown.md)).

Nobody has published measured D-FINE throughput on an H100 or an RTX PRO 6000. The research notes extrapolate 100–160 img/s for D-FINE-N at 1024 on an H100, with the RTX PRO 6000 at 0.6–0.9× of that. A 500-iteration benchmark should replace those guesses before anyone budgets.

On those assumptions, a full run is 120 epochs of 75–90k sampled pages, or 9–11 million images. That takes 17–33 hours on one modern GPU. At the tracked $6.88 per hour for a p5.4xlarge (1× H100) in us-east-1, that is roughly **$115–$230** per run ([Vantage](https://instances.vantage.sh/aws/ec2/p5.4xlarge?region=us-east-1)). It is cheaper on g7e (RTX PRO 6000 Blackwell, 96 GB), which one third-party tracker lists at about $3.36 per hour for the 2xlarge ([Devzero](https://www.devzero.io/instances/aws/g7e.2xlarge)).

The 2xlarge has only 8 vCPUs, though. Decoding 1025 px PNGs and augmenting them will starve the GPU, so pick the 16–32 vCPU g7e sizes ([AWS G7e](https://aws.amazon.com/ec2/instance-types/g7e/)) or pre-resize the images to JPEG or memmaps.

A sweep of 10–20 short runs plus 2–3 full runs fits in about 60–150 GPU-hours, roughly $400–$1,000 on demand, and less on spot instances with resume. These are estimates, not quotes.

### The recipe, in priority order

**Step 1: fix evaluation before touching the model.** Score every candidate and every baseline with one script: pycocotools or faster-coco-eval on the **full 4,999-page test split**, a score threshold of about 0.001, up to 300 detections per page, one annotation per redundantly annotated page (as the DocLayNet paper did), and stretched 1024 px input. State the detection cap explicitly, because evaluators differ (Ultralytics validates with up to 300 detections ([Ultralytics val docs](https://docs.ultralytics.com/modes/val/))), and keep the threshold near zero, because post-processing alone can move a COCO score dramatically: Docling's Heron falls from 0.699 to 0.564 when its confidence filtering is applied ([Docling layout paper](https://arxiv.org/html/2509.11720)).

Re-scoring hantian's YOLO11s and YOLO26n and both avbiswas models this way resolves the val-versus-test conflict and yields honest targets. The realistic bar for a ≤4M-parameter model is about 0.76–0.77 on the full test split. *(Update after re-scoring in this repo: with pycocotools on the full test split, the public YOLO11s / YOLO26n score 0.7305 / 0.7269 and the author's YOLO11n 0.7320, versus 0.767 / 0.774 under Ultralytics' validator. On the COCO-API protocol the equivalent bar is therefore about 0.73, with the paper's YOLOv5x6 at 76.8 as the stretch; see `docs/05_benchmarks_and_targets.md`.)* Beating the paper's YOLOv5x6 (76.8) would be a genuine result.

**Step 2: train for the schedule D-FINE was designed for.** Run 72–132 epochs, not 12, with strong augmentation switched off for the final 8–12; at that switch the official solver reloads the best stage-1 checkpoint and restarts EMA at 0.9999 ([D-FINE det_solver](https://github.com/Peterande/D-FINE/blob/master/src/solver/det_solver.py)). Keep AdamW with the backbone learning rate at half the head rate, scale both linearly with batch size, and clip gradients at 0.1 ([D-FINE README](https://github.com/Peterande/D-FINE)). Train in bf16 or cast criterion inputs to fp32: under fp16 AMP, D-FINE computes its FGL and DDF losses in half precision, which inflated DDF from about 1.4 to 8.4 and produced NaN boxes ([issue #361](https://github.com/Peterande/D-FINE/issues/361)). For 1024 input, change the Resize ops, `collate_fn.base_size` and `eval_spatial_size` together, because exported anchors and positional embeddings are precomputed from `eval_spatial_size` ([D-FINE README](https://github.com/Peterande/D-FINE)).

**Step 3: pick the variant by license and by small-object needs.**

| Candidate | License | Notes |
|---|---|---|
| D-FINE-N | Apache-2.0 | the current model; no Objects365 checkpoint at N size (the maintainer says pretraining N "has not been attempted"), so it starts from COCO weights ([issue #346](https://github.com/Peterande/D-FINE/issues/346)) |
| DEIM-D-FINE-N | Apache-2.0 | same graph; Dense O2O, the MAL loss and FlatCosine add +0.2 COCO AP and +1.6 AP_small ([DEIM paper](https://arxiv.org/html/2412.04234)), so the browser pipeline stays unchanged |
| D-FINE-S | Apache-2.0 | adds the stride-8 level footnotes need, at about 21 MB fp16 ([onnx-community dfine_s](https://huggingface.co/api/models/onnx-community/dfine_s_coco-ONNX?blobs=true)) |
| DEIMv2-N | non-commercial | no gain over DEIM-N ([DEIMv2 LICENSE](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/main/LICENSE.md)) |
| YOLO26n | AGPL-3.0 | strongest public nano (0.774 in hantian's table) and exports NMS-free, but Ultralytics' AGPL covers trained weights ([Ultralytics license](https://www.ultralytics.com/license)); fine for an open-source hobby demo, a problem for anything closed |

D-FINE-S is the best balance between the stride-8 accuracy gain and the size budget. Even at 21 MB it is far smaller than the 60–172 MB browser alternatives.

**Step 4: make augmentation and sampling document-aware.** Keep vertical flips off, because they swap headers and footers, and treat horizontal flips as an ablation, since Docling's Heron and hantian's YOLO runs both used them ([Docling layout paper](https://arxiv.org/html/2509.11720)). Pad zoom-out with white instead of black, lower the IoU-crop probability so paragraphs aren't cut mid-element, and add mild scan degradation to a minority of samples. Replace blind 3× duplication with LVIS repeat-factor sampling, which repeats each page max(1, √(t/f_c)) times, where f_c is the fraction of training pages containing class c, maximised over the classes on the page. On LVIS this lifted rare-class AP from 3.2 to 13.4 at a cost of 0.6 AP on frequent classes ([LVIS paper](https://arxiv.org/pdf/1908.03195)). None of these choices has a DocLayNet-specific ablation, so each deserves a short run.

**Step 5: spend the remaining budget on data, where the documented effects are largest.** Docling filtered DocLayNet into a "canonical" subset and reported a 7.5–8.4% mAP gain from label cleaning alone, bigger than any of its model-size differences, though that was measured on a cleaned test set, so part of the gain reflects test-label noise rather than better models ([Docling layout paper](https://arxiv.org/html/2509.11720)). Pseudo-labels are the cheapest way to add scale. PP-DocLayout labelled unlabelled pages with its large RT-DETR-L, keeping boxes above per-class thresholds tuned for F1, and its 1.21M-parameter student gained 3.7–4.7 mAP@0.5 ([PP-DocLayout](https://arxiv.org/html/2503.17213v1)). The same method fits this project: run Docling's Apache-2.0 heron-101 over a permissively licensed PDF corpus, then finish with a fine-tune on real DocLayNet labels only. Synthetic pretraining on DocSynth-300K added 2.6 mAP for DocLayout-YOLO, but that corpus derives from the non-commercial M6Doc, so its license is a risk ([DocLayout-YOLO](https://arxiv.org/html/2410.12628v1)).

**Step 6: close the end-to-end gaps that mAP never sees.** Tune per-class thresholds on validation, add the text-coverage fallback, and replace the naive sort with XY-cut, or with tagged-PDF order when the PDF has one. Give tables their own path: PDF.js text clustering for digital tables, and Table Transformer ONNX or Granite-Docling's OTSL prompt for hard ones, where Granite reports 0.97 TEDS ([Granite-Docling card](https://huggingface.co/ibm-granite/granite-docling-258M)). Run OCR only on pages without a text layer. Then score the whole system on DocLayNet's own test PDFs and on olmOCR-bench, which ships PDFs and accepts plain Markdown output ([olmOCR bench](https://github.com/allenai/olmocr/tree/main/olmocr/bench)). Marker's 76.1 on olmOCR-bench and MinerU-Pipeline's 86.47 on OmniDocBench are sensible first targets.

## OCRia-nano-1 solves the same problem from the text side

OCRia-nano-1, which LlamaIndex announced on November 23, 2026, is neither a VLM nor a single model. It is **seven small models, 8.1M parameters in total**, running inside LiteParse ([blog](https://www.llamaindex.ai/blog/introducing-ocria-nano-1), [technical report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)):

| Component | Parameters | Role |
|---|---|---|
| Text-line detector | 82k | DBNet-family segmentation of text lines |
| Script router | 39k | picks the script family and flags upside-down lines |
| Four CTC line recognizers | 0.7–1.3M each | convolution-only; Latin, world scripts, RTL and CJK |
| LayoutNet | 4.27M | the core: table structure and layout classes |

LayoutNet is a 6-layer, width-256 transformer over **text units**: runs of text from the PDF text layer (via PDFium) or from OCR, split wherever a cell or block boundary could fall. A small strided CNN over a greyscale screenshot adds visual context. Its node heads predict whether a unit is in a table or a header. Its pair heads predict whether two units share a table, row, column, cell or block, and a class head assigns one of 13 block classes. Tables come from clustering the same-table graph; blocks are connected components of the same-block graph ([technical report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)).

Every component was trained from scratch with supervised learning. The main label source was distillation from LlamaIndex's 4B OCRia-1, a Qwen3.5-4B fine-tune that scores 87.0 on ParseBench-2. Further labels came from PDF text layers, synthetic Wikipedia renders in 47 languages, and permissive human-labelled sets (HierText, GNHK, CORD, CORU, CATMuS) ([technical report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)).

Two filters protected label quality. An agreement filter kept a line only if an independent reader (PP-OCRv6 or Tesseract) matched it within a character error rate of 0.15. A decontamination pass removed overlap with ParseBench, OmniParseBench, olmOCR-bench and others, using file hashes and 8-word shingles ([technical report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)).

LayoutNet learned from about 49k pages, labelled by grounding OCRia-1's HTML tables and layout blocks onto text units through word-box overlap. The report gives **no GPU hours, hardware or epoch counts**. Its ablations show LayoutNet gaining nothing from 4.3M to 11.6M parameters and the detector gaining nothing from 0.08M to 1.48M, and the authors say future gains will come from data, not size ([technical report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)).

On LlamaIndex's own runs, OCRia-nano-1 scores ([technical report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)):

| Benchmark | OCRia-nano-1 | Indra | Marker (fast) |
|---|---|---|---|
| ParseBench-2 | **59.2** | 55.1 | 52.5 |
| olmOCR-bench | **60.9** | 60.8 | 60.8 |
| OmniParseBench | 74.8 | — | — |

It runs at 27.8 pages per second across 16 vCPUs, or 426 ms per page on one core ([blog](https://www.llamaindex.ai/blog/introducing-ocria-nano-1)). It sits far below GPU parsers (OCRia-1 at 87.0 and Chandra 2 at 78.9 on ParseBench-2) and reports no OmniDocBench number.

Its "Marker (fast)" figure of 60.8 on olmOCR-bench is far below the 76.1 that AllenAI's leaderboard lists for Marker 1.10.1 ([olmOCR bench](https://github.com/allenai/olmocr/tree/main/olmocr/bench)). The configurations evidently differ, which is another reason to rerun baselines yourself.

The most useful result for a browser-parser builder is the stage ablation on ParseBench-2 ([technical report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)):

| Configuration | ParseBench-2 |
|---|---|
| Text layer only | 46.3 |
| Text layer + LayoutNet, no OCR | 53.7 |
| OCR, no LayoutNet | 51.2 |
| Full release | 59.2 |

Most of the gain comes from the structure model, not from OCR.

So does it do the same thing as the D-FINE project? It shares the philosophy: native text first, OCR only where text is missing, then layout and tables, then Markdown. The mechanism differs sharply:

| | avbiswas D-FINE pipeline | OCRia-nano-1 |
|---|---|---|
| Structure input | page pixels | text units plus a small image branch |
| Structure output | class boxes for any region, including text-free figures | classes and groupings for text only; charts kept as images |
| Table cells | needs a separate model or a VLM | predicted directly in the same pass |
| OCR | Granite-Docling VLM on crops (Python in the demo) | detector plus tiny CTC recognizers; plain text only, no scanned math |
| Browser path | WebGPU, 8.2 MB | tract in WASM SIMD, single-threaded CPU, ~30 MB, 1–4 s per scanned page |
| License | Apache-2.0 | modified Open RAIL-M: barred above $2M revenue or $2M funding, and for any LlamaParse competitor at any size |

Sources: [technical report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf), [LiteParse WASM README](https://github.com/run-llama/liteparse/blob/main/packages/wasm/README.md), [LICENSE](https://huggingface.co/llamaindex/OCRia-nano-1/blob/main/LICENSE).

The license also counts ports of its code as derivatives, so re-implementing the inference code does not escape it. For a product, OCRia-nano-1 is a design reference, not a component.

## Conclusion

Detector architecture is the least important of the levers this research turned up. YOLO generations differ by 0.02–0.04 at nano scale, and DEIM adds 0.2 COCO AP. Training budget, evaluation hygiene and label quality each move the number more. The video's D-FINE-N trained for about a tenth of D-FINE's intended schedule and was scored on a mismatched split. Its 9–11 point deficit is not evidence that DETRs are worse at documents. It reflects an under-trained, mis-measured model, which tens to a couple of hundred dollars of GPU time can fix.

The bigger lesson is that layout mAP is the wrong finish line: OmniDocBench's pipeline-versus-VLM gap lives in tables and formulas, OCRia-nano-1's largest gain came from relating text units rather than better pixels, and the author's own demo lost an author line to a confidence threshold that mAP never penalises. The most promising browser design therefore combines both philosophies: a small Apache-2.0 pixel detector for regions and figures (D-FINE-S at about 21 MB, or PP-DocLayoutV3 for built-in reading order), a text-unit relation model over PDF.js items for tables and reading order, a VLM reserved for table, formula and scanned crops, and end-to-end scoring on DocLayNet's bundled test PDFs and olmOCR-bench. Nobody has published that combination with a benchmark score, so the opening is available to a single hobbyist.
