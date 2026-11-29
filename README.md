# pdf-parser-trainer

A learning project: build a high-accuracy PDF → Markdown parser that runs entirely in the browser. It starts by reproducing the "In-Browser PDF to Markdown (Layout detection with D-FINE)" project from Avishek Biswas's CV-projects video (Neural Breakdown with AVB), then improves on it.

## Read in this order

| # | Document | What you get |
|---|---|---|
| 1 | [`docs/00_video_breakdown.md`](docs/00_video_breakdown.md) | Frame-accurate breakdown: every command, code snippet, number, and what the video glosses over |
| 2 | [`docs/00a_video_transcript.md`](docs/00a_video_transcript.md) | Full transcript with on-screen cues |
| 3 | [`docs/02_concepts_explained.md`](docs/02_concepts_explained.md) | DETR → RT-DETR → D-FINE, Hungarian matching, mAP, ONNX/WebGPU, reading order, OTSL, explained from scratch |
| 4 | [`docs/01_verified_model_facts.md`](docs/01_verified_model_facts.md) | What we confirmed by *running* the author's model, ONNX, and the dataset (incl. export bugs found) |
| 5 | [`reports/Browser PDF layout parser research.md`](reports/Browser%20PDF%20layout%20parser%20research.md) | Cited research report: baselines, SOTA, browser stack, training recipe, OCRia-nano-1 |
| 6 | [`docs/03_implementation_plan.md`](docs/03_implementation_plan.md) | **The phase-wise plan** (Phase 0 to 10) with exit criteria, budgets, risks |
| 7 | [`docs/04_ocria_nano_1.md`](docs/04_ocria_nano_1.md) | LlamaIndex OCRia-nano-1: what it is, how it was trained, how it differs |
| 8 | [`docs/05_benchmarks_and_targets.md`](docs/05_benchmarks_and_targets.md) | One-protocol baseline table (re-scored here) and the numbers to beat |
| 9 | [`docs/06_aws_runbook.md`](docs/06_aws_runbook.md) | AWS setup, Claude Code supervising the GPU runs, and whether karpathy/autoresearch fits |

## Code

| Path | What |
|---|---|
| [`implementation/dfine_doclaynet/`](implementation/dfine_doclaynet/) | Citation-anchored (paper2code style) data prep, training, evaluation (PyTorch, ONNX, YOLO) and ONNX export for D-FINE on DocLayNet. Smoke-tested on CPU. |
| [`web/`](web/) | In-browser parser starter: PDF.js 6 + onnxruntime-web 1.31.1 + coverage-safe text assignment + column-aware reading order → Markdown, with a headless-Chromium golden test |
| [`tools/verify/`](tools/verify/) | Scripts used to verify the author's released model and ONNX |
| [`research_notes/`](research_notes/) | Raw cited notes from six parallel research threads |

## Headline findings so far

- The video's "0.70 vs 0.74 baseline" mixes validation and test numbers from two different evaluators. Re-scored here with one evaluator on the model card's 2,500-page test subset, the author's D-FINE-N gets **0.6512 mAP50-95** (card: 0.652), and **0.6596 on the full 4,999-page test split**. By document type it ranges from 0.48 (financial reports) to 0.80 (scientific articles).
- On that same full test split and evaluator, the public YOLO11s scores 0.7305, the author's YOLO11n 0.7320, and YOLO26n 0.7269: D-FINE-N trails by ~7 points, mostly on small objects (AP-small 0.41 vs 0.54 to 0.58). The same YOLO weights score 3.7 to 4.7 points higher under Ultralytics' own validator, so never mix the two.
- The author's fp16 ONNX is faithful (−0.0013 mAP vs PyTorch). On current torch, `torch.onnx.export` leaves the model in train mode afterwards and `onnxconverter-common` fp16 produces an invalid graph; both are handled in our export script.
- The video's demo drops text (middle authors scored 0.43 < 0.50 threshold) and orders it wrongly. The `web/` starter fixes both and asserts it in a test.
- The biggest wins available are training length (12 epochs vs D-FINE's 72 to 220), honest evaluation, class-balanced sampling, label quality, and a stride-8 model (D-FINE-S), not a new architecture.

## Branch

`main` holds the merged work. Feature work happens on short-lived branches merged into `main`.
