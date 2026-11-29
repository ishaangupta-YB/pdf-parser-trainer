# 03. Implementation plan: a browser PDF → Markdown parser that beats the video's baselines

Read first: `00_video_breakdown.md` (what the author did), `01_verified_model_facts.md` (what we checked by running it), `reports/Browser PDF layout parser research.md` (cited landscape). Code: `implementation/dfine_doclaynet/`.

---

## 0. Reality check before planning

Your stated goal is "one of the best accuracy and quality PDF parsers which can run smoothly in browser". The two halves pull against each other, and the plan only works if that is explicit:

1. **The absolute top of end-to-end parsing is held by 0.9 to 1.4B-parameter VLMs** (OmniDocBench v1.6 ~96 to 97, olmOCR-bench ~86 to 88). In a browser those cost 1 to 2 GB of downloads, and their vision encoders lose accuracy when quantised hard. A detector + text-layer pipeline will not match them on tables, formulas, or old scans. MinerU's own pipeline vs VLM gap is 86.5 vs 93.0, almost all from tables and formulas.
2. **What a pipeline *can* win**: speed (tens of ms per page), exact text on digital PDFs (no hallucination), bounding boxes for every element, tiny downloads, and privacy. On text accuracy alone the pipeline is already close to VLMs (MinerU text edit distance 0.055 vs 0.045).
3. **So "best" has to be defined per axis.** This plan targets: best-in-class layout detection under ~25 MB, best-in-class end-to-end quality for *digital* PDFs at sub-100 ms/page, and an on-demand VLM path for tables/scans where quality matters more than download size.
4. **The video's results are weaker than presented.** D-FINE-N scored 0.652 on its own 2,500-page test subset (0.70 was validation), about 11 points behind the author's YOLO11n on the same pages. The good news: the cause is mostly a 12-epoch schedule and mismatched evaluation, both fixable. It is not evidence that DETRs are bad at documents.

Weakest assumption in the plan, stated up front: all GPU-hour estimates are extrapolated from one data point (the author's ~92 img/s on an A100 40GB, derived from 88,463 pages × 12 epochs in 3.2 h). Phase 1 replaces them with a measured benchmark before any money is spent on long runs.

---

## Phase map

| Phase | What | GPU | Exit criterion |
|---|---|---|---|
| 0 | Environment, run the author's model, one evaluator for everything | none / laptop | author's model re-scored with our evaluator on the card's subset and on the full test split |
| 1 | Full data pipeline, dataset statistics, throughput benchmark | ~2 h | measured img/s on your GPU for N and S at 1024; class-page counts; 88,463 puzzle resolved |
| 2 | Reproduce the video's v2 run exactly | ~4 h | val ≈ 0.70 and test-subset ≈ 0.652 (±0.01) → our training code is at parity |
| 3 | Improved D-FINE-N recipe (ablation ladder + one long run) | ~60 to 100 h | ≥ 0.73 mAP50-95 on the **full** test split at 3.7M params (ties the public YOLOs on our evaluator) |
| 4 | D-FINE-S (adds stride-8) and DEIM variant | ~40 to 80 h | ≥ 0.75 full test (stretch 0.77), ≤ 25 MB fp16 |
| 5 | Data: label cleaning, pseudo-labels, distillation | ~80 to 150 h | +2 to 4 points over Phase 4 on full test |
| 6 | Browser runtime for the detector | none | WebGPU < 100 ms/page (N) on a mid-range GPU; fp16 drop ≤ 0.005 mAP |
| 7 | PDF → Markdown assembly + end-to-end evaluator on DocLayNet PDFs | none | no text loss on digital PDFs; reading-order and assignment metrics beat the video's heuristic |
| 8 | Tables, formulas, scanned pages (lazy-loaded models) | small | table TEDS and scanned-page support measured |
| 9 | Public end-to-end benchmarks | none | olmOCR-bench score; DocLayNet-e2e score; honest comparison table |
| 10 | Stretch: text-unit relation model (OCRia-style) for reading order + tables | ~20 to 50 h | measurable gain over Phase 7/8 heuristics |

Phases 6 and 7 can start as soon as Phase 2 produces any checkpoint (or with the author's weights). They do not depend on Phases 3 to 5.

---

## Phase 0: environment and one evaluator (laptop, 1 to 2 days)

Goal: be able to score *any* model the same way.

Tasks
1. `pip install -r implementation/dfine_doclaynet/requirements.txt` (tested: torch 2.15, transformers 5.24.1, onnxruntime 1.32.0).
2. Prepare the author's test subset and score his model:
   ```bash
   cd implementation/dfine_doclaynet/src
   python prepare_doclaynet.py --out ../data/doclaynet_t024 --splits test --shards 0,2,4 --save-pdf-splits test
   python evaluate.py --weights avbiswas/dfine-nano-doclaynet --coco ../data/doclaynet_t024/test.json --images ../data/doclaynet_t024/test/images --mode topk
   python evaluate.py ... --mode max
   ```
   This is running in this repo's sandbox now; results go to `docs/05_benchmarks_and_targets.md`.
3. Write `src/eval_yolo.py`: run Ultralytics models (hantian YOLO11s / YOLO26n, avbiswas YOLO11n) at imgsz 1024 with conf 0.001, convert to COCO results (class id + 1, xywh in 1025-px space), score with the *same* `evaluate.py` scorer. Box counts already show hantian's table is on the test split (`01_verified_model_facts.md` §8); re-scoring gives baselines on *our* evaluator. (AGPL is fine for local evaluation.)
4. Score all of them on the **full 4,999-page test split** too.

Exit: a table in `05_benchmarks_and_targets.md` with every baseline on one protocol.

Why first: the video's headline comparison mixed val, test, and two evaluators. Every later decision depends on honest numbers.

---

## Phase 1: full data pipeline and measured throughput (~2 GPU-hours)

Tasks
1. Prepare all splits (~40 GB Parquet download, JPEG q95 output; use `--delete-shards` to cap disk):
   ```bash
   python prepare_doclaynet.py --out ../data/doclaynet --splits train validation test --save-pdf-splits validation test --delete-shards
   ```
2. Dataset stats script: pages per class per split, instances per class, box size distributions (fraction of boxes < 16 px tall at 1024: these motivate stride 8), landscape page share.
3. Resolve the 88,463 puzzle: count train pages containing {Footnote, Formula, Title} vs {Footnote, Formula, Title, Table}; whichever gives 69,375 + 2·n = 88,463 is what the author actually ran.
4. **Throughput benchmark** (500 iterations each) on your actual instance: D-FINE-N and D-FINE-S at 1024, batch 16/32/64, bf16, workers 8/16/32, with and without `torch.compile`. Record img/s and GPU utilisation. If GPU util < 80%, the dataloader is the bottleneck: pre-resize to 1024 JPEG (already done by `prepare_doclaynet.py`), raise workers, consider DALI.
5. Pick the instance. Rough guide from the research (on-demand us-east-1, third-party trackers, Nov 2026): p5.4xlarge 1× H100 ≈ $6.88/h; g7e (RTX PRO 6000 Blackwell 96 GB) ≈ $3.36/h for the 2xlarge, but it has only 8 vCPUs, so prefer the 4xlarge+ sizes; g6e.xlarge 1× L40S ≈ $1.86/h. For a 3.7M-param model the cheapest GPU that is not CPU-starved usually wins on cost.

Exit: measured img/s → replace every estimate in this plan.

---

## Phase 2: reproduce the video exactly (~4 GPU-hours)

```bash
python train.py --config ../configs/repro_author.yaml
python evaluate.py --weights ../runs/repro_author/best --coco ../data/doclaynet_t024/test.json --images ../data/doclaynet_t024/test/images
```

`configs/repro_author.yaml` encodes everything visible in the video (init from `ustc-community/dfine-nano-coco`, 1024 px, 12 epochs, rare pages 3×) and flags everything that was not shown (LR, warm-up, EMA, batch on the A100) as `[UNSPECIFIED]`.

Exit: within ±0.01 of the author's released weights on our evaluator: full val 0.6766, test subset 0.6512, full test 0.6596 (the video's on-screen "~0.70 val" does not reproduce with our evaluator). If we land well above or below, the unspecified knobs matter and we learn which. Either way, our trainer is now calibrated against a known result.

Learning goal: watch the five loss families (`loss_vfl/bbox/giou/fgl/ddf_sum` in `log.jsonl`) and the per-class AP move.

---

## Phase 3: a much better D-FINE-N (~60 to 100 GPU-hours)

Same 3.7M-param model, better training. Run short ablations (24 epochs each, ~3 to 5 h each if throughput is ~100 to 150 img/s) changing one knob at a time from `configs/improved_n.yaml`, then one long run with the winners.

| # | Knob | Values | Why |
|---|---|---|---|
| A | schedule | 12 → 72 → 120 epochs, aug stop last ~10% | official N custom config is 220 epochs; author's val curve still rising at 12 |
| B | sampler | author 3× vs LVIS RFS t ∈ {0.1, 0.2, 0.3} | RFS raised rare-class AP 3.2 → 13.4 on LVIS; 3× duplicates whole pages |
| C | augmentation | none vs document-safe set (white zoom-out, photometric, blur, JPEG, grayscale) | robustness for real-world/scanned PDFs |
| D | horizontal flip | 0 vs 0.5 | Heron and hantian YOLO used it; mirrored text is unnatural, so test it |
| E | multi-scale | off vs 832 to 1216 | official recipe trains at 0.75 to 1.25× |
| F | backbone BN | frozen (HF default) vs trainable (official N) | official N config uses `freeze_norm False` |
| G | LR | 2e-4, 4e-4, 8e-4 (backbone 0.5×) | official N is 8e-4 at batch 128 |
| H | resolution | 1024 vs 1280 | small boxes (footnotes, page numbers); costs ~1.6× compute and browser latency |

Rules: bf16 not fp16 (D-FINE issue #361: fp16 corrupts FGL/DDF), clip 0.1, EMA 0.9999, evaluate EMA weights, report full-test mAP only for the final model (select on val).

Also train, as a *control*, YOLO26n with Ultralytics at 1024 using the same RFS/aug policy. It is the strongest public nano (0.774 in hantian's table, full test split per our box-count check) and is NMS-free with a `(1, 300, 6)` ONNX output. AGPL-3.0 covers code and trained weights: fine for an open-source hobby demo, a problem for anything closed. Its purpose here is to tell us whether a gap is "D-FINE" or "our recipe".

Optional: DEIM-D-FINE-N (Apache-2.0, same inference graph, +0.2 COCO AP, +1.6 AP-small) via the official DEIM repo. Same ONNX → zero browser changes.

Exit: ≥ 0.73 on the full test split with our evaluator (ties YOLO11n 0.7320 / YOLO11s 0.7305 / YOLO26n 0.7269 measured the same way, `05_benchmarks_and_targets.md`). Stretch: ≥ 0.75.

---

## Phase 4: D-FINE-S and the small-object problem (~40 to 80 GPU-hours)

D-FINE-N has no stride-8 map, which caps small-object AP (COCO AP-small 22.9 vs AP-large 62.1). Footnotes, page numbers, and single-line captions are small. D-FINE-S adds stride 8 at ~21 MB fp16, still far below the 60 to 170 MB of other browser layout models.

Tasks: port the Phase 3 winning recipe to `ustc-community/dfine-small-coco` (or the obj2coco variant; note Objects365-derived weights are not commercially cleared), 1024 px, same ablation shortcuts. Compare per-class AP on small classes.

Exit: ≥ 0.75 full test; stretch ≥ 0.77 (above the DocLayNet paper's YOLOv5x6 76.8, same COCO-API protocol), ≤ 25 MB fp16. Watch AP-small: the author's N is 0.41 vs 0.54 to 0.58 for the YOLOs.

Browser policy afterwards: ship N by default (fastest), S as a "high quality" toggle.

---

## Phase 5: data beats architecture (~80 to 150 GPU-hours)

The research is consistent: label quality and data scale move DocLayNet numbers more than model choice (Docling reports +7.5 to 8.4% from label cleaning; PP-DocLayout's 1.2M student gained 3.7 to 4.7 mAP50 from pseudo-labels; DocLayout-YOLO +2.6 from synthetic pretraining).

Tasks
1. **Teacher**: train D-FINE-L or X at 1024 on DocLayNet with the Phase 3 recipe (or use Docling `heron-101`, Apache-2.0, 17 classes mapped down to our 11; check the mapping carefully).
2. **Label audit**: run the teacher over train; flag disagreements (high-confidence predictions with no GT, GT with no prediction, class confusions) and review the worst ~1 to 2k pages in FiftyOne (`evaluate_detections`, mistakenness). Fix or drop. Keep test untouched.
3. **Pseudo-labels**: render a permissively licensed PDF corpus (verify licenses per source; arXiv papers carry per-paper licenses, so filter to CC-BY/CC0), label with the teacher using per-class thresholds tuned for F1 on val, and pretrain the student on DocLayNet + pseudo-labels, then fine-tune on DocLayNet only.
4. **Distillation**: optionally add logit/box distillation from teacher to student during fine-tuning.
5. Avoid DocSynth-300K for anything beyond experiments: it derives from M6Doc, which is non-commercial / no-derivatives.

Exit: +2 to 4 points over Phase 4 on the full test split.

---

## Phase 6: browser runtime for the detector (no GPU)

Tasks
1. Export with `src/export_onnx.py` (opset 17; deep-copies the model and uses `onnxruntime.transformers.float16`, see the pitfalls in `01_verified_model_facts.md` §7). Re-run `evaluate.py --onnx` on fp32 and fp16; accept fp16 only if the drop is ≤ 0.005. Try int8/q4f16 too but expect WebGPU int8 surprises (docling.rs ships fp32 on GPU because int8 RT-DETR differed there).
2. Web worker + onnxruntime-web (1.31.x at the time of writing), `executionProviders: ["webgpu", "wasm"]`. Serve with COOP/COEP headers so the WASM fallback is multithreaded.
3. Turn on verbose logging to see which nodes fall back to CPU. Expect `TopK` (not in the 1.31.1 WebGPU op table). If the fallback is expensive, split the graph or move query selection into a small separate session.
4. Preprocessing in JS must equal Python: render page → stretch to 1024×1024 → RGB float32 /255, NCHW. Write a golden test: same page, Python vs browser, compare matched detections.
5. Latency budget per page on a mid-range GPU: render ≤ 50 ms, detector ≤ 50 ms (N), text + assembly ≤ 30 ms.

Exit: < 100 ms/page end to end for digital pages with N; golden test passes.

---

## Phase 7: PDF → Markdown assembly and an end-to-end metric (no GPU)

This is where the video was weakest and where users feel quality.

Tasks
1. **Text extraction** with pdfjs-dist 6.x `getTextContent()`; map item transforms with `Util.transform(viewport.transform, item.transform)` (v6 `Util.applyTransform` now mutates in place, a breaking change). Handle ligatures, hyphenation at line ends, rotated text.
2. **Assignment**: each text item → box with max overlap. **Coverage fallback**: any item not covered by a kept box is re-attached (lower the threshold locally, or emit as Text), so a digital PDF never loses words (fixes the ResNet author-line drop).
3. **Per-class thresholds** tuned on val (instead of the global 0.50), plus class-pair NMS for duplicate boxes (top-k post-processing can emit the same box twice with different labels).
4. **Reading order**: tagged-PDF structure tree when present → else recursive XY-cut with column detection → line order inside regions by baseline. Unit tests on known pages (ResNet authors must come out "Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun").
5. **Markdown rules** per class (Title `#`, Section-header `##` with numbering-based depth, List-item `-`, Caption italic, Footnote at end, Page-header/footer dropped by default, Picture placeholder, Formula `$$`).
6. **End-to-end evaluator** using DocLayNet-v1.2's bundled single-page PDFs and ground-truth `pdf_cells` (we verified both are in the Parquet): metrics = (a) text-cell → class assignment accuracy, (b) reading-order agreement (Kendall tau over regions, with GT order from DocLayNet where available, else from tagged PDFs), (c) dropped-text rate. This runs the exact browser logic in Python/Node on 4,999 official test pages.

Exit: dropped-text rate ≈ 0 on digital pages; assignment and order metrics beat the video-style heuristic on the same pages.

---

## Phase 8: tables, formulas, scanned pages (lazy-loaded)

Principle: the 8 to 21 MB detector is always loaded; heavy models load only when a page needs them.

| Need | Default path | Heavy path (on demand) |
|---|---|---|
| Digital table | cluster PDF.js items into rows (y) and columns (x gaps + ruling lines from the operator list) | Table Transformer ONNX (Transformers.js) or Granite-Docling `Convert table to OTSL.` on the crop |
| Formula | text layer if it has usable glyphs | Granite-Docling formula prompt, or a small LaTeX OCR (texify / Texo ONNX) |
| Scanned page (0 text items) | PP-OCRv5 ONNX (paddleocr-js / ppu-paddle-ocr) on detected text regions | Granite-Docling full page |
| Picture | placeholder + caption | none |

Granite-Docling in the browser: IBM's demo loads ~1.15 GB (fp16 embeddings, fp32 vision encoder and decoder). The q4 decoder (~105 MB) "sometimes runs into repetition issues" per IBM's own code. Measure TEDS on PubTabNet/FinTabNet crops for each quantisation before choosing.

Exit: table TEDS and scanned-page CER reported on fixed test sets; Markdown tables render correctly.

---

## Phase 9: public end-to-end benchmarks

1. **olmOCR-bench** (ODC-BY, ships PDFs, scores plain Markdown with unit tests): run the full pipeline. First targets: beat OCRia-nano-1 (60.9, vendor-run) and Marker-fast-as-measured-by-LlamaIndex (60.8); then aim at Marker 1.10.1 (76.1 on AllenAI's board). Note its blind spot: empty output passes "text absent" tests, so also report per-category scores.
2. **DocLayNet-e2e** (our Phase 7 evaluator) on all 4,999 test PDFs.
3. **OmniDocBench v1.6**: research-only license, and we have not confirmed it ships PDFs (a text-layer pipeline needs them). Use image-only mode with OCR if not; report as a secondary number.
4. Publish one comparison table, one protocol, all baselines re-run where possible.

Honest expectation: a pure detector + text-layer pipeline will score well on clean digital categories and poorly on old scans and dense math; the lazy VLM path is what lifts the overall number.

---

## Phase 10 (stretch): learn structure over text, not pixels

Motivated by OCRia-nano-1's ablation (text layer 46.3 → +LayoutNet 53.7 on ParseBench-2; bigger OCR added ≤ 0.9).

Build a small transformer (~2 to 5M params) whose tokens are PDF.js text items (box, font size, font name hash, text embedding of a few chars) plus the D-FINE region each falls in, with heads for: next-item reading order (pairwise ranking), same-row / same-column / same-cell for table items, and region class refinement. Supervision: DocLayNet `pdf_cells` (region membership, class), PubTables-1M (cell structure, CDLA-Permissive), tagged PDFs (order). Export to ONNX (~5 to 20 MB). This is the most original part of the project: nobody has published a D-FINE + text-relation browser pipeline with benchmark numbers.

---

## Budget summary (estimates, replace after Phase 1)

| Phase | GPU-hours | ~Cost @ $3.4 to $6.9/h |
|---|---|---|
| 1 benchmark | 2 | $7 to $14 |
| 2 reproduction | 4 | $14 to $28 |
| 3 ablations + long N run | 60 to 100 | $200 to $690 |
| 4 S runs | 40 to 80 | $140 to $550 |
| 5 teacher + pseudo-labels + student | 80 to 150 | $270 to $1,035 |
| 10 relation model | 20 to 50 | $70 to $345 |
| **Total** | **~200 to 390** | **~$700 to $2,700** |

Use spot instances with checkpoint/resume for Phases 3 to 5. The ablations are where money is wasted; cut any knob whose 24-epoch result is within noise (±0.003).

## Risks and how we will notice

| Risk | Signal | Mitigation |
|---|---|---|
| Dataloader-bound training | GPU util < 80% in Phase 1 | pre-resized JPEG (done), more vCPUs, DALI |
| fp16 training instability | `loss_ddf_sum` jumps, NaN boxes | bf16 (default in our trainer) |
| Val/test gap | val improves, test-subset flat | select on val, test once per phase |
| Overfitting repeated pages | train loss ↓, rare-class val AP ↓ | RFS instead of 3×, aug |
| WebGPU op fallbacks | latency ≫ CPU estimate | verbose logs, graph split |
| fp16 drift on new checkpoints | `evaluate.py --onnx` drop > 0.005 | ship fp32 or re-export from `.half()` model |
| License contamination | any AGPL / NC weights or data in the shipped path | keep YOLO/DocSynth/LayoutReader as experiments only |
