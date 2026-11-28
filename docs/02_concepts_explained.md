# 02. Concepts explained, from PDF bytes to Markdown

Learning companion to the video. Each section says what the video showed, what actually happens, and where to read the code. Numbers marked [VERIFIED] were checked by running code in this repo (`docs/01_verified_model_facts.md`).

---

## 1. Why a PDF needs a vision model at all

A PDF page is a program. The content stream says "select font F65 at 14.3 pt, move to (153.4, 675.1), show glyphs `Deep`, kern −250, `Residual`...". There is no "this is a title", no "this table has 4 columns", no reading order. Text may even be drawn in a random order.

So for a *digital* PDF the text is free, and the job is **structure**:
1. Which regions exist and what they are (title, paragraph, table, figure, footer...): **layout detection**.
2. In which order a human reads them: **reading order**.
3. For tables, which text goes in which cell: **table structure recognition**.
4. For pages with no text layer (scans): **OCR**.

The video solves (1) with a learned detector, (2) with a heuristic, (4) and partly (3) with a VLM in Python only.

## 2. Layout detection as object detection

Input: a page image. Output: a set of `(box, class, score)`. Exactly like detecting cars and people, except:
- Boxes are axis-aligned rectangles and many are long thin strips (a single footer line is ~1000×12 px).
- Classes are semantic and partly ambiguous (a bold line may be Section-header or Text; humans agree only ~82 to 83 mAP on DocLayNet).
- Geometry matters: a header at the top and a footer at the bottom look alike, so vertical flips are forbidden.

DocLayNet's 11 classes: Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture, Section-header, Table, Text, Title.

## 3. DETR in one page (the idea under RT-DETR and D-FINE)

Classic detectors (YOLO, Faster R-CNN) predict thousands of overlapping candidate boxes and then delete duplicates with **NMS** (non-maximum suppression), a hand-written rule.

**DETR** (2020) instead keeps a fixed set of **N queries** (300 in D-FINE). Each query is a learned vector that, after a transformer decoder, outputs one box and one class distribution. Training uses **Hungarian matching**: build a cost matrix between the 300 predictions and the G ground-truth boxes (cost = class cost + L1 box cost + GIoU cost; D-FINE weights 2 / 5 / 2 [VERIFIED config]), solve the optimal one-to-one assignment, and apply losses only on matched pairs; unmatched queries are pushed toward "no object". Because each ground truth is owned by exactly one query, duplicates are penalised during training, so **no NMS** is needed at inference.

The two kinds of attention, using the video's useful framing "who supplies information to whom":
- **Self-attention among queries**: queries tell each other what they are covering. This is how query 1 keeps "Text 0.97" and query 229, aimed at the same paragraph, falls to 0.06.
- **Cross-attention from queries to image features**: queries ask, image features answer. This is where the search happens.

Original DETR was slow to train (500 epochs) and slow to run. RT-DETR and D-FINE fix that.

## 4. RT-DETR: making DETR real-time

Key pieces (all present in D-FINE-N):
1. **CNN backbone** (HGNetv2-B0 here) producing multi-scale feature maps. For D-FINE-N only two: stride 16 (512 channels) and stride 32 (1024 channels). At 1024×1024 input that is 64×64 and 32×32, exactly as drawn in the video [VERIFIED].
2. **AIFI**: transformer self-attention on the *coarsest* map only (32×32 = 1,024 tokens). Attention cost grows with tokens squared, so running it on 4,096 tokens would be ~16× costlier.
3. **CCFF**: convolutional top-down + bottom-up fusion of the two scales, projected to 128 channels ("CNN mixes scales" in the video).
4. **Query selection**: instead of learned blank queries, score all 5,120 encoder tokens and take the **top 300** as initial queries and reference boxes. (This is the `TopK` op that matters for WebGPU later.)
5. **Deformable cross-attention**: each query samples only 6 points per scale around its current box (`decoder_n_points [6, 6]` [VERIFIED]), via bilinear `grid_sample`. The video draws lines to every token; reality is a handful of sampled points. That is why it is fast, and why the ONNX graph has 6 `GridSample` ops (3 layers × 2 scales).
6. **Denoising training**: extra queries made from jittered ground-truth boxes (100 in D-FINE-N) teach the decoder to refine boxes; they are dropped at inference.

## 5. What D-FINE adds: boxes as distributions

Most detectors regress four numbers per box. **D-FINE** (arXiv 2410.13842) predicts, for each of the four edges, a **probability distribution over 33 offsets** (`max_num_bins = 32`) and refines those distributions decoder layer by decoder layer (**FDR**, Fine-grained Distribution Refinement). A non-uniform weighting function puts fine bins near zero offset and coarse bins far away, so small corrections are precise and big ones are still possible.

**GO-LSD** (Global Optimal Localization Self-Distillation): the final layer's distributions are distilled into earlier layers with a KL-style loss (**DDF**). Earlier layers get better targets for free.

Full loss [VERIFIED config, implemented in HF `loss_d_fine.py`]:

```
L = 1.0 * VFL (classification, IoU-aware)
  + 5.0 * L1 (box)
  + 2.0 * GIoU (box overlap)
  + 0.15 * FGL (fine-grained localisation on the edge distributions)
  + 1.5 * DDF (self-distillation)
  summed over the final layer, auxiliary decoder layers, encoder proposals, and denoising groups
```

The video's `loss = cls + 5*l1 + 2*giou` is the first three terms on the final layer only.

## 6. mAP50-95, and why the same model gets different numbers

For each class, sort all predictions by score, walk down the list, and trace precision vs recall where a prediction counts as correct if IoU ≥ threshold with an unmatched ground truth. AP = area under that curve. **mAP50-95** averages AP over IoU thresholds 0.50, 0.55, ..., 0.95 and over classes.

Things that change the number for the *same* weights (all observed in this project):

| Factor | Effect seen |
|---|---|
| validation vs test split | author's model 0.70 (val) vs 0.652 (test subset) |
| post-processing: top-300 over query×class vs one class per query | +0.021 mAP for top-k [VERIFIED] |
| evaluator (pycocotools vs Ultralytics) and its max detections | YOLO cards say "approximate" |
| subset of pages (financial reports only vs all categories) | 0.42 vs ~0.65 [VERIFIED, 120 financial pages] |
| fp16 export | −0.001 to −0.003 [VERIFIED] |
| letterbox vs stretch at inference | must match training; DocLayNet is stretched [VERIFIED] |

Rule for this project: one evaluator (`implementation/dfine_doclaynet/src/evaluate.py`), full official test split, top-k post-processing, stated maxDets, for every model including baselines.

## 7. ONNX, fp16, and running in a browser

- **ONNX** is a framework-neutral graph format. `torch.onnx.export` traces the model on an example input and writes the ops. With static shapes (1×3×1024×1024) everything shape-related is baked in.
- **fp16 conversion** halves size (15.4 → 8.1 MB) by storing weights and computing in half precision; `keep_io_types=True` keeps the input/output float32 so JavaScript can pass a `Float32Array`. Cost here: ~0.1 to 0.3 mAP points [VERIFIED].
- **onnxruntime-web** runs ONNX in the browser on either **WASM** (CPU; multithreaded only if the page is cross-origin isolated with COOP/COEP headers) or **WebGPU** (GPU shaders). Ops without a WebGPU kernel fall back to CPU with GPU↔CPU copies. For D-FINE the ones to watch are `GridSample` (supported for opset 16 to 19, so export at opset 17) and `TopK` (not in the 1.31.1 WebGPU table, so likely CPU fallback; verify with verbose logging).
- The model outputs raw `logits [1,300,11]` and `pred_boxes [1,300,4]`; JavaScript applies sigmoid, threshold, and scales `cx,cy,w,h` back to page coordinates.

## 8. From boxes to Markdown

1. **Render** the page with PDF.js to a canvas, **stretch** to 1024×1024, run the detector.
2. **Map boxes to PDF coordinates**: DocLayNet-style stretch means x and y scale independently: `x_pt = x_norm * page_width_pt`, `y_pt = y_norm * page_height_pt` (PDF y-axis points up; PDF.js viewports flip it for you).
3. **Get text** with `page.getTextContent()`: each item has `str`, a 6-number `transform`, `width`, `height`, `hasEOL`. Convert to viewport space with `Util.transform(viewport.transform, item.transform)` (pdfjs-dist v6).
4. **Assign** each text item to the box it overlaps most. Anything unassigned must not be dropped silently (the video's demo drops the middle authors on the ResNet page because their best box scores 0.44 < 0.50 [VERIFIED]).
5. **Order** regions (reading order) and lines within a region.
6. **Render** per class: Title `#`, Section-header `##`, List-item `-`, Caption italic, Formula `$$...$$`, Table → structured table (needs step 9), Picture → image placeholder, Page-header/footer usually dropped.

## 9. Reading order

The video sorts boxes geometrically (column-aware top-to-bottom). It visibly fails on the ResNet author line. Options, in increasing power:
- **Tagged PDF structure tree**: many modern PDFs carry an explicit logical order; use it when present.
- **Recursive XY-cut**: split the page by the widest empty horizontal or vertical gap, recurse. Simple, robust for columns, weak on wrap-around figures.
- **Learned order**: LayoutReader (CC-BY-NC-SA, not usable commercially), PP-DocLayoutV3 (predicts an order index per box, Apache-2.0), or a small model over text units (OCRia-nano-1's LayoutNet does relational prediction; see `docs/04_ocria_nano_1.md`).

## 10. Tables, formulas, scans

- PDF.js gives table text as a flat run of numbers; structure needs a model or a careful heuristic (cluster text items into rows by y and columns by x gaps, use ruling lines from the operator list).
- **OTSL** (Optimized Table Structure Language) is the compact table markup Granite-Docling emits: `<fcel>` filled cell, `<ecel>` empty cell, `<lcel>/<ucel>/<xcel>` spans, `<nl>` new row. Converting OTSL to Markdown or HTML is mechanical. **DocTags** is Docling's wider markup that wraps OTSL plus layout tags.
- **Granite-Docling-258M** reads crops (tables, formulas, code) or full pages. In the browser IBM's demo loads ~1.15 GB; the q4 decoder is ~105 MB but "sometimes runs into repetition issues" (per IBM's own demo code). So it is an on-demand, lazy-loaded fallback, not the default path.
- **Scanned pages** have zero text items; detect that and switch to OCR (PP-OCRv5 ONNX in the browser, or Granite-Docling).
