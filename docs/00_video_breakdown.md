# 00. Video breakdown: "In-Browser PDF to Markdown (Layout detection with D-FINE)"

Source: uploaded clip `rt-detr-clip.mp4` (13:01, 854x480, 30 fps). The clip is a segment of a longer "CV projects" video. The on-screen title card reads **"PROJECT 2 · MEDIUM / In-Browser PDF to Markdown / Layout detection with D-FINE"**; the final frame teases **"PROJECT 3 · HARD"**.

Author identification (from frames, not guessed):
- Terminal path at 07:06: `/Users/avishekbiswas/yt_projects/cv_speedrun/pdf_parser/` → Avishek Biswas (YouTube channel "Neural Breakdown with AVB", who also made the YOLO explainer referenced at 09:58).
- Hugging Face repos shown at 10:05: `avbiswas/dfine-nano-doclaynet` and `avbiswas/yolo11n-doclaynet`.
- Demo site at 11:28: "CV Projects / PDF layout parser" with nav "Demo · How it works · Papers · GitHub · YouTube".

Method used to watch it: 1 frame every 2 s (391 frames) tiled into 25 contact sheets, plus full-resolution grabs of every code, terminal, spreadsheet and metrics screen. Everything below marked **[screen]** was read off a frame; **[voice]** is narration.

---

## 1. Timestamped walkthrough

### 00:00 to 00:47 · The problem
- [screen] Title card, then the ResNet paper ("Deep Residual Learning for Image Recognition") page turning into Markdown (`# Deep Residual Learning...`, authors, `## Abstract`, `## 1. Introduction`).
- [screen] 00:26 to 00:46: the raw **PDF content stream** of page 1 (`BT /F65 14.3462 Tf 153.448 675.067 Td [(Deep)-250(Residual)...]TJ`). Arrows link each `TJ` text-show operator to its position on the page. On page 5 the table is shown as just `[(layer)-250(name)]TJ` and line-drawing ops (`re`, `l S`), with a dashed box labelled **"table?"** and **"title?"**.
- [voice] A PDF stores only glyphs and their positions. No notion of title, table, or reading order. Hence ML.

**Takeaway:** the text is already in a digital PDF. What is missing is *structure* (regions, classes, order). That is what the detector supplies.

### 00:47 to 01:26 · Dataset and task
- [screen] "DocLayNet · 80,863 pages", grid of sample pages, legend of **11 classes**: Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture, Section-header, Table, Text, Title.
- [screen] A financial report page progressively annotated with coloured boxes per class.
- [screen] 01:14 to 01:24: "this is what we are building!" diagram. Page → neural network → two tensors: **boxes 300 × 4** (cx, cy, w, h normalised) and **classes 300 × 11** with a score column, e.g. `0.210 0.301 0.267 0.131 Text 0.98`, `...Table 0.96`, footer "283 more queries · score < 0.5". Then boxes drawn on the page.

### 01:26 to 01:42 · Model choice
- [screen] Hugging Face model card **`ustc-community/dfine-nano-coco`** (paper: "D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement", arXiv 2410.13842, Apache-2.0). Variants listed: `_coco` (trained on COCO), `_obj365`, `_obj2coco` (Objects365 then fine-tuned on COCO).
- [screen] "family RT-DETR: Real-Time DEtection TRansformer".

### 01:42 to 03:25 · Architecture, part 1 (backbone, encoder, neck)
- [screen] Input **1024 × 1024** page → "CNN backbone" → two feature maps labelled **64 × 64 × 512** and **32 × 32 × 1024**.
- [screen] "1 cell = 1 embedding". The 32×32 map is flattened to **1,024 tokens** → "transformer encoder / self-attention" (arcs show one token attending to all others).
- [screen] "CNN mixes scales" block with up and down arrows (top-down + bottom-up fusion), outputs **64 × 64 × 128 (fine-grained)** and **32 × 32 × 128 (coarse, global)**.
- [screen] 02:52 to 03:02: 64×64 grid highlights `page number` and `page footer`; 32×32 grid highlights `table`.
- [screen] Output box "boxes + classes ?".

Accuracy notes (verified against D-FINE docs, see `research_notes/`):
- At 1024 input, stride 16 gives 64×64 and stride 32 gives 32×32. So the drawing corresponds to D-FINE-N using **two levels (strides 16, 32)**, which is correct for the Nano config (the bigger D-FINE models use three levels, strides 8/16/32).
- The channel numbers are exact. Verified by loading `avbiswas/dfine-nano-doclaynet` config in this repo's sandbox: backbone `hgnet_v2` with `stage_out_channels [64, 256, 512, 1024]`, `out_features ['stage3','stage4']`, so the encoder receives `encoder_in_channels [512, 1024]` at `feat_strides [16, 32]`, then projects both to `d_model = encoder_hidden_dim = 128` (the "×128" maps in the video, and `torch.Size([80, 128])` in the terminal). See `docs/01_verified_model_facts.md`.
- The encoder self-attention (AIFI) runs only on the coarsest map, exactly as narrated, because attention over 4,096 tokens would be 16× more expensive than over 1,024.

### 03:25 to 06:04 · Architecture, part 2 (queries and decoder)
- [screen] Query slots `q0 … q229 …`, "300 queries, num_queries = 300". "17 regions" on the example page; matched queries turn blue, the rest fade.
- [screen] q9 → table box with `cx 0.502 cy 0.592 w 0.852 h 0.184 Table 0.96`. Low-score queries shown: `q19 0.784 0.261 0.254 0.011 Section-header 0.04`, `q13 ... Picture 0.03` (crossed out = discarded).
- [screen] "decoder × 3 layers": queries with **self-attention** arcs, and **cross-attention** lines to both feature maps, shown as **4,096 tokens** (64×64) and **1,024 tokens** (32×32).
- [screen] "1. where is the information exchange happening? 2. who is supplying information to whom?"
- [screen] Example: q1 and q229 both drift to the same paragraph; after self-attention q1 keeps "Text 0.97", q229 falls to 0.06. Then q9 cross-attends into the image and emits "box + Table class".

Accuracy notes: in D-FINE the cross-attention is **multi-scale deformable attention** (each query samples a handful of points per level around its reference box), not dense attention over all 5,120 tokens. The video's "lines to every token" is a teaching simplification. D-FINE-N indeed has 3 decoder layers.

### 06:04 to 07:05 · Training (Hungarian matching + loss)
- [screen] "300 guesses" → "ground truth" list (Page-header, Section-header, Page-footer, Picture, Table, Section-header, Text ×4, List-item ×4, Text) bipartitely matched to queries, "one query each", unmatched queries → "no object". Title: **"Hungarian matching"**.
- [screen] Code (`loss.py`) shown line by line:

```python
# after Hungarian matching: (query, ground truth) pairs
q_idx, gt_idx = matcher(outputs, targets)

logits = outputs.logits[q_idx]        # matched queries only
boxes  = outputs.pred_boxes[q_idx]    # (cx, cy, w, h)

# 1. classification loss: predict the correct class
cls_loss = varifocal_loss(logits, gt_classes[gt_idx])

# 2. box loss: overlap the ground-truth box tightly
l1_loss  = F.l1_loss(boxes, gt_boxes[gt_idx])
giou_loss = 1 - generalized_box_iou(boxes, gt_boxes[gt_idx])

loss = cls_loss + 5 * l1_loss + 2 * giou_loss.mean()
```

Accuracy notes: this is a simplified pedagogical loss. Real D-FINE additionally uses (a) the **FGL** fine-grained localisation loss on the bin distributions, (b) **DDF** self-distillation loss (GO-LSD), (c) **denoising** query groups, (d) auxiliary losses on every decoder layer and on encoder proposals. Also VFL in practice is applied to *all* queries (unmatched ones get target 0), not only matched ones. The HF `DFineForObjectDetection` implements the full loss internally when you pass `labels`.

### 07:05 to 07:52 · v1 training run and metric
- [screen, full-res] Command:

```
.venv/bin/python layout/train_dfine.py --epochs 12 --batch 16 --imgsz 1024 --workers 0 \
    --out runs_dfine_mac --print_every 2 2>&1 | tee runs_dfine_mac.log
```

- [screen] `[transformers] DFineForObjectDetection LOAD REPORT from: ustc-community/dfine-nano-coco`, MISMATCH re-inits: `decoder.class_embed.{0,1,2}` (80→11), `enc_score_head` (80→11), `denoising_class_embed` (81→12, i.e. classes + 1 padding/no-object row).
- [screen] **`9635 train entries, 602 steps/epoch, 3.73M params`**. Per-step log: `loss ~13.2, vfl, bbox, giou, lr 1.2e-06 → 5.2e-06 (warm-up), ~12 to 14 img/s` on Apple MPS. 9,635 / 16 = 602 steps, consistent.
- [voice] ~10k-page subset, ~4 h on a MacBook.
- [screen] mAP50-95 explainer: IoU thresholds .50, .55, … .95; "Table IoU 0.96 → 10/10 hits", "List-item IoU 0.82 → 7/10 hits"; average over thresholds and over all 11 classes.
- [screen] Spreadsheet: `public YOLO (DocLayNet) | mAP50-95 (test set) 0.74 | Params 9.8M`, `D-FINE nano | ? | 3.7M`.

### 07:52 to 08:45 · Error analysis in Voxel51 FiftyOne (with its AI agent)
- [screen, full-res] Agent table over the evaluated subset ("Class / GT / Baseline / Ours / Closer to GT"):

| Class | GT | Baseline | Ours (v1) | Closer to GT |
|---|---|---|---|---|
| Text | 3210 | 3624 (+13%) | 3961 (+23%) | Baseline |
| List-item | 1704 | 1891 (+11%) | 2328 (+37%) | Baseline |
| Section-header | 1026 | 1011 (−1%) | 1108 (+8%) | Baseline |
| Picture | 556 | 604 (+9%) | 460 (−17%) | Baseline |
| Page-header | 428 | 420 (−2%) | 376 (−12%) | Baseline |
| Page-footer | 376 | 353 (−6%) | 399 (+6%) | Tie |
| Table | 277 | 271 (−2%) | 260 (−6%) | Baseline |
| Caption | 147 | 156 (+6%) | 214 (+46%) | Baseline |
| Formula | 136 | 143 (+5%) | 174 (+28%) | Baseline |
| Title | 45 | 43 (−4%) | 8 (−82%) | Baseline |
| Footnote | 3 | 5 | 14 | Too few to judge |

- Agent summary: over-predicting Text/List-item/Caption/Formula; under-predicting **Title (almost none)**, Picture, Page-header.
- [screen] Example failures: dense financial tables, a board-of-directors two-column list, SEC filing tables.

Caveat: this is a count comparison, not a matching-based metric. Over-counting can still mean higher recall. Use proper per-class AP and confusion matrices (we do this in Phase 2).

### 08:45 to 09:58 · v2: more data + oversampling
- [screen] "version 2: ① more data ② oversample the hard cases". "v1 10,000 pages → full DocLayNet ~80,000 pages".
- [screen, full-res] Code:

```python
# training list: rare / weak classes 3x
RARE = {"Footnote", "Formula", "Title", "Table"}
lines = []
for page in train_pages:
    classes = {box.label for box in page.boxes}
    repeat = 3 if classes & RARE else 1
    lines += [page.path] * repeat
```

- [screen] "every epoch: **88,463 pages**". (Note: the HF model card text says pages with Footnote, Formula **or Title** are repeated 3×; the on-screen code also includes Table. Treat the exact set as uncertain. 88,463 is far less than 3× the number of table pages would imply if Table were included at 3× in a 69k-page train split, which suggests Table was not in the final list. We verify in Phase 1 by counting.)
- [screen, full-res] Billing page (Prime Intellect-style dashboard, provider **datacrunch**): `Nov 16 · $12.07 · 6h 32m 34s · 1× A100 40GB` (highlighted) and `Nov 17 · $7.34 · 3h 59m 28s · 1× A100 40GB`. Overlay "final experiment: **12 epochs · 3.2 h**". (Voice says "A100 for about 3 hours".)
- [screen] Validation mAP50-95 curve: ~0.672 at epoch 1 → ~0.70 at epoch 12, dashed line "public YOLO 0.74".
- [screen] Spreadsheet: `D-FINE nano (ours) | 0.70 (val) | 3.7M`, `YOLO11n (ours) | 0.76 | 2.6M`.

**Resolved by research (see `research_notes/.../doclaynet_benchmarks.md`):** the D-FINE model card reports **0.652 mAP50-95 (mAP50 0.828) on a 2,500-page subset of the v1.2 test split** (pycocotools), and the YOLO11n card reports 0.760 on the same 2,500 pages (Ultralytics validator) vs 0.744 for `hantian/yolo-doclaynet` YOLO11s (9.4M params; the on-screen "9.8M" matches no hantian variant). So on test, D-FINE-N trails the author's own YOLO11n by ~11 points, not ~4. hantian's README figure (0.767) is a full-test-split number (its 66,454 boxes match the v1.2 test split's 66,531; an earlier note claiming "validation" was based on swapped paper columns, see `01_verified_model_facts.md` §8).

**Important apples-to-oranges note:** D-FINE's 0.70 is *validation* mAP; the 0.74 baseline is *test*; the YOLO11n 0.760 is on a **2,500-page test subset** (per its model card: "slightly above the public YOLO11s DocLayNet model (0.744), which has about 3.5× more parameters"). None of these three numbers are on an identical protocol. Our plan fixes this by evaluating everything on the full official test split with one evaluator.

### 09:58 to 11:04 · Results and HF release
- [screen, full-res] Model cards: `avbiswas/dfine-nano-doclaynet` (tags: Object Detection, Transformers, ONNX, Safetensors, dataset `docling-project/DocLayNet-v1.2`, arXiv 2410.13842, Apache-2.0, "3.73M params, F32"). Card text: "Fine-tuned from ustc-community/dfine-nano-coco on the full DocLayNet v1.2 training set, with pages containing Footnote, Formula or Title repeated 3×, 12 epochs at 1024×1024 on one A100." `avbiswas/yolo11n-doclaynet` (ultralytics, AGPL-3.0).
- [screen] Usage code:

```python
model = DFineForObjectDetection.from_pretrained("avbiswas/dfine-nano-doclaynet").eval()
page = Image.open("page.png").convert("RGB")
x = torch.from_numpy(np.asarray(page.resize((1024, 1024)),
        dtype=np.float32) / 255).permute(2, 0, 1)[None]
with torch.no_grad():
    out = model(pixel_values=x)
scores, labels = out.logits[0].sigmoid().max(-1)
```

```python
model = YOLO(hf_hub_download("avbiswas/yolo11n-doclaynet", "yolo11n-doclaynet.pt"))
results = model.predict("page.png", imgsz=1024, conf=0.25)
```

  Note the D-FINE preprocessing: plain resize to 1024×1024 (aspect ratio NOT preserved), /255, no mean/std normalisation. Must be replicated byte-for-byte in the browser.
- [screen, full-res] "Same pages, old vs new layout model" panel, metric box "AP × 100, IoU 0.5:0.95":

| metric | v1 | v2 |
|---|---|---|
| mAP50-95 | 43 | 59 |
| mAP50 | 61 | 74 |
| Title AP | 10 | 76 |
| List-item AP | 39 | 59 |
| Section hdr AP | 37 | 50 |
| Picture AP | 18 | 62 |
| Page-header AP | 44 | 74 |
| Errors / page | 11.3 | 7.9 |

  The evaluation set for this panel is not stated (pages shown are "page N of 8": financial reports, patents, scientific articles, laws and regulations, manuals). These numbers (59) do not match the 0.70 val figure, so they come from a different (likely small, harder) set. Do not quote them as DocLayNet test results.

### 11:04 to 11:58 · Browser deployment
- [screen, full-res] Export code:

```python
model = DFineForObjectDetection.from_pretrained(weights).eval()
torch.onnx.export(Wrap(model), (x,), "layout_fp32.onnx",
                  input_names=["pixel_values"],
                  output_names=["logits", "pred_boxes"],
                  opset_version=17)

from onnxruntime.transformers.float16 import convert_float_to_float16
fp16 = convert_float_to_float16(onnx.load("layout_fp32.onnx"), keep_io_types=True)
onnx.save(fp16, "layout_fp16.onnx")
```

  Sizes: `layout_fp32.onnx 16.1 MB → layout_fp16.onnx 8.2 MB`. Outputs are raw `logits` (300×11) and `pred_boxes` (300×4 cxcywh normalised); top-k / thresholding is done in JS. `keep_io_types=True` keeps float32 inputs/outputs so JS can feed a Float32Array.
- [screen, full-res] Browser code (written by Claude from the prompt "hey convert this model to onnx and host it in a browser"):

```js
import * as ort from ".../onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
const bytes = await fetchBytes(".../models/layout_fp16.onnx");
session = await ort.InferenceSession.create(bytes, { executionProviders: ["webgpu"] });
const out = await session.run({ pixel_values: toTensor(canvas) });
```

- [screen] Demo UI "PDF layout parser": "Model: D-FINE nano, 3.7M parameters, 8 MB · Data: DocLayNet · Runs in your browser", "Model ready (webgpu, 0.3s)", confidence slider default **0.50**, "Copy markdown", "20 regions in 164 ms (webgpu)" on the ResNet page.
- [screen, full-res] "pdf.js text layer: 664 words" with numbered reading order 1 to 20 and generated `page.md`.

  **Visible reading-order bug** (not mentioned in the video): output is "Xiangyu Zhang Shaoqing Ren / Kaiming He / *Jian Sun*", i.e. the first author (Kaiming He) is placed after the next two because author boxes 2 and 3 were ordered right-to-left. The arXiv side-margin stamp (region 7) is also a separate region. Reading order is a real weak point of the naive approach.

### 11:58 to 13:01 · Limitations and the OCR/VLM extension
- [screen] Attention Is All You Need, Table 2: the PDF.js text inside the table region comes out as an unstructured run of numbers (red box). Tables need structure recognition.
- [screen] Scanned ResNet PDF: "(no text layer on this page: scanned PDFs need OCR, which this demo doesn't include)", "0 words in the text layer".
- [screen] "vision / OCR model · small · runs locally" → **`ibm-granite/granite-docling-258M`** model card ("IBM Docling · 258M params · runs locally").
- [screen, full-res] Terminal: `.venv/bin/python demo_granite.py samples/resnet_scanned.pdf --only Table --open`

```
text layer: 0 words (scanned: the page is just an image)
D-FINE found 18 regions in 387 ms: Text ×10 Table ×3 Section-header ×2 Page-footer ×1 Picture ×1 ...
granite-docling-258M reads each crop (mps, bf16, local)
[1/3] Table  prompt: "Convert table to OTSL."
<otsl><fcel>model<fcel>top-1 err.<fcel>top-5 err.<nl>
<fcel>VGG-16 [41]<fcel>28.07<fcel>9.33<nl>
<fcel>GoogLeNet [44]<fcel>-<fcel>9.15<nl> ...
```

  Rendered as a Markdown table (model | top-1 err. | top-5 err.; VGG-16 28.07 9.33 ... ResNet-152 21.43 5.71). This ran in Python on MPS, **not** in the browser.

---

## 2. Every number in the video, in one place

| Item | Value | Source |
|---|---|---|
| Dataset | DocLayNet (v1.2 on HF), 80,863 pages, 11 classes | [screen] |
| Model | D-FINE-N from `ustc-community/dfine-nano-coco`, 3.73M params | [screen] |
| Input size | 1024×1024, plain resize, /255 | [screen] |
| Queries / decoder layers | 300 / 3 | [screen]+[voice] |
| Hidden dim | 128 | terminal shapes |
| v1 data | 9,635 train pages (~10k subset) | [screen] |
| v1 config | 12 epochs, batch 16, MPS, ~13 img/s, ~4 h | [screen]+[voice] |
| v2 data | full train set + 3× repeat of rare-class pages = 88,463/epoch | [screen] |
| v2 compute | 1× A100 40GB (datacrunch), 12 epochs, 3.2 h | [screen] |
| v2 result | 0.70 mAP50-95 **(val)** on screen; re-scored here: 0.677 val, 0.6512 on the card's 2.5k-page test subset (card: 0.652), 0.6596 full test | [screen] + HF card + `05_benchmarks_and_targets.md` |
| Baseline | "public YOLO (DocLayNet)" 0.74 test (card says YOLO11s 0.744), 9.8M on sheet / 9.4M in voice | [screen]+[voice] |
| YOLO11n (author) | 0.760 on 2,500-page test subset, 2.6M params, AGPL-3.0 | [screen] |
| ONNX | fp32 16.1 MB → fp16 8.2 MB, opset 17, keep_io_types | [screen] |
| Runtime | onnxruntime-web 1.31.1, WebGPU EP | [screen] |
| Browser latency | model load 0.3 s; 20 regions in 164 ms (webgpu) | [screen] |
| Default conf | 0.50 | [screen] |
| Crop VLM | granite-docling-258M, OTSL output for tables, Python/MPS bf16 | [screen] |
| Scanned page | D-FINE 18 regions in 387 ms (Python, MPS) | [screen] |

## 3. What the video gets right, and what it glosses over

Right:
- Problem framing (structure, not text, is the hard part for digital PDFs).
- RT-DETR/D-FINE high-level dataflow; the two-scale Nano detail is correct.
- Fine-tuning from a COCO checkpoint with a re-initialised 11-class head.
- Data volume mattered far more than anything else (0.43 → 0.59 on their panel; ~0.70 val).
- fp16 ONNX + onnxruntime-web WebGPU is a valid, small, fast deployment.

Glossed over or weak (these are our opportunities):
1. **Evaluation protocol is inconsistent** (val vs test vs 2.5k-page subset). Can't actually claim "below/above baseline" from these numbers.
2. **Only 12 epochs.** D-FINE recipes use ~72+ epochs on COCO-sized data; the val curve was still rising slightly at epoch 9 to 12. Under-trained.
3. **Plain non-aspect-preserving resize** to 1024×1024. Pages are ~1:1.29 (A4/Letter). Fine since DocLayNet images are 1025×1025 already, but real PDFs at render time will be distorted differently than training data if not handled consistently.
4. **Naive 3× page repetition** instead of LVIS-style repeat-factor sampling; can overfit on repeated pages.
5. **No augmentations discussed** (scan noise, scale jitter), which matter for scanned/real-world PDFs.
6. **Reading order** is heuristic and visibly wrong on the authors line.
7. **Tables in browser** are not solved (granite ran in Python).
8. **No end-to-end metric** (PDF→Markdown quality). mAP on DocLayNet is a proxy.
9. YOLO11n beats D-FINE-N in their runs, but YOLO (Ultralytics) is **AGPL-3.0**, which matters if you ever host the model publicly; D-FINE is Apache-2.0.
