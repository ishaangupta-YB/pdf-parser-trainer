# 01. Verified facts: the author's released model, checked by running it

Everything here was produced by running code in this repo's sandbox on 2026-11-28 (CPU, torch 2.15.0, transformers 5.24.1, onnxruntime 1.32.0). Scripts: `tools/verify/`.

## 1. What is actually on the Hugging Face Hub

`avbiswas/dfine-nano-doclaynet` (last modified 2026-11-19):

| File | Bytes |
|---|---|
| `model.safetensors` | 15,101,244 (fp32) |
| `onnx/layout_fp16.onnx` | 8,222,870 (the "8 MB" in the video) |
| `onnx/classes.json` | `["Caption","Footnote","Formula","List-item","Page-footer","Page-header","Picture","Section-header","Table","Text","Title"]` |
| `config.json` | 4,336 |

Base checkpoint `ustc-community/dfine-nano-coco` (last modified 2025-08-20) also ships `preprocessor_config.json`; the fine-tune does not, so the preprocessing must be taken from the author's usage code (plain resize to 1024×1024, ÷255, no mean/std).

## 2. Exact architecture (from `config.json`, confirmed by loading)

| Field | Value | Meaning |
|---|---|---|
| backbone | `hgnet_v2`, stem `[3,16,16]`, stage out channels `[64,256,512,1024]`, blocks `[1,1,2,1]` | HGNetv2-B0 |
| `out_features` | `stage3, stage4` | only 2 scales are used |
| `feat_strides` | `[16, 32]` | at 1024 input: 64×64 and 32×32 |
| `encoder_in_channels` | `[512, 1024]` | the video's 64×64×512 and 32×32×1024 are exact |
| `encode_proj_layers` | `[1]` | AIFI self-attention only on the stride-32 map (1,024 tokens) |
| `d_model` / `encoder_hidden_dim` | 128 | the "×128" fused maps |
| `hidden_expansion` | 0.34 | CCFF/RepNCSP width multiplier (Nano) |
| `encoder_ffn_dim` / `decoder_ffn_dim` | 512 / 512 | |
| `decoder_layers` | 3 | |
| `num_queries` | 300 | |
| `num_feature_levels` | 2 | |
| `decoder_n_points` | `[6, 6]` | deformable attention samples 6 points per level per head, not dense attention |
| `max_num_bins` (reg_max) | 32 | FDR distribution bins per box edge |
| `reg_scale` | 4.0 | FDR weighting-function scale |
| `num_denoising` | 100 | contrastive denoising queries during training |
| loss weights | VFL 1.0, L1 5.0, GIoU 2.0, FGL 0.15, DDF 1.5 | the video's loss shows only the first three |
| matcher costs | class 2.0, bbox 5.0, giou 2.0 | Hungarian matching costs |
| `use_focal_loss` | true | sigmoid per-class scores, no softmax / no background class |

Parameter count: **3,725,985** total (backbone 1,838,124 ≈ 49%). Matches "3.73M params".

Outputs: `logits (1, 300, 11)` and `pred_boxes (1, 300, 4)` in normalised `cx, cy, w, h`.

## 3. The fp16 ONNX graph

- opset 17, single input `pixel_values [1,3,1024,1024] float32`, outputs `logits [1,300,11] float32`, `pred_boxes [1,300,4] float32` (`keep_io_types=True` confirmed: IO stays fp32, internals fp16). Static shapes.
- 790 nodes. Ops that matter for WebGPU support: `GridSample ×6` (the deformable attention: 3 decoder layers × 2 levels), `TopK ×2` (encoder query selection), `GatherElements ×2`, `LayerNormalization ×12`, `Erf ×1`, `Resize ×1`, `Softmax ×11`. Everything else is Conv/Gemm/elementwise.
- No post-processing inside the graph: sigmoid, threshold, and box scaling happen in JS.

## 4. Fidelity of the fp16 export

On page 1 of the ResNet paper (rendered with PDFium at 2×, 1224×1584, squashed to 1024×1024):

| Comparison | Result |
|---|---|
| detections at score > 0.5 | torch fp32: 19, ONNX fp16: 19 |
| class agreement (IoU-matched) | 19 / 19 |
| box IoU torch vs ONNX | mean 0.982, min 0.884 |
| max score difference | 0.0048 |
| ONNX fp16 latency, 4-core CPU (onnxruntime 1.32) | ~160 to 200 ms |

Caveat: comparing all 300 raw query slots index-by-index shows large differences (max |Δlogit| 4.4) because fp16 changes which encoder tokens win `TopK`, so query slots are permuted. Always compare *matched detections*, never raw slot tensors, when validating an export.

## 5. Real errors on a page everyone knows (see `docs/assets/resnet_p1_dets.jpg`)

| Region | Model output | Correct |
|---|---|---|
| "Kaiming He" | Text 0.76 | Text (DocLayNet has no "author" class) |
| "Xiangyu Zhang  Shaoqing Ren" | best query Text **0.44**, i.e. **dropped** at the demo's 0.50 threshold | Text |
| "Jian Sun" | **Caption 0.62** | Text |
| arXiv side stamp | Page-header 0.93 | Page-header (DocLayNet convention) |
| "greatly benefited from very deep models" (continuation line under the figure) | **Section-header** | Text |
| footnote URLs | Footnote 0.80 | Footnote |
| Title, Abstract, 1. Introduction, Figure 1, its caption, body paragraphs, page number | correct | |

Why this matters:
1. The italic `*Jian Sun*` in the video's markdown output is explained: the Caption class is rendered in italics, and Jian Sun was classified as a Caption.
2. Duplicate/overlapping low-confidence queries compete for the author line (Title 0.33, Text 0.33, Text 0.32...). A single global 0.50 threshold silently drops content. Plan items: per-class thresholds tuned on val, and a "text coverage" fallback that re-attaches any PDF text not covered by a kept box (no text should ever be lost in a digital PDF).
3. Aspect-preserving letterboxing instead of squashing did not change much here (18 vs 19 boxes), but must be decided consistently between training and inference. DocLayNet images are 1025×1025, so check how they were produced (Phase 1).

## 6. DocLayNet-v1.2 on the Hub, checked directly

Read remotely with `HfFileSystem` + `pyarrow` (no full download):

- 85 Parquet shards: `train` 72, `validation` 7, `test` 6 (test shard 0 has 834 rows). Total ~39.8 GB.
- Columns: `image {bytes, path}`, `bboxes` (list of `[x, y, w, h]` in 1025-px image coordinates, COCO style), `category_id` (1 to 11, alphabetical: 1 Caption, 2 Footnote, 3 Formula, 4 List-item, 5 Page-footer, 6 Page-header, 7 Picture, 8 Section-header, 9 Table, 10 Text, 11 Title), `segmentation` (rectangles as polygons), `area`, `pdf_cells` (per-region list of `{bbox, font{color,name,size}, text}`), `metadata {coco_width:1025, coco_height:1025, collection, doc_category, image_id, num_pages, original_filename, original_width, original_height, page_hash, page_no}`, **`pdf` (the original single-page PDF as bytes)**, `modalities`.
- Boxes can slightly exceed the image (seen: y = −0.49, x+w = 1024.79). Clip before training.

**Geometry (important):** a 595×842 pt A4 page and a 612×792 pt Letter page both fill the full 1025×1025 image with non-white content touching all four edges. DocLayNet images are **stretched to square, not letterboxed** (see `docs/assets/doclaynet_v12_test_sample.jpg`: text is visibly widened). Consequences:
1. Inference must also stretch the rendered page to square (what the author does). Letterboxing would feed a different distribution than training.
2. Box coordinates map back to PDF points with independent x and y scales: `x_pt = x_px / 1025 * original_width`, `y_pt = y_px / 1025 * original_height`.
3. Landscape pages get squashed the other way; worth a targeted eval slice.

**Why the `pdf` column is a big deal:** it lets us run the exact browser pipeline (render → detect → extract text from the PDF's own text layer → order → Markdown) on the official test pages and score text assignment and reading order against the ground-truth `pdf_cells`, not just mAP. That is the end-to-end metric the video never measured.

## 7. Export pitfalls found while building `implementation/dfine_doclaynet/src/export_onnx.py`

Toolchain: torch 2.15.0 (CPU), transformers 5.24.1, onnxruntime 1.32.0.

1. **`torch.onnx.export` (legacy, `dynamo=False`) leaves the model in training mode afterwards.** The exported graph itself is correct, but any PyTorch forward pass you run afterwards (for example a "fidelity check") runs in train mode, updates 111 BatchNorm buffers and produces different outputs (max |Δlogit| 6.6). This initially looked like a broken export (54/94 detections matched). Bisection showed backbone, encoder, query selection and decoder all export to within 1e-3; the reference model had been mutated. Fix: export a `deepcopy(model).eval()` and call `model.eval()` again before comparing.
2. **`onnxconverter_common.float16.convert_float_to_float16` produced an invalid fp16 graph** (Cast node in the AIFI position embedding typed fp16 where fp32 was expected; onnxruntime refuses to load it). **`onnxruntime.transformers.float16.convert_float_to_float16`** (the one the author used) works.
3. After the fixes, on 20 DocLayNet test pages (285 detections at score > 0.5):

| Model | matched / ref | class agree | mean IoU | max score Δ |
|---|---|---|---|---|
| fp32 ONNX vs PyTorch | 285 / 285 | 285 | 0.99999 | 0.00008 |
| fp16 ONNX vs PyTorch | 283 / 285 | 282 | 0.985 | 0.234 |

4. mAP50-95 on the same 120 test pages (all financial reports, so absolute values are low; compare the deltas):

| Model | mAP50-95 | mAP50 | Δ vs PyTorch |
|---|---|---|---|
| PyTorch fp32 (`--mode topk`) | 0.4186 | 0.6062 | — |
| our fp32 ONNX | 0.4186 | 0.6062 | 0.0000 |
| our fp16 ONNX | 0.4160 | 0.6088 | −0.0026 |
| author's published fp16 ONNX | 0.4173 | 0.6087 | −0.0013 |
| PyTorch with author's `max` post-processing | 0.3972 | 0.5775 | −0.0214 |

Takeaways: fp16 costs ~0.1 to 0.3 mAP points on this model, worth it for half the download, but measure it on every new checkpoint. The post-processing choice (official top-k over query×class vs one class per query) moves mAP by ~2 points, more than fp16 does. Always state which one a number uses.

## 8. DocLayNet-v1.2 split sizes, counted (corrects an earlier research note)

`prepare_doclaynet.py` over all 6 test shards: **4,999 pages, 66,531 boxes** (73 clipped at the canvas edge). Per class:

| Class | Boxes | Share |
|---|---|---|
| Caption | 1,543 | 2.32% |
| Footnote | 387 | 0.58% |
| Formula | 1,966 | 2.96% |
| List-item | 10,522 | 15.82% |
| Page-footer | 3,994 | 6.00% |
| Page-header | 3,366 | 5.06% |
| Picture | 3,534 | 5.31% |
| Section-header | 8,550 | 12.85% |
| Table | 2,394 | 3.60% |
| Text | 29,940 | 45.00% |
| Title | 335 | 0.50% |

The research notes had read the DocLayNet paper's class table with the Test and Val columns swapped (val 66,531 / test 99,816) and concluded that hantian/yolo-doclaynet's table (66,454 boxes) was a validation result. The direct count shows the opposite: **hantian's numbers are on the test split.** Corrections were applied to the notes, the report, the plan and the video breakdown.

The card's 2,500-page subset (test shards 0, 2, 4) has 32,684 boxes (52 clipped).

Validation split, counted the same way: **6,489 pages, 99,816 boxes** (43 clipped). This independently confirms the correction above: in DocLayNet-v1.2, val = 99,816 instances and test = 66,531.
