# Browser inference stack for PDF-to-Markdown (layout detector + PDF.js + reading order + OCR/VLM), as of 2026-11-28

Method note: package versions and dates come from the npm registry, queried with `npm view` on 2026-11-28. The ONNX graph facts come from downloading and inspecting `onnx-community/dfine_n_coco-ONNX/onnx/model_fp16.onnx` with the `onnx` Python package. Model file sizes come from the Hugging Face model API (`/api/models/<id>?blobs=true`). Type and API facts come from the `.d.ts` files in the published npm tarballs (`pdfjs-dist@6.5.438`, `onnxruntime-web@1.31.1`, `@huggingface/transformers@4.3.2`). Everything else is cited to web pages. GitHub API access was blocked in this session, so GitHub release notes and issue threads could not be read directly.

## Q1. ONNX export of D-FINE / RT-DETR, opsets, shapes, fp16/int8/q4, sizes, accuracy

### Takeaway
There are two working export routes. The official D-FINE `export_onnx.py` exports at opset 16 and bakes the postprocessor into the graph, so the outputs are labels/boxes/scores. The Hugging Face / Transformers.js `onnx-community/dfine_*` exports use opset 16 with dynamic H/W, and their raw outputs are `logits` and `pred_boxes`. The ~8 MB figure for D-FINE-N fp16 checks out: `model_fp16.onnx` is 7.9 MB, fp32 is 15.3 MB, int8/q8 is 4.5 MB and q4f16 is 6.0 MB. Every D-FINE graph contains GridSample, from the deformable attention, and TopK, from query selection. That matters for WebGPU (see Q2).

### Cited Findings
- **Official D-FINE export script:** `tools/deployment/export_onnx.py` uses `opset_version=16` with two inputs, `images` (dummy `[32,3,640,640]`) and `orig_target_sizes` (`[1,2]`). Only dimension 0 (`N`) is dynamic, so H/W are fixed at 640. The script wraps `cfg.postprocessor.deploy()` in the graph, giving outputs `labels`, `boxes`, `scores`. `onnxsim` simplification and `onnx.checker` run by default (`--simplify` and `--check` both default to True) — [D-FINE export_onnx.py (raw)](https://raw.githubusercontent.com/Peterande/D-FINE/master/tools/deployment/export_onnx.py)
- **The official postprocessor uses TopK:** with focal loss it applies `F.sigmoid(logits)`, then `torch.topk(scores.flatten(1), num_top_queries)` with `num_top_queries=300` by default. It also has a `deploy_mode` flag — [D-FINE postprocessor.py](https://raw.githubusercontent.com/Peterande/D-FINE/master/src/zoo/dfine/postprocessor.py)
- **Official deployment commands:** `pip install onnx onnxsim`, then `python tools/deployment/export_onnx.py --check -c configs/dfine/dfine_hgnetv2_${model}_coco.yml -r model.pth`. The TensorRT fp16 build is `trtexec --onnx=model.onnx --saveEngine=model.engine --fp16`. The README says nothing about opset — [D-FINE GitHub](https://github.com/Peterande/D-FINE)
- **D-FINE COCO numbers (T4, TensorRT 10.4, fp16, batch 1):** N: 42.8 AP, 4M params, 2.12 ms, 7 GFLOPs. S: 48.5 AP, 10M, 3.49 ms. M: 52.3 AP, 19M, 5.62 ms. L: 54.0 AP, 31M, 8.07 ms. X: 55.8 AP, 62M, 12.89 ms. Licence is Apache-2.0, but the Objects365-pretrained checkpoints (`*_obj365`, `*_obj2coco`) "may be subject to the Objects365 dataset terms" — [D-FINE GitHub](https://github.com/Peterande/D-FINE)
- **Graph of the onnx-community D-FINE-N fp16 file (inspected locally):** opset `('',16)`. Input `pixel_values` is float32 `[batch_size,3,height,width]` with dynamic H/W. Outputs are float32 `logits [batch,300,80]` and `pred_boxes [batch,300,4]`, so I/O stays fp32 (keep_io_types-style) and there are 32 `Cast` nodes. Op histogram includes `GridSample ×6` (decoder `encoder_attn`, `mode=bilinear`, `padding_mode=zeros`, `align_corners=0`), `TopK ×2` (`/model/TopK` for encoder query selection and `/model/decoder/lqe_layers.2/TopK`), plus `GatherElements ×2`, `ScatterND ×8`, `Range ×22`, `Erf`, `Resize`, `MaxPool`, `Softmax`, `Where`, `Pow`, `Sin/Cos`. The graph contains no NMS — local inspection of [onnx-community/dfine_n_coco-ONNX](https://huggingface.co/onnx-community/dfine_n_coco-ONNX)
- **onnx-community D-FINE file sizes (HF API):** dfine_n_coco: `model.onnx` 15.3 MB, `model_fp16.onnx` 7.9 MB, `model_q4f16.onnx` 6.0 MB, `model_q4.onnx` 10.8 MB, `model_bnb4.onnx` 10.7 MB, `model_int8` / `uint8` / `quantized` 4.5 MB each. dfine_s_coco: fp32 41.5 MB, fp16 21.0 MB, q4f16 13.7 MB, int8 11.2 MB. Both were last modified 2025-04-30 — [HF API dfine_n](https://huggingface.co/api/models/onnx-community/dfine_n_coco-ONNX?blobs=true), [HF API dfine_s](https://huggingface.co/api/models/onnx-community/dfine_s_coco-ONNX?blobs=true)
- **Third-party D-FINE-N export:** AnnotateIt publishes a fixed-shape fp32 opset-18 export (input `1×3×640×640`, outputs `logits` and `pred_boxes`). The author says it was verified against PyTorch and run on onnxruntime-web 1.24.3 WASM. This comes from a search snippet; the page returned 401 when fetched — [AnnotateIt/dfine-nano-coco-onnx](https://huggingface.co/AnnotateIt/dfine-nano-coco-onnx)
- **GridSample opset semantics:** PyTorch's opset-20 symbolic maps `grid_sampler` to ONNX GridSample-20, whose mode strings changed between v16 and v20 (`bilinear` became `linear`) — [symbolic_opset20.py](https://android.googlesource.com/platform/external/pytorch/+/69c7bd4587/torch/onnx/symbolic_opset20.py)
- **GridSample breaks some non-browser compilers:** on Jetson, TensorRT failed on a D-FINE opset-16 graph because of GridSample — [NVIDIA forum](https://forums.developer.nvidia.com/t/are-there-ways-to-run-d-fine-transformer-based-detection-model-on-jetson-nano/352084). TensorRT 10.14 silently produced wrong D-FINE scores on RTX 5090, with fp16 NaNs on a larger variant — [NVIDIA forum](https://forums.developer.nvidia.com/t/tensorrt-10-14-silently-produces-wrong-detection-scores-for-d-fine-detr-style-models-on-rtx-5090-sm-120-default-build-drops-12-detections-to-0/380512)
- **fp16 conversion with onnxconverter-common:** `float16.convert_float_to_float16(model, keep_io_types=..., op_block_list=...)`. `op_block_list` defaults to `float16.DEFAULT_OP_BLOCK_LIST`. Constants are clipped to `min_positive_val` / `max_finite_val`. The docs say that if the converted model "does not work or has poor accuracy, you may need to set additional arguments" — [ONNX Runtime float16 docs](https://onnxruntime.ai/docs/performance/model-optimizations/float16.html)
- **Post-hoc fp16 conversion can fail on DETR-style layout models:** for PP-DocLayoutV3, a DETR-style layout model, the author says post-hoc `onnxconverter_common` conversion "failed to converge". They re-exported from PyTorch after `.half()`, added onnxsim constant folding to fix a WebGPU graph-partitioning failure, and kept the sigmoid/top-k decode and reading-order postprocessing in fp32. Against fp32 they report 14/14 and 4/4 block centroids matching with sub-pixel differences, and WebGPU about 7.3× faster than the CPU EP on a laptop GPU — [stefanj0/PP-DocLayoutV3-FP16-ONNX](https://huggingface.co/stefanj0/PP-DocLayoutV3-FP16-ONNX)
- **RT-DETR fp16 NaNs on NVIDIA:** RT-DETR at fp16 gave `nan` detections on DeepStream/TensorRT; no fix was posted — [NVIDIA forum](https://forums.developer.nvidia.com/t/the-rtdetr-model-is-used-on-deepstream-with-fp16-precision-and-no-bounding-boxes/347602)
- **Docling's own RT-DETR(v2)-based layout model "heron":** an ONNX export exists, `docling-project/docling-layout-heron-onnx`, with a 171.2 MB `model.onnx` (Apache-2.0, modified 2026-03-31) — [HF API](https://huggingface.co/api/models/docling-project/docling-layout-heron-onnx?blobs=true), [model card](https://huggingface.co/docling-project/docling-layout-heron-onnx/raw/main/README.md). docling.rs ships `layout_heron_int8.onnx` (~68 MB) for CPU and `layout_heron.onnx` (~172 MB fp32) for GPU, "because the int8 graph gives different detections on GPU" — [docling.rs](https://docling-project.github.io/docling.rs/)

### Inferences
- If you fine-tune D-FINE on DocLayNet-style classes, there are two options. (a) Export the HF transformers `DFineForObjectDetection` the way onnx-community does: opset 16, dynamic H/W, raw logits/boxes, so Transformers.js postprocessing works unchanged. (b) Use the official script and get labels/boxes/scores directly. For the browser I'd pick (a) with a static 640×640 override: the decode is trivial in JS (sigmoid → top-k over 300×C → cxcywh→xyxy × image size), and fixed shapes let you use `freeDimensionOverrides` and graph capture.
- Stay at opset 16–19 for GridSample. ORT-Web's WebGPU kernel is registered only for `GridSample ai.onnx(16-19)` (Q2), so an opset-20+ export would probably push GridSample to the CPU EP. This follows from the op table and was not tested.
- For fp16, the safest recipe from the evidence: keep I/O fp32 (`keep_io_types=True`), keep the postprocessing/score path (Sigmoid/TopK/box decode) in fp32 or in JS, and validate box parity against fp32 on real pages. If NaNs appear, re-export from PyTorch in half precision, as stefanj0 did, rather than converting after the fact.
- int8 (dynamic, `model_quantized`) is the smallest at 4.5 MB, but evidence suggests running it only on WASM: docling.rs saw int8 RT-DETR misbehave on GPU, and DequantizeLinear plus integer MatMul paths aren't WebGPU's strength. On WebGPU use fp16 or fp32.

### Gaps
- No published mAP delta for D-FINE fp16, int8 or q4 against fp32 (on COCO or DocLayNet) turned up. You'll have to measure it.
- I couldn't confirm the exact export command onnx-community used (Optimum vs a custom `torch.onnx.export` script plus Transformers.js `scripts/convert.py` / `float16.py`). The file naming (`_fp16`, `_q4f16`, `_bnb4`, `_quantized`) matches the Transformers.js conversion scripts — [float16.py in transformers.js scripts](https://huggingface.co/spaces/rnnandi/convert-gemma3-to-onnx/blob/main/transformers.js/scripts/float16.py). Not verified for these specific files.
- I didn't check Optimum's current support for exporting `d_fine` / `rt_detr_v2`.

## Q2. onnxruntime-web: version, WebGPU EP status, op coverage, WASM threads/COOP-COEP, IO binding, fp16, D-FINE issues; Transformers.js support

### Takeaway
On 2026-11-28 the current release is onnxruntime-web 1.31.1, published 2026-10-26, with dev at 1.33.0-dev.20261112. Its WebGPU operator table includes GridSample (opset 16-19), GatherElements, ScatterND, Range, CumSum, Einsum and Resize, but not TopK. So a D-FINE graph runs mostly on the GPU, with TopK partitioned to the WASM CPU EP and GPU↔CPU copies around it. Transformers.js 4.3.2 (2026-10-27) supports D-FINE, RT-DETR, RT-DETRv2, RF-DETR, YOLOS, Idefics3/SmolVLM and Granite, with dtypes fp32/fp16/q8/int8/uint8/q4/bnb4/q4f16 (and q2/q1 variants). It checks `shader-f16` before choosing fp16 on WebGPU.

### Cited Findings
- **Versions (npm, queried 2026-11-28):** `onnxruntime-web` latest is 1.31.1, published 2026-10-26T20:01Z. dist-tags: `dev: 1.33.0-dev.20261112-74f861c52`, `extensions: 1.9.0-extensions`. `onnxruntime-common` is 1.31.1 — [npm onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web). Earlier 2026 releases include 1.26.0, 1.27.0 (in a Dependabot PR dated July 2026) and 1.30.0 — [newreleases 1.30.0](https://newreleases.io/project/npm/onnxruntime-web/release/1.30.0), [TypeGPU PR](https://github.com/software-mansion/TypeGPU/pull/2718)
- **Package layout in 1.31.1 (from the tarball):** exports `.`, `./all`, `./wasm`, `./webgl`, `./webgpu`, `./jspi`. WASM binaries: `ort-wasm-simd-threaded.wasm` (14.8 MB), `.jsep.wasm` (29.5 MB), `.asyncify.wasm` (28.7 MB), `.jspi.wasm` (17.9 MB). All shipped builds are `simd-threaded`; there's no non-SIMD build — [unpkg onnxruntime-web@1.31.1](https://unpkg.com/onnxruntime-web@1.31.1/)
- **WebGPU op table in 1.31.1 (`docs/webgpu-operators.md`):**
  - Listed: `GridSample ai.onnx(16-19); com.ms.internal.nhwc(16-19)`, `GatherElements (11-12,13+)`, `GatherND`, `ScatterND (11-12,13-15,16-17,18+)`, `Range 11+`, `CumSum`, `Einsum 12+`, `Where`, `Expand`, `Tile`, `Pad` (up to 21+), `Erf`, `Gelu`, `LayerNormalization`, `MatMulNBits`, `DequantizeLinear`, `MultiHeadAttention` / `Attention` ("need implementing mask and past/present"), `GroupQueryAttention`.
  - `Resize`: "CoordinateTransformMode align_corners is not supported with downsampling".
  - `Conv` / `MaxPool` / `AveragePool`: "need perf optimization".
  - `Reshape`: "no GPU kernel", which is expected since it's a metadata op.
  - **TopK does not appear in the table.**
  - [webgpu-operators.md (in npm package)](https://unpkg.com/onnxruntime-web@1.31.1/docs/webgpu-operators.md)
- **Enabling WebGPU:** import from `onnxruntime-web/webgpu` (or `ort.webgpu.min.js`) and pass `executionProviders: ['webgpu']`. WebGPU is on by default in recent Chrome/Edge on Windows, macOS, Android and ChromeOS; Firefox has it behind a flag and Safari in Technology Preview, per that page, which may be out of date. IO binding works through `ort.Tensor.fromGpuBuffer()` for inputs or pre-allocated outputs, and `preferredOutputLocation: 'gpu-buffer'` (global or per-output) keeps outputs on the GPU. Ownership: you `destroy()` buffers you created; tensors ORT creates are read with `getData()` and freed with `dispose()`. Graph capture helps only when shapes are static and every kernel runs on WebGPU — [ORT WebGPU tutorial](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html)
- **Env flags and session options:**
  - `env.wasm.numThreads`: default 0 means min(half of `hardwareConcurrency`, 4); 1 disables threads.
  - `env.wasm.proxy`: worker proxy, "can't be used with the WebGPU EP".
  - `env.wasm.wasmPaths`: the JS and WASM must come from the same build.
  - `env.webgpu.adapter` / `device` / `powerPreference` / `forceFallbackAdapter` / `profiling`.
  - Session options: `executionProviders` (an ordered fallback list such as `['webgpu','wasm']`), `externalData`, `freeDimensionOverrides`, `enableGraphCapture` (WebGPU only, static shapes), `preferredOutputLocation`.
  - "Without cross-origin isolation, the WASM backend runs single-threaded, regardless of numThreads."
  - [ORT env flags & session options](https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html)
- **COOP/COEP in practice:** PaddleOCR.js says hosts must set COOP/COEP headers for multithreaded WASM or WebGPU — [PaddleOCR.js browser docs](https://www.paddleocr.ai/main/version3.x/inference_deployment/cross_platform/browser.html)
- **Known WebGPU issues:** an ORT issue reports fp16 overflow / numerical-stability problems in the WebGPU fp16 path (issue #26732; the search snippet was seen but the page returned 404 when fetched) — [onnxruntime#26732](https://github.com/microsoft/onnxruntime/issues/26732). A past WebGPU Conv bug gave wrong results with `auto_pad=SAME_UPPER` and stride > 1; it was fixed — [ORT commit (semanticdiff)](https://app.semanticdiff.com/gh/microsoft/onnxruntime/commit/f631f0d93bf94cb3031953375319dea09196a232). No report specific to D-FINE or RT-DETR on ORT-Web WebGPU turned up. The onnx-community `rtdetr_r50vd` "[Testing] WebGPU" item is only a 2-line PR from 2024-06-28, closed the same day — [HF discussion](https://huggingface.co/onnx-community/rtdetr_r50vd/discussions/3)
- **Transformers.js v4:** announced 2026-02-09 on npm as `@huggingface/transformers`. It brings a new WebGPU runtime "completely rewritten in C++" that also runs in Node, Bun and Deno, about 200 architectures, a separate `@huggingface/tokenizers` package (8.8 kB gz), and a ~4× BERT speed-up from MultiHeadAttention. The dtype list in the blog's ModelRegistry example is fp32/fp16/q4/q4f16 — [HF blog: Transformers.js v4](https://huggingface.co/blog/transformersjs-v4)
- **Transformers.js 4.3.2 (npm, 2026-10-27) dependencies:** `onnxruntime-web: 1.31.0-dev.20260914-8d85527a0`, `onnxruntime-node: 1.30.0`, `@huggingface/tokenizers ^0.2.0`, `sharp ^0.35.4`.
  - The bundle contains `DFineForObjectDetection`, `RTDetrForObjectDetection` (with `rt_detr_v2`), `RFDetrForObjectDetection`, YOLOS, Idefics3, SmolVLM and Granite.
  - `RTDetrImageProcessor.post_process_object_detection` delegates to the shared `post_process_object_detection`.
  - `DATA_TYPES` = auto, fp32, fp16, q8, int8, uint8, q4, bnb4, q4f16, q2, q2f16, q1, q1f16. Default dtype is fp32, except WASM, which defaults to q8.
  - File suffixes: `_fp16`, `_quantized` (q8), `_q4f16`, and so on.
  - Devices: `wasm`, `webgpu`, `webnn`, `webnn-npu`, `webnn-gpu`, `webnn-cpu`; the browser default is `wasm`.
  - `isWebGpuFp16Supported()` checks `adapter.features.has('shader-f16')`.
  - [npm @huggingface/transformers](https://www.npmjs.com/package/@huggingface/transformers) (source inspected: `src/utils/dtypes.js`, `src/utils/devices.js`, `src/models/d_fine/modeling_d_fine.js`, `src/models/rt_detr/image_processing_rt_detr.js`)
- **D-FINE in Transformers.js predates v4:** it was added in PR #1303 (v3 era) — [transformers.js releases](https://github.com/huggingface/transformers.js/releases). Usage: `pipeline("object-detection", "onnx-community/dfine_s_coco-ONNX")`, then `detector(url, { threshold: 0.5 })` — [onnx-community/dfine_s_coco-ONNX](https://huggingface.co/onnx-community/dfine_s_coco-ONNX)
- **YOLO-family document layout in the browser:** `ppu-doclayout` (npm/JSR) runs PP-DocLayout models with onnxruntime-web via a `ppu-doclayout/web` entry point. Its default model is PP-DocLayoutV2, with 25 labels. It's third-party — [ppu-doclayout README](https://cdn.jsdelivr.net/npm/ppu-doclayout@1.0.0/README.md), [JSR docs](https://jsr.io/@snowfluke/ppu-doclayout/doc/web/). PP-DocLayout-S is about 4.7 MB — [stefanj0/PP-DocLayout-S-ONNX](https://huggingface.co/stefanj0/PP-DocLayout-S-ONNX)

### Inferences
- Because TopK lacks a WebGPU kernel, ORT will partition the D-FINE graph. The `/model/TopK` encoder query selection sits mid-graph, so expect a GPU→CPU→GPU round-trip per inference, and `enableGraphCapture` won't apply because it needs every kernel on WebGPU. That costs a few ms, which still leaves D-FINE-N on WebGPU fast. Verify with `env.logLevel='verbose'` / `env.debug`, which logs node placement. This is reasoning from the op table, not a measurement.
- Recommended session config for a 640×640 detector:
  ```js
  {
    executionProviders: ['webgpu', 'wasm'],
    freeDimensionOverrides: { batch_size: 1, height: 640, width: 640 },
    graphOptimizationLevel: 'all',
    preferredOutputLocation: 'cpu',
  }
  ```
  Outputs are tiny (300×C), so keep them on the CPU. Run in a dedicated Web Worker; `env.wasm.proxy` is incompatible with WebGPU, so build your own worker. Serve with `Cross-Origin-Opener-Policy: same-origin` plus `Cross-Origin-Embedder-Policy: require-corp` (or `credentialless`) so the WASM fallback and the CPU-partitioned ops get threads. The header values are standard web-platform knowledge, not taken from the ORT page.
- fp16 on WebGPU needs the `shader-f16` adapter feature. Mirror Transformers.js: probe `adapter.features.has('shader-f16')` and fall back to fp32 weights when it's missing. Many Intel iGPUs and older drivers lack it.
- With Transformers.js you get D-FINE preprocessing and postprocessing for free. Using raw onnxruntime-web is leaner (ort.webgpu bundle plus your own ~50 lines of pre/post) and gives finer control over static shapes and IO binding.

### Gaps
- I couldn't read the 1.31 GitHub release notes; GitHub API access was blocked. The op table in `docs/webgpu-operators.md` may lag the newer native C++ WebGPU EP. TopK might be implemented there without appearing in the table, so treat "TopK on CPU" as likely and confirm with verbose logs.
- No measured D-FINE latency on ORT-Web (WebGPU or WASM) turned up. The only relative number is the PP-DocLayoutV3 fp16 WebGPU-vs-CPU 7.3×, which wasn't measured in a browser.
- Firefox and Safari WebGPU status in late 2026 wasn't re-verified. The ORT page's "behind a flag / Technology Preview" wording is likely stale.

## Q3. PDF.js (pdfjs-dist): version, rendering for the detector, getTextContent, coordinate mapping, scanned-page detection, operator list; alternatives

### Takeaway
pdfjs-dist is at 6.5.438 (2026-11-01) and requires Node ≥ 22.13 when used server-side. In v6, `page.render()` takes `{ canvas, viewport }`; `canvasContext` is kept only for backwards compatibility. `getTextContent()` returns `TextItem{str, dir, transform, width, height, fontName, hasEOL}` plus `styles` and `lang`. Map items into render space with `Util.transform(viewport.transform, item.transform)`. mupdf.js (`mupdf` 1.28.6, AGPL) is the richer-text alternative; EmbedPDF's PDFium-WASM stack is the permissive one.

### Cited Findings
- **Versions (npm 2026-11-28):** `pdfjs-dist` 6.5.438 (published 2026-11-01), `engines.node: ">=22.13.0 || >=24"`, optional dependency `@napi-rs/canvas ^1.0.13` for Node rendering. Builds: `build/pdf.mjs`, `pdf.worker.mjs`, a new `pdf.renderer.mjs`, plus `legacy/`. The `wasm/` folder ships `jbig2.wasm`, `openjpeg.wasm`, `qcms_bg.wasm` and `quickjs-eval.wasm`, each with a no-WASM JS fallback — [npm pdfjs-dist](https://www.npmjs.com/package/pdfjs-dist) (tarball inspected). GitHub had v6.2.108 as a recent release with notes on font conversion, image conversion, SMask and text selection — [pdf.js releases](https://github.com/mozilla/pdf.js/releases)
- **`RenderParameters` (v6 types):** `canvas: HTMLCanvasElement | null` is primary. `canvasContext` is "for backwards compatibility; it is recommended to use the `canvas` parameter instead". Also `viewport: PageViewport` (from `page.getViewport`), `intent` ('display' / 'print' / 'any'), `annotationMode`, and `background` — `pdfjs-dist@6.5.438/types/src/display/api.d.ts`, [unpkg](https://unpkg.com/pdfjs-dist@6.5.438/types/src/display/api.d.ts)
- **`getTextContent`:** `getTextContent({ includeMarkedContent?, disableNormalization? })` returns `TextContent { items: (TextItem|TextMarkedContent)[], styles: Record<fontName, TextStyle>, lang }`. `TextItem` = `{ str, dir: 'ttb'|'ltr'|'rtl', transform: number[6], width, height /* "in device space" */, fontName /* PDF.js converted-font name */, hasEOL }`. With `includeMarkedContent`, items such as `beginMarkedContent` / `beginMarkedContentProps` / `endMarkedContent` appear; these carry tagged-PDF structure and can hint at reading order. `disableNormalization: true` skips the worker's text normalization. A `streamTextContent()` ReadableStream variant also exists — [api.d.ts](https://unpkg.com/pdfjs-dist@6.5.438/types/src/display/api.d.ts)
- **Coordinate helpers:** `PageViewport.convertToViewportPoint(x, y)` and `convertToViewportRectangle`, `Util.transform(m1, m2)`, `Util.normalizeRect`. In v6, `Util.applyTransform(p, m, pos?)` returns `void` (it mutates in place) — an API change for code written against v3/v4, which returned a new point — `types/src/display/page_viewport.d.ts`, `types/src/shared/util.d.ts`, [unpkg](https://unpkg.com/pdfjs-dist@6.5.438/types/src/shared/util.d.ts)
- **Operator list for images:** `OPS.paintImageXObject` and `OPS.paintImageXObjectRepeat` exist (along with `ImageKind`) for detecting image draws via `page.getOperatorList()` — [util.d.ts](https://unpkg.com/pdfjs-dist@6.5.438/types/src/shared/util.d.ts)
- **mupdf.js (official `mupdf` package):** version 1.28.6 (npm, 2026-11-09), ESM-only, AGPL or commercial licence. `page.toStructuredText("preserve-whitespace")` returns structured text with `.asText()` / `.asJSON()` (blocks, lines, bbox, font). The `"preserve-spans"` option keeps mid-line font changes — [Artifex: Introducing MuPDF.js](https://artifex.com/blog/introducing-the-mupdf.js-api), [MuPDF JS guide](https://mupdf.readthedocs.io/en/1.27.0/guide/using-with-javascript.html), [npm mupdf](https://www.npmjs.com/package/mupdf). `mupdf-js` is a different community wrapper, also AGPL — [npm mupdf-js](https://www.npmjs.com/package/mupdf-js)
- **PDFium WASM:** `@embedpdf/pdfium` 2.15.1 (npm, 2026-09-16). EmbedPDF's layout-analysis plugin uses "PDFium compiled to WebAssembly" as its PDF engine — [EmbedPDF layout analysis](https://v2.embedpdf.com/layout-analysis)

### Inferences (engineering recipe; based on the types above plus standard PDF.js text-layer practice, not a cited doc)
- **Render for the detector:**
  ```js
  const vp = page.getViewport({ scale: 640 / Math.max(page.view[2], page.view[3]) });
  // render into an OffscreenCanvas, then letterbox/resize to the model input
  ```
  For crops you send to OCR or a VLM, re-render at a higher scale (≈2–3×, i.e. 150–220 DPI) instead of upscaling the 640 px image. PDF.js can render on an `OffscreenCanvas` in a worker, but check font loading, which needs FontFace in workers.
- **Text item to image box:**
  ```js
  const m = pdfjsLib.Util.transform(viewport.transform, item.transform);
  const fontH = Math.hypot(m[2], m[3]);
  const x0 = m[4];
  const yBase = m[5];
  const y0 = yBase - fontH;
  const x1 = x0 + item.width * viewport.scale;
  // box: [x0, y0, x1, yBase]
  ```
  This mirrors what PDF.js's TextLayer does. Rotated text (`m[1] != 0`) needs `atan2(m[1], m[0])`. Then assign each text item to the layout box with the largest overlap, or by centroid containment. Apply the same letterbox/scale transform you used for the detector input, or map boxes back to page space with `viewport.convertToPdfPoint`.
- **Scanned-page detection:** treat a page as needing OCR when `getTextContent()` returns ~0 non-whitespace chars, or when the text chars cover <x% of the area the detector labels as text, while the operator list shows a `paintImageXObject` covering most of the page. Also flag text in render mode 3 (invisible OCR layer). PDF.js doesn't expose text render mode in `TextItem`, so you'd need to inspect the operator list (`setTextRenderingMode`); unverified.
- **Ligatures and fonts:** leave normalization on (the default `disableNormalization: false`) so ligature glyphs (ﬁ, ﬂ) get normalized. Watch for fonts without ToUnicode maps: they produce garbage `str`. Detect it by a high ratio of private-use or unmapped code points, then route those regions to OCR. That heuristic is my inference.

### Gaps
- No authoritative pdf.js doc on the normalization rules (which Unicode normalization form, how ligatures are handled) turned up; the type comment only says "normalized in the worker-thread".
- No benchmarks of PDF.js vs mupdf.js vs PDFium-WASM text-extraction quality or speed turned up.

## Q4. Reading-order algorithms practical in JS

### Takeaway
In the browser the pragmatic choice is rule-based: recursive XY-cut, or column detection plus top-to-bottom ordering, over the detector boxes, with tagged-PDF marked content used when it's present. The learned options are LayoutReader (LayoutLMv3-large, CC-BY-NC-SA, so non-commercial) and the reading-order head built into PP-DocLayoutV2/V3. The latter is the most browser-friendly learned option because the order comes out of the detector itself.

### Cited Findings
- **PP-DocLayoutV3 emits reading order directly:** in the fp16 export, the output `det [300,7]` rows are `[classId, confidence, xmin, ymin, xmax, ymax, readingOrder]`, with 25 classes. Inputs: `image [1,3,800,800]` letterboxed in [0,1] with no mean/std, `im_shape`, and `scale_factor` — [stefanj0/PP-DocLayoutV3-FP16-ONNX](https://huggingface.co/stefanj0/PP-DocLayoutV3-FP16-ONNX). Several browser-ready PP-DocLayoutV3 ONNX exports exist — [chenmohan/web-sdk-pp-doclayoutv3](https://huggingface.co/chenmohan/web-sdk-pp-doclayoutv3), [phungpx/PP-DocLayoutV3-ONNX](https://huggingface.co/phungpx/PP-DocLayoutV3-ONNX)
- **LayoutReader:** a seq2seq model over text plus layout that predicts token indices in reading order, introduced with the ReadingBank dataset (EMNLP 2021) — [arXiv 2108.11591](https://arxiv.org/pdf/2108.11591.pdf). There's a LayoutLMv3-based "Faster LayoutReader" checkpoint for ordering PDF/OCR boxes, licensed cc-by-nc-sa-4.0 — [hantian/layoutreader](https://huggingface.co/hantian/layoutreader)
- **Docling:** `docling-ibm-models` contains a `ReadingOrderPredictor`. This is secondhand, from a generated wiki — [DeepWiki docling-ibm-models](https://deepwiki.com/docling-project/docling-ibm-models). The inference code is the separate package `docling-ibm-models` — [Docling Technical Report](https://arxiv.org/html/2408.09869v5), [PyPI](https://pypi.org/project/docling-ibm-models/)
- **R-tree rule-based reading order:** OmniDocs has a rule-based `RuleBasedReadingOrderPredictor` that uses R-tree indexing (a different project from Docling) — [OmniDocs reading order](https://adithya-s-k.github.io/Omnidocs/0.2.8/reference/tasks/reading_order/overview)
- **Recent research:** "Reading Order Inference for Complex Document Layouts" (arXiv 2607.01018) evaluates LayoutReader against other methods on OCR-line and OmniDocBench paragraph inputs — [arXiv 2607.01018](https://arxiv.org/pdf/2607.01018)

### Inferences
- A practical JS algorithm in about 150 lines:
  1. Drop or park page headers, footers, footnotes and page numbers (by class).
  2. Recursive XY-cut: project boxes onto the y-axis, split on horizontal gaps larger than τ_y. Within each band, project onto the x-axis and split on vertical gaps larger than τ_x (these are columns). Recurse, preferring the cut with the largest gap. Order bands top to bottom and columns left to right (right to left for RTL).
  3. Attach captions to the nearest figure or table.
  4. Handle full-width elements spanning columns (titles, wide figures) by cutting at them first.

  Within a text block, order PDF.js items by baseline y, then x. Use `hasEOL` and gap analysis to merge lines and fix hyphenation.
- If you can switch detectors, PP-DocLayoutV2/V3 gives learned order for free (Apache-2.0); D-FINE does not. A hybrid works too: D-FINE boxes plus XY-cut order, with tagged-PDF `/StructTreeRoot` order (via `includeMarkedContent`) used when it's present.

### Gaps
- I didn't confirm whether Docling's `ReadingOrderPredictor` is rule-based or learned from primary source. My recollection is that it's rule-based (`reading_order_rb.py`), but that's unverified.
- No ONNX or browser port of Surya's reading-order model or of LayoutReader turned up. No JS XY-cut library with real adoption was identified, and nothing was searched specifically.

## Q5. Table structure and formula recognition in the browser

### Takeaway
Table structure is feasible in the browser three ways:
- **Table Transformer (TATR):** ready-made Transformers.js ONNX (Xenova), detecting rows, columns and spanning cells. Combine it with PDF.js text to fill cells. EmbedPDF ships exactly this.
- **SLANeXt / SLANet:** official PaddlePaddle ONNX, 512×512 input. You'd need a custom JS decoder.
- **TableFormer:** docling.rs runs it in the browser, but it's ~380 MB.

For formulas, `onnx-community/texify-ONNX` (Transformers.js, CC-BY-SA-4.0) and the 20M-parameter Texo model (served via Transformers.js) are the most browser-ready. pix2tex is available through re-hosted RapidLatexOCR ONNX weights. Granite-Docling's "Convert formula to LaTeX." prompt is the VLM route.

### Cited Findings
- **TATR ONNX for Transformers.js:** `Xenova/table-transformer-structure-recognition-v1.1-all` and `-pub` — [HF onnx folder](https://huggingface.co/Xenova/table-transformer-structure-recognition-v1.1-all/tree/main/onnx). EmbedPDF uses PP-DocLayoutV3 plus table-transformer-structure-recognition (MIT) to detect rows, columns, column headers and spanning cells. The models are about 60 MB each, and the page warns of high memory use and possible tab unresponsiveness on mobile — [EmbedPDF layout analysis](https://v2.embedpdf.com/layout-analysis)
- **SLANeXt:** official ONNX at `PaddlePaddle/SLANeXt_wired_onnx` and `SLANeXt_wireless_onnx` — [HF SLANeXt_wired_onnx](https://huggingface.co/PaddlePaddle/SLANeXt_wired_onnx). A Rust implementation (kreuzberg) documents the input as `[batch,3,512,512]` f32 with ImageNet normalization, and the outputs as cell polygons plus HTML structure tokens decoded from a dictionary — [kreuzberg slanet.rs](https://docs.rs/crate/kreuzberg/4.9.2/source/src/layout/models/slanet.rs). SLANet came from PP-StructureV2 — [arXiv 2210.05391](https://arxiv.org/pdf/2210.05391)
- **TableFormer in the browser:** docling.rs uses `encoder.onnx`, `decoder_kv.onnx` + `.data` and `bbox.onnx` + `.data`, about 380 MB in total. On WebGPU only the encoder runs on the GPU; the decoder stays on the CPU — [docling.rs](https://docling-project.github.io/docling.rs/)
- **Formula models:**
  - **Texo** (arXiv 2602.17189): distilled to 20M parameters, "approximately 35% of the size of PPFormulaNet-S", exported to ONNX and served with Transformers.js entirely front-end — [arXiv 2602.17189](https://arxiv.org/html/2602.17189v1)
  - **texify:** `onnx-community/texify-ONNX` is tagged for Transformers.js `image-to-text`, licence CC-BY-SA-4.0. The original repo says its functionality moved to Surya — [texify-ONNX README](https://huggingface.co/onnx-community/texify-ONNX/blob/main/README.md), [VikParuchuri/texify](https://github.com/VikParuchuri/texify)
  - **pix2tex:** re-hosted RapidLatexOCR ONNX (pix2tex architecture, separate encoder, decoder and tokenizer) for onnxruntime-web — [inYourOwnBrowser/rapid-latex-ocr-onnx](https://huggingface.co/inYourOwnBrowser/rapid-latex-ocr-onnx), [LaTeX-OCR](https://github.com/lukas-blecher/LaTeX-OCR)
  - **PP-FormulaNet:** comes in S (efficiency) and L (accuracy) variants — [arXiv 2503.18382](https://arxiv.org/pdf/2503.18382)
- **Granite-Docling region prompts:** "Convert formula to LaTeX.", "Convert table to OTSL.", "Convert chart to table.", "Convert code to text." Table TEDS is 0.97 (structure) and 0.96 (with content); equation edit distance is 0.073 — [ibm-granite/granite-docling-258M](https://huggingface.co/ibm-granite/granite-docling-258M)

### Inferences
- For born-digital PDFs, the cheapest high-quality table path is heuristic: take PDF.js text items inside the table box, cluster x-ranges into columns and baselines into rows, and use ruling lines from the operator list (`constructPath`, `re`) for wired tables. Call TATR only for complex or borderless tables, and the VLM only for scanned ones.
- I found no browser port of UniMERNet or PP-FormulaNet-S. Both are encoder-decoder models that would need custom KV-cache decoding loops in raw ORT-Web. Texify-ONNX or Granite-Docling are the realistic choices.

### Gaps
- No browser latency numbers for TATR, SLANeXt, texify or Texo turned up.
- I found no confirmed ONNX for UniMERNet, and no ONNX file sizes for SLANeXt or texify.

## Q6. OCR in the browser

### Takeaway
The options are Tesseract.js 7.0.0 (2025-12-15) and PP-OCRv5 via onnxruntime-web. For PP-OCRv5 there's the official `@paddleocr/paddleocr-js` SDK and the community `ppu-paddle-ocr` 6.7.1, plus `paddleocr` and `ffocr`. docling.rs runs PP-OCR recognition (~10 MB) in the browser. Published per-page timings are essentially absent, so plan to benchmark yourself.

### Cited Findings
- **Tesseract.js:** 7.0.0, published 2025-12-15 (npm). A third-party release summary says v7 cuts runtimes by about 15–35% and adds a relaxed-SIMD build — [newreleases tesseract.js 7.0.0](https://newreleases.io/project/npm/tesseract.js/release/7.0.0). `tesseract.js-core` 6.0.0 unpacks to 30.6 MB, and `corePath` must point to a directory holding all four core variants, otherwise performance degrades — [tesseract.js performance.md](https://unpkg.com/tesseract.js@6.0.1/docs/performance.md), [npm tesseract.js-core](https://npmjs.com/package/tesseract.js-core)
- **Official PaddleOCR.js (`@paddleocr/paddleocr-js`):**
  ```js
  const ocr = await PaddleOCR.create({
    lang: "ch",
    ocrVersion: "PP-OCRv5",
    ortOptions: { backend: "auto" | "wasm", wasmPaths, numThreads, simd },
  });
  const [result] = await ocr.predict(blob);
  // result.items: { poly, text, score }[]; timings in detMs / recMs / totalMs
  ```
  It supports a worker mode (`worker: true`). Custom models are loaded as uncompressed `.tar` archives containing `inference.onnx` and `inference.yml`. COOP/COEP is required for threads or WebGPU — [PaddleOCR.js browser docs](https://www.paddleocr.ai/main/version3.x/inference_deployment/cross_platform/browser.html), [paddleocr-js README](https://cdn.jsdelivr.net/npm/@paddleocr/paddleocr-js@0.3.2/README.md)
- **ppu-paddle-ocr:** 6.7.1 (npm, modified 2026-11-12). Install with `npm install ppu-paddle-ocr onnxruntime-web` and import `ppu-paddle-ocr/web`. Defaults to PP-OCRv5 mobile English, cached on first run, using canvas and fetch in the browser — [ppu-paddle-ocr README](https://unpkg.com/ppu-paddle-ocr@6.0.0/README.md), [GitHub](https://github.com/PT-Perkasa-Pilar-Utama/ppu-paddle-ocr)
- **Other packages:** `paddleocr` (npm 1.2.1) works with onnxruntime-web or onnxruntime-node and ships PP-OCRv5 mobile det/rec samples — [npm paddleocr](https://npmjs.com/package/paddleocr). `ffocr` is browser-only, with mobile and server variants — [ffocr README](https://cdn.jsdelivr.net/npm/ffocr@0.1.13/README.md)
- **docling.rs:** PP-OCR recognition is about 10 MB, with English, Cyrillic+Latin and Chinese+Latin models. The text detector runs on the GPU path; recognition stays on the CPU — [docling.rs](https://docling-project.github.io/docling.rs/)

### Inferences
- For a layout-first pipeline, OCR should run per text region on crops (the PP-OCRv5 rec model on line crops from det), not on full pages. That's where small ONNX models beat Tesseract.js on mixed layouts. PP-OCRv5 mobile det+rec is on the order of 10–20 MB, judging from docling.rs's ~10 MB recognition figure; not separately verified.
- docTR / OnnxTR: no browser-specific evidence was gathered.

### Gaps
- No credible seconds-per-page benchmark for Tesseract.js 7 or PP-OCRv5 on ORT-Web (WASM or WebGPU) turned up.
- I didn't verify OnnxTR browser feasibility, or exact PP-OCRv5 mobile model sizes.

## Q7. Small VLMs (Granite-Docling-258M, SmolDocling-256M) in the browser; DocTags to Markdown

### Takeaway
Granite-Docling-258M (Apache-2.0, 2025-09-17) runs in the browser through Transformers.js WebGPU with `onnx-community/granite-docling-258M-ONNX`. The official IBM demo Space loads about 1.15 GB of weights: fp16 embed_tokens (116 MB), fp32 vision_encoder (374 MB) and fp32 decoder (658 MB). The demo notes that the q4 decoder (105 MB) "sometimes [runs] into repetition issues". The output is DocTags. In JS you have to convert DocTags to Markdown/HTML yourself; the demo ships a ~14 KB `parser.js` (DocTags to HTML) you can adapt. docling-core (Python) is the reference converter.

### Cited Findings
- **Model:** released 2025-09-17, Apache-2.0. Idefics3-based with a siglip2-base-patch16-512 vision encoder, a Granite-165M LM and a pixel-shuffle projector.
  - Prompts: "Convert this page to docling.", "Convert chart to table.", "Convert formula to LaTeX.", "Convert code to text.", "Convert table to OTSL."
  - Benchmarks vs SmolDocling-256M-preview: layout mAP 0.27 vs 0.23, full-page OCR edit distance 0.45 vs 0.48, equations 0.073 vs 0.119, table TEDS 0.97 vs 0.82, OCRBench 500 vs 338.
  - Known issues: on GPUs without bf16 the output can be all "!", fixed by using fp32. vLLM needs `revision="untied"`.
  - DocTags to Markdown (Python): `DocTagsDocument.from_doctags_and_image_pairs([doctags],[image])`, then `DoclingDocument.load_from_doctags(doc, document_name=...)`, then `doc.export_to_markdown()`.
  - [ibm-granite/granite-docling-258M](https://huggingface.co/ibm-granite/granite-docling-258M)
- **ONNX repo:** files `vision_encoder`, `embed_tokens` and `decoder_model_merged`, each with `.onnx_data`. Variant sizes:

  | Component | fp32 | fp16 | q8 / int8 | q4 | q4f16 | bnb4 |
  |---|---|---|---|---|---|---|
  | decoder_model_merged | 658.1 MB | 329.1 MB | 166.2 MB (q8) | 104.7 MB | 93.4 MB | – |
  | vision_encoder | 374.0 MB | 187.0 MB | 93.9 MB | 63.5 MB | 54.8 MB | 57.8 MB |
  | embed_tokens | 231.2 MB | 115.6 MB | 57.8 MB | – | 115.6 MB | – |

  Last modified 2025-10-07 — [HF API granite-docling-258M-ONNX](https://huggingface.co/api/models/onnx-community/granite-docling-258M-ONNX?blobs=true). Transformers.js usage: `AutoProcessor` + `AutoModelForVision2Seq`, `processor.apply_chat_template(..., {add_generation_prompt:true})`, `processor(text,[image],{do_image_splitting:true})` (which "uses more memory but can improve accuracy"), then `generate({max_new_tokens:4096, streamer})` — [ONNX README](https://huggingface.co/onnx-community/granite-docling-258M-ONNX/blob/main/README.md)
- **Official WebGPU demo Space (`ibm-granite/granite-docling-258M-WebGPU`, static, last modified 2025-10-06):**
  - Imports `@huggingface/transformers@3.7.5` from jsDelivr.
  - Loads with `dtype: { embed_tokens: "fp16", vision_encoder: "fp32", decoder_model_merged: "fp32" }` and `device: "webgpu"`. The inline comment reads "q4 (105 MB), q4 sometimes into repetition issues".
  - Uses `do_image_splitting: true`, `max_new_tokens: 4096`, and `TextStreamer` with `skip_special_tokens: false` to keep the DocTags.
  - `parser.js` exports `doclingToHtml` / `DoclingConverter`, which maps DocTags to HTML: `title`→h1, `text`→p, `otsl`/`table`→table with OTSL cell tokens `<fcel>`, `<ecel>`, `<lcel>`, `<ucel>`, `<xcel>`, `<ched>`, `<rhed>`, `<srow>`, `formula`, `picture`/`chart`→figure, `page_header`/`page_footer`, `checkbox_*`, `page_break`.
  - [Space index.html](https://huggingface.co/spaces/ibm-granite/granite-docling-258M-WebGPU/blob/main/index.html), [Space files](https://huggingface.co/api/spaces/ibm-granite/granite-docling-258M-WebGPU) (source downloaded and inspected)
- **Performance anecdote:** one user found the WebGPU demo slower than expected on a 32 GB M1 Pro — [HF discussion #37](https://huggingface.co/ibm-granite/granite-docling-258M/discussions/37)
- **SmolDocling-256M WebGPU demo:** a community Space exists — [callbacked/smoldocling256M-webgpu](https://www.huggingface.co/spaces/callbacked/smoldocling256M-webgpu/blob/main/index.html)
- **Other Granite-Docling builds:** a LiteRT build and a "2-stage" variant exist — [litert-community/granite-docling-258M](https://huggingface.co/litert-community/granite-docling-258M), [docling-project/granite-docling-2stage-258m](https://huggingface.co/docling-project/granite-docling-2stage-258m)

### Inferences
- **Layout-crop + VLM pattern:** run Granite-Docling only on crops D-FINE marks as table, formula, chart or code, with the matching region prompt, or on whole pages that have no text layer. Region prompts give short outputs (tens to hundreds of tokens), which keeps WebGPU latency manageable. Full-page "Convert this page to docling." can emit thousands of tokens.
- **Browser budget:** expect ~1.1 GB first-load download in the demo's precision mix. ~400 MB is possible with q4f16 vision plus q4 decoder, at the cost of repetition risk. Cache with the Cache API / OPFS (Transformers.js caches by default) and show progress. Mobile is likely impractical.
- **DocTags to Markdown in JS:** port the demo's `parser.js`, change the output from HTML to Markdown, and strip `<loc_*>` location tokens (or use them to map back to page coordinates; they're on a 0–500 grid in Docling's convention, which is unverified). OTSL to Markdown table: `fcel`/`ecel` are new cells, `lcel` merges left, `ucel` merges up, `xcel` merges both, `nl` is a new row.

### Gaps
- No measured tokens/s for Granite-Docling on WebGPU turned up. You'll need to benchmark; GPT-OSS-20B at ~60 tok/s on an M4 Pro Max from the Transformers.js v4 blog isn't comparable.
- I didn't verify whether the demo has been updated to Transformers.js v4, or whether v4 fixes the q4 repetition.
- The DocTags spec, an official JS DocTags parser, and the `loc_` grid resolution weren't confirmed from primary docs.

## Q8. Existing open-source browser PDF-to-Markdown projects

### Takeaway
The closest prior art is **docling.rs**, the official Docling Rust port compiled to WASM. It does PDF-to-Markdown fully client-side, using RT-DETR "heron" layout, PP-OCR and TableFormer on ORT-Web, with experimental WebGPU. **EmbedPDF** (PDFium WASM + PP-DocLayoutV3 + TATR) does browser layout analysis but not Markdown output. **fast·md** combines a text-layer parser, Tesseract and Transformers.js VLMs, without a layout model.

### Cited Findings
- **docling.rs:** "entirely client-side — nothing is uploaded". Outputs Markdown, docling JSON, DocLang XML, LaTeX and Pandoc AST. It handles text-layer PDFs without models; scanned PDFs use `layout_heron_int8.onnx` (~68 MB, CPU) or `layout_heron.onnx` (~172 MB, GPU), PP-OCR (~10 MB) and TableFormer (~380 MB). Pre- and post-processing are in Rust/WASM and match the native pipeline. WebGPU is experimental: layout, text detection and the TableFormer encoder run on the GPU, while recognition and the TableFormer decoder stay on the CPU, with full CPU fallback. Models load from device upload, a local `.models/` folder, or Hugging Face. Mobile memory spikes are a known limitation — [docling.rs](https://docling-project.github.io/docling.rs/), repo [github.com/docling-project/docling.rs](https://github.com/docling-project/docling.rs)
- **EmbedPDF:** the `@embedpdf/plugin-layout-analysis` plugin on `@embedpdf/core`, with React, Svelte and Vue bindings. Uses PP-DocLayoutV3 (Apache-2.0) and TATR (MIT), ~60 MB each, on ONNX Runtime WASM/WebGPU with a PDFium-WASM engine. Labelled experimental — [EmbedPDF layout analysis](https://v2.embedpdf.com/layout-analysis)
- **fast·md:** a static site with four engines (text-layer parser, Tesseract for scans, two VLMs via Transformers.js), all running in the tab with WASM and WebGPU — [hessam-kk/Fast-md](https://github.com/hessam-kk/Fast-md)
- **HN Show:** "I'm running ML models for PDF layout analysis entirely in the browser" — [HN Showcase](https://hnshowcase.com/post/47063150/i-m-running-ml-models-for-pdf-layout-analysis-entirely-in-th) (not opened)
- **Native-only references:** Surya (OCR, layout, reading order, tables) is not a browser tool — [datalab-to/surya](https://github.com/datalab-to/surya). pdf2md (Rust, DocLayNet-YOLO) is native, and its online version is hosted — [deepdiy/pdf2md](https://github.com/deepdiy/pdf2md)
- **PaddleX-based PP-DocLayout in JS:** [ppu-doclayout](https://cdn.jsdelivr.net/npm/ppu-doclayout@1.0.0/README.md)

### Inferences
- docling.rs is the best reference for how to partition models between GPU and CPU in ORT-Web, and for which quantized graphs misbehave on WebGPU (int8 RT-DETR). Its reading-order and Markdown serialization presumably port Docling's Python logic (unverified), so studying it may save reimplementing Docling's reading-order rules.
- None of the projects found uses D-FINE specifically. A D-FINE-N fp16 (7.9 MB) detector would be much lighter than docling.rs's heron (68–172 MB) or EmbedPDF's PP-DocLayoutV3 (~60 MB), which is a real differentiator if you fine-tune it to similar accuracy on document classes.

### Gaps
- I didn't open the docling.rs repo, so its licence, ORT-Web version, PDF parser (pdfium or a custom one) and reading-order implementation are unconfirmed.
- I didn't find the video's specific "D-FINE + Granite-Docling 258M" project or repo, so the claim about running Granite-258M on top of D-FINE crops is unverified beyond the components each being shown to work.
