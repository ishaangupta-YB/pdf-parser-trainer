# web: in-browser PDF → Markdown (starter for Phases 6 and 7)

PDF.js 6.5.438 renders the page and supplies the text layer, onnxruntime-web 1.31.1 runs the D-FINE layout detector (WebGPU, WASM fallback), and `src/parser.js` turns boxes + text into Markdown.

## Run

```bash
npm install
mkdir -p models && curl -L -o models/layout_fp16.onnx https://huggingface.co/avbiswas/dfine-nano-doclaynet/resolve/main/onnx/layout_fp16.onnx
npm run serve          # http://localhost:8080 (COOP/COEP headers on, so WASM can use threads)
```

Open the page, pick a PDF. `?ep=wasm` forces the CPU backend.

## Golden test (headless Chromium)

```bash
python test/make_golden.py   # Python reference detections (needs torch, transformers, pypdfium2)
npm test                     # EP=webgpu npm test on a machine with a GPU
```

Checks that the browser's detections match Python (IoU > 0.5, same class) on page 1 of the ResNet paper, and that the reading order of the title block and both columns is correct.

Result in this repo's sandbox (CPU-only container, WASM backend, 2026-11-28): **19/19 detections matched, 19/19 same class**, reading order correct. Detection took ~1.9 to 2.9 s on WASM in a 4-core container; the video reports ~164 ms on WebGPU. WebGPU timing has not been measured here (no GPU).

## What it does beyond the video's demo

| Issue seen in the video / our check | Fix in `src/parser.js` |
|---|---|
| Middle authors dropped (best box 0.43 < 0.50 threshold) | coverage fallback: promote a low-score query covering uncovered text, else attach by margin, else orphan Text region |
| Authors printed out of order | column-first recursive XY-cut with a column-likeness check; headers first, footers last |
| Rotated text (arXiv side stamp) got a wrong box | rotation-aware text boxes from the full PDF.js transform |
| Tiny page-number boxes miss their text | nearest-region fallback in text assignment |

Still open (see `docs/03_implementation_plan.md`): model errors like "Jian Sun" → Caption (fix with training), per-class thresholds, table structure, formulas, OCR for scanned pages, WebGPU TopK fallback measurement, de-hyphenation of real hyphens ("high-level" → "highlevel").
