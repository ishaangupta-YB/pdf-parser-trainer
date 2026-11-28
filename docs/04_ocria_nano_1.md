# 04. LlamaIndex OCRia-nano-1: what it is, how it was trained, and whether it does the same thing

Sources: the blog post (https://www.llamaindex.ai/blog/introducing-ocria-nano-1, published 2026-11-23), the 15-page technical report, the HF model card and LICENSE, and the LiteParse and LiteParse-WASM READMEs. Full cited notes: `research_notes/Browser PDF layout parser research/llamaindex_ocria_nano.md`. All benchmark numbers below were run by LlamaIndex; no independent replication exists yet.

## Short answer

**Same goal, different machine.** Both turn PDFs into Markdown by reading the native text layer first, OCR-ing only where text is missing, and adding learned structure. But the video's model looks at **pixels** and outputs **region boxes**. OCRia-nano-1's structure model looks at **text units** (words and lines from the PDF text layer or from OCR) and outputs **relations** between them: which units share a table, row, column, cell, or block, plus a class per unit. It is also not one model and not a VLM.

## What it is

Seven small models, **8.1M parameters in total**, running on CPU inside LiteParse (Rust core, PDFium for native text, ONNX Runtime):

| Component | Params | Job |
|---|---|---|
| Text-line detector | 82k | DBNet-style segmentation of text lines on scanned regions |
| Script router | 39k | picks the recogniser, flags upside-down lines |
| Latin / World / RTL / CJK recognisers | 0.71 to 1.27M each | conv-only CTC line recognisers on 32-px-high crops |
| **LayoutNet** | **4.27M** | 6-layer transformer, width 256, over text units + 8 grid-projection signals + a small CNN image branch |

LayoutNet heads:
- node heads: is this unit in a table? in a header?
- pair heads: do these two units share a table / row / column / cell / block?
- class head: one of 13 layout classes

Tables come out of clustering the "same table / row / column / cell" graph, so you get cell structure directly (Markdown or HTML with colspan/rowspan). Outputs: Markdown, text, or JSON with word and line boxes.

Not handled: charts (kept as images, ParseBench-2 charts score 3.1) and equations on scans.

## How it was trained

- **Everything from scratch, supervised only.** No pretrained VLM or vision backbone; the license states it contains no third-party weights. No RL stage, no compute or GPU-hours disclosed.
- **Labels by distillation** from **OCRia-1**, LlamaIndex's 4B model fine-tuned from Qwen3.5-4B (87.0 on their ParseBench-2), plus PDF text layers, synthetic Wikipedia renders in 47 languages, and public human-labelled sets (HierText, GNHK, CORD, CORU, CATMuS, PMC Open Access).
- **Label filtering**: a line label is kept only if an independent reader (PP-OCRv6 or Tesseract) agrees within CER 0.15. Benchmarks were decontaminated by file hash and 8-word shingles.
- **Scale (approx.)**: ~35k text-layer pages + 30k synthetic pages + 381k public crops for OCR; 18.3k table pages + 7k PMC pages + 23.7k layout pages for LayoutNet. LayoutNet labels were made by grounding OCRia-1's HTML tables and blocks onto text units by word-box overlap.
- Ablations in the report: LayoutNet does not improve from 4.3M to 11.6M params; the detector does not improve from 0.08M to 1.48M. Their stated conclusion: future gains come from data, not size.

## Results (vendor-run)

| Benchmark | OCRia-nano-1 | Indra 1.1.2 | Marker (fast) | LiteParse + Tesseract |
|---|---|---|---|---|
| ParseBench-2 overall | **59.2** | 55.1 | 52.5 | 48.7 |
| olmOCR-bench | **60.9** | 60.8 | 60.8 | — |
| OmniParseBench | 74.8 | — | — | — |

GPU reference rows on ParseBench-2: OCRia-1 87.0, Chandra 2 78.9, MinerU2.5-Pro 76.9, PaddleOCR-VL 1.6 71.5. No OmniDocBench score is reported.

Two cautions:
1. ParseBench is LlamaIndex's own benchmark.
2. Their "Marker (fast)" olmOCR-bench score (60.8) is far below the 76.1 that AllenAI's leaderboard lists for Marker 1.10.1, so configurations differ. Re-run baselines yourself.

The most informative ablation (ParseBench-2):

| Configuration | Score |
|---|---|
| text layer only | 46.3 |
| text layer + LayoutNet, no OCR | 53.7 |
| OCR, no LayoutNet | 51.2 |
| full system | 59.2 |

Swapping in OCR models 2 to 9× larger added at most 0.9. **Structure, not OCR, is where the points are.** This is the strongest external evidence for the direction of our Phase 7 and Phase 10.

## Speed, browser, license

- 426 ms/page on one CPU core (p90 862 ms); 27.8 pages/s on 16 vCPUs.
- Browser: `@llamaindex/liteparse-wasm` runs the ONNX models via tract in WASM SIMD, single thread, ~1 to 4 s per scanned page. Latin-only without LayoutNet is 1.5 MB; all recognisers 13 MB; LayoutNet another 17 MB. No WebGPU build.
- **License: modified Open RAIL-M.** Free for research, personal use, and commercial use only for organisations under $2M revenue *and* under $2M funding. Anyone building a service that competes with LlamaParse is barred at any size. Ports to other languages count as derivatives. LiteParse itself is Apache-2.0.

For a personal learning project it is usable; for anything you might ship, treat it as a design reference, not a dependency.

## Side by side with the video's pipeline

| | Video (D-FINE + PDF.js + Granite-Docling) | OCRia-nano-1 |
|---|---|---|
| Structure input | page pixels | text units (+ small image branch) |
| Structure output | class boxes for any region, incl. text-free pictures | per-unit classes and pairwise groupings; tables with cells |
| Table cells | needs another model (Granite-Docling OTSL, TATR) | predicted directly |
| Reading order | heuristic | from block grouping + order logic |
| OCR | 258M VLM on crops (Python in the demo) | tiny CTC recognisers (plain text only) |
| Formulas | VLM can emit LaTeX | not on scans |
| Browser path | WebGPU, 8 MB detector | WASM CPU, ~30 MB stack |
| License | Apache-2.0 (D-FINE weights) | revenue/funding-gated RAIL-M |

## What to take from it for this project

1. Keep the pixel detector for regions and figures (it sees things with no text), but add a **text-unit relation model** over PDF.js items for tables and reading order. DocLayNet-v1.2 ships `pdf_cells` per region, which is exactly the supervision such a model needs (Phase 10 of the plan).
2. Distillation from a big teacher is how a 4M-param model gets good labels cheaply. We can do the same with an Apache-2.0 teacher (Docling Heron, or our own D-FINE-L/X trained at 1024).
3. Measure end-to-end, not just mAP. Their biggest jump came from a component that mAP would never score.
