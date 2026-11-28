# LlamaIndex OCRia-nano-1 (the "OCRIA Nano 1" release)

Sources read in full: the blog post (HTML text extracted directly), the 15-page technical report PDF, the Hugging Face model card, the model LICENSE, the HF repo file list and config, the LiteParse GitHub README, the LiteParse WASM README, the LiteParse docs page for OCRia-nano, and the Hacker News threads. The exact name is **OCRia-nano-1**. The blog post went up Nov 23, 2026, by Logan Markewich and Gauthami Polasani. The technical report is by Logan Markewich and Simon Suo.

Primary URLs:
- Blog: https://www.llamaindex.ai/blog/introducing-ocria-nano-1
- Tech report: https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf
- HF: https://huggingface.co/llamaindex/OCRia-nano-1
- LiteParse: https://github.com/run-llama/liteparse
- Docs: https://developers.llamaindex.ai/liteparse/guides/ocria-nano/

## 1. What it is: model type, size, architecture, inputs and outputs

### Takeaway
OCRia-nano-1 is **not** an end-to-end VLM and has no LLM or base VLM inside it. It is a modular pipeline of seven small CPU models, 8.1M parameters in total, that runs inside LiteParse:
- a DBNet-style text-line detector
- a script router
- four CTC line recognizers
- "LayoutNet", a 4.3M-parameter transformer that takes the text units (from the PDF text layer or from OCR) and predicts table structure (table, row, column and cell membership) plus 13 layout block classes, with a small CNN image branch for visual context

LiteParse reads native PDF text with PDFium and runs OCR only where that text is missing or unusable. The final output is Markdown, plain text, or JSON with bounding boxes.

### Cited Findings
- The blog calls it "an extremely lightweight 8.1M-parameter model that brings fast, accurate document parsing to your local CPUs". It "combines seven specialized document models with 8.1 million parameters in total, bringing text recognition, table structure, and layout recovery to LiteParse". — [Blog](https://www.llamaindex.ai/blog/introducing-ocria-nano-1)
- Component parameter counts, taken from the released weights (Table 1) — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf); [HF card](https://huggingface.co/llamaindex/OCRia-nano-1):
  - det (text-line detector): 0.08M
  - router (script router): 0.04M
  - latin_rec: 0.80M (int8, 791 characters)
  - world_rec: 0.97–0.98M (about 17 scripts)
  - rtl_rec: 0.71M (Arabic and Hebrew)
  - cjk_rec: 1.27M
  - layout_net: 4.27M
  - Total: 8.1M. The OCR stack is about 3.86–3.9M.
- **Line detector:** "a small segmentation network from the DBNet family". It predicts one map of shrunken line cores, and connected components of that map grow back into rotated quads. It has 82k parameters, is built almost entirely from depthwise-separable convolutions, and runs on pages resized to a long side of 1600 px. Boxes are cut at column gutters and printed column rules. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- **Recognizers:** convolution-only CTC models over 32-pixel-high line crops. Each has a convolutional stem, then token mixers, then a linear head over the script's character set. Greedy decoding runs inside the exported ONNX graph. The CJK recognizer uses a stride of 8 px per CTC step. The router (39k parameters) predicts the script family and whether the line is upside down. If a page's Latin reading is unusually uncertain, a sample of its lines is re-read by every recognizer. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- **LayoutNet** — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf):
  - It is a "6-layer pre-norm transformer at width 256" over **text units**. Units are "runs of text split heuristically where a table cell or layout block could have a boundary", and their text comes from embedded PDF data or OCR.
  - Each unit's features: geometry and position, text shape (digits, case, punctuation, length), PDF style where available (masked during training), 8 grid-projection signals from LiteParse, and detected ruling lines.
  - A strided CNN turns a greyscale page screenshot into patch tokens. Each unit samples the feature map under its box, and the top encoder layers cross-attend to the image tokens.
  - Node heads predict whether a unit is in a table or header. Pair heads predict whether two units share a table, row, column, cell, or layout block. A class head assigns one of 13 classes: text, heading, title, page header and footer, list, table, caption, footnote, formula, code, figure text, key-value.
  - Tables are decoded by clustering the same-table graph. Layout blocks are connected components of the same-block graph.
- **How the report contrasts LayoutNet with pixel detectors:** "Visual models like Heron and TableFormer detect regions from page pixels. LayoutNet instead labels the text pieces that LiteParse already has, from either the PDF text layer or OCR. In one pass it assigns them to table cells and to 13 block classes, and a small image branch adds visual context." — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- LayoutNet's tables claim their lines first. LiteParse's heuristic table detectors then run on the remaining lines, and a heuristic table is kept only if LayoutNet's mean table probability is at least 0.3. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- **Inputs** — [HF card](https://huggingface.co/llamaindex/OCRia-nano-1); [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf):
  - PDFs, images, and Office documents (converted by LiteParse).
  - Pages render at 250 DPI for OCR by default. The report says this "matched 300 dpi on benchmarks with about a third fewer pixels".
  - On mixed pages, text that the PDF already provides is masked out of the render, so OCR reads only what is missing.
- **Outputs** — [HF card](https://huggingface.co/llamaindex/OCRia-nano-1); [Blog](https://www.llamaindex.ai/blog/introducing-ocria-nano-1):
  - Markdown, text, or JSON.
  - Tables as Markdown tables, or as HTML with colspan/rowspan for spanning cells.
  - Headings and lists come from LayoutNet's classes.
  - Page headers and footers are removed by default (`--keep-headers-footers` keeps them).
  - `--extract-blocks` gives JSON blocks (heading, paragraph, table, figure, and so on) with boxes and links to their text items.
  - Words and lines come as JSON text items with bounding boxes and OCR confidence.
- **What it cannot do:**
  - There is no chart model: "Nano has no chart model and keeps charts as images". — [Blog](https://www.llamaindex.ai/blog/introducing-ocria-nano-1)
  - "equations on scanned pages are not recovered at all (olmOCR-bench old-scans math)". — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- The HF card says the files "are not a standalone model with its own inference script". LiteParse does the page rendering, detector, router and recognizers, the merge with the PDF text layer, LayoutNet, and the output writing. — [HF card](https://huggingface.co/llamaindex/OCRia-nano-1)
- LiteParse is a Rust core with bindings: NAPI for Node, PyO3 for Python, wasm-bindgen for the browser. Text extraction uses the "PDFium C library", at "~2-5ms per page". — [LiteParse README](https://github.com/run-llama/liteparse)

### Inferences
- There is no "base model", no vision encoder in the VLM sense, and no input resolution in the VLM sense. Every component was trained from scratch on distilled labels. The Latin recognizer ablation explicitly says "trained from scratch", and the license's Attachment B says the model "does not include third-party model weights".
- The 13 layout classes look close to DocLayNet-style classes, with code and key-value added. They are assigned per text unit, not per regressed box.

### Gaps
- The report does not give exact input dimensions for LayoutNet's image branch (screenshot resolution or patch size), or the exact token-mixer design in the recognizers.

## 2. Training: data, labels, stages, compute, teacher

### Takeaway
Each component is trained with supervised learning on labels distilled from LlamaIndex's 4B VLM **OCRia-1**, a fine-tune of Qwen3.5-4B, plus PDF text layers, synthetic rendered text, and permissive public datasets. Labels are filtered by agreement between two readers (character error rate at most 0.15). The report mentions no pretraining or RL stage and gives no compute figures.

### Cited Findings
- "We trained Nano through model distillation, using OCRia-1 to help generate text transcriptions, table annotations and layout labels for its training documents." — [Blog](https://www.llamaindex.ai/blog/introducing-ocria-nano-1)
- The teacher, OCRia-1, "is a 4B fine-tune of Qwen3.5-4B". It scores 87.0 on ParseBench-2 and parses "between 2 and 10 pages per second on a single B200". — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- Training data (Table 2; sizes are after filtering) — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)

  | Source | How labels were made | Size | Trains |
  |---|---|---|---|
  | Web-crawled PDFs (text layer) | PDFium text, kept only if PP-OCRv6 agrees | 35.2k pages | det, all recognizers, router |
  | Scans from the same crawl | PP-OCRv6 text, kept only if a second reader agrees | 10.1k pages | det, Latin |
  | Synthetic Wikipedia sentences, 47 languages | exact source text | 30.0k pages | det, all recognizers, router |
  | Grounded OCRia-1 SFT corpus (6 sets) | text plus word boxes | 11.1k pages | det, Latin, RTL, world |
  | Grounded scans with an invisible OCR layer | layer text and corpus text must agree | 4.8k crops | world |
  | Handwriting from Wikimedia Commons | PP-OCRv6 box plus OCRia-1 text | 2.2k pages | Latin |
  | Typewriting from CIA CREST | Tesseract box plus OCRia-1 text | 400 pages | Latin |
  | Table cells and IDs | PDF text, or exact for synthetic | 658k crops | Latin |
  | Public datasets: HierText, GNHK, CORD, CORU, CATMuS | human | 381k crops | det, Latin, RTL |
  | **LayoutNet:** corpus tables from the OCRia-1 SFT corpus (9 sets) | HTML tables grounded to text units | 18.3k pages | LayoutNet |
  | **LayoutNet:** PMC Open Access (CC BY, BY-SA, CC0) | OCRia-1 tables from a direct call, text-matched | 7.0k pages | LayoutNet |
  | **LayoutNet:** layout from the OCRia-1 SFT corpus (18 sets) | layout blocks, 13 classes | 23.7k pages | LayoutNet |

- "We reuse table and layout annotations from LlamaParse's agentic pipeline and ground them using layout blocks and word boxes." HTML table annotations give rows and columns but no boxes, so each text unit is assigned to an annotated cell using word-box overlap and text matching. Those assignments then define the pairwise labels: same table, row, column, cell. Chart values that OCRia-1 transcribed as tables are dropped because they cannot be grounded to the input. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- **Agreement filter:** an independent reader (PP-OCRv6 or Tesseract) re-reads each line, and the label is kept only if the two agree to within a character error rate of 0.15. On the text-layer data this drops 3% of Latin lines, 63% of RTL lines, and 53% of world-script lines. Synthetic text makes up for the loss. Scripts with little real data (Ethiopic, Armenian, Lao, most Indic scripts) rely mostly on synthetic pages. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- **Augmentation:**
  - An online scan simulator applies perspective warps, paper texture, uneven lighting, fax binarisation, show-through, blur, and compression.
  - Photos, halftones, and barcodes are pasted in as negatives.
  - Recognizer crops get random crop jitter, perspective and elastic warps, ruled paper and bleed-through, low resolution, blur, JPEG, noise, faded or heavy ink, binarisation, and slight skew.
  - Recognizers train at batch size 128 with a cosine LR schedule.
  - The Latin recognizer is quantized to int8 with static QDQ in ONNX Runtime.

  — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- **Licensing hygiene:** sources under non-commercial or no-derivatives licenses (for example IAM and FUNSD) are excluded. **Decontamination:** file hashes and 8-word text shingles are checked against ParseBench-1 and -2, OmniParseBench, olmOCR-bench, OpenDataLoader-Bench, and BHL. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- The Latin recognizer gains with size: 0.76M → 9.56M lowers HierText CER from 0.162 to 0.116 and adds 0.7 overall on ParseBench-2. The detector shows no gain from 0.08M to 1.48M. LayoutNet shows no gain from 4.3M to 11.6M (59.2 vs 59.2). The authors expect better data, not bigger models, to drive future gains. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)

### Inferences
- In short, the recipe is: many small supervised models, with labels produced by (a) PDF text layers, (b) a 4B VLM teacher, and (c) cross-checking against PP-OCRv6 or Tesseract. The labelled corpus is modest, roughly 50k pages for LayoutNet. LayoutNet's labels come from mapping teacher HTML tables and layout blocks onto PDF text units.

### Gaps
- The report gives no GPU hours, hardware, or epoch counts. It mentions no RL or GRPO stage and no pretraining stage. None of these training details are public.
- It does not say how many pages make up the full OCRia-1 SFT corpus, or which datasets the "sets" are.

## 3. Evaluation: benchmarks and comparisons

### Takeaway
The headline numbers are:
- ParseBench-2: 59.2 overall, 59.5 on tables
- OmniParseBench: 74.8
- ParseBench-1: 52.7
- olmOCR-bench: 60.9
- BHL historical-print CER: 0.048

That beats the CPU baselines Indra 1.1.2, Marker (fast), and LiteParse+Tesseract, with a near-tie against Indra on olmOCR-bench and on forms. It is far below GPU VLMs: OCRia-1 scores 87.0 on ParseBench-2 and Chandra 2 scores 78.9. It does not report OmniDocBench at all.

### Cited Findings
- Main comparison (Table 3). "OCRia-nano" below means LiteParse + OCRia-nano-1. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf); [HF card](https://huggingface.co/llamaindex/OCRia-nano-1)

  | System | ParseBench-2 | OmniParseBench | ParseBench-1 | olmOCR-bench | BHL CER | pages/s on 16 vCPU |
  |---|---|---|---|---|---|---|
  | LiteParse (Tesseract) | 48.7 | 42.3 | 40.5 | 45.7 | 0.275 | 14.2 |
  | Indra 1.1.2 | 55.1 | 70.9 | 42.6 | 60.8 | 0.062 | 29.6 |
  | Marker (fast) | 52.5 | 69.8 | 40.4 | 60.8 | 0.067 | 24.7 |
  | **OCRia-nano** | **59.2** | **74.8** | **52.7** | **60.9** | **0.048** | 27.8 |
  | *Published GPU/cloud numbers:* | | | | | | |
  | OCRia-1 | 87.0 | – | 82.8 | 84.6 | – | – |
  | Chandra 2 | 78.9 | 90.1 | 70.6 | 85.8 | 0.029 | – |
  | Infinity-Parser2-Pro | 78.5 | 87.0 | 71.2 | 87.6 | – | – |
  | LightOnOCR-3 4B | 78.4 | 82.9 | 75.3 | 86.3 | 0.031 | – |
  | Mistral OCR 4.1 | 69.3 | 89.5 | – | 81.9 | – | – |

- ParseBench-2 by dimension (Table 4). Columns are Overall / Text / Formatting / Tables / Charts / Layout / Forms. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
  - OCRia-nano: 59.2 / 68.5 / 82.2 / 59.5 / 3.1 / 72.4 / 69.8
  - Indra: 55.1 / 68.4 / 76.1 / 47.6 / 3.1 / 65.2 / 70.2
  - Marker: 52.5 / 62.5 / 75.5 / 43.6 / 3.1 / 61.0 / 69.2
  - LiteParse+Tesseract: 48.7 / 58.8 / 78.0 / 36.2 / 1.2 / 49.4 / 68.5
  - GPU/cloud references:
    - OCRia-1: 87.0 / 87.0 / 92.7 / 89.9 / 77.4 / 89.2 / 85.6
    - Reducto: 84.9 / 81.8 / 82.6 / 84.9 / 89.1 / 86.0 / 85.2
    - Datalab (accurate): 84.1 / 91.1 / 92.5 / 90.4 / 67.8 / 82.4 / 80.6
    - Chandra 2: 78.9 / 77.2 / 88.8 / 85.6 / 62.5 / 80.6 / 78.7
    - MinerU2.5-Pro: 76.9 / 77.1 / 79.0 / 80.6 / 64.0 / 86.2 / 74.5
    - PaddleOCR-VL 1.6: 71.5 / 73.3 / 79.4 / 73.0 / 57.5 / 74.5 / 71.2
    - Mistral OCR 4.1: 69.3 / 85.0 / 81.9 / 81.8 / 1.2 / 85.9 / 79.7
    - Azure DI Layout: 66.8 / 79.8 / 77.8 / 77.6 / 1.5 / 83.9 / 80.3
- OmniParseBench subscores: text 59.3, tables 74.3, layout 90.9. The default configuration scores 14.5 on tables. olmOCR-bench headers-and-footers goes from 50.8% to 88.2%. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- BHL IMPACT, 2,165 historical pages, CER (Table 8): dots.mocr 0.024, chandra-ocr-2 0.029, PP-OCRv6-medium 0.034, OCRia-nano 0.048, Indra 0.062, tesseract-5 0.064, Marker 0.067. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- Contribution of each stage on ParseBench-2 (Table 7). The same four configurations on OmniParseBench score 35.1 / 58.6 / 49.6 / 74.8. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
  - PDF text layer only: 46.3
  - plus LayoutNet, no OCR: 53.7
  - plus OCR, no LayoutNet: 51.2
  - full release: 59.2
- Swapping in other OCR, with LayoutNet on (ParseBench-2 overall): Tesseract 56.9, PP-OCRv5 mobile 58.7, PP-OCRv6 tiny 58.9, OCRia-nano OCR 59.2, PP-OCRv6 small 59.9, PP-OCRv6 medium 60.2. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- LayoutNet variants (ParseBench-2 overall): tables-only 55.3, joint d192 58.3, plus image branch 59.2. Adding layout heads raises layout from 53.0 to 69.7. The image branch adds 1.8 table points and 3.0 layout points. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- **Protocol:**
  - ParseBench-2 is v2.07, scored with the official parse-bench 2.2.0. Its overall score is the mean of six dimensions, and scoring is severity-aware.
  - CPU results are LlamaIndex's own runs. GPU/cloud ParseBench-2 numbers are re-scored from published outputs.
  - ParseBench-1 and -2 and the OCRia-1 report are LlamaIndex's own benchmarks or papers. OmniParseBench is from Datalab.

  — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- The blog says it is "more accurate at parsing tables/layouts compared to Marker, PP-OCRv6 tiny, Tesseract" and sets "a new accuracy–speed Pareto frontier among the lightweight parsers we evaluated". — [Blog](https://www.llamaindex.ai/blog/introducing-ocria-nano-1)

### Inferences
- These are vendor-run evaluations, and the primary benchmark is the vendor's own (ParseBench-2). I found no independent replication. The repo gives a reproduction command: `parse-bench run liteparse_ocria_nano --dataset parsebench-2`.
- Most of the gain comes from LayoutNet, the table and layout model, not from OCR. On born-digital PDFs, a text layer plus LayoutNet already reaches 53.7 with no OCR at all.
- None of the comparisons in the request appear: OmniDocBench v1.5/1.6, dots.ocr on the main tables, DeepSeek-OCR, olmOCR-2 (only cited as a benchmark), Nanonets-OCR2, or Granite-Docling. Of the requested models, only PaddleOCR-VL 1.6, MinerU2.5-Pro, Chandra 2, and LightOnOCR-3 show up, and only as GPU reference rows.

### Gaps
- There are no OmniDocBench numbers, and no direct comparison to Granite-Docling, DeepSeek-OCR, Nanonets-OCR2, or a D-FINE / DocLayout-YOLO layout detector.
- I found no independent third-party benchmark of OCRia-nano-1.

## 4. Speed, hardware, browser support, size, license, availability

### Takeaway
It runs on CPU only through ONNX Runtime, at 27.8 pages/s on 16 vCPUs or 426 ms per page on one core. It also runs **in the browser** through `@llamaindex/liteparse-wasm`, with the ONNX models executed by tract in WASM SIMD on one thread. Browser OCR takes about 1–4 s per scanned page on a laptop. The full model files total about 30 MB, and a Latin-only setup without LayoutNet is 1.5 MB.

The weights are open but **not open-source**. They are under a modified Open RAIL-M license:
- free for research and personal use, and for commercial use by organizations under $2M in revenue **and** under $2M in total funding
- a commercial license is required above those thresholds
- any "Competing Service" to LlamaParse or LlamaCloud is barred at any size

LiteParse itself is Apache-2.0.

### Cited Findings
- **Speed:**
  - "426 milliseconds per page on a single core, with 90% of measured pages finishing within 862 milliseconds". These timings include the full LiteParse pipeline.
  - 27.8 pages/s with 16 single-core workers, which is 2× LiteParse's default Tesseract setup.

  — [Blog](https://www.llamaindex.ai/blog/introducing-ocria-nano-1)
- Speed by configuration (Table 5): ParseBench-2 score / pages/s on 16 vCPU / ms per page mean and p90. Hosts were AMD EPYC and Intel Xeon on Azure, AWS, and GCP. The workload was 300 random ParseBench-1 pages. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
  - Tesseract: 48.7 / 14.2 / 751, 2,420
  - Tesseract + LayoutNet: 56.9 / 12.8 / 859, 2,626
  - Indra: 55.1 / 29.6 / 440, 871
  - Marker: 52.5 / 24.7 / 578, 1,111
  - PP-OCRv6 tiny + LayoutNet: 58.9 / 14.7 / 773, 1,568
  - PP-OCRv6 small + LayoutNet: 59.9 / 5.7 / 1,963, 4,988
  - OCRia-nano OCR only: 51.2 / 37.2 / 325, 751
  - OCRia-nano release: 59.2 / 27.8 / 426, 862
  - LayoutNet adds about 100 ms per page on one core.
- **Runtime:**
  - The models run "in-process in LiteParse's Rust engine on ONNX Runtime", CPU execution provider only.
  - On macOS, LayoutNet uses "a plain-Rust implementation of the same weights".
  - The installed package is 59.9 MB on Linux and 75.3 MB on macOS, of which "30 MB are the models and the rest is ONNX Runtime".

  — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- **Browser and edge** — [HF card](https://huggingface.co/llamaindex/OCRia-nano-1); [LiteParse WASM README](https://github.com/run-llama/liteparse/blob/main/packages/wasm/README.md):
  - "LiteParse runs the ONNX models on ONNX Runtime natively and on tract in WebAssembly."
  - "In WebAssembly the models run on one thread: about 1–4 s per scanned page on a laptop."
  - It runs in browsers, Node 16.4+, Deno, and Cloudflare Workers, and needs WASM SIMD.
  - Models download on first use from HF with a sha256 check. You can self-host them or pass the bytes in directly.
  - API: `OcriaNano.fromUrl({ scripts: ["latin"], layout: false })` loads the smallest set.
  - WASM output matches native on clean pages. On very noisy scans "a few characters can differ" because of int8 rounding differences.
  - Pages that have a text layer are not OCR'd.
- **WASM download sizes:** detector + router + Latin recognizer 1.5 MB, all four recognizers 13 MB, LayoutNet (`tablenet.bin`) 17 MB. — [LiteParse WASM README](https://github.com/run-llama/liteparse/blob/main/packages/wasm/README.md)
- **HF repo files:** `det.onnx` 348 KB, `router.onnx` 159 KB, `rec_latin.onnx` 944 KB, `rec_rtl.onnx` 2.8 MB, `rec_world.onnx` 3.9 MB, `rec_cjk.onnx` 5.1 MB, `tablenet.bin` 17.1 MB, `tablenet.onnx` 17.2 MB. The repo was created 2026-11-03. As of 2026-11-28 it showed about 10k downloads and 402 likes. — [HF API](https://huggingface.co/api/models/llamaindex/OCRia-nano-1)
- **Install** — [HF card](https://huggingface.co/llamaindex/OCRia-nano-1); [Docs](https://developers.llamaindex.ai/liteparse/guides/ocria-nano/):
  - `pip install liteparse`, `npm i -g @llamaindex/liteparse`, or `cargo install liteparse`
  - then `lit models pull ocria-nano` (60–75 MB including ONNX Runtime)
  - after that, `lit parse doc.pdf --format markdown`. Once pulled, it becomes the default OCR backend.
- I found no GGUF build and no WebGPU path. The documented browser path is tract on the CPU through WASM SIMD. — [HF card](https://huggingface.co/llamaindex/OCRia-nano-1); [LiteParse WASM README](https://github.com/run-llama/liteparse/blob/main/packages/wasm/README.md)
- **License text** — [LICENSE](https://huggingface.co/llamaindex/OCRia-nano-1/blob/main/LICENSE):
  - Attachment A §2 prohibits use "(a) for any purpose if You (your employer...) generated more than two million US Dollars ($2,000,000) in gross revenue in the prior year... (b)... raised more than two million US dollars ($2,000,000) in total equity or debt funding... or (c) to provide, or as part of, a Competing Service, whatever Your revenue or funding, except for Research Purposes."
  - "Licensed Code" covers the charsets, config, and metadata files. Ports to other languages or frameworks count as derivatives, and "The Licensed Code is not open-source software."
- **HF card summary:** "Free for personal use, and for commercial use by organizations under $2M in annual revenue and under $2M in total funding. Commercial license needed above those thresholds, and for any use in a document parsing, OCR or extraction product or service that competes with LlamaParse or LlamaCloud." — [HF card](https://huggingface.co/llamaindex/OCRia-nano-1)
- The model is local-only through LiteParse. The blog positions OCRia-1, not Nano, as the LlamaParse / API model for hard documents. — [Blog](https://www.llamaindex.ai/blog/introducing-ocria-nano-1)
- **Community reaction:**
  - The Show HN post (9 points, 3 comments) is [HN thread](https://news.ycombinator.com/item?id=50615375).
  - In it, the poster (cheesyFish) wrote: "My favorite part of the stack was getting WASM to work (you can run OCR entirely in your browser with LiteParse + OCRia-nano-1)". — [HN comment](https://news.ycombinator.com/item?id=50616047)
  - Another HN post of the blog got 2 points and no comments ([HN](https://news.ycombinator.com/item?id=50651970)).
  - Web search found no Reddit or X discussion.

### Inferences
- The model can run in a browser today, but LayoutNet adds 17 MB to download and OCR is single-threaded in WASM. For a browser-first product that sells to companies above the revenue or funding thresholds, or that offers a document-parsing service, the weights cannot be used commercially without a license from LlamaIndex. Clean-room re-implementation of the inference code does not escape the license either, because the license treats ports of the Licensed Code as derivatives.

### Gaps
- There are no published numbers for LayoutNet latency in WASM specifically, or for full-pipeline browser throughput on born-digital PDFs. The only figure is "1–4 s per scanned page".
- No first-party X or LinkedIn announcement text was retrieved, because I did not search those platforms beyond web search.

## 5. How it compares to the "D-FINE layout detector + PDF.js text + Granite-Docling crop OCR" pipeline

### Takeaway
It solves the same overall problem: born-digital text first, OCR only where needed, then layout and tables, then Markdown. It has the same hybrid "native text layer + learned structure" philosophy. **But the structure model works differently.**
- **D-FINE** is a pixel-space object detector. It regresses region boxes and classes from the page image.
- **OCRia-nano-1's LayoutNet** is a graph/transformer **over the extracted text units**. It predicts node labels (in table, header) and pairwise "same table / row / column / cell / block" relations, plus 13 block classes. Only a small CNN image branch supplies pixels.

So LayoutNet outputs table cell structure directly, which a D-FINE detector does not; D-FINE needs a separate table-structure step. But LayoutNet has no region boxes for elements that contain no text: figures and charts are not modelled, and "keeps charts as images" in the blog's words. Its OCR is a classic detector plus tiny CTC line recognizers (0.7–1.3M each), **not** a VLM over crops. That makes it far smaller and faster than Granite-Docling crop OCR, but it cannot do formula-to-LaTeX on scans, chart-to-table, or table-structure transcription from crops.

### Cited Findings
- **Text extraction:** LiteParse reads native text with PDFium at about 2–5 ms per page, then runs page checks and OCRs only scans, image-only regions, and invisible or garbled text layers. On mixed pages, existing text is masked out of the OCR render. — [LiteParse README](https://github.com/run-llama/liteparse); [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- The original LiteParse launch (Mar 19, 2026) had "Tesseract.js is built in". The current LiteParse is a Rust core using PDFium. I found no PDF.js reference in the current README. — [LiteParse launch blog](https://www.llamaindex.ai/blog/liteparse-local-document-parsing-for-ai-agents); [LiteParse README](https://github.com/run-llama/liteparse)
- **Layout and tables:** "Visual models like Heron and TableFormer detect regions from page pixels. LayoutNet instead labels the text pieces that LiteParse already has... In one pass it assigns them to table cells and to 13 block classes, and a small image branch adds visual context." — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- **OCR:** "a detector finds text lines, each line is cropped and straightened, and a CTC recognizer reads the crop. PP-OCR popularised this pipeline". — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)
- **Limits:**
  - There is no chart model.
  - Scanned equations are not recovered.
  - Layout grounding (72.4) trails VLM parsers (80–89).
  - Handwriting and low-resource scripts are the weakest areas.

  — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf); [Blog](https://www.llamaindex.ai/blog/introducing-ocria-nano-1)
- **Value of the structure model:** on ParseBench-2, text layer only scores 46.3, and adding LayoutNet without OCR gives 53.7. — [Tech report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)

### Inferences
- **Text source.** Both pipelines prefer the embedded PDF text layer. LiteParse uses PDFium (native, and the WASM build presumably compiles the Rust core plus PDFium to WASM, though the WASM README does not name PDFium). The comparison pipeline uses PDF.js. These do the same job.
- **Layout.** D-FINE gives region boxes with classes from pixels, so it can box figures, charts, and pictures with no text, and it works the same on scans. LayoutNet gives classes and groupings for text units only, which depends on good text-unit segmentation. In exchange, it also predicts table row, column, and cell membership.
  - A D-FINE pipeline needs an additional table-structure recognizer, or a VLM such as Granite-Docling on table crops, to get cell structure.
  - LayoutNet does it in the same 4.3M-parameter pass.
- **OCR and recognition.** Granite-Docling is a VLM (background knowledge, not re-verified in this task: IBM's model is about 258M parameters and emits DocTags with tables, code, and equations). Run on crops, it can read tables, formulas, and code into structured markup. OCRia-nano's CTC recognizers only output plain line text. Structure comes entirely from LayoutNet, and scanned math is not recovered.
- **Speed and size in the browser.**
  - OCRia-nano: about 30 MB of models in total, CPU WASM, 1–4 s per scanned page single-threaded.
  - D-FINE plus a ~258M VLM on crops would be much heavier per page in the browser, and would realistically need WebGPU. That is my inference; nothing in these sources benchmarks it.
- **For a browser layout-parser project:**
  - OCRia-nano-1 is the closest existing *open-weight, in-browser* reference for "native text + learned structure". It is a design reference, but its license blocks commercial or competing use above the $2M thresholds.
  - Its biggest gains came from a text-unit relation model, not from a better OCR model. That suggests a text-unit graph model on top of PDF.js text items could be a cheaper alternative or complement to a pixel D-FINE detector for born-digital PDFs, while D-FINE remains better for figures and charts and for region boxes on scans.

### Gaps
- No source directly benchmarks OCRia-nano-1 against D-FINE, DocLayout-YOLO, PP-DocLayout, or Granite-Docling, so any head-to-head accuracy or speed claim would be speculation.
- The WASM README does not say whether the browser build uses PDFium compiled to WASM or another PDF backend.
