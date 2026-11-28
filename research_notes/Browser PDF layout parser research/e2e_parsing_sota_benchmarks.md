# End-to-end PDF -> Markdown parsing: SOTA systems and benchmarks (as of 2026-11-28)

Scope note: research done 2026-11-28 with about 15 web fetches and searches. Every number below has a source link. Numbers marked **[self-reported]** come from the model authors. Numbers marked **[unverified]** come from my background knowledge and could not be confirmed this session. The report writer should not present [unverified] items as fact.

## Q1. End-to-end parsing benchmarks: what they are, how they are run, licenses

### Takeaway
OmniDocBench is the de facto leaderboard for end-to-end PDF->Markdown parsing. It moved from v1.5 (Sep 2025) to v1.6 (Apr 2026, 1,651 pages) and then v1.7 (Apr 30 2026). The other major benchmark is olmOCR-bench: 1,403 PDFs and 7,010 pass/fail unit tests under ODC-BY. ParseBench (LlamaIndex, Apr 2026) is a newer benchmark for enterprise and agent use. Both OmniDocBench and olmOCR-bench can be scored locally from a folder of per-page Markdown files. OmniDocBench is research-only, non-commercial data. olmOCR-bench is ODC-BY.

### Cited Findings

**OmniDocBench (opendatalab, CVPR 2025)**
- Timeline: accepted at CVPR 2025 (news item dated 2025/03/10). v1.5 released 2025/09/25, adding a hybrid matching algorithm and CDM in the metrics. v1.6 released 2026/04/10, adding 296 pages and "Multi-Granularity Adaptive Matching (MGAM)". 2026/04/30: "Updated from v1.6 to v1.7", plus a Qianfan-OCR entry. 2026/07/27: EvalScope integration. Latest leaderboard news is 2026/11/26 (Sangfor-OCR). The README leaderboard is still labeled "v1.6_full", so it is unclear which version the leaderboard actually uses. — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)
- Size: "1651 PDF pages, covering 10 document types, 5 layout types, and 5 language types". — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)
- Overall metric: `Overall = ((1 - text Edit distance) * 100 + table TEDS + formula CDM) / 3`. Reading order is reported separately as normalized edit distance and is not part of Overall. TEDS-S (structure-only TEDS) is also reported. — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)
- The text metric is normalized edit distance on text blocks. The formula metric is CDM (Character Detection Matching, from the UniMERNet project), which renders formulas to images and matches characters, so it needs TeX Live. The table metric is TEDS. Other metrics in the toolkit: BLEU, METEOR, and COCODet mAP/mAR for layout detection. — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)
- License: Apache-2.0 code. The dataset is "for research purposes only and not for commercial use". — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)
- Paper: arXiv 2412.07626. — [arXiv](https://arxiv.org/abs/2412.07626)

**olmOCR-bench (AllenAI, released with olmOCR, arXiv 2502.18443, Feb 25 2025)**
- 1,403 PDFs and 7,010 unit tests. — [HF dataset card](https://huggingface.co/datasets/allenai/olmOCR-bench)
  - PDFs / tests per category: arXiv Math 522 / 2,927; Old Scans Math 36 / 458; Tables 188 / 1,020; Old Scans 98 / 526; Headers Footers 266 / 753; Multi Column 231 / 884; Long Tiny Text 62 / 442.
- Test types: Text Present 721, Text Absent 823 (headers, footers and page numbers must not appear), Reading Order 1,061 (relative order of two spans), Table 1,020 (cell values and their neighbors), Math 3,385 (formula symbol layout checked by rendering). The leaderboards also show a "Base"/"Baseline" column. — [HF dataset card](https://huggingface.co/datasets/allenai/olmOCR-bench)
- License: ODC-BY-1.0, for research and educational use under AI2's Responsible Use Guidelines. — [HF dataset card](https://huggingface.co/datasets/allenai/olmOCR-bench)
- Running it: `pip install -e .[bench]`, then `playwright install chromium` for the math rendering tests. Download the data from HF into `./olmOCR-bench`, then run `python -m olmocr.bench.benchmark --dir ./olmOCR-bench/bench_data`. The only requirement on a tool is "Markdown or plain text output". — [olmocr/bench](https://github.com/allenai/olmocr/tree/main/olmocr/bench)
- The model card for LightOnOCR-2 carries a community note that the Overall score "rewards omission": outputting nothing passes the Text-Absent tests. — [LightOnOCR-2-1B card](https://huggingface.co/lightonai/LightOnOCR-2-1B)

**ParseBench (LlamaIndex, arXiv 2604.08538, April 2026)**
- About 2,000 human-verified enterprise document pages and more than 167,000 test rules. Five dimensions: tables, charts, content faithfulness, semantic formatting, visual grounding. 14 methods evaluated. LlamaParse Agentic scores best at 84.88%. "No method is consistently strong across all five dimensions." — [arXiv 2604.08538](https://arxiv.org/abs/2604.08538); [LlamaIndex blog](https://www.llamaindex.ai/blog/parsebench)
- ParseBench-2 adds severity-tuned scoring and a sixth dimension, forms. — [LlamaIndex blog v2](https://www.llamaindex.ai/blog/introducing-parsebench-v2)
- Apache-2.0 code at run-llama/ParseBench; dataset at HF llamaindex/ParseBench; leaderboard at parsebench.ai. — [ParseBench README](https://raw.githubusercontent.com/run-llama/ParseBench/main/README.md); [HF dataset](https://huggingface.co/datasets/llamaindex/ParseBench)
- Note: the benchmark comes from a parser vendor and its top method is the vendor's own (LlamaParse).

**Other benchmarks seen in 2026 model cards**
- DocParsingBench: OXR reports Overall/Text/Formula/Table on 1,342 scored pages. Top entries: OXR-1.0 87.76 and PaddleOCR-VL-1.6 85.17. — [OXR benchmark.md](https://github.com/SoMarkAI/OXR/blob/main/docs/benchmark.md) [self-reported for OXR]
- MDPBench: LightOnOCR-2-1B reports 63.9 overall. — [LightOnOCR-2-1B card](https://huggingface.co/lightonai/LightOnOCR-2-1B)
- OCRBench (v1, the 1000-point scale): Granite-Docling 500, SmolDocling 338. — [granite-docling-258M card](https://huggingface.co/ibm-granite/granite-docling-258M)

### Inferences
- For a browser parser, **OmniDocBench is the best primary target**. It is the leaderboard every 2025–2026 parser reports, it splits text, table, formula and reading order (so a pipeline system gets partial-credit diagnostics), and evaluation needs only one `.md` file per page image. The cost is the research-only data license and a heavy CDM toolchain (TeX Live, ImageMagick, Ghostscript).
- **olmOCR-bench is the best secondary target.** Its pass/fail tests measure things a text-layer pipeline can do well: headers and footers removed, reading order, tiny text. It also needs no TeX Live, only Playwright for the math tests. The weakness is that empty output passes the Absent tests, so compare against baselines.
- Always state the benchmark version. v1.5 and v1.6 scores are not comparable, since v1.6 added 296 harder pages and changed matching to MGAM.

### Gaps
- READoc, Docling's DP-Bench, the Marker benchmark (heuristic plus LLM judge), CC-OCR and OCRBench v2 could not be checked within the tool budget. Unverified background: READoc (2024) is a PDF->Markdown benchmark built from arXiv and GitHub documents. The Marker repo ships a benchmark script that scores with a heuristic text alignment plus an LLM judge. CC-OCR and OCRBench v2 are VLM OCR benchmarks and are not mainly page->Markdown. **[unverified]**
- The exact differences between v1.6 and v1.7 (new pages vs. leaderboard-only changes) are not clear from the README.
- The olmOCR-bench Overall formula (a macro-average over the 8 categories?) is not documented in the README.

## Q2. Current leaderboard numbers (OmniDocBench and olmOCR-bench)

### Takeaway
On OmniDocBench v1.6_full, the top is now crowded with 0.8–1.3B specialized VLMs at about 96–97 Overall (Sangfor-OCR 97.12, OXR-1.0 97.03, TeleOCR 96.91, PaddleOCR-VL-1.6 96.34). They clearly beat Gemini 3 Pro (92.91) and GPT-5.2 (86.59). Pipeline systems sit far lower: MinerU-Pipeline 86.47 and Marker 78.44. On olmOCR-bench the top is about 86–88 (OXR-1.0 87.84, Infinity-Parser2-Pro 87.6, LightOnOCR-3-4B 86.3, Chandra-OCR-2 85.8). Marker 1.10.1 scores 76.1 and Mistral OCR API 72.0.

### Cited Findings

**OmniDocBench v1.6_full end-to-end leaderboard** (from the README. Overall = mean of (1-TextEdit)*100, Formula CDM, and Table TEDS; RO = reading-order edit distance) — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)

| Model | Size | Overall | TextEdit↓ | Formula CDM | Table TEDS | RO Edit↓ |
|---|---|---|---|---|---|---|
| Sangfor-OCR | 1.2B | 97.12 | 0.0288 | 98.59 | 95.65 | 0.117 |
| Youtu-Parsing | 5B | 97.11 | 0.026 | 96.84 | 97.13 | 0.11 |
| OXR-1.0 | 1.3B | 97.03 | 0.0244 | 96.93 | 96.61 | 0.122 |
| TeleOCR | 1.2B | 96.91 | 0.0267 | 96.59 | 96.82 | 0.118 |
| OvisOCR3 | 0.8B | 96.69 | 0.0258 | 97.66 | 94.99 | 0.113 |
| MiniCPM-OCR 1.0 | 1.3B | 96.44 | 0.0316 | 98.08 | 94.40 | 0.127 |
| PaddleOCR-VL-1.6 | 0.9B | 96.34 | 0.0326 | 97.53 | 94.76 | 0.128 |
| MinerU2.5-Pro | 1.2B | 95.75 | 0.036 | 97.45 | 93.42 | 0.120 |
| GLM-OCR | 0.9B | 95.22 | 0.044 | 97.18 | 92.83 | 0.133 |
| PaddleOCR-VL-1.5 | 0.9B | 94.93 | 0.038 | 96.89 | 91.67 | 0.130 |
| PaddleOCR-VL | 0.9B | 94.18 | 0.040 | 95.91 | 90.65 | 0.135 |
| MinerU-2.5 | 1.2B | 93.04 | 0.045 | 95.77 | 87.88 | 0.130 |
| Gemini 3 Pro | – | 92.91 | 0.064 | 95.99 | 89.15 | 0.165 |
| Gemini 3 Flash | – | 92.62 | 0.066 | 95.16 | 89.29 | 0.172 |
| dots.ocr | 3B | 90.77 | 0.048 | 89.95 | 87.18 | 0.138 |
| OpenDoc-0.1B | 0.1B | 90.67 | 0.049 | 93.02 | 83.88 | 0.140 |
| DeepSeek-OCR 2 | 3B | 90.25 | 0.050 | 91.84 | 83.89 | 0.144 |
| HunyuanOCR | 1B | 89.95 | 0.088 | 87.68 | 91.01 | 0.171 |
| Qwen3-VL-235B | 235B | 89.78 | 0.063 | 92.55 | 83.07 | 0.166 |
| Dolphin-1.5 | 0.3B | 86.52 | 0.094 | 87.49 | 81.43 | 0.167 |
| GPT-5.2 | – | 86.59 | 0.114 | 88.21 | 82.95 | 0.193 |
| MinerU-Pipeline | – | 86.47 | 0.055 | 83.07 | 81.88 | 0.153 |
| olmOCR | 7B | 85.74 | 0.139 | 88.10 | 83.00 | 0.216 |
| Mistral OCR | – | 85.66 | 0.097 | 89.91 | 76.78 | 0.171 |
| Nanonets-OCR-s | 3B | 83.61 | 0.108 | 81.46 | 80.18 | 0.213 |
| Marker | – | 78.44 | 0.157 | 85.24 | 65.77 | 0.243 |

- The OXR project's own copy of the same v1.6_full table gives OXR-1.0 97.18, ranks Youtu-Parsing at 93.74 (the main README says 97.11), and adds Xiaomi-OCR-0 at 96.83. These discrepancies probably reflect README updates between snapshots. Use the official README at a pinned commit. — [OXR benchmark.md](https://github.com/SoMarkAI/OXR/blob/main/docs/benchmark.md) (accuracy snapshot dated 5 Oct 2026)
- OpenDoc-0.1B's own README reports **90.57 on OmniDocBench v1.5**. A third-party table lists 90.64 on v1.6. The official v1.6 README lists 90.67. — [search results summarizing OpenOCR opendoc.md and the NaviDC-OCR card](https://huggingface-bo5.pages.dev/datasets/dlxjj/OpenOCR/blob/main/docs/opendoc.md?code=true); [NaviDC-OCR](https://huggingface.co/StarDoc-AI/NaviDC-OCR)
- MinerU2.5 scores 90.67 on OmniDocBench **v1.5**, according to the Logics-Parsing-Omni technical report. Compare that with its 93.04 on v1.6_full above, which shows how much scores shift across versions. — [Logics-Parsing-Omni, arXiv 2603.09677](https://arxiv.org/pdf/2603.09677)

**olmOCR-bench** (AllenAI README. * = reported by model authors; all others reproduced in-house) — [olmocr/bench](https://github.com/allenai/olmocr/tree/main/olmocr/bench)

| System | ArXiv | OldScanMath | Tables | OldScans | Hdr/Ftr | MultiCol | TinyText | Base | Overall |
|---|---|---|---|---|---|---|---|---|---|
| Mistral OCR API | 77.2 | 67.5 | 60.6 | 29.3 | 93.6 | 71.3 | 77.1 | 99.4 | 72.0 |
| Marker 1.10.1 | 83.8 | 66.8 | 72.9 | 33.5 | 86.6 | 80.0 | 85.7 | 99.3 | 76.1 |
| MinerU 2.5.4* | 76.6 | 54.6 | 84.9 | 33.7 | 96.6 | 78.2 | 83.5 | 93.7 | 75.2 |
| DeepSeek-OCR | 77.2 | 73.6 | 80.2 | 33.3 | 96.1 | 66.4 | 79.4 | 99.8 | 75.7 |
| Nanonets-OCR2-3B | 75.4 | 46.1 | 86.8 | 40.9 | 32.1 | 81.9 | 93.0 | 99.6 | 69.5 |
| PaddleOCR-VL* | 85.7 | 71.0 | 84.1 | 37.8 | 97.0 | 79.9 | 85.7 | 98.5 | 80.0 |
| Infinity-Parser 7B* | 84.4 | 83.8 | 85.0 | 47.9 | 88.7 | 84.2 | 86.4 | 99.8 | 82.5 |
| Chandra OCR 0.1.0* | 82.2 | 80.3 | 88.0 | 50.4 | 90.8 | 81.2 | 92.3 | 99.9 | 83.1 |
| olmOCR first release | 63.3 | 67.5 | 62.3 | 38.6 | 93.4 | 67.6 | 54.8 | 97.9 | 68.2 |
| olmOCR v0.4.0 (= olmOCR 2: synth data, RLVR, souping) | 83.0 | 82.3 | 84.9 | 47.7 | 96.1 | 83.7 | 81.9 | 99.7 | 82.4 |

- Newer olmOCR-bench overall scores, collected by OXR from papers, cards and the leaderboard ([OXR benchmark.md](https://github.com/SoMarkAI/OXR/blob/main/docs/benchmark.md)):
  - OXR-1.0 87.84 [self-reported]
  - Infinity-Parser2-Pro 87.60
  - Chandra-OCR-2 85.80
  - dots.mocr 83.90
  - jina-ocr-v1 83.40
  - Surya-OCR-2 83.30
  - LightOnOCR-2-1B 83.20
  - Chandra 83.10
  - Falcon-OCR 80.30
  - Qianfan-OCR 79.80
  - dots.ocr 79.10
  - DeepSeek-OCR-2 76.30 (Baseline and Hdr/Ftr not reported)
  - LightOnOCR-1B-1025 76.10
  - MinerU2.5-2509-1.2B 75.20
  - GLM-OCR 75.20
- The HF leaderboard top 5: OXR-1.0 87.84, Infinity-Parser2-Pro 87.6, ProKope-4B-Eagle-Eye 87.06, LightOnOCR-3-4B 86.3, chandra-ocr-2 85.8 (24 models in total). — [HF dataset card](https://huggingface.co/datasets/allenai/olmOCR-bench)
- Datalab calls Chandra OCR 2's 85.8 "sota" on its model card. — [chandra-ocr-2 card](https://huggingface.co/datalab-to/chandra-ocr-2) (as summarized in search results)
- LightOnOCR-2-1B (blog Jan 19 2026, paper Jan 20 2026) reports 83.2 overall and claims 5.71 pages/s on one H100. The OCRia-1 report notes the 83.2 leaves out the headers-and-footers category, where the model scores only 19.7. — [LightOnOCR-2-1B card](https://huggingface.co/lightonai/LightOnOCR-2-1B); [OCRia-1 report arXiv 2611.00092](https://arxiv.org/pdf/2611.00092); [OXR benchmark.md](https://github.com/SoMarkAI/OXR/blob/main/docs/benchmark.md)
- A third-party review that served six systems itself found them scoring "1.8 to 5.7 points lower" on olmOCR-bench than their published numbers. — [search summary citing OCRia-1 / comparison blogs](https://arxiv.org/pdf/2611.00092)
- Granite-Docling-258M (Sep 17 2025, Apache-2.0) does not report OmniDocBench or olmOCR-bench. Its own metrics vs SmolDocling: full-page OCR edit distance 0.45 vs 0.48, equation edit distance 0.073 vs 0.119, FinTabNet TEDS-with-content 0.96 vs 0.76, layout mAP 0.27 vs 0.23. — [granite-docling-258M card](https://huggingface.co/ibm-granite/granite-docling-258M)

### Inferences
- "One of the best accuracy" in late 2026 means about **96–97 OmniDocBench v1.6 Overall** or **86–88 olmOCR-bench** for the absolute top, set by 1–1.3B VLMs on server GPUs. A credible "top tier among small/browser systems" target is about **90+ on OmniDocBench v1.6**. That matches OpenDoc-0.1B (0.1B, 90.67), beats GPT-5.2 (86.59), Mistral OCR (85.66) and MinerU-Pipeline (86.47), and roughly ties dots.ocr (90.77) and DeepSeek-OCR 2 (90.25).
- On olmOCR-bench, a realistic hobbyist target is to **beat Marker 1.10.1 (76.1)** and approach the 80 range (PaddleOCR-VL 80.0, Falcon-OCR 80.3).
- Note the self-reporting skew: most top numbers carry * and are author-reported. Plan to run the baselines yourself.

### Gaps
- Docling (Heron layout) and PP-StructureV3 do not appear in the current OmniDocBench v1.6 table I fetched. Unverified background: the PaddleOCR 3.0 technical report claimed PP-StructureV3 led pipeline tools on OmniDocBench v1.0/v1.5 in mid-2025, and Docling scored well below MinerU-pipeline in earlier OmniDocBench versions. **[unverified]**
- Not found in the fetched tables: Nanonets-OCR2 on OmniDocBench (only Nanonets-OCR-s at 83.61), Chandra on OmniDocBench, SmolDocling and Granite-Docling on either benchmark, Gemini and GPT on olmOCR-bench, Mistral OCR versions (which release is meant is unclear).
- The "olmOCR 7B" row on OmniDocBench (85.74) does not say which olmOCR version was tested.

## Q3. Which systems fit a browser (<~500 MB quantized), and which have been shown running on WebGPU

### Takeaway
Only Granite-Docling-258M has an official, IBM-hosted WebGPU demo (Transformers.js plus an ONNX export). A community ONNX conversion of the 1.4B TeleOCR (OmniDocBench 96.91) runs on WebGPU too, but its recommended q4f16 build is about 1.77 GB, over the 500 MB budget, because the vision encoder can't be safely quantized to int4. The <500 MB tier with competitive OmniDocBench scores is basically OpenDoc-0.1B (90.67) and Dolphin-1.5 (0.3B, 86.52), plus Granite-Docling and SmolDocling (~258M, no OmniDocBench score). I found no evidence of a browser demo for any of these except Granite-Docling.

### Cited Findings
- Granite-Docling WebGPU: the official HF Space `ibm-granite/granite-docling-258M-WebGPU` converts document images to HTML with Transformers.js. The ONNX weights are at `onnx-community/granite-docling-258M-ONNX`, loaded with `AutoModelForVision2Seq`. The third-party docling-sdk web client also runs Granite-Docling in the browser on WebGPU with a WASM fallback. — [HF Space index.html](https://huggingface.co/spaces/ibm-granite/granite-docling-258M-WebGPU/blob/main/index.html); [ONNX card](https://huggingface.co/onnx-community/granite-docling-258M-ONNX/blob/main/README.md); [docling-sdk README](https://cdn.jsdelivr.net/npm/docling-sdk@2.0.6/README.md)
- Granite-Docling architecture: Idefics3 base, siglip2-base-patch16-512 vision encoder, Granite 165M LM, about 258M parameters (HF metadata says 0.3B, BF16). — [granite-docling-258M card](https://huggingface.co/ibm-granite/granite-docling-258M)
- TeleOCR-ONNX is an unofficial conversion of the 1.4B TeleOCR (paper arXiv 2608.12898, Aug 2026, Apache-2.0). It runs in-browser with transformers.js ≥4.3 on ONNX Runtime WebGPU. Details from [TeleOCR-ONNX](https://huggingface.co/stefanj0/TeleOCR-ONNX):
  - Size: q4f16 totals 1.77 GB (vision encoder 1.33 GB in fp16, decoder 352 MB int4, embeddings 90 MB). fp16 totals 2.85 GB.
  - Speed: on an AMD Radeon 8060S iGPU in Chrome, q4f16 decodes at 65–90 tok/s with 0.13–2.1 s time to first token.
  - Quantization: an int4 vision-encoder test gave NED 0.12 on a table sample, so int4 ViT was not shipped.
  - Preprocessing: canvas resizing changes the output, so the repo ships a PIL-matching resize helper.
- Small models on OmniDocBench v1.6: OpenDoc-0.1B (0.1B) 90.67; Dolphin-1.5 (0.3B) 86.52; OvisOCR2/3 (0.8B) 96.5–96.7; PaddleOCR-VL family (0.9B) 94.2–96.3; GLM-OCR (0.9B) 95.22. — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)
- LightOnOCR-2-1B: 18 community quantizations exist (llama.cpp, Ollama, LM Studio). There is no ONNX or WebGPU mention and no quantized file sizes. — [LightOnOCR-2-1B card](https://huggingface.co/lightonai/LightOnOCR-2-1B)
- Transformers.js enables WebGPU with `device: 'webgpu'`. Some browsers (Firefox, Safari) need flags. — [Transformers.js WebGPU guide](https://huggingface.co/docs/transformers.js/guides/webgpu)

### Inferences
- Rough sizing: a 0.9B model at int4 weights is roughly 0.5 GB for the LM alone. The TeleOCR case shows the vision encoder is the hard part, since it resists int4. So 0.8–1.3B SOTA VLMs land around 1–2 GB in-browser: feasible on a desktop GPU, but over the 500 MB budget.
- A 0.1–0.3B system is what fits the budget. OpenDoc-0.1B is the existence proof that ~90 OmniDocBench is reachable at 0.1B, though it is a pipeline of small models, not one VLM (see Gaps).
- A plausible "best in class for browser" claim: beat OpenDoc-0.1B (90.67) on OmniDocBench v1.6 at <500 MB total, running locally on WebGPU. Nothing in the sources above shows that has been demonstrated.

### Gaps
- OpenDoc-0.1B's architecture, likely a small layout detector plus a ~0.1B unified recognizer from the OpenOCR project, was not confirmed this session. Nor was its ONNX/browser availability. **[unverified]**
- No browser/WebGPU demos were found for PaddleOCR-VL, MinerU2.5, dots.ocr, DeepSeek-OCR, Chandra, Surya or LightOnOCR. Absence of evidence is not proof none exist.
- SmolDocling's browser status was not checked separately; it shares the Idefics3 stack with Granite-Docling.

## Q4. Pipeline (layout detector + text layer/OCR) vs end-to-end VLM tradeoffs

### Takeaway
On OmniDocBench the gap between the same vendor's pipeline and VLM is large: MinerU-Pipeline 86.47 vs MinerU-2.5 VLM 93.04. Almost all of it comes from tables (81.88 vs 87.88 TEDS) and formulas (83.07 vs 95.77 CDM). Pipeline text accuracy is competitive (edit distance 0.055 vs 0.045). Marker's weak tables (TEDS 65.77) drag its Overall down to 78.44. Scanned documents are hard for everyone on olmOCR-bench (Old Scans at most ~59). The text-layer pipeline's real advantages — speed, exact digital text, bounding boxes, no hallucination — mostly don't show up in these accuracy-only benchmarks.

### Cited Findings
- MinerU-Pipeline vs MinerU-2.5 (OmniDocBench v1.6): TextEdit 0.055 vs 0.045; Formula CDM 83.07 vs 95.77; Table TEDS 81.88 vs 87.88; RO 0.153 vs 0.130; Overall 86.47 vs 93.04. — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)
- Marker (pipeline, Surya-based): TextEdit 0.157, Formula 85.24, Table 65.77, RO 0.243, Overall 78.44 on OmniDocBench. On olmOCR-bench, Marker 1.10.1 scores 76.1, with Tables 72.9, Old Scans 33.5, Long Tiny Text 85.7, Base 99.3. — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench); [olmocr/bench](https://github.com/allenai/olmocr/tree/main/olmocr/bench)
- Old Scans is the lowest category for every system on olmOCR-bench: OXR-1.0 59.32, Chandra-OCR-2 51.1, Marker 33.5, Mistral 29.3. — [OXR benchmark.md](https://github.com/SoMarkAI/OXR/blob/main/docs/benchmark.md); [olmocr/bench](https://github.com/allenai/olmocr/tree/main/olmocr/bench)
- Benchmark conventions decide scores. LightOnOCR-2 scores 19.7 and Nanonets-OCR2 32.1 on Headers/Footers because they transcribe headers that the benchmark expects to be removed, while MinerU and PaddleOCR-VL score about 97. — [OXR benchmark.md](https://github.com/SoMarkAI/OXR/blob/main/docs/benchmark.md); [olmocr/bench](https://github.com/allenai/olmocr/tree/main/olmocr/bench)
- VLMs can hallucinate values. The TeleOCR ONNX card notes the original PyTorch model "reads 2 of 5 bar values wrong" on a scientific figure and warns chart-to-table output is approximate. — [TeleOCR-ONNX](https://huggingface.co/stefanj0/TeleOCR-ONNX)
- Throughput is now a selling point for VLMs too: LightOnOCR-2 claims 5.71 pages/s on an H100, and OXR reports about 0.99 pages/s on an RTX PRO 6000. Both need a datacenter GPU. — [LightOnOCR-2-1B card](https://huggingface.co/lightonai/LightOnOCR-2-1B); [OXR benchmark.md](https://github.com/SoMarkAI/OXR/blob/main/docs/benchmark.md)
- ParseBench found "no method is consistently strong across all five dimensions" (tables, charts, faithfulness, formatting, visual grounding). Visual grounding means bounding boxes, where pipelines have a natural advantage. — [arXiv 2604.08538](https://arxiv.org/abs/2604.08538)

### Inferences
- For a browser system the winning design is probably a hybrid. Use the PDF text layer (exact, free, no hallucination) for text on digital PDFs. Add a small layout/reading-order model on top, and small specialized recognizers for the regions where pipelines lose: tables, then formulas. OCR only for scanned pages.
- On OmniDocBench, the biggest gains for a pipeline will come from table TEDS and formula CDM, each a third of Overall. Text edit distance is already near what VLMs reach.
- Caveat: OmniDocBench and olmOCR-bench render pages to images (OmniDocBench predictions are keyed by page `.jpg`), and some pages are scans or photos with no text layer. A text-layer pipeline needs the original PDFs (olmOCR-bench ships PDFs; OmniDocBench's PDF availability should be checked) plus an OCR fallback.

### Gaps
- I found no head-to-head study isolating "text-layer vs OCR" accuracy on digital-born pages within these benchmarks. The advantages listed above (speed, exactness, bounding boxes) are reasoned, not measured.
- Docling (Heron) timing and accuracy numbers were not retrieved.

## Q5. Concrete evaluation recipe (OmniDocBench and olmOCR-bench on our Markdown output)

### Takeaway
OmniDocBench: write one `<page_image_basename>.md` per page into a folder, point `configs/end2end.yaml` at it, and run `python pdf_validation.py --config configs/end2end.yaml` with `quick_match`. The repo's Docker image is the easiest way to get CDM's TeX toolchain. olmOCR-bench: put per-PDF Markdown outputs into a candidate folder under `olmOCR-bench/bench_data/` and run `python -m olmocr.bench.benchmark --dir ./olmOCR-bench/bench_data`.

### Cited Findings
**OmniDocBench** — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)
1. Data: get the OmniDocBench JSON plus page images (1,651 pages, v1.6). Research-only license.
2. Run the parser on each page and save the Markdown as `<image_name>.md` (replace `.jpg` with `.md`) in one folder.
3. Edit `configs/end2end.yaml`: set `ground_truth.data_path` (the OmniDocBench JSON), `prediction.data_path` (the md folder), and `match_method: quick_match` (recommended; alternatives are `no_split` and `simple_match`).
4. Run `python pdf_validation.py --config configs/end2end.yaml` (Python 3.10), or use Docker: `docker pull ghcr.io/zeng-weijun/omnidocbench-eval:repro-ubuntu2204`.
5. CDM needs TeX Live 2025, ImageMagick 7.1.1-47 and Ghostscript 9.55.0, plus at least 8 GB disk and 8 GB RAM for the conda route. Tune `match_workers`, `cdm_workers` (~1 GB RAM each) and `teds_workers` to 1/3–1/2 of cores.
6. Other configs isolate parts of the pipeline: `layout_detection.yaml` (COCODet mAP/mAR), `table_recognition.yaml`, `formula_recognition.yaml`, `ocr.yaml`, `md2md.yaml`.
7. EvalScope integration was added 2026/07/27, giving another harness.

**olmOCR-bench** — [olmocr/bench](https://github.com/allenai/olmocr/tree/main/olmocr/bench); [olmocr bench README raw](https://raw.githubusercontent.com/allenai/olmocr/main/olmocr/bench/README.md)
1. Run `git clone allenai/olmocr`, `pip install -e .[bench]`, then `playwright install chromium`.
2. Download `allenai/olmOCR-bench` from HF into `./olmOCR-bench`. It contains the PDFs and JSONL test files per category.
3. Write the parser's Markdown output for each PDF into `olmOCR-bench/bench_data/<candidate_name>/`. The olmOCR reference flow uses `workspace_to_bench.py` to move output into `bench_data/olmocr`. Runner and convert scripts live in `olmocr/bench/runners` (`python -m olmocr.bench.convert <runner> --dir ...`).
4. Run `python -m olmocr.bench.benchmark --dir ./olmOCR-bench/bench_data`. It scores each candidate folder, reports per-category and overall scores with a ± confidence interval, and writes a review tool output (`python -m olmocr.bench.review_app ...`).

### Inferences
- Report OmniDocBench version, commit hash and match method alongside scores. Also report the per-component numbers (TextEdit, CDM, TEDS, RO), since a pipeline system's profile differs from a VLM's.
- For quick iteration, use OmniDocBench's `layout_detection.yaml` and `table_recognition.yaml` sub-evals to tune components, and run full end-to-end only for milestone numbers.
- Calibrate both harnesses locally by re-scoring one public baseline (e.g. Marker or MinerU-pipeline) before trusting your own numbers. The third-party finding of 1.8–5.7 points of drift on reruns makes local baselines essential.

### Gaps
- olmOCR-bench's exact candidate filename convention was not confirmed in the docs I fetched. My unverified recollection is `<pdf_stem>_pg<page>_repeat<N>.md` inside `bench_data/<candidate>/`, possibly in per-category subfolders. Check `olmocr/bench/benchmark.py` before running. **[unverified]**
- Whether OmniDocBench distributes the original PDFs (not just page images) for text-layer extraction was not confirmed. That matters for a text-layer pipeline.
