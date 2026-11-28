# Reproduction notes: D-FINE (arXiv 2410.13842) fine-tuned on DocLayNet, as in the video

paper2code-style ambiguity audit. Tags: §X = D-FINE paper; [FROM_OFFICIAL_CODE] = Peterande/D-FINE or HF transformers; [FROM_VIDEO] = frames / HF card `avbiswas/dfine-nano-doclaynet`; [VERIFIED] = checked by running code here.

## SPECIFIED (high confidence)

| Choice | Value | Source |
|---|---|---|
| Architecture | D-FINE-N: HGNetv2-B0, strides 16/32, d_model 128, 3 decoder layers, 300 queries, 6 sampling points/level, 32 bins, reg_scale 4, 100 denoising queries | [VERIFIED] config.json |
| Params | 3,725,985 | [VERIFIED] |
| Init | `ustc-community/dfine-nano-coco`, class heads re-initialised 80 → 11 | [FROM_VIDEO] terminal LOAD REPORT |
| Input | 1024×1024, plain stretch resize, ÷255, no mean/std | [FROM_VIDEO] usage code; [VERIFIED] DocLayNet images are stretched |
| Loss | VFL 1, L1 5, GIoU 2, FGL 0.15, DDF 1.5; matcher class 2 / bbox 5 / giou 2 | §5 + [VERIFIED] config; HF loss implements all five |
| Epochs (v2) | 12 | [FROM_VIDEO] |
| Data (v2) | full DocLayNet v1.2 train, pages with Footnote/Formula/Title repeated 3× | HF card (on-screen code also lists Table; see below) |
| Hardware (v2) | 1× A100 40GB, 3.2 h | [FROM_VIDEO] billing screen |
| Export | opset 17, raw logits + pred_boxes, fp16 with keep_io_types | [FROM_VIDEO]; [VERIFIED] author graph |

## PARTIALLY SPECIFIED

| Choice | Our decision | Evidence | Alternatives |
|---|---|---|---|
| Rare-class set | {Footnote, Formula, Title} | HF card text; on-screen code has Table too; 88,463 − 69,375 = 19,088 extra = ~9,544 tripled pages, likely too few if Table pages were included (to be counted in Phase 1) | include Table |
| Batch size on A100 | 16 | v1 command `--batch 16` on Mac; v2 not shown | 32, 64 |
| Evaluation | pycocotools, top-k post-processing | card says D-FINE number used a different script than the YOLO numbers | `max` mode (one class per query) is 0.021 lower [VERIFIED] |

## UNSPECIFIED (our defaults)

| Choice | Default | Rationale | Alternatives |
|---|---|---|---|
| Learning rate | 2e-4 (repro) / 4e-4 (improved) | log shows warm-up 1.2e-6 → 5.2e-6 over 12 steps, peak not visible | 1e-4 to 8e-4 |
| Backbone LR multiplier | 0.5 | [FROM_OFFICIAL_CODE] | 0.1, 1.0 |
| Weight decay | 1e-4 | [FROM_OFFICIAL_CODE] | 0 to 1e-3 |
| Warm-up | 500 steps (repro) / 2000 (improved) | [FROM_OFFICIAL_CODE] uses 2000 | |
| LR schedule | constant after warm-up (repro), flat-cosine (improved) | D-FINE constant; DEIM flat-cosine | step decay |
| EMA | 0.9999, 1000 warm-up updates | [FROM_OFFICIAL_CODE] | off |
| Backbone BN | frozen in repro (HF default), trainable in improved (official N) | HF config `freeze_backbone_batch_norms=True` differs from official `freeze_norm False` | |
| Augmentations | none in repro | not mentioned in the video | see `configs/improved_n.yaml` |
| AMP | bf16 | D-FINE issue #361: fp16 corrupts FGL/DDF | fp32 |
| Grad clip | 0.1 | [FROM_OFFICIAL_CODE] | |
| maxDets | 100 | COCO default | 300 |

## Known deviations from the official D-FINE trainer

- We use the HF transformers port (as the author did), not Peterande/D-FINE. Differences: HF freezes backbone BN by default; the official solver reloads `best_stg1.pth` and restarts EMA at the aug-stop epoch (we do not, yet).
- No Mosaic/Mixup (DEIM additions) implemented; IoU-crop intentionally omitted for documents.
- `prepare_doclaynet.py` stores JPEG q95 at native 1025 px instead of PNG (faster decode; tiny pixel differences).

## Verified pitfalls (see `docs/01_verified_model_facts.md` §7)

- Legacy `torch.onnx.export` leaves the model in train mode; deep-copy before export.
- `onnxconverter_common` fp16 produced an invalid graph; `onnxruntime.transformers.float16` works.
- Validate exports with IoU-matched detections; raw query slots get permuted by fp16 TopK.
