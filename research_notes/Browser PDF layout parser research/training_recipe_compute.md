# Training recipes and compute for small real-time layout detectors on DocLayNet (D-FINE-N/S, DEIM/DEIMv2, RF-DETR-Nano, YOLO11n/12n/26n)

Research date: 2026-11-28. All sources fetched on this date unless noted. GitHub config files were read directly from `raw.githubusercontent.com` (master/main branch as of 2026-11-28). Prices are on-demand, us-east-1, from third-party trackers unless stated otherwise. AWS does not list prices on its instance-type pages; verify on the AWS pricing page or in the console before you budget.

Dataset baseline used throughout: DocLayNet has 80,863 unique pages, PNGs resized to 1025x1025, 11 classes, COCO-format boxes, license CDLA-Permissive-1.0. It covers six document categories: financial reports, scientific articles, laws/regulations, government tenders, manuals and patents ([HF dataset card](https://huggingface.co/datasets/ds4sd/DocLayNet)). The validation split has 6,489 pages ([PP-DocLayout search snippet citing a third-party DocLayNet benchmark, arXiv 2609.26381](https://arxiv.org/pdf/2609.26381)). The commonly quoted ~69.4k train / ~5k test split was NOT verified this session; see Gaps.

---

## 1. Ultralytics YOLO (YOLO11 / YOLO12 / YOLO26) fine-tuning on DocLayNet: how the "~0.76 mAP50-95 nano" route is actually configured

### Takeaway
The best-known public run, `ppaanngggg/yolo-doclaynet` (HF `hantian/yolo-doclaynet`), is a plain Ultralytics `model.train()` with only five non-default arguments: `epochs=40, imgsz=1024, batch=8, mosaic=1.0, seed=42`. Every other setting stays at the Ultralytics default, including `fliplr=0.5`, `hsv_*`, `scale=0.5` and `close_mosaic=10`. The published test-split mAP50-95 values are YOLO26n 0.774, YOLOv12n 0.756 and YOLOv11n 0.735 (2.6M params). The "~0.76 with YOLOv11n" figure in the brief does not match: 0.756 belongs to YOLOv12n, and v11n scored 0.735. YOLO26 is the current Ultralytics generation in 2026. It is NMS-free (end-to-end head) and exports to ONNX with output shape `(B, 300, 6)`. That makes it the easiest Ultralytics model to run in the browser. The catch is that Ultralytics code AND trained weights fall under AGPL-3.0 unless you buy an Enterprise license.

### Cited Findings
**Published DocLayNet results (test split, Ultralytics `model.val(split="test")`):**
- Per-model mAP50-95 ("All", 66,454 boxes). YOLO26: n 0.774 (2.4M params), s 0.803, m 0.81, l 0.82, x 0.819. YOLOv12: n 0.756 (2.6M), s 0.782, m 0.788, l 0.792, x 0.794. YOLOv11: n 0.735 (2.6M), s 0.767, m 0.781, l 0.793, x 0.794. YOLOv10n 0.730. YOLOv9t 0.737. YOLOv8n 0.718 (3.2M), YOLOv8x 0.787. — [ppaanngggg/yolo-doclaynet README](https://github.com/ppaanngggg/yolo-doclaynet)
- Release dates listed in that README: YOLO26 entries 2026/03/10, YOLOv12 2025/03/10, YOLOv11 2024/10/07, YOLOv10 2024/07/10, YOLOv9 2024/06/21. — [ppaanngggg/yolo-doclaynet](https://github.com/ppaanngggg/yolo-doclaynet)
- The HF model card is licensed agpl-3.0 and has no metrics table. The processed dataset is published as `hantian/doclaynet-for-yolo`. — [HF hantian/yolo-doclaynet](https://huggingface.co/hantian/yolo-doclaynet); [GitHub README](https://github.com/ppaanngggg/yolo-doclaynet)

**Exact training configuration (from the repo's `train.py`, read raw):**
- Defaults: `base_model` (CLI arg), `datasets="./datasets/data.yaml"`, `epochs=40`, `imgsz=1024`, `batch=8`, `seed=42`, `mosaic=1.0`. Passed to `YOLO(base_model).train(data=..., epochs=..., imgsz=..., batch=..., seed=..., mosaic=..., resume=...)`. Logged to ClearML if it is installed. — [train.py](https://raw.githubusercontent.com/ppaanngggg/yolo-doclaynet/main/train.py)
- `convert_dataset.py` writes `data.yaml` with `path: ./`, `train: images/train`, `val: images/val`, `test: images/test` and names `{0: Caption, 1: Footnote, 2: Formula, 3: List-item, 4: Page-footer, 5: Page-header, 6: Picture, 7: Section-header, 8: Table, 9: Text, 10: Title}`. It normalises COCO bboxes by dividing by 1025 and remaps `category_id - 1`. — [convert_dataset.py](https://raw.githubusercontent.com/ppaanngggg/yolo-doclaynet/main/convert_dataset.py)
- Evaluation: `YOLO(model).val(data=..., split="test", batch=8)`. — [eval.py](https://raw.githubusercontent.com/ppaanngggg/yolo-doclaynet/main/eval.py)

**Ultralytics defaults inherited by that run (current `ultralytics/cfg/default.yaml`, main branch, 2026-11-28):**
- `epochs: 100, patience: 100, batch: 16, imgsz: 640, optimizer: auto, rect: False, cos_lr: False, close_mosaic: 10, amp: True` (also accepts `'bf16'`), `multi_scale: 0.0, compile: False` (torch.compile can be enabled), `lr0: 0.01, lrf: 0.01, momentum: 0.937, weight_decay: 0.0005, warmup_epochs: 3.0`.
- Augmentation defaults: `hsv_h: 0.015, hsv_s: 0.7, hsv_v: 0.4, degrees: 0.0, translate: 0.1, scale: 0.5, shear: 0.0, perspective: 0.0, flipud: 0.0, fliplr: 0.5, bgr: 0.0, mosaic: 1.0, mixup: 0.0, cutmix: 0.0, copy_paste: 0.0` (copy_paste needs polygon labels). — [default.yaml](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/default.yaml)
- The hantian/ppaanngggg results were therefore trained with horizontal flip p=0.5, mosaic on, and mosaic closed for the last 10 of 40 epochs, assuming the published numbers came from the script defaults. That assumption is unverified: the README does not print the args. — inferred from [train.py](https://raw.githubusercontent.com/ppaanngggg/yolo-doclaynet/main/train.py) + [default.yaml](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/default.yaml)

**YOLO26 official training recipe (Ultralytics docs):**
- Two stages, both at 640x640 with MuSGD and batch 128: Objects365v1 pretraining for 150 epochs (lr0 0.01, close_mosaic 8, mosaic 1.0), then COCO fine-tuning with hyperparameters found by evolutionary search. "Every hyperparameter shown here is already embedded in the released .pt weights". Read them with `model.ckpt["train_args"]`. — [YOLO26 Training Recipe](https://docs.ultralytics.com/guides/yolo26-training-recipe)
- YOLO26n COCO stage: lr0 0.0054, lrf 0.0495, momentum 0.947, wd 0.00064, 245 epochs, box/cls/dfl 5.63/0.56/9.04, mosaic 0.909, mixup 0.012, copy_paste 0.075, scale 0.562, fliplr 0.606, translate 0.071, hsv_h/s/v 0.014/0.645/0.566, degrees 1.11, shear 1.46, bgr 0.106. close_mosaic 10. YOLO26s used lr0 0.00038 and 70 epochs. — [YOLO26 Training Recipe](https://docs.ultralytics.com/guides/yolo26-training-recipe)
- Ultralytics fine-tuning advice: defaults are a strong baseline. For >50k images, "match the pretraining recipe more closely", consider MuSGD for long runs, and raise augmentation (mosaic=1.0, mixup=0.3, scale=0.9). For domain imagery, adjust flipud/degrees/hsv. Suggested batch: N 64–128, S 32–64 on consumer GPUs. — [YOLO26 Training Recipe](https://docs.ultralytics.com/guides/yolo26-training-recipe)
- NMS-free: YOLO26 trains dual heads (one-to-many + one-to-one). Inference uses NMS by default, and `nms=False` selects the NMS-free head. — [YOLO26 Training Recipe](https://docs.ultralytics.com/guides/yolo26-training-recipe)

**ONNX export for web:**
- `nms=False` gives an NMS-free output of shape `(batch, max_det=300, 6)` as `[x1,y1,x2,y2,conf,class_id]`. `nms=None` (the default) gives raw `(B, 4+nc, N)` that needs JS-side NMS. `nms=True` embeds NMS in the graph. Default opset is 18. `dynamic` is supported. `quantize=16` gives FP16 and `quantize=8` gives INT8 (static, needs calibration data). `half` is deprecated. With `nms=False` plus quantization, output0 stays FP32 because it carries class ids. TF.js is not listed on the export page. — [Ultralytics Export docs](https://docs.ultralytics.com/modes/export/)

**Licensing:**
- "must either: Open-source your entire project under AGPL-3.0, or Obtain an Ultralytics Enterprise License". "The AGPL-3.0 License covers the training code and the models produced by that training code". Training from scratch does not avoid it. SaaS/API/internal use "behind the scenes" is steered to Enterprise. Enterprise pricing is custom-quoted. — [Ultralytics License page](https://www.ultralytics.com/license)

**Related YOLO-family document models:**
- DocLayout-YOLO: pretraining on the synthetic DocSynth-300K improved DocLayNet by +2.6 (D4LA +1.2). Headline mAPs 70.3 / 79.7 / 78.8 across benchmarks at 85.5 FPS. — [DocLayout-YOLO arXiv 2410.12628](https://arxiv.org/abs/2410.12628). A later paper (arXiv 2610.28171, "Axis-Attentive... Mesh-Guided Synthetic Pretraining") trains for 500 epochs, SGD, lr 0.02, and measures FLOPs at 1600x1600. — [arXiv 2610.28171](https://arxiv.org/pdf/2610.28171) (seen only via search snippet; not fetched).

### Inferences
- **imgsz=1024 is the natural choice for DocLayNet.** The source PNGs are 1025x1025, so 1024 is native resolution: no downsampling of small classes such as Footnote, Page-header and Caption. Expect a measurable drop at 640, but no public A/B on DocLayNet was found. Ultralytics models are fully convolutional, so changing imgsz costs nothing structurally. Compute grows about (1024/640)² ≈ 2.56x.
- **On fliplr:** the strongest public numbers (hantian table) and Docling's Heron (Section 2) both trained WITH horizontal flips. hflip is therefore not catastrophic for box-level layout detection. Mirrored text still "looks like text" at box level, and header/footer semantics are vertical. `flipud` must stay 0.0 because it swaps Page-header and Page-footer. A cleaner recipe tries `fliplr=0.0` vs `0.5` as one ablation. Recommended default for a browser model fed only rendered, upright PDF pages: `fliplr=0.0–0.25`, `flipud=0.0`, `degrees≤1`.
- **Reproduce-then-improve recipe for YOLO26n (Ultralytics):** `yolo detect train model=yolo26n.pt data=doclaynet.yaml imgsz=1024 epochs=40-80 batch=32-64 close_mosaic=10 fliplr=0.0 flipud=0.0 hsv_h=0.0 hsv_s=0.2 hsv_v=0.3 degrees=0 scale=0.5 translate=0.1 mosaic=1.0 mixup=0.0 amp=bf16 cache=ram workers=<=vCPUs> seed=42`, then `yolo export format=onnx nms=False imgsz=1024 opset=18 simplify=True`. Because the hantian run used only 40 epochs at batch 8, longer training, a larger batch and a document-specific augmentation set are the obvious headroom. Unverified: run the ablation.
- `rect=True` (rectangular batches) gains nothing on DocLayNet because the pages are square. It matters only if you add non-square rendered pages. Mosaic is incompatible with rect in Ultralytics (general knowledge, not verified this session).
- The YOLO26n NMS-free ONNX output (300x6) is a better fit for onnxruntime-web/WebGPU than shipping JS NMS. The AGPL constraint applies to the weights you ship to browsers: a closed-source web app would need an Enterprise license.

### Gaps
- Exact args behind each hantian README row (epochs and imgsz may differ from the script defaults for YOLO26/YOLOv12). The README states no hyperparameters. GitHub API access to the repo tree was blocked in this session.
- No public DocLayNet ablation of 640 vs 1024 vs 1280 for nano YOLO.
- Ultralytics' mAP implementation vs pycocotools on DocLayNet: values may differ slightly; not quantified.
- Latest Ultralytics release tag/date could not be fetched (GitHub API blocked).

---

## 2. D-FINE / DEIM / DEIMv2 / RF-DETR fine-tuning recipe (configs, LRs, epochs, EMA, AMP, multi-scale, Mosaic, input size) and Docling's Heron recipe

### Takeaway
D-FINE and DEIM are config-driven. You set `num_classes: 11` and `remap_mscoco_category: False` in `configs/dataset/custom_detection.yml`, then pick `dfine_hgnetv2_{n,s}_custom.yml` (or the `obj2custom` Objects365-init variant). Defaults: AdamW, backbone LR = 0.5x head LR, weight decay 1e-4, grad-clip 0.1, AMP on, EMA 0.9999 with 1000-iter warmup, and strong aug (photometric distort, ZoomOut, IoUCrop, hflip) plus multi-scale batches (0.75x–1.25x base). All of it switches off for the final ~8–20 epochs ("stop_epoch"). Moving 640 to 1024 means changing three places: Resize ops, `collate_fn.base_size`, and `eval_spatial_size`. Positional embeddings and anchors are generated from `eval_spatial_size` for eval/export and computed dynamically during training, so nothing must be retrained architecturally. Docling's own D-FINE/RT-DETRv2 "Heron/Egret" models were trained at 640x640 with AdamW, lr 1e-4 to 2.5e-4, 72–132 epochs, and horizontal flips, on ~150k pages.

### Cited Findings
**D-FINE custom-data workflow and model sizes:**
- Workflow: COCO-format `images/train`, `images/val`, `annotations/instances_{train,val}.json`. Edit `configs/dataset/custom_detection.yml` (`num_classes`, `remap_mscoco_category: False`, paths). Train with `train.py -c configs/dfine/custom/dfine_hgnetv2_${model}_custom.yml --use-amp --seed=0`. To initialise from Objects365, use `configs/dfine/custom/objects365/dfine_hgnetv2_${model}_obj2custom.yml -t model.pth`. — [Peterande/D-FINE README](https://github.com/Peterande/D-FINE)
- Sizes (COCO AP, T4 TensorRT latency): N 4M / 42.8 / 2.12 ms. S 10M / 48.5 / 3.49 ms. M 19M / 52.3. L 31M / 54.0. X 62M / 55.8. The README "highly recommend[s]" Objects365 pretraining but warns it can overfit on very simple categories. Objects365-based checkpoints may carry Objects365 terms. — [D-FINE README](https://github.com/Peterande/D-FINE)
- Linear-scaling rule from the README: when doubling the batch from 32 to 64, double the LRs, halve the EMA warmups (to 500) and LR warmup (to 250), and grid-search weight decay. — [D-FINE README](https://github.com/Peterande/D-FINE)

**Exact config values (read raw from GitHub):**
- **Shared base, `include/optimizer.yml`:** `use_amp: True`, `use_ema: True`, `ema: {decay: 0.9999, warmups: 1000}`, `clip_max_norm: 0.1`, AdamW `lr 0.00025`, backbone `lr 0.0000125`, `betas [0.9,0.999]`, `weight_decay 0.000125`, `MultiStepLR milestones [500]` (i.e. effectively constant LR), `LinearWarmup 500` iters. — [optimizer.yml](https://raw.githubusercontent.com/Peterande/D-FINE/master/configs/dfine/include/optimizer.yml)
- **Shared base, `include/dataloader.yml`:** train ops `RandomPhotometricDistort p=0.5 → RandomZoomOut fill=0 → RandomIoUCrop p=0.8 → SanitizeBoundingBoxes → RandomHorizontalFlip → Resize [640,640]`. Policy `stop_epoch` at epoch 72 disables Photometric/ZoomOut/IoUCrop. `BatchImageCollateFunction base_size 640, base_size_repeat 3, stop_epoch 72` (multi-scale off from then). `total_batch_size 32` ("4 * 8"), `num_workers 4`. Val: `Resize [640,640]`, batch 64. — [dataloader.yml](https://raw.githubusercontent.com/Peterande/D-FINE/master/configs/dfine/include/dataloader.yml)
- **Multi-scale scales:** `generate_scales(base, repeat)` produces sizes from int(0.75·base/32)·32 up to base in steps of 32, then base repeated `base_size_repeat` times, then int(1.25·base/32)·32 down to base. For 640 that is 480…608, 640×repeat, 800…672. — [dataloader.py](https://raw.githubusercontent.com/Peterande/D-FINE/master/src/data/dataloader.py)
- **D-FINE-N COCO (`dfine_hgnetv2_n_coco.yml`):** HGNetv2-B0, return_idx [2,3] (2 scales, strides 16/32), hidden_dim 128, 3 decoder layers. AdamW lr 0.0008, backbone lr 0.0004, wd 1e-4. `epochs: 160 # 148 + 4n`. `total_batch_size: 128`. Aug/multiscale stop at 148. `ema_restart_decay 0.9999`. — [n_coco.yml](https://raw.githubusercontent.com/Peterande/D-FINE/master/configs/dfine/dfine_hgnetv2_n_coco.yml)
- **D-FINE-S COCO:** HGNetv2-B0, 3 scales, hidden 256, 3 decoder layers. lr 0.0002, backbone 0.0001. `epochs: 132 # 120 + 4n`, stop at 120. `base_size_repeat: 20`. Batch is the base 32. — [s_coco.yml](https://raw.githubusercontent.com/Peterande/D-FINE/master/configs/dfine/dfine_hgnetv2_s_coco.yml)
- **D-FINE-S custom from scratch/ImageNet backbone (`dfine_hgnetv2_s_custom.yml`):** lr 0.0004, backbone lr 0.0002, wd 1e-4. `epochs: 220`, aug/multiscale stop at 200, `total_batch_size: 64`, val batch 128. — [s_custom.yml](https://raw.githubusercontent.com/Peterande/D-FINE/master/configs/dfine/custom/dfine_hgnetv2_s_custom.yml)
- **D-FINE-S Objects365→custom (`dfine_hgnetv2_s_obj2custom.yml`):** `HGNetv2.pretrained: False` (full weights come from `-t`). lr 0.00025, backbone 0.000125, wd 0.000125. `epochs: 64 # Early stop`, stop at 56, `base_size_repeat 10`. `ema.warmups: 0`, `lr_warmup duration: 0`. — [s_obj2custom.yml](https://raw.githubusercontent.com/Peterande/D-FINE/master/configs/dfine/custom/objects365/dfine_hgnetv2_s_obj2custom.yml)
- **Model defaults (`dfine_hgnetv2.yml`):** `eval_spatial_size: [640, 640]`, `num_queries: 300`, `num_denoising: 100`, `reg_max: 32`. Loss weights `vfl 1, bbox 5, giou 2, fgl 0.15, ddf 1.5`. Hungarian matcher `class 2, bbox 5, giou 2`. — [dfine_hgnetv2.yml](https://raw.githubusercontent.com/Peterande/D-FINE/master/configs/dfine/include/dfine_hgnetv2.yml)

**Input-size change (640 → 1024) internals:**
- `HybridEncoder`: if `eval_spatial_size` is set, it precomputes a 2D sin-cos `pos_embed` at `eval_spatial_size // stride`. During training, or when `eval_spatial_size is None`, it builds the pos-embed dynamically from the feature map's (w,h). The decoder likewise precomputes `anchors`/`valid_mask` buffers from `eval_spatial_size`. — [hybrid_encoder.py](https://raw.githubusercontent.com/Peterande/D-FINE/master/src/zoo/dfine/hybrid_encoder.py); [dfine_decoder.py](https://raw.githubusercontent.com/Peterande/D-FINE/master/src/zoo/dfine/dfine_decoder.py)
- The README's resize instructions (example for 320): change the Resize size in the train and eval transforms, set `collate_fn.base_size`, and set `eval_spatial_size` in `dfine_hgnetv2.yml`. "Keep these sizes consistent". — [D-FINE README](https://github.com/Peterande/D-FINE)

**DEIM (D-FINE + Dense O2O + MAL) and DEIMv2:**
- DEIM-D-FINE COCO AP vs D-FINE: N 42.8→43.0, S 48.7→49.0, M 52.3→52.7, L 54.0→54.7, X 55.8→56.5. License Apache-2.0. — [Intellindust-AI-Lab/DEIM](https://github.com/Intellindust-AI-Lab/DEIM)
- DEIM claims that integrating with D-FINE cuts training time by 50%, and that it trains an R50 DETR to 53.2% COCO AP on a single RTX 4090 within one day (~24 epochs). — [DEIM arXiv 2412.04234](https://arxiv.org/html/2412.04234v3) (via search snippet)
- **DEIM `base/deim.yml`:** adds `Mosaic output_size 320, rotation_range 10, translation [0.1,0.1], scaling [0.5,1.5], probability 1.0` gated by `mosaic_prob: 0.5`. Mixup `mixup_prob 0.5` within `mixup_epochs [4, 29]`. Aug policy epochs `[4, 29, 50]` (aug ramps on after epoch 4, Mosaic/Mixup stop at 29, all aug stops at 50). Scheduler `flatcosine`, `lr_gamma 0.5`, `warmup_iter 2000`, `flat_epoch 29`, `no_aug_epoch 8`. BN unfrozen. SiLU activations. Loss `mal 1, bbox 5, giou 2, fgl 0.15, ddf 1.5`, gamma 1.5. — [deim.yml](https://raw.githubusercontent.com/Intellindust-AI-Lab/DEIM/main/configs/base/deim.yml)
- **DEIM-N COCO:** lr 0.0008, backbone 0.0004. `epoches: 160 # 148 + 12`, `no_aug_epoch: 12`, policy epochs `[4, 78, 148]`, `mixup_epochs [4, 78]`, stop 148. (The file contains `flat_epoch: 7800`, apparently a typo or deliberate "never decay"; not verified.) — [deim_hgnetv2_n_coco.yml](https://raw.githubusercontent.com/Intellindust-AI-Lab/DEIM/main/configs/deim_dfine/deim_hgnetv2_n_coco.yml)
- **DEIMv2 (released 2025-09-26, arXiv 2509.20787):** Atto 0.5M/23.8 AP, Femto 1.0M/31.0, Pico 1.5M/38.5, N 3.6M/43.0 (HGNetv2), S 9.7M/50.9 (DINOv3-distilled ViT-Tiny, 49.5 GFLOPs), M 18.1M/53.0. Custom data uses the same `custom_detection.yml` / `remap_mscoco_category: False` workflow. The example commands use 4 GPUs. License is listed as a "DEIMv2 License" (`LICENSE.md`), with commercial inquiries via the company. Verify before commercial use. — [DEIMv2 README](https://github.com/Intellindust-AI-Lab/DEIMv2)

**RF-DETR:**
- Detection sizes: Nano 30.5M params (deployed), 384x384, COCO 48.4 AP, RF100-VL 57.7, T4 2.3 ms, **Apache-2.0**. Small 32.1M / 512 / 53.0. Medium 33.7M / 576 / 54.7. Atto/Femto/Pico (7.4–8.4M) and XL/2XL are PML-1.0 (Roboflow license; self-hosted commercial use requires Enterprise). Paper arXiv 2511.09554 (ICLR 2026). — [roboflow/rf-detr README](https://github.com/roboflow/rf-detr)
- Fine-tuning API: COCO-format `train/valid/test/_annotations.coco.json`. Example `epochs=10, batch_size=4, grad_accum_steps=4` (total 16; e.g. 16x1 on A100), `lr=1e-4`, separate `lr_encoder`, `resolution` must be divisible by 56. EMA, early stopping and gradient checkpointing options. Export via `rfdetr[onnxexport]` and `model.export()`. TensorBoard (`tensorboard=True`) and W&B (`wandb=True`). — [RF-DETR train docs](https://rfdetr.roboflow.com/learn/train/) (this page still uses `RFDETRBase` examples and may predate the Nano/Small classes)

**Docling Heron / Egret (IBM, arXiv 2509.11720, 2025-09-15):**
- Data: ~150k single-page documents, 2.3M elements (post-processed DocLayNet + proprietary DocLayNet-v2 + WordScape). Split counts are given in elements: 2,290,447 train / 260,874 val / 253,870 test. — [arXiv 2509.11720](https://arxiv.org/html/2509.11720v1)
- Recipe: images resized to **640x640**. Augmentations: "randomized distortions, zoom out, horizontal flips". AdamW betas [0.9, 0.999]. RT-DETRv2 (heron R50 / heron-101): 72 epochs, lr 1e-4, wd 1e-4. D-FINE: medium 132 epochs, lr 2e-4, wd 1e-4; large/x-large 80 epochs, lr 2.5e-4, wd 1.25e-4. These match the D-FINE repo COCO defaults. Batch size, GPUs and training time are not reported. — [arXiv 2509.11720](https://arxiv.org/html/2509.11720v1)
- Label cleaning: an RT-DETRv2 "filtering detector" trained on a small curated set flagged DocLayNet pages with non-canonical classes. Threshold 0.3 excluded 32% of pages. The result is "canonical-DocLayNet" (22,101 train / 2,804 val / 1,574 test), reported to improve mAP by 7.5–8.4%. — [arXiv 2509.11720](https://arxiv.org/html/2509.11720v1); [search summary](https://arxiv.org/abs/2509.11720)
- Results on canonical DocLayNet (COCO mAP50:95, score threshold 0; A100 latency at batch 200): egret-m 0.765 / 24 ms, egret-l 0.747, egret-x 0.753, heron 0.776 / 31 ms, heron-101 0.780 / 28 ms, old-docling 0.541. — [arXiv 2509.11720](https://arxiv.org/html/2509.11720v1)

### Inferences
- **Recommended D-FINE-S/N (or DEIM-S/N) DocLayNet recipe:** start from the Objects365→COCO checkpoint (`obj2custom` style, `-t`). Copy `dfine_hgnetv2_s_obj2custom.yml`, set `num_classes: 11`, and **delete `RandomHorizontalFlip`** from the ops (or keep it, since Heron did, and ablate). Keep `RandomIoUCrop` but consider a lower p (≈0.5), because crops can cut paragraphs and tables mid-element. Set `RandomZoomOut fill: 255` (white) instead of 0 so padding looks like paper. Batch 32–64 with linear LR scaling (base lr 2.5e-4 / backbone 1.25e-4 at batch 32). Epochs: 72–132 total with the last 8–12 aug-free (`stop_epoch = epochs - 8…12`), following Heron's 132-epoch medium schedule. Keep AMP and EMA 0.9999.
- **For 1024 input:** set Resize to [1024,1024] (train+val), `collate_fn.base_size: 1024` (multi-scale then spans 768…1280), and `eval_spatial_size: [1024,1024]`. Pos-embed and anchors are regenerated from config, so no weight surgery is needed. The 300 queries are ample for DocLayNet pages (the Ultralytics test split averages ~13 boxes/page: 66,454 boxes ÷ ~5k pages; split size unverified). Expect ~2.5x compute and memory per image. Heron shows 640 is enough for ~0.77 mAP on canonical-DocLayNet with M/L models. For N/S models, 800–1024 likely helps small classes (Footnote, Page-header). Unverified: ablate 640 vs 800 vs 1024.
- DEIM's Mosaic (output_size 320, rotation ±10°) is tuned for COCO. For documents, use rotation_range ≤2 and probability ≤0.5, and stop it early (DEIM already stops at ~50% of training).
- RF-DETR-Nano is Apache-2.0 but 30.5M deployed params, about 10x D-FINE-N (4M), so it is heavier for a browser. DEIMv2-N (3.6M) / Pico (1.5M) and D-FINE-N (4M) are the closest DETR-family analogues to YOLO26n (2.4M). Check DEIMv2's license text for commercial use.
- Docling's results say label quality (canonical-DocLayNet) was worth ~8 mAP, more than any architecture change. Any recipe should include a cleaning pass or a filtered subset.

### Gaps
- No public DocLayNet result for D-FINE-N/S or DEIM-N/S specifically. Heron/Egret are M/L/X and evaluate on canonical-DocLayNet, not raw DocLayNet test.
- Docling's training code/config, batch size, GPU count and hours are not public in the report.
- RF-DETR default epochs/augmentations (including whether hflip is on) are not stated on the fetched page.
- DEIMv2 default training epochs and input size are not stated in the README.

---

## 3. Document-appropriate augmentations and sampling (no hflip?, scale jitter, rotation, JPEG/blur/noise, Augraphy, copy-paste, LVIS RFS vs naive 3x oversampling)

### Takeaway
For layout detection, these are safe and useful: scale jitter / multi-scale, small translation, ≤1–2° rotation, mild brightness/contrast, grayscale, and scan degradations (JPEG, blur, noise, Augraphy ink/paper/post-processing layers, kept to a fraction of samples). Vertical flips are harmful (header/footer swap). Horizontal flips are tolerated (Heron and the hantian YOLO runs used them) but are not semantically correct; treat them as an ablation. For class imbalance, LVIS Repeat-Factor Sampling is principled: image repeat = max over its classes of max(1, √(t/f_c)). It is better than naively tripling rare-class images, and it costs one hyperparameter t.

### Cited Findings
- Docling Heron trained with "randomized distortions, zoom out, horizontal flips, and resizing to 640x640". — [arXiv 2509.11720](https://arxiv.org/html/2509.11720v1)
- D-FINE default pipeline: RandomPhotometricDistort p=0.5, RandomZoomOut (fill 0), RandomIoUCrop p=0.8, RandomHorizontalFlip, plus multi-scale 0.75–1.25x, all disabled for the final epochs. — [dataloader.yml](https://raw.githubusercontent.com/Peterande/D-FINE/master/configs/dfine/include/dataloader.yml)
- Ultralytics guidance for domain-specific imagery: tune flipud, degrees and hsv to the domain. — [YOLO26 Training Recipe](https://docs.ultralytics.com/guides/yolo26-training-recipe)
- **Augraphy** (ICDAR 2023 paper, arXiv 2208.14558): a pipeline of an "ink" layer (text/graphics), a paper layer (white or textured), and post-processing distortions (folds, physical deformations). Usage `augraphy.default_augraphy_pipeline()` then `pipeline.augment(img)["output"]`. Not deterministic within a process unless re-seeded. — [Augraphy arXiv 2208.14558](https://arxiv.org/pdf/2208.14558); [GitHub sparkfish/augraphy](https://github.com/sparkfish/augraphy); [PyPI](https://pypi.org/project/augraphy/)
- **Repeat Factor Sampling (LVIS, Gupta et al. 2019):** for each category c, f_c is the fraction of training images containing c. Category repeat r_c = max(1, √(t/f_c)). Image repeat r_i = max over categories in i of r_c. Each epoch repeats each image r_i times (stochastic rounding in implementations). On LVIS, t=0.001 raised rare-class AP from 3.2 to 13.4 and overall AP by +2.2, with −0.6 on frequent classes. Class-aware sampling was worse overall. — [LVIS arXiv 1908.03195, Appendix B.2](https://arxiv.org/pdf/1908.03195) (PDF text extraction dropped the √ glyph and garbled the ≤/> direction; the paper describes the "square-root inverse frequency heuristic", and categories with f_c ≥ t are not oversampled)
- **Simple Copy-Paste** (Ghiasi et al., arXiv 2012.07177): 49.1 mask AP / 57.3 box AP on COCO (+0.6 / +1.5 over previous SOTA), +3.6 mask AP on LVIS rare categories over the 2020 challenge winner, and it is "additive with semi-supervised methods that use pseudo labeling". — [arXiv 2012.07177](https://arxiv.org/abs/2012.07177)
- Ultralytics `copy_paste` needs polygon labels. DocLayNet is box-only, so it is a no-op unless you supply segments. — [default.yaml](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/default.yaml)

### Inferences
- **Recommended document aug set (per-sample probabilities):**
  - Geometry: scale jitter 0.5–1.5 (or multi-scale batches), translate ≤0.1, rotation ±1° (p 0.3), no perspective/shear. Zoom-out padding in white (255), not black.
  - Photometric: brightness/contrast ±20%, grayscale p 0.2, little to no hue (documents are mostly achromatic; colored figures don't need hue shifts).
  - Scan realism (p 0.2–0.3 total): JPEG quality 30–90, Gaussian blur σ≤1, Gaussian noise, Augraphy subsets (InkBleed, LowInkLines, BadPhotoCopy, DirtyDrum, slight Geometric/Folding). The browser target is mostly born-digital PDF renders, so keep degradations a minority of samples.
  - Flips: flipud = 0 always; fliplr is an ablation (0 vs 0.5).
  - Mosaic: useful early (more boxes per batch, scale diversity), but must stop for the final ~10–20% of epochs. Both Ultralytics `close_mosaic` and DEIM's policy do this.
- **Copy-paste for documents:** a box-level variant works. Paste rare-class crops (Title, Footnote, Formula, Caption) onto whitespace regions of other pages. It is doable as a custom transform but is not built into D-FINE or Ultralytics for box-only labels. Expected benefit is unverified for layout.
- **RFS vs "3x oversampling":** DocLayNet class frequency per page is skewed. Title, Footnote and Formula are rare relative to Text, though exact per-class counts were not fetched. RFS with t≈0.1–0.3 is a page-level analogue (DocLayNet has 11 classes, not 1,230, so t=0.001 would do nothing). It oversamples pages containing rare classes by √(t/f_c), automatically and with bounded repeats, and avoids the overfitting of blind 3x duplication. Implement it as a `WeightedRandomSampler` / repeated index list for D-FINE, or as a duplicated image list in the Ultralytics train txt.

### Gaps
- No published ablation of hflip, Augraphy or RFS on DocLayNet layout detection was found.
- DocLayNet per-class page frequencies were not fetched; t must be chosen from your own count.
- The "naive 3x oversampling as in the video" source was not identified; no comparison possible.

---

## 4. Knowledge distillation and pseudo-labeling to scale data (Heron, PP-DocLayout, DocLayout-YOLO teachers; unlabeled PDFs)

### Takeaway
The most directly relevant precedent is PP-DocLayout. It pseudo-labeled unlabeled pages with its large RT-DETR-L model, using per-class thresholds chosen to maximise F1 on labeled val, and trained small PicoDet students on real + pseudo labels: +1.4 mAP@0.5 for M and +3.7/4.7 for S (1.21M params). Docling Heron (Apache-2.0 code/weights per Docling ecosystem; verify) is a strong teacher (0.776–0.780 mAP50:95 on canonical-DocLayNet). The pseudo-label route (box-level "hard" distillation) is architecture-agnostic, so it works for YOLO and D-FINE alike, and it is the cheapest way to add scale.

### Cited Findings
- PP-DocLayout-M/S: "PP-DocLayout-L generates pseudo-labels on unlabeled document images". Per-class thresholds were chosen to maximize F1 on labeled val (values not given). Students PicoDet-M/S, 100 epochs, batch 2/GPU × 8 GPUs, lr 0.02 (M) / 0.06 (S), cosine. Labeled data: 30k train images (Baidu image search + DocLayNet + PubLayNet), 23 classes. — [PP-DocLayout arXiv 2503.17213](https://arxiv.org/html/2503.17213v1)
- Gains: M 73.8→75.2 mAP@0.5. S 66.2→70.9 (the text says +4.7, Table 4 says +3.7; the paper is internally inconsistent). Final: L 90.4% (30.94M, T4 13.39 ms), M 75.2% (5.65M), S 70.9% (1.21M, T4 8.11 ms, CPU 14.49 ms). — [arXiv 2503.17213](https://arxiv.org/html/2503.17213v1)
- PP-DocLayout-L backbone distillation: teacher Vary-ViT-B (frozen) → student PP-HGNetV2-B4 (15.6M) with feature-level supervision, 500k document samples, 768x768, 50 epochs. L detector trained 100 epochs, 8xV100, ~26 h. — [arXiv 2503.17213](https://arxiv.org/html/2503.17213v1)
- Docling teacher candidates: heron-101 0.780, heron 0.776 mAP50:95 on canonical DocLayNet. Docling uses score > 0.5 and per-label minimum scores in post-processing. — [arXiv 2509.11720](https://arxiv.org/html/2509.11720v1)
- Synthetic pretraining alternative: DocSynth-300K pretraining gave +2.6 on DocLayNet for DocLayout-YOLO. — [arXiv 2410.12628](https://arxiv.org/abs/2410.12628)
- Copy-paste is additive with pseudo-labeling (COCO). — [arXiv 2012.07177](https://arxiv.org/abs/2012.07177)

### Inferences
- **Pipeline:**
  1. Render 100k–500k pages from a permissively licensed PDF corpus at 1025px or 1024px, mixing arXiv (CC-licensed subset), government PDFs and Common Crawl PDF corpora.
  2. Run heron-101 (or an ensemble with PP-DocLayout-L / DocLayout-YOLO, with WBF fusion) and map labels to the 11 DocLayNet classes.
  3. Keep boxes above per-class thresholds tuned for precision (F1-optimal on DocLayNet val, as PP-DocLayout did). Drop pages with low mean confidence or with classes the teacher is weak on.
  4. Train the student on real + pseudo at roughly 1:1 to 1:3 real:pseudo per batch.
  5. Fine-tune the final 10–20 epochs on real DocLayNet only, so the teacher's label conventions don't dominate.
- **Self-training pitfalls:**
  - Confirmation bias: students copy teacher errors, especially class-convention mismatches (Heron uses 17 canonical classes with Key-Value/Form/Document Index, so mapping is lossy).
  - Low-threshold noise inflates false positives; high thresholds drop rare classes, which worsens imbalance (combine with RFS).
  - Domain shift: arXiv-heavy data skews toward scientific layouts, so stratify by document type.
  - Evaluation leakage: never pseudo-label DocLayNet val/test pages.
  - Licensing: pseudo-labels inherit no license from Heron, but the PDFs' own licenses apply.
- Logit/feature-level KD (e.g. D-FINE's own FGL/DDF self-distillation is already internal) is harder across architectures. Box-level pseudo-labels are the practical route for a nano student.

### Gaps
- "finepdfs" / CC-MAIN PDF corpora were not researched in this session (size, license, language mix unverified).
- No public result for distilling Heron into a ≤5M-param detector on DocLayNet.
- Heron's license was not verified this session (check the HF card `docling-project/docling-layout-heron`).

---

## 5. Compute: throughput, time per epoch (~70k images), AWS cost (p5 H100, g6e L40S, g7e RTX PRO 6000), bf16, torch.compile, dataloader

### Takeaway
No published images/s figure for D-FINE-N/S or YOLO-nano training on H100 was found, so the throughput below is an estimate. Anchored on published training-time data points, a full DocLayNet run of a nano/small detector is roughly 3–30 GPU-hours depending on model, resolution and epochs. That is $20–$250 on one AWS GPU at on-demand rates. The CPU-side data pipeline (PNG decode + mosaic/augment at 1024px) is the most likely bottleneck, not the GPU. The single-GPU g7e/g6e sizes with 4–8 vCPUs are especially exposed, so pick the 16–32 vCPU sizes or pre-resize/cache images.

### Cited Findings
- **p5.4xlarge (1x H100 80GB):** $6.880/h on-demand in us-east-1/us-east-2 (Vantage, Devzero). Economize gives $6.88/h, $5,022.40/month (updated 2026-07-09). Runs-on lists $7.362 for its cheapest region (eu-north-1). — [Vantage p5.4xlarge](https://instances.vantage.sh/aws/ec2/p5.4xlarge?region=us-east-1); [Economize](https://www.economize.cloud/resources/aws/pricing/ec2/p5.4xlarge/); [Devzero](https://www.devzero.io/instances/aws/p5.4xlarge); [runs-on](https://go.runs-on.com/instances/ec2/p5). AWS Capacity Blocks are an alternative purchase model. — [AWS Capacity Blocks pricing](https://aws.amazon.com/ec2/capacityblocks/pricing)
- **g7e (RTX PRO 6000 Blackwell Server Edition, 96 GB GDDR7, 1597 GB/s per GPU):** sizes are g7e.2xlarge 1 GPU / 8 vCPU / 64 GiB / 1.9 TB NVMe, g7e.4xlarge 1 GPU / 16 vCPU / 128 GiB, g7e.8xlarge 1 GPU / 32 vCPU / 256 GiB, up to g7e.48xlarge with 8 GPUs. AWS pages carry no prices. GA announced January 2026 and expanded to more regions through July 2026. — [AWS G7e page](https://aws.amazon.com/ec2/instance-types/g7e/); [What's New 2026/01](https://aws.amazon.com/about-aws/whats-new/2026/01/amazon-g7e-instances-generally-available); [What's New 2026/07](https://aws.amazon.com/about-aws/whats-new/2026/07/amazon-g7e-additional-regions/)
- g7e.2xlarge on-demand ~$3.3631/h us-east-1 (third-party tracker, unverified). SageMaker ml.g7e.2xlarge $4.20/h (a different billing product). — [Devzero g7e.2xlarge](https://www.devzero.io/instances/aws/g7e.2xlarge); [AWS ML blog G7e on SageMaker](https://aws.amazon.com/blogs/machine-learning/accelerate-generative-ai-inference-on-amazon-sagemaker-ai-with-g7e-instances/)
- **g6e.xlarge (1x L40S 48GB):** $1.861/h on-demand us-east-1 (~$1,358.53/month). Spot as low as ~$0.87/h (fluctuates). — [DoiT g6e.xlarge](https://compute.doit.com/spot/us-east-1/g6e.xlarge); [Vantage g6e.xlarge](https://instances.vantage.sh/aws/ec2/g6e.xlarge)
- **Training-time anchors:**
  - (a) DEIM: an R50 DETR reaches 53.2 COCO AP in ~24 epochs within one day on a single RTX 4090, i.e. ≈118k×24/86,400 ≈ 33 img/s at 640 for a ~136-GFLOP-class model (arithmetic mine). — [DEIM arXiv 2412.04234](https://arxiv.org/html/2412.04234v3)
  - (b) PP-DocLayout-L: 100 epochs on 30k images, 8xV100, ~26 h ≈ 4 img/s/V100 at batch 2/GPU (arithmetic mine). — [arXiv 2503.17213](https://arxiv.org/html/2503.17213v1)
  - (c) D-FINE GFLOPs at 640: N 7, S 25 (DEIM table). DEIMv2-S 49.5. — [DEIM](https://github.com/Intellindust-AI-Lab/DEIM); [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2)
  - (d) DEIM says it halves D-FINE training time. — [DEIM arXiv](https://arxiv.org/html/2412.04234v3)
- D-FINE defaults: `use_amp: True` (the `--use-amp` flag), `num_workers: 4`. Ultralytics supports `amp='bf16'`, `compile` (torch.compile, off by default), and `cache` (RAM/disk). — [optimizer.yml](https://raw.githubusercontent.com/Peterande/D-FINE/master/configs/dfine/include/optimizer.yml); [dataloader.yml](https://raw.githubusercontent.com/Peterande/D-FINE/master/configs/dfine/include/dataloader.yml); [default.yaml](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/default.yaml)
- Docling inference reference: heron-101 28 ms/image on A100 at batch 200. — [arXiv 2509.11720](https://arxiv.org/html/2509.11720v1)

### Inferences (estimates: all throughput numbers below are my extrapolations, not measurements)
- **Image-steps per run** with ~69k train pages:
  - YOLO 40 epochs (hantian) ≈ 2.8M
  - YOLO 100 epochs ≈ 6.9M
  - D-FINE-S obj2custom 64 epochs ≈ 4.4M
  - Heron-style 132 epochs ≈ 9.1M
  - D-FINE-S custom 220 epochs ≈ 15M
- **Assumed single-H100 training throughput (bf16/AMP, GPU-bound, data pipeline keeping up):**
  - D-FINE-N 640: ~250–400 img/s; at 1024: ~100–160
  - D-FINE-S 640: ~150–250 img/s; at 1024: ~60–100
  - YOLO26n/11n 1024: ~150–300 img/s, typically CPU/augmentation-bound with mosaic
  - DETR-family small models are latency-bound (Hungarian matching, denoising queries), so expect lower GPU utilisation than FLOPs suggest.
  - RTX PRO 6000 Blackwell: assume ~0.6–0.9x H100 for these small convnet/DETR models (it has a lot less memory bandwidth than H100 HBM3). L40S: ~0.4–0.6x H100.
  - Validate with a 500-iteration benchmark before committing.
- **Wall-clock and cost on one H100 (p5.4xlarge, $6.88/h):**

  | Run | Image-steps | Est. hours | Est. cost |
  |---|---|---|---|
  | YOLO26n, 1024, 40 ep | 2.8M | ~3–5 h | ~$20–$35 |
  | YOLO26n, 1024, 100 ep | 6.9M | ~6–13 h | ~$45–$90 |
  | D-FINE-S, 640, 64 ep (obj2custom) | 4.4M | ~5–8 h | ~$35–$55 |
  | D-FINE-S, 1024, 132 ep | 9.1M | ~25–42 h | ~$175–$290 |
  | D-FINE-N, 640, 132 ep | 9.1M | ~6–10 h | ~$45–$70 |

  On g7e.4xlarge/8xlarge or g6e, cost per run is likely similar or lower even though hours are longer. Spot instances can cut cost 50%+ with checkpoint/resume (both frameworks support `resume`/`-r`).
- **Memory:** nano/small models at 1024 with batch 32–64 fit comfortably in 48 GB (L40S), and certainly in 80–96 GB. No sharding is needed.
- **Dataloader is the real bottleneck.** DocLayNet PNGs at 1025x1025 are expensive to decode. Mitigations:
  1. Pre-convert to high-quality JPEG/WebP or raw uint8 numpy memmaps at the training size.
  2. Use Ultralytics `cache=ram` (~69k × 1024² × 3 B ≈ 217 GB raw at 1024, which exceeds RAM on small sizes; `cache=disk` or pre-resize to 1024 JPEG instead).
  3. Pick instances with ≥16 vCPUs (g7e.4xlarge+, p5.4xlarge). g7e.2xlarge's 8 vCPUs and g6e.xlarge's ~4 vCPUs (vCPU count for g6e.xlarge not verified) will starve the GPU with mosaic at 1024.
  4. Raise D-FINE `num_workers` above the default 4.
  5. NVIDIA DALI GPU JPEG decode is an option for D-FINE's custom pipeline but adds engineering.
- **bf16 vs fp16:** on H100/Blackwell, bf16 AMP avoids loss-scaling issues. torch.compile gains for small detectors with dynamic multi-scale shapes are uncertain because recompilation is triggered per shape. Disable multi-scale, or use `dynamic=True`, if you compile.
- **Total project budget:** a sweep of ~10–20 short runs (20–40 epochs at 640) plus 2–3 full runs ≈ 60–150 GPU-hours ≈ $400–$1,000 on p5.4xlarge on-demand, less on g7e/g6e or spot. Estimate only.

### Gaps
- No measured training throughput (img/s) for D-FINE-N/S, DEIM, RF-DETR-Nano or YOLO11n/26n on H100, L40S or RTX PRO 6000 was found. The levelup article "Closing the training gap between DETR and YOLO: up to 12x faster from engineering" looked relevant but returned HTTP 403.
- Official AWS on-demand prices for g7e and p5.4xlarge were not retrievable from AWS pages (AWS instance pages don't list prices). Figures are from third-party trackers. g6e.xlarge and p5.4xlarge vCPU counts were not verified.
- No data on torch.compile speedups for D-FINE.

---

## 6. Experiment tracking and evaluation tooling (FiftyOne, W&B / TensorBoard, pycocotools / faster-coco-eval)

### Takeaway
Use COCO-style mAP50:95 from pycocotools (or faster-coco-eval, a faster drop-in) as the single source of truth across frameworks: Docling reports "COCO-tools mAP-50:95", while Ultralytics reports its own implementation. Use W&B or TensorBoard (or ClearML, as hantian did) for curves, and FiftyOne for per-class error analysis: label noise, confusions such as Text↔List-item and Section-header↔Title, and missed small boxes.

### Cited Findings
- Docling evaluates with COCO-tools mAP-50:95 at score threshold 0 (direct predictions). — [arXiv 2509.11720](https://arxiv.org/html/2509.11720v1)
- hantian/ppaanngggg logs to ClearML and evaluates with Ultralytics `model.val(split="test")`. — [train.py](https://raw.githubusercontent.com/ppaanngggg/yolo-doclaynet/main/train.py); [eval.py](https://raw.githubusercontent.com/ppaanngggg/yolo-doclaynet/main/eval.py)
- RF-DETR has built-in TensorBoard (`tensorboard=True`) and W&B (`wandb=True`) logging via `rfdetr[metrics]`. — [RF-DETR train docs](https://rfdetr.roboflow.com/learn/train/)
- D-FINE's evaluator is `CocoEvaluator` (configured in `custom_detection.yml`), per the DEIM custom-data notes. — [DEIM README](https://github.com/Intellindust-AI-Lab/DEIM)
- Tools to use, not researched in depth this session: [FiftyOne](https://github.com/voxel51/fiftyone) (dataset/prediction visualisation, `evaluate_detections` for per-sample TP/FP/FN), [faster-coco-eval](https://github.com/MiXaiLL76/faster_coco_eval) (C++-accelerated COCO eval), [pycocotools](https://github.com/cocodataset/cocoapi).

### Inferences
- **Protocol:**
  1. Export every model's predictions on DocLayNet test (and canonical-DocLayNet test, for comparability with Heron) to COCO JSON at score threshold ~0.001 with max 300 dets.
  2. Score them with the same pycocotools/faster-coco-eval script.
  3. Report overall plus per-class AP and AP_small.
  4. Separately, measure browser latency (onnxruntime-web WebGPU/WASM) at the chosen input size, since that is the deployment constraint.
- Load DocLayNet + predictions into FiftyOne, then sort by per-image FP/FN to find label-noise pages (DocLayNet has known annotation-convention inconsistencies, which is why Docling built canonical-DocLayNet) and confusing class pairs. This is also how to pick pseudo-label thresholds.

### Gaps
- FiftyOne/faster-coco-eval features and versions were not fetched/verified this session.
- Whether Ultralytics val mAP on DocLayNet differs materially from pycocotools was not quantified.

---

## 7. Hyperparameter-search priorities (DocLayNet is mid-size, ~69k pages)

### Takeaway
DocLayNet is "large" by Ultralytics' definition (>50k images), so stay close to the pretrained recipes and search only a few high-leverage knobs, in this order: (1) input resolution, (2) training length and when aug turns off, (3) LR (with linear batch scaling), (4) flip/mosaic/IoU-crop policy, (5) class-imbalance sampling (RFS t), (6) data cleaning / pseudo-label mix. Loss weights and the matcher are last.

### Cited Findings
- Ultralytics: defaults are strong. For >50k images, match the pretraining recipe, consider MuSGD for long runs, and raise augmentation. For <1k images: mosaic 0.5, AdamW lr0 0.001, 50 epochs, freeze 10. — [YOLO26 Training Recipe](https://docs.ultralytics.com/guides/yolo26-training-recipe)
- D-FINE: linear-scale LR with batch; weight decay needs a grid search. The configs comment "Increase to search for the optimal ema" on the epochs field, and add epochs in multiples of 4 after the aug stop ("120 + 4n"). — [D-FINE README](https://github.com/Peterande/D-FINE); [s_coco.yml](https://raw.githubusercontent.com/Peterande/D-FINE/master/configs/dfine/dfine_hgnetv2_s_coco.yml)
- Docling: label cleaning gave +7.5–8.4% mAP, larger than its model-size differences (egret-m 0.765 vs egret-x 0.753). — [arXiv 2509.11720](https://arxiv.org/html/2509.11720v1)
- YOLO26's COCO hyperparameters came from evolutionary search (Ultralytics `model.tune()` style), and N uses a quite different set from S–X. — [YOLO26 Training Recipe](https://docs.ultralytics.com/guides/yolo26-training-recipe)
- On DocLayNet, generations differ by +0.02–0.04 mAP at nano scale (v8n 0.718 → v11n 0.735 → v12n 0.756 → YOLO26n 0.774). — [ppaanngggg/yolo-doclaynet](https://github.com/ppaanngggg/yolo-doclaynet)

### Inferences
- **Suggested search plan** (short runs: 20–30 epochs on a 20–30% stratified subset at 640, then confirm the top 2–3 at full length):
  1. imgsz {640, 800, 1024}
  2. lr0 / base lr ×{0.5, 1, 2}
  3. fliplr {0, 0.5}
  4. mosaic/close_mosaic or stop_epoch {last 10%, last 20%}
  5. RFS t {off, 0.1, 0.3}
  6. Photometric/scan-degradation probability {0, 0.2}
  7. EMA decay {0.9998, 0.9999}
- Use the same seed, and report mean of 2 seeds for final candidates. Nano-model run-to-run variance on DocLayNet is unknown (LVIS Mask R-CNN shows ±0.1–0.2 AP std across 5 runs; [LVIS paper Table 3](https://arxiv.org/pdf/1908.03195)).
- Don't spend budget on loss weights, query count or matcher costs until the data/res/schedule axes are settled.
- **Concrete first experiments, ranked:**
  - (A) YOLO26n Ultralytics reproduction at 1024, 40 epochs, default args. Target ≈0.774; it validates the pipeline in ~3–5 GPU-h.
  - (B) The same with fliplr=0, document photometrics, and 80 epochs.
  - (C) D-FINE-N and D-FINE-S obj2custom at 640 and 1024, without hflip, with white ZoomOut fill.
  - (D) The best of these plus RFS.
  - (E) Plus pseudo-labeled pages from Heron.
  - (F) Optionally DEIMv2-N/Pico if the license fits.

### Gaps
- No published hyperparameter sensitivity study for nano detectors on DocLayNet.
- Seed variance for nano detectors on DocLayNet is unknown.
