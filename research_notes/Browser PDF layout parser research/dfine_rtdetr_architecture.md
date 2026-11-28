# D-FINE and the RT-DETR family: architecture, losses, configs, fine-tuning, export, and nano-size competitors (state as of 2026-11-28)

Method note: most numbers below come straight from the official repos, cloned on 2026-11-28 (D-FINE master @956d170, last commit 2026-08-19; DEIM, last commit 2026-03-24; DEIMv2, last commit 2026-10-23; RT-DETR, 2026-10-09; RT-DETRv4, 2026-07-06; rf-detr, 2026-11-28), and from the arXiv HTML versions of the papers. File-level links point to the GitHub path I read.

---

## 1. D-FINE-N architecture and the exact N/S/M/L/X config values

### Takeaway
D-FINE-N is HGNetv2-B0 with only two returned feature levels (stage3 at stride 16 with 512 ch, stage4 at stride 32 with 1024 ch). Its hybrid encoder uses hidden_dim 128 and AIFI only on the stride-32 map. The decoder has 3 layers, 300 queries, [6,6] sampling points, reg_max 32 and reg_scale 4. The model has about 3.8M params and 7 GFLOPs, and scores 42.8 COCO AP at 2.12 ms (T4, TRT 10.4 FP16). The video's claims are confirmed: there are 2 scales, so a 1024 input gives 64x64 and 32x32 maps, and there are 3 decoder layers.

### Cited Findings

**D-FINE-N model config** (`configs/dfine/dfine_hgnetv2_n_coco.yml`, which overrides the shared `include/dfine_hgnetv2.yml`). Source: [N config](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/dfine_hgnetv2_n_coco.yml), [shared model config](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/include/dfine_hgnetv2.yml)
- Backbone `HGNetv2: name 'B0', return_idx [2, 3], freeze_at -1, freeze_norm False, use_lab True` (use_lab = learnable affine block). The backbone is fully trainable, with no frozen BN.
- `HybridEncoder: in_channels [512, 1024], feat_strides [16, 32], hidden_dim 128, use_encoder_idx [1]` (AIFI on the stride-32 map only), `dim_feedforward 512, expansion 0.34, depth_mult 0.5`. Inherited values: `num_encoder_layers 1, nhead 8, dropout 0., enc_act 'gelu', act 'silu'`.
- `DFINETransformer: feat_channels [128, 128], feat_strides [16, 32], hidden_dim 128, dim_feedforward 512, num_levels 2, num_layers 3, eval_idx -1, num_points [6, 6]`. Inherited values: `num_queries 300, num_denoising 100, label_noise_ratio 0.5, box_noise_scale 1.0, reg_max 32, reg_scale 4, layer_scale 1, cross_attn_method default, query_select_method default`. Decoder code defaults are `nhead=8` and decoder `activation="relu"`.
- Global settings: `eval_spatial_size: [640, 640]`, `use_focal_loss: True`, and `DFINEPostProcessor: num_top_queries 300`.

**HGNetv2-B0 stage table** ([hgnetv2.py](https://github.com/Peterande/D-FINE/blob/master/src/nn/backbone/hgnetv2.py))
- Stem channels are [3, 16, 16].
- Stage columns are (in, mid, out, blocks, downsample, light_block, kernel, layer_num):
  - stage1: [16, 16, 64, 1, False, False, 3, 3]
  - stage2: [64, 32, 256, 1, True, False, 3, 3]
  - stage3: [256, 64, 512, 2, True, True, 5, 3]
  - stage4: [512, 128, 1024, 1, True, True, 5, 3]
- Pretrained weights come from `PPHGNetV2_B0_stage1.pth`.
- `return_idx [2,3]` therefore selects stage3 (512 ch, stride 16) and stage4 (1024 ch, stride 32).
- HF's `dfine-nano-coco` config states the same thing: `out_features ["stage3","stage4"]`, `stage_out_channels [64,256,512,1024]`, `use_learnable_affine_block true`. [HF config.json](https://huggingface.co/ustc-community/dfine-nano-coco/blob/main/config.json)

**Encoder blocks** ([hybrid_encoder.py](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/hybrid_encoder.py))
- CCFF fusion uses `RepNCSPELAN4` (GELAN-style) blocks built from CSPLayer and VGGBlock (RepVGG-style).
- Bottom-up downsampling uses `SCDown` (a pointwise conv followed by a stride-2 depthwise conv) rather than a plain stride-2 conv.

**Decoder internals** ([dfine_decoder.py](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/dfine_decoder.py))
- Cross-attention is multi-scale deformable attention with a per-level number of points (`num_points_list`). The `default` method samples with `F.grid_sample`. The `discrete` method freezes `sampling_offsets` and uses discrete sampling instead.
- Box head:
  - Layer 0 predicts `pre_bboxes = sigmoid(pre_bbox_head(output) + inverse_sigmoid(ref))`, which become the fixed `ref_points_initial`.
  - Every layer i predicts `pred_corners = bbox_head[i](output + output_detach) + pred_corners_undetach`, a residual on the logits of 4×(reg_max+1) bins.
  - The box is `distance2bbox(ref_points_initial, Integral(pred_corners, W), reg_scale)`.
- An LQE (Location Quality Estimator) adds a score from the top-k=4 probabilities of each edge distribution, plus their mean, through a 2-layer MLP with hidden size 64, to the class logits.
- At inference the loop `break`s at `eval_idx`, so layers after `eval_idx` cost nothing.
- Anchors for query selection come from a `grid_size=0.05*2^lvl` grid. When not training and `eval_spatial_size` is set, they are **precomputed from `eval_spatial_size`**.

**Published numbers, D-FINE-N**
- README: COCO AP<sup>val</sup> 42.8, 4M params, 2.12 ms latency, 7 GFLOPs. Released 2024-11-07 ("42.8% AP on COCO @ 472 FPS on T4"). Latency was measured on a T4 at batch 1, FP16, TensorRT 10.4.0. [D-FINE README](https://github.com/Peterande/D-FINE)
- Full COCO breakdown (from the DEIM paper): AP 42.8, AP50 60.3, AP75 45.5, APS 22.9, APM 46.8, APL 62.1, at 148 epochs. [DEIM paper](https://arxiv.org/html/2412.04234)
- Exact size: 3.8M params and 7.2 GFLOPs per the DEIMv2 paper, Table 4 [DEIMv2 paper](https://arxiv.org/html/2509.20787). The HF safetensors for `ustc-community/dfine-nano-coco` hold **3,798,993** F32 parameters, licensed apache-2.0 [HF API](https://huggingface.co/ustc-community/dfine-nano-coco).
- Roboflow's re-benchmark lists D-FINE-N at COCO AP 42.7, AP50 60.2, 2.1 ms, 3.8M params, 640×640. On RF100-VL it scores AP50:95 58.2 and AP50 84.4. [rf-detr README](https://github.com/roboflow/rf-detr)

**README model zoo for all sizes** (COCO AP / params / T4 latency / GFLOPs)
- COCO only: N 42.8 / 4M / 2.12 ms / 7; S 48.5 / 10M / 3.49 / 25; M 52.3 / 19M / 5.62 / 57; L 54.0 / 31M / 8.07 / 91; X 55.8 / 62M / 12.89 / 202.
- Obj365→COCO: S 50.7; M 55.1; L 57.3 (E25 checkpoint); X 59.3.
- There is **no N checkpoint for Obj365 or obj2coco**. [D-FINE README](https://github.com/Peterande/D-FINE)
- Paper table (v1, 2024-10-17): S 10.2M / 25.2 GFLOPs / 48.5 AP (AP50 65.6, AP75 52.6, APS 29.1, APM 52.2, APL 65.4); M 19.2M / 56.6 / 52.3; L 31M / 91 / 54.0; X 62M / 202 / 55.8 (APS 37.3). [D-FINE arXiv HTML](https://arxiv.org/html/2410.13842)

**Per-size architecture deltas** (all files in [configs/dfine](https://github.com/Peterande/D-FINE/tree/master/configs/dfine); the base is the shared include file: hidden 256, ffn 1024, 6 decoder layers, 3 levels at strides [8,16,32], num_points [3,6,3], reg_scale 4)

| Size | Backbone / return_idx | Encoder in_ch, hidden, ffn, expansion, depth_mult | Decoder layers / levels / points | reg_scale | Backbone freeze |
|---|---|---|---|---|---|
| N | B0 / [2,3] | [512,1024], 128, 512, 0.34, 0.5 | 3 / 2 / [6,6] | 4 | none (freeze_norm False) |
| S | B0 / [1,2,3] | [256,512,1024], 256, 1024, 0.5, 0.34 | 3 / 3 / [3,6,3] | 4 | none |
| M | B2 / [1,2,3] | [384,768,1536], 256, 1024, 1.0, 0.67 | 4 / 3 / [3,6,3] | 4 | none |
| L | B4 / [1,2,3] | [512,1024,2048], 256, 1024, 1.0, 1 | 6 / 3 / [3,6,3] | 4 | stem frozen, freeze_norm True |
| X | B5 / [1,2,3] | [512,1024,2048], 384, 2048, 1.0, 1 | 6 / 3 / [3,6,3] (feat_channels 384) | **8** | stem frozen, freeze_norm True |

**Training hyperparameters**
- Shared base ([optimizer.yml](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/include/optimizer.yml), [dataloader.yml](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/include/dataloader.yml)):
  - `use_amp True`
  - `use_ema True`, with `ModelEMA decay 0.9999, warmups 1000`
  - `clip_max_norm 0.1`
  - AdamW with betas (0.9, 0.999)
  - `MultiStepLR milestones [500] gamma 0.1`, which is effectively a constant LR
  - `LinearWarmup warmup_duration 500` (iterations)
  - Train transforms: `RandomPhotometricDistort p0.5`, `RandomZoomOut fill 0`, `RandomIoUCrop p0.8`, `SanitizeBoundingBoxes min_size 1`, `RandomHorizontalFlip`, `Resize [640,640]` (a stretch, not a letterbox), `ConvertPILImage float32 scale True` (no mean/std normalisation), `ConvertBoxes cxcywh normalize`
  - A `stop_epoch` policy turns off PhotometricDistort, ZoomOut and IoUCrop
  - `BatchImageCollateFunction base_size 640`
  - Default total batch 32, val batch 64
- N: lr 8e-4; backbone lr 4e-4; wd 1e-4 (0 for norm/bn/bias in encoder and decoder); **total_batch_size 128**; **epochs 160** with "148 + 4n"; aug stop and multiscale stop at **epoch 148**; `ema_restart_decay 0.9999`; `base_size_repeat ~`, so N trains with **no multi-scale**. [N config](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/dfine_hgnetv2_n_coco.yml)
- S: lr 2e-4; backbone lr 1e-4; wd 1e-4; 132 epochs with stop at 120; base_size_repeat 20.
- M: lr 2e-4; backbone lr 2e-5; 132 epochs with stop at 120; repeat 6.
- L: lr 2.5e-4; backbone lr 1.25e-5; wd 1.25e-4; 80 epochs with stop at 72; repeat 4.
- X: lr 2.5e-4; backbone lr 2.5e-6; wd 1.25e-4; 80 epochs with stop at 72; ema_restart 0.9998; repeat 3. [configs](https://github.com/Peterande/D-FINE/tree/master/configs/dfine)
- The paper's Table 6 agrees (S/M: 120+4 epochs; L/X: 72+2). Paper settings are batch size 32 and EMA 0.9999. Obj365 pretraining used the Objects365 train set plus val minus the first 5k images, with images resized to at most 640. [D-FINE arXiv HTML](https://arxiv.org/html/2410.13842)
- Multi-scale set from `generate_scales(640, r)`: [480, 512, 544, 576, 608] + [640]×r + [800, 768, 736, 704, 672]. The whole batch is resized together via `F.interpolate`. [dataloader.py](https://github.com/Peterande/D-FINE/blob/master/src/data/dataloader.py)
- Two-stage training logic ([det_solver.py](https://github.com/Peterande/D-FINE/blob/master/src/solver/det_solver.py)):
  - At `epoch == stop_epoch` the solver **reloads `best_stg1.pth`** (the best checkpoint by val AP from stage 1) and sets the EMA decay to `ema_restart_decay`.
  - During stage 2, if val AP does not improve, it reduces the EMA decay by 0.0001 and reloads best_stg1.
  - The best checkpoints are saved as `best_stg1.pth` and `best_stg2.pth`.
- Obj2coco N config: 64 epochs with "Early stop"; stop epoch 56; `ema warmups 0`; `lr_warmup 0`. [n_obj2coco config](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/objects365/dfine_hgnetv2_n_obj2coco.yml)

**Paper's lightweight changes vs RT-DETR-HGNetv2-L** (Table 3, D-FINE paper; each line is AP / params / latency)
- Baseline: 53.0 / 32M / 9.25 ms / 110 GFLOPs
- Remove decoder projection layers: 52.4 / 8.02 ms
- Add Target Gating layers: 52.8
- Encoder CSP → GELAN: 53.5 / 46M / 10.69 ms
- Halve the GELAN hidden dim: 52.8 / 31M / 8.01 ms
- Uneven sampling points S3/M6/L3: 52.9 / 7.90 ms
- RT-DETRv2 training strategy: 53.0
- + FDR: 53.5 / 8.07 ms
- + GO-LSD: **54.0** / 31M / 8.07 ms / 91 GFLOPs

[D-FINE arXiv HTML](https://arxiv.org/html/2410.13842)

### Inferences
- With strides [16, 32], a 640 input gives 40×40 and 20×20 maps (2000 tokens). A 1024 input gives 64×64 and 32×32 maps (5120 tokens). Small text-line or footnote-sized layout regions get no stride-8 map in N. That is the main architectural reason to consider S, which has a stride-8 level, if tiny elements matter.
- N trains at a fixed 640 with no multiscale and a batch of 128 (lr 8e-4). If the fine-tuning batch is smaller, scale the lr linearly, as the README recommends for batch-size changes.
- Paper notation vs code: the paper's a = code `up` = 0.5. The paper's c corresponds to 1/`reg_scale`, so (½, ¼) ⇔ up 0.5, reg_scale 4. This follows from the code dividing by `reg_scale` in `distance2bbox` and using `up*reg_scale` as the bound in `weighting_function`. X uses reg_scale 8, which gives c = 1/8.

### Gaps
- The arXiv v1 HTML has no D-FINE-N row. N appears only in the README, which says "4M", and in later papers (DEIM, DEIMv2). I did not check whether a later arXiv version or the ICLR 2025 camera-ready adds N, and the fetched page does not state the venue.
- I did not verify a per-module param breakdown (backbone, encoder, decoder) for N.

---

## 2. FDR, GO-LSD and the loss terms

### Takeaway
FDR replaces direct box regression. Each decoder layer predicts residual logits for 4 edge-distance distributions over N+1=33 bins, which are integrated with a non-uniform weighting function W(n) relative to the layer-0 initial box. GO-LSD distills the final layer's distributions into the earlier layers using KL divergence (the DDF loss) over the union of Hungarian matches from all layers. The total loss is VFL 1, L1 5, GIoU 2, FGL 0.15, DDF 1.5, with Hungarian costs class 2, bbox 5, GIoU 2.

### Cited Findings

**FDR equations** (paper; a, c and N as in the paper) — [D-FINE arXiv HTML](https://arxiv.org/html/2410.13842)
- Initial box b⁰ = {x, y, W, H} with edge distances d⁰ = {t, b, l, r}.
- Layer l refines the distances as d^l = d⁰ + {H, H, W, W} · Σₙ W(n)·Pr^l(n).
- The distributions update residually: Pr^l(n) = Softmax(Δlogits^l(n) + logits^{l−1}(n)).

**Weighting function**
- W(0) = −2a and W(N) = 2a.
- For 1 ≤ n < N/2: W(n) = c − c·(a/c + 1)^((N−2n)/(N−2)).
- For N/2 ≤ n ≤ N−1: W(n) = −c + c·(a/c + 1)^((2n−N)/(N−2)).
- The result is fine bins near zero and coarse bins at the ends. [D-FINE arXiv HTML](https://arxiv.org/html/2410.13842)
- Code: `weighting_function(reg_max, up, reg_scale)` builds `[-2·up·reg_scale, left…, 0, right…, 2·up·reg_scale]` with `step = (up·reg_scale + 1)^(2/(reg_max−2))`. `distance2bbox` computes `x1 = cx − (0.5·reg_scale + d_l)·(w/reg_scale)`, and likewise for the other edges. [dfine_utils.py](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/dfine_utils.py)
- The `Integral` layer computes `softmax(x.reshape(-1, reg_max+1)) @ W`. [dfine_decoder.py](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/dfine_decoder.py)

**Ablations on D-FINE-L** (AP)
- (a, c) = (½, ¼): 53.3 (best); learnable: 53.1.
- N bins: 4 → 53.3; 8 → 53.4; 16 → 53.5; **32 → 53.7**; 64 → 53.6; 128 → 53.6.
- DDF temperature T: 1 → 53.2; 2.5 → 53.7; **5 → 54.0**; 7.5 → 53.8; 10 → 53.7; 20 → 53.5.

[D-FINE arXiv HTML](https://arxiv.org/html/2410.13842)

**FGL (Fine-grained Localization) loss**
- L_FGL = Σ_l Σ_k IoU_k·(ω←·CE(Pr^l_k, n←) + ω→·CE(Pr^l_k, n→)).
- The target is φ = (d^GT − d⁰)/{H, H, W, W}. The weights interpolate linearly between the two bins adjacent to φ.
- Code: `bbox2distance` + `translate_gt` produce the left-bin index and the right/left weights. Targets are clamped to [0, reg_max−0.1].
- `unimodal_distribution_focal_loss` is weighted by the IoU of the matched pred to the GT.

[D-FINE arXiv HTML](https://arxiv.org/html/2410.13842), [dfine_criterion.py](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/dfine_criterion.py)

**DDF (Decoupled Distillation Focal) loss**
- L_DDF = T²·Σ_{l<L} ( Σ_matched α_k·KL(Pr^l_k ‖ Pr^L_k) + Σ_unmatched β_k·KL(...) ).
- α_k = IoU_k·√K_m/(√K_m + √K_u) and β_k = Conf_k·√K_u/(√K_m + √K_u), with T = 5. [D-FINE arXiv HTML](https://arxiv.org/html/2410.13842)
- In code, the KL is computed on `log_softmax(pred/T)` vs `softmax(teacher/T)`, multiplied by T². Unmatched predictions are weighted by the teacher's max sigmoid class score, and matched ones by IoU. `num_pos` and `num_neg` are taken as sqrt of the counts scaled by `8 / batch_per_GPU`. [dfine_criterion.py](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/dfine_criterion.py)

**GO-LSD**
- Hungarian matching runs on each decoder layer's predictions. The indices are merged into a union set via `_get_go_indices`. Box and local losses use the union set, normalised by `num_boxes_go`, while classification stays one-to-one, so no duplicate boxes are introduced. [D-FINE arXiv HTML](https://arxiv.org/html/2410.13842), [dfine_criterion.py](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/dfine_criterion.py)

**VFL in code**
- BCE-with-logits against an IoU-valued soft target, with weight `alpha·p^gamma·(1−target) + target_score`, where alpha = 0.75 and gamma = 2.0. [dfine_criterion.py](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/dfine_criterion.py), [shared model config](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/include/dfine_hgnetv2.yml)

**Weights and matcher**
- `weight_dict {loss_vfl 1, loss_bbox 5, loss_giou 2, loss_fgl 0.15, loss_ddf 1.5}`, `losses ['vfl','boxes','local']`.
- `HungarianMatcher weight_dict {cost_class 2, cost_bbox 5, cost_giou 2}, alpha 0.25, gamma 2.0`. [shared model config](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/include/dfine_hgnetv2.yml)
- HF `DFineConfig` uses identical defaults: `weight_loss_vfl 1.0, weight_loss_bbox 5.0, weight_loss_giou 2.0, weight_loss_fgl 0.15, weight_loss_ddf 1.5, matcher_class_cost 2.0, matcher_bbox_cost 5.0, matcher_giou_cost 2.0, focal_loss_alpha 0.75, focal_loss_gamma 2.0, max_num_bins 32, reg_scale 4.0, up 0.5, top_prob_values 4, lqe_hidden_dim 64, lqe_layers 2`. [HF D-FINE docs](https://huggingface.co/docs/transformers/model_doc/d_fine)

**Generalisation claim**
- The abstract says FDR + GO-LSD improve "a wide range of DETR models by up to 5.3% AP with negligible extra parameters and training costs." [HF D-FINE docs (abstract)](https://huggingface.co/docs/transformers/model_doc/d_fine)

### Inferences
- FDR refines relative to the layer-0 box, and edge offsets are bounded to ±2·up·(W or H)/... in normalised units. A box that layer 0 places very wrongly can only be corrected within that range. For long, thin layout elements such as text lines and table rows, the per-edge distributions treat aspect ratio naturally, because distances scale with W and H separately.

### Gaps
- I did not verify a paper ablation that isolates FGL vs DDF weights (0.15 / 1.5) beyond the table of defaults.

---

## 3. RT-DETR basics: hybrid encoder, query selection, denoising, matching, NMS-free

### Takeaway
RT-DETR ("DETRs Beat YOLOs on Real-time Object Detection", arXiv 2304.08069, CVPR 2024) introduced the template D-FINE inherits:
- an efficient hybrid encoder (AIFI single-scale transformer on S5 only, plus CCFF conv fusion)
- top-300 encoder-token query selection (IoU-aware in early versions, "uncertainty-minimal" in v3)
- a deformable-attention decoder with DINO-style contrastive denoising
- Hungarian one-to-one matching, so no NMS is needed.

### Cited Findings

**Why NMS-free matters**
- NMS time grows as the confidence threshold falls or the IoU threshold rises. For YOLOv8 on a T4, conf 0.001 / IoU 0.7 gives 52.9 AP with 2.36 ms of NMS, while conf 0.05 gives 51.2 AP with 1.06 ms. [RT-DETR arXiv HTML](https://arxiv.org/html/2304.08069)
- One-to-one matching lets DETRs skip NMS entirely.

**Hybrid encoder**
- AIFI: Q = K = V = Flatten(S5), F5 = Reshape(AIFI(Q,K,V)), O = CCFF({S3, S4, F5}). AIFI is a single transformer layer.
- CCFF fusion block: two 1×1 convs, N RepBlocks (3 in the appendix), and an element-wise add.
- Encoder ablation (AP / latency): A 43.0 / 7.2 ms → D 46.4 / 12.2 ms → D(S5) 46.8 / 7.9 ms → E 47.9 / 9.3 ms. Applying attention only on S5 cut latency 35% while gaining 0.4 AP. [RT-DETR arXiv HTML](https://arxiv.org/html/2304.08069)

**Query selection**
- Uncertainty U(X̂) = ‖P(X̂) − C(X̂)‖, the gap between localisation and classification, is added to the classification loss: L = L_box + L_cls(U, ĉ, c). Top K = 300 encoder features become queries.
- Vanilla selection gives 47.9 AP; uncertainty-minimal gives 48.7 AP.
- The v3 HTML no longer contains the earlier "IoU-aware" wording. [RT-DETR arXiv HTML](https://arxiv.org/html/2304.08069)

**Decoder speed tuning**
- Decoder settings: 6 layers, 4 points.
- Dropping trailing decoder layers at inference costs little: R50 at layer 5 gives 53.0 vs 53.1 AP, with latency 8.8 vs 9.3 ms. [RT-DETR arXiv HTML](https://arxiv.org/html/2304.08069)
- D-FINE's `eval_idx` implements the same idea. [dfine_decoder.py](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/dfine_decoder.py)

**Losses, matching and denoising**
- Matching costs: class 2.0 (focal, α 0.25, γ 2.0), bbox 5.0, GIoU 2.0.
- Losses: class 1.0 (VFL-style, α 0.75, γ 2.0), bbox 5.0, GIoU 2.0.
- Denoising (from DINO): 200 DN queries, label noise 0.5, box noise scale 1.0. [RT-DETR arXiv HTML](https://arxiv.org/html/2304.08069)
- D-FINE uses `num_denoising: 100` with the same noise settings. [shared model config](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/include/dfine_hgnetv2.yml)

**Training recipe and results**
- AdamW, lr 1e-4, backbone lr 1e-5, wd 1e-4, grad clip 0.1, EMA 0.9999, warmup 2000 steps, batch 16, 72 epochs (6×), PP-YOLOE-style augmentations, input 640. [RT-DETR arXiv HTML](https://arxiv.org/html/2304.08069)
- RT-DETR repo results (COCO AP / params / GFLOPs / T4 FPS):
  - R18: 46.5 / 20M / 60 / 217
  - R34: 48.9 / 31M / 92 / 161
  - R50: 53.1 / 42M / 136 / 108
  - HGNetv2-L: 53.0 / 32M / 110 / 114
  - HGNetv2-X: 54.8 / 67M / 234 / 74
  - R18 with Obj365: 49.2
- License: Apache-2.0. [RT-DETR repo](https://github.com/lyuwenyu/RT-DETR)

**RT-DETRv2** (2024-07-24; arXiv 2407.17140)
- COCO AP: S (R18) 48.1 (20M, 217 FPS), M* 49.9, M 51.9, L 53.4 (42M), X 54.3 (76M).
- Adds a `discrete` cross-attention option (`cross_attn_method: discrete`). The "_dsp" models lose 0.1–0.4 AP50, for example S_dsp scores 47.4 AP, and "can use TensorRT 8.4 (or even older versions)".
- Per-level `num_points` is configurable, for example [4,4,4].

[RT-DETRv2 README](https://github.com/lyuwenyu/RT-DETR/blob/main/rtdetrv2_pytorch/README.md)

### Inferences
- "NMS-free" in D-FINE's ONNX graph means the postprocessor only does a sigmoid, a top-k and a gather (see section 5). Duplicate boxes can still appear when classes are confused or the model is under-trained, which is what issue #332 reports.

### Gaps
- I did not re-read the RT-DETRv2 paper's full "bag-of-freebies" list (dynamic augmentation, scale-adaptive hyperparameters). Only the repo README was verified.

---

## 4. Later relatives: do they beat D-FINE-N at nano size?

### Takeaway
At the about-4M-param scale, the only verified improvements over D-FINE-N (42.8 AP) are DEIM-D-FINE-N (43.0) and DEIMv2-N (43.0, 3.6M params). Both share the same B0 two-scale architecture and both gain only +0.2 AP.
- RF-DETR-N is much stronger (48.4 COCO AP, Apache-2.0) but has 30.5M params, because it uses a DINOv2 ViT backbone at 384 px input. It is similar in latency (2.3 ms), not in size.
- RT-DETRv4, RT-DETRv3, RT-DETRv2, LW-DETR and EdgeCrafter have no ~4M nano model.
- Licensing matters: D-FINE, DEIM, RT-DETR(v2/v4), LW-DETR and RF-DETR N/S/M/L are Apache-2.0. DEIMv2's current repo license is **non-commercial**, and RF-DETR Atto/Femto/Pico/XL/2XL use PML 1.0.

### Cited Findings

**DEIM** (arXiv 2412.04234, CVPR 2025)
- Dense O2O: keeps one-to-one matching but raises the number of targets per image through mosaic and mixup, to about 25 objects on average. It is disabled after 50% of epochs.
- MAL: for y=1, −q^γ·log p − (1−q^γ)·log(1−p); for y=0, −p^γ·log(1−p), with γ = 1.5. VFL's α is removed, and MAL penalises low-IoU matches more strongly.
- Uses a FlatCosine LR schedule.
- DEIM-D-FINE-N: 148 epochs, 4M, 7 GFLOPs, 2.12 ms, **43.0 AP** (AP50 60.4, AP75 46.2, APS 24.5, APM 47.1, APL 62.1). D-FINE-N is 42.8 / APS 22.9.
- Other sizes: S 49.0, M 52.7, L 54.7, X 56.5.

[DEIM paper](https://arxiv.org/html/2412.04234)
- Repo: Nano released 2025-03-05; Apache-2.0. The N config has 160 epochs ("148+12"), `no_aug_epoch 12`, aug policy epochs [4, 78, 148], mixup epochs [4, 78], stop_epoch 148.
- Loss weights: `{loss_mal 1, loss_bbox 5, loss_giou 2, loss_fgl 0.15, loss_ddf 1.5}`.

[DEIM repo](https://github.com/ShihuaHuang95/DEIM), [deim_hgnetv2_n_coco.yml](https://github.com/ShihuaHuang95/DEIM/blob/main/configs/deim_dfine/deim_hgnetv2_n_coco.yml), [deim.yml](https://github.com/ShihuaHuang95/DEIM/blob/main/configs/base/deim.yml)

**DEIMv2** ("Real-Time Object Detection Meets DINOv3", arXiv 2509.20787; released 2025-09-26; arXiv v5 page dated 27 Oct 2026)
- Repo table (COCO AP / params / GFLOPs / latency):
  - Atto: 23.8 / 0.5M / 0.8 / 1.10 ms
  - Femto: 31.0 / 1.0M / 1.7 / 1.45
  - Pico: 38.5 / 1.5M / 5.2 / 2.13
  - **N: 43.0 / 3.6M / 6.8 / 2.32**
  - S: 50.9 / 9.7M / 49.5 / 5.78
  - M: 53.0 / 18.1M / 84.1
  - L: 56.0 / 32.2M / 144.5
  - X: 57.8 / 50.3M / 200.0
- FLOPs were corrected on 2026-10-22 to include attention.

[DEIMv2 repo](https://github.com/Intellindust-AI-Lab/DEIMv2)
- Paper details:
  - N uses unpruned HGNetv2-B0 with 2 scales, 3 decoder layers, 300 queries, hidden 128. Pico, Femto and Atto use pruned B0 (stage 4 removed), 200/150/100 queries, and inputs 640/416/320.
  - FGL and DDF are disabled for Pico, Femto and Atto.
  - S/M/L/X use DINOv3-derived ViTs with the STA adapter.
  - DEIMv2 says its gains are mainly on medium and large objects, and that "small-object detection remains a challenge."
  - Table 4 lists D-FINE-Nano at 3.8M / 7.2 GFLOPs / 42.8 and DEIM-Nano at 3.6M / 6.9 / 43.0.

[DEIMv2 paper](https://arxiv.org/html/2509.20787)
- The DEIMv2 N config is literally D-FINE-N's architecture: B0 with return_idx [2,3], hidden 128, `version: 'dfine'`. It adds a matcher change at epoch 136 and Copy-Blend aug (`copyblend_prob 0.4`). [deimv2_hgnetv2_n_coco.yml](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/main/configs/deimv2/deimv2_hgnetv2_n_coco.yml)
- **License (current repo):** "DEIMv2 License", which grants use "solely for Non-Commercial Purposes" and says "No rights are granted for Commercial Use." [DEIMv2 LICENSE.md](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/main/LICENSE.md)
- HF models are at huggingface.co/Intellindust, uploaded 2025-11-03. [DEIMv2 repo](https://github.com/Intellindust-AI-Lab/DEIMv2)
- There is an internal latency inconsistency: the paper's Table 1 gives Atto 1.61 ms and the README gives 1.10 ms. [DEIMv2 paper](https://arxiv.org/html/2509.20787); [DEIMv2 repo](https://github.com/Intellindust-AI-Lab/DEIMv2)

**RF-DETR** (Roboflow)
- README table (COCO AP50:95 / params / latency / resolution / license):
  - A: 30.5 / 7.4M / 1.0 ms / 380 / PML
  - F: 37.8 / 7.9M / 1.4 / 384 / PML
  - P: 41.6 / 8.4M / 1.7 / 560 / PML
  - **N: 48.4 / 30.5M / 2.3 ms / 384×384 / Apache 2.0**
  - S: 53.0 / 32.1M / 3.5 / 512 / Apache
  - M: 54.7 / 33.7M / 576 / Apache
  - L: 56.5 / 33.9M / 704 / Apache
  - XL: 58.6 / PML
  - 2XL: 60.1 / PML
- RF100-VL AP50:95: RF-DETR-N 57.7 vs D-FINE-N 58.2. So D-FINE-N is slightly better on the fine-tuning benchmark despite being 8× smaller.
- Atto, Femto, Pico, XL and 2XL ship only in `rfdetr[plus]` under PML 1.0, where commercial self-hosting requires an Enterprise add-on.

[rf-detr README](https://github.com/roboflow/rf-detr)
- HF transformers' object-detection task guide now uses `MODEL_NAME = "Roboflow/rf-detr-medium"`. [transformers task guide](https://huggingface.co/docs/transformers/tasks/object_detection)

**RT-DETRv4** (arXiv 2510.25257; code 2025-11-17; ECCV 2026 per repo, 2026-06-18)
- VFM-distillation framework. Only S/M/L/X exist: S 49.8 AP / 3.66 ms, M 53.7, L 55.4, X 57.0. **No N.**
- License: Apache-2.0. [RT-DETRv4 repo](https://github.com/RT-DETRs/RT-DETRv4)

**RT-DETRv3** (arXiv 2409.08475, WACV 2025)
- Smallest model is R18: 20M params, 60 GFLOPs, 4.6 ms. The abstract says 48.1 AP but the table says 48.7, which is inconsistent. No nano. [RT-DETRv3 arXiv](https://arxiv.org/abs/2409.08475), [mlanthology](https://mlanthology.org/wacv/2025/wang2025wacv-rtdetrv3)

**LW-DETR** (arXiv 2406.03459)
- tiny: 12.1M, 11.2 GFLOPs, 2.0 ms, 42.6 AP
- small: 14.6M, 48.0 AP
- medium: 28.2M, 52.5 AP
- large: 46.8M, 56.1 AP
- xlarge: 118M, 58.3 AP
- Uses Obj365 pretraining. Apache-2.0. [LW-DETR repo](https://github.com/Atten4Vis/LW-DETR)

**EdgeCrafter / ECDet** (same lab as DEIMv2; arXiv 2603.18739, TMLR 2026)
- Smallest size is S (under 10M params, 51.7 AP COCO-only / 53.6 with Obj365). No nano. The page states no open-source license. [EdgeCrafter page](https://intellindust-ai-lab.github.io/projects/EdgeCrafter/)

### Inferences
- For a commercially clean, about-4M, browser-friendly detector, D-FINE-N COCO weights (Apache-2.0) and DEIM-D-FINE-N (Apache-2.0, +0.2 AP, +1.6 APS) are the candidates.
  - DEIM's training recipe (Dense O2O, MAL, FlatCosine) can be reused on the identical N architecture. Its exported graph is the same family, so the ONNX and browser pipeline would not change.
  - DEIMv2-N gives no AP gain over DEIM-N and is non-commercial, so it is not attractive.
- RF-DETR-N is better if model size (30.5M params, ~120 MB fp32) is acceptable for browser delivery.

### Gaps
- I could not verify from a primary source the license DEIMv2 had at its original September 2025 release. The current LICENSE.md is non-commercial and copyright 2026. Whether that applies retroactively to weights downloaded earlier is unknown.
- I found no verified YOLO26-N vs D-FINE-N document-layout comparison. The RF-DETR README lists YOLO26-N at 40.3 COCO AP, 2.6M params, AGPL-3.0. [rf-detr README](https://github.com/roboflow/rf-detr)
- No "RT-DETR-N" or "RT-DETRv4-N" exists in the official repos.

---

## 5. Fine-tuning on custom COCO data (official repo and HF), and ONNX export

### Takeaway
Official repo:
- Copy `configs/dataset/custom_detection.yml`, setting `num_classes` and `remap_mscoco_category: False`, then use `configs/dfine/custom/dfine_hgnetv2_n_custom.yml` with `-t <ckpt>`.
- No N obj2custom config or N Objects365 checkpoint exists, so tune N from `dfine_n_coco.pth`.
- Mismatched class heads are skipped when loading.

HF: `DFineForObjectDetection.from_pretrained("ustc-community/dfine-nano-coco", id2label=..., label2id=..., ignore_mismatched_sizes=True)` with `RTDetrImageProcessor`, which does a 640×640 stretch, rescales by 1/255 and applies no normalisation.

ONNX export: wraps model + postprocessor. Inputs are `images` [N,3,640,640] and `orig_target_sizes` [N,2] as (w,h). Outputs are `labels`, `boxes` (xyxy in pixels) and `scores`, each with 300 top-k (query×class) entries. Opset is 16 and only the batch axis is dynamic.

### Cited Findings

**Official custom-data recipe** ([README](https://github.com/Peterande/D-FINE))
1. Set `remap_mscoco_category: False`.
2. Use COCO-format JSONs.
3. Edit `custom_detection.yml` with `num_classes` (default placeholder 777), `img_folder` and `ann_file`.
4. Train: `torchrun ... train.py -c configs/dfine/custom/dfine_hgnetv2_${model}_custom.yml --use-amp --seed=0`.
5. Tune from Obj365: `-c configs/dfine/custom/objects365/dfine_hgnetv2_${model}_obj2custom.yml ... -t model.pth`. You can optionally edit `self.obj365_ids` in `src/solver/_solver.py` to map Obj365 classes to yours for faster convergence.
- The README warns that Obj365 pretraining "is generally beneficial for complex scene understanding. If your categories are very simple, it might lead to overfitting."
- Batch-size change rule: scale lr linearly, set EMA decay to `1 − (1 − decay)·k`, and divide EMA warmups and lr warmup by k.
- Input-size change: change `Resize size`, `collate_fn.base_size` and `eval_spatial_size`.

[README](https://github.com/Peterande/D-FINE), [custom_detection.yml](https://github.com/Peterande/D-FINE/blob/master/configs/dataset/custom_detection.yml)

**N custom config**
- Same architecture as N-COCO. **epochs 220**, aug and multiscale stop at **200**, batch 128, lr 8e-4, backbone 4e-4. [dfine_hgnetv2_n_custom.yml](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/custom/dfine_hgnetv2_n_custom.yml)
- Obj2custom configs exist only for S/M/L/X. The S variant uses 64 epochs, stop 56, lr 2.5e-4, backbone 1.25e-4, `pretrained: False`, EMA and LR warmup 0, base_size_repeat 10. [obj2custom S](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/custom/objects365/dfine_hgnetv2_s_obj2custom.yml)
- The maintainer confirmed (2026-03-04, issue #346) that "Pre-training on N has not been attempted." [issue #346](https://github.com/Peterande/D-FINE/issues/346)

**Category ids**
- The dataset stores `orig_size = [w, h]`. [coco_dataset.py](https://github.com/Peterande/D-FINE/blob/master/src/data/dataset/coco_dataset.py)
- With `remap_mscoco_category False`, labels must already be contiguous 0..num_classes−1 in the model's eyes. The postprocessor remaps via `mscoco_label2category` only when the flag is True. [postprocessor.py](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/postprocessor.py)

**HF transformers**
- D-FINE was contributed by VladOS95-cyber. Docs are current at v5.24.1.
- Usage: `AutoImageProcessor` + `DFineForObjectDetection`, then `image_processor.post_process_object_detection(outputs, target_sizes=[(h, w)], threshold=0.5)`.
- Training outputs include `loss`, `loss_dict` and `auxiliary_outputs`.
- Labels are a list of dicts with `class_labels` and `boxes` (normalised cx, cy, w, h). [HF D-FINE docs](https://huggingface.co/docs/transformers/model_doc/d_fine)
- Checkpoints, all apache-2.0 per the card for nano:
  - `ustc-community/dfine-{nano,small,medium,large,xlarge}-coco`
  - `-obj2coco` for small, medium, xlarge, plus `large-obj2coco-e25`
  - `-obj365` for small, medium, large, xlarge
  - **There is no nano obj365 or obj2coco.** nano-coco was created 2025-03-28. [HF API listing](https://huggingface.co/ustc-community)
- `dfine-nano-coco/preprocessor_config.json`: `RTDetrImageProcessor`, `size 640×640`, `do_resize true`, `do_rescale true (1/255)`, **`do_normalize false`**, `do_pad false`, `resample 2` (bilinear). This matches the original pipeline, which has no mean/std. [preprocessor_config.json](https://huggingface.co/ustc-community/dfine-nano-coco/blob/main/preprocessor_config.json)
- HF config differences from the original N yaml:
  - `freeze_backbone_batch_norms: true`, whereas the original N uses `freeze_norm: False`.
  - `anchor_image_size: null`, which in HF means anchors are generated dynamically when null or when training, so any input size works.
  - `decoder_activation_function relu`, `encoder_activation_function gelu`, `activation_function silu`.

[HF nano config.json](https://huggingface.co/ustc-community/dfine-nano-coco/blob/main/config.json), [modeling_d_fine.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/d_fine/modeling_d_fine.py)

**HF Trainer guidance** (from the generic object-detection task guide, now written for RF-DETR)
- Pass `id2label`, `label2id` and `ignore_mismatched_sizes=True`. Set `remove_unused_columns=False` and `eval_do_concat_batches=False`.
- Example args: `learning_rate 5e-5, lr_scheduler_type cosine, weight_decay 1e-4, max_grad_norm 0.01, bf16=True, metric_for_best_model "eval_map"`.
- Albumentations is used with `BboxParams(format="coco", clip=True, min_area=25)`. [transformers task guide](https://huggingface.co/docs/transformers/tasks/object_detection)
- I found no official HF D-FINE-specific Trainer notebook. Search turned up a Roboflow notebook named `train-d-fine-object-detection-on-custom-dataset.ipynb`, which I could not open. [search result: Roboflow notebooks PR](https://gh.nn.ci/roboflow/notebooks/pull/348)

**ONNX export** ([export_onnx.py](https://github.com/Peterande/D-FINE/blob/master/tools/deployment/export_onnx.py))
- Command: `python tools/deployment/export_onnx.py --check -c <cfg> -r model.pth`. `--check` and `--simplify` (onnxsim) default to True.
- The script sets `HGNetv2.pretrained=False`, then loads `checkpoint["ema"]["module"]` if present, otherwise `checkpoint["model"]`.
- It wraps `cfg.model.deploy()` and `cfg.postprocessor.deploy()` in `forward(images, orig_target_sizes)`.
- Dummy input is `torch.rand(32,3,640,640)`. `input_names ["images","orig_target_sizes"]`, `output_names ["labels","boxes","scores"]`, `dynamic_axes` on dim 0 only, `opset_version=16`, `do_constant_folding=True`.
- TensorRT: `trtexec --onnx=model.onnx --saveEngine=model.engine --fp16`.

**Postprocessor top-k behaviour** ([postprocessor.py](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/postprocessor.py))
- Boxes are converted cxcywh→xyxy, then multiplied by `orig_target_sizes.repeat(1,2)`. That means `orig_target_sizes` must be **[w, h]**.
- `scores = sigmoid(logits)`, then `topk(scores.flatten(1), num_top_queries=300)` over all queries×classes.
- `labels = index mod num_classes` (written as `a − a//b·b` for older TensorRT), `query = index // num_classes`, and boxes are gathered by query.
- So one query can appear several times with different labels. There is no thresholding and no NMS in the graph, and in deploy mode it returns the tuple `(labels, boxes, scores)`.
- The inference scripts pass `[w, h]`:
  - `torch_inf.py` uses `T.Resize((640,640))` (stretch) with orig size (w, h). [torch_inf.py](https://github.com/Peterande/D-FINE/blob/master/tools/inference/torch_inf.py)
  - `onnx_inf.py` letterboxes to 640, passes the 640×640 size, and undoes ratio and padding afterwards. [onnx_inf.py](https://github.com/Peterande/D-FINE/blob/master/tools/inference/onnx_inf.py)

**Deploy-mode details**
- In deploy, the weighting function W(n) is precomputed as a constant (`self.project = weighting_function(..., deploy=True)`), and LQE layers before `eval_idx` become Identity.
- Inference anchors come from `eval_spatial_size`, so the exported graph is effectively fixed to that H×W. [dfine_decoder.py](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/dfine_decoder.py)

### Inferences
- For 1024×1024 layout input with the official repo, set `eval_spatial_size: [1024, 1024]`, the `Resize` ops to [1024,1024] and `collate_fn.base_size: 1024`. Otherwise eval and export would use 640-based anchors that do not match the feature map, and AP would degrade silently or shapes would fail.
- In a browser runtime (onnxruntime-web), feed `orig_target_sizes` as int64 `[[W,H]]` of the frame the boxes should map to. Then threshold `scores` in JS and optionally dedupe the same box appearing under multiple labels.
- Because training resizes with a stretch, browser preprocessing should also stretch, or else the model should be trained with letterboxing. Issue #358 shows the mismatch hurts.

### Gaps
- The exact dtype of `labels` in the exported graph was not verified on a real export. It is presumably int64 from topk indices.
- I did not verify whether the official loader prints or skips class-head size mismatches when `-t` is used with a different `num_classes`.
- I did not find a maintained, verified HF Trainer recipe specific to D-FINE-N, including its learning-rate values.

---

## 6. Known issues: instability, small objects, fp16, export

### Takeaway
The main risks are:
- fp16 AMP in the loss: the FGL and DDF terms are computed in fp16, inflating DDF about 5× and causing occasional NaN boxes. The fix is to cast criterion inputs to fp32 or use bf16 with fp32 loss inputs.
- TensorRT 10.4 FP16 correctness: use TensorRT 10.6 or later.
- A stretch vs letterbox preprocessing mismatch between scripts.
- grid_sample: needs ONNX opset 16 or later. The "discrete" alternative costs accuracy on D-FINE.
- Small objects: weak at nano size, with only stride 16 and 32 maps (APS 22.9).

### Cited Findings

**Training instability and AMP**
- Issue #361 (open, 2026-09-14): with `--use-amp`, the criterion runs under `autocast(enabled=False)` but receives fp16 `pred_corners` and `teacher_corners`, so FGL CE and DDF KL run in fp16.
  - DDF measured 8.4 under AMP, vs 1.4 with a bf16 forward and fp32 loss inputs, vs 1.9 fully in fp32.
  - One fp16 run produced NaN `pred_boxes`, which tripped a `generalized_box_iou` assert and crashed DDP.
  - Proposed fix: `.float()` the criterion inputs. [issue #361](https://github.com/Peterande/D-FINE/issues/361)
- Related reports, from titles only: #324 "NaN when training on a custom dataset" (closed), #334 suspected gradient explosion (open), #305 "float division by zero" with a custom dataset, #331 ema_restart_decay not having the expected effect. [issue search](https://github.com/Peterande/D-FINE/issues?q=is%3Aissue+nan+OR+fp16+OR+onnx+OR+small)
- Shared configs set `clip_max_norm: 0.1`. [optimizer.yml](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/include/optimizer.yml)

**Preprocessing mismatch**
- Issue #358 (open, 2026-08-27): the PyTorch script stretches while the ONNX script letterboxes, causing an accuracy drop and class flickering on small objects. Switching the ONNX script to stretch matched the PyTorch output. [issue #358](https://github.com/Peterande/D-FINE/issues/358)
- Training uses `Resize [640,640]`, which is a stretch. [dataloader.yml](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/include/dataloader.yml)

**FP16 TensorRT**
- DEIMv2, which shares D-FINE's code lineage, says: "With TensorRT 10.4, FP16 inference may produce incorrect outputs". It recommends TensorRT 10.6 or later, or FP32 as a workaround. [DEIMv2 repo](https://github.com/Intellindust-AI-Lab/DEIMv2)
- D-FINE's published latencies were measured on TensorRT 10.4.0. [D-FINE README](https://github.com/Peterande/D-FINE)
- Related D-FINE titles: #302 "onnx results not consistent with trt results", #327 "DirectML inference produces incorrect results". [issue search](https://github.com/Peterande/D-FINE/issues?q=is%3Aissue+nan+OR+fp16+OR+onnx+OR+small)

**Deformable attention export**
- D-FINE samples with `F.grid_sample` in `src/zoo/dfine/utils.py` and exports at `opset_version=16`. [export_onnx.py](https://github.com/Peterande/D-FINE/blob/master/tools/deployment/export_onnx.py)
- ONNX defines GridSample in opsets 16, 20 and 22. In v22 the mode names are `linear`/`nearest`/`cubic` and N-D is supported. [ONNX GridSample](https://onnx.ai/onnx/operators/onnx__GridSample.html)
- RT-DETRv2 offers `cross_attn_method: discrete` to support older TensorRT (8.4) at a cost of −0.1 to −0.4 AP50. [RT-DETRv2 README](https://github.com/lyuwenyu/RT-DETR/blob/main/rtdetrv2_pytorch/README.md)
- For D-FINE, issue #341 (closed, 2026-01-06) reports that switching to discrete grid-sampling dropped mAP by 8.6 points, presumably without retraining. [issue search](https://github.com/Peterande/D-FINE/issues?q=is%3Aissue+nan+OR+fp16+OR+onnx+OR+small)
- Other export and deploy titles: #340 D-FINE-S ONNX export depthwise conv weight/bias size mismatch (closed); #338 TFLite conversion (open); #321 RK3588 deployment; #301 "Observing higher D-FINE (nano) latency against YOLOv8n" (open). [issue search](https://github.com/Peterande/D-FINE/issues?q=is%3Aissue+nan+OR+fp16+OR+onnx+OR+small)

**Duplicates and queries**
- #332 reports many overlapping boxes without NMS (open). #336 asks "Can I reduce num_queries to smaller value than 300?" (closed). [issue search](https://github.com/Peterande/D-FINE/issues?q=is%3Aissue+nan+OR+fp16+OR+onnx+OR+small)

**Small objects**
- D-FINE-N has APS 22.9 vs APL 62.1. [DEIM paper](https://arxiv.org/html/2412.04234)
- DEIMv2 states that small-object detection "remains a challenge across scales", noting that DINOv3 has "limited ability to represent fine-grained details". [DEIMv2 paper](https://arxiv.org/html/2509.20787)
- The RT-DETR repo added sliced inference for small objects (2024-10-10, PR #468). [RT-DETR repo](https://github.com/lyuwenyu/RT-DETR)

**Weights license**
- A collaborator replied on 2026-08-19 in issue #357, closed 2026-09-08. Code and `*_coco.pth` are Apache-2.0. `*_obj365.pth` and `*_obj2coco.pth` "should not be considered commercially cleared" because Objects365 is listed as "academic purposes only". [issue #357](https://github.com/Peterande/D-FINE/issues/357)
- The README now carries a matching "License note". [D-FINE README](https://github.com/Peterande/D-FINE)

**Param-count reporting**
- Issue #342 (closed) notes a discrepancy between `get_info.py` and `train.py --test-only` for D-FINE-S. [issue search](https://github.com/Peterande/D-FINE/issues?q=is%3Aissue+nan+OR+fp16+OR+onnx+OR+small)

### Inferences
- For document layout, which has many tiny elements (page numbers, footnotes, formula fragments), D-FINE-N's lack of a stride-8 level is the main accuracy risk. Raising input resolution (1024) partly compensates, at about 2.6× the encoder tokens. Training with bf16, or with fp32 loss inputs, avoids the AMP DDF issue.
- If the browser runtime (WebGPU or WASM onnxruntime-web) lacks good GridSample support, a discrete-sampling variant would need retraining or fine-tuning rather than a post-hoc switch, given the reported 8.6-point drop.

### Gaps
- I did not verify onnxruntime-web support for the GridSample op at opset 16 (WASM or WebGPU EP). That needs a separate check.
- The full text of issues #324, #334, #341 and #332 was not read, only their titles and status. Root causes and fixes for those are unverified.
- I found no primary source quantifying D-FINE fp16 ONNX (non-TensorRT) accuracy loss.
