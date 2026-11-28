import json, torch
from transformers import DFineForObjectDetection, AutoConfig
from huggingface_hub import list_repo_files, HfApi
api = HfApi()
for rid in ["avbiswas/dfine-nano-doclaynet", "ustc-community/dfine-nano-coco"]:
    info = api.model_info(rid, files_metadata=True)
    print("==", rid, "lastModified", info.last_modified)
    for s in info.siblings: print("   ", s.rfilename, s.size)
cfg = AutoConfig.from_pretrained("avbiswas/dfine-nano-doclaynet")
d = cfg.to_dict()
keys = ["num_labels","id2label","d_model","encoder_hidden_dim","encoder_in_channels","feat_strides","encode_proj_layers","decoder_layers","num_queries","num_feature_levels","decoder_n_points","max_num_bins","reg_scale","hidden_expansion","encoder_ffn_dim","decoder_ffn_dim","num_denoising","backbone_config","weight_loss_vfl","weight_loss_bbox","weight_loss_giou","weight_loss_fgl","weight_loss_ddf","matcher_class_cost","matcher_bbox_cost","matcher_giou_cost","eval_idx","layer_scale","use_focal_loss"]
for k in keys:
    v = d.get(k)
    if k=="backbone_config" and v: v = {kk: v.get(kk) for kk in ["model_type","stem_channels","stage_in_channels","stage_out_channels","stage_num_blocks","out_features","hidden_sizes"]}
    print(k, "=", v)
m = DFineForObjectDetection.from_pretrained("avbiswas/dfine-nano-doclaynet").eval()
n = sum(p.numel() for p in m.parameters()); print("params", n)
bb = sum(p.numel() for n_,p in m.named_parameters() if "backbone" in n_); print("backbone params", bb)
x = torch.rand(1,3,1024,1024)
with torch.no_grad():
    o = m(pixel_values=x)
print("logits", tuple(o.logits.shape), "boxes", tuple(o.pred_boxes.shape))
