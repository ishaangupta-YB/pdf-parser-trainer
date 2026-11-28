"""DocLayNet dataset + document-safe augmentations + collate with multi-scale.

Augmentation policy [ASSUMPTION, rationale in REPRODUCTION_NOTES.md]:
  - NO vertical flip (swaps Page-header/Page-footer semantics).
  - NO IoU crop by default (cuts paragraphs/tables in half -> boxes that never occur at test time).
  - Horizontal flip OFF by default (text becomes mirrored; Docling Heron and hantian YOLO runs used it,
    so it is an ablation knob, not a rule).
  - White-filled zoom-out, mild photometric jitter, scan-style degradations (blur, JPEG, grayscale).
  - Final resize stretches to a square, matching how DocLayNet images were produced [VERIFIED].
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2 as T


def build_transforms(imgsz: int, train: bool, aug: dict) -> T.Compose:
    ops = []
    if train:
        if aug.get("photometric_p", 0) > 0:
            ops.append(T.RandomApply([T.ColorJitter(0.2, 0.2, 0.2, 0.02)], p=aug["photometric_p"]))
        if aug.get("zoom_out_p", 0) > 0:
            # [FROM_OFFICIAL_CODE] D-FINE uses RandomZoomOut(fill=0); documents need white fill.
            ops.append(T.RandomZoomOut(fill={tv_tensors.Image: 255, "others": 0},
                                       side_range=tuple(aug.get("zoom_out_range", [1.0, 1.4])),
                                       p=aug["zoom_out_p"]))
        if aug.get("hflip_p", 0) > 0:
            ops.append(T.RandomHorizontalFlip(p=aug["hflip_p"]))
        if aug.get("grayscale_p", 0) > 0:
            ops.append(T.RandomGrayscale(p=aug["grayscale_p"]))
        if aug.get("blur_p", 0) > 0:
            ops.append(T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.2))], p=aug["blur_p"]))
        if aug.get("jpeg_p", 0) > 0:
            ops.append(T.RandomApply([T.JPEG(quality=(30, 90))], p=aug["jpeg_p"]))
    ops += [
        T.Resize((imgsz, imgsz), antialias=True),  # stretch to square [VERIFIED matches DocLayNet]
        T.SanitizeBoundingBoxes(min_size=1),
        T.ToDtype(torch.float32, scale=True),  # /255, no mean/std [FROM_OFFICIAL_CODE]
    ]
    return T.Compose(ops)


class DocLayNetDetection(Dataset):
    """Reads <split>.json (COCO, category ids 1..11) + images/<id>.jpg."""

    def __init__(self, coco_json: str | Path, image_dir: str | Path, imgsz: int, train: bool, aug: dict | None = None):
        coco = json.loads(Path(coco_json).read_text())
        self.images = coco["images"]
        self.image_dir = Path(image_dir)
        self.by_img: dict[int, list] = {im["id"]: [] for im in self.images}
        for a in coco["annotations"]:
            self.by_img[a["image_id"]].append(a)
        self.imgsz, self.train, self.aug = imgsz, train, aug or {}
        self.tf = build_transforms(imgsz, train, self.aug)
        self.tf_noaug = build_transforms(imgsz, False, {})
        self.aug_enabled = True

    def set_aug(self, enabled: bool):
        """[FROM_OFFICIAL_CODE] D-FINE 'stop_epoch': turn heavy aug off for the final epochs."""
        self.aug_enabled = enabled

    def classes_per_image(self) -> list[set[int]]:
        return [{a["category_id"] - 1 for a in self.by_img[im["id"]]} for im in self.images]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        info = self.images[i]
        img = Image.open(self.image_dir / info["file_name"]).convert("RGB")
        anns = self.by_img[info["id"]]
        W, H = img.size
        xyxy = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns]
        boxes = tv_tensors.BoundingBoxes(torch.tensor(xyxy, dtype=torch.float32).reshape(-1, 4),
                                         format="XYXY", canvas_size=(H, W))
        labels = torch.tensor([a["category_id"] - 1 for a in anns], dtype=torch.long)
        tf = self.tf if (self.train and self.aug_enabled) else self.tf_noaug
        img_t, target = tf(tv_tensors.Image(img), {"boxes": boxes, "labels": labels})
        h, w = img_t.shape[-2:]
        b = target["boxes"]
        # HF DETR-family label format: normalised (cx, cy, w, h) + "class_labels" [FROM_OFFICIAL_CODE]
        cxcywh = torch.stack([(b[:, 0] + b[:, 2]) / 2 / w, (b[:, 1] + b[:, 3]) / 2 / h,
                              (b[:, 2] - b[:, 0]) / w, (b[:, 3] - b[:, 1]) / h], -1) if len(b) else torch.zeros(0, 4)
        return img_t.as_subclass(torch.Tensor), {
            "class_labels": target["labels"], "boxes": cxcywh.float(),
            "image_id": info["id"], "orig_size": (W, H),
        }


class Collate:
    """Stacks a batch; optionally picks a random square size per batch (multi-scale training).

    [FROM_OFFICIAL_CODE] D-FINE BatchImageCollateFunction: scales = base_size * [0.75 .. 1.25] (step 32),
    disabled after stop_epoch. Boxes are normalised so they need no change.
    """

    def __init__(self, scales: list[int] | None = None):
        self.scales = scales
        self.enabled = True

    def __call__(self, batch):
        imgs = torch.stack([b[0] for b in batch])
        targets = [b[1] for b in batch]
        if self.scales and self.enabled:
            s = random.choice(self.scales)
            if s != imgs.shape[-1]:
                imgs = F.interpolate(imgs, size=(s, s), mode="bilinear", align_corners=False)
        return imgs, targets
