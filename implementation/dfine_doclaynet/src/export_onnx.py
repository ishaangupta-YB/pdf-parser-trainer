"""Export a fine-tuned D-FINE to ONNX (fp32 + fp16) for onnxruntime-web, and validate fidelity.

  python src/export_onnx.py --weights runs/improved_n/best --imgsz 1024 --out export/ \
      --check-images data/doclaynet/test/images --check-n 50

Choices:
  opset 17   [FROM_VIDEO] author's export. onnxruntime-web WebGPU implements GridSample only for
             opsets 16-19 (research_notes/browser_inference_stack.md), so never export >= 20.
  static 1x3xSxS input, raw logits + pred_boxes outputs, post-processing in JS [VERIFIED author graph].
  fp16 with keep_io_types=True [FROM_VIDEO]: internals fp16, IO stays float32 for JS Float32Array.
  Validation compares IoU-matched detections, NOT raw query slots: fp16 changes encoder TopK winners,
  which permutes slots [VERIFIED: raw max |dlogit| 4.4 while matched detections agree 19/19].

Pitfalls found while building this script [VERIFIED, torch 2.15 / transformers 5.24]:
  1. Legacy torch.onnx.export leaves the module in TRAINING mode afterwards. Any later forward pass then
     updates BatchNorm running stats (111 buffers changed in our test) and gives wrong outputs. We export a
     deep copy and re-assert .eval() on the reference model.
  2. onnxconverter_common.float16 produced an invalid graph (Cast output typed fp16 where fp32 expected in
     the AIFI position embedding). onnxruntime.transformers.float16 (what the author used) is tried first.
"""
from __future__ import annotations

import copy

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from PIL import Image

from common import CLASS_NAMES, pil_to_tensor_stretch


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixel_values):
        o = self.m(pixel_values=pixel_values)
        return o.logits, o.pred_boxes


def _dets(logits, boxes, thr):
    s = 1 / (1 + np.exp(-logits[0]))
    sc, lb = s.max(-1), s.argmax(-1)
    k = np.where(sc > thr)[0]
    return [(float(sc[i]), int(lb[i]), boxes[0][i]) for i in k]


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax1, bx1) - max(ax0, bx0)), max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def fidelity(model, onnx_path, images, imgsz, thr=0.5):
    import onnxruntime as ort
    model.eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    n_ref = n_match = n_cls = 0
    ious, sdiff = [], []
    for p in images:
        x = pil_to_tensor_stretch(Image.open(p), imgsz)[None]
        with torch.no_grad():
            o = model(pixel_values=x)
        lo, bo = sess.run(None, {"pixel_values": x.numpy()})
        A, B = _dets(o.logits.numpy(), o.pred_boxes.numpy(), thr), _dets(lo, bo, thr)
        n_ref += len(A)
        for sa, la, ba in A:
            if not B:
                continue
            j = max(range(len(B)), key=lambda j: _iou(ba, B[j][2]))
            iou = _iou(ba, B[j][2])
            if iou > 0.5:
                n_match += 1
                n_cls += la == B[j][1]
                ious.append(iou)
                sdiff.append(abs(sa - B[j][0]))
    return {"ref_dets": n_ref, "matched": n_match, "class_agree": n_cls,
            "mean_iou": float(np.mean(ious)) if ious else 0.0, "max_score_diff": float(max(sdiff)) if sdiff else 0.0}


def to_fp16(m):
    """fp32 -> fp16 with float32 IO. Tries the converter the author used, then onnxconverter-common."""
    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16
        return convert_float_to_float16(m, keep_io_types=True)
    except ImportError:
        from onnxconverter_common import float16
        return float16.convert_float_to_float16(m, keep_io_types=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--out", default="export")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--check-images", default="")
    ap.add_argument("--check-n", type=int, default=20)
    a = ap.parse_args()
    assert 16 <= a.opset <= 19, "ORT-web WebGPU GridSample kernel covers opset 16-19"
    from transformers import DFineForObjectDetection
    model = DFineForObjectDetection.from_pretrained(a.weights).eval()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fp32, fp16 = out / "layout_fp32.onnx", out / "layout_fp16.onnx"
    x = torch.rand(1, 3, a.imgsz, a.imgsz)
    export_copy = copy.deepcopy(model).eval()
    torch.onnx.export(Wrap(export_copy), (x,), str(fp32), input_names=["pixel_values"],
                      output_names=["logits", "pred_boxes"], opset_version=a.opset, dynamo=False)
    del export_copy
    model.eval()
    onnx.checker.check_model(str(fp32))
    m16 = to_fp16(onnx.load(str(fp32)))
    onnx.save(m16, str(fp16))
    (out / "classes.json").write_text(json.dumps(CLASS_NAMES))
    (out / "preprocess.json").write_text(json.dumps({
        "input": "pixel_values", "size": [a.imgsz, a.imgsz], "resize": "stretch (no letterbox)",
        "scale": 1 / 255, "normalize": None, "layout": "NCHW RGB float32",
        "outputs": {"logits": "[1,300,11] raw, apply sigmoid", "pred_boxes": "[1,300,4] cx,cy,w,h normalised"},
    }, indent=1))
    for p in (fp32, fp16):
        print(f"{p.name}: {p.stat().st_size / 1e6:.1f} MB")
    if a.check_images:
        imgs = sorted(Path(a.check_images).glob("*.jpg"))[: a.check_n]
        for p in (fp32, fp16):
            print(p.name, "fidelity vs torch:", fidelity(model, p, imgs, a.imgsz))


if __name__ == "__main__":
    main()
