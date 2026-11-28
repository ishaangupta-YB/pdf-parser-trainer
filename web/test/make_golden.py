"""Python reference detections for the browser golden test (author's model, one class per query, thr 0.5).
Usage: python test/make_golden.py   (needs torch, transformers, pypdfium2)"""
import json, sys
from pathlib import Path
import numpy as np, torch, pypdfium2 as pdfium
from transformers import DFineForObjectDetection
here = Path(__file__).parent
m = DFineForObjectDetection.from_pretrained("avbiswas/dfine-nano-doclaynet").eval()
img = pdfium.PdfDocument(str(here / "resnet.pdf"))[0].render(scale=2).to_pil().convert("RGB")
x = torch.from_numpy((np.asarray(img.resize((1024, 1024)), dtype=np.float32) / 255).transpose(2, 0, 1))[None]
with torch.no_grad():
    o = m(pixel_values=x)
s, l = o.logits[0].sigmoid().max(-1)
out = []
for i in torch.where(s > 0.5)[0].tolist():
    cx, cy, w, h = o.pred_boxes[0, i].tolist()
    out.append({"label": m.config.id2label[int(l[i])], "score": float(s[i]), "box": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]})
(here / "golden_resnet_p1.json").write_text(json.dumps(out, indent=1))
print(len(out), "reference detections")
