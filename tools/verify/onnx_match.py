# Usage: curl -L -o resnet.pdf https://arxiv.org/pdf/1512.03385v1 && python <this file>
import numpy as np, torch, onnxruntime as ort, pypdfium2 as pdfium
from PIL import ImageDraw
from huggingface_hub import hf_hub_download
from transformers import DFineForObjectDetection
p = hf_hub_download("avbiswas/dfine-nano-doclaynet", "onnx/layout_fp16.onnx")
pdf = pdfium.PdfDocument("resnet.pdf"); img = pdf[0].render(scale=2).to_pil().convert("RGB")
x = (np.asarray(img.resize((1024,1024)), dtype=np.float32)/255).transpose(2,0,1)[None]
lo, bo = ort.InferenceSession(p).run(None, {"pixel_values": x})
mt = DFineForObjectDetection.from_pretrained("avbiswas/dfine-nano-doclaynet").eval()
with torch.no_grad(): o = mt(pixel_values=torch.from_numpy(x))
names = mt.config.id2label
def dets(l, b, thr=0.5):
    s = 1/(1+np.exp(-l[0])); sc=s.max(-1); lb=s.argmax(-1); k=np.where(sc>thr)[0]
    return [(sc[i], int(lb[i]), b[0][i]) for i in k]
def xyxy(b): cx,cy,w,h=b; return np.array([cx-w/2,cy-h/2,cx+w/2,cy+h/2])
def iou(a,b):
    a,b=xyxy(a),xyxy(b); i=np.clip(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0,None).prod()
    return i/((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-i)
A=dets(o.logits.numpy(),o.pred_boxes.numpy()); B=dets(lo,bo)
ious=[]; cls_ok=0; sdiff=[]
for sa,la,ba in A:
    j=max(range(len(B)),key=lambda j: iou(ba,B[j][2])); ious.append(iou(ba,B[j][2])); cls_ok+= la==B[j][1]; sdiff.append(abs(sa-B[j][0]))
print(f"torch fp32 vs onnx fp16 on {len(A)} dets: min IoU {min(ious):.4f}, mean IoU {np.mean(ious):.4f}, class agree {cls_ok}/{len(A)}, max score diff {max(sdiff):.4f}")
d=ImageDraw.Draw(img); W,H=img.size
for s,l,b in A:
    x0,y0,x1,y1=xyxy(b)*[W,H,W,H]; d.rectangle([x0,y0,x1,y1],outline=(255,0,0),width=3); d.text((x0+2,y0+2),f"{names[l]} {s:.2f}",fill=(0,0,255))
img.save("resnet_p1_dets.jpg", quality=80)
