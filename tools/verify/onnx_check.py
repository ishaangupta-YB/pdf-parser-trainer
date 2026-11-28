# Usage: curl -L -o resnet.pdf https://arxiv.org/pdf/1512.03385v1 && python <this file>
import time, collections, numpy as np, torch, onnx, onnxruntime as ort, pypdfium2 as pdfium
from huggingface_hub import hf_hub_download
from transformers import DFineForObjectDetection
p = hf_hub_download("avbiswas/dfine-nano-doclaynet", "onnx/layout_fp16.onnx")
c = hf_hub_download("avbiswas/dfine-nano-doclaynet", "onnx/classes.json")
print("classes.json:", open(c).read())
m = onnx.load(p)
print("opset:", [(o.domain, o.version) for o in m.opset_import])
print("inputs:", [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim], i.type.tensor_type.elem_type) for i in m.graph.input])
print("outputs:", [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim], i.type.tensor_type.elem_type) for i in m.graph.output])
ops = collections.Counter(n.op_type for n in m.graph.node); print("num nodes", sum(ops.values())); print("ops:", dict(ops.most_common()))
# render page 1 of ResNet
pdf = pdfium.PdfDocument("resnet.pdf"); pg = pdf[0]
img = pg.render(scale=2).to_pil().convert("RGB")
print("rendered", img.size)
x = (np.asarray(img.resize((1024,1024)), dtype=np.float32)/255).transpose(2,0,1)[None]
sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
t=time.time(); lo, bo = sess.run(None, {sess.get_inputs()[0].name: x}); print("onnx fp16 CPU ms", round((time.time()-t)*1000))
t=time.time(); lo, bo = sess.run(None, {sess.get_inputs()[0].name: x}); print("onnx fp16 CPU ms (2nd)", round((time.time()-t)*1000))
mt = DFineForObjectDetection.from_pretrained("avbiswas/dfine-nano-doclaynet").eval()
with torch.no_grad(): o = mt(pixel_values=torch.from_numpy(x))
names = mt.config.id2label
def dets(logits, boxes, thr=0.5):
    s = 1/(1+np.exp(-logits[0])); sc = s.max(-1); lb = s.argmax(-1); k = np.where(sc>thr)[0]
    return sorted([(round(float(sc[i]),3), names[int(lb[i])], np.round(boxes[0][i],3).tolist()) for i in k], key=lambda r: r[2][1])
a = dets(o.logits.numpy(), o.pred_boxes.numpy()); b = dets(lo, bo)
print("torch dets", len(a), "onnx dets", len(b))
print("max |box diff| over all 300:", float(np.abs(o.pred_boxes.numpy()-bo).max()), " max |logit diff|:", float(np.abs(o.logits.numpy()-lo).max()))
for r in a: print("  ", r)
# page text layer word count via pdfium
tp = pg.get_textpage(); print("pdfium chars on page:", tp.count_chars())
