# 00a. Video transcript (as supplied, with on-screen cues)

Transcript text supplied by the user; bracketed `[screen: ...]` cues added from frame-by-frame review. See `00_video_breakdown.md` for analysis.

**[00:00]** ...exploring a more complicated vision architecture. It's a medium-difficulty project, but I think this is the most practical and useful model that we are going to train in this video.
[screen: "PROJECT 2 · MEDIUM — In-Browser PDF to Markdown — Layout detection with D-FINE"]

**[00:11]** Here we are taking any PDF and turn it into clean, structured text. PDFs are an amazing file format to read and share documents, but they are notoriously difficult to extract and parse.
[screen: ResNet paper page → markdown panel]

**[00:25]** A PDF basically just stores characters and where they sit on the page. It does not store any information about which line is the title, or where a table starts, and there's no simple programmatic way to decode them. And this is why parsing PDFs is generally considered a machine learning job.
[screen: "page 1 · content stream" BT/Tf/Td/TJ operators; "page 5 · content stream" with "table?" / "title?" boxes]

**[00:47]** For our dataset, we will use DocLayNet. It is a dataset that contains 80,000 pages labeled with these 11 classes. And we will train a computer vision model to input a page as an image and detect the layouts of the page by isolating the individual sections and label them as titles, texts, pictures, tables, lists, footers, and so on.
[screen: "DocLayNet 80,863 pages", 11-class legend]

**[01:14]** A layout detection model outputs axis-aligned bounding boxes around every region of interest and also classifies the region according to some label.
[screen: "boxes 300 × 4", "classes 300 × 11", "283 more queries · score < 0.5", "this is what we are building!"]

**[01:25]** For our purposes, we are fine-tuning an existing detection transformer called D-FINE. D-FINE belongs to a family of detection transformers called RT-DETR, which stands for Real-Time Detection Transformers.
[screen: HF card ustc-community/dfine-nano-coco]

**[01:40]** Basically, it works as follows. First, a small CNN backbone looks at the image page and then turns it into feature maps at two scales: 64 by 64 and 32 by 32. So you can imagine that these are all embeddings captured spatially for the entire image.
[screen: 1024×1024 → CNN backbone → 64×64×512, 32×32×1024]

**[02:02]** Then a transformer encoder runs self-attention on just those 32 by 32 feature vectors. That's 1,024 vectors, so running attention is relatively cheap here compared to the 64 by 64 maps. Intuitively, you can imagine that this self-attention module lets every embedding look at other embeddings in the map, which indirectly means that every part of the PDF's page will now be able to look at every other part of that same page.
[screen: "1 cell = 1 embedding", "1,024 tokens", self-attention arcs]

**[02:34]** Then a CNN mixes these two scales together. By combining these two scales, we are essentially processing the image at a multi-resolution scale, combining fine-grained, low-level features with coarser, global-level features at the same time.
[screen: "CNN mixes scales" → 64×64×128 fine-grained, 32×32×128 coarse, global]

**[02:51]** For example, the 64 by 64 map could pick out small things like the footnotes and page numbers, whereas the 32 by 32 map is better for detecting bigger regions like tables.
[screen: page number / page footer on 64×64 grid; table on 32×32 grid]

**[03:04]** From this generalized representation, we will now see how detection transformers can generate bounding boxes, which is what we want for this layout detection model. This part is a bit tricky to understand, so if you are learning detection transformers for the first time, you may need to pay a little more extra attention, but you can always rewind if needed.
[screen: "boxes + classes ?"]

**[03:25]** See, detection models have a fixed number of slots, which are also called queries. The number of queries is a hyperparameter, and in D-FINE it is set to 300. This number just needs to be bigger than the maximum number of regions you could possibly ever hope to find in a page. Most pages that we are going to test on will contain about 15 or 16 different regions at best, so 300 is actually more than enough for our purposes.
[screen: "300 queries, num_queries = 300", "17 regions"]

**[03:57]** Each of these queries basically act as a little search bot whose job is to find one region of interest on the page, and after they finish the search, every query reports two things: a box, and what kind of region is inside it. So, and if a query doesn't find anything useful, it just reports a low score, and we can just throw it away.
[screen: q9 → "cx 0.502 cy 0.592 w 0.852 h 0.184 Table 0.96"; q19 Section-header 0.04, q13 Picture 0.03 struck out]

**[04:22]** To find these regions, the queries go through a three-layer decoder, where each layer has two kinds of attention: a self-attention between the queries, and cross-attention from the queries to the image features that we derived from our CNN block.
[screen: "decoder × 3 layers", 4,096 tokens + 1,024 tokens cross-attention]

**[04:39]** When studying about these kinds of attention schemes, always remember that attention is a process that basically lets you exchange or transfer information across different sections in your data. You always need to ask yourself these two questions: where is the information exchange happening, and who is supplying information to whom? If you think from this lens, you'll be able to understand what that self-attention layer does and what that cross-attention layer does.

**[05:10]** You can imagine that the self-attention is allowing the network to transfer information between the queries. The queries are talking to each other, so they know what the other queries are going after. Intuitively, this is how two queries can avoid fighting over the same paragraph, because if one query has already locked into it, the other can move on to something else.
[screen: q1 "Text 0.97" vs q229 "0.06"]

**[05:36]** And the cross-attention is actually where the searching happens. Here, the queries are the one asking the questions, and the image features are the one supplying them answers. So each query is trying to hunt for specific kind of patterns in the image and contextualizes itself about those image features, which are then later processed to eventually generate those bounding boxes and the class labels that we talked about a bit earlier.
[screen: q9 → "box", "Table class"]

**[06:04]** During training, we run the image through our model and get those 300 guesses. Then we match each ground-truth query to the closest predicted bounding box and train just that specific query to improve its guess. Each query can only be used for one ground-truth label, and the remaining queries, after all the ground-truth pairs have been matched, are incentivized to output low confidence scores. This type of a matching scheme is also known as Hungarian matching.
[screen: GT ↔ queries bipartite lines, "one query each", "no object", "Hungarian matching"]

**[06:38]** Once the pairs are decided, the loss basically has two parts: a classification loss that teaches each matched query to predict the correct class, and a box loss, which pushes each matched box to overlap the ground-truth box as tightly as possible. There are a lot of other tricks that RT-DETR models also use to improve edge detection and performance. I'll leave some links for you in the description so that you can read about them.
[screen: loss.py, `loss = cls_loss + 5 * l1_loss + 2 * giou_loss.mean()`]

**[07:05]** The first training run I did on the D-FINE model used about 10,000 pages from the DocLayNet dataset. I did this on our MacBook for about 4 hours, and we measured the mAP50-95, or the mean average precision, for our model.
[screen: `train_dfine.py --epochs 12 --batch 16 --imgsz 1024 --workers 0`; "9635 train entries, 602 steps/epoch, 3.73M params"]

**[07:18]** Basically, getting a high score here means that the model is able to find the right regions and also draw really tight bounding boxes around them.
[screen: IoU thresholds .50 … .95; Table IoU 0.96 → 10/10; List-item IoU 0.82 → 7/10]

**[07:31]** In general, the baseline number for this task is around 0.74, which is what a publicly released YOLO model trained on DocLayNet scores on the test set. Now, our D-FINE model is two and a half times smaller than the YOLO model whose baseline we are comparing against, but let's see how much we can push that number.
[screen: spreadsheet public YOLO (DocLayNet) 0.74 / 9.8M; D-FINE nano ? / 3.7M]

**[07:53]** So, our little model is doing pretty well, but it may be useful to see where exactly we are lacking when it compares to public benchmarks. So let's actually prompt our Voxel51 agent, asking it to show examples where we are performing much worse than Docling's released benchmarks. So right now we are lagging behind in a bunch of these categories, and I can see through the examples that the agent has picked out for me.
[screen: FiftyOne app + agent; per-class GT/Baseline/Ours count table]

**[08:21]** Clearly, our current model is not able to accurately detect certain kinds of tables. It also performs very poorly on section headers and titles. There's definitely a lot of room still for improvement. It may be time to go back to the drawing board and work on improving our dataset further, like oversampling the hard cases or straight up using a larger dataset.

**[08:45]** So, the plan for version 2 is pretty simple. We're going to add more data, and we're going to oversample on the hard cases. For the first part, we straight up go from that small 10,000-page subset to the full DocLayNet training set that contains about 80,000 pages.

**[09:03]** Secondly, we also oversampled on the rare and weak classes that we were performing poorly on, like footnotes, formulas, titles, tables, and we repeated them three times in the training list so that the model can see those cases more often in every epoch.
[screen: RARE = {"Footnote","Formula","Title","Table"}; "every epoch: 88,463 pages"]

**[09:20]** I also rented an A100 GPU for this training run for about 3 hours. Our validation mAP kept climbing the whole time, and we ended up around 0.7. That's still below the .74 baseline, but it's still fine because our model is still two and a half times smaller with just 3.7 million parameters, compared to their 9.4 million.
[screen: datacrunch 1× A100 40GB billing; "final experiment: 12 epochs · 3.2 h"; val curve → 0.70]

**[09:44]** For fun, I also fine-tuned a YOLOv11n, and it actually beat the baseline at around .76 mAP compared to their .74, with just 2.6 million parameters. Both models are uploaded on Hugging Face, and you can find more about them in the description below, including a link to a separate video I made last year that covers how YOLO architectures work.
[screen: avbiswas/dfine-nano-doclaynet, avbiswas/yolo11n-doclaynet model cards + usage code]

**[10:09]** So let's see this new model's results inside Voxel51 again and compare it with our previous model's performance. We can clearly see that many of the issues have now disappeared in this new training run. The accuracy scores that we obtained earlier has indeed translated to actually nice-looking bounding boxes. We are able to match the quality of the baseline as well.

**[10:33]** Tables and titles are also being detected correctly as you can see from these examples. You can even see that it picks out lists properly as well, marking each item as a list-item class. It can pick out section headers, pictures, and its accuracy on tables have also improved significantly. It does not blindly miss sections of the PDF like our first model, so the longer training and the better dataset actually helped, and it's quite evident based on these examples.
[screen: "Same pages, old vs new layout model", v1 vs v2: mAP50-95 43→59, Title AP 10→76, errors/page 11.3→7.9]

**[11:04]** Now, to run this model in a browser, we will first export the trained D-FINE model into ONNX, which is a format that lets us run models anywhere, including browsers. We will store our model in half precision, so the model ends up being just 8 megabytes only. This is quite insane, and it downloads super fast. And then you can use the ONNX Runtime Web library to run this model right on the user's own GPU through WebGPU.
[screen: torch.onnx.export opset 17; convert_float_to_float16 keep_io_types=True; 16.1 MB → 8.2 MB]

**[11:35]** A simple prompt to Claude will set everything up in about 5 minutes. And finally, to convert the boxes into texts, you can just use a PDF reading library like PDF.js to take care of the conversion. We repeat this conversion for all the boxes and then arrange them in the reading order to generate or assemble our final Markdown.
[screen: onnxruntime-web@1.31.1 ort.webgpu.min.mjs; "PDF layout parser" demo; "pdf.js text layer: 664 words"; numbered reading order]

**[11:58]** Now, there are some cases where this type of naive conversion does not work. For example, tables are stored in PDFs in a very weird format, and their text version is not super structured. And of course, if the PDF is actually based on screenshots, the whole text extraction idea flops anyway, because no text information is actually saved within the PDF. So modern parsing methods actually use a separate vision model or an OCR model for converting those extracted crops into texts.
[screen: garbled table text; "no text layer on this page: scanned PDFs need OCR"; "0 words in the text layer"]

**[12:31]** An example of a small local LM that is already good at this task is Docling's Granite 258 million model, which is specifically trained on converting PDF crops to text.
[screen: ibm-granite/granite-docling-258M card]

**[12:43]** So I also ran the Granite model locally on top of our trained D-FINE model, and here are some nice results that came out of it. (silent demonstration until 13:03)
[screen: demo_granite.py; "D-FINE found 18 regions in 387 ms"; "granite-docling-258M reads each crop (mps, bf16, local)"; prompt "Convert table to OTSL."; OTSL output → markdown table; end card "PROJECT 3 · HARD"]
