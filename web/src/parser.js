// In-browser PDF -> Markdown: D-FINE layout detector (onnxruntime-web) + PDF.js text layer.
// Starter implementation for Phases 6-7 of docs/03_implementation_plan.md.
//
// Differences from the video's demo (each fixes a failure we observed, docs/01_verified_model_facts.md):
//   1. Coverage fallback: text not covered by a kept box is never dropped. We first promote a
//      low-score query that covers it, else emit it as an orphan Text region.
//   2. Reading order by recursive XY-cut (largest gap first) instead of a plain sort.
//   3. Preprocessing documented and identical to training: stretch to SxS, RGB /255, NCHW, no mean/std.
import * as pdfjsLib from "pdfjs-dist/build/pdf.mjs";
import * as ort from "onnxruntime-web";

export const CLASSES = ["Caption", "Footnote", "Formula", "List-item", "Page-footer", "Page-header",
  "Picture", "Section-header", "Table", "Text", "Title"];

pdfjsLib.GlobalWorkerOptions.workerSrc = "/node_modules/pdfjs-dist/build/pdf.worker.mjs";
ort.env.wasm.wasmPaths = "/node_modules/onnxruntime-web/dist/";

export async function loadDetector(url, { preferWebGPU = true } = {}) {
  const providers = preferWebGPU && "gpu" in navigator ? ["webgpu", "wasm"] : ["wasm"];
  const t0 = performance.now();
  const session = await ort.InferenceSession.create(url, { executionProviders: providers });
  return { session, providers, loadMs: performance.now() - t0, size: 1024 };
}

export async function openPdf(data) {
  return pdfjsLib.getDocument({ data }).promise;
}

// Render a page at `scale` (PDF points -> CSS px). Returns the canvas and viewport.
export async function renderPage(page, scale = 2) {
  const viewport = page.getViewport({ scale });
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(viewport.width);
  canvas.height = Math.round(viewport.height);
  await page.render({ canvas, viewport }).promise; // pdfjs-dist v6 signature
  return { canvas, viewport };
}

// Stretch to SxS (DocLayNet images are stretched squares, not letterboxed) -> Float32 NCHW /255.
export function toTensor(canvas, S) {
  const c = document.createElement("canvas");
  c.width = S; c.height = S;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(canvas, 0, 0, S, S);
  const { data } = ctx.getImageData(0, 0, S, S);
  const out = new Float32Array(3 * S * S), plane = S * S;
  for (let i = 0; i < plane; i++) {
    out[i] = data[4 * i] / 255;
    out[plane + i] = data[4 * i + 1] / 255;
    out[2 * plane + i] = data[4 * i + 2] / 255;
  }
  return new ort.Tensor("float32", out, [1, 3, S, S]);
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

// Raw outputs -> all 300 queries as {score, label, box:[x0,y0,x1,y1] normalised 0..1}.
// One class per query (like the author's demo); sorting by score.
export async function detect(det, canvas) {
  const t0 = performance.now();
  const feeds = { [det.session.inputNames[0]]: toTensor(canvas, det.size) };
  const out = await det.session.run(feeds);
  const logits = out[det.session.outputNames[0]].data, boxes = out[det.session.outputNames[1]].data;
  const C = CLASSES.length, Q = logits.length / C, queries = [];
  for (let q = 0; q < Q; q++) {
    let best = -Infinity, lab = 0;
    for (let c = 0; c < C; c++) if (logits[q * C + c] > best) { best = logits[q * C + c]; lab = c; }
    const [cx, cy, w, h] = [boxes[4 * q], boxes[4 * q + 1], boxes[4 * q + 2], boxes[4 * q + 3]];
    queries.push({ score: sigmoid(best), label: lab, box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] });
  }
  queries.sort((a, b) => b.score - a.score);
  return { queries, inferMs: performance.now() - t0 };
}

// PDF.js text items -> boxes in normalised page coords (0..1, y down).
export async function extractText(page, viewport) {
  const tc = await page.getTextContent();
  const items = [];
  for (const it of tc.items) {
    if (!it.str || !it.str.trim()) continue;
    const m = pdfjsLib.Util.transform(viewport.transform, it.transform);
    // Rotation-aware box: run direction u = (m0, m1) normalised, "up" vector v = (m2, m3)
    // (points up on screen because the viewport flips y). Corners: p0, p0+u*w, p0+v, p0+u*w+v.
    const fontH = Math.hypot(m[2], m[3]);
    const w = it.width * viewport.scale;
    const n = Math.hypot(m[0], m[1]) || 1;
    const ux = (m[0] / n) * w, uy = (m[1] / n) * w;
    const xs = [m[4], m[4] + ux, m[4] + m[2], m[4] + ux + m[2]];
    const ys = [m[5], m[5] + uy, m[5] + m[3], m[5] + uy + m[3]];
    items.push({
      str: it.str, hasEOL: it.hasEOL, rotated: Math.abs(m[1]) > 1e-3 * n,
      box: [Math.min(...xs) / viewport.width, Math.min(...ys) / viewport.height,
            Math.max(...xs) / viewport.width, Math.max(...ys) / viewport.height],
      h: fontH / viewport.height,
    });
  }
  return items;
}

const area = (b) => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
const inter = (a, b) => area([Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.min(a[2], b[2]), Math.min(a[3], b[3])]);
const iou = (a, b) => { const i = inter(a, b); return i / (area(a) + area(b) - i + 1e-9); };

// Keep queries above per-class thresholds, de-duplicate, then make sure every text item is covered.
export function selectRegions(queries, items, { thresholds = {}, defaultThr = 0.5, promoteMin = 0.15 } = {}) {
  const kept = [];
  for (const q of queries) {
    const thr = thresholds[CLASSES[q.label]] ?? defaultThr;
    if (q.score < thr) continue;
    if (kept.some((k) => iou(k.box, q.box) > 0.8)) continue; // rare with one-to-one matching, but cheap
    kept.push({ ...q, promoted: false });
  }
  // Coverage fallback (fixes the dropped ResNet author line, best query 0.44 < 0.50).
  const covered = (it) => kept.some((k) => inter(k.box, it.box) > 0.5 * area(it.box));
  const orphans = [];
  for (const it of items) {
    if (covered(it)) continue;
    const cand = queries.find((q) => q.score >= promoteMin && inter(q.box, it.box) > 0.5 * area(it.box)
      && !kept.some((k) => iou(k.box, q.box) > 0.5));
    if (cand) kept.push({ ...cand, promoted: true });
    else orphans.push(it);
  }
  const center = (b) => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];
  for (const it of orphans) {
    if (covered(it)) continue;
    // attach to a kept region whose box, grown by a small margin, contains the item's centre
    const [cx, cy] = center(it.box), mg = 0.01;
    if (kept.some((k) => cx > k.box[0] - mg && cx < k.box[2] + mg && cy > k.box[1] - mg && cy < k.box[3] + mg)) continue;
    kept.push({ score: 0, label: CLASSES.indexOf("Text"), box: [...it.box], promoted: true, orphan: true });
  }
  return kept;
}

// Assign each text item to the region with the largest overlap.
export function assignText(regions, items) {
  regions.forEach((r) => (r.items = []));
  for (const it of items) {
    let best = null, bestI = 0;
    for (const r of regions) { const i = inter(r.box, it.box); if (i > bestI) { bestI = i; best = r; } }
    if (!best) { // no overlap (e.g. tiny page-number box): nearest region by centre distance
      const c = [(it.box[0] + it.box[2]) / 2, (it.box[1] + it.box[3]) / 2];
      let bd = Infinity;
      for (const r of regions) {
        const d = Math.hypot((r.box[0] + r.box[2]) / 2 - c[0], (r.box[1] + r.box[3]) / 2 - c[1]);
        if (d < bd) { bd = d; best = r; }
      }
    }
    if (best) best.items.push(it);
  }
  return regions;
}

// Reading order: page headers first, page footers last, body by recursive XY-cut that prefers
// vertical (column) cuts. A largest-gap-first XY-cut interleaves two-column pages whenever paragraph
// gaps line up across columns; we observed that on the ResNet page.
const byYX = (a, b) => a.box[1] - b.box[1] || a.box[0] - b.box[0];
function largestGap(regions, axis) {
  const iv = regions.map((r) => [r.box[axis], r.box[axis + 2]]).sort((a, b) => a[0] - b[0]);
  let end = iv[0][1], best = { size: 0, at: null };
  for (let i = 1; i < iv.length; i++) {
    if (iv[i][0] - end > best.size) best = { size: iv[i][0] - end, at: (iv[i][0] + end) / 2 };
    end = Math.max(end, iv[i][1]);
  }
  return best;
}
function split(regions, axis, at) {
  const mid = (r) => (r.box[axis] + r.box[axis + 2]) / 2;
  return [regions.filter((r) => mid(r) < at), regions.filter((r) => mid(r) >= at)];
}
export function xyCut(regions, { minGapX = 0.01, minGapY = 0.003 } = {}) {
  if (regions.length <= 1) return regions;
  const gx = largestGap(regions, 0);
  if (gx.size >= minGapX) {
    const [l, r] = split(regions, 0, gx.at);
    // Only treat it as a column split if both sides are column-like (each spans >= 50% of the group's
    // height). Otherwise a short item to the right (an author name) would be read after everything else.
    const ext = (rs) => Math.max(...rs.map((q) => q.box[3])) - Math.min(...rs.map((q) => q.box[1]));
    if (l.length && r.length && Math.min(ext(l), ext(r)) >= 0.5 * ext(regions)) {
      return [...xyCut(l, { minGapX, minGapY }), ...xyCut(r, { minGapX, minGapY })];
    }
  }
  const gy = largestGap(regions, 1);
  if (gy.size >= minGapY) {
    const [t, b] = split(regions, 1, gy.at);
    if (t.length && b.length) return [...xyCut(t, { minGapX, minGapY }), ...xyCut(b, { minGapX, minGapY })];
  }
  return [...regions].sort(byYX);
}
export function readingOrder(regions) {
  const hdr = regions.filter((r) => CLASSES[r.label] === "Page-header").sort(byYX);
  const ftr = regions.filter((r) => CLASSES[r.label] === "Page-footer").sort(byYX);
  const body = regions.filter((r) => !["Page-header", "Page-footer"].includes(CLASSES[r.label]));
  return [...hdr, ...xyCut(body), ...ftr];
}

function regionText(r) {
  const its = [...r.items].sort((a, b) => a.box[3] - b.box[3]);
  const lines = [];
  for (const it of its) {
    const line = lines.find((l) => Math.abs(l.y - it.box[3]) < 0.5 * Math.max(it.h, l.h));
    if (line) line.items.push(it); else lines.push({ y: it.box[3], h: it.h, items: [it] });
  }
  lines.sort((a, b) => a.y - b.y);
  let text = "";
  for (const l of lines) {
    const s = l.items.sort((a, b) => a.box[0] - b.box[0]).map((i) => i.str).join(" ").replace(/\s+/g, " ").trim();
    if (!s) continue;
    if (text.endsWith("-") && /^[a-z]/.test(s)) text = text.slice(0, -1) + s; // de-hyphenate
    else text += (text ? " " : "") + s;
  }
  return text;
}

export function toMarkdown(ordered, { dropHeadersFooters = true } = {}) {
  const md = [], notes = [];
  for (const r of ordered) {
    const cls = CLASSES[r.label], t = regionText(r);
    if (cls === "Picture") { md.push(`![figure](#)${t ? ` <!-- ${t} -->` : ""}`); continue; }
    if (!t) continue;
    if (dropHeadersFooters && (cls === "Page-header" || cls === "Page-footer")) continue;
    if (cls === "Title") md.push(`# ${t}`);
    else if (cls === "Section-header") md.push(`## ${t}`);
    else if (cls === "List-item") md.push(`- ${t.replace(/^[•\-–·*]\s*/, "")}`);
    else if (cls === "Caption") md.push(`*${t}*`);
    else if (cls === "Formula") md.push(`$$\n${t}\n$$`);
    else if (cls === "Footnote") notes.push(t);
    else if (cls === "Table") md.push(`<!-- table: structure not recovered (Phase 8) -->\n${t}`);
    else md.push(t);
  }
  if (notes.length) md.push("---", ...notes.map((n) => `> ${n}`));
  return md.join("\n\n");
}

export async function parsePage(det, pdf, pageNo, opts = {}) {
  const page = await pdf.getPage(pageNo);
  const t0 = performance.now();
  const { canvas, viewport } = await renderPage(page, opts.scale ?? 2);
  const tRender = performance.now() - t0;
  const { queries, inferMs } = await detect(det, canvas);
  const items = await extractText(page, viewport);
  const regions = assignText(selectRegions(queries, items, opts), items);
  const ordered = readingOrder(regions);
  return {
    markdown: toMarkdown(ordered, opts), regions: ordered, nItems: items.length, scanned: items.length === 0,
    timings: { renderMs: tRender, inferMs, totalMs: performance.now() - t0 }, canvas,
  };
}
