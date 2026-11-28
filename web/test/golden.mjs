// Golden test: run the browser pipeline in headless Chromium and compare with Python reference detections.
// Usage: npm test   (requires models/layout_fp16.onnx and test/golden_resnet_p1.json)
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
// Use the project dependency if installed, else the sandbox-wide Playwright.
const require = createRequire(import.meta.url);
let chromium;
try { ({ chromium } = require("playwright")); } catch { ({ chromium } = require("/opt/node-tools/node_modules/playwright")); }
import { start } from "../serve.mjs";

const golden = JSON.parse(readFileSync(new URL("./golden_resnet_p1.json", import.meta.url)));
const server = await start(8765);
const browser = await chromium.launch({ args: ["--enable-unsafe-webgpu"] });
const page = await browser.newPage();
page.on("console", (m) => { if (["error", "warning"].includes(m.type())) console.log("[browser]", m.text().slice(0, 300)); });
page.on("pageerror", (e) => console.log("[pageerror]", e.message));
const EP = process.env.EP || "wasm";  // headless CI has no real GPU; EP=webgpu on a GPU machine
await page.goto(`http://localhost:8765/?ep=${EP}`);
await page.waitForFunction(() => window.ready === true, null, { timeout: 120000 });
const r = await page.evaluate(() => window.parseUrl("/test/resnet.pdf", 1));
const iou = (a, b) => {
  const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const i = iw * ih; return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i);
};
const browserDets = r.regions.filter((g) => !g.promoted);
let matched = 0, sameClass = 0;
for (const g of golden) {
  const best = browserDets.map((b) => [iou(g.box, b.box), b]).sort((a, b) => b[0] - a[0])[0];
  if (best && best[0] > 0.5) { matched++; if (best[1].label === g.label) sameClass++; }
}
console.log(`provider ${r.provider} | render ${r.timings.renderMs.toFixed(0)} ms | detect ${r.timings.inferMs.toFixed(0)} ms`);
console.log(`python ref ${golden.length} dets | browser ${browserDets.length} dets (+${r.regions.length - browserDets.length} promoted/orphan) | matched ${matched} | same class ${sameClass}`);
console.log("--- regions in reading order ---");
r.regions.forEach((g, i) => console.log(String(i + 1).padStart(2), g.label.padEnd(15), g.score.toFixed(2), g.box.map((v) => v.toFixed(3)).join(" "), g.promoted ? (g.orphan ? "orphan" : "promoted") : ""));
console.log("--- markdown ---\n" + r.markdown);
await browser.close(); server.close();
// Reading-order regression: the video's demo printed the authors out of order and dropped two of them.
const md = r.markdown, pos = (t) => md.indexOf(t);
const orderOk = ["Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun", "Microsoft Research", "## Abstract",
  "The depth of representations", "## 1. Introduction", "Figure 1.", "Driven by the significance"]
  .every((t, i, a) => pos(t) >= 0 && (i === 0 || pos(a[i - 1]) < pos(t)));
console.log(`reading order check: ${orderOk ? "ok" : "FAILED"}`);
const ok = orderOk && matched >= Math.floor(0.9 * golden.length) && sameClass >= Math.floor(0.85 * golden.length);
console.log(ok ? "GOLDEN TEST PASSED" : "GOLDEN TEST FAILED");
process.exit(ok ? 0 : 1);
