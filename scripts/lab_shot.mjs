// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// Pictures of the Lab for the investor deck (stage 17): headless Chrome opens the running Lab
// (make lab), waits for each block and saves it as PNG, in Russian and English:
//   lab_f2hw       the ResNet-18 determinism block of "Hardware: AWS F2", down to its first table
//   lab_f2det_mnist the MNIST determinism block, down to its first table
//   lab_chip3d     the 3D chip of the Chip tab while the cycle model streams MNIST through it
// --only picks some of them; --height caps a block picture (CSS pixels).
//
//   node scripts/lab_shot.mjs [--url http://127.0.0.1:8770] [--dir docs/img] [--only lab_f2hw,lab_chip3d]
//        [--height 2000] [--theme light|dark] [--langs ru,en]
//   -> docs/img/lab_f2hw.ru.png, docs/img/lab_f2hw.en.png, ...
import { spawn } from "node:child_process";
import { writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const base = arg("--url", "http://127.0.0.1:8770"), dir = arg("--dir", "docs/img");
const height = +arg("--height", "2000");
const SHOTS = [
  {name: "lab_f2hw", sel: "#f2det-b0 .card", table: true},
  {name: "lab_f2det_mnist", sel: "#f2det-b1 .card", table: true},
  // stage 20 (docs/img/llm): the language model on the F2 and PULSAR against the GPU
  {name: "lab_f2llm", sel: "#f2llm"},
  {name: "lab_gpuvs", sel: "#gpuvs .card"},
  // the stream is the cycle model (no RTL, no card): MNIST on N = 16 for a few seconds
  {name: "lab_chip3d", sel: "#c-stage", hash: "#chip", ready: "!!window.__chip && !!document.getElementById('c-3d')",
   start: "window.__chip.setMode('stream'); window.__chip.stream('kv260', 'mnist', 4000); true", settle: 7000},
];
const only = arg("--only", "") ? arg("--only").split(",") : SHOTS.map((s) => s.name);
const theme = arg("--theme", "light"), langs = arg("--langs", "ru,en").split(",");
const chromeBin = process.env.CHROME || "google-chrome";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const port = 9600 + Math.floor(Math.random() * 300);
const profile = join(tmpdir(), `pulsar-shot-${port}`);
const chrome = spawn(chromeBin, ["--headless=new", `--remote-debugging-port=${port}`, "--no-first-run",
  "--no-default-browser-check", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
  `--user-data-dir=${profile}`, "about:blank"], { stdio: "ignore" });   // WebGL without a GPU (the 3D chip)

let page;
for (let i = 0; i < 60 && !page; i++) {
  try { page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page"); } catch { /* starting */ }
  if (!page) await sleep(250);
}
if (!page) { console.error("Chrome did not start"); chrome.kill(); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => (ws.onopen = r));
let id = 0; const pending = new Map();
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } };
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const evaluate = async (expression) => (await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true })).result?.result?.value;
await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1500, height: 2400, deviceScaleFactor: 2, mobile: false });
await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: theme }] });

let failed = false;
for (const shot of SHOTS.filter((s) => only.includes(s.name))) for (const lang of langs) {
  const sel = JSON.stringify(shot.sel);
  await send("Page.navigate", { url: `${base}/?lang=${lang}${shot.hash || ""}` });
  let rect = null;
  for (let i = 0; i < 120 && !rect; i++) {          // the sections arrive over the WebSocket
    await sleep(500);
    rect = await evaluate(`(() => { const e = document.querySelector(${sel});
      if (!e || e.getBoundingClientRect().height < 200 || !e.querySelector("svg, canvas, table")) return null;
      ${shot.ready ? `if (!(${shot.ready})) return null;` : ""}
      document.querySelector("header")?.style.setProperty("display", "none");   // the sticky bar would cover the block
      e.scrollIntoView({block: "start"}); const r = e.getBoundingClientRect();
      return {x: r.left + scrollX, y: r.top + scrollY, w: r.width, h: r.height}; })()`);
  }
  if (!rect) { console.error(`${lang}: ${shot.sel} did not appear`); failed = true; continue; }
  if (shot.start) { await evaluate(shot.start); await sleep(shot.settle || 3000); }
  const measure = () => evaluate(`(() => { const e = document.querySelector(${sel}), r = e.getBoundingClientRect();
    const tb = ${shot.table ? `e.querySelector("table")` : "null"}, h = tb ? tb.getBoundingClientRect().top - r.top - 6 : r.height;
    return JSON.stringify({x: r.left + scrollX, y: r.top + scrollY, w: r.width, h}); })()`);
  let prev = "";                                     // the page above keeps settling: wait for two equal measurements
  for (let i = 0; i < 40; i++) { await sleep(500); const m = await measure(); if (m === prev) break; prev = m; }
  rect = JSON.parse(prev);   // measured again: the layout settles
  const pad = shot.table ? 12 : 0;
  const clip = { x: rect.x - pad, y: rect.y - (pad ? 2 : 0), width: rect.w + 2 * pad, height: Math.min(rect.h, height) + (pad ? 14 : 0), scale: 1 };
  const r = await send("Page.captureScreenshot", { format: "png", clip });   // the tall viewport holds the block
  if (!r.result?.data) { console.error(`${lang}: screenshot failed`); failed = true; continue; }
  const file = `${dir}/${shot.name}.${lang}.png`;
  writeFileSync(file, Buffer.from(r.result.data, "base64"));
  console.log(file);
}
ws.close(); chrome.kill();
try { rmSync(profile, { recursive: true, force: true }); } catch { /* ignore */ }
process.exit(failed ? 1 : 0);
