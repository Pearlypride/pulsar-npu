// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// A picture of one block of the Lab for the investor deck (stage 17): headless Chrome opens the
// running Lab (make lab), waits for the block, and saves it as PNG down to its first table (the
// histograms), in Russian and English. Default: the ResNet-18 determinism block of the
// "Hardware: AWS F2" section. --height caps the picture (CSS pixels).
//
//   node scripts/lab_shot.mjs [--url http://127.0.0.1:8770] [--sel "#f2det .card"] [--height 2000]
//        [--out docs/img/lab_f2hw] [--theme light|dark] [--langs ru,en]
//   -> docs/img/lab_f2hw.ru.png, docs/img/lab_f2hw.en.png
import { spawn } from "node:child_process";
import { writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const base = arg("--url", "http://127.0.0.1:8770"), sel = arg("--sel", "#f2det .card");
const height = +arg("--height", "2000"), out = arg("--out", "docs/img/lab_f2hw");
const theme = arg("--theme", "light"), langs = arg("--langs", "ru,en").split(",");
const chromeBin = process.env.CHROME || "google-chrome";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const port = 9600 + Math.floor(Math.random() * 300);
const profile = join(tmpdir(), `pulsar-shot-${port}`);
const chrome = spawn(chromeBin, ["--headless=new", `--remote-debugging-port=${port}`, "--no-first-run",
  "--no-default-browser-check", `--user-data-dir=${profile}`, "about:blank"], { stdio: "ignore" });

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
for (const lang of langs) {
  await send("Page.navigate", { url: `${base}/?lang=${lang}` });
  let rect = null;
  for (let i = 0; i < 120 && !rect; i++) {          // the sections arrive over the WebSocket
    await sleep(500);
    rect = await evaluate(`(() => { const e = document.querySelector(${JSON.stringify(sel)});
      if (!e || e.getBoundingClientRect().height < 200 || !e.querySelector("svg, canvas, table")) return null;
      document.querySelector("header")?.style.setProperty("display", "none");   // the sticky bar would cover the block
      e.scrollIntoView({block: "start"}); const r = e.getBoundingClientRect();
      return {x: r.left + scrollX, y: r.top + scrollY, w: r.width, h: r.height}; })()`);
  }
  if (!rect) { console.error(`${lang}: ${sel} did not appear`); failed = true; continue; }
  const measure = () => evaluate(`(() => { const e = document.querySelector(${JSON.stringify(sel)}), r = e.getBoundingClientRect();
    const tb = e.querySelector("table"), h = tb ? tb.getBoundingClientRect().top - r.top - 6 : r.height;
    return JSON.stringify({x: r.left + scrollX, y: r.top + scrollY, w: r.width, h}); })()`);
  let prev = "";                                     // the page above keeps settling: wait for two equal measurements
  for (let i = 0; i < 40; i++) { await sleep(500); const m = await measure(); if (m === prev) break; prev = m; }
  rect = JSON.parse(prev);   // measured again: the layout settles
  const clip = { x: rect.x - 12, y: rect.y - 2, width: rect.w + 24, height: Math.min(rect.h, height) + 14, scale: 1 };
  const r = await send("Page.captureScreenshot", { format: "png", clip });   // the tall viewport holds the block
  if (!r.result?.data) { console.error(`${lang}: screenshot failed`); failed = true; continue; }
  const file = `${out}.${lang}.png`;
  writeFileSync(file, Buffer.from(r.result.data, "base64"));
  console.log(file);
}
ws.close(); chrome.kill();
try { rmSync(profile, { recursive: true, force: true }); } catch { /* ignore */ }
process.exit(failed ? 1 : 0);
