// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// The PULSAR presentation as PDF, one 16:9 page per slide, in Russian and English:
// headless Chrome (SwiftShader WebGL for the 3D snapshots) prints the Lab's print view
// (?present=print) through the DevTools protocol. The Lab must be running (make lab).
//
//   node scripts/lab_pdf.mjs [--url http://127.0.0.1:8770] [--out build] [--theme light|dark] [--langs ru,en]
//        [--deck investor]
//   -> build/pulsar_presentation_ru.pdf, build/pulsar_presentation_en.pdf
//      (--deck investor: the investor deck, build/pulsar_investor_ru.pdf, build/pulsar_investor_en.pdf)
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const base = arg("--url", "http://127.0.0.1:8770"), out = arg("--out", "build");
const theme = arg("--theme", "light"), langs = arg("--langs", "ru,en").split(",");
const deck = arg("--deck", ""), deckQ = deck ? `&deck=${deck}` : "", stem = deck ? `pulsar_${deck}` : "pulsar_presentation";
const chromeBin = process.env.CHROME || "google-chrome";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const port = 9600 + Math.floor(Math.random() * 300);
const profile = join(tmpdir(), `pulsar-pdf-${port}`);
const chrome = spawn(chromeBin, ["--headless=new", `--remote-debugging-port=${port}`, "--use-angle=swiftshader",
  "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--no-first-run", "--no-default-browser-check",
  `--user-data-dir=${profile}`, "about:blank"], { stdio: "ignore" });

let page;
for (let i = 0; i < 60 && !page; i++) {
  try { page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page"); } catch { /* starting */ }
  if (!page) await sleep(250);
}
if (!page) { console.error("Chrome did not start"); chrome.kill(); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => (ws.onopen = r));
let id = 0; const pending = new Map(); const errors = [];
ws.onmessage = (m) => {
  const d = JSON.parse(m.data);
  if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); }
  if (d.method === "Runtime.exceptionThrown") errors.push(d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text);
};
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
await send("Runtime.enable"); await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 900, deviceScaleFactor: 1, mobile: false });
await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: theme }] });
mkdirSync(out, { recursive: true });

let failed = false;
for (const lang of langs) {
  await send("Page.navigate", { url: `${base}/?present=print&auto=1&lang=${lang}${deckQ}` });
  let ready = false;
  for (let i = 0; i < 240 && !ready; i++) {        // up to 2 min: 3D snapshots, silicon tile
    await sleep(500);
    const r = await send("Runtime.evaluate", { expression: "!!window.__printReady", returnByValue: true });
    ready = r.result?.result?.value === true;
  }
  if (!ready) { console.error(`${lang}: the print view did not get ready`); failed = true; continue; }
  const pdf = await send("Page.printToPDF", { printBackground: true, preferCSSPageSize: true,
    paperWidth: 1600 / 96, paperHeight: 900 / 96, marginTop: 0, marginBottom: 0, marginLeft: 0, marginRight: 0 });
  if (!pdf.result?.data) { console.error(`${lang}: printToPDF failed`, pdf.error || ""); failed = true; continue; }
  const file = join(out, `${stem}_${lang}.pdf`);
  writeFileSync(file, Buffer.from(pdf.result.data, "base64"));
  console.log(`${file}`);
}
if (errors.length) { console.error("page errors:\n" + errors.join("\n")); failed = true; }
ws.close(); chrome.kill();
try { rmSync(profile, { recursive: true, force: true }); } catch { /* ignore */ }
process.exit(failed ? 1 : 0);
