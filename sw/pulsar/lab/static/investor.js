// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// The investor deck (stage 17): 13 slides, RU / EN, on the presentation runtime of
// /static/present.js (?present=manual&deck=investor, ?present=print&deck=investor,
// scripts/lab_pdf.mjs --deck investor). Every slide stands on a picture; the words on it are
// short and the rest is in the speaker notes ("present.notes.inv_*", with the source file of
// every figure). The figures are in /static/i18n/investor.js; sw/tests/test_lab_investor.py
// checks them against benchmarks/results and docs/evidence, and the terminal lines below
// against the raw s3 session log.
//
// Pictures: the two ResNet-18 histograms are drawn here from the Lab state (S.f2det, binned by
// sw/pulsar/lab/collect.py from benchmarks/results/f2_det16.json); the AWS console screenshots
// are docs/img/aws/*.png (scripts/aws_shots.py); the Lab pictures docs/img/lab_*.png
// (scripts/lab_shot.mjs).

import {kindTag} from "/static/project.js";

const {t, getLang} = window.PULSAR_I18N;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const rv = (i) => `class="rv" style="--d:${(0.12 * i).toFixed(2)}s"`;
const T = (k, p) => esc(t(`present.${k}`, p)).replace(/(\d) (?=\d{3}(?!\d))/g, "$1 ");   // RU 10 016 402 never wraps
const lang = () => (getLang() === "en" ? "en" : "ru");
const S = () => (window.__labState?.() || {});
const meas = () => `<span class="iv-meas">${kindTag("f2")}</span>`;      // once per slide, small

export const PDF_TITLE = "present.inv.pdf_title";

// docs/img pictures the slides use; a missing one becomes a framed placeholder
const SHOTS = {
  afi: "/docs/img/aws/afi.png", cloudtrail: "/docs/img/aws/cloudtrail_s3.png",
  billing: "/docs/img/aws/billing_dec.png", quota: "/docs/img/aws/f2_quota.png",
  hist: () => `/docs/img/lab_f2hw.${lang()}.png`, mnist: () => `/docs/img/lab_f2det_mnist.${lang()}.png`,
  chip: () => `/docs/img/lab_chip3d.${lang()}.png`,
};
const src = (k) => (typeof SHOTS[k] === "function" ? SHOTS[k]() : SHOTS[k]);
const have = {};
export async function prepare() {
  await Promise.all(Object.keys(SHOTS).map(async (k) => {
    const u = src(k);
    try { have[u] = (await fetch(u, {cache: "no-store"})).ok; } catch (e) { have[u] = false; }
  }));
}
function shot(k, cap, cls = "") {
  const u = src(k);
  return have[u] === false
    ? `<figure class="iv-shot iv-ph ${cls}"><div><b>${esc(cap)}</b><code>${esc(u.replace(/^\//, ""))}</code></div></figure>`
    : `<figure class="iv-shot ${cls}"><img src="${u}" alt="${esc(cap)}"><figcaption>${esc(cap)}</figcaption></figure>`;
}

// ---------------------------------------------------------------- the two ResNet-18 histograms
// From the Lab state: the s3 block of S.f2det ("others"), each series binned from its own
// fastest run (50 cycles a bar). The on-chip side counts every on-chip ResNet-18 series of s3.
function wowData() {
  const d = (S().f2det?.others || []).find((x) => x.hist && /resnet/i.test(x.net || ""));
  if (!d) return null;
  const sram = d.rows.filter((r) => r.memory === "sram" && r.net === "resnet18");
  return {h: d.hist, sramRuns: sram.reduce((a, r) => a + r.runs, 0),
          one: sram.every((r) => r.min === r.max && r.min === d.hist.sram_cycles && r.exact)};
}
function histSvg(kind, h) {
  const W = 640, H = 370, x0 = 10, y0 = 18, w = W - 20, base = H - 56;
  const n = (h.hi - h.lo) / h.step, bw = w / n, us = (c) => (c * 4 / 1000).toFixed(0);
  const ticks = [0, 1000, 2000, 3000, 4000].filter((c) => c <= h.hi);
  const axis = `<line x1="${x0}" y1="${base}" x2="${x0 + w}" y2="${base}" class="hx"/>` + ticks.map((c) => {
    const x = x0 + (c - h.lo) / (h.hi - h.lo) * w;
    return `<line x1="${x}" y1="${base}" x2="${x}" y2="${base + 8}" class="hx"/><text x="${x}" y="${base + 34}" class="ht" text-anchor="${c ? "middle" : "start"}">${us(c)}</text>`;
  }).join("");
  if (kind === "sram") {
    return `<svg viewBox="0 0 ${W} ${H}" class="iv-hist">${axis}
      <rect x="${x0}" y="${y0}" width="9" height="${base - y0}" rx="3" class="hs"/></svg>`;
  }
  const v = h.ddr, top = Math.max(...v);
  const bars = v.map((c, i) => c ? `<rect x="${(x0 + i * bw + 1).toFixed(1)}" y="${(base - (base - y0) * c / top).toFixed(1)}"
    width="${Math.max(bw - 2, 1).toFixed(1)}" height="${((base - y0) * c / top).toFixed(1)}" rx="2" class="hd" style="--i:${i}"/>` : "").join("");
  return `<svg viewBox="0 0 ${W} ${H}" class="iv-hist">${bars}${axis}</svg>`;
}

// ---------------------------------------------------------------- the problem: one late frame
// A sketch, no measured numbers: ten frames, the decision time of each, one over the deadline.
function problemSvg() {
  const hs = [0.52, 0.5, 0.55, 0.51, 0.53, 0.5, 0.97, 0.52, 0.54, 0.51], W = 760, H = 400, base = 330, dl = 0.75;
  const bar = (v, i) => {
    const x = 70 + i * 66, y = base - v * 280, late = v > dl;
    return `<rect x="${x}" y="${y}" width="40" height="${base - y}" rx="6" class="${late ? "pl" : "pb"}"/>`;
  };
  const yd = base - dl * 280;
  return `<svg viewBox="0 0 ${W} ${H}" class="iv-prob">
    ${hs.map(bar).join("")}
    <line x1="50" y1="${base}" x2="${W - 30}" y2="${base}" class="px"/>
    <line x1="50" y1="${yd}" x2="${W - 30}" y2="${yd}" class="pd"/>
    <text x="${W - 30}" y="${yd - 14}" class="pdt" text-anchor="end">${T("inv_problem.deadline")}</text>
    <text x="${70 + 6 * 66 + 20}" y="${base - 0.97 * 280 - 16}" class="plt" text-anchor="middle">${T("inv_problem.late")}</text>
    <text x="50" y="${base + 42}" class="pxt">${T("inv_problem.frames")}</text>
  </svg>`;
}

// ---------------------------------------------------------------- the stack, left to right
const ICON = {
  net: `<circle cx="7" cy="8" r="2.4"/><circle cx="7" cy="16" r="2.4"/><circle cx="17" cy="12" r="2.4"/><path d="M9.2 8.8 14.8 11.2M9.2 15.2l5.6-2.4"/>`,
  comp: `<path d="M8 7 3 12l5 5M16 7l5 5-5 5M13.5 5l-3 14"/>`,
  wcet: `<circle cx="12" cy="13" r="7.5"/><path d="M12 9v4l2.5 2.5M9.5 3h5"/>`,
  sram: `<rect x="4" y="4" width="16" height="16" rx="2.5"/><path d="M4 9.3h16M4 14.6h16M9.3 4v16M14.6 4v16"/>`,
  dec: `<path d="M4 12h5M15 12h5M9 7.5h6v9H9z"/><path d="m18 9.5 2 2.5-2 2.5"/>`,
  arr: `<rect x="4" y="4" width="6.5" height="6.5" rx="1.5"/><rect x="13.5" y="4" width="6.5" height="6.5" rx="1.5"/><rect x="4" y="13.5" width="6.5" height="6.5" rx="1.5"/><rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1.5"/>`,
  ddr: `<rect x="3" y="7" width="18" height="10" rx="2"/><path d="M6 17v3M10 17v3M14 17v3M18 17v3M7 10.5h3M14 10.5h3"/>`,
};
function stackSvg() {
  const W = 1380, H = 520, bw = 186, bh = 150, y = 112;
  const box = (k, x, cls) => `<g class="st-b ${cls}" style="--d:${(0.25 + x / 2400).toFixed(2)}s">
    <rect x="${x}" y="${y}" width="${bw}" height="${bh}" rx="18"/>
    <svg x="${x + 20}" y="${y + 20}" width="40" height="40" viewBox="0 0 24 24" class="st-i">${ICON[k]}</svg>
    <text x="${x + 20}" y="${y + 92}" class="st-n">${T(`inv_stack.${k}.t`)}</text>
    <text x="${x + 20}" y="${y + 124}" class="st-d">${T(`inv_stack.${k}.d`)}</text></g>`;
  const arrow = (x1, x2, cls = "") => `<path d="M${x1 + 6} ${y + bh / 2}H${x2 - 8}" class="st-a ${cls}"/><path d="m${x2 - 16} ${y + bh / 2 - 8} 8 8-8 8" class="st-a ${cls}"/>`;
  const sw = [0, 226, 452], cx = 700, cw = W - cx - 2, hw = [cx + 26, cx + 26 + bw + 34, cx + 26 + 2 * (bw + 34)];
  return `<svg viewBox="0 0 ${W} ${H}" class="sl-svg iv-stack">
    <text x="0" y="40" class="st-z">${T("inv_stack.sw")}</text>
    <rect x="${cx}" y="58" width="${cw}" height="300" rx="26" class="st-chip"/>
    <text x="${cx + 26}" y="40" class="st-z st-zh">${T("inv_stack.hw")}</text>
    ${box("net", sw[0], "")}${arrow(sw[0] + bw, sw[1])}${box("comp", sw[1], "")}${arrow(sw[1] + bw, sw[2])}${box("wcet", sw[2], "")}
    ${arrow(sw[2] + bw, hw[0])}
    ${box("sram", hw[0], "hw")}${arrow(hw[0] + bw, hw[1], "hot")}${box("dec", hw[1], "hw")}${arrow(hw[1] + bw, hw[2], "hot")}${box("arr", hw[2], "hw")}
    <path d="M${hw[0] + 10} ${y + bh + 24}H${hw[2] + bw - 10}" class="st-path"/>
    <text x="${cx + cw / 2}" y="${y + bh + 64}" class="st-pt" text-anchor="middle">${T("inv_stack.path")}</text>
    <path d="M${cx + cw / 2} ${58 + 300 + 4}V${H - 108}" class="st-cut"/>
    <g class="st-ddr"><rect x="${cx + 60}" y="${H - 104}" width="${cw - 120}" height="96" rx="18"/>
      <svg x="${cx + 84}" y="${H - 80}" width="40" height="40" viewBox="0 0 24 24" class="st-i">${ICON.ddr}</svg>
      <text x="${cx + 142}" y="${H - 62}" class="st-n">${T("inv_stack.ddr.t")}</text>
      <text x="${cx + 142}" y="${H - 30}" class="st-d">${T("inv_stack.ddr.d")}</text></g>
  </svg>`;
}

// ---------------------------------------------------------------- the terminal: raw lines of s3
// benchmarks/results/f2_hw/s3/session.log.gz, the five-minute run; only the "sudo env PATH=...
// .venv/bin/" prefix of the command is cut. sw/tests/test_lab_investor.py checks every line.
export const LOG_HEAD = "=== 12:38:53";
export const LOG_CMD = "pulsar-f2 --config n16v3 --mem sram --wfmt AF4 soak resnet18 --minutes 5 --afi agfi-00861003f9dd3d63a --out build/f2/hw/s3/sram_soak_resnet18_af4.json";
export const LOG_LINES = [
  "memory: on-chip (UltraRAM)",
  "    0.5 min: 522 runs, 0 errors, cycles 10,016,402 .. 10,016,402",
  "    1.0 min: 1,044 runs, 0 errors, cycles 10,016,402 .. 10,016,402",
  "    1.5 min: 1,566 runs, 0 errors, cycles 10,016,402 .. 10,016,402",
  "    2.0 min: 2,088 runs, 0 errors, cycles 10,016,402 .. 10,016,402",
  "    2.5 min: 2,609 runs, 0 errors, cycles 10,016,402 .. 10,016,402",
  "    3.0 min: 3,129 runs, 0 errors, cycles 10,016,402 .. 10,016,402",
  "    3.5 min: 3,649 runs, 0 errors, cycles 10,016,402 .. 10,016,402",
  "    4.0 min: 4,169 runs, 0 errors, cycles 10,016,402 .. 10,016,402",
  "    4.5 min: 4,690 runs, 0 errors, cycles 10,016,402 .. 10,016,402",
  "resnet18: 5,206 runs in 302.7 s; outputs all bit-exact with the golden model",
  "  on-chip memory: model 10,016,402 cycles -> EVERY RUN EQUAL TO THE MODEL",
];
const hl = (s) => esc(s).replace(/10,016,402/g, "<b>10,016,402</b>").replace(/EVERY RUN EQUAL TO THE MODEL/, "<em>$&</em>");
const terminal = () => `<div class="iv-term">
  <div class="iv-term-bar"><i></i><i></i><i></i><span>${T("inv_logs.title")}</span></div>
  <pre><span class="tp">$</span> ${esc(LOG_CMD)}
${LOG_LINES.map((l, i) => `<span class="iv-tl" style="--d:${(0.4 + i * 0.12).toFixed(2)}s">${hl(l)}</span>`).join("\n")}</pre></div>`;

export const SLIDES = [
  {id: "inv_cover", dur: 9000, html: () => `
    <div class="iv-cover">
      <div><svg class="sl-logo" viewBox="0 0 32 32" fill="none"><rect x="3" y="3" width="26" height="26" rx="7" stroke="currentColor" stroke-width="2"/>
        <path class="sl-pulse" d="M7 17h5l2.2-6 3.6 11 2.4-7.5L21.4 17H25" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
      <h1 ${rv(1)}>PULSAR</h1>
      <p class="sl-lede iv-lede" ${rv(2)}>${T("inv_cover.lede")}</p>
      <p class="iv-sub" ${rv(3)}>${T("inv_cover.sub")}</p>
      <div class="sl-chips iv-chips" ${rv(4)}>${["p1", "p2", "p3"].map((k) => `<span>${T("inv_cover." + k)}</span>`).join("")}</div></div>
      <div ${rv(2)}>${shot("chip", t("present.inv_cover.chip"), "iv-3d")}</div>
    </div>`},
  {id: "inv_wow", dur: 16000, html: () => {
    const w = wowData();
    const body = w ? `<div class="iv-wow">
        <div class="iv-wow-p" ${rv(2)}><div class="iv-wow-h"><i class="ddr"></i>${T("inv_wow.ddr.t")}</div>${histSvg("ddr", w.h)}
          <div class="iv-wow-d">${T("inv_wow.ddr.d")}</div></div>
        <div class="iv-wow-p sram" ${rv(3)}><div class="iv-wow-h"><i class="sram"></i>${T("inv_wow.sram.t")}</div>${histSvg("sram", w.h)}
          <div class="iv-wow-d">${T("inv_wow.sram.d")}</div></div></div>
        <div class="iv-wow-ax" ${rv(4)}>${T("inv_wow.axis")}</div>`
      : `<figure class="sl-card iv-fig"><img src="/docs/img/f2_determinism_resnet18.${lang()}.svg" alt=""></figure>`;
    return `<h2 class="iv-wow-title" ${rv(0)}>${T("inv_wow.h")}</h2>${body}
      <div class="iv-note" ${rv(5)}>${meas()} ${T("inv_wow.foot")}</div>`;
  }},
  {id: "inv_problem", dur: 12000, html: () => `
    <div class="sl-two iv-two-prob">
      <div><div class="sl-kick" ${rv(0)}>${T("inv_problem.kick")}</div><h2 ${rv(1)}>${T("inv_problem.h")}</h2>
        <p class="iv-say" ${rv(2)}>${T("inv_problem.p")}</p></div>
      <div ${rv(2)}><div class="sl-card iv-prob-card">${problemSvg()}<div class="iv-sketch">${T("inv_problem.sketch")}</div></div></div></div>
    <div class="iv-note" ${rv(4)}>${T("inv_problem.foot")}</div>`},
  {id: "inv_stack", dur: 15000, html: () => `
    <div class="sl-kick" ${rv(0)}>${T("inv_stack.kick")}</div><h2 ${rv(1)}>${T("inv_stack.h")}</h2>
    <div ${rv(2)}>${stackSvg()}</div>
    <div class="iv-eq" ${rv(4)}><span>${T("inv_stack.eq.model")}</span><b>${T("inv_stack.eq.n")}</b><span class="iv-eq-s">=</span><span>${T("inv_stack.eq.card")}</span><b>${T("inv_stack.eq.n")}</b>${meas()}</div>`},
  {id: "inv_compress", dur: 14000, html: () => `
    <div class="sl-kick" ${rv(0)}>${T("inv_compress.kick")}</div><h2 ${rv(1)}>${T("inv_compress.h")}</h2>
    <div class="iv-cmp2">
      <div class="sl-card iv-mem" ${rv(2)}><div class="iv-mem-k">${T("inv_compress.bars")}</div>
        <div class="iv-mbar"><span>INT8</span><i style="--w:100%"></i><b>100 %</b></div>
        <div class="iv-mbar af4"><span>AF4</span><i style="--w:50.9%"></i><b>${T("inv_compress.a.n")}</b></div>
        <div class="iv-tagline">${kindTag("image")}</div></div>
      <div class="iv-col2">${[["b", "golden"], ["c", "software"]].map(([k, kind], i) => `<div class="sl-card iv-big" ${rv(3 + i)}>
        <div class="iv-n">${T(`inv_compress.${k}.n`)}</div><div class="iv-l">${T(`inv_compress.${k}.l`)}</div><div class="iv-tagline">${kindTag(kind)}</div></div>`).join("")}</div>
    </div>`},
  {id: "inv_aws", dur: 14000, html: () => `
    <div class="sl-kick" ${rv(0)}>${T("inv_aws.kick")}</div><h2 ${rv(1)}>${T("inv_aws.h")}</h2>
    <div class="iv-aws">${["cloudtrail", "billing"].map((k, i) => `<div ${rv(2 + i)}>${shot(k, t(`present.inv_aws.${k}`))}</div>`).join("")}</div>
    <div class="iv-note" ${rv(5)}>${T("inv_aws.foot")}</div>`},
  {id: "inv_aws2", dur: 12000, html: () => `
    <div class="sl-kick" ${rv(0)}>${T("inv_aws2.kick")}</div><h2 ${rv(1)}>${T("inv_aws2.h")}</h2>
    <div class="iv-aws iv-aws2">${["afi", "quota"].map((k, i) => `<div ${rv(2 + i)}>${shot(k, t(`present.inv_aws2.${k}`))}</div>`).join("")}</div>
    <div class="iv-note" ${rv(5)}>${T("inv_aws2.foot")}</div>`},
  {id: "inv_logs", dur: 15000, html: () => `
    <div class="sl-kick" ${rv(0)}>${T("inv_logs.kick")}</div><h2 ${rv(1)}>${T("inv_logs.h")}</h2>
    <div class="iv-logs">
      <div ${rv(2)}>${terminal()}</div>
      <div class="iv-col">
        <div class="sl-card iv-big" ${rv(3)}><div class="iv-n">${T("inv_logs.a.n")}</div><div class="iv-l">${T("inv_logs.a.l")}</div></div>
        <div class="sl-card iv-big" ${rv(4)}><div class="iv-n">${T("inv_logs.b.n")}</div><div class="iv-l">${T("inv_logs.b.l")}</div></div>
        <div class="sl-card iv-cmd" ${rv(5)}><code>make evidence-check</code><span>${T("inv_logs.check")}</span></div></div></div>
    <div class="iv-note" ${rv(6)}>${meas()} ${T("inv_logs.foot")}</div>`},
  {id: "inv_lab", dur: 12000, html: () => `
    <div class="sl-kick" ${rv(0)}>${T("inv_lab.kick")}</div><h2 ${rv(1)}>${T("inv_lab.h")}</h2>
    <div class="iv-lab">
      <div ${rv(2)}>${shot("hist", t("present.inv_lab.hist"))}</div>
      <div ${rv(3)}>${shot("mnist", t("present.inv_lab.mnist"))}</div></div>
    <div class="iv-note" ${rv(5)}>${T("inv_lab.foot")}</div>`},
  {id: "inv_compare", dur: 16000, html: () => {
    const R = [["pul_sram", "f2", "me"], ["pul_ddr", "f2", ""], ["orin", "public", ""], ["nx", "public", ""], ["l4", "public", ""], ["coral", "public", ""]];
    const C = ["net", "med", "spread"];
    return `<div class="sl-kick" ${rv(0)}>${T("inv_compare.kick")}</div><h2 ${rv(1)}>${T("inv_compare.h")}</h2>
      <div class="sl-card sl-table iv-table iv-cmp" ${rv(2)}><table><thead><tr><th></th>${C.map((c) => `<th>${T(`inv_compare.col.${c}`)}</th>`).join("")}<th></th></tr></thead>
        <tbody>${R.map(([r, kind, me]) => `<tr class="${me}"><th>${T(`inv_compare.${r}`)}</th>${C.map((c) => `<td>${T(`inv_compare.${r}.${c}`)}</td>`).join("")}<td>${kindTag(kind)}</td></tr>`).join("")}</tbody></table></div>
      <div class="iv-note" ${rv(4)}>${T("inv_compare.foot")}</div>`;
  }},
  {id: "inv_limits", dur: 13000, html: () => `
    <div class="sl-kick" ${rv(0)}>${T("inv_limits.kick")}</div><h2 ${rv(1)}>${T("inv_limits.h")}</h2>
    <div class="sl-grid4 iv-lims">${["fpga", "mem", "timing", "tops"].map((k, i) => `<div class="sl-card iv-lim" ${rv(2 + i)}>
      <div class="iv-lim-n">${T(`inv_limits.${k}.n`)}</div><h3>${T(`inv_limits.${k}.t`)}</h3><p>${T(`inv_limits.${k}.d`)}</p></div>`).join("")}</div>`},
  {id: "inv_road", dur: 14000, html: () => {
    const K = ["f2", "multi", "pilots", "tc", "asic"];
    return `<div class="sl-kick" ${rv(0)}>${T("inv_road.kick")}</div><h2 ${rv(1)}>${T("inv_road.h")}</h2>
      <div class="iv-road">${K.map((k, i) => `<div class="sl-card iv-step ${i === 0 ? "here" : ""}" ${rv(2 + i * 0.7)}>
        ${i === 0 ? `<div class="sl-here">${T("inv_road.here")}</div>` : ""}<div class="sl-step-n">${i + 1}</div>
        <h3>${T(`inv_road.${k}.t`)}</h3><p>${T(`inv_road.${k}.d`)}</p>${kindTag(i === 0 ? "f2" : "plan")}</div>`).join("")}</div>
      <div class="iv-note" ${rv(6)}>${T("inv_road.foot")}</div>`;
  }},
  {id: "inv_team", dur: 14000, html: () => `
    <div class="sl-kick" ${rv(0)}>${T("inv_team.kick")}</div><h2 ${rv(1)}>${T("inv_team.h")}</h2>
    <div class="iv-team">
      <div class="sl-card" ${rv(2)}><h3>${T("inv_team.who.t")}</h3>
        <ul class="sl-list">${["a", "b", "c"].map((k) => `<li>${T("inv_team.who." + k)}</li>`).join("")}</ul></div>
      <div class="sl-card iv-ask" ${rv(3)}><h3>${T("inv_team.ask.t")}</h3>
        <ul class="sl-list">${["a", "b", "c"].map((k) => `<li>${T("inv_team.ask." + k)}</li>`).join("")}</ul></div></div>
    <div class="iv-contacts" ${rv(5)}><span>founder@aporen.com</span><span>aporen.com/pulsar</span><span>github.com/Pearlypride/pulsar-npu</span></div>`},
];

export const STYLE = `
.iv-lede { font: 600 44px/1.2 var(--serif) !important; color: var(--ink) !important; margin-bottom: 8px !important; }
.iv-sub { font: 500 28px var(--sans) !important; color: var(--accent) !important; margin-bottom: 30px !important; }
.iv-chips span { font-size: 21px; padding: 12px 22px; }
.iv-note { margin-top: 16px; font: 400 18px/1.4 var(--sans); color: var(--muted); display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.iv-meas .pj-kind { font-size: 13px; }
.deck-slide.sl-inv_wow, .deck-slide.sl-inv_compress, .deck-slide.sl-inv_aws, .deck-slide.sl-inv_aws2, .deck-slide.sl-inv_compare, .deck-slide.sl-inv_stack,
.deck-slide.sl-inv_limits, .deck-slide.sl-inv_road, .deck-slide.sl-inv_team, .deck-slide.sl-inv_logs, .deck-slide.sl-inv_lab,
.deck-slide.sl-inv_problem { display: flex; flex-direction: column; justify-content: center; }
.deck-slide.sl-inv_problem .sl-two { height: auto; }
/* the two histograms */
.iv-wow-title { font-size: 60px !important; text-align: center; max-width: none !important; margin-bottom: 30px !important; }
.iv-wow { display: grid; grid-template-columns: 1fr 1fr; gap: 34px; }
.iv-wow-p { background: var(--surface); border: 1px solid var(--ring); border-radius: 22px; padding: 22px 26px 18px; box-shadow: var(--shadow); }
.iv-wow-p.sram { border: 2px solid var(--accent); box-shadow: 0 0 0 6px var(--accent-soft), var(--shadow); }
.iv-wow-h { font: 700 30px var(--serif); color: var(--ink); display: flex; align-items: center; gap: 12px; margin-bottom: 6px; }
.iv-wow-h i { width: 16px; height: 16px; border-radius: 4px; } .iv-wow-h i.ddr { background: var(--s2); } .iv-wow-h i.sram { background: var(--accent); }
.iv-wow-d { font: 500 21px/1.35 var(--sans); color: var(--ink2); margin-top: 4px; }
.iv-wow-ax { text-align: center; font: 400 18px var(--sans); color: var(--muted); margin-top: 10px; }
.iv-wow + .iv-wow-ax + .iv-note { justify-content: center; }
.iv-hist { width: 100%; display: block; }
.iv-hist .hx { stroke: var(--ring2); stroke-width: 2; } .iv-hist .ht { font: 500 22px var(--sans); fill: var(--muted); }
.iv-hist .hd { fill: var(--s2); transform-origin: bottom; transform-box: fill-box; animation: ivgrow .5s calc(.5s + var(--i) * 12ms) both; }
.iv-hist .hs { fill: var(--accent); transform-origin: bottom; transform-box: fill-box; animation: ivgrow .7s .9s both; }
@keyframes ivgrow { from { transform: scaleY(0); } to { transform: scaleY(1); } }
.pg .iv-hist .hd, .pg .iv-hist .hs { animation: none; }
/* the problem */
.iv-two-prob { grid-template-columns: minmax(0, .9fr) minmax(0, 1.1fr); gap: 56px; }
.iv-say { font: 500 30px/1.4 var(--sans) !important; color: var(--ink) !important; }
.iv-prob-card { padding: 26px 26px 18px; }
.iv-prob { width: 100%; display: block; }
.iv-prob .pb { fill: color-mix(in srgb, var(--s2) 70%, transparent); } .iv-prob .pl { fill: var(--crit); }
.iv-prob .px { stroke: var(--ring2); stroke-width: 2; } .iv-prob .pd { stroke: var(--crit); stroke-width: 3; stroke-dasharray: 10 8; }
.iv-prob .pdt { font: 600 24px var(--sans); fill: var(--crit); } .iv-prob .plt { font: 700 26px var(--sans); fill: var(--crit); }
.iv-prob .pxt { font: 500 22px var(--sans); fill: var(--muted); }
.iv-sketch { font: 500 16px var(--sans); color: var(--muted); text-transform: uppercase; letter-spacing: 1.6px; }
/* the stack */
.iv-stack { width: 100%; display: block; }
.iv-stack .st-b rect { fill: var(--surface); stroke: var(--ring2); stroke-width: 2; }
.iv-stack .st-b.hw rect { fill: var(--surface); stroke: var(--accent); }
.iv-stack .st-i { fill: none; stroke: var(--ink2); stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; }
.iv-stack .hw .st-i { stroke: var(--accent); }
.iv-stack .st-n { font: 700 23px var(--serif); fill: var(--ink); } .iv-stack .st-d { font: 400 19px var(--sans); fill: var(--ink2); }
.iv-stack .st-a { fill: none; stroke: var(--muted); stroke-width: 3; stroke-linecap: round; stroke-linejoin: round; }
.iv-stack .st-a.hot { stroke: var(--accent); }
.iv-stack .st-chip { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 2.5; }
.iv-stack .st-z { font: 600 17px var(--sans); fill: var(--muted); letter-spacing: 1.6px; text-transform: uppercase; } .iv-stack .st-zh { fill: var(--accent); }
.iv-stack .st-path { stroke: var(--accent); stroke-width: 5; stroke-linecap: round; stroke-dasharray: 1 12; }
.iv-stack .st-pt { font: 700 24px var(--sans); fill: var(--accent); }
.iv-stack .st-ddr rect { fill: none; stroke: var(--ring2); stroke-width: 2; stroke-dasharray: 8 7; }
.iv-stack .st-ddr .st-i { stroke: var(--muted); } .iv-stack .st-ddr .st-n, .iv-stack .st-ddr .st-d { fill: var(--muted); }
.iv-stack .st-cut { stroke: var(--muted); stroke-width: 2.5; stroke-dasharray: 3 7; }
.iv-stack .st-b { opacity: 0; animation: slrv .7s var(--d) ease forwards; }
.pg .iv-stack .st-b { opacity: 1; animation: none; }
.iv-eq { display: flex; gap: 16px; align-items: baseline; flex-wrap: wrap; margin-top: 8px; }
.iv-eq span { font: 500 21px var(--sans); color: var(--ink2); } .iv-eq b { font: 700 34px var(--mono); color: var(--accent); }
.iv-eq .iv-eq-s { font: 700 30px var(--sans); color: var(--muted); } .iv-eq .iv-meas { align-self: center; margin-left: 8px; }
/* compression */
.iv-cmp2 { display: grid; grid-template-columns: 1.25fr 1fr; gap: 26px; margin-top: 6px; }
.iv-mem { display: flex; flex-direction: column; gap: 18px; padding: 32px 34px; }
.iv-mem-k { font: 500 21px var(--sans); color: var(--ink2); }
.iv-mbar { display: grid; grid-template-columns: 90px 1fr 150px; gap: 16px; align-items: center; }
.iv-mbar span { font: 700 26px var(--mono); color: var(--ink2); }
.iv-mbar i { height: 64px; width: var(--w); border-radius: 12px; background: color-mix(in srgb, var(--s2) 55%, transparent); }
.iv-mbar.af4 i { background: var(--accent); } .iv-mbar b { font: 700 44px var(--serif); color: var(--ink); }
.iv-mbar.af4 b { color: var(--accent); }
.iv-col2 { display: flex; flex-direction: column; gap: 20px; }
.iv-tagline { margin-top: 6px; }
.iv-big { padding: 22px 28px; display: flex; flex-direction: column; gap: 6px; }
.iv-n { font: 700 54px/1.05 var(--serif); letter-spacing: -.5px; color: var(--accent); }
.iv-l { font: 400 21px/1.35 var(--sans); color: var(--ink2); }
/* screenshots */
.iv-shot { margin: 0; }
.iv-shot img { width: 100%; display: block; border-radius: 14px; border: 1px solid var(--ring); background: #fff;
  box-shadow: 0 18px 40px -18px rgba(40, 30, 20, .45), 0 2px 6px rgba(40, 30, 20, .12); }
.iv-shot figcaption { margin-top: 12px; font: 500 20px/1.3 var(--sans); color: var(--ink); }
.iv-ph > div { aspect-ratio: 16 / 6; border: 2px dashed var(--ring2); border-radius: 14px; display: flex; flex-direction: column; justify-content: center;
  gap: 10px; padding: 22px; } .iv-ph b { font: 600 20px var(--serif); } .iv-ph code { font: 500 15px var(--mono); color: var(--accent); }
.iv-aws { display: flex; flex-direction: column; gap: 24px; max-width: 1240px; }
.iv-aws2 { max-width: 960px; }
.iv-aws .iv-shot figcaption { font: 600 24px/1.3 var(--sans); }
/* the terminal */
.iv-logs { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr); gap: 28px; align-items: stretch; }
.iv-col { display: flex; flex-direction: column; gap: 16px; }
.iv-term { background: #1d1b19; border-radius: 16px; overflow: hidden; box-shadow: 0 24px 50px -22px rgba(0, 0, 0, .6); height: 100%; }
.iv-term-bar { display: flex; align-items: center; gap: 8px; padding: 12px 16px; background: #2b2825; }
.iv-term-bar i { width: 13px; height: 13px; border-radius: 50%; background: #e0604f; } .iv-term-bar i:nth-child(2) { background: #e0b24f; }
.iv-term-bar i:nth-child(3) { background: #5fb36b; } .iv-term-bar span { margin-left: 10px; font: 500 15px var(--mono); color: #a49d94; }
.iv-term pre { margin: 0; padding: 16px 20px 20px; font: 400 16.5px/1.55 var(--mono); color: #d9d3ca; white-space: pre-wrap; word-break: break-all; }
.iv-term .tp { color: #5fb36b; } .iv-term b { color: #f08a64; font-weight: 700; } .iv-term em { font-style: normal; color: #7fd18b; font-weight: 700; }
.iv-term .iv-tl { opacity: 0; animation: slrv .3s var(--d) ease forwards; } .pg .iv-term .iv-tl { opacity: 1; animation: none; }
.iv-cmd { display: flex; flex-direction: column; gap: 6px; padding: 18px 26px; }
.iv-cmd code { font: 600 24px var(--mono); color: var(--accent); } .iv-cmd span { font-size: 19px; color: var(--ink2); }
.iv-logs .iv-n { font-size: 50px; }
/* the Lab */
.iv-lab { display: grid; grid-template-columns: 1fr 1fr; gap: 34px; align-items: start; }
.iv-cover { display: grid; grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr); gap: 50px; align-items: center; height: 100%; }
.iv-cover h1 { margin-top: 10px !important; }
.iv-cover .iv-lede { font-size: 40px !important; }
.iv-cover .iv-chips { justify-content: flex-start; flex-direction: column; align-items: flex-start; gap: 12px; }
.iv-cover .iv-3d img { aspect-ratio: 1.25 / 1; object-fit: cover; object-position: 52% 58%; border: none; box-shadow: none; background: none; }
.iv-cover .iv-3d figcaption { font-size: 17px; color: var(--muted); text-align: center; }
/* comparison */
.iv-table th, .iv-table td { font-size: 21px; padding: 14px 18px; }
.iv-table tbody th { text-transform: none; letter-spacing: 0; font-size: 21px; }
.iv-table thead th { font-size: 17px !important; }
.iv-cmp td { font-family: var(--sans); } .iv-cmp td:last-child { white-space: nowrap; }
.iv-cmp tr.me th, .iv-cmp tr.me td { color: var(--accent); font-weight: 700; }
/* limits, road, team */
.iv-lims .iv-lim { display: flex; flex-direction: column; }
.iv-lim-n { font: 700 44px/1.1 var(--serif); color: var(--accent); margin-bottom: 12px; }
.iv-lim p { font-size: 20px; } .iv-lim h3 { font-size: 25px; }
.iv-road { display: grid; grid-template-columns: repeat(5, 1fr); gap: 16px; margin-top: 18px; }
.iv-step { position: relative; display: flex; flex-direction: column; padding: 26px 22px; }
.iv-step p { font-size: 19px; } .iv-step h3 { font-size: 25px; } .iv-step .pj-kind { margin-top: auto; align-self: flex-start; }
.iv-step.here { border: 2px solid var(--accent); box-shadow: 0 0 0 6px var(--accent-soft), var(--shadow); }
.pg .iv-step .sl-here { animation: none; }
.iv-team { display: grid; grid-template-columns: 1fr 1fr; gap: 26px; }
.iv-team li { font-size: 25px; } .iv-team h3 { font-size: 30px; margin-bottom: 16px; }
.iv-ask { border: 2px solid var(--accent); }
.iv-contacts { display: flex; gap: 14px; margin-top: 28px; flex-wrap: wrap; }
.iv-contacts span { font: 600 21px var(--mono); padding: 12px 20px; border-radius: 999px; border: 1px solid var(--ring2); background: var(--surface); color: var(--ink); }
.iv-fig { margin: 0; padding: 14px; } .iv-fig img { width: 100%; max-height: 560px; object-fit: contain; display: block; }
.pj-k-f2 { color: var(--good); border-color: color-mix(in srgb, var(--good) 50%, transparent); }
.pj-k-public, .pj-k-laptop { color: var(--s2); border-color: color-mix(in srgb, var(--s2) 50%, transparent); }
.pj-k-golden, .pj-k-software { color: var(--s4); border-color: color-mix(in srgb, var(--s4) 50%, transparent); }
`;
