// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// The investor deck (stage 17): 13 slides, RU / EN, on the presentation runtime of
// /static/present.js (?present=manual&deck=investor, ?present=print&deck=investor,
// scripts/lab_pdf.mjs --deck investor). Every figure is in /static/i18n/investor.js with its
// source file in the slide's speaker notes; sw/tests/test_lab_investor.py checks the figures
// against benchmarks/results and docs/evidence. Figures come from docs/img (served by the Lab
// under /docs/img/); the AWS console screenshots are placeholders until their files exist.

import {kindTag} from "/static/project.js";

const {t, getLang} = window.PULSAR_I18N;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const rv = (i) => `class="rv" style="--d:${(0.12 * i).toFixed(2)}s"`;
const T = (k, p) => esc(t(`present.${k}`, p)).replace(/(\d) (?=\d{3}(?!\d))/g, "$1\u00a0");   // RU 10 016 402 never wraps
const lang = () => (getLang() === "en" ? "en" : "ru");

export const PDF_TITLE = "present.inv.pdf_title";

// the AWS console screenshots Gleb adds to docs/img/aws/ (see docs/img/aws/README.md)
const AWS_SHOTS = ["afi", "cloudtrail", "billing"];
const have = {};
async function exists(src) {
  try { const r = await fetch(src, {cache: "no-store"}); return r.ok; } catch (e) { return false; }
}
export async function prepare() {
  await Promise.all([...AWS_SHOTS.map((k) => `/docs/img/aws/${k}.png`), `/docs/img/lab_f2hw.${lang()}.png`]
    .map(async (src) => { have[src] = await exists(src); }));
}

function shot(src, cap, ph) {
  return have[src]
    ? `<figure class="iv-shot"><img src="${src}" alt="${esc(cap)}"><figcaption>${esc(cap)}</figcaption></figure>`
    : `<figure class="iv-shot iv-ph"><div><b>${esc(cap)}</b><span>${esc(ph)}</span><code>${esc(src.replace(/^\//, ""))}</code></div></figure>`;
}

// the stack, top (software, before the run) to bottom (the array on the FPGA)
function stackSvg() {
  const L = ["wcet", "comp", "dec", "sram", "arr"], W = 960, h = 92, g = 14, x0 = 78;
  const rows = L.map((k, i) => {
    const y = 10 + i * (h + g), hw = i >= 2;
    return `<g class="st-l ${hw ? "st-hw" : "st-sw"}" style="--d:${(0.3 + 0.15 * (4 - i)).toFixed(2)}s">
      <rect x="${x0}" y="${y}" width="${W - x0 - 10}" height="${h}" rx="16"/>
      <text x="${x0 + 30}" y="${y + 40}" class="st-n">${T(`inv_stack.${k}.t`)}</text>
      <text x="${x0 + 30}" y="${y + 70}" class="st-d">${T(`inv_stack.${k}.d`)}</text></g>`;
  }).join("");
  const br = (y0, y1, label) => `<path d="M62 ${y0} h-14 v${y1 - y0} h14" class="st-br"/>
    <text x="30" y="${(y0 + y1) / 2}" class="st-bl" transform="rotate(-90 30 ${(y0 + y1) / 2})" text-anchor="middle">${label}</text>`;
  const y2 = 10 + 2 * (h + g);
  return `<svg viewBox="0 0 ${W} ${10 + 5 * (h + g)}" class="sl-svg iv-stack">${rows}
    ${br(10, y2 - g, T("inv_stack.sw"))}${br(y2, 10 + 5 * (h + g) - g, T("inv_stack.hw"))}</svg>`;
}

const big = (k, kind, i) => `<div class="sl-card iv-big" ${rv(2 + i)}><div class="iv-n">${T(`${k}.n`)}</div>
  <div class="iv-l">${T(`${k}.l`)}</div>${kind ? `<div class="iv-tag">${kindTag(kind)}</div>` : ""}</div>`;

export const SLIDES = [
  {id: "inv_cover", dur: 9000, html: () => `
    <div class="sl-center">
      <svg class="sl-logo" viewBox="0 0 32 32" fill="none"><rect x="3" y="3" width="26" height="26" rx="7" stroke="currentColor" stroke-width="2"/>
        <path class="sl-pulse" d="M7 17h5l2.2-6 3.6 11 2.4-7.5L21.4 17H25" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
      <h1 ${rv(1)}>PULSAR</h1>
      <p class="sl-lede iv-lede" ${rv(2)}>${T("inv_cover.lede")}</p>
      <p class="iv-sub" ${rv(3)}>${T("inv_cover.sub")}</p>
      <div class="sl-chips" ${rv(4)}>${["p1", "p2", "p3"].map((k) => `<span>${T("inv_cover." + k)}</span>`).join("")}</div>
    </div>`},
  {id: "inv_problem", dur: 14000, html: () => {
    const rows = [["orin", 1.70, "public"], ["l4", 1.73, "public"], ["nx", 1.49, "public"], ["rtx", 2.83, "laptop"]];
    return `<div class="sl-two">
      <div><div class="sl-kick" ${rv(0)}>${T("inv_problem.kick")}</div><h2 ${rv(1)}>${T("inv_problem.h")}</h2>
        <p ${rv(2)}>${T("inv_problem.p1")}</p><p ${rv(3)}>${T("inv_problem.p2")}</p></div>
      <div class="sl-card" ${rv(2)}><div class="sl-k">${T("inv_problem.chart")}</div>
        ${rows.map(([k, v, kind], i) => `<div class="sl-bar iv-bar"><span>${T(`inv_problem.${k}`)}</span>
          <i class="iv-${kind}" style="--w:${(100 * v / 3).toFixed(1)}%;--d:${0.5 + i * 0.2}s"></i><b>${T(`inv_problem.${k}.v`)}</b></div>`).join("")}
        <div class="iv-legend">${kindTag("public")} Jetson, L4 ${kindTag("laptop")} RTX 4050</div>
        <div class="sl-foot">${T("inv_problem.foot")}</div></div></div>`;
  }},
  {id: "inv_resnet", dur: 16000, html: () => `
    <div class="sl-kick" ${rv(0)}>${T("inv_resnet.kick")}</div><h2 class="iv-h" ${rv(1)}>${T("inv_resnet.h")}</h2>
    <div class="iv-res">
      <div class="iv-col">${big("inv_resnet.a", "f2", 0)}${big("inv_resnet.b", "f2", 1)}${big("inv_resnet.c", "f2", 2)}</div>
      <figure class="sl-card iv-fig" ${rv(2)}><img src="/docs/img/f2_determinism_resnet18.${lang()}.svg" alt=""></figure></div>`},
  {id: "inv_mnist", dur: 14000, html: () => `
    <div class="sl-kick" ${rv(0)}>${T("inv_mnist.kick")}</div><h2 class="iv-h" ${rv(1)}>${T("inv_mnist.h")}</h2>
    <div class="iv-res">
      <div class="iv-col">${big("inv_mnist.a", "f2", 0)}${big("inv_mnist.b", "f2", 1)}${big("inv_mnist.c", "f2", 2)}</div>
      <figure class="sl-card iv-fig" ${rv(2)}><img src="/docs/img/f2_determinism.${lang()}.svg" alt=""></figure></div>`},
  {id: "inv_stack", dur: 15000, html: () => `
    <div class="sl-two iv-two-stack">
      <div><div class="sl-kick" ${rv(0)}>${T("inv_stack.kick")}</div><h2 ${rv(1)}>${T("inv_stack.h")}</h2>
        <p ${rv(2)}>${T("inv_stack.p1")}</p>
        <div class="iv-eq" ${rv(3)}><span>${T("inv_stack.eq.model")}</span><b>${T("inv_stack.eq.n")}</b><span>=</span><span>${T("inv_stack.eq.card")}</span><b>${T("inv_stack.eq.n")}</b></div></div>
      <div ${rv(2)}>${stackSvg()}</div></div>`},
  {id: "inv_compress", dur: 14000, html: () => `
    <div class="sl-kick" ${rv(0)}>${T("inv_compress.kick")}</div><h2 ${rv(1)}>${T("inv_compress.h")}</h2>
    <div class="iv-three">${big("inv_compress.a", "measured", 0)}${big("inv_compress.b", "golden", 1)}${big("inv_compress.c", "software", 2)}</div>
    <div class="sl-foot" ${rv(5)}>${T("inv_compress.foot")}</div>`},
  {id: "inv_evidence", dur: 16000, html: () => {
    const S = ["s1", "s2", "s3"], C = ["stage", "inst", "time", "afi", "hash"];
    return `<div class="sl-kick" ${rv(0)}>${T("inv_evidence.kick")}</div><h2 ${rv(1)}>${T("inv_evidence.h")}</h2>
      <div class="sl-card sl-table iv-table" ${rv(2)}><table><thead><tr><th></th>${C.map((c) => `<th>${T(`inv_evidence.col.${c}`)}</th>`).join("")}</tr></thead>
        <tbody>${S.map((s) => `<tr><th>${s}</th>${C.map((c) => `<td>${T(`inv_evidence.${s}.${c}`)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
      <div class="iv-cmds" ${rv(3)}>${["check", "recompute"].map((k) => `<div class="sl-card iv-cmd"><code>make evidence-${k}</code><span>${T(`inv_evidence.${k}`)}</span></div>`).join("")}</div>
      <div class="sl-foot" ${rv(4)}>${kindTag("f2")} ${T("inv_evidence.foot")}</div>`;
  }},
  {id: "inv_aws", dur: 12000, html: () => `
    <div class="sl-kick" ${rv(0)}>${T("inv_aws.kick")}</div><h2 ${rv(1)}>${T("inv_aws.h")}</h2>
    <div class="iv-shots">${AWS_SHOTS.map((k, i) => `<div ${rv(2 + i)}>${shot(`/docs/img/aws/${k}.png`, t(`present.inv_aws.${k}`), t("present.inv_aws.ph"))}</div>`).join("")}</div>`},
  {id: "inv_lab", dur: 12000, html: () => `
    <div class="sl-two iv-two-lab">
      <div><div class="sl-kick" ${rv(0)}>${T("inv_lab.kick")}</div><h2 ${rv(1)}>${T("inv_lab.h")}</h2>
        <p ${rv(2)}>${T("inv_lab.p1")}</p><p ${rv(3)}>${T("inv_lab.p2")}</p></div>
      <div ${rv(2)}>${shot(`/docs/img/lab_f2hw.${lang()}.png`, t("present.inv_lab.cap"), t("present.inv_lab.ph"))}</div></div>`},
  {id: "inv_compare", dur: 16000, html: () => {
    const R = [["pul_sram", "f2", "me"], ["pul_ddr", "f2", ""], ["orin", "public", ""], ["nx", "public", ""], ["l4", "public", ""], ["coral", "public", ""]];
    const C = ["net", "med", "tail", "spread"];
    return `<div class="sl-kick" ${rv(0)}>${T("inv_compare.kick")}</div><h2 ${rv(1)}>${T("inv_compare.h")}</h2>
      <div class="sl-card sl-table iv-table iv-cmp" ${rv(2)}><table><thead><tr><th></th>${C.map((c) => `<th>${T(`inv_compare.col.${c}`)}</th>`).join("")}<th></th></tr></thead>
        <tbody>${R.map(([r, kind, me]) => `<tr class="${me}"><th>${T(`inv_compare.${r}`)}</th>${C.map((c) => `<td>${T(`inv_compare.${r}.${c}`)}</td>`).join("")}<td>${kindTag(kind)}</td></tr>`).join("")}</tbody></table>
        <div class="sl-foot">${T("inv_compare.foot")}</div></div>`;
  }},
  {id: "inv_limits", dur: 14000, html: () => `
    <div class="sl-kick" ${rv(0)}>${T("inv_limits.kick")}</div><h2 ${rv(1)}>${T("inv_limits.h")}</h2>
    <div class="sl-grid4">${["fpga", "mem", "timing", "tops"].map((k, i) => `<div class="sl-card iv-lim" ${rv(2 + i)}>
      <div class="iv-lim-n">${T(`inv_limits.${k}.n`)}</div><h3>${T(`inv_limits.${k}.t`)}</h3><p>${T(`inv_limits.${k}.d`)}</p></div>`).join("")}</div>
    <div class="sl-foot" ${rv(6)}>${T("inv_limits.foot")}</div>`},
  {id: "inv_road", dur: 15000, html: () => {
    const K = ["f2", "multi", "pilots", "tc", "asic"];
    return `<div class="sl-kick" ${rv(0)}>${T("inv_road.kick")}</div><h2 ${rv(1)}>${T("inv_road.h")}</h2>
      <div class="iv-road">${K.map((k, i) => `<div class="sl-card iv-step ${i === 0 ? "here" : ""}" ${rv(2 + i * 0.7)}>
        ${i === 0 ? `<div class="sl-here">${T("inv_road.here")}</div>` : ""}<div class="sl-step-n">${i + 1}</div>
        <h3>${T(`inv_road.${k}.t`)}</h3><p>${T(`inv_road.${k}.d`)}</p>${kindTag(i === 0 ? "f2" : "plan")}</div>`).join("")}</div>
      <div class="sl-foot" ${rv(6)}>${T("inv_road.foot")}</div>`;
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
.iv-lede { font: 600 40px/1.2 var(--serif) !important; color: var(--ink) !important; margin-bottom: 6px !important; }
.iv-sub { font: 500 26px var(--sans) !important; color: var(--accent) !important; margin-bottom: 26px !important; }
.iv-h { font-size: 46px !important; margin-bottom: 22px !important; }
.iv-bar { grid-template-columns: 220px 1fr 100px; padding: 14px 0; font-size: 21px; }
.iv-bar i { height: 26px; background: color-mix(in srgb, var(--s2) 75%, transparent); }
.iv-bar i.iv-laptop { background: color-mix(in srgb, var(--s2) 45%, transparent); }
.iv-bar b { font-size: 24px; }
.iv-legend { display: flex; gap: 8px; align-items: center; margin-top: 14px; font: 500 15px var(--sans); color: var(--ink2); }
.iv-legend .pj-kind + .pj-kind { margin-left: 14px; }
.deck-slide.sl-inv_compress, .deck-slide.sl-inv_evidence, .deck-slide.sl-inv_aws, .deck-slide.sl-inv_compare,
.deck-slide.sl-inv_limits, .deck-slide.sl-inv_road, .deck-slide.sl-inv_team { display: flex; flex-direction: column; justify-content: center; }
.iv-res { display: grid; grid-template-columns: 330px minmax(0, 1fr); gap: 26px; align-items: stretch; }
.iv-col { display: flex; flex-direction: column; gap: 12px; }
.iv-big { padding: 14px 22px; display: flex; flex-direction: column; gap: 3px; }
.iv-n { font: 700 42px/1.05 var(--serif); letter-spacing: -.5px; color: var(--ink); }
.iv-l { font: 400 16px/1.32 var(--sans); color: var(--ink2); }
.iv-tag { margin-top: 4px; }
.iv-fig { margin: 0; padding: 14px; display: grid; place-items: center; }
.iv-fig img { width: 100%; max-height: 540px; object-fit: contain; display: block; }
.iv-three { display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px; margin-top: 10px; }
.iv-three .iv-big { padding: 30px 32px; } .iv-three .iv-n { font-size: 72px; color: var(--accent); }
.iv-three .iv-l { font-size: 20px; }
.iv-two-stack { grid-template-columns: minmax(0, .72fr) minmax(0, 1.28fr); gap: 40px; }
.iv-stack .st-l rect { stroke-width: 2; }
.iv-stack .st-sw rect { fill: var(--surface); stroke: var(--ring2); }
.iv-stack .st-hw rect { fill: var(--accent-soft); stroke: var(--accent); }
.iv-stack .st-n { font: 700 28px var(--serif); fill: var(--ink); }
.iv-stack .st-d { font: 400 21px var(--sans); fill: var(--ink2); }
.iv-stack .st-br { fill: none; stroke: var(--muted); stroke-width: 2; }
.iv-stack .st-bl { font: 600 17px var(--sans); fill: var(--muted); letter-spacing: 1.4px; text-transform: uppercase; }
.iv-stack .st-l { opacity: 0; animation: slrv .7s var(--d) ease forwards; }
.pg .iv-stack .st-l { opacity: 1; animation: none; }
.iv-eq { display: grid; grid-template-columns: auto auto; gap: 4px 16px; align-items: baseline; margin-top: 18px; padding: 18px 22px;
  border-radius: 16px; background: var(--surface); border: 1px solid var(--ring); width: max-content; }
.iv-eq span { font: 500 17px var(--sans); color: var(--ink2); } .iv-eq b { font: 700 28px var(--mono); color: var(--accent); }
.iv-eq span:nth-child(3) { grid-column: 1 / -1; font: 700 22px var(--sans); color: var(--muted); }
.iv-table th, .iv-table td { font-size: 17px; padding: 12px 14px; }
.iv-table tbody th { text-transform: none; letter-spacing: 0; }
.iv-table td { font-family: var(--mono); font-size: 15.5px; }
.iv-cmp td { font-family: var(--sans); font-size: 16.5px; }
.iv-cmp td:last-child { white-space: nowrap; }
.iv-cmds { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 20px; }
.iv-cmd { display: flex; flex-direction: column; gap: 6px; padding: 18px 24px; }
.iv-cmd code { font: 600 22px var(--mono); color: var(--accent); } .iv-cmd span { font-size: 17px; color: var(--ink2); }
.iv-shots { display: grid; grid-template-columns: repeat(3, 1fr); gap: 22px; margin-top: 6px; }
.iv-shot { margin: 0; }
.iv-shot img { width: 100%; aspect-ratio: 16 / 10; object-fit: contain; background: var(--surface); border-radius: 16px; border: 1px solid var(--ring); box-shadow: var(--shadow); display: block; }
.iv-two-lab .iv-shot img { aspect-ratio: auto; max-height: 620px; object-fit: contain; object-position: top; }
.iv-shot figcaption { margin-top: 10px; font: 500 16px var(--sans); color: var(--ink2); }
.iv-ph > div { aspect-ratio: 16 / 10; border: 2px dashed var(--ring2); border-radius: 16px; display: flex; flex-direction: column; justify-content: center;
  gap: 10px; padding: 26px; background: color-mix(in srgb, var(--surface) 60%, transparent); }
.iv-ph b { font: 600 21px/1.3 var(--serif); color: var(--ink); } .iv-ph span { font-size: 16px; color: var(--muted); }
.iv-ph code { font: 500 14px var(--mono); color: var(--accent); }
.iv-two-lab { grid-template-columns: minmax(0, .62fr) minmax(0, 1.38fr); gap: 40px; }
.iv-lim { display: flex; flex-direction: column; }
.iv-lim-n { font: 700 40px/1.1 var(--serif); color: var(--accent); margin-bottom: 12px; }
.iv-lim p { font-size: 17px; }
.iv-road { display: grid; grid-template-columns: repeat(5, 1fr); gap: 16px; margin-top: 24px; }
.iv-step { position: relative; display: flex; flex-direction: column; padding: 26px 22px; }
.iv-step p { font-size: 16.5px; } .iv-step .pj-kind { margin-top: auto; align-self: flex-start; }
.iv-step.here { border: 2px solid var(--accent); box-shadow: 0 0 0 6px var(--accent-soft), var(--shadow); }
.pg .iv-step .sl-here { animation: none; }
.iv-team { display: grid; grid-template-columns: 1fr 1fr; gap: 26px; }
.iv-team li { font-size: 24px; } .iv-team h3 { font-size: 28px; margin-bottom: 16px; }
.iv-ask { border-color: var(--accent); }
.iv-contacts { display: flex; gap: 14px; margin-top: 28px; flex-wrap: wrap; }
.iv-contacts span { font: 600 20px var(--mono); padding: 12px 20px; border-radius: 999px; border: 1px solid var(--ring2); background: var(--surface); color: var(--ink); }
.pj-k-f2 { color: var(--good); border-color: color-mix(in srgb, var(--good) 50%, transparent); }
.pj-k-public, .pj-k-laptop { color: var(--s2); border-color: color-mix(in srgb, var(--s2) 50%, transparent); }
.pj-k-golden, .pj-k-software { color: var(--s4); border-color: color-mix(in srgb, var(--s4) 50%, transparent); }
`;
