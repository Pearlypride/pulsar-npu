// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// The PULSAR pitch (stage 7e): 16 slides, RU / EN, built from the Lab's live data.
//   manual   arrows / space / PageUp-Down / a clicker, for a live talk (?present=1 or =manual)
//   auto     a timed tour for recording a video (?present=auto); "A" toggles during a talk
//   notes    presenter window: notes, next slide, clock (?present=notes); it follows the main
//            window through a BroadcastChannel and can step it
//   print    every slide as a 16:9 page for PDF export (?present=print; scripts/lab_pdf.mjs)
// Slides are laid out on a 1600 x 900 canvas scaled to the screen, so a projector, a laptop
// and the PDF show the same composition. "Stage" slides put a caption panel over the live
// 3D chip (stream / evolution) or the silicon fly-through; the others are HTML with animated
// SVG. Every number carries its kind (measurement / simulation / prediction / estimate).

import {archSvg, numbers, f2Build, PROJECT_STYLE, kindTag} from "/static/project.js";

const {t, fmt, fmtFixed, getLang} = window.PULSAR_I18N;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const S = () => (window.__labState?.() || {});
const sc = () => S().showcase || {};
const rv = (i) => `class="rv" style="--d:${(0.12 * i).toFixed(2)}s"`;      // staggered reveal

function platform(label) {
  const k = `present.platform.${label}`, v = t(k);
  return v === k ? label : v;
}

// ---------------------------------------------------------------- slides
// kind: undefined (HTML slide) | "stage" (caption over the live 3D chip) | "silicon"
const PITCH = [
  {id: "title", dur: 9000, html: () => `
    <div class="sl-center">
      <svg class="sl-logo" viewBox="0 0 32 32" fill="none"><rect x="3" y="3" width="26" height="26" rx="7" stroke="currentColor" stroke-width="2"/>
        <path class="sl-pulse" d="M7 17h5l2.2-6 3.6 11 2.4-7.5L21.4 17H25" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
      <h1 ${rv(1)}>PULSAR</h1>
      <p class="sl-lede" ${rv(2)}>${esc(t("present.title.lede"))}</p>
      <div class="sl-chips" ${rv(3)}>${["p1", "p2", "p3"].map((k) => `<span>${esc(t("present.title." + k))}</span>`).join("")}</div>
    </div>`},
  {id: "problem", dur: 16000, html: () => {
    const rows = (sc().jitter || []).filter((x) => x.label !== "PULSAR").map((x) => ({...x, tail: 1 + x.J}));
    const mx = Math.max(2, ...rows.map((r) => r.tail));
    return `<div class="sl-two">
      <div><div class="sl-kick" ${rv(0)}>${esc(t("present.problem.kick"))}</div><h2 ${rv(1)}>${esc(t("present.problem.h"))}</h2>
        <p ${rv(2)}>${esc(t("present.problem.p1"))}</p><p ${rv(3)}>${esc(t("present.problem.p2"))}</p></div>
      <div class="sl-card" ${rv(2)}><div class="sl-k">${esc(t("present.problem.chart"))}</div>
        ${rows.map((r, i) => `<div class="sl-bar"><span>${esc(platform(r.label))}</span>
          <i style="--w:${(100 * Math.log(r.tail) / Math.log(mx)).toFixed(1)}%;--d:${0.5 + i * 0.2}s"></i><b>×${fmtFixed(r.tail, 1)}</b></div>`).join("")}
        <div class="sl-foot">${kindTag("measured")} ${esc(t("present.problem.foot"))}</div></div></div>`;
  }},
  {id: "memory", dur: 13000, html: () => `
    <div class="sl-two">
      <div><div class="sl-kick" ${rv(0)}>${esc(t("present.memory.kick"))}</div><h2 ${rv(1)}>${esc(t("present.memory.h"))}</h2>
        <p ${rv(2)}>${esc(t("present.memory.p1"))}</p><p ${rv(3)}>${esc(t("present.memory.p2"))}</p></div>
      <div class="sl-card sl-mem" ${rv(2)}>${memSvg()}<div class="sl-foot">${esc(t("present.memory.foot"))}</div></div></div>`},
  {id: "idea", dur: 14000, html: () => `
    <div class="sl-kick" ${rv(0)}>${esc(t("present.idea.kick"))}</div><h2 ${rv(1)}>${esc(t("present.idea.h"))}</h2>
    <div class="sl-three">${["det", "mem", "open"].map((k, i) => `<div class="sl-card sl-pillar" ${rv(2 + i)}>
      <div class="sl-pi sl-pi-${k}"></div><h3>${esc(t(`present.idea.${k}.t`))}</h3><p>${esc(t(`present.idea.${k}.d`))}</p></div>`).join("")}</div>`},
  {id: "arch", dur: 16000, html: () => `
    <div class="sl-two sl-two-wide">
      <div><div class="sl-kick" ${rv(0)}>${esc(t("present.arch.kick"))}</div><h2 ${rv(1)}>${esc(t("present.arch.h"))}</h2>
        <ul class="sl-list">${["a", "b", "c", "d"].map((k, i) => `<li ${rv(2 + i)}>${esc(t("present.arch." + k))}</li>`).join("")}</ul></div>
      <div class="sl-card sl-arch" ${rv(2)}>${archSvg()}</div></div>`, enter: (el) => archTour(el)},
  {id: "det", dur: 15000, html: () => {
    const m = (S().metrics || {}).current || {};
    const ideal = m.mnist_cycles?.value, bound = m.mnist_bound?.value, spread = m.mnist_spread?.value;
    return `<div class="sl-two">
      <div><div class="sl-kick" ${rv(0)}>${esc(t("present.det.kick"))}</div><h2 ${rv(1)}>${esc(t("present.det.h"))}</h2>
        <p ${rv(2)}>${esc(t("present.det.p1"))}</p><p ${rv(3)}>${esc(t("present.det.p2"))}</p></div>
      <div class="sl-card" ${rv(2)}><div class="sl-k">${esc(t("present.det.chart"))}</div>
        ${ideal && bound ? detSvg(ideal, bound, spread) : ""}
        <div class="sl-foot">${kindTag("rtl")} ${kindTag("prediction")} ${esc(t("present.det.foot"))}</div></div></div>`;
  }},
  {id: "proof", dur: 15000, html: () => {
    const mv = S().model_vs_rtl || [], eq = mv.reduce((a, r) => a + (r.equal || 0), 0), wm = mv.reduce((a, r) => a + (r.with_model || 0), 0);
    const xs = f2Build()?.xsim, si = sc().silicon;
    const steps = [["golden", ""], ["mvr", wm ? `${fmt(eq)}/${fmt(wm)}` : ""], ["mutants", ""], ["ci", ""],
      ["xsim", xs?.cycles?.length ? xs.cycles.map((c) => fmt(c)).join(" · ") : ""], ["signoff", si ? t("present.proof.zero", {n: si.drc + si.lvs}) : ""]];
    return `<div class="sl-kick" ${rv(0)}>${esc(t("present.proof.kick"))}</div><h2 ${rv(1)}>${esc(t("present.proof.h"))}</h2>
      <div class="sl-ladder">${steps.map(([k, v], i) => `<div class="sl-rung" ${rv(2 + i)}><b>${i + 1}</b>
        <div><h3>${esc(t(`project.ver.${k}.t`))}</h3><p>${esc(t(`project.ver.${k}.d`))}</p></div><span>${esc(v)}</span></div>`).join("")}</div>`;
  }},
  {id: "jitter", dur: 16000, html: () => {
    const j = (sc().jitter || []).slice().sort((a, b) => b.J - a.J);
    const mx = Math.max(...j.map((x) => x.J), 1e-6), mn = Math.min(...j.map((x) => x.J), 1);
    const lg = (v) => Math.log10(v / mn) / Math.log10(mx / mn || 10);
    const p = j.find((x) => x.label === "PULSAR"), g = j.find((x) => x.label === "GPU");
    return `<div class="sl-kick" ${rv(0)}>${esc(t("present.jitter.kick"))}</div><h2 ${rv(1)}>${p && g ? esc(t("present.jitter.h", {x: fmt(g.J / p.J)})) : ""}</h2>
      <div class="sl-card" ${rv(2)}>${hist()}${j.map((x, i) => `<div class="sl-bar sl-bar-j ${x.label === "PULSAR" ? "me" : ""}"><span>${esc(platform(x.label))}</span>
        <i style="--w:${(4 + 96 * lg(x.J)).toFixed(1)}%;--d:${0.6 + i * 0.2}s"></i><b>${fmtFixed(x.J, x.J < 0.01 ? 4 : x.J < 10 ? 2 : 1)}</b><em>${kindTag(x.kind)}</em></div>`).join("")}
        <div class="sl-foot">${esc(t("present.jitter.foot"))}</div></div>`;
  }},
  {id: "results", dur: 15000, html: () => `
    <div class="sl-kick" ${rv(0)}>${esc(t("present.results.kick"))}</div><h2 ${rv(1)}>${esc(t("present.results.h"))}</h2>
    <div class="sl-nums">${numbers().map((x, i) => `<div class="sl-card sl-num" ${rv(2 + i * 0.6)}><div class="sl-k">${esc(x.label)}</div>
      <div class="sl-big">${esc(x.big)}</div><div class="sl-sub">${esc(x.sub)}</div><div>${kindTag(x.k)}</div></div>`).join("")}</div>`},
  {id: "path", dur: 14000, html: () => {
    const f = f2Build();
    return `<div class="sl-kick" ${rv(0)}>${esc(t("present.path.kick"))}</div><h2 ${rv(1)}>${esc(t("present.path.h"))}</h2>
      <div class="sl-four">${["code", "fpga", "cloud", "silicon"].map((k, i) => `<div class="sl-card sl-step" ${rv(2 + i)}>
        <div class="sl-step-n">${i + 1}</div><h3>${esc(t(`project.path.${k}.t`))}</h3><p>${esc(t(`project.path.${k}.d`))}</p>
        <div class="sl-step-v">${esc(t(`present.path.${k}`, {w: f?.wns != null ? fmtFixed(f.wns, 3) : "—"}))}</div></div>`).join("")}</div>`;
  }},
  {id: "demo_stream", kind: "stage", mode: "stream", dur: 22000},
  {id: "demo_evo", kind: "stage", mode: "evo", dur: 18000},
  {id: "demo_silicon", kind: "silicon", dur: 24000},
  {id: "honest", dur: 15000, html: () => `
    <div class="sl-kick" ${rv(0)}>${esc(t("present.honest.kick"))}</div><h2 ${rv(1)}>${esc(t("present.honest.h"))}</h2>
    <div class="sl-two-eq">
      <div class="sl-card sl-yes" ${rv(2)}><h3>${esc(t("present.honest.win"))}</h3><ul class="sl-list">${["w1", "w2", "w3", "w4"].map((k) => `<li>${esc(t("present.honest." + k))}</li>`).join("")}</ul></div>
      <div class="sl-card sl-no" ${rv(3)}><h3>${esc(t("present.honest.not"))}</h3><ul class="sl-list">${["n1", "n2", "n3"].map((k) => `<li>${esc(t("present.honest." + k))}</li>`).join("")}</ul></div></div>`},
  // ---- stage 7f: where PULSAR is and where it is going (presentation only)
  {id: "now", dur: 17000, html: () => {
    const mv = S().model_vs_rtl || [], eq = mv.reduce((a, r) => a + (r.equal || 0), 0), wm = mv.reduce((a, r) => a + (r.with_model || 0), 0);
    const f = f2Build(), xs = f?.xsim;
    const done = [["mvr", wm ? `${fmt(eq)}/${fmt(wm)}` : "", "rtl"], ["xsim", xs?.cycles?.length ? xs.cycles.map((c) => fmt(c)).join(" · ") : "", "simulated"],
      ["afi", f?.wns != null ? t("present.now.afi.v", {w: fmtFixed(f.wns, 3)}) : "", "sta"], ["cost", t("present.now.cost.v"), "estimate"]];
    return `<div class="sl-kick" ${rv(0)}>${esc(t("present.now.kick"))}</div><h2 ${rv(1)}>${esc(t("present.now.h"))}</h2>
      <div class="sl-two-eq sl-now">
        <div class="sl-card" ${rv(2)}><h3 class="sl-ok">${esc(t("present.now.done"))}</h3>${done.map(([k, v, kind], i) => `<div class="sl-chk" ${rv(3 + i * 0.5)}>
          <i>✓</i><div><b>${esc(t(`present.now.${k}.t`))}</b><span>${esc(t(`present.now.${k}.d`))}</span></div><em>${esc(v)}${kindTag(kind)}</em></div>`).join("")}</div>
        <div class="sl-card sl-notyet" ${rv(3)}><h3>${esc(t("present.now.not"))}</h3><p>${esc(t("present.now.not_d"))}</p>
          <div class="sl-badge">${esc(t("present.now.soon"))}</div></div></div>`;
  }},
  {id: "next", dur: 14000, html: () => `
    <div class="sl-kick" ${rv(0)}>${esc(t("present.next.kick"))}</div><h2 ${rv(1)}>${esc(t("present.next.h"))}</h2>
    <div class="sl-flow">${["f2", "kv260", "cal"].map((k, i) => `<div class="sl-card sl-fstep" ${rv(2 + i)}><div class="sl-step-n">${i + 1}</div>
      <h3>${esc(t(`present.next.${k}.t`))}</h3><p>${esc(t(`present.next.${k}.d`))}</p>${kindTag("plan")}</div>`).join(`<div class="sl-arrow" ${rv(3)}>→</div>`)}</div>
    <p class="sl-goal" ${rv(6)}>${esc(t("present.next.goal"))}</p>`},
  {id: "position", dur: 16000, html: () => `
    <div class="sl-kick" ${rv(0)}>${esc(t("present.pos.kick"))}</div><h2 ${rv(1)}>${esc(t("present.pos.h"))}</h2>
    <div class="sl-three">${["mem", "wcet", "open"].map((k, i) => `<div class="sl-card sl-pillar" ${rv(2 + i)}>
      <div class="sl-pi sl-pi-${k === "mem" ? "mem" : k === "wcet" ? "det" : "open"}"></div><h3>${esc(t(`present.pos.${k}.t`))}</h3><p>${esc(t(`present.pos.${k}.d`))}</p>
      <div class="sl-today"><b>${esc(t("present.pos.today"))}</b> ${esc(t(`present.pos.${k}.now`))}</div></div>`).join("")}</div>`},
  {id: "whynow", dur: 14000, html: () => `
    <div class="sl-kick" ${rv(0)}>${esc(t("present.why.kick"))}</div><h2 ${rv(1)}>${esc(t("present.why.h"))}</h2>
    <div class="sl-grid4">${["mem", "edge", "safety", "sov"].map((k, i) => `<div class="sl-card sl-why" ${rv(2 + i)}><div class="sl-why-i sl-why-${k}"></div>
      <h3>${esc(t(`present.why.${k}.t`))}</h3><p>${esc(t(`present.why.${k}.d`))}</p></div>`).join("")}</div>
    <div class="sl-foot" ${rv(6)}>${kindTag("context")} ${esc(t("present.why.foot"))}</div>`},
  {id: "compare", dur: 18000, html: () => {
    const rows = ["groq", "tpu", "hailo", "gpu", "cerebras", "pulsar"], cols = ["where", "mem", "time", "open"];
    return `<div class="sl-kick" ${rv(0)}>${esc(t("present.cmp.kick"))}</div><h2 ${rv(1)}>${esc(t("present.cmp.h"))}</h2>
      <div class="sl-card sl-table" ${rv(2)}><table><thead><tr><th></th>${cols.map((c) => `<th>${esc(t("present.cmp.col." + c))}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((r, i) => `<tr class="${r === "pulsar" ? "me" : ""}" ${rv(3 + i * 0.5)}><th>${esc(t(`present.cmp.${r}.name`))}</th>${cols.map((c) => `<td>${esc(t(`present.cmp.${r}.${c}`))}</td>`).join("")}</tr>`).join("")}</tbody></table>
      <div class="sl-foot">${esc(t("present.cmp.foot"))}</div></div>`;
  }},
  {id: "map", dur: 15000, html: () => `
    <div class="sl-two sl-two-wide">
      <div><div class="sl-kick" ${rv(0)}>${esc(t("present.map.kick"))}</div><h2 ${rv(1)}>${esc(t("present.map.h"))}</h2>
        <p ${rv(2)}>${esc(t("present.map.p1"))}</p><p ${rv(3)}>${esc(t("present.map.p2"))}</p></div>
      <div class="sl-card" ${rv(2)}>${mapSvg()}<div class="sl-foot">${esc(t("present.map.foot"))}</div></div></div>`},
  {id: "formats", dur: 16000, html: () => `
    <div class="sl-kick" ${rv(0)}>${esc(t("present.fmt.kick"))}</div><h2 ${rv(1)}>${esc(t("present.fmt.h"))}</h2>
    <div class="sl-bits">${[["int8", "now"], ["b4", "plan"], ["b23", "plan"], ["tern", "plan"]].map(([k, kind], i) => `<div class="sl-card sl-bit sl-bit-${k}" ${rv(2 + i)}>
      <div class="sl-bit-w">${esc(t(`present.fmt.${k}.w`))}</div><h3>${esc(t(`present.fmt.${k}.t`))}</h3><p>${esc(t(`present.fmt.${k}.d`))}</p>
      ${kind === "now" ? `<span class="pj-kind pj-k-measured">${esc(t("present.fmt.now"))}</span>` : kindTag("plan")}</div>`).join("")}</div>
    <div class="sl-card sl-comp" ${rv(6)}><b>${esc(t("present.fmt.comp.t"))}</b> ${esc(t("present.fmt.comp.d"))}</div>`},
  {id: "roadmap", dur: 20000, html: () => {
    const steps = ["v1", "v2", "link", "v3"];
    return `<div class="sl-kick" ${rv(0)}>${esc(t("present.road.kick"))}</div><h2 ${rv(1)}>${esc(t("present.road.h"))}</h2>
      <div class="sl-stairs">${steps.map((k, i) => `<div class="sl-stair ${i === 0 ? "here" : ""}" style="--i:${i};--d:${(0.8 + i * 1.1).toFixed(1)}s">
        ${i === 0 ? `<div class="sl-here">${esc(t("present.road.here"))}</div>` : ""}
        <div class="sl-stair-h">${esc(t(`present.road.${k}.when`))}</div><h3>${esc(t(`present.road.${k}.t`))}</h3>
        <p>${esc(t(`present.road.${k}.d`))}</p>${i === 0 ? "" : kindTag("plan")}</div>`).join("")}</div>
      <div class="sl-foot" ${rv(6)}>${esc(t("present.road.foot"))}</div>`;
  }},
  {id: "silicon_road", dur: 15000, html: () => `
    <div class="sl-kick" ${rv(0)}>${esc(t("present.sil.kick"))}</div><h2 ${rv(1)}>${esc(t("present.sil.h"))}</h2>
    <div class="sl-flow">${["tt", "mpw", "serial"].map((k, i) => `<div class="sl-card sl-fstep" ${rv(2 + i)}><div class="sl-step-n">${i + 1}</div>
      <h3>${esc(t(`present.sil.${k}.t`))}</h3><p>${esc(t(`present.sil.${k}.d`))}</p>${kindTag("plan")}</div>`).join(`<div class="sl-arrow" ${rv(3)}>→</div>`)}</div>
    <div class="sl-two-eq" style="margin-top:22px">${["nvm", "stack"].map((k, i) => `<div class="sl-card sl-side" ${rv(5 + i)}><h3>${esc(t(`present.sil.${k}.t`))}</h3><p>${esc(t(`present.sil.${k}.d`))}</p></div>`).join("")}</div>
    <div class="sl-foot" ${rv(7)}>${kindTag("signoff")} ${esc(t("present.sil.foot"))}</div>`},
  {id: "end", dur: 14000, html: () => {
    const n = numbers().filter((x) => ["rtl", "simulated", "prediction", "signoff", "sta"].includes(x.k)).slice(0, 4);
    return `<div class="sl-center">
      <div class="sl-kick" ${rv(0)}>${esc(t("present.end.kick"))}</div><h1 class="sl-end" ${rv(1)}>${esc(t("present.end.h"))}</h1>
      <div class="sl-nums sl-nums-4">${n.map((x, i) => `<div class="sl-card sl-num" ${rv(2 + i)}><div class="sl-k">${esc(x.label)}</div>
        <div class="sl-big">${esc(x.big)}</div><div>${kindTag(x.k)}</div></div>`).join("")}</div>
      <p class="sl-url" ${rv(6)}>github.com/Pearlypride/pulsar-npu · Apache-2.0</p></div>`;
  }},
];

// The deck: the 24-slide pitch, or another deck chosen by ?deck= (stage 17: ?deck=investor,
// /static/investor.js). A deck module exports slides, an optional prepare() run before the
// first slide, its PDF title key and its styles; the runtime below is shared.
const DECK = /[?&]deck=(\w+)/.exec(location.search)?.[1] === "investor" ? "investor" : "";
let SLIDES = PITCH, DECK_EXTRA = {title: "present.ui.pdf_title", style: ""};
if (DECK) {
  const m = await import(`/static/${DECK}.js`);
  SLIDES = m.SLIDES; DECK_EXTRA = {title: m.PDF_TITLE, style: m.STYLE, prepare: m.prepare};
}
const deckQ = DECK ? `&deck=${DECK}` : "";

// Latency histograms (normalised to each platform's median), when the Lab provides them.
function hist() {
  const j = (sc().jitter || []).filter((x) => x.hist?.counts?.length);
  if (!j.length) return "";
  const W = 1180, H = 150, n = j[0].hist.counts.length, bw = W / n;
  const col = {PULSAR: "var(--accent)", GPU: "var(--s2)", CPU: "var(--s4)"};
  const paths = j.map((x) => {
    const mx = Math.max(...x.hist.counts, 1);
    const pts = x.hist.counts.map((c, i) => `${(i + 0.5) * bw},${H - 8 - (H - 20) * Math.sqrt(c / mx)}`).join(" ");
    return `<polyline points="0,${H - 8} ${pts} ${W},${H - 8}" class="h-l" style="--c:${col[x.label] || "var(--muted)"}"/>`;
  }).join("");
  const e = j[0].hist.edges, ticks = [0, Math.floor(n / 2), n - 1].map((i) => `<text x="${(i + 0.5) * bw}" y="${H + 12}" class="h-t" text-anchor="middle">${fmtFixed(e[i], 2)}×</text>`).join("");
  return `<svg viewBox="0 0 ${W} ${H + 20}" class="sl-svg sl-hist"><line x1="0" x2="${W}" y1="${H - 8}" y2="${H - 8}" class="d-axis"/>${paths}${ticks}</svg>
    <div class="sl-k" style="margin:4px 0 14px">${esc(t("present.jitter.hist"))}</div>`;
}

// qualitative map of approaches: x = edge .. data centre, y = weights in external memory .. all on chip
function mapSvg() {
  const P = [["gpu", 420, 240], ["tpu", 520, 266], ["hailo", 110, 70], ["groq", 440, 80], ["cerebras", 500, 42]];
  const dot = ([k, x, y]) => `<g class="mp-p"><circle cx="${x}" cy="${y}" r="9"/><text x="${x + 15}" y="${y + 5}">${esc(t(`present.cmp.${k}.name`))}</text></g>`;
  return `<svg viewBox="0 0 660 330" class="sl-svg sl-map">
    <line x1="60" y1="290" x2="630" y2="290" class="mp-ax"/><line x1="60" y1="290" x2="60" y2="14" class="mp-ax"/>
    <text x="60" y="316" class="mp-l">${esc(t("present.map.edge"))}</text><text x="630" y="316" class="mp-l" text-anchor="end">${esc(t("present.map.dc"))}</text>
    <text x="70" y="22" class="mp-l">↑ ${esc(t("present.map.onchip"))}</text><text x="70" y="282" class="mp-l">${esc(t("present.map.ext"))}</text>
    ${P.map(dot).join("")}
    <path d="M150 228 C 170 160, 190 110, 226 70" class="mp-path"/><path d="M240 62 C 300 40, 340 36, 392 40" class="mp-path"/>
    <g class="mp-me"><circle cx="150" cy="232" r="12"/><text x="168" y="238">${esc(t("present.map.v1"))}</text></g>
    <g class="mp-me mp-fut"><circle cx="232" cy="64" r="11"/><text x="250" y="96">${esc(t("present.map.v2"))}</text></g>
    <g class="mp-me mp-fut"><circle cx="400" cy="40" r="11"/><text x="335" y="18">${esc(t("present.map.v3"))}</text></g></svg>`;
}

function memSvg() {
  // on-chip scratchpads next to the array; DRAM outside the die with refresh as its one
  // source of variation (an illustration, no numbers)
  return `<svg viewBox="0 0 520 300" class="sl-svg">
    <rect x="20" y="30" width="300" height="240" rx="18" class="m-die"/>
    <text x="40" y="58" class="m-lbl">${esc(t("present.memory.die"))}</text>
    <rect x="60" y="80" width="150" height="150" rx="10" class="m-arr"/>
    ${Array.from({length: 5}, (_, r) => Array.from({length: 5}, (_, c) => `<rect x="${72 + c * 27}" y="${92 + r * 27}" width="20" height="20" rx="3" class="m-pe" style="animation-delay:${(r + c) * 0.1}s"/>`).join("")).join("")}
    <rect x="225" y="80" width="75" height="68" rx="8" class="m-sp"/><rect x="225" y="162" width="75" height="68" rx="8" class="m-sp"/>
    <text x="262" y="119" class="m-t">SRAM</text><text x="262" y="201" class="m-t">SRAM</text>
    <rect x="380" y="95" width="120" height="110" rx="12" class="m-dram"/>
    <text x="440" y="146" class="m-t m-t2">DRAM</text><text x="440" y="168" class="m-t m-t3">${esc(t("present.memory.refresh"))}</text>
    <path d="M320 150 H380" class="m-link"/></svg>`;
}

function detSvg(ideal, bound, spread) {
  const W = 600, x = (v) => 40 + (W - 80) * (v - ideal * 0.96) / (bound * 1.02 - ideal * 0.96);
  return `<svg viewBox="0 0 ${W} 210" class="sl-svg">
    <line x1="40" x2="${W - 40}" y1="150" y2="150" class="d-axis"/>
    <line x1="${x(ideal)}" x2="${x(ideal)}" y1="80" y2="150" class="d-ideal"/>
    <line x1="${x(bound)}" x2="${x(bound)}" y1="60" y2="150" class="d-bound"/>
    <text x="${x(ideal)}" y="72" class="d-t" text-anchor="start">${esc(t("present.det.ideal", {n: fmt(ideal)}))}</text>
    <text x="${x(bound)}" y="52" class="d-t d-tb" text-anchor="end">${esc(t("present.det.bound", {n: fmt(bound)}))}</text>
    <rect x="${x(ideal)}" y="132" width="${x(bound) - x(ideal)}" height="6" rx="3" class="d-spread"/>
    <text x="${x(ideal)}" y="176" class="d-t">${spread != null ? esc(t("present.det.spread", {n: fmtFixed(spread, 2)})) : ""}</text></svg>`;
}

// highlight the architecture blocks one after another, in data-path order
function archTour(el) {
  const ids = ["host", "ctrl", "dma", "dram", "wbuf", "abuf", "array", "acc", "post", "obuf"];
  let k = 0;
  const step = () => {
    if (!el.isConnected) return;
    const id = ids[k++ % ids.length];
    el.querySelectorAll(".pj-b").forEach((g) => g.classList.toggle("on", g.dataset.id === id));
    el.querySelectorAll(".pj-w").forEach((w) => w.classList.toggle("on", w.dataset.a === id || w.dataset.b === id));
    setTimeout(step, 1300);
  };
  setTimeout(step, 900);
}

// ---------------------------------------------------------------- runtime
let run = null;       // {i, mode: "manual" | "auto", paused, chan}
let starting = false;
let si = null;        // the silicon viewer of the silicon slide

function layer() {
  let o = $("deck");
  if (o) return o;
  o = document.createElement("div");
  o.id = "deck"; o.className = "deck";
  o.innerHTML = `
    <div class="deck-top"><div class="pres-brand"><svg viewBox="0 0 32 32" fill="none"><rect x="3" y="3" width="26" height="26" rx="7" stroke="currentColor" stroke-width="2.2"/>
      <path d="M7 17h5l2.2-6 3.6 11 2.4-7.5L21.4 17H25" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>PULSAR</div>
      <div class="deck-prog" id="deck-prog">${SLIDES.map(() => "<i><b></b></i>").join("")}</div>
      <div class="deck-n" id="deck-n"></div></div>
    <div class="deck-fit" id="deck-fit"><div class="deck-slide" id="deck-slide"></div></div>
    <div class="deck-notes" id="deck-notes" hidden></div>
    <div class="deck-help" id="deck-help" hidden></div>
    <div class="pres-veil" id="deck-veil"></div>`;
  document.body.appendChild(o);
  fit(); window.addEventListener("resize", fit);
  return o;
}
function fit() {
  const f = $("deck-fit"); if (!f) return;
  f.style.setProperty("--k", Math.min(window.innerWidth / 1600, window.innerHeight / 900));
}
async function veil(on) { const v = $("deck-veil"); if (v) v.classList.toggle("on", on); await sleep(on ? 460 : 40); }

const notesText = (i) => t(`present.notes.${SLIDES[i].id}`);
const slideTitle = (i) => { const k = `present.${SLIDES[i].id}.h`, v = t(k); return v === k ? t(`present.label.${SLIDES[i].id}`) : v.replace("{x}", "…"); };
function broadcast() {
  if (run?.chan) run.chan.postMessage({i: run.i, n: SLIDES.length, paused: run.paused, mode: run.mode});
}

async function show(i) {
  const s = SLIDES[i], api = window.__chip;
  await veil(true);
  if (si) { si.destroy?.(); si = null; $("pres-si")?.remove(); }
  api?.stopHistory?.();
  if (api) api.C.spin = 0.05;
  document.body.classList.toggle("deck-stage", s.kind === "stage");
  const box = $("deck-slide");
  box.className = `deck-slide sl-${s.id} sl-k-${s.kind || "html"}`;
  if (s.kind) {
    box.innerHTML = `<div class="sl-cap"><div class="sl-kick">${esc(t(`present.${s.id}.kick`))}</div><h2>${esc(t(`present.${s.id}.h`))}</h2><p>${esc(t(`present.${s.id}.p`))}</p>
      <div class="sl-foot">${s.id === "demo_evo" ? "" : kindTag(s.id === "demo_silicon" ? "signoff" : "simulated")} ${esc(t(`present.${s.id}.foot`))}</div></div>`;
    if (s.kind === "stage" && api) {
      api.setMode(s.mode);
      if (s.mode === "stream") { api.C.spin = 0.035; api.stream("kv260", "mnist", 4000); }
      if (s.mode === "evo") { api.cam.phi = 0.92; setTimeout(() => api.history(), 500); }
    }
    if (s.kind === "silicon") await silicon(s.dur);
  } else {
    box.innerHTML = s.html();
    s.enter?.(box);
  }
  $("deck-n").textContent = `${i + 1} / ${SLIDES.length}`;
  document.querySelectorAll("#deck-prog i").forEach((el, k) => {
    el.classList.toggle("done", k < i); el.classList.toggle("cur", k === i);
    el.classList.toggle("manual", run?.mode !== "auto");
    el.querySelector("b").style.animationDuration = `${s.dur}ms`;
  });
  const nt = $("deck-notes"); if (nt) nt.innerHTML = `<b>${esc(t("present.ui.notes"))}:</b> ${esc(notesText(i))}`;
  broadcast();
  await sleep(250); await veil(false);
}

async function silicon(dur) {
  const runs = await fetch("/api/silicon/runs").then((r) => r.json()).catch(() => ({runs: []}));
  const done = (runs.runs || []).filter((r) => r.done);
  const pick = done.find((r) => r.design === "top4") || done.find((r) => r.design === "array4") || done[0];
  if (!pick) return;
  try {
    const mod = await import("/static/silicon2d.js");
    const host = document.createElement("div"); host.id = "pres-si"; host.className = "pres-si";
    document.body.appendChild(host);
    si = mod.mountSiliconViewer(host, {run: pick.path, theme: document.documentElement.dataset.theme || "auto"});
    setTimeout(() => si?.flyThrough?.(Math.max(8, dur / 1000 - 3)).catch(() => {}), 700);
  } catch (e) { /* the caption stays */ }
}

async function loop() {
  while (run) {
    const i = run.i;
    await show(i);
    if (run?.mode !== "auto") { while (run && run.i === i && run.mode !== "auto") await sleep(80); continue; }
    const t0 = performance.now();
    let paused = 0;
    while (run && run.i === i && run.mode === "auto" && performance.now() - t0 - paused < SLIDES[i].dur) {
      await sleep(100);
      if (run?.paused) { const p0 = performance.now(); while (run?.paused && run.i === i) await sleep(100); paused += performance.now() - p0; }
    }
    if (run && run.i === i && run.mode === "auto") { if (i < SLIDES.length - 1) run.i++; else { run.mode = "manual"; } }
  }
}
function go(d) { if (run) run.i = Math.max(0, Math.min(SLIDES.length - 1, run.i + d)); }

function menu() {
  return new Promise((res) => {
    const m = document.createElement("div");
    m.className = "deck-menu";
    m.innerHTML = `<div class="deck-menu-c" role="dialog" aria-label="${esc(t("present.ui.menu"))}"><h3>${esc(t("present.ui.menu"))}</h3>
      ${[["manual", "present.ui.manual"], ["auto", "present.ui.auto"], ["notes", "present.ui.notes_win"], ["print", "present.ui.pdf"], ...(DECK ? [] : [["investor", "present.ui.investor"]])].map(([k, key]) =>
        `<button class="btn ${k === "manual" ? "primary" : ""}" data-k="${k}">${esc(t(key))}<span>${esc(t(key + "_d"))}</span></button>`).join("")}
      <button class="btn deck-menu-x" data-k="">${esc(t("present.ui.cancel"))}</button></div>`;
    document.body.appendChild(m);
    const close = (k) => { m.remove(); document.removeEventListener("keydown", onKey); res(k); };
    const onKey = (e) => { if (e.key === "Escape") close(""); };
    document.addEventListener("keydown", onKey);
    m.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) close(b.dataset.k); else if (e.target === m) close(""); });
    m.querySelector("button")?.focus();
  });
}

export async function startPresentation(mode) {
  if (run || starting) return;
  starting = true;
  try {
    if (!mode) {
      const q = /[?&]present=(\w+)/.exec(location.search)?.[1];
      mode = q === "auto" ? "auto" : q === "1" || q === "manual" ? "manual" : await menu();
    }
    if (!mode) return;
    const l = getLang() === "en" ? "&lang=en" : "";
    if (mode === "notes") { window.open(`${location.pathname}?present=notes${l}${deckQ}`, "pulsar-notes", "width=980,height=680"); return; }
    if (mode === "print") { window.open(`${location.pathname}?present=print${l}${deckQ}`, "_blank"); return; }
    if (mode === "investor") { window.open(`${location.pathname}?present=manual&deck=investor${l}`, "_blank"); return; }
    await DECK_EXTRA.prepare?.();
    injectStyle();
    document.querySelector('#top-tabs button[data-tab="chip"]').click();
    window.__mountChip?.();
    try { await document.documentElement.requestFullscreen?.({navigationUI: "hide"}); } catch (e) { /* headless / denied */ }
    document.body.classList.add("present", "deck-on");
    for (let k = 0; k < 50 && !window.__chip; k++) await sleep(100);
    if (window.__chip) window.__chip.C.present = true;
    layer();
    run = {i: 0, mode, paused: false, chan: "BroadcastChannel" in window ? new BroadcastChannel("pulsar-present") : null};
    if (run.chan) run.chan.onmessage = (e) => { if (e.data?.cmd === "go") go(e.data.d); if (e.data?.cmd === "hello") broadcast(); };
    const st = /[?&]present_step=(\d+)/.exec(location.search);
    if (st) run.i = Math.min(SLIDES.length - 1, +st[1]);
    if (mode === "manual" && !st) {
      const h = $("deck-help"); h.hidden = false; h.textContent = t("present.ui.help");
      setTimeout(() => { if ($("deck-help")) $("deck-help").hidden = true; }, 6000);
    }
    loop();
  } finally { starting = false; }
}

export function stopPresentation() {
  if (!run && !document.body.classList.contains("deck-on")) return;
  const api = window.__chip;
  run?.chan?.close?.();
  run = null;
  if (si) { si.destroy?.(); si = null; $("pres-si")?.remove(); }
  if (api) { api.C.present = false; api.C.spin = null; api.stopHistory(); api.stopStream(); }
  document.body.classList.remove("present", "deck-on", "deck-stage");
  $("deck")?.remove();
  window.removeEventListener("resize", fit);
  if (document.fullscreenElement) document.exitFullscreen?.().catch(() => {});
}

document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement && run && !/[?&]present=/.test(location.search)) stopPresentation(); });
document.addEventListener("keydown", (e) => {
  if (!run) return;
  const k = e.key.toLowerCase();
  if (e.key === "Escape") stopPresentation();
  else if (["ArrowRight", "PageDown", "Enter"].includes(e.key) || (e.key === " " && run.mode === "manual")) { go(1); e.preventDefault(); }
  else if (["ArrowLeft", "PageUp", "Backspace"].includes(e.key)) { go(-1); e.preventDefault(); }
  else if (e.key === " ") { run.paused = !run.paused; e.preventDefault(); broadcast(); }
  else if (e.key === "Home") run.i = 0;
  else if (e.key === "End") run.i = SLIDES.length - 1;
  else if (k === "n" || k === "т") { const n = $("deck-notes"); if (n) n.hidden = !n.hidden; }
  else if (k === "a" || k === "ф") { run.mode = run.mode === "auto" ? "manual" : "auto"; broadcast(); }
});

// ---------------------------------------------------------------- presenter window
function notesWindow() {
  injectStyle();
  document.body.classList.add("nw-on");
  const host = document.createElement("div"); host.className = "nw-host"; document.body.appendChild(host);
  host.innerHTML = `<div class="nw"><div class="nw-top"><b id="nw-n">—</b><span id="nw-clock"></span><span id="nw-timer"></span></div>
    <h2 id="nw-t">${esc(t("present.ui.waiting"))}</h2><div class="nw-notes" id="nw-notes"></div><div class="nw-next" id="nw-next"></div>
    <div class="nw-btns"><button class="btn" id="nw-prev">←</button><button class="btn primary" id="nw-nx">→</button></div></div>`;
  document.title = `PULSAR · ${t("present.ui.notes_win")}`;
  const chan = new BroadcastChannel("pulsar-present"), t0 = Date.now();
  chan.onmessage = (e) => {
    const d = e.data; if (d?.i == null) return;
    $("nw-n").textContent = `${d.i + 1} / ${d.n}`; $("nw-t").textContent = slideTitle(d.i);
    $("nw-notes").textContent = notesText(d.i);
    $("nw-next").textContent = d.i + 1 < d.n ? `${t("present.ui.next")}: ${slideTitle(d.i + 1)}` : t("present.ui.last");
  };
  $("nw-prev").onclick = () => chan.postMessage({cmd: "go", d: -1});
  $("nw-nx").onclick = () => chan.postMessage({cmd: "go", d: 1});
  chan.postMessage({cmd: "hello"});
  const tick = () => {
    $("nw-clock").textContent = new Date().toLocaleTimeString(window.PULSAR_I18N.locale(), {hour: "2-digit", minute: "2-digit"});
    const s = Math.round((Date.now() - t0) / 1000);
    $("nw-timer").textContent = `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  };
  tick(); setInterval(tick, 1000);
}

// ---------------------------------------------------------------- print / PDF
async function printDeck() {
  injectStyle();
  for (let k = 0; k < 150 && !S().showcase; k++) await sleep(100);     // sections arrive over the WebSocket
  await sleep(800);
  await DECK_EXTRA.prepare?.();
  // stage slides become pictures: the 3D chip copied in the frame it was drawn in (WebGL keeps
  // the drawing buffer until the frame is composited), the silicon as its whole-die tile
  const shots = {};
  document.querySelector('#top-tabs button[data-tab="chip"]').click();
  window.__mountChip?.();
  for (let k = 0; k < 60 && !window.__chip; k++) await sleep(100);
  const api = window.__chip, cv = $("c-3d");
  const grab = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => { try { r(cv.toDataURL("image/png")); } catch (e) { r(null); } })));
  if (api && cv && SLIDES.some((s) => s.kind === "stage")) {
    api.setMode("stream"); api.stream("kv260", "mnist", 4000); await sleep(7000); shots.demo_stream = await grab();
    api.stopStream(); api.setMode("evo"); await sleep(4000); shots.demo_evo = await grab();
  }
  const runs = await fetch("/api/silicon/runs").then((r) => r.json()).catch(() => ({runs: []}));
  const done = (runs.runs || []).filter((r) => r.done);
  const top = done.find((r) => r.design === "top4") || done[0];
  if (top && SLIDES.some((s) => s.kind === "silicon")) {
    const g = await fetch(`/api/silicon/geom?run=${encodeURIComponent(top.path)}`).then((r) => r.json()).catch(() => null);
    if (g?.ready) {
      const th = document.documentElement.dataset.theme === "dark" || (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches) ? "dark" : "light";
      shots.demo_silicon = `/api/silicon/tile?run=${encodeURIComponent(top.path)}&z=0&x=0&y=0&theme=${th}&layers=${(g.layers || []).map((l) => l.name).join(",")}${g.tag ? "&v=" + g.tag : ""}`;
    }
  }
  const pages = SLIDES.map((s, i) => {
    const body = s.html ? s.html() : `<div class="sl-two sl-two-print"><div class="sl-cap sl-cap-print"><div class="sl-kick">${esc(t(`present.${s.id}.kick`))}</div><h2>${esc(t(`present.${s.id}.h`))}</h2>
      <p>${esc(t(`present.${s.id}.p`))}</p><div class="sl-foot">${s.id === "demo_evo" ? "" : kindTag(s.id === "demo_silicon" ? "signoff" : "simulated")} ${esc(t(`present.${s.id}.foot`))}</div></div>
      <div class="sl-shot">${shots[s.id] ? `<img src="${shots[s.id]}" alt="">` : ""}</div></div>`;
    return `<section class="pg"><div class="pg-in deck-slide sl-${s.id} sl-k-html">${body}</div>
      <div class="pg-f"><span>PULSAR · ${esc(t(DECK_EXTRA.title))}</span><span>${i + 1} / ${SLIDES.length}</span></div></section>`;
  }).join("");
  window.__chip?.stopStream?.();
  document.body.classList.add("deck-print");
  const host = document.createElement("div"); host.className = "pgs"; host.innerHTML = pages;
  document.body.appendChild(host);
  document.querySelectorAll(".pg .pj-b").forEach((g) => g.classList.toggle("on", g.dataset.id === "array"));
  await Promise.all([...document.images].map((im) => (im.complete ? 0 : new Promise((r) => { im.onload = im.onerror = r; }))));
  await sleep(500);
  document.title = `PULSAR · ${t(DECK_EXTRA.title)}`;
  window.__printReady = true;
  if (!/[?&]auto=1/.test(location.search)) setTimeout(() => window.print(), 300);
}

// ---------------------------------------------------------------- styles
let styled = false;
function injectStyle() {
  if (styled) return; styled = true;
  const st = document.createElement("style"); st.id = "deck-style";
  st.textContent = PROJECT_STYLE + DECK_STYLE + DECK_EXTRA.style;
  document.head.appendChild(st);
}
const DECK_STYLE = `
.deck { position: fixed; inset: 0; z-index: 60; pointer-events: none; color: var(--ink); }
.pres-si { position: fixed; inset: 0; z-index: 55; background: var(--sunken); }
.pres-brand { display: flex; align-items: center; gap: 10px; font: 700 20px var(--serif); letter-spacing: .5px; }
.pres-brand svg { width: 28px; height: 28px; color: var(--accent); }
.pres-veil { position: absolute; inset: 0; background: var(--page); opacity: 0; transition: opacity .45s ease; z-index: 5; }
.pres-veil.on { opacity: 1; }
@keyframes presbar { to { width: 100%; } }
.deck-top { position: absolute; top: 0; left: 0; right: 0; display: flex; align-items: center; gap: 24px; padding: 22px 36px; z-index: 3; }
.deck-prog { display: flex; gap: 5px; flex: 1; max-width: 620px; margin-left: auto; }
.deck-prog i { flex: 1; height: 3px; border-radius: 2px; background: color-mix(in srgb, var(--ink) 16%, transparent); overflow: hidden; }
.deck-prog i b { display: block; height: 100%; width: 0; background: var(--accent); }
.deck-prog i.done b, .deck-prog i.cur.manual b { width: 100%; }
.deck-prog i.cur:not(.manual) b { animation: presbar linear forwards; }
.deck-n { font: 600 13px var(--mono); color: var(--muted); min-width: 56px; text-align: right; }
.deck-fit { position: absolute; left: 50%; top: 50%; width: 1600px; height: 900px; transform: translate(-50%, -50%) scale(var(--k, 1)); }
.deck-slide { position: absolute; inset: 0; padding: 120px 110px 90px; background: radial-gradient(130% 110% at 20% 0%, var(--stage1), var(--page)); }
.deck-slide.sl-k-stage, .deck-slide.sl-k-silicon { background: none; padding: 0; }
body.deck-on:not(.deck-stage) #c-stage canvas { visibility: hidden; }
.sl-cap { position: absolute; left: 70px; bottom: 80px; width: 640px; padding: 30px 34px; border-radius: 22px;
  background: color-mix(in srgb, var(--surface) 90%, transparent); backdrop-filter: blur(12px); border: 1px solid var(--ring); box-shadow: var(--shadow); }
.sl-cap-print { position: static; width: auto; }
.sl-two-print { grid-template-columns: minmax(0, .9fr) minmax(0, 1.1fr) !important; }
.sl-kick { font: 600 14px var(--sans); letter-spacing: 2.4px; text-transform: uppercase; color: var(--accent); margin-bottom: 12px; }
.deck-slide h1 { font: 700 120px/1 var(--serif); letter-spacing: -2px; margin: 18px 0 22px; }
.deck-slide h2 { font: 700 54px/1.08 var(--serif); letter-spacing: -.6px; margin: 0 0 26px; max-width: 1180px; }
.sl-cap h2 { font-size: 40px; margin-bottom: 14px; }
.deck-slide h3 { font: 600 24px/1.2 var(--serif); margin: 0 0 10px; color: var(--ink); text-transform: none; letter-spacing: 0; }
.deck-slide p, .sl-list li { font: 400 22px/1.5 var(--sans); color: var(--ink2); margin: 0 0 16px; }
.sl-cap p { font-size: 19px; }
.sl-list { margin: 0; padding-left: 26px; } .sl-list li { margin-bottom: 10px; }
.sl-center { display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; height: 100%; }
.sl-logo { width: 110px; height: 110px; color: var(--accent); }
.sl-pulse { stroke-dasharray: 60; stroke-dashoffset: 60; animation: sldraw 1.6s .3s ease forwards; }
.pg .sl-pulse { stroke-dashoffset: 0; animation: none; }
@keyframes sldraw { to { stroke-dashoffset: 0; } }
.sl-lede { font-size: 28px !important; max-width: 1000px; }
.sl-chips { display: flex; gap: 14px; margin-top: 12px; flex-wrap: wrap; justify-content: center; }
.sl-chips span { font: 600 18px var(--sans); padding: 10px 20px; border-radius: 999px; border: 1px solid var(--ring2); background: var(--surface); }
.sl-two { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 70px; align-items: center; height: 100%; }
.sl-two-wide { grid-template-columns: minmax(0, .8fr) minmax(0, 1.2fr); gap: 50px; }
.sl-two-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 30px; }
.sl-three { display: grid; grid-template-columns: repeat(3, 1fr); gap: 28px; margin-top: 20px; }
.sl-four { display: grid; grid-template-columns: repeat(4, 1fr); gap: 22px; margin-top: 16px; }
.sl-card { background: var(--surface); border: 1px solid var(--ring); border-radius: 22px; padding: 30px 32px; box-shadow: var(--shadow); }
.sl-k { font: 600 14px var(--sans); letter-spacing: 1.3px; text-transform: uppercase; color: var(--muted); margin-bottom: 16px; }
.sl-foot { margin-top: 18px; font-size: 15px; color: var(--muted); display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.sl-bar { display: grid; grid-template-columns: 210px 1fr 110px; gap: 16px; align-items: center; padding: 9px 0; font: 500 19px var(--sans); }
.sl-bar-j { grid-template-columns: 220px 1fr 110px 220px; }
.sl-bar i { height: 18px; border-radius: 0 9px 9px 0; background: color-mix(in srgb, var(--ink) 30%, transparent); width: 0; animation: slgrow 1.3s var(--d, .5s) cubic-bezier(.2,.7,.2,1) forwards; }
.sl-bar.me i { background: var(--accent); } .sl-bar.me span, .sl-bar.me b { color: var(--accent); font-weight: 700; }
.sl-bar b { font: 600 20px var(--mono); text-align: right; } .sl-bar em { font-style: normal; }
@keyframes slgrow { to { width: var(--w); } }
.sl-hist .h-l { fill: color-mix(in srgb, var(--c) 18%, transparent); stroke: var(--c); stroke-width: 2.5; }
.sl-hist .h-t { font: 500 13px var(--mono); fill: var(--muted); }
.sl-pi { width: 60px; height: 60px; border-radius: 16px; background: var(--accent-soft); margin-bottom: 18px; position: relative; }
.sl-pi::after { position: absolute; inset: 0; display: grid; place-items: center; color: var(--accent); font: 700 26px var(--mono); }
.sl-pi-det::after { content: "⏱"; } .sl-pi-mem::after { content: "▦"; } .sl-pi-open::after { content: "{ }"; font-size: 22px; }
.sl-arch .pj-leg { display: none; }
.sl-svg { width: 100%; height: auto; display: block; }
.m-die { fill: color-mix(in srgb, var(--ink) 6%, transparent); stroke: var(--ring2); stroke-width: 2; }
.m-lbl { font: 600 14px var(--sans); fill: var(--muted); letter-spacing: 1px; text-transform: uppercase; }
.m-arr { fill: var(--s1); opacity: .9; } .m-pe { fill: rgba(255,255,255,.85); animation: pjpe 2s ease-in-out infinite; }
.m-sp { fill: var(--s3); } .m-dram { fill: var(--ink2); } .m-t { font: 700 15px var(--sans); fill: #fff; text-anchor: middle; }
.m-t2 { font-size: 20px; } .m-t3 { font: 500 12px var(--sans); }
.m-link { stroke: var(--accent); stroke-width: 4; stroke-dasharray: 8 7; animation: pjflow 1.2s linear infinite; }
.d-axis { stroke: var(--axis); stroke-width: 2; } .d-spread { fill: var(--s2); opacity: .8; }
.d-ideal { stroke: var(--s2); stroke-width: 3; } .d-bound { stroke: var(--accent); stroke-width: 4; }
.d-t { font: 600 16px var(--sans); fill: var(--ink2); } .d-tb { fill: var(--accent); }
.sl-ladder { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin-top: 10px; }
.sl-rung { display: grid; grid-template-columns: 44px 1fr; gap: 14px; background: var(--surface); border: 1px solid var(--ring); border-radius: 18px; padding: 20px 22px; box-shadow: var(--shadow); }
.sl-rung b { width: 40px; height: 40px; border-radius: 50%; border: 2px solid var(--accent); color: var(--accent); display: grid; place-items: center; font: 700 18px var(--serif); }
.sl-rung h3 { font-size: 20px; } .sl-rung p { font-size: 16px; margin: 0; }
.sl-rung span { grid-column: 2; font: 700 22px var(--serif); color: var(--ink); }
.sl-nums { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; }
.sl-nums-4 { grid-template-columns: repeat(4, 1fr); width: 100%; margin: 20px 0; text-align: left; }
.sl-num { padding: 22px 24px; display: flex; flex-direction: column; gap: 6px; }
.sl-big { font: 700 44px/1.05 var(--serif); letter-spacing: -.5px; } .sl-sub { font-size: 15px; color: var(--ink2); }
.sl-step-n, .sl-rd-n { font: 700 16px var(--mono); color: var(--accent); margin-bottom: 8px; }
.sl-step p, .sl-rd p { font-size: 17px; } .sl-step-v { font: 600 19px var(--sans); color: var(--ink); margin-top: 10px; }
.sl-yes { border-color: color-mix(in srgb, var(--good) 50%, var(--ring)); } .sl-no { border-color: color-mix(in srgb, var(--muted) 50%, var(--ring)); }
.sl-yes h3::before { content: "✓ "; color: var(--good); } .sl-no h3::before { content: "— "; color: var(--muted); }
.sl-road { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; }
.sl-rd { display: flex; flex-direction: column; } .sl-rd .pj-kind { margin-top: auto; align-self: flex-start; }
.sl-end { font-size: 84px !important; }
.sl-url { font: 500 20px var(--mono) !important; color: var(--muted) !important; }
.rv { opacity: 0; transform: translateY(18px); animation: slrv .8s var(--d, 0s) cubic-bezier(.2,.7,.2,1) forwards; }
@keyframes slrv { to { opacity: 1; transform: none; } }
.deck-notes { position: absolute; left: 50%; bottom: 18px; transform: translateX(-50%); width: min(1100px, 92vw); padding: 14px 18px; border-radius: 14px;
  background: color-mix(in srgb, var(--ink) 90%, transparent); color: var(--page); font: 400 16px/1.5 var(--sans); z-index: 4; }
.deck-help { position: absolute; left: 50%; bottom: 24px; transform: translateX(-50%); padding: 8px 16px; border-radius: 999px; background: var(--ink); color: var(--page); font: 500 14px var(--sans); z-index: 4; }
body.deck-on .stage-legend, body.deck-on .stage-pick, body.deck-on .stage-tip { display: none !important; }
.deck-menu { position: fixed; inset: 0; z-index: 90; background: color-mix(in srgb, var(--page) 70%, transparent); backdrop-filter: blur(6px); display: grid; place-items: center; }
.deck-menu-c { background: var(--surface); border: 1px solid var(--ring2); border-radius: 20px; padding: 24px; box-shadow: var(--shadow); display: grid; gap: 10px; width: min(460px, 92vw); }
.deck-menu-c h3 { margin: 0 0 6px; font: 700 22px var(--serif); }
.deck-menu-c .btn { display: flex; flex-direction: column; align-items: flex-start; gap: 2px; border-radius: 14px; padding: 12px 16px; text-align: left; font-size: 15px; white-space: normal; }
.deck-menu-c .btn span { font: 400 12.5px var(--sans); opacity: .8; }
.deck-menu-x { justify-self: end; flex-direction: row !important; }
.nw { padding: 24px 28px; font-family: var(--sans); }
.nw-top { display: flex; gap: 18px; align-items: baseline; font: 600 16px var(--mono); color: var(--muted); }
.nw-top b { color: var(--accent); font-size: 20px; }
.nw h2 { font: 700 30px var(--serif); margin: 14px 0; }
.nw-notes { font-size: 21px; line-height: 1.55; white-space: pre-wrap; }
.nw-next { margin-top: 22px; color: var(--muted); font-size: 16px; }
.nw-btns { margin-top: 22px; display: flex; gap: 10px; } .nw-btns .btn { font-size: 20px; padding: 10px 26px; }
body.deck-print { background: var(--page); margin: 0; }
body.deck-print > *:not(.pgs), body.nw-on > *:not(.nw-host) { display: none !important; }
.pgs { width: 1600px; }
.pg { width: 1600px; height: 900px; position: relative; overflow: hidden; page-break-after: always; break-after: page; }
.pg-in { position: absolute; inset: 0; }
.pg .rv { opacity: 1 !important; transform: none !important; animation: none !important; }
.pg .sl-bar i { animation: none !important; width: var(--w); }
.pg-f { position: absolute; left: 110px; right: 110px; bottom: 34px; display: flex; justify-content: space-between; font: 600 13px var(--mono); color: var(--muted); }
.sl-shot img { width: 100%; max-height: 620px; object-fit: contain; border-radius: 22px; box-shadow: var(--shadow); display: block; }
.pj-k-context { border-style: dashed; color: var(--s2); border-color: color-mix(in srgb, var(--s2) 50%, transparent); }
.sl-now { align-items: stretch; }
.sl-ok::before { content: "✓ "; color: var(--good); }
.sl-chk { display: grid; grid-template-columns: 28px 1fr auto; gap: 12px; align-items: center; padding: 12px 0; border-bottom: 1px solid var(--grid); }
.sl-chk:last-child { border-bottom: 0; }
.sl-chk i { font-style: normal; color: var(--good); font-weight: 700; font-size: 20px; }
.sl-chk b { display: block; font: 600 18px var(--sans); color: var(--ink); } .sl-chk span { font-size: 15px; color: var(--ink2); }
.sl-chk em { font-style: normal; display: flex; flex-direction: column; align-items: flex-end; gap: 4px; font: 700 20px var(--serif); color: var(--ink); white-space: nowrap; }
.sl-notyet { border-style: dashed; border-color: var(--ring2); display: flex; flex-direction: column; }
.sl-notyet h3::before { content: "○ "; color: var(--muted); }
.sl-badge { margin-top: auto; align-self: flex-start; font: 600 16px var(--sans); padding: 10px 18px; border-radius: 999px; background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent); }
.sl-flow { display: grid; grid-template-columns: 1fr 50px 1fr 50px 1fr; align-items: stretch; margin-top: 10px; }
.sl-fstep { display: flex; flex-direction: column; } .sl-fstep .pj-kind { margin-top: auto; align-self: flex-start; }
.sl-fstep p { font-size: 18px; }
.sl-arrow { display: grid; place-items: center; font: 700 34px var(--sans); color: var(--accent); }
.sl-goal { margin-top: 26px !important; font: 600 24px var(--serif) !important; color: var(--ink) !important; }
.sl-today { margin-top: 14px; padding-top: 12px; border-top: 1px dashed var(--ring2); font-size: 16px; color: var(--ink2); }
.sl-today b { color: var(--accent); }
.sl-pillar p { font-size: 19px; }
.sl-grid4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; }
.sl-why p { font-size: 17px; }
.sl-why-i { width: 52px; height: 52px; border-radius: 14px; background: var(--accent-soft); margin-bottom: 14px; position: relative; }
.sl-why-i::after { position: absolute; inset: 0; display: grid; place-items: center; color: var(--accent); font: 700 22px var(--mono); }
.sl-why-mem::after { content: "▤"; } .sl-why-edge::after { content: "◉"; } .sl-why-safety::after { content: "⚑"; } .sl-why-sov::after { content: "◆"; }
.sl-table table { width: 100%; border-collapse: collapse; }
.sl-table th, .sl-table td { text-align: left; padding: 11px 12px; border-bottom: 1px solid var(--grid); font: 400 16px/1.35 var(--sans); color: var(--ink2); vertical-align: top; }
.sl-table thead th { font: 600 13px var(--sans); letter-spacing: 1px; text-transform: uppercase; color: var(--muted); }
.sl-table tbody th { font: 600 18px var(--serif); color: var(--ink); white-space: nowrap; }
.sl-table tr.me th, .sl-table tr.me td { color: var(--accent); background: var(--accent-soft); }
.sl-table tr.me td { font-weight: 600; }
.sl-table tbody tr { opacity: 1; }
.sl-map .mp-ax { stroke: var(--axis); stroke-width: 2; }
.sl-map .mp-l { font: 600 13px var(--sans); fill: var(--muted); letter-spacing: .5px; text-transform: uppercase; }
.sl-map .mp-p circle { fill: color-mix(in srgb, var(--ink) 35%, transparent); } .sl-map .mp-p text { font: 600 15px var(--sans); fill: var(--ink2); }
.sl-map .mp-me circle { fill: var(--accent); stroke: var(--page); stroke-width: 3; } .sl-map .mp-me text { font: 700 15px var(--sans); fill: var(--accent); }
.sl-map .mp-fut circle { fill: none; stroke: var(--accent); stroke-width: 3; stroke-dasharray: 4 3; }
.sl-map .mp-path { fill: none; stroke: var(--accent); stroke-width: 2.5; stroke-dasharray: 7 6; animation: pjflow 1.4s linear infinite; }
.sl-bits { display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; }
.sl-bit { display: flex; flex-direction: column; } .sl-bit .pj-kind { margin-top: auto; align-self: flex-start; }
.sl-bit p { font-size: 17px; }
.sl-bit-w { font: 700 46px/1 var(--serif); color: var(--accent); margin-bottom: 10px; }
.sl-bit-int8 { border-color: color-mix(in srgb, var(--good) 45%, var(--ring)); }
.sl-comp { margin-top: 20px; font-size: 19px; color: var(--ink2); } .sl-comp b { color: var(--ink); }
.sl-stairs { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; align-items: end; height: 520px; }
.sl-stair { position: relative; background: var(--surface); border: 1px solid var(--ring); border-radius: 20px; padding: 22px 22px 20px;
  box-shadow: var(--shadow); height: calc(250px + var(--i) * 80px); display: flex; flex-direction: column; opacity: .25;
  animation: slstair .7s var(--d) ease forwards; }
@keyframes slstair { to { opacity: 1; } }
.sl-stair p { font-size: 16px; } .sl-stair .pj-kind { margin-top: auto; align-self: flex-start; }
.sl-stair-h { font: 600 12px var(--sans); letter-spacing: 1.4px; text-transform: uppercase; color: var(--muted); margin-bottom: 6px; }
.sl-stair.here { border: 2px solid var(--accent); box-shadow: 0 0 0 6px var(--accent-soft), var(--shadow); }
.sl-here { position: absolute; top: -15px; left: 20px; background: var(--accent); color: #fff; font: 700 13px var(--sans); letter-spacing: 1px;
  text-transform: uppercase; padding: 5px 12px; border-radius: 999px; animation: slhere 1.8s ease-in-out infinite; }
@keyframes slhere { 50% { box-shadow: 0 0 0 8px var(--accent-soft); } }
.sl-side p { font-size: 17px; }
.pg .sl-stair { opacity: 1; animation: none; } .pg .sl-here { animation: none; }
@page { size: 1600px 900px; margin: 0; }
@media print { html, body { background: var(--page) !important; -webkit-print-color-adjust: exact; print-color-adjust: exact; } }
`;

// ---------------------------------------------------------------- entry by URL
// ?present=1 is started by index.html; the other modes from here.
const q = /[?&]present=(\w+)/.exec(location.search)?.[1];
if (q === "notes") { if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", notesWindow); else notesWindow(); }
else if (q === "print") setTimeout(() => printDeck(), 300);
else if (q === "auto" || q === "manual") setTimeout(() => startPresentation(q), 1200);
