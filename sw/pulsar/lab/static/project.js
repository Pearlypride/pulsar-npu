// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// "Проект / Project" (stage 7e): everything PULSAR did on one page.
//   key numbers       live from the Lab's sections, each with its kind (measured / simulated /
//                     prediction / estimate / sign-off)
//   stages 0 -> 8     the result of each stage; dates from the stage commits
//   architecture      an interactive block diagram: click a block for what it does, with a
//                     link to the 3D chip
//   verification      golden model -> model = RTL -> mutants -> CI -> XSIM with the real DDR4
//                     controller -> sign-off
//   path              code -> FPGA (open toolchain) -> cloud (AWS F2) -> silicon (sky130)
// Texts are in /static/i18n/project.js (RU / EN); numbers come from the data, never typed in.

const {t, fmt, fmtFixed, fmtDate} = window.PULSAR_I18N;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const S = () => (window.__labState?.() || {});

// kinds of numbers, shown as a small tag under every figure
export const KINDS = ["measured", "simulated", "rtl", "prediction", "estimate", "sta", "signoff", "plan", "context"];
export const kindTag = (k) => `<span class="pj-kind pj-k-${k}">${esc(t("project.kind." + k))}</span>`;

const STAGES = [
  {n: "0", re: /^Stage 0\b/, adr: [1, 2]},
  {n: "1", re: /^Stage 1\b/, adr: []},
  {n: "2", re: /^Stage 2\b/, adr: [3, 4, 5]},
  {n: "3", re: /^Stage 3\b/, adr: [6, 7, 8, 9]},
  {n: "4", re: /^Stage 4\b/, adr: [10, 11]},
  {n: "5", re: /^Stage 5\b/, adr: [12, 13, 14]},
  {n: "6", re: /^Stage 6\b/, adr: [15]},
  {n: "7", re: /^Stage 7:/, adr: [16, 17, 18, 19]},
  {n: "7bc", re: /^Stage 7[bc]/, adr: [20]},
  {n: "7de", re: /stage 7d/i, adr: []},
  {n: "8", re: /^Stage 8/, adr: [21]},
];

// block diagram: id, x, y, w, h (viewBox 1000 x 560), colour token
const BLOCKS = [
  {id: "host", x: 30, y: 40, w: 180, h: 80, c: "#7d766b"},
  {id: "dram", x: 30, y: 300, w: 180, h: 80, c: "#4a4540"},
  {id: "ctrl", x: 270, y: 40, w: 190, h: 80, c: "#7d766b"},
  {id: "dma", x: 270, y: 300, w: 190, h: 80, c: "--s4"},
  {id: "wbuf", x: 560, y: 60, w: 230, h: 48, c: "--s3"},
  {id: "abuf", x: 500, y: 128, w: 44, h: 222, c: "--s3"},
  {id: "array", x: 560, y: 128, w: 230, h: 222, c: "--s1"},
  {id: "acc", x: 560, y: 368, w: 230, h: 44, c: "--s1"},
  {id: "post", x: 560, y: 430, w: 230, h: 54, c: "--s2"},
  {id: "pbuf", x: 820, y: 368, w: 150, h: 44, c: "--s3"},
  {id: "obuf", x: 820, y: 430, w: 150, h: 54, c: "--s3"},
];
const WIRES = [   // from, to, path (viewBox coords), kind: ctl | data
  ["host", "ctrl", "M210 80 H270", "ctl"],
  ["ctrl", "dma", "M365 120 V300", "ctl"],
  ["ctrl", "array", "M460 80 H520 V128", "ctl"],
  ["dram", "dma", "M210 340 H270", "data"],
  ["dma", "wbuf", "M460 320 H480 V84 H560", "data"],
  ["dma", "abuf", "M460 340 H490 V240 H500", "data"],
  ["dma", "pbuf", "M365 380 V520 H895 V412", "data"],
  ["wbuf", "array", "M675 108 V128", "data"],
  ["abuf", "array", "M544 240 H560", "data"],
  ["array", "acc", "M675 350 V368", "data"],
  ["acc", "post", "M675 412 V430", "data"],
  ["pbuf", "post", "M820 390 H805 V457 H790", "data"],
  ["post", "obuf", "M790 470 H820", "data"],
  ["obuf", "dma", "M895 484 V540 H330 V380", "data"],
];

function numbers() {
  const s = S(), sc = s.showcase || {}, m = (s.metrics || {}).current || {}, out = [];
  const mv = s.model_vs_rtl || [];
  const eq = mv.reduce((a, r) => a + (r.equal || 0), 0), wm = mv.reduce((a, r) => a + (r.with_model || 0), 0);
  if (wm) out.push({k: "rtl", big: `${fmt(eq)}/${fmt(wm)}`, label: t("project.num.mvr"), sub: t("project.num.mvr_sub")});
  const pj = (sc.jitter || []).find((x) => x.label === "PULSAR"), gpu = (sc.jitter || []).find((x) => x.label === "GPU");
  if (pj && gpu) out.push({k: "simulated", big: `${fmt(gpu.J / pj.J)}×`, label: t("project.num.jitter"),
    sub: t("project.num.jitter_sub", {p: fmtFixed(pj.J, 4), g: fmtFixed(gpu.J, 2)}), note: t("project.num.jitter_note")});
  if (sc.wcet) out.push({k: "prediction", big: t("project.unit.us", {n: fmt(sc.wcet.us)}), label: t("project.num.wcet"), sub: t("project.num.wcet_sub")});
  if (m.mnist_acc?.value != null) out.push({k: "simulated", big: t("project.unit.pct", {n: fmtFixed(m.mnist_acc.value, 1)}), label: t("project.num.acc"), sub: t("project.num.acc_sub")});
  if (m.resnet_cycles?.value != null) out.push({k: "rtl", big: fmt(m.resnet_cycles.value), label: t("project.num.resnet"), sub: t("project.num.resnet_sub")});
  if (sc.f2) out.push({k: "prediction", big: t("project.unit.ms", {n: fmtFixed(sc.f2.ms[0], 1)}), label: t("project.num.f2"), sub: t("project.num.f2_sub", {b: fmtFixed(sc.f2.bound_ms, 1)})});
  const f2b = f2Build();
  if (f2b?.wns != null) out.push({k: "sta", big: t("project.unit.mhz", {n: 250}), label: t("project.num.timing"), sub: t("project.num.timing_sub", {w: fmtFixed(f2b.wns, 3)}), note: t("project.num.timing_note")});
  if (sc.silicon) out.push({k: "signoff", big: fmt(sc.silicon.drc + sc.silicon.lvs), label: t("project.num.drc"), sub: t("project.num.drc_sub", {n: sc.silicon.runs})});
  if (m.mnist_energy?.value != null) out.push({k: "estimate", big: t("project.unit.uj", {n: fmtFixed(m.mnist_energy.value, 0)}), label: t("project.num.energy"), sub: t("project.num.energy_sub")});
  return out;
}

function f2Build() {
  const b = (S().builds || []).find((x) => x.dir === "build/f2/n16");
  if (!b) return null;
  const v = b.vivado || {}, tm = v.timing || [], last = tm[tm.length - 1];
  return {wns: v.timing_report?.wns ?? last?.wns, done: v.record?.state === "done", xsim: b.xsim};
}
function qmtechFmax() {
  const b = (S().builds || []).find((x) => x.name === "pulsar" && x.nextpnr?.fmax_post?.length);
  if (!b) return null;
  const c = b.nextpnr.fmax_post.reduce((a, x) => (x.mhz / x.target < a.mhz / a.target ? x : a));
  return c;
}

function stageDates() {
  const cs = (S().timeline || {}).commits || [];
  const out = {};
  for (const st of STAGES) {
    const hit = cs.filter((c) => st.re.test(c.subject)).sort((a, b) => a.time - b.time)[0];
    if (hit) out[st.n] = hit.time;
  }
  return out;
}

function render(root) {
  const s = S(), dates = stageDates(), m = (s.metrics || {}).current || {};
  const vals = {acc: m.mnist_acc?.value != null ? fmtFixed(m.mnist_acc.value, 1) : "—",
    spread: m.mnist_spread?.value != null ? fmtFixed(m.mnist_spread.value, 2) : "—",
    resnet: m.resnet_cycles?.value != null ? fmt(m.resnet_cycles.value) : "—"};
  const f2b = f2Build(), qm = qmtechFmax(), sc = s.showcase || {};
  const mv = s.model_vs_rtl || [];
  const eq = mv.reduce((a, r) => a + (r.equal || 0), 0), wm = mv.reduce((a, r) => a + (r.with_model || 0), 0);
  const big300 = mv.reduce((a, r) => (r.with_model > (a?.with_model || 0) ? r : a), null);
  const ci = s.ci || {}, ciNums = (ci.pytest || []).map((l) => +((/(\d+) passed/.exec(l) || [])[1] || 0));
  const xs = f2b?.xsim, ol = (s.openlane || {}).runs || [], top = ol.find((r) => r.design === "top4");
  const topInst = top?.metrics?.find?.(([k]) => /экземпляр|instances/i.test(k))?.[1];
  const evo = s.evolution?.points?.[s.evolution.points.length - 1]?.arch;

  root.innerHTML = `
  <section class="pj-hero">
    <div class="tag">${esc(t("project.eyebrow"))}</div>
    <h1>${esc(t("project.title"))}</h1>
    <p class="sub">${esc(t("project.lede"))}</p>
  </section>

  <section><h2>${esc(t("project.h.numbers"))} <span class="ii" tabindex="0" data-tip="${esc(t("project.tip.kinds"))}">i</span></h2>
    <div class="pj-nums">${numbers().map((x) => `<div class="card pj-num"><div class="pj-num-l">${esc(x.label)}</div>
      <div class="big">${esc(x.big)}</div><div class="sub">${esc(x.sub)}</div>
      <div class="pj-num-f">${kindTag(x.k)}${x.note ? `<span class="ii" tabindex="0" data-tip="${esc(x.note)}">i</span>` : ""}</div></div>`).join("")}</div>
    <p class="sub pj-honest">${esc(t("project.honest_speed"))}</p>
  </section>

  <section><h2>${esc(t("project.h.stages"))}</h2>
    <div class="pj-tl">${STAGES.map((st) => `<div class="pj-st">
      <div class="pj-st-n">${esc(t("project.stage.label", {n: st.n.replace("bc", "b–c").replace("de", "d–e")}))}</div>
      <div class="pj-st-d">${dates[st.n] ? esc(fmtDate(dates[st.n], {day: "numeric", month: "short"})) : ""}</div>
      <h3>${esc(t(`project.stage.${st.n}.t`))}</h3>
      <p>${esc(t(`project.stage.${st.n}.r`, vals))}</p>
      ${st.adr.length ? `<div class="pj-adr">${st.adr.map((a) => `<span>ADR-${String(a).padStart(4, "0")}</span>`).join("")}</div>` : ""}</div>`).join("")}</div>
  </section>

  <section><h2>${esc(t("project.h.arch"))}</h2>
    <div class="pj-arch"><div class="card pj-arch-d">${archSvg()}</div>
      <div class="card pj-arch-p" id="pj-arch-p"></div></div>
  </section>

  <section><h2>${esc(t("project.h.verif"))}</h2>
    <div class="pj-ver">
      ${verRow(1, "golden", t("project.ver.golden.v", {acc: vals.acc}), "rtl")}
      ${verRow(2, "mvr", wm ? `${fmt(eq)}/${fmt(wm)}` : "—", "rtl", big300 ? t("project.ver.mvr.n", {n: fmt(big300.with_model), net: big300.net}) : "")}
      ${verRow(3, "mutants", t("project.ver.mutants.v"), "rtl")}
      ${verRow(4, "ci", ciNums.length ? ciNums.map((n) => fmt(n)).join(" + ") : "—", "rtl", ci.state ? t("project.ver.ci.state." + (ci.state === "passed" ? "ok" : "other")) : "")}
      ${verRow(5, "xsim", xs?.cycles?.length ? xs.cycles.map((c) => fmt(c)).join(" · ") : "—", "simulated", xs?.result ? t("project.ver.xsim.res", {r: xs.result}) : "")}
      ${verRow(6, "signoff", sc.silicon ? t("project.ver.signoff.v", {n: sc.silicon.drc + sc.silicon.lvs}) : "—", "signoff")}
    </div>
  </section>

  <section><h2>${esc(t("project.h.path"))}</h2>
    <div class="pj-path">
      ${pathCard("code", evo ? t("project.path.code.v", {l: fmt(evo.counts?.rtl_lines), t: fmt(evo.counts?.tests), a: fmt(evo.counts?.adrs)}) : "—", "rtl")}
      ${pathCard("fpga", qm ? t("project.path.fpga.v", {f: fmtFixed(qm.mhz, 1), g: fmt(qm.target)}) : "—", "sta")}
      ${pathCard("cloud", f2b?.wns != null ? t("project.path.cloud.v", {w: fmtFixed(f2b.wns, 3)}) : "—", "sta")}
      ${pathCard("silicon", topInst ? t("project.path.silicon.v", {i: fmt(topInst)}) : "—", "signoff")}
    </div>
  </section>`;
  wireArch(root);
}

function verRow(i, key, value, kind, extra = "") {
  return `<div class="card pj-ver-r"><div class="pj-ver-i">${i}</div>
    <div class="pj-ver-t"><h3>${esc(t(`project.ver.${key}.t`))}</h3><p class="sub">${esc(t(`project.ver.${key}.d`))}</p></div>
    <div class="pj-ver-v"><div class="big">${esc(value)}</div>${extra ? `<div class="sub">${esc(extra)}</div>` : ""}${kindTag(kind)}</div></div>`;
}
function pathCard(key, value, kind) {
  return `<div class="card pj-path-c"><div class="pj-path-ic pj-ic-${key}"></div><h3>${esc(t(`project.path.${key}.t`))}</h3>
    <p class="sub">${esc(t(`project.path.${key}.d`))}</p><div class="pj-path-v">${esc(value)}</div>${kindTag(kind)}</div>`;
}

function archSvg() {
  const css = (v) => `var(${v})`;
  const wires = WIRES.map(([a, b, d, k]) => `<path class="pj-w pj-w-${k}" data-a="${a}" data-b="${b}" d="${d}"/>`).join("");
  const blocks = BLOCKS.map((b) => {
    const grid = b.id === "array" ? Array.from({length: 7}, (_, r) => Array.from({length: 8}, (_, c) =>
      `<rect x="${b.x + 14 + c * 26.5}" y="${b.y + 12 + r * 24}" width="20" height="18" rx="3" class="pj-pe" style="animation-delay:${(r + c) * 0.08}s"/>`).join("")).join("") : "";
    const vertical = b.h > b.w * 2, ty = b.id === "array" ? b.y + b.h - 18 : b.y + b.h / 2;
    return `<g class="pj-b" data-id="${b.id}" tabindex="0" role="button" aria-label="${esc(t(`project.arch.${b.id}.t`))}">
      <rect x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="12" fill="${b.c.startsWith("#") ? b.c : css(b.c)}" class="pj-b-r"/>
      ${grid}
      <text x="${b.x + b.w / 2}" y="${ty}" ${vertical ? `transform="rotate(-90 ${b.x + b.w / 2} ${b.y + b.h / 2})"` : ""} class="pj-b-t">${esc(t(`project.arch.${b.id}.s`))}</text></g>`;
  }).join("");
  return `<svg viewBox="0 0 1000 560" class="pj-svg" role="img" aria-label="${esc(t("project.h.arch"))}">
    <defs><marker id="pj-ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" class="pj-ah"/></marker></defs>
    ${wires}${blocks}</svg>
    <div class="legend pj-leg"><span><i class="pj-li-data"></i>${esc(t("project.arch.leg.data"))}</span><span><i class="pj-li-ctl"></i>${esc(t("project.arch.leg.ctl"))}</span><span class="muted">${esc(t("project.arch.leg.click"))}</span></div>`;
}

function wireArch(root) {
  const panel = root.querySelector("#pj-arch-p");
  const show = (id) => {
    root.querySelectorAll(".pj-b").forEach((g) => g.classList.toggle("on", g.dataset.id === id));
    root.querySelectorAll(".pj-w").forEach((w) => w.classList.toggle("on", w.dataset.a === id || w.dataset.b === id));
    const adr = t(`project.arch.${id}.adr`);
    panel.innerHTML = `<div class="tag">${esc(t("project.arch.block"))}</div><h3 class="pj-p-t">${esc(t(`project.arch.${id}.t`))}</h3>
      <p>${esc(t(`project.arch.${id}.d`))}</p>${adr && adr !== `project.arch.${id}.adr` ? `<div class="pj-adr"><span>${esc(adr)}</span></div>` : ""}
      ${id !== "host" ? `<button class="btn primary pj-3d">${esc(t("project.arch.open3d"))}</button>` : ""}`;
    panel.querySelector(".pj-3d")?.addEventListener("click", () => {
      document.querySelector('#top-tabs button[data-tab="chip"]').click();
      setTimeout(() => window.__chip?.setMode?.("stream"), 300);
    });
  };
  root.querySelectorAll(".pj-b").forEach((g) => {
    g.addEventListener("click", () => show(g.dataset.id));
    g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show(g.dataset.id); } });
  });
  show("array");
}

const STYLE = `
.pj-hero { margin: 6px 0 30px; }
.pj-hero h1 { font: 700 44px/1.05 var(--serif); margin: 8px 0 10px; letter-spacing: -.5px; }
.pj-hero p { max-width: 70ch; font-size: 15px; margin: 0; }
.pj-nums { display: grid; gap: var(--gap); grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); }
.pj-num { display: flex; flex-direction: column; gap: 4px; }
.pj-num-l { font: 600 12px var(--sans); color: var(--muted); text-transform: uppercase; letter-spacing: .8px; min-height: 2.6em; }
.pj-num-f { margin-top: auto; padding-top: 8px; display: flex; align-items: center; gap: 4px; }
.pj-honest { margin-top: 12px; max-width: 90ch; }
.pj-kind { display: inline-block; font: 600 10.5px var(--sans); letter-spacing: .6px; text-transform: uppercase; padding: 2px 8px;
  border-radius: 999px; border: 1px solid var(--ring2); color: var(--ink2); background: var(--raised); white-space: nowrap; }
.pj-k-measured { border-color: color-mix(in srgb, var(--good) 55%, transparent); color: var(--good); }
.pj-k-simulated, .pj-k-rtl { border-color: color-mix(in srgb, var(--s2) 55%, transparent); color: var(--s2); }
.pj-k-prediction { border-color: color-mix(in srgb, var(--accent) 55%, transparent); color: var(--accent); }
.pj-k-estimate { border-color: color-mix(in srgb, var(--warn) 60%, transparent); color: var(--warn); }
.pj-k-sta { border-color: color-mix(in srgb, var(--s4) 55%, transparent); color: var(--s4); }
.pj-k-signoff { border-color: color-mix(in srgb, var(--s3) 55%, transparent); color: var(--s3); }
.pj-k-plan { border-style: dashed; color: var(--muted); }
.pj-tl { display: grid; grid-auto-flow: column; grid-auto-columns: minmax(230px, 1fr); gap: 14px; overflow-x: auto; padding: 6px 2px 14px;
  scroll-snap-type: x proximity; position: relative; }
.pj-st { position: relative; background: var(--surface); border: 1px solid var(--ring); border-radius: var(--r); padding: 16px 16px 14px;
  box-shadow: var(--shadow); scroll-snap-align: start; }
.pj-st::before { content: ""; position: absolute; left: 16px; top: -1px; width: 36px; height: 3px; border-radius: 0 0 3px 3px; background: var(--accent); }
.pj-st-n { font: 600 12px var(--mono); color: var(--accent); letter-spacing: 1px; }
.pj-st-d { font-size: 12px; color: var(--muted); min-height: 1.2em; }
.pj-st h3 { font: 600 17px/1.25 var(--serif); margin: 6px 0; color: var(--ink); text-transform: none; letter-spacing: 0; }
.pj-st p { margin: 0; font-size: 13.5px; color: var(--ink2); }
.pj-adr { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 10px; }
.pj-adr span { font: 500 11px var(--mono); color: var(--muted); border: 1px solid var(--ring); border-radius: 6px; padding: 1px 6px; }
.pj-arch { display: grid; grid-template-columns: minmax(0, 1.9fr) minmax(260px, 1fr); gap: var(--gap); align-items: start; }
@media (max-width: 1000px) { .pj-arch { grid-template-columns: 1fr; } }
.pj-svg { width: 100%; height: auto; display: block; }
.pj-b { cursor: pointer; outline: none; }
.pj-b-r { opacity: .9; transition: opacity .2s, filter .2s; stroke: transparent; stroke-width: 3; }
.pj-b:hover .pj-b-r, .pj-b:focus .pj-b-r { opacity: 1; filter: brightness(1.06); }
.pj-b.on .pj-b-r { opacity: 1; stroke: var(--ink); }
.pj-b-t { fill: #fff; font: 600 15px var(--sans); text-anchor: middle; dominant-baseline: central; pointer-events: none; paint-order: stroke; stroke: rgba(0,0,0,.18); stroke-width: 3px; }
.pj-pe { fill: rgba(255,255,255,.82); animation: pjpe 2.4s ease-in-out infinite; }
@keyframes pjpe { 50% { fill: rgba(255,255,255,.45); } }
.pj-w { fill: none; stroke-width: 2.5; marker-end: url(#pj-ah); opacity: .55; transition: opacity .2s, stroke-width .2s; }
.pj-w-data { stroke: var(--accent); stroke-dasharray: 7 6; animation: pjflow 1.2s linear infinite; }
.pj-w-ctl { stroke: var(--muted); stroke-dasharray: 2 5; }
.pj-w.on { opacity: 1; stroke-width: 3.5; }
.pj-ah { fill: var(--muted); }
@keyframes pjflow { to { stroke-dashoffset: -13; } }
.pj-leg i { height: 3px; }
.pj-li-data { background: var(--accent); } .pj-li-ctl { background: var(--muted); }
.pj-arch-p h3.pj-p-t { font: 600 22px var(--serif); color: var(--ink); text-transform: none; letter-spacing: 0; margin: 6px 0 8px; }
.pj-arch-p p { font-size: 14px; color: var(--ink2); }
.pj-ver { display: grid; gap: 10px; }
.pj-ver-r { display: grid; grid-template-columns: 44px minmax(0, 1fr) minmax(170px, auto); gap: 16px; align-items: center; }
.pj-ver-i { width: 36px; height: 36px; border-radius: 50%; display: grid; place-items: center; font: 700 16px var(--serif);
  color: var(--accent); border: 2px solid var(--accent); }
.pj-ver-t h3 { margin: 0 0 2px; color: var(--ink); font: 600 15px var(--sans); text-transform: none; letter-spacing: 0; }
.pj-ver-t p { margin: 0; }
.pj-ver-v { text-align: right; display: flex; flex-direction: column; align-items: flex-end; gap: 4px; }
.pj-ver-v .big { font-size: 24px; }
@media (max-width: 700px) { .pj-ver-r { grid-template-columns: 36px 1fr; } .pj-ver-v { grid-column: 2; align-items: flex-start; text-align: left; } }
.pj-path { display: grid; gap: var(--gap); grid-template-columns: repeat(4, minmax(0, 1fr)); counter-reset: pj; }
@media (max-width: 1000px) { .pj-path { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 600px) { .pj-path { grid-template-columns: 1fr; } }
.pj-path-c { position: relative; display: flex; flex-direction: column; gap: 6px; }
.pj-path-c:not(:last-child)::after { content: "→"; position: absolute; right: -14px; top: 40%; color: var(--accent); font-size: 20px; }
@media (max-width: 1000px) { .pj-path-c::after { display: none; } }
.pj-path-c h3 { margin: 0; color: var(--ink); font: 600 17px var(--serif); text-transform: none; letter-spacing: 0; }
.pj-path-v { font: 600 15px var(--sans); color: var(--ink); margin-top: auto; }
.pj-path-ic { width: 40px; height: 40px; border-radius: 12px; background: var(--accent-soft); position: relative; }
.pj-path-ic::after { position: absolute; inset: 0; display: grid; place-items: center; color: var(--accent); font: 700 18px var(--mono); }
.pj-ic-code::after { content: "</>"; font-size: 13px; } .pj-ic-fpga::after { content: "▦"; } .pj-ic-cloud::after { content: "☁"; } .pj-ic-silicon::after { content: "◈"; }
`;

export {archSvg, wireArch, numbers, f2Build, STYLE as PROJECT_STYLE};
export function mountProject(root) {
  if (!document.getElementById("pj-style")) {
    const st = document.createElement("style"); st.id = "pj-style"; st.textContent = STYLE; document.head.appendChild(st);
  }
  const draw = () => render(root);
  draw();
  // re-render when the sections it reads arrive or change (cheap; no animation state lost
  // except the selected block, which is re-selected)
  let last = "";
  setInterval(() => {
    const s = S(), sig = JSON.stringify([s.showcase, (s.model_vs_rtl || []).length, (s.metrics || {}).current ? 1 : 0,
      (s.timeline || {}).commits?.length, (s.builds || []).length, (s.ci || {}).state, (s.openlane || {}).runs?.length, s.evolution ? 1 : 0]);
    if (sig !== last) { last = sig; const sel = root.querySelector(".pj-b.on")?.dataset.id; draw(); if (sel) root.querySelector(`.pj-b[data-id="${sel}"]`)?.dispatchEvent(new Event("click")); }
  }, 1500);
}
