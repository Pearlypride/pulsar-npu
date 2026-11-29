// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// "Презентация": one button -> fullscreen, hidden cursor, an automatic tour of the Chip views
// with smooth transitions and short captions, ending on a slide of key numbers. Everything
// shown is the Lab's live data; every number carries its kind (measured / simulated /
// prediction). Keys: Esc - leave, → / ← - next / previous, space - pause.

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmt = (n, d = 0) => n == null ? "—" : Number(n).toLocaleString("ru-RU", {maximumFractionDigits: d, minimumFractionDigits: d});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const KIND = {measured: "измерение", simulated: "симуляция", prediction: "предсказание модели", signoff: "проверки OpenLane"};

const STEPS = [
  {key: "evo", title: "Эволюция", sub: "От пустого репозитория до массива 16×16: каждая точка — архитектура своего коммита", dur: 24000},
  {key: "layers", title: "Сборка по слоям", sub: "Синтез, размещение, трассировка и тайминг настоящей сборки FPGA", dur: 17000},
  {key: "stream", title: "Поток: MNIST", sub: "Картинки проходят через модель чипа такт за тактом: данные, веса, результат", dur: 22000},
  {key: "bench", title: "Виртуальный стенд", sub: "Осциллограф и логический анализатор шины AXI по прогону RTL", dur: 15000},
  {key: "silicon", title: "Кремний", sub: "Топология SkyWater 130 нм из OpenLane — пролёт сквозь слои", dur: 26000},
  {key: "final", title: "PULSAR", sub: "", dur: 22000},
];

let run = null;           // the running tour: {i, paused, stop, timer}

function overlay() {
  let o = $("pres");
  if (o) return o;
  o = document.createElement("div");
  o.id = "pres"; o.className = "pres";
  o.innerHTML = `
    <div class="pres-top"><div class="pres-brand"><svg viewBox="0 0 32 32" fill="none"><rect x="3" y="3" width="26" height="26" rx="7" stroke="currentColor" stroke-width="2.2"/>
      <path d="M7 17h5l2.2-6 3.6 11 2.4-7.5L21.4 17H25" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>PULSAR</div>
      <div class="pres-steps">${STEPS.map((s, i) => `<i data-i="${i}"><b></b></i>`).join("")}</div></div>
    <div class="pres-cap" id="pres-cap"><div class="pres-n" id="pres-n"></div><h1 id="pres-title"></h1><p id="pres-sub"></p></div>
    <div class="pres-final" id="pres-final" hidden></div>
    <div class="pres-veil" id="pres-veil"></div>`;
  document.body.appendChild(o);
  return o;
}

function caption(i) {
  const s = STEPS[i], cap = $("pres-cap");
  cap.classList.remove("in");
  setTimeout(() => {
    $("pres-n").textContent = s.key === "final" ? "" : `${String(i + 1).padStart(2, "0")} / ${String(STEPS.length - 1).padStart(2, "0")}`;
    $("pres-title").textContent = s.key === "final" ? "" : s.title;
    $("pres-sub").textContent = s.sub;
    if (s.key !== "final") cap.classList.add("in");
  }, 350);
  document.querySelectorAll(".pres-steps i").forEach((el, k) => {
    el.classList.toggle("done", k < i); el.classList.toggle("cur", k === i);
    el.querySelector("b").style.animationDuration = `${s.dur}ms`;
  });
}

async function veil(on) { $("pres-veil").classList.toggle("on", on); await sleep(on ? 520 : 50); }

// Smoothly move a camera parameter (the renderer eases on top of it).
function tween(obj, key, to, ms) {
  const from = obj[key], t0 = performance.now();
  return new Promise((res) => {
    const f = () => { const u = Math.min(1, (performance.now() - t0) / ms), e = u < 0.5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2;
      obj[key] = from + (to - from) * e; if (u < 1 && run) requestAnimationFrame(f); else res(); };
    requestAnimationFrame(f);
  });
}

let si = null;     // deep-zoom silicon viewer (silicon2d.js), when present
async function siliconStep(api, dur) {
  const runs = await fetch("/api/silicon/runs").then((r) => r.json()).catch(() => ({runs: []}));
  const done = (runs.runs || []).filter((r) => r.done);
  const pick = done.find((r) => r.design === "top4") || done.find((r) => r.design === "array4") || done[0];
  try {
    const mod = await import("/static/silicon2d.js");
    if (!pick || !mod.mountSiliconViewer) throw new Error("no viewer");
    const host = document.createElement("div"); host.id = "pres-si"; host.className = "pres-si";
    document.body.appendChild(host);
    si = mod.mountSiliconViewer(host, {run: pick.path, theme: document.documentElement.dataset.theme});
    await sleep(600); await veil(false);
    si.flyThrough(Math.max(8, dur / 1000 - 2)).catch(() => {});
    return true;
  } catch (e) {
    api.setMode("silicon"); api.C.spin = 0.05;      // 3D layers of the GDS as a fallback
    await sleep(1500); await veil(false);
    tween(api.cam, "phi", 0.55, dur * 0.4).then(() => tween(api.cam, "r", Math.max(20, api.cam.r * 0.45), dur * 0.45));
    return false;
  }
}

function finalSlide(sc) {
  const f = $("pres-final"), j = (sc?.jitter || []);
  const pulsar = j.find((x) => x.label === "PULSAR"), gpu = j.find((x) => x.label === "GPU"), cpu = j.find((x) => x.label === "CPU");
  const maxJ = Math.max(...j.map((x) => x.J), 1e-6), minJ = Math.min(...j.map((x) => x.J));
  const lg = (v) => Math.log10(v / minJ) / Math.log10(maxJ / minJ || 10);
  const bars = j.slice().sort((a, b) => b.J - a.J).map((x) => `
    <div class="pf-bar ${x.label === "PULSAR" ? "me" : ""}"><span>${esc(x.label)}</span>
      <i style="--w:${(6 + 94 * lg(x.J)).toFixed(1)}%"></i><b>${fmt(x.J, x.J < 0.01 ? 4 : x.J < 10 ? 2 : 1)}</b><em>${KIND[x.kind] || x.kind}</em></div>`).join("");
  const cards = [];
  if (pulsar && gpu) cards.push(`<div class="pf-card"><div class="pf-k">Джиттер латентности</div>
    <div class="pf-big">в ${fmt(gpu.J / pulsar.J, 0)}×</div><div class="pf-s">меньше разброс, чем у GPU${cpu ? `, в ${fmt(cpu.J / pulsar.J, 0)}× — чем у CPU` : ""}</div>
    <div class="pf-tag">PULSAR — симуляция; CPU и GPU — измерения</div></div>`);
  if (sc?.wcet) cards.push(`<div class="pf-card"><div class="pf-k">Гарантированная граница (WCET)</div>
    <div class="pf-big">${fmt(sc.wcet.us, 0)} мкс</div><div class="pf-s">MNIST: ни одна картинка не дольше</div><div class="pf-tag">${esc(KIND.prediction)} · ${esc(sc.wcet.label)}</div></div>`);
  if (sc?.f2) cards.push(`<div class="pf-card"><div class="pf-k">ResNet-18 на AWS F2, N = 32</div>
    <div class="pf-big">${fmt(sc.f2.ms[0], 1)} мс</div><div class="pf-s">граница ${fmt(sc.f2.bound_ms, 1)} мс · 250 МГц</div><div class="pf-tag">${esc(KIND.prediction)}</div></div>`);
  if (sc?.silicon) cards.push(`<div class="pf-card"><div class="pf-k">Кремний sky130</div>
    <div class="pf-big">${sc.silicon.drc + sc.silicon.lvs}</div><div class="pf-s">нарушений DRC и LVS (DRC ${sc.silicon.drc}, LVS ${sc.silicon.lvs}) в ${sc.silicon.runs} прогонах OpenLane</div><div class="pf-tag">${esc(KIND.signoff)}</div></div>`);
  f.innerHTML = `<div class="pf-wrap"><div class="pf-head"><div class="pf-eyebrow">Нейроускоритель INT8 с детерминированной латентностью</div>
      <h1>PULSAR</h1></div>
    <div class="pf-grid">${cards.join("")}</div>
    ${bars ? `<div class="pf-chart"><div class="pf-k">Джиттер J = (p99.9 − p50) / p50, MNIST, логарифмическая шкала</div>${bars}</div>` : ""}</div>`;
  f.hidden = false; requestAnimationFrame(() => f.classList.add("in"));
}

async function step(i, api) {
  const s = STEPS[i];
  await veil(true);
  if (si) { si.destroy?.(); si = null; $("pres-si")?.remove(); }
  api.stopHistory(); api.C.spin = 0.06;
  document.body.classList.remove(...STEPS.map((x) => "pm-" + x.key)); document.body.classList.add("pm-" + s.key);
  $("pres-final").hidden = true; $("pres-final").classList.remove("in");
  caption(i);
  if (s.key === "final") {
    finalSlide((window.__labState?.() || {}).showcase);
    await veil(false); return;
  }
  if (s.key === "silicon") { await siliconStep(api, s.dur); return; }
  api.setMode(s.key);
  if (s.key === "evo") { api.cam.phi = 0.92; await sleep(600); api.history(); }
  if (s.key === "stream") { api.C.spin = 0.04; api.stream("kv260", "mnist", 4000); }
  if (s.key === "layers") api.C.spin = 0.05;
  if (s.key === "bench") {
    const t = setInterval(() => { if (!run || STEPS[run.i].key !== "bench") { clearInterval(t); return; } api.bnPan(0.012); }, 60);
  }
  await sleep(900); await veil(false);
}

async function tour() {
  const api = window.__chip;
  while (run && run.i < STEPS.length) {
    const i = run.i;
    await step(i, api);
    const t0 = performance.now();
    while (run && run.i === i && performance.now() - t0 < STEPS[i].dur) { await sleep(100); if (run?.paused) { const p = performance.now(); while (run?.paused) await sleep(100); } }
    if (run && run.i === i) run.i++;
  }
  if (run) { run.i = STEPS.length - 1; }      // stay on the last slide until Esc
}

export async function startPresentation() {
  if (run) return;
  overlay();
  document.querySelector('#top-tabs button[data-tab="chip"]').click();
  window.__mountChip?.();
  try { await document.documentElement.requestFullscreen?.({navigationUI: "hide"}); } catch (e) { /* headless / denied: still run */ }
  document.body.classList.add("present");
  for (let k = 0; k < 50 && !window.__chip; k++) await sleep(100);
  if (!window.__chip) { stopPresentation(); return; }
  window.__chip.C.present = true;
  run = {i: 0, paused: false};
  const start = /[?&]present_step=(\d+)/.exec(location.search);
  if (start) run.i = Math.min(STEPS.length - 1, +start[1]);
  tour();
}

export function stopPresentation() {
  if (!run && !document.body.classList.contains("present")) return;
  run = null;
  if (si) { si.destroy?.(); si = null; $("pres-si")?.remove(); }
  const api = window.__chip;
  if (api) { api.C.present = false; api.C.spin = null; api.stopHistory(); api.stopStream(); }
  document.body.classList.remove("present", ...STEPS.map((x) => "pm-" + x.key));
  $("pres")?.remove();
  if (document.fullscreenElement) document.exitFullscreen?.().catch(() => {});
}

document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement && run && !/[?&]present=1/.test(location.search)) stopPresentation(); });
document.addEventListener("keydown", (e) => {
  if (!run) return;
  if (e.key === "Escape") stopPresentation();
  else if (e.key === "ArrowRight") run.i = Math.min(STEPS.length - 1, run.i + 1);
  else if (e.key === "ArrowLeft") run.i = Math.max(0, run.i - 1);
  else if (e.key === " ") { run.paused = !run.paused; e.preventDefault(); }
});
