// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// PULSAR Lab, "Chip 3D" tab (stage 7b): a Three.js model of PULSAR driven by the
// cycle-exact model's event stream (pulsar.lab.chipsim over the Lab WebSocket).
// Everything shown is the model's per-cycle activity; power is the ADR-0014 activity
// ESTIMATE (not a temperature). Three.js: static/vendor/three.module.min.js if present
// (`make lab-vendor`), else jsDelivr (pinned version).
"use strict";

const THREE_VERSION = "0.170.0";
let THREE = null;
async function loadThree() {
  try { return await import("/static/vendor/three.module.min.js"); }
  catch (e) { return await import(`https://cdn.jsdelivr.net/npm/three@${THREE_VERSION}/build/three.module.min.js`); }
}

const $ = (id) => document.getElementById(id);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
// i18n: every visible string goes through t() / tp() (dictionary: /static/i18n/chip.js)
const {t, tp, fmt, fmtDateTime, locale} = window.PULSAR_I18N;
const tk = (key, fallback, p) => { const s = t(key, p); return s === key ? fallback : s; };   // optional key
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));

// ---------------------------------------------------------------- state
const C = {
  info: null, chunks: [], cursor: 0, playing: false, speed: 2000, lastFrame: 0,
  rows: [],            // recent array-row entry cycles (res = 1)
  wbeats: [],          // recent weight beats
  series: {util: [], bwR: [], bwW: [], power: []},
  bucket: null, images: [], rdlat: [], energy: {optimistic: {}, pessimistic: {}},
  sem: [0, 0, 0, 0, 0, 0, 0, 0], out: 0, inflight: 0, refresh: false, idleTo: null,
  powerMode: false, energyCase: "optimistic", lastPower: {}, pending: 0, mode: "stream",
  evo: null, evoIdx: -1, evoShown: null,
};
const BLOCK_LABEL = Object.fromEntries(["array", "wbuf", "abuf", "acc", "postproc", "obuf", "pbuf", "dma", "control",
  "memory", "dram", "axil", "axi"].map((b) => [b, t("chip.blk." + b)]));
const POWER_BLOCK = {array: "array", wbuf: "wbuf", abuf: "abuf", acc: "acc", obuf: "obuf", postproc: "obuf", dma: "spad_dma", memory: "dram", dram: "dram"};

// ---------------------------------------------------------------- UI
const MODES = ["stream", "live", "evo", "layers", "bench", "silicon"].map((k) => [k, t("chip.mode." + k)]);
export function mountChip(root, send) {
  root.innerHTML = `
  <div class="tabs" id="c-modes" style="margin-bottom:10px">${MODES.map(([k, l]) => `<button data-mode="${k}" aria-selected="${k === "stream"}">${l}</button>`).join("")}</div>
  <div class="card" id="c-ctl-evo" style="margin-bottom:12px" hidden>
    <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
      <button class="chip" id="e-play">${t("chip.evo.play")}</button>
      <input type="range" id="e-slider" min="0" max="0" value="0" style="flex:1;min-width:200px">
      <label class="sub"><input type="checkbox" id="e-follow" checked> ${t("chip.evo.follow")}</label>
    </div><div class="sub" id="e-commit" style="margin-top:6px"></div></div>
  <div id="c-mode-other" class="card placeholder" hidden></div>
  <div class="card" id="c-ctl-stream" style="margin-bottom:12px"><div style="display:flex;gap:10px;flex-wrap:wrap;align-items:end">
    <label>${t("chip.st.config")}<br><select id="c-config"></select></label>
    <label>${t("chip.st.net")}<br><select id="c-net"><option value="mnist">MNIST</option><option value="resnet18">ResNet-18</option><option value="selftest">self-test</option></select></label>
    <label>${t("chip.st.rate")}<br><input id="c-rate" type="number" value="2000" min="0.001" step="any" style="width:90px"></label>
    <label>${t("chip.st.images")}<br><input id="c-images" type="number" value="10" min="1" max="10000" style="width:70px"></label>
    <button class="chip" id="c-start">${t("chip.st.start")}</button>
    <button class="chip" id="c-stop">${t("chip.stop")}</button>
    <span style="width:12px"></span>
    <button class="chip" id="c-pause">${t("chip.st.pause")}</button>
    <button class="chip" id="c-step" title="${t("chip.st.step_title")}">${t("chip.st.step")}</button>
    <label>${t("chip.st.speed")}<br><select id="c-speed"></select></label>
    <label><input type="checkbox" id="c-power"> ${t("chip.st.power")}</label>
  </div>
  <div class="sub" id="c-status" style="margin-top:6px">${t("chip.st.idle")}</div></div>
  <div class="die">
    <div class="card stage" id="c-stage" style="padding:0;position:relative;overflow:hidden">
      <canvas id="c-3d" width="1200" height="760" style="border:0;border-radius:var(--r);display:block;cursor:grab;background:transparent;aspect-ratio:1200/760;height:auto"></canvas>
      <div id="c-hover" class="stage-tip" style="display:none"></div>
      <div id="c-legend" class="sub stage-legend eng"></div>
      <div id="c-pick" class="sub stage-pick" style="display:none"></div>
    </div>
    <div style="display:grid;gap:10px;align-content:start" id="c-side-evo" hidden>
      <div class="card"><h3>${t("chip.evo.arch")}</h3><div id="e-arch" class="sub"></div></div>
      <div class="card"><h3>${t("chip.evo.metrics")}</h3><div id="e-metrics" class="sub"></div></div>
      <div class="card"><h3>${t("chip.evo.res")}</h3><div id="e-res" class="sub"></div></div>
      <div class="card"><h3>${t("chip.evo.fpga")}</h3><div id="e-fpga" class="sub"></div></div>
    </div>
    <div style="display:grid;gap:10px;align-content:start" id="c-side-stream">
      <div class="card"><h3>${t("chip.now")}</h3><div id="c-now" class="sub">${t("chip.now.hint")}</div></div>
      <div class="card"><h3>${t("chip.pw")} <span class="ii" tabindex="0" data-tip="${t("chip.pw.tip")}">i</span></h3><div id="c-power-tab" class="sub"></div></div>
      <div class="card eng"><h3>${t("chip.temp")}</h3><div class="sub">${t("chip.temp.none")}</div></div>
    </div>
  </div>
  <div class="grid" id="c-charts-evo" style="margin-top:12px;grid-template-columns:repeat(auto-fill,minmax(300px,1fr))" hidden>
    <div class="card"><h3>${t("chip.evo.by_commit", {k: "LUT"})}</h3><div id="e-ch-LUT"></div></div>
    <div class="card"><h3>${t("chip.evo.by_commit", {k: "FF"})}</h3><div id="e-ch-FF"></div></div>
    <div class="card"><h3>${t("chip.evo.by_commit", {k: "DSP"})}</h3><div id="e-ch-DSP"></div></div>
    <div class="card"><h3>${t("chip.evo.lines_by_commit")}</h3><div id="e-ch-lines"></div></div>
  </div>
  <div class="grid" id="c-charts-stream" style="margin-top:12px;grid-template-columns:repeat(auto-fill,minmax(360px,1fr))">
    <div class="card"><h3>${t("chip.ch.util")}</h3><div id="c-ch-util"></div></div>
    <div class="card"><h3>${t("chip.ch.bw")}</h3><div id="c-ch-bw"></div></div>
    <div class="card"><h3>${t("chip.ch.lat")}</h3><div id="c-ch-lat"></div></div>
    <div class="card"><h3>${t("chip.ch.rd")}</h3><div id="c-ch-rd"></div></div>
  </div>`;
  const sp = $("c-speed");
  for (const v of [1, 4, 16, 64, 256, 1000, 4000, 16000, 64000, 256000, 1000000])
    sp.innerHTML += `<option value="${v}" ${v === C.speed ? "selected" : ""}>${fmt(v)}</option>`;
  sp.onchange = () => { C.speed = +sp.value; sendRes(send); };
  $("c-start").onclick = () => start(send);
  $("c-stop").onclick = () => { send({chip: {cmd: "stop"}}); C.playing = false; status(t("chip.st.stopped")); };
  $("c-pause").onclick = () => { C.playing = !C.playing; $("c-pause").textContent = C.playing ? t("chip.st.pause") : t("chip.st.resume"); };
  $("c-step").onclick = () => { C.playing = false; $("c-pause").textContent = t("chip.st.resume"); advance(C.info ? resOf() : 1, send, true); };
  $("c-power").onchange = (e) => { C.powerMode = e.target.checked; legend(); };
  document.querySelectorAll("#c-modes button").forEach((bt) => bt.onclick = () => setMode(bt.dataset.mode));
  $("e-slider").oninput = (e) => showCommit(+e.target.value, true);
  $("e-play").onclick = () => playHistory();
  window.__chipEvolution = (evo) => onEvolution(evo);
  // used by the presentation tour (present.js)
  window.__chip = {
    C, cam, setMode, bnPan, bnZoom,
    history() { if (historyTimer) playHistory(); playHistory(); },
    stopHistory() { if (historyTimer) playHistory(); },
    stream(config, net, speed) {
      if (C.info && C.playing) return;
      if ($("c-config").querySelector(`option[value="${config}"]`)) $("c-config").value = config;
      $("c-net").value = net; C.speed = speed; $("c-speed").value = String(speed); start(send);
    },
    stopStream() { send({chip: {cmd: "stop"}}); C.playing = false; },
  };
  window.__chipLive = (live) => lvData(live);
  send({configs: true});
  const hm = /#chip\/(\w+)/.exec(location.hash);              // #chip/evo opens a mode
  if (hm) setTimeout(() => setMode(hm[1]), 0);
  const st = window.__labState?.(); if (st?.evolution) onEvolution(st.evolution);
  initScene().catch((e) => {
    renderer = null;                                      // stream, charts and panels still work
    C.no3d = e.message; legend();
  });
}

function resOf() {
  const want = C.speed / 1500;                 // ~1500 samples per second of playback at most
  let r = 1; while (r < want) r *= 2; return r;
}
function sendRes(send) { send({chip: {cmd: "res", res: resOf()}}); }
function status(html) { $("c-status").innerHTML = html; }

function start(send) {
  Object.assign(C, {chunks: [], cursor: null, playing: true, rows: [], wbeats: [], images: [], rdlat: [], pending: 0,
    series: {util: [], bwR: [], bwW: [], power: []}, bucket: null, energy: {optimistic: {}, pessimistic: {}}, idleTo: null});
  $("c-pause").textContent = t("chip.st.pause");
  send({chip: {cmd: "start", config: $("c-config").value, net: $("c-net").value, rate: +$("c-rate").value,
    images: +$("c-images").value, res: resOf()}});
  C.pending = 48; send({chip: {cmd: "credit", n: 48}});
  status(t("chip.st.compiling"));
}

export function onChipMessage(m, send) {
  if (m.type === "chip_configs") {
    $("c-config").innerHTML = m.configs.map((c) => `<option value="${c.key}" ${c.disabled ? "disabled" : ""} title="${esc(c.note || "")}">${esc(c.label)}${c.disabled ? t("chip.st.later") : ""}</option>`).join("");
    const a = window.__chipAutostart;
    if (a) { window.__chipAutostart = null; $("c-config").value = a.config; $("c-net").value = a.net;
      C.speed = a.speed; $("c-speed").value = String(a.speed); start(send); }
  } else if (m.type === "chip_start") {
    C.info = m; buildChip(m.n); legend();
    status(t("chip.st.started", {label: esc(m.label), net: esc(m.net), mhz: fmt(m.clock_mhz, 1), note: esc(m.note), bound: fmt(m.bound_cycles)}));
  } else if (m.type === "chip_bound") {
    if (C.info) { C.info.burst_bound = m.burst_bound; C.chartsDirty = true; }
  } else if (m.type === "chip_chunk") {
    C.chunks.push(m); C.pending--;
    if (C.cursor == null) C.cursor = m.t0;
  } else if (m.type === "chip_idle") {
    C.chunks.push({idle: true, t0: m.from, to: m.to});
  } else if (m.type === "chip_image") {
    C.chunks.push({mark: "image", ...m});
  } else if (m.type === "chip_image_done") {
    C.chunks.push({mark: "done", ...m});
  } else if (m.type === "chip_done") {
    C.chunks.push({mark: "end"});
  } else if (m.type === "chip_error") {
    status(`<span class="err">${esc(m.error)}</span>`);
  }
}

// ---------------------------------------------------------------- playback
function advance(cycles, send, step = false) {
  if (C.cursor == null) return;
  let left = cycles;
  while (left > 0 && C.chunks.length) {
    const ch = C.chunks[0];
    if (ch.mark) {
      C.chunks.shift();
      if (ch.mark === "image") C.curImage = ch.image;
      if (ch.mark === "done") { C.images.push(ch); drawImages(); }
      if (ch.mark === "end") { const sfx = t("chip.st.ended"); status($("c-status").innerHTML.replace(sfx, "") + sfx); C.playing = false; }
      continue;
    }
    if (ch.idle) {            // no activity between images: skip, keep the timeline
      C.cursor = ch.to; C.chunks.shift(); C.idleNote = true; continue;
    }
    const res = ch.res, i = Math.floor((C.cursor - ch.t0) / res);
    if (i >= ch.n) { C.chunks.shift(); C.pending++; if (C.pending <= 16) { send({chip: {cmd: "credit", n: 32}}); C.pending += 32; } continue; }
    consume(ch, i);
    C.cursor = ch.t0 + (i + 1) * res;
    left -= res;
    if (step) break;
  }
}

function consume(ch, i) {
  const res = ch.res, t = ch.t0 + i * res, f = (k) => ch[k][i];
  C.refresh = f("refresh") > 0; C.out = ch.out[i]; C.inflight = ch.inflight[i];
  for (const s of ch.sem) if (s[0] >= i * res && s[0] < (i + 1) * res) C.sem = s.slice(1);
  if (res === 1) { if (f("row")) C.rows.push(t); if (f("wbeat")) C.wbeats.push(t); }
  else C.rowRate = f("row") / res;
  C.curT = t; C.res = res; C.lastSample = Object.fromEntries(C.info.flags.map((k) => [k, f(k)]));
  for (const x of ch.rdlat) if (x[0] >= i * res && x[0] < (i + 1) * res) C.rdlat.push(x[1]);
  spawn(C.lastSample, res);
  // chart buckets of ~ (total span / 300) cycles
  const span = Math.max(1, 64 * res);
  if (!C.bucket || t >= C.bucket.t0 + span) {
    if (C.bucket) pushBucket(C.bucket);
    C.bucket = {t0: t, cyc: 0, row: 0, rd: 0, wr: 0, e: 0};
  }
  const b = C.bucket, bb = C.info.beat_bytes;
  b.cyc += res; b.row += f("row"); b.rd += (f("dmar") + f("fetch")) * bb; b.wr += f("dmaw") * bb;
  // energy of the sample: spread the chunk's energy over its samples by activity weight
  if (i === 0 || !ch._eShare) ch._eShare = chunkShares(ch);
  for (const cs of ["optimistic", "pessimistic"]) for (const [blk, v] of Object.entries(ch.energy[cs]))
    C.energy[cs][blk] = (C.energy[cs][blk] || 0) + v * ch._eShare[i];
  const pw = {}, sec = res / (C.info.clock_mhz * 1e6);
  for (const [blk, v] of Object.entries(ch.energy[C.energyCase])) pw[blk] = v * ch._eShare[i] * 1e-12 / sec;
  C.lastPower = smoothPower(pw);
  b.e += Object.values(pw).reduce((a, x) => a + x, 0) * res;
}
function chunkShares(ch) {
  // the chunk's per-block energy is exact; its split over samples follows total activity
  const w = ch.row.map((_, i) => 1e-9 + ch.row[i] + ch.wbeat[i] + ch.acc[i] + ch.ppout[i] + ch.obre[i] + ch.dmar[i] + ch.dmaw[i]);
  const s = w.reduce((a, x) => a + x, 0); return w.map((x) => x / s);
}
let powerEma = {};
function smoothPower(pw) {
  for (const [k, v] of Object.entries(pw)) powerEma[k] = (powerEma[k] ?? v) * 0.9 + v * 0.1;
  return powerEma;
}
function pushBucket(b) {
  const s = C.series, us = b.t0 / (C.info.clock_mhz);
  const sec = b.cyc / (C.info.clock_mhz * 1e6);
  s.util.push([us, b.row / b.cyc]); s.bwR.push([us, b.rd / sec / 1e9]); s.bwW.push([us, b.wr / sec / 1e9]);
  for (const k of Object.keys(s)) if (s[k].length > 400) s[k].splice(0, s[k].length - 400);
  C.chartsDirty = true;
}

// ---------------------------------------------------------------- charts (2D, the Lab's helpers)
let chartTick = 0;
function drawCharts() {
  if (!C.chartsDirty || !window.lineChart) return;
  C.chartsDirty = false;
  const s1 = css("--s1"), s2 = css("--s2");
  window.lineChart($("c-ch-util"), [{name: t("chip.ch.rows_per_cycle"), color: s1, points: C.series.util}], {h: 150, xLabel: t("chip.u.us"), zero: true});
  window.lineChart($("c-ch-bw"), [{name: t("chip.ch.read"), color: s1, points: C.series.bwR}, {name: t("chip.ch.write"), color: s2, points: C.series.bwW}], {h: 150, xLabel: t("chip.u.us"), zero: true});
  drawRd();
}
function histogram(el, vals, line, unit, lineLabel) {
  if (!vals.length) { el.innerHTML = `<div class="sub">${t("chip.h.nodata")}</div>`; return; }
  const lo = Math.min(...vals, line ?? Infinity), hi = Math.max(...vals, line ?? -Infinity);
  const nb = Math.min(40, Math.max(8, Math.ceil(Math.sqrt(vals.length))));
  const w = Math.max(1e-9, (hi - lo) / nb), bins = Array(nb).fill(0);
  for (const v of vals) bins[Math.min(nb - 1, Math.floor((v - lo) / w))]++;
  const bars = bins.map((c, k) => ({label: fmt(lo + k * w, 1), value: c, color: css("--s1"),
    tip: `${fmt(lo + k * w, 1)}…${fmt(lo + (k + 1) * w, 1)} ${unit}: <b>${fmt(c)}</b>`}));
  if (line != null) {
    const k = Math.min(nb - 1, Math.floor((line - lo) / w));
    bars[k] = {...bars[k], color: css("--crit"), tip: bars[k].tip + `<br>${esc(lineLabel)}: ${fmt(line, 1)} ${unit}`};
  }
  window.barChart(el, bars, {h: 150, xLabel: unit});
  el.insertAdjacentHTML("beforeend", `<div class="sub">${t("chip.h.summary", {n: fmt(vals.length), min: fmt(Math.min(...vals), 1), max: fmt(Math.max(...vals), 1)})}${line != null ? ` · <span style="color:var(--crit)">■</span> ${esc(lineLabel)} ${fmt(line, 1)}` : ""}</div>`);
}
function drawImages() {
  if (!C.info) return;
  const mhz = C.info.clock_mhz;
  const lat = C.images.map((m) => m.latency / mhz);
  histogram($("c-ch-lat"), lat, C.info.bound_cycles / mhz, t("chip.u.us"), t("chip.h.lat_line"));
  const last = C.images[C.images.length - 1];
  if (last) $("c-ch-lat").insertAdjacentHTML("beforeend", `<div class="sub">${t("chip.h.last_image", {i: last.image, wait: fmt((last.start - last.arrival) / mhz, 1), service: fmt(last.service / mhz, 1), rows: fmt(last.totals.row), counter: fmt(last.counters.array_rows)})}</div>`);
}
function drawRd() {
  if (!C.info) return;
  if (C.rdlat.length > 20000) C.rdlat.splice(0, C.rdlat.length - 20000);
  histogram($("c-ch-rd"), C.rdlat, C.info.burst_bound, t("chip.u.cycles"), t("chip.h.rd_line"));
}

// ---------------------------------------------------------------- 3D
let scene, camera, renderer, chip = {}, peMesh = null, particles = null, pickables = [], raycaster, mouse, keyLight = null;
// cam: where the camera is going (set by the user and the modes); cur: where it is (eased towards cam)
const cam = {theta: -0.55, phi: 0.95, r: 60, target: null, cur: null, lastInput: 0, auto: true};

// A soft studio environment (gradient dome + two softboxes) for the PBR materials' reflections.
function makeEnv() {
  const pm = new THREE.PMREMGenerator(renderer), es = new THREE.Scene();
  const dome = new THREE.Mesh(new THREE.SphereGeometry(50, 32, 16), new THREE.MeshBasicMaterial({side: THREE.BackSide, vertexColors: true}));
  const pos = dome.geometry.attributes.position, cols = [];
  const top = new THREE.Color("#fff6ea"), bot = new THREE.Color("#2a241f");
  for (let i = 0; i < pos.count; i++) { const u = (pos.getY(i) / 50 + 1) / 2; const c = bot.clone().lerp(top, Math.pow(u, 0.8)); cols.push(c.r, c.g, c.b); }
  dome.geometry.setAttribute("color", new THREE.Float32BufferAttribute(cols, 3));
  es.add(dome);
  for (const [x, y, z, k] of [[-20, 30, 20, 3.2], [30, 18, -25, 1.6]]) {
    const b = new THREE.Mesh(new THREE.PlaneGeometry(26, 14), new THREE.MeshBasicMaterial({color: new THREE.Color(k, k * 0.96, k * 0.9), side: THREE.DoubleSide}));
    b.position.set(x, y, z); b.lookAt(0, 0, 0); es.add(b);
  }
  const t = pm.fromScene(es, 0.035).texture; pm.dispose(); return t;
}
let glowTex = null;
function glow() {           // round soft sprite for the data-flow particles
  if (glowTex) return glowTex;
  const cv = document.createElement("canvas"); cv.width = cv.height = 64; const g = cv.getContext("2d");
  const gr = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  gr.addColorStop(0, "rgba(255,255,255,1)"); gr.addColorStop(0.35, "rgba(255,255,255,.75)"); gr.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = gr; g.fillRect(0, 0, 64, 64);
  glowTex = new THREE.CanvasTexture(cv); return glowTex;
}

async function initScene() {
  THREE = await loadThree();
  const canvas = $("c-3d");
  try { renderer = new THREE.WebGLRenderer({canvas, antialias: true, alpha: true}); }
  catch (e) { scene = null; throw e; }
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 0.92;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  scene = new THREE.Scene();
  scene.environment = makeEnv();
  camera = new THREE.PerspectiveCamera(36, canvas.width / canvas.height, 0.1, 1000);
  cam.target = new THREE.Vector3(-4, 0, 3);
  cam.cur = {theta: cam.theta, phi: cam.phi, r: cam.r, target: cam.target.clone()};
  scene.add(new THREE.HemisphereLight(0xfff4e6, 0x2a2420, 0.4));
  keyLight = new THREE.DirectionalLight(0xfff0de, 2.0); keyLight.position.set(-28, 60, 36);
  keyLight.castShadow = true; keyLight.shadow.mapSize.set(2048, 2048); keyLight.shadow.bias = -0.0004; keyLight.shadow.normalBias = 0.02;
  Object.assign(keyLight.shadow.camera, {left: -70, right: 70, top: 70, bottom: -70, near: 1, far: 200});
  scene.add(keyLight); scene.add(keyLight.target);
  const rim = new THREE.DirectionalLight(0xc9d8ff, 0.55); rim.position.set(45, 22, -55); scene.add(rim);
  raycaster = new THREE.Raycaster(); mouse = new THREE.Vector2();
  orbit(canvas);
  // the drawing buffer follows the canvas' CSS size (card, window, fullscreen presentation)
  const fit = () => { const w = canvas.clientWidth, h = canvas.clientHeight; if (!w || !h) return;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); };
  new ResizeObserver(fit).observe(canvas); fit();
  if (C.mode === "evo" && C.evo) { C.evoShown = null; showCommit(C.evoIdx, false); }
  // a mode whose data arrived before Three.js did (opened by a direct link) builds its scene now
  else if (C.mode === "layers" && LY.data) lyBuild();
  else if (C.mode === "silicon" && SI.meta) siBuild();
  else buildChip(C.mode === "live" ? 16 : C.info?.n || 8);
  requestAnimationFrame(frame);
}

function orbit(canvas) {
  let drag = null, hoverT = 0;
  canvas.addEventListener("pointerdown", (e) => { cam.lastInput = performance.now(); drag = {x: e.clientX, y: e.clientY, moved: false}; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointerleave", () => hover(null));
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) { const t = performance.now(); if (t - hoverT > 40) { hoverT = t; hover(e); } return; }
    cam.lastInput = performance.now(); hover(null);
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
    cam.theta -= dx * 0.006; cam.phi = Math.min(1.45, Math.max(0.15, cam.phi - dy * 0.006));
    drag.x = e.clientX; drag.y = e.clientY;
  });
  canvas.addEventListener("pointerup", (e) => { if (drag && !drag.moved) pick(e); drag = null; });
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); cam.lastInput = performance.now(); cam.r = Math.min(240, Math.max(C.mode === "silicon" ? 2 : 15, cam.r * (1 + Math.sign(e.deltaY) * 0.08))); }, {passive: false});
}

function mat(color, opts = {}) {
  return new THREE.MeshPhysicalMaterial({color, roughness: 0.46, metalness: 0.04, clearcoat: 0.3, clearcoatRoughness: 0.4, envMapIntensity: 0.55, ...opts});
}
// Box with rounded vertical edges and a small bevel, centred like BoxGeometry; dims in userData.
const rboxCache = new Map();
function rbox(w, h, d, r = null) {
  const key = [w, h, d, r].join(",");
  if (rboxCache.has(key)) return rboxCache.get(key);
  r = Math.max(0.02, Math.min(r ?? Math.min(w, d) * 0.14, w / 2 - 0.01, d / 2 - 0.01));
  const bev = Math.min(0.1, h * 0.22, r * 0.8), x = -w / 2 + bev * 0.8, z = -d / 2 + bev * 0.8, W = w - bev * 1.6, D = d - bev * 1.6;
  const rr = Math.max(0.01, r - bev * 0.8), s = new THREE.Shape();
  s.moveTo(x + rr, z); s.lineTo(x + W - rr, z); s.quadraticCurveTo(x + W, z, x + W, z + rr); s.lineTo(x + W, z + D - rr);
  s.quadraticCurveTo(x + W, z + D, x + W - rr, z + D); s.lineTo(x + rr, z + D); s.quadraticCurveTo(x, z + D, x, z + D - rr);
  s.lineTo(x, z + rr); s.quadraticCurveTo(x, z, x + rr, z);
  const g = new THREE.ExtrudeGeometry(s, {depth: Math.max(0.001, h - 2 * bev), bevelEnabled: true, bevelThickness: bev,
    bevelSize: bev * 0.8, bevelSegments: 2, curveSegments: 5});
  g.rotateX(Math.PI / 2); g.translate(0, h / 2 - bev, 0);      // extrusion axis -> -Y, top at +h/2
  g.computeVertexNormals();
  g.userData.dims = {width: w, height: h, depth: d};
  rboxCache.set(key, g); return g;
}
const dims = (m) => m.geometry.userData.dims || m.geometry.parameters;
let growing = [], peGrow = null;
const GROUP = {dram2: "dram", axi: "control", axil: "control"};
// Evolution: which commit blocks a scene block stands for
function presentSet(blocks) {
  const p = new Set(blocks);
  if (p.has("ddr3")) { p.add("memory"); p.add("dram"); }
  if (p.has("lut")) p.add("postproc");
  return p;
}
function box0(name, w, h, d, x, y, z, color, text) {
  const m = new THREE.Mesh(rbox(w, h, d), mat(color));
  m.position.set(x, y + h / 2, z); m.userData.block = name; m.userData.base = new THREE.Color(color);
  m.userData.label = text; m.castShadow = true; m.receiveShadow = true;
  scene.add(m); pickables.push(m);
  chip[name] = m;
  return m;
}
// Text in the scene (layer names, numbers of the build and silicon views). Block names are not
// drawn on the chip: they appear on hover (hover()).
function label(text, x, y, z, scale = 1) {
  const cv = document.createElement("canvas"), g = cv.getContext("2d");
  const fs = 40, font = `600 ${fs}px "PULSAR Sans", Inter, system-ui, sans-serif`; g.font = font;
  const w = Math.ceil(g.measureText(text).width) + 36; cv.width = w; cv.height = fs + 24;
  g.font = font; g.fillStyle = css("--raised") || "#fff"; g.globalAlpha = 0.92;
  const R = cv.height / 2; g.beginPath(); g.roundRect ? g.roundRect(0, 0, w, cv.height, R) : g.rect(0, 0, w, cv.height); g.fill();
  g.globalAlpha = 1; g.fillStyle = css("--ink") || "#000"; g.textBaseline = "middle";
  g.fillText(text, 18, cv.height / 2 + 1);
  const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace;
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({map: tex, depthTest: false, transparent: true}));
  const k = 0.0125 * scale; sp.scale.set(w * k, cv.height * k, 1); sp.position.set(x, y, z); sp.renderOrder = 10;
  scene.add(sp); return sp;
}

const PE_IDLE = () => new THREE.Color("#d8d0c2");     // idle PE: warm ceramic in both themes
// The package: a board with gold leads, a graphite substrate and the silicon die the blocks sit on.
const DRAM_X = (H) => -H - 29;
function buildPackage(n) {
  const W = n + 34, D = n + 24, X = -6, Z = 3;
  const add = (m) => { scene.add(m); return m; };
  const board = add(new THREE.Mesh(rbox(W + 22, 0.5, D + 14, 1.6), mat("#1e2a24", {roughness: 0.78, clearcoat: 0.15, metalness: 0})));
  board.position.set(X - 3, -1.1, Z); board.receiveShadow = true;
  const sub = add(new THREE.Mesh(rbox(W + 3.2, 0.8, D + 3.2, 0.9), mat("#2c2926", {roughness: 0.55, clearcoat: 0.2})));
  sub.position.set(X, -0.45, Z); sub.receiveShadow = true; sub.castShadow = true;
  const die = add(new THREE.Mesh(rbox(W, 0.12, D, 0.35), mat("#3d424b", {roughness: 0.3, metalness: 0.45, clearcoat: 0.5, clearcoatRoughness: 0.2, envMapIntensity: 0.7})));
  die.position.set(X, -0.06, Z); die.receiveShadow = true;
  // gold leads along the substrate's edges
  const pitch = 1.25, leads = [];
  for (let x = X - W / 2 + 1; x <= X + W / 2 - 1; x += pitch) leads.push([x, Z - D / 2 - 2.1, 0], [x, Z + D / 2 + 2.1, 0]);
  for (let z = Z - D / 2 + 1; z <= Z + D / 2 - 1; z += pitch) leads.push([X - W / 2 - 2.1, z, 1], [X + W / 2 + 2.1, z, 1]);
  const lg = new THREE.InstancedMesh(new THREE.BoxGeometry(0.42, 0.12, 1.4), mat("#c9a45c", {metalness: 1, roughness: 0.28, clearcoat: 0}), leads.length);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), one = new THREE.Vector3(1, 1, 1);
  leads.forEach(([x, z, rot], i) => { q.setFromAxisAngle(up, rot ? Math.PI / 2 : 0); m4.compose(new THREE.Vector3(x, -0.82, z), q, one); lg.setMatrixAt(i, m4); });
  lg.castShadow = true; add(lg);
  // soft contact shadow on the page around the board
  const sh = add(new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.ShadowMaterial({opacity: 0.16})));
  sh.rotation.x = -Math.PI / 2; sh.position.y = -1.36; sh.receiveShadow = true;
  if (keyLight) { keyLight.target.position.set(X, 0, Z); }
}

// Hover: the block's name next to the cursor, the block lit up. No labels drawn on the chip.
let hovered = null;
function hover(e) {
  const tip = $("c-hover");
  if (!e || !raycaster || !camera || !tip) { if (tip) tip.style.display = "none"; hovered = null; return; }
  const r = e.target.getBoundingClientRect();
  mouse.x = ((e.clientX - r.left) / r.width) * 2 - 1; mouse.y = -((e.clientY - r.top) / r.height) * 2 + 1;
  raycaster.setFromCamera(mouse, camera);
  const hit = raycaster.intersectObjects(pickables, false)[0];
  const obj = hit?.object, blk = obj?.userData.block;
  if (!blk) { tip.style.display = "none"; hovered = null; e.target.style.cursor = "grab"; return; }
  hovered = blk; e.target.style.cursor = "pointer";
  tip.innerHTML = esc(obj.userData.label && blk !== "array" ? (BLOCK_LABEL[blk] || obj.userData.label) : (obj.userData.label || BLOCK_LABEL[blk] || blk));
  tip.style.display = "block";
  const host = tip.parentElement.getBoundingClientRect();
  tip.style.left = Math.min(e.clientX - host.left + 14, host.width - tip.offsetWidth - 8) + "px";
  tip.style.top = Math.max(8, e.clientY - host.top - 34) + "px";
}

// present: null = every block (stream mode), else the blocks of a commit (Evolution);
// grow: blocks that appear now (scale up from 0) and the PE count already shown before.
const MEMBLK = new Set(["memory", "ddr3"]);
function buildChip(n, present = null, grow = null) {
  if (!scene || !THREE) return;
  for (const o of [...scene.children]) if (o.isMesh || o.isPoints || o.isLine || o.isSprite || o.isInstancedMesh) scene.remove(o);
  pickables = []; chip = {}; growing = [];
  n = Math.max(1, n || 1);
  const has = (b) => !present || present.has(b);
  const H = n / 2, col = (v) => new THREE.Color(css(v) || "#888");
  const box = (name, ...args) => {
    if (!has(GROUP[name] || name)) return null;
    const m = box0(name, ...args);
    if (grow && grow.blocks.has(GROUP[name] || name)) { m.scale.set(0.001, 0.001, 0.001); growing.push({m, t0: performance.now()}); }
    return m;
  };
  buildPackage(n);
  // PE array (instanced)
  peMesh = null;
  if (has("array") || has("pe")) {
    peMesh = new THREE.InstancedMesh(rbox(0.8, 0.5, 0.8, 0.14), mat(0xffffff, {roughness: 0.38}), n * n);
    peMesh.castShadow = true; peMesh.receiveShadow = true;
    const m4 = new THREE.Matrix4(); let k = 0;
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      m4.makeTranslation(-H + c + 0.5, 0.25, -H + r + 0.5); peMesh.setMatrixAt(k, m4);
      peMesh.setColorAt(k++, PE_IDLE());
    }
    peMesh.userData.block = "array"; scene.add(peMesh); pickables.push(peMesh); chip.array = peMesh;
    if (grow && grow.prevN < n) peGrow = {n, prevN: grow.prevN, t0: performance.now(), H};
  }
  box("wbuf", n, 1.0, 2, 0, 0, -H - 2.5, col("--s3"), "WBUF");
  box("abuf", 2, 1.0, n, -H - 2.5, 0, 0, col("--s3"), "ABUF");
  box("acc", n, 0.8, 2, 0, 0, H + 2.5, col("--s1"), "ACC");
  box("postproc", n, 1.2, 2.2, 0, 0, H + 5.8, col("--s2"), t("chip.b3.postproc"));
  box("pbuf", 3, 0.8, 2.2, H + 2.5, 0, H + 5.8, col("--s3"), "PBUF");
  box("obuf", 3, 1.0, 3, H + 6.5, 0, H + 5.8, col("--s3"), "OBUF");
  box("dma", 4, 1.4, 4, -H - 8, 0, H + 4, col("--s4"), "DMA");
  box("control", 4, 1.4, 4, -H - 8, 0, -H - 1, col("--muted"), t("chip.b3.control"));
  box("memory", 4, 1.6, 6, -H - 15, 0, H + 1, col("--s2"), present && !present.has("ddr3") ? t("chip.b3.bram") : t("chip.b3.memory"));
  box("axil", 1.2, 0.6, 3, -H - 8, 0, -H - 7, col("--axis"), t("chip.b3.axil"));
  box("axi", 1.2, 0.6, 3, -H - 19, 0, H + 1, col("--axis"), "AXI4");
  if (has("io")) box("io", 3, 0.8, 3, -H - 15, 0, -H - 6, col("--axis"), t("chip.b3.io"));
  if (peMesh) peMesh.userData.label = n === 1 ? t("chip.b3.pe1") : t("chip.b3.array", {n});
  // off-chip DRAM: two packages on the board
  for (let j = 0; j < 2; j++) {
    const m = box(j ? "dram2" : "dram", 3.2, 0.9, 5.2, DRAM_X(H), -0.85, H - 3 + j * 6, new THREE.Color("#22201e"), "DRAM");
    if (m) { m.material.roughness = 0.7; m.material.clearcoat = 0.1; }
  }
  if (chip.dram2) chip.dram2.userData.block = "dram";
  // fill bars (ring tokens)
  for (const name of ["wbuf", "abuf", "obuf", "acc"]) {
    const b = chip[name]; if (!b) continue;
    const g = dims(b);
    const fill = new THREE.Mesh(new THREE.BoxGeometry(g.width * 0.9, 0.2, g.depth * 0.9), mat(col("--s1"), {transparent: true, opacity: 0.85, emissive: col("--s1"), emissiveIntensity: 0.25}));
    fill.position.set(b.position.x, b.position.y + g.height / 2 + 0.1, b.position.z); fill.scale.y = 0.01; fill.visible = false;
    scene.add(fill); chip[name + "_fill"] = fill;
  }
  // particles
  const N = 1500, geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * 3), 3));
  geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(N * 3), 3));
  particles = new THREE.Points(geo, new THREE.PointsMaterial({size: 1.15, map: glow(), vertexColors: true, transparent: true, opacity: 1,
    depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false}));
  particles.userData = {n: N, live: []}; scene.add(particles);
  const P = (x, z, y = 1.2) => new THREE.Vector3(x, y, z);
  chip.paths = {
    dmarA: [P(DRAM_X(H), H), P(-H - 15, H + 1), P(-H - 8, H + 4), P(-H - 2.5, H)],
    dmarW: [P(DRAM_X(H), H), P(-H - 15, H + 1), P(-H - 8, H + 4), P(-H - 8, -H - 2.5), P(0, -H - 2.5)],
    dmarP: [P(DRAM_X(H), H), P(-H - 15, H + 1), P(-H - 8, H + 4), P(H + 2.5, H + 5.8)],
    fetch: [P(DRAM_X(H), H), P(-H - 15, H + 1), P(-H - 8, -H - 1)],
    row: [P(-H - 2.5, 0, 0.8), P(H, 0, 0.8)],
    wbeat: [P(0, -H - 2.5, 0.8), P(0, H, 0.8)],
    acc: [P(0, H, 0.8), P(0, H + 2.5, 0.8)],
    actinj: [P(0, H + 2.5, 0.9), P(0, H + 5.8, 0.9)],
    ppin: [P(0, H, 0.8), P(0, H + 5.8, 0.9)],
    ppout: [P(0, H + 5.8, 1.0), P(H + 6.5, H + 5.8, 1.0)],
    obre: [P(H + 6.5, H + 5.8), P(H + 6.5, H + 9), P(-H - 8, H + 9), P(-H - 8, H + 4)],
    dmaw: [P(-H - 8, H + 4), P(-H - 15, H + 1), P(DRAM_X(H), H)],
  };
  cam.target.set(-10, -1, 3); cam.r = 96 + n * 1.7; cam.phi = 0.9;
  legend();
}

const FLOW_COLOR = {dmarA: "--s3", dmarW: "--s3", dmarP: "--s3", fetch: "--muted", row: "--s1", wbeat: "--s3",
  acc: "--s1", actinj: "--s2", ppin: "--s2", ppout: "--s2", obre: "--s4", dmaw: "--s4"};
function spawn(s, res) {
  if (!particles || !THREE) return;
  const want = {dmarA: s.dmara, dmarW: s.dmarw, dmarP: s.dmarp, fetch: s.fetch, row: s.row, wbeat: s.wbeat,
    acc: s.acc, actinj: s.actinj, ppin: s.ppin, ppout: s.ppout, obre: s.obre, dmaw: s.dmaw};
  const live = particles.userData.live, scale = res > 1 ? 1 / Math.sqrt(res) : 1;
  for (const [k, c] of Object.entries(want)) {
    let m = c * scale; while (m > 0 && live.length < particles.userData.n) {
      if (m < 1 && Math.random() > m) break;
      live.push({path: chip.paths[k], u: 0, col: new THREE.Color(css(FLOW_COLOR[k]) || "#888"), jit: (Math.random() - 0.5) * 0.8}); m -= 1;
    }
  }
}
function along(path, u) {
  const segs = path.length - 1, x = Math.max(0, Math.min(segs - 1e-6, u * segs)), i = Math.floor(x), f = x - i;
  return path[i].clone().lerp(path[i + 1], f);
}

// Playback runs on a timer (also when the page is not being painted); frame() only draws.
let lastTick = performance.now();
setInterval(() => {
  const now = performance.now(), dt = Math.min(0.25, (now - lastTick) / 1000); lastTick = now;
  if (C.playing && C.info) advance(Math.max(1, Math.round(C.speed * dt)), window.__labSend);
  if (++chartTick % 8 === 0) { drawCharts(); nowPanel(); }
}, 33);

function frame(ts) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (ts - (C.lastFrame || ts)) / 1000); C.lastFrame = ts;
  if (!renderer) return;
  // camera: eased towards where the user / the mode wants it; a slow drift when nobody touches it
  const nowC = performance.now(), cu = cam.cur, k = 1 - Math.exp(-dt * 6);
  if (C.present) cam.theta += dt * (C.spin ?? 0.06);
  else if (cam.auto && nowC - cam.lastInput > 7000 && ["stream", "evo", "live"].includes(C.mode)) cam.theta += dt * 0.045;
  cu.theta += (cam.theta - cu.theta) * k; cu.phi += (cam.phi - cu.phi) * k; cu.r += (cam.r - cu.r) * k; cu.target.lerp(cam.target, k);
  const t = cu.target;
  camera.position.set(t.x + cu.r * Math.sin(cu.phi) * Math.sin(cu.theta), t.y + cu.r * Math.cos(cu.phi), t.z + cu.r * Math.sin(cu.phi) * Math.cos(cu.theta));
  camera.lookAt(t);
  // growth (Evolution): blocks scale up, PEs appear in a diagonal wave
  const nowT = performance.now();
  lyFrame(nowT);
  lvFrame(nowT, dt);
  for (const g of growing) { const u = Math.min(1, (nowT - g.t0) / 900); const e = 1 - (1 - u) ** 3; g.m.scale.set(e, e, e); }
  growing = growing.filter((g) => nowT - g.t0 < 900);
  if (peGrow && peMesh) {
    const {n, prevN, t0, H} = peGrow, m4 = new THREE.Matrix4(); let k = 0, busy = false;
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const old = r < prevN && c < prevN, u = old ? 1 : Math.min(1, Math.max(0, (nowT - t0 - (r + c) * 35) / 400));
      if (u < 1) busy = true;
      const e = Math.max(0.001, 1 - (1 - u) ** 3);
      m4.makeScale(e, e, e).setPosition(-H + c + 0.5, 0.25 * e, -H + r + 0.5); peMesh.setMatrixAt(k++, m4);
    }
    peMesh.instanceMatrix.needsUpdate = true; if (!busy) peGrow = null;
  }
  // PEs
  if (peMesh && C.info && C.mode === "stream") {
    const n = C.info.n, now = C.curT ?? 0, base = PE_IDLE(), hot = new THREE.Color(css("--s1")), wt = new THREE.Color(css("--s3"));
    const pw = new THREE.Color(css("--seq4"));
    while (C.rows.length && C.rows[0] < now - 2 * n) C.rows.shift();
    while (C.wbeats.length && C.wbeats[0] < now - n) C.wbeats.shift();
    const rowSet = new Set(C.rows), wActive = C.wbeats.length > 0;
    const pa = C.powerMode ? (C.lastPower.array || 0) / (n * n) : 0;
    let k = 0, c = new THREE.Color();
    for (let r = 0; r < n; r++) for (let q = 0; q < n; q++) {
      let on = C.res > 1 ? (C.rowRate || 0) : (rowSet.has(now - r - q) ? 1 : 0);
      if (C.powerMode) c.copy(base).lerp(pw, Math.min(1, pa / maxPe()));
      else c.copy(base).lerp(on ? hot : (wActive ? wt : base), on ? Math.min(1, 0.35 + on) : (wActive ? 0.35 : 0));
      peMesh.setColorAt(k++, c);
    }
    peMesh.instanceColor.needsUpdate = true;
  }
  // blocks: power heat or activity tint, fill bars, refresh flash
  if (C.info && C.mode === "stream") {
    const s = C.lastSample || {}, active = {wbuf: s.wbeat + s.dmarw, abuf: s.row + s.dmara + s.poolrd, acc: s.acc + s.actinj,
      postproc: s.ppin + s.actinj, obuf: s.ppout + s.obre, pbuf: s.dmarp, dma: s.busy, control: s.fetch, memory: s.dmar + s.dmaw + s.fetch, dram: s.dmar + s.dmaw + s.fetch};
    const maxP = Math.max(1e-6, ...Object.values(C.lastPower));
    for (const [name, m] of Object.entries(chip)) {
      if (!m?.isMesh || name.endsWith("_fill") || name === "array") continue;
      const blk = m.userData.block;
      const emis = m.material.emissive;
      if (C.powerMode) {
        const p = C.lastPower[POWER_BLOCK[blk]] || 0;
        emis.copy(new THREE.Color(css("--seq4"))).multiplyScalar(Math.min(1, p / maxP) * 0.9);
      } else {      // activity: the block's own colour glows (no hue change)
        const a = Math.min(1, (active[blk] || 0) / (C.res || 1));
        emis.copy(m.userData.base || new THREE.Color(0)).multiplyScalar(a * 0.7);
      }
      if (blk === "memory" && C.refresh) emis.copy(new THREE.Color(css("--serious")));
      if (blk === hovered) emis.add(new THREE.Color(css("--accent")).multiplyScalar(0.35));
    }
    const sem = C.sem;                     // channels: A = 0, O = 1, W = 2; d2c 0..3, c2d 4..7
    const setFill = (name, v) => { const f = chip[name + "_fill"]; if (f) { f.scale.y = Math.max(0.01, v * 5); f.visible = v > 0.01; f.position.y = chip[name].position.y + dims(chip[name]).height / 2 + 0.1 * f.scale.y; } };
    setFill("abuf", Math.min(1, sem[0] / 2)); setFill("wbuf", Math.min(1, sem[2] / 2));
    setFill("obuf", Math.min(1, sem[5] / 2)); setFill("acc", Math.min(1, (C.inflight || 0) / (2 * C.info.n)));
  }
  if (C.mode !== "stream" && C.mode !== "live") {
    for (const [name, m] of Object.entries(chip)) {
      if (!m?.isMesh || name.endsWith("_fill") || !m.material.emissive) continue;
      m.material.emissive.copy(m.userData.block === hovered ? new THREE.Color(css("--accent")).multiplyScalar(0.35) : new THREE.Color(0));
    }
  }
  // particles
  if (particles) {
    const live = particles.userData.live, pos = particles.geometry.attributes.position.array, col = particles.geometry.attributes.color.array;
    const step = (C.playing || C.mode === "live") ? dt * 1.6 : 0;   // particle travel, in path lengths per second
    for (const p of live) p.u += step;
    particles.userData.live = live.filter((p) => p.u < 1);
    let i = 0;
    for (const p of particles.userData.live) {
      if (p.u < 0 || !p.path) continue;            // not started yet (Live staggers its particles)
      const v = along(p.path, p.u); pos[3 * i] = v.x + p.jit * 0.2; pos[3 * i + 1] = v.y; pos[3 * i + 2] = v.z + p.jit * 0.2;
      col[3 * i] = p.col.r; col[3 * i + 1] = p.col.g; col[3 * i + 2] = p.col.b; i++;
    }
    for (; i < particles.userData.n; i++) { pos[3 * i + 1] = -100; }
    particles.geometry.attributes.position.needsUpdate = true; particles.geometry.attributes.color.needsUpdate = true;
  }
  renderer.render(scene, camera);
}
let peMax = 1e-6;
function maxPe() { return peMax = Math.max(peMax * 0.999, (C.lastPower.array || 0) / ((C.info?.n || 8) ** 2), 1e-9); }

function nowPanel() {
  if (!C.info) return;
  const s = C.lastSample || {}, mhz = C.info.clock_mhz, sem = C.sem;
  $("c-now").innerHTML = `${t("chip.now.cycle", {t: fmt(C.curT), us: fmt((C.curT || 0) / mhz, 2), res: fmt(C.res || 1)})}${C.curImage != null ? t("chip.now.image", {i: C.curImage}) : ""}<br>
    ${t("chip.now.flow", {row: fmt(s.row ?? 0), w: fmt(s.wbeat ?? 0), acc: fmt(s.acc ?? 0), out: fmt(s.ppout ?? 0)})}<br>
    ${t("chip.now.dma", {r: fmt(s.dmar ?? 0), w: fmt(s.dmaw ?? 0), out: fmt(C.out), fetch: fmt(s.fetch ?? 0)})}<br>
    ${t("chip.now.rings", {w: sem[2], a: sem[0], o: sem[5]})}<br>
    ${C.refresh ? `<b style='color:var(--serious)'>${t("chip.now.refresh")}</b>` : t("chip.now.no_refresh")} · ${t("chip.now.buffered", {n: fmt(C.chunks.length)})}`;
  const e = C.energy[C.energyCase], tot = Object.values(e).reduce((a, x) => a + x, 0);
  const p = C.lastPower, ptot = Object.values(p).reduce((a, x) => a + x, 0);
  $("c-power-tab").innerHTML = `<table><tr><th>${t("chip.pw.block")}</th><th class="num">${t("chip.pw.power")}</th><th class="num">${t("chip.pw.energy")}</th></tr>${
    C.info.blocks.map((b) => `<tr><td>${esc(b)}</td><td class="num">${fmt(p[b] || 0, 3)}</td><td class="num">${fmt((e[b] || 0) / 1e6, 2)}</td></tr>`).join("")}
    <tr><td><b>${t("chip.pw.total")}</b></td><td class="num"><b>${fmt(ptot, 3)}</b></td><td class="num"><b>${fmt(tot / 1e6, 2)}</b></td></tr></table>
    <label class="sub"><input type="radio" name="ecase" value="optimistic" ${C.energyCase === "optimistic" ? "checked" : ""}> ${t("chip.pw.optimistic")}</label>
    <label class="sub"><input type="radio" name="ecase" value="pessimistic" ${C.energyCase === "pessimistic" ? "checked" : ""}> ${t("chip.pw.pessimistic")}</label>`;
  document.querySelectorAll("input[name=ecase]").forEach((r) => r.onchange = () => { C.energyCase = r.value; powerEma = {}; });
}

function legend() {
  const el = $("c-legend"); if (!el) return;
  if (C.mode === "evo") { el.innerHTML = t("chip.lg.evo"); return; }
  if (C.mode === "live" && !C.no3d) { el.innerHTML = ""; el.style.display = "none"; return; }
  el.style.display = "";
  if (C.mode !== "stream" && C.mode !== "live") return;
  if (C.no3d) { el.innerHTML = t("chip.lg.no3d", {e: esc(C.no3d)}); return; }
  el.innerHTML = C.powerMode
    ? t("chip.lg.power")
    : `<span style="color:var(--s1)">●</span> ${t("chip.lg.rows")} · <span style="color:var(--s3)">●</span> ${t("chip.lg.weights")} · <span style="color:var(--s2)">●</span> ${t("chip.lg.post")} · <span style="color:var(--s4)">●</span> ${t("chip.lg.out")} · <span style="color:var(--serious)">■</span> ${t("chip.lg.refresh")} · ${t("chip.lg.click")}`;
}

function pick(e) {
  const r = e.target.getBoundingClientRect();
  mouse.x = ((e.clientX - r.left) / r.width) * 2 - 1; mouse.y = -((e.clientY - r.top) / r.height) * 2 + 1;
  raycaster.setFromCamera(mouse, camera);
  const hit = raycaster.intersectObjects(pickables, false)[0];
  if (!hit) return;
  const blk = hit.object.userData.block, p = $("c-pick");
  p.style.display = "block";
  const onDie = !["dram", "axil", "axi"].includes(blk);
  p.innerHTML = `<b>${esc(BLOCK_LABEL[blk] || blk)}</b><br>${onDie ? `<a href="#" id="c-goto">${t("chip.pick.goto")}</a>` : t("chip.pick.offdie")}`;
  if (onDie) $("c-goto").onclick = (ev) => { ev.preventDefault(); window.dispatchEvent(new CustomEvent("pulsar-highlight", {detail: {block: blk}})); };
}

// ---------------------------------------------------------------- modes
const MODE_EXTRA = {};          // later modes register here: {enter, leave}
export function registerMode(name, fns) { MODE_EXTRA[name] = fns; }
function setMode(mode) {
  const prev = C.mode; C.mode = mode;
  document.querySelectorAll("#c-modes button").forEach((b) => b.setAttribute("aria-selected", b.dataset.mode === mode));
  const show = (id, on) => { const el = $(id); if (el) el.hidden = !on; };
  show("c-ctl-stream", mode === "stream"); show("c-side-stream", mode === "stream"); show("c-charts-stream", mode === "stream");
  show("c-ctl-evo", mode === "evo"); show("c-side-evo", mode === "evo"); show("c-charts-evo", mode === "evo");
  MODE_EXTRA[prev]?.leave?.();
  if (mode === "evo") { C.evoShown = null; if (C.evo) showCommit(C.evoIdx >= 0 ? C.evoIdx : C.evo.points.length - 1, false); legend(); }
  else if (mode === "stream") { buildChip(C.info?.n || 8); legend(); }
  if (MODE_EXTRA[mode]) MODE_EXTRA[mode].enter?.();
  else show("c-mode-other", false);
}

// ---------------------------------------------------------------- Evolution
function onEvolution(evo) {
  if (!evo || !evo.points) return;
  const prevLen = C.evo?.points.length || 0, atEnd = C.evoIdx < 0 || C.evoIdx >= prevLen - 1;
  C.evo = evo;
  const sl = $("e-slider"); if (!sl) return;
  sl.max = String(evo.points.length - 1);
  if (C.evoIdx < 0) C.evoIdx = evo.points.length - 1;
  if ($("e-follow").checked && atEnd && evo.points.length !== prevLen && prevLen) C.evoIdx = evo.points.length - 1;   // a new commit
  sl.value = String(C.evoIdx);
  if (C.mode === "evo") showCommit(C.evoIdx, false);
  drawEvoCharts();
}
let historyTimer = null;
function playHistory() {
  if (historyTimer) { clearInterval(historyTimer); historyTimer = null; $("e-play").textContent = t("chip.evo.play"); return; }
  $("e-play").textContent = t("chip.stop"); let i = 0; showCommit(0, true);
  historyTimer = setInterval(() => { i++; if (!C.evo || i >= C.evo.points.length) { playHistory(); return; } showCommit(i, true); }, 1800);
}
function showCommit(i, user) {
  if (!C.evo) return;
  const pts = C.evo.points; i = Math.max(0, Math.min(pts.length - 1, i));
  const prevIdx = C.evoShown, p = pts[i], prev = prevIdx != null ? pts[prevIdx] : null;
  C.evoIdx = i; $("e-slider").value = String(i);
  if (user) $("e-follow").checked = i === pts.length - 1;
  const sameShape = prev && prev.arch.n === p.arch.n && prev.arch.blocks.join() === p.arch.blocks.join();
  if (C.mode === "evo" && (!sameShape || C.evoShown == null)) {
    const pres = presentSet(p.arch.blocks), before = prev ? presentSet(prev.arch.blocks) : new Set();
    const forward = !prev || prevIdx < i;
    buildChip(p.arch.n || 1, pres, forward ? {blocks: new Set([...pres].filter((b) => !before.has(b))), prevN: prev?.arch.n || 0} : null);
    if (!p.arch.n) label(t("chip.evo.no_rtl_skeleton"), 0, 2, 0, 1.4);
  }
  C.evoShown = i;
  const d = fmtDateTime(p.time);
  $("e-commit").innerHTML = `<b class="eng">${esc(evoShort(p))} · </b>${esc(evoSubject(p))} <span class="muted">· ${d} · ${t("chip.evo.pos", {i: i + 1, n: pts.length})}</span>`;
  const a = p.arch, pr = a.params || {};
  $("e-arch").innerHTML = `<div class="big">${a.n ? `${a.n}×${a.n}` : "—"}</div><div class="sub">${a.n ? tp("chip.evo.cells", a.n * a.n) : t("chip.evo.no_rtl")}</div>
    <div style="margin-top:6px">${t("chip.evo.counts", {lines: fmt(a.counts.rtl_lines), tests: fmt(a.counts.tests), adrs: fmt(a.counts.adrs)})}</div>
    <div class="eng" style="margin-top:6px">${t("chip.evo.blocks")} ${a.blocks.map((b) => esc(b)).join(", ") || "—"}<br>
    ${Object.keys(pr).length ? Object.entries(pr).filter(([k]) => /N$|AXI|ROWS|LANES|LUT|MAX/.test(k)).map(([k, v]) => `${esc(k)} = ${esc(v)}`).join(", ") + "<br>" : ""}
    ${t("chip.evo.rtl_files", {n: fmt(a.counts.rtl_files)})}</div>`;
  const pm = prev?.metrics || {};
  const rows = Object.entries(p.metrics).filter(([, m]) => m.value != null);
  $("e-metrics").innerHTML = rows.length ? `<table>${rows.map(([k, m]) => {
    const pv = pm[k]?.value, dv = pv != null && pv !== m.value ? m.value - pv : null;
    return `<tr><td>${esc(String(m.name).replace(/\s*\([^()]*\)\s*$/, ""))}${/\(([^()]*)\)\s*$/.test(m.name) ? `<span class="ii" tabindex="0" data-tip="${esc(/\(([^()]*)\)\s*$/.exec(m.name)[1])}">i</span>` : ""}</td><td class="num">${m.unit === "%" ? t("chip.u.pct", {n: fmt(m.value, 3)}) : `${fmt(m.value, m.value < 100 ? 3 : 0)} ${esc(m.unit)}`}</td><td class="num muted">${dv != null ? (dv > 0 ? "+" : "") + fmt(dv, Math.abs(dv) < 100 ? 3 : 0) : ""}</td></tr>`; }).join("")}</table>` : t("chip.evo.no_metrics");
  const r = p.resources;
  $("e-res").innerHTML = !a.n ? t("chip.evo.nothing") : r == null ? `${t("chip.evo.queued")}${C.evo.synth_busy ? t("chip.evo.busy", {x: esc(C.evo.synth_busy)}) : ""}` : !r.ok ? `<span class="err">${t("chip.evo.synth_failed")}</span> <span class="mono">${esc((r.error || "").slice(-160))}</span>` :
    `<table>${["LUT", "FF", "DSP", "BRAM", "LUTRAM", "CARRY"].filter((k) => r.classes[k]).map((k) => `<tr><td>${k}</td><td class="num">${fmt(r.classes[k])}</td></tr>`).join("")}</table><span class="muted">${t("chip.evo.top", {top: esc(r.top), s: fmt(r.seconds, 1)})}</span>`;
  $("e-fpga").innerHTML = (p.fpga || []).length ? p.fpga.map((b) => `${esc(b.build)}: ${Object.entries(b.fmax).map(([c, f]) => t("chip.evo.fmax", {c: esc(c), f: fmt(f.achieved, 1), g: fmt(f.constraint)})).join(", ")} <span class="muted">${b.exact ? t("chip.evo.exact") : t("chip.evo.by_time")}</span>`).join("<br>") : t("chip.evo.no_builds");
  drawEvoCharts();
}
// the uncommitted working tree comes from the server with Russian text: show it by key
const evoShort = (p) => !p ? "" : p.hash === "worktree" ? t("chip.evo.wt_short") : p.short || "";
const evoSubject = (p) => p.hash === "worktree" ? t("chip.evo.wt_subject") : p.subject || "";
function drawEvoCharts() {
  if (!C.evo || C.mode !== "evo" || !window.lineChart) return;
  const pts = C.evo.points, col = css("--s1");
  const tip = (p) => `${evoShort(p)} ${evoSubject(p).slice(0, 40)}`;
  for (const k of ["LUT", "FF", "DSP"]) {
    const series = pts.map((p, i) => [i, p.resources?.classes?.[k], tip(p)]).filter((x) => x[1] != null);
    window.lineChart($("e-ch-" + k), [{name: k, color: col, points: series}], {h: 120, xLabel: t("chip.evo.commit"), zero: true, xticks: Math.min(6, pts.length - 1), xfmt: (v) => evoShort(pts[Math.round(v)])});
  }
  window.lineChart($("e-ch-lines"), [{name: t("chip.evo.rtl_lines"), color: col, points: pts.map((p, i) => [i, p.arch.counts.rtl_lines, tip(p)])}], {h: 120, xLabel: t("chip.evo.commit"), zero: true, xticks: Math.min(6, pts.length - 1), xfmt: (v) => evoShort(pts[Math.round(v)])});
}

// ---------------------------------------------------------------- Build by layers (7c.2)
const LY = {data: null, build: null, t0: 0, gap: 6, timer: null, objs: []};
const LAYER_Y = (k) => k * LY.gap;              // 0 place, 1 route, 2 timing, 3 synth
function lyClear() { for (const o of LY.objs) scene?.remove(o); LY.objs = []; }
function lyAdd(o) { scene.add(o); LY.objs.push(o); return o; }
registerMode("layers", {
  enter() {
    const o = $("c-mode-other"); o.hidden = false; o.className = "card"; o.style.marginBottom = "12px";
    const bs = (window.__labState?.().builds || []).filter((b) => b.frames?.length || b.nextpnr);
    // opened by a direct link before the first state arrived: enter again when the builds come
    if (!bs.length) window.__chipBuilds = () => { if (C.mode === "layers") { window.__chipBuilds = null; MODE_EXTRA.layers.leave(); MODE_EXTRA.layers.enter(); } };
    if (scene) { for (const o of [...scene.children]) if (o.isMesh || o.isPoints || o.isLine || o.isSprite || o.isInstancedMesh) scene.remove(o); chip = {}; pickables = []; peMesh = null; particles = null; }
    o.innerHTML = `<div style="display:flex;gap:10px;align-items:end;flex-wrap:wrap">
      <label>${t("chip.ly.build")}<br><select id="l-build">${bs.map((b) => `<option value="${esc(b.dir)}">${esc(b.name)}${b.running ? t("chip.running") : ""}</option>`).join("")}</select></label>
      <button class="chip" id="l-play">${t("chip.ly.replay")}</button>
      <label>${t("chip.gap")}<br><input type="range" id="l-gap" min="1" max="16" value="${LY.gap}"></label>
      <label class="sub"><input type="checkbox" id="l-live" checked> ${t("chip.ly.live")}</label></div>
      <div class="sub" id="l-info" style="margin-top:6px">${t("chip.loading")}</div>`;
    $("l-build").value = LY.build || (bs.find((b) => b.running) || bs.find((b) => (b.frames || []).some((f) => f.startsWith("snapshots/"))) || bs[0] || {}).dir || "";
    $("l-build").onchange = () => lyLoad(true);
    $("l-play").onclick = () => { LY.t0 = performance.now(); };
    $("l-gap").oninput = (e) => { LY.gap = +e.target.value; lyBuild(); };
    lyLoad(true);
    LY.timer = setInterval(() => { if ($("l-live")?.checked) lyLoad(false); }, 5000);
  },
  leave() { clearInterval(LY.timer); lyClear(); $("c-mode-other").hidden = true; },
});
async function lyLoad(restart) {
  const dir = $("l-build")?.value; if (!dir) return;
  LY.build = dir;
  const d = await (await fetch(`/api/layers?build=${encodeURIComponent(dir)}`)).json();
  const changed = JSON.stringify([d.files, d.route?.iters?.length, d.route?.stage]) !== JSON.stringify([LY.data?.files, LY.data?.route?.iters?.length, LY.data?.route?.stage]);
  LY.data = d;
  if (restart) LY.t0 = performance.now();
  if (restart || changed) lyBuild();
  const f = d.files || {}, r = d.route || {}, cp = d.timing?.paths?.[0];
  $("l-info").innerHTML = `${t("chip.ly.i.synth")} ${f.netlist ? `<span class="eng">${esc(f.netlist)} </span>(${t("chip.ly.cells", {n: fmt(Object.values(d.synth?.totals || {}).reduce((a, x) => a + x, 0))})})` : t("chip.not_yet")} ·
    ${t("chip.ly.i.place")} ${d.place ? `<span class="eng">${esc(d.place.name)}: </span>${t("chip.ly.cells", {n: fmt(d.place.total)})}${d.place.total > d.place.cells.length ? t("chip.ly.shown", {n: fmt(d.place.cells.length)}) : ""}` : t("chip.ly.no_snapshot")} ·
    ${t("chip.ly.i.route")} ${r.iters?.length ? t("chip.ly.iters", {n: fmt(r.iters.length), stage: esc(r.stage)}) : t("chip.not_yet")}${r.tiles?.length ? t("chip.ly.tiles", {n: fmt(r.tiles.length)}) : ""} ·
    ${t("chip.ly.i.timing")} ${cp ? t("chip.ly.crit_info", {d: fmt(cp.delay_ns, 3), p: fmt(cp.points.length), s: fmt(cp.steps)}) : t("chip.not_yet")}<br>
    <span class="muted eng">${t("chip.ly.note")}</span>`;
}
function lyBuild() {
  if (!scene || !THREE || !LY.data) return;
  for (const o of [...scene.children]) if (o.isMesh || o.isPoints || o.isLine || o.isSprite || o.isInstancedMesh) scene.remove(o);
  LY.objs = []; chip = {}; pickables = []; peMesh = null; particles = null;
  const d = LY.data, W = 40;
  const pe = d.place?.extent || [1, 1], D = W * (pe[1] + 1) / (pe[0] + 1);
  const toXZ = (x, y, ex) => [(x / (ex[0] + 1) - 0.5) * W, -(y / (ex[1] + 1) - 0.5) * D];
  const plane = (k, text, color) => {
    const m = lyAdd(new THREE.Mesh(rbox(W + 2, 0.18, D + 2, 1.2), mat(color, {transparent: true, opacity: 0.42, roughness: 0.25, clearcoat: 0.6, depthWrite: false})));
    m.position.set(0, LAYER_Y(k) - 0.1, 0);
    LY.objs.push(label(text, -W / 2 - 2, LAYER_Y(k) + 1, D / 2, 1.3));
  };
  plane(0, t("chip.ly.p.place"), "#3a3632"); plane(1, t("chip.ly.p.route"), "#3a3632"); plane(2, t("chip.ly.p.timing"), "#3a3632"); plane(3, t("chip.ly.p.synth"), "#3a3632");
  // placed cells: start in their block's cluster on the synthesis layer, land on their site
  const CLS = {logic: css("--s1"), dsp: css("--s2"), bram: css("--s3"), io: css("--s4")};
  const cells = d.place?.cells || [], n = cells.length;
  const blocks = [...new Set(cells.map((c) => c[3]))];
  const centre = Object.fromEntries(blocks.map((b, i) => { const a = 2 * Math.PI * i / Math.max(1, blocks.length); return [b, [Math.cos(a) * W * 0.32, Math.sin(a) * D * 0.32]]; }));
  if (n) {
    const g = new THREE.BufferGeometry(), from = new Float32Array(n * 3), to = new Float32Array(n * 3), col = new Float32Array(n * 3);
    let h = 7; const rnd = () => ((h = (h * 16807) % 2147483647) / 2147483647 - 0.5);
    cells.forEach(([x, y, cls, blk], i) => {
      const [cx, cz] = centre[blk]; const r = Math.sqrt(Math.random()) * 4;
      from.set([cx + rnd() * 6, LAYER_Y(3) + 0.3 + Math.abs(rnd()) * 2, cz + rnd() * 6], 3 * i);
      const [px, pz] = toXZ(x, y, pe); to.set([px, LAYER_Y(0) + 0.15, pz], 3 * i);
      const c = new THREE.Color(CLS[cls] || "#888"); col.set([c.r, c.g, c.b], 3 * i);
    });
    g.setAttribute("position", new THREE.BufferAttribute(from.slice(), 3)); g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    const pts = lyAdd(new THREE.Points(g, new THREE.PointsMaterial({size: 0.7, map: glow(), vertexColors: true, transparent: true, depthWrite: false, toneMapped: false})));
    pts.userData = {from, to, kind: "cells"};
    for (const b of blocks) {
      const tot = d.synth?.totals?.[b];
      LY.objs.push(label(tot ? t("chip.ly.blk_cells", {b, n: fmt(tot)}) : b, centre[b][0], LAYER_Y(3) + 3.2, centre[b][1], 0.9));
    }
  } else if (d.synth) {
    LY.objs.push(label(t("chip.ly.p.synth") + ": " + Object.entries(d.synth.totals).map(([b, v]) => `${b} ${fmt(v)}`).join(", "), 0, LAYER_Y(3) + 2, 0, 0.9));
  }
  // routing density (FASM) on the routing layer, flashing with the router's overuse per iteration
  const tiles = d.route?.tiles || [];
  if (tiles.length) {
    const re = d.route.extent, mx = Math.max(...tiles.map((t) => t[2]));
    const im = lyAdd(new THREE.InstancedMesh(new THREE.BoxGeometry(W / (re[0] + 1) * 0.9, 0.12, D / (re[1] + 1) * 0.9), mat(0xffffff, {transparent: true, opacity: 0.9}), tiles.length));
    const m4 = new THREE.Matrix4(), seq = ["--seq1", "--seq2", "--seq3", "--seq4"].map((v) => new THREE.Color(css(v)));
    tiles.forEach(([x, y, k], i) => { const [px, pz] = toXZ(x, y, re); m4.makeTranslation(px, LAYER_Y(1), pz); im.setMatrixAt(i, m4); im.setColorAt(i, seq[Math.min(3, Math.floor(4 * k / (mx + 1)))]); });
    im.userData.kind = "route";
  }
  // critical path on the timing layer
  const path = d.timing?.paths?.[0];
  if (path?.points?.length > 1) {
    const v = path.points.map((p) => { const [x, z] = toXZ(p.x, p.y, pe); return new THREE.Vector3(x, LAYER_Y(2) + 0.3, z); });
    const line = lyAdd(new THREE.Line(new THREE.BufferGeometry().setFromPoints(v), new THREE.LineBasicMaterial({color: css("--crit")})));
    line.userData.kind = "timing"; line.geometry.setDrawRange(0, 0); line.userData.n = v.length;
    for (const p of [v[0], v[v.length - 1]]) { const s = lyAdd(new THREE.Mesh(new THREE.SphereGeometry(0.4), mat(css("--crit")))); s.position.copy(p); }
    LY.objs.push(label(t("chip.ly.crit", {d: fmt(path.delay_ns, 3)}), v[v.length - 1].x, LAYER_Y(2) + 2, v[v.length - 1].z, 0.9));
  }
  cam.target.set(0, LAYER_Y(1.5), 0); cam.r = 64 + LY.gap * 3; cam.phi = 1.0;
  $("c-legend").innerHTML = `<span style="color:var(--s1)">●</span> ${t("chip.ly.lg.logic")} · <span style="color:var(--s2)">●</span> DSP · <span style="color:var(--s3)">●</span> BRAM · <span style="color:var(--s4)">●</span> ${t("chip.ly.lg.io")} · ${t("chip.ly.lg.route")} · <span style="color:var(--crit)">—</span> ${t("chip.ly.lg.crit")}`;
}
// animation of the layers: 0-3 s cells settle, then routing iterations flash, then the critical path draws
function lyFrame(now) {
  if (C.mode !== "layers" || !LY.data) return;
  const sec = (now - LY.t0) / 1000, iters = LY.data.route?.iters || [];
  for (const o of LY.objs) {
    const k = o.userData?.kind;
    if (k === "cells") {
      const u = Math.min(1, Math.max(0, (sec - 0.5) / 3)), e = u * u * (3 - 2 * u), {from, to} = o.userData;
      const pos = o.geometry.attributes.position.array;
      for (let i = 0; i < pos.length; i++) pos[i] = from[i] + (to[i] - from[i]) * e;
      o.geometry.attributes.position.needsUpdate = true;
    } else if (k === "route") {
      const it = Math.floor(Math.max(0, sec - 3.6) / 0.12), mx = Math.max(1, ...iters.map((r) => r[2]));
      const cur = iters[Math.min(iters.length - 1, it)];
      o.material.opacity = sec < 3.6 ? 0 : (cur && it < iters.length ? 0.25 + 0.75 * cur[2] / mx : 0.9);
      o.material.emissive?.set(it < iters.length && cur ? css("--serious") : "#000").multiplyScalar(cur && it < iters.length ? 0.5 * cur[2] / mx : 0);
      if (cur && it < iters.length) $("l-info") && ($("c-pick").style.display = "block", $("c-pick").innerHTML = t("chip.ly.iter", {i: cur[0], n: fmt(cur[2])}));
      else if (sec > 3.6 + iters.length * 0.12 && $("c-pick").innerHTML.startsWith(t("chip.ly.p.route"))) $("c-pick").style.display = "none";
    } else if (k === "timing") {
      const u = Math.min(1, Math.max(0, (sec - 4 - iters.length * 0.12) / 2));
      o.geometry.setDrawRange(0, Math.round(u * o.userData.n));
    }
  }
}

// ---------------------------------------------------------------- Virtual bench (7c.3)
const BN = {info: null, axi: null, sel: [], t0: 0, t1: 0, timer: null, waves: null};
const BENCH_DEFAULT = ["clk_i", "m_axi_arvalid", "m_axi_arready", "m_axi_araddr", "m_axi_rvalid", "m_axi_rready",
  "m_axi_rlast", "m_axi_awvalid", "m_axi_awready", "m_axi_wvalid", "m_axi_wready", "m_axi_wlast", "m_axi_bvalid"];
registerMode("bench", {
  enter() {
    const die = $("c-3d").closest(".die"); if (die) die.hidden = true;
    const o = $("c-mode-other"); o.hidden = false; o.className = ""; o.style.marginBottom = "12px";
    o.innerHTML = `
    <div class="grid" style="grid-template-columns:repeat(auto-fill,minmax(260px,1fr));margin-bottom:12px">
      <div class="card"><h3>${t("chip.bn.freq")}</h3><div id="b-freq" class="sub">—</div></div>
      <div class="card"><h3>${t("chip.bn.watt")}</h3><div id="b-watt" class="sub">—</div></div>
      <div class="card" style="grid-column:span 2"><h3>${t("chip.bn.tests")}</h3><div id="b-tests" class="sub">—</div></div>
    </div>
    <div class="card" style="margin-bottom:12px" id="b-scope-card"><h3>${t("chip.bn.scope")} <span class="muted eng" id="b-vcd"></span></h3>
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:6px">
        <button class="chip" id="b-zin">＋</button><button class="chip" id="b-zout">－</button>
        <button class="chip" id="b-left">◀</button><button class="chip" id="b-right">▶</button><button class="chip" id="b-all">${t("chip.bn.all")}</button>
        <select id="b-add" style="max-width:320px"><option value="">${t("chip.bn.add")}</option></select>
        <span class="sub" id="b-cursor"></span></div>
      <canvas id="b-scope" width="1400" height="420" style="width:100%;cursor:crosshair"></canvas></div>
    <div class="card" id="b-axi-card"><h3>${t("chip.bn.axi")} <span class="ii" tabindex="0" data-tip="${t("chip.bn.axi_tip")}">i</span></h3><div id="b-axi" class="scroll" style="max-height:380px"></div></div>`;
    $("b-zin").onclick = () => bnZoom(0.5); $("b-zout").onclick = () => bnZoom(2);
    $("b-left").onclick = () => bnPan(-0.4); $("b-right").onclick = () => bnPan(0.4);
    $("b-all").onclick = () => { BN.t0 = 0; BN.t1 = BN.info?.end || 0; bnWaves(); };
    $("b-add").onchange = (e) => { if (e.target.value) { BN.sel.push(e.target.value); e.target.value = ""; bnWaves(); } };
    $("b-scope").onmousemove = bnCursor;
    bnLoad(); bnTests();
    BN.timer = setInterval(() => { bnTests(); bnInstruments(); }, 2000);
  },
  leave() { clearInterval(BN.timer); const die = $("c-3d").closest(".die"); if (die) die.hidden = false; $("c-mode-other").hidden = true; },
});
async function bnLoad() {
  const info = await (await fetch("/api/bench/info")).json();
  if (info.error) { $("b-vcd").textContent = info.error; BN.info = null; bnInstruments(); return; }
  const fresh = !BN.info || BN.info.mtime !== info.mtime;
  BN.info = info;
  $("b-vcd").textContent = `${info.vcd} · ${new Date(info.mtime * 1000).toLocaleTimeString(locale())} · ${t("chip.bn.signals", {n: fmt(info.signals.length)})}`;
  const names = info.signals.map((x) => x.name);
  if (fresh) {
    BN.sel = BENCH_DEFAULT.map((d) => names.find((n) => n === d || n.endsWith("." + d))).filter(Boolean);
    const per = info.clock?.period || 1; BN.t0 = 0; BN.t1 = Math.min(info.end, per * 120);
  }
  $("b-add").innerHTML = `<option value="">${t("chip.bn.add")}</option>` + info.signals.map((x) => `<option value="${esc(x.name)}">${esc(x.name)}${x.width > 1 ? ` [${x.width}]` : ""}</option>`).join("");
  BN.axi = await (await fetch("/api/bench/axi")).json();
  bnAxiTable(); bnWaves(); bnInstruments();
}
function bnZoom(k) { const c = (BN.t0 + BN.t1) / 2, h = (BN.t1 - BN.t0) * k / 2; BN.t0 = Math.max(0, Math.round(c - h)); BN.t1 = Math.round(c + h); bnWaves(); }
function bnPan(k) { const w = BN.t1 - BN.t0; BN.t0 = Math.max(0, Math.round(BN.t0 + w * k)); BN.t1 = BN.t0 + w; bnWaves(); }
async function bnWaves() {
  if (!BN.info) return;
  BN.waves = await (await fetch(`/api/bench/waves?names=${encodeURIComponent(BN.sel.join(","))}&t0=${BN.t0}&t1=${BN.t1}`)).json();
  bnDraw();
}
function bnDraw(cursorT = null) {
  const cv = $("b-scope"); if (!cv || !BN.waves) return;
  const g = cv.getContext("2d"), W = cv.width, L = 260, rowH = 30, names = BN.sel;
  cv.height = Math.max(120, 24 + names.length * rowH);
  g.fillStyle = css("--surface"); g.fillRect(0, 0, W, cv.height);
  const X = (t) => L + (W - L - 10) * (t - BN.t0) / Math.max(1, BN.t1 - BN.t0);
  g.font = "12px ui-monospace, monospace";
  // clock-cycle grid
  const per = BN.info.clock?.period;
  if (per && (BN.t1 - BN.t0) / per < 300) {
    g.strokeStyle = css("--grid"); g.lineWidth = 1;
    for (let t = Math.ceil(BN.t0 / per) * per; t <= BN.t1; t += per) { g.beginPath(); g.moveTo(X(t), 0); g.lineTo(X(t), cv.height); g.stroke(); }
  }
  names.forEach((n, i) => {
    const y0 = 12 + i * rowH, y1 = y0 + rowH - 10, w = BN.waves.signals[n];
    g.fillStyle = css("--ink2"); g.fillText(n.length > 34 ? "…" + n.slice(-33) : n, 8, y0 + 13);
    if (!w) return;
    const ch = w.changes; g.strokeStyle = css(i % 2 ? "--s2" : "--s1"); g.lineWidth = 1.5; g.fillStyle = css("--ink");
    for (let k = 0; k < ch.length; k++) {
      const [t, v] = ch[k], tn = k + 1 < ch.length ? ch[k + 1][0] : BN.t1;
      const xa = Math.max(L, X(t)), xb = Math.min(W - 10, X(tn)); if (xb < L) continue;
      if (w.width === 1) {
        const yy = v === "1" ? y0 + 2 : v === "0" ? y1 : (y0 + y1) / 2;
        g.beginPath(); g.moveTo(xa, yy); g.lineTo(xb, yy); g.stroke();
        if (k + 1 < ch.length && xb < W - 10) { g.beginPath(); g.moveTo(xb, y0 + 2); g.lineTo(xb, y1); g.stroke(); }
      } else {
        g.beginPath(); g.moveTo(xa, (y0 + y1) / 2); g.lineTo(xa + 3, y0 + 2); g.lineTo(xb - 3, y0 + 2); g.lineTo(xb, (y0 + y1) / 2);
        g.lineTo(xb - 3, y1); g.lineTo(xa + 3, y1); g.closePath(); g.stroke();
        if (xb - xa > 40) g.fillText(String(v), xa + 5, y0 + 13);
      }
    }
  });
  if (cursorT != null) { g.strokeStyle = css("--crit"); g.beginPath(); g.moveTo(X(cursorT), 0); g.lineTo(X(cursorT), cv.height); g.stroke(); }
}
function bnCursor(e) {
  if (!BN.waves || !BN.info) return;
  const r = e.target.getBoundingClientRect(), W = e.target.width, L = 260, x = (e.clientX - r.left) * W / r.width;
  if (x < L) return;
  const tc = BN.t0 + (x - L) / (W - L - 10) * (BN.t1 - BN.t0), per = BN.info.clock?.period || 1;
  const ps = BN.info.timescale_ps;
  $("b-cursor").textContent = t("chip.bn.cursor", {ns: fmt(tc * ps / 1000, 1), c: fmt(Math.floor(tc / per))});
  bnDraw(tc);
}
function bnAxiTable() {
  const a = BN.axi; if (!a || a.error) { $("b-axi").innerHTML = `<div class="sub">${esc(a?.error || t("chip.bn.nodata"))}</div>`; return; }
  $("b-axi").innerHTML = `<div class="sub">${t("chip.bn.axi_sum", {r: fmt(a.reads), w: fmt(a.writes), clk: esc(a.clock?.name || ""), mhz: fmt(a.clock?.mhz, 1)})}</div>
  <table><tr><th>#</th><th>${t("chip.bn.th.type")}</th><th class="num">${t("chip.bn.th.cycle")}</th><th>${t("chip.bn.th.addr")}</th><th class="num">${t("chip.bn.th.beats")}</th><th>ID</th><th class="num">${t("chip.bn.th.lat")}</th><th class="num">${t("chip.bn.th.end")}</th></tr>
  ${a.transactions.map((x, i) => `<tr data-t="${x.t}" style="cursor:pointer"><td>${i}</td><td>${x.kind === "read" ? "AR→R" : "AW→W→B"}</td><td class="num">${x.cycle}</td><td class="mono">0x${x.addr.toString(16)}</td><td class="num">${x.beats}</td><td>${x.id ?? ""}</td>
    <td class="num">${x.latency ?? "—"}</td><td class="num">${x.kind === "read" ? (x.last ?? "—") : (x.resp ?? "—")}</td></tr>`).join("")}</table>`;
  $("b-axi").querySelectorAll("tr[data-t]").forEach((tr) => tr.onclick = () => {
    const per = BN.info.clock?.period || 1, t = +tr.dataset.t; BN.t0 = Math.max(0, t - 5 * per); BN.t1 = t + 60 * per; bnWaves();
    $("b-scope").scrollIntoView({behavior: "smooth", block: "center"});
  });
}
async function bnTests() {
  const st = await (await fetch("/api/bench/tests")).json(), el = $("b-tests"); if (!el) return;
  const prevRunning = BN.running; BN.running = Object.values(st).some((x) => x.running);
  el.innerHTML = Object.entries(st).map(([k, job]) => {
    const led = job.running ? ["run", "●", t("chip.bn.t.running")] : job.failed ? ["crit", "✕", `FAIL ${job.failed}`] : job.passed != null ? (job.passed ? ["good", "✓", `PASS ${job.passed}`] : ["", "–", t("chip.bn.t.skipped")]) : ["", "○", t("chip.bn.t.never")];
    return `<div style="display:flex;justify-content:space-between;gap:8px;align-items:center;padding:3px 0;border-bottom:1px solid var(--grid)">
      <span>${chipLbl(led[0], led[1], led[2])} ${esc(tk("chip.bn.test." + k, job.label))}${job.time != null ? ` <span class="muted">${t("chip.u.sec", {n: fmt(job.time, 1)})}</span>` : ""}</span>
      <button class="chip" data-run="${k}" ${job.running ? "disabled" : ""}>${t("chip.bn.run")}</button></div>`;
  }).join("");
  el.querySelectorAll("button[data-run]").forEach((b) => b.onclick = async () => { await fetch(`/api/bench/run?test=${b.dataset.run}`); bnTests(); });
  if (prevRunning && !BN.running) bnLoad();       // a run finished: new VCD / results
}
function chipLbl(cls, icon, label) { return `<span class="chip ${cls}"><b>${icon}</b>${esc(label)}</span>`; }
function bnInstruments() {
  const f = $("b-freq"); if (!f) return;
  const i = BN.info;
  f.innerHTML = (i ? `${t("chip.bn.vcd_clock", {mhz: fmt(i.clock?.mhz, 1), name: esc(i.clock?.name)})}<br>` : "") +
    ((i?.fpga || []).map((b) => `${esc(b.build)}: ${Object.entries(b.fmax || {}).map(([c, v]) => t("chip.bn.fmax", {c: esc(c), a: fmt(v.achieved, 1), g: fmt(v.constraint)})).join(", ")}`).join("<br>") || t("chip.bn.no_nextpnr"));
  const p = C.lastPower, tot = Object.values(p || {}).reduce((a, x) => a + x, 0);
  $("b-watt").innerHTML = tot ? t("chip.bn.watt_on", {w: fmt(tot, 3), label: esc(C.info?.label || "")}) : t("chip.bn.watt_off");
}

// ---------------------------------------------------------------- Silicon (7c.4)
const SI = {runs: null, run: null, meta: null, steps: [], gap: 1.2, cut: 99, objs: [], tex: {}, play: null, stepIdx: -1, show: {}};
const SI_COLOR = {nwell: "#b8b8b0", diff: "#2f9e44", tap: "#8fd19e", poly: "#e03131", licon1: "#5c5f66", li1: "#9c36b5",
  mcon: "#343a40", met1: "#1c7ed6", via: "#495057", met2: "#e8590c", via2: "#495057", met3: "#0ca678", via3: "#495057",
  met4: "#f59f00", via4: "#495057", met5: "#d6336c"};
function siOptions(keep) {
  const sel = $("s-run"); if (!sel) return;
  sel.innerHTML = SI.runs.runs.map((x) => `<option value="${esc(x.path)}">${esc(x.design)} · ${esc(x.run)}${x.done ? "" : t("chip.running")}</option>`).join("");
  sel.value = keep && SI.runs.runs.some((x) => x.path === keep) ? keep : SI.runs.runs[SI.runs.runs.length - 1].path;
}
registerMode("silicon", {
  async enter() {
    if (SI.entering) return;                 // opened twice (tab + #chip/silicon): once is enough
    SI.entering = true;
    try { await siEnter(); } finally { SI.entering = false; }
  },
  leave() { clearInterval(SI.play); SI.play = null; siClear(); $("c-mode-other").hidden = true; },
});
async function siEnter() {
    const o = $("c-mode-other"); o.hidden = false; o.className = "card"; o.style.marginBottom = "12px";
    o.innerHTML = `<div class="sub">${t("chip.si.loading_runs")}</div>`;
    const r = await (await fetch("/api/silicon/runs")).json(); SI.runs = r;
    const done = r.runs;               // finished runs and runs in progress (steps only)
    if (!done.length) { o.innerHTML = `<div class="sub">${t("chip.si.no_runs")}</div>`; return; }
    o.innerHTML = `<div style="display:flex;gap:10px;align-items:end;flex-wrap:wrap">
      <label>${t("chip.si.run")}<br><select id="s-run">${done.map((x) => `<option value="${esc(x.path)}">${esc(x.design)} · ${esc(x.run)}${x.done ? "" : t("chip.running")}</option>`).join("")}</select></label>
      <label>${t("chip.gap")}<br><input type="range" id="s-gap" min="0.2" max="6" step="0.1" value="${SI.gap}"></label>
      <label>${t("chip.si.cut")}<br><input type="range" id="s-cut" min="0" max="${LAYER_ORDER.length}" value="${LAYER_ORDER.length}"></label>
      <button class="chip" id="s-flow">${t("chip.si.flow")}</button>
      <button class="btn primary" id="s-deep" title="${t("chip.si.deep_title")}">${t("chip.si.deep")}</button>
      <span class="sub eng">${t("chip.si.hint")}</span></div>
      <div id="s-layers" class="sub" style="margin-top:8px;display:flex;flex-wrap:wrap;gap:6px"></div>
      <div id="s-metrics" class="sub" style="margin-top:8px"></div>`;
    siOptions(SI.run);
    $("s-run").onchange = () => siLoad();
    $("s-gap").oninput = (e) => { SI.gap = +e.target.value; siPlace(); };
    $("s-cut").oninput = (e) => { SI.cut = +e.target.value; siPlace(); };
    $("s-flow").onclick = () => siFlow();
    $("s-deep").onclick = () => siDeep();
    siLoad();
}
// Deep zoom: the GDS as map tiles rendered from geometry (silicon2d.js), fullscreen, Esc closes.
let siDeepView = null;
async function siDeep() {
  if (siDeepView) return;
  const host = document.createElement("div");
  host.className = "si-deep";
  host.innerHTML = `<button class="btn si-deep-close" title="${t("chip.si.close_title")}">${t("chip.si.close")}</button><div class="si-deep-view"></div>`;
  document.body.appendChild(host);
  const close = () => { siDeepView?.destroy?.(); siDeepView = null; host.remove(); document.removeEventListener("keydown", onKey); };
  const onKey = (e) => { if (e.key === "Escape") close(); };
  host.querySelector(".si-deep-close").onclick = close;
  document.addEventListener("keydown", onKey);
  try {
    const mod = await import("/static/silicon2d.js");
    siDeepView = mod.mountSiliconViewer(host.querySelector(".si-deep-view"), {run: SI.run, theme: "auto"});
  } catch (e) { host.querySelector(".si-deep-view").innerHTML = `<div class="placeholder err">${esc(e.message)}</div>`; }
}
const LAYER_ORDER = ["nwell", "diff", "tap", "poly", "licon1", "li1", "mcon", "met1", "via", "met2", "via2", "met3", "via3", "met4", "via4", "met5"];
function siClear() { for (const o of SI.objs) scene?.remove(o); SI.objs = []; }
async function siLoad() {
  SI.run = $("s-run").value;
  const m = SI.runs.metrics[SI.run] || {};
  const done = (SI.runs.runs.find((x) => x.path === SI.run) || {}).done;
  siClear();
  if (scene) for (const o of [...scene.children]) if (o.isMesh || o.isPoints || o.isLine || o.isSprite || o.isInstancedMesh) scene.remove(o);
  chip = {}; pickables = []; peMesh = null; particles = null;
  $("s-metrics").innerHTML = `<span class="chip run"><b>●</b>${t("chip.si.reading")}</span>`;
  const run = SI.run;
  SI.meta = done ? await (await fetch(`/api/silicon/layers?run=${encodeURIComponent(SI.run)}`)).json()
    : {extent_um: [0, 0, 1, 1], layers: [], pending: true};
  if (run !== SI.run) return;                    // the user picked another run meanwhile
  SI.steps = [];
  fetch(`/api/silicon/steps?run=${encodeURIComponent(SI.run)}`).then((r) => r.json()).then((st) => { if (run === SI.run) SI.steps = st; }).catch(() => {});
  $("s-layers").innerHTML = SI.meta.layers.map((l) => `<label class="chip" title="${t("chip.si.layer_title", {role: esc(tk("chip.role." + l.role, l.role)), n: fmt(l.shapes), c: fmt(100 * l.coverage, 1)})}">
    <input type="checkbox" data-l="${l.name}" ${SI.show[l.name] !== false ? "checked" : ""}> <span style="color:${SI_COLOR[l.name]}">■</span> ${esc(l.name)}</label>`).join("");
  $("s-layers").querySelectorAll("input[data-l]").forEach((c) => c.onchange = () => { SI.show[c.dataset.l] = c.checked; siPlace(); });
  if (SI.meta.pending) {
    $("s-metrics").innerHTML = t("chip.si.pending");
    siBuildPending(); return;
  }
  const fm = m.fmax_mhz_estimate || {}, tt = m.tiny_tapeout || {};
  const per = fmt(m.period_ns, 3);
  $("s-metrics").innerHTML = `<b>${esc(m.design)}</b> ${esc((m.params || []).join(" "))} · ${t("chip.si.m.target", {p: per})}<br>
    ${t("chip.si.m.die", {a: fmt(m.die_um2 / 1e6, 4), w: fmt(SI.meta.extent_um[2] - SI.meta.extent_um[0], 1), h: fmt(SI.meta.extent_um[3] - SI.meta.extent_um[1], 1),
      s: fmt(m.stdcell_um2 / 1e6, 4), i: fmt(m.instances), f: fmt(m.sequential), u: fmt(100 * m.utilization, 1)})}<br>
    ${t("chip.si.m.freq", {p: per, tt: fmt(fm.nom_tt_025C_1v80, 1), ss: fmt(fm.max_ss_100C_1v60, 1), ff: fmt(fm.nom_ff_n40C_1v95, 1)})}<br>
    ${t("chip.si.m.power", {f: fmt(1000 / m.period_ns, 0), tot: fmt(1000 * (m.power_w?.total || 0), 2), int: fmt(1000 * (m.power_w?.internal || 0), 2),
      sw: fmt(1000 * (m.power_w?.switching || 0), 2), leak: fmt(1e9 * (m.power_w?.leakage || 0), 0)})}<br>
    ${t("chip.si.m.checks", {magic: m.drc?.magic ?? "—", klayout: m.drc?.klayout ?? "—", lvs: m.lvs_errors ?? "—", ant: m.antenna_nets ?? "—", slew: m.max_slew_violations ?? "—"})}<br>
    ${t("chip.si.m.tt", {max: fmt(tt.max_tiles), run: fmt(tt.tiles_at_run_utilization), p45: fmt(tt.tiles_at_45pct), p60: fmt(tt.tiles_at_60pct), tile: `161 × ${fmt(111.52, 2)}`})}`;
  siBuild();
}
function siBuild() {
  if (!scene || !THREE || !SI.meta) return;
  for (const o of [...scene.children]) if (o.isMesh || o.isPoints || o.isLine || o.isSprite || o.isInstancedMesh) scene.remove(o);
  SI.objs = []; chip = {}; pickables = []; peMesh = null; particles = null;
  const [x0, y0, x1, y1] = SI.meta.extent_um, W = 60, D = W * (y1 - y0) / (x1 - x0);
  SI.W = W; SI.D = D;
  const base = new THREE.Mesh(new THREE.BoxGeometry(W, 0.4, D), mat("#6b6b66")); base.position.y = -0.25; scene.add(base); SI.objs.push(base);
  const loader = new THREE.TextureLoader();
  SI.planes = {};
  for (const name of LAYER_ORDER) {
    if (!SI.meta.layers.find((l) => l.name === name)) continue;
    const tex = loader.load(`/api/silicon/layer?run=${encodeURIComponent(SI.run)}&name=${name}`);
    tex.magFilter = THREE.NearestFilter;
    const m = new THREE.Mesh(new THREE.PlaneGeometry(W, D), new THREE.MeshBasicMaterial({color: SI_COLOR[name], alphaMap: tex, transparent: true,
      opacity: name.startsWith("via") || name === "mcon" || name === "licon1" ? 0.7 : 0.85, side: THREE.DoubleSide, depthWrite: false}));
    m.rotation.x = -Math.PI / 2; scene.add(m); SI.objs.push(m); SI.planes[name] = m;
    const l = label(name, -W / 2 - 3.5, 0, D / 2, 0.8); SI.objs.push(l); m.userData.label = l; l.userData.eng = true;
  }
  siPlace();
  cam.target.set(0, 4, 0); cam.r = 85; cam.phi = 0.95;
  $("c-legend").innerHTML = t("chip.si.legend");
  if (keyLight) keyLight.target.position.set(0, 0, 0);
}
function siPlace() {
  let k = 0;
  LAYER_ORDER.forEach((name, i) => {
    const m = SI.planes?.[name]; if (!m) return;
    const y = 0.05 + k * SI.gap; k++;
    m.position.y = y; m.userData.label.position.y = y;
    const vis = SI.show[name] !== false && i < SI.cut;
    m.visible = vis; m.userData.label.visible = vis && document.body.classList.contains("eng");
  });
}
async function siFlow(start = 0, once = false) {
  if (SI.play) { clearInterval(SI.play); SI.play = null; $("s-flow").textContent = t("chip.si.flow"); return; }
  if (!SI.steps.length) return;
  if (!once) $("s-flow").textContent = t("chip.stop");
  const loader = new THREE.TextureLoader(), W = SI.W, D = SI.D;
  const frame = new THREE.Group(); scene.add(frame); SI.objs.push(frame);
  frame.position.y = -6;
  const show = async (i) => {
    for (const c of [...frame.children]) frame.remove(c);
    const st = SI.steps[i], url = (kind) => `/api/silicon/stepimg?run=${encodeURIComponent(SI.run)}&dir=${encodeURIComponent(st.dir)}&kind=${kind}`;
    const plane = (kind, color, y) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(W, D), new THREE.MeshBasicMaterial({color, alphaMap: loader.load(url(kind)), transparent: true, side: THREE.DoubleSide, depthWrite: false}));
      m.rotation.x = -Math.PI / 2; m.position.y = y; frame.add(m);
    };
    const die = new THREE.Mesh(new THREE.BoxGeometry(W, 0.2, D), mat("#d9d8d2", {transparent: true, opacity: 0.6})); die.position.y = -0.2; frame.add(die);
    if (st.counts?.logic) plane("cells:logic", css("--s1"), 0.05);
    if (st.counts?.buffer) plane("cells:buffer", css("--s4"), 0.1);
    if (st.counts?.clock) plane("cells:clock", css("--s2"), 0.15);
    (st.wires || []).forEach((L, j) => plane("wires:" + L, SI_COLOR[L] || "#888", 0.4 + j * 0.3));
    const lab = label(t("chip.si.step", {step: tk("chip.si.step." + st.step, st.label), logic: fmt(st.counts?.logic), buf: fmt(st.counts?.buffer), clk: fmt(st.counts?.clock)}) +
      ((st.wires || []).length ? t("chip.si.wires") + st.wires.map((L) => `${L} ${fmt(st.wire_counts[L])}`).join(", ") : ""), 0, 3, D / 2 + 4, 1.1);
    frame.add(lab);
  };
  let i = start; await show(i);
  if (once) return;
  SI.play = setInterval(async () => { i = (i + 1) % SI.steps.length; await show(i); }, 2200);
}

// a run in progress: no GDS yet; show the flow's DEF steps on an empty die, refresh as they appear
function siBuildPending() {
  if (!scene || !THREE) return;
  for (const o of [...scene.children]) if (o.isMesh || o.isPoints || o.isLine || o.isSprite || o.isInstancedMesh) scene.remove(o);
  SI.objs = []; chip = {}; pickables = []; peMesh = null; particles = null; SI.planes = {};
  const st = SI.steps[SI.steps.length - 1], d = st?.die_um || [0, 0, 1, 1];
  SI.W = 60; SI.D = 60 * (d[3] - d[1]) / Math.max(1e-9, d[2] - d[0]);
  cam.target.set(0, 0, 0); cam.r = 85; cam.phi = 0.95;
  if (SI.steps.length) { SI.lastShown = -1; siShowLatest(); }
  else SI.objs.push(label(t("chip.si.wait_def"), 0, 2, 0, 1.2));
}
async function siShowLatest() {
  if (!SI.steps.length || SI.lastShown === SI.steps.length - 1) return;
  SI.lastShown = SI.steps.length - 1;
  if (SI.play) { clearInterval(SI.play); SI.play = null; }
  await siFlow(SI.steps.length - 1, true);
}
// live: the Lab pushes OpenLane status; reload this run's steps when a new DEF appears,
// and its GDS layers when the run has finished
window.__chipOpenlane = async (ol) => {
  if (C.mode !== "silicon" || !SI.run || !ol) return;
  const r = (ol.runs || []).find((x) => x.path === SI.run); if (!r) return;
  const known = SI.steps.length, defs = r.defs.filter((d) => /openroad-(floorplan|tapendcapinsertion|globalplacement|detailedplacement|cts|detailedrouting|fillinsertion)$/.test(d)).length;
  if (r.state === "done" && SI.meta?.pending) {               // finished: GDS available now
    SI.runs = await (await fetch("/api/silicon/runs")).json(); siOptions(SI.run); await siLoad(); return;
  }
  if (defs !== known) {
    SI.steps = await (await fetch(`/api/silicon/steps?run=${encodeURIComponent(SI.run)}`)).json();
    if (SI.meta?.pending) siShowLatest();
  }
};

// ---------------------------------------------------------------- Live: development on the chip
// Events from pulsar.lab.live (files on disk): edits by Claude Code (hook), test results,
// background Yosys block sizes. Live = follow new events; the timeline replays the session.
const LV = {data: null, applied: 0, follow: true, tv: 0, playing: false, speed: 600, last: 0,
  status: {}, flash: [], waves: [], pops: [], sizes: null, base: null, scale: {}, timer: null, objs: []};
const LV_COLOR = {edit: "--s3", grow: "--s4", ok: "--good", bad: "--crit", synth: "--s2"};
const lvName = (b) => tk("chip.lv.blk." + b, LV.data?.block_names?.[b] || b);
function lvMesh(b) { return b === "array" ? peMesh : chip[b]; }
function lvPos(b) {
  const m = lvMesh(b); if (!m || !THREE) return null;
  if (b === "array") return new THREE.Vector3(0, 1, 0);
  return m.position.clone().setY(m.position.y + (dims(m)?.height || 1) / 2);
}
registerMode("live", {
  enter() {
    show2("c-mode-other", false);
    const die = $("c-3d").closest(".die"); if (die) die.style.gridTemplateColumns = "1fr";   // the chip, full width
    buildChip(16); legend();
    const card = $("c-3d").parentElement;
    let tl = $("lv-tl");
    if (!tl) {
      tl = document.createElement("div"); tl.id = "lv-tl";
      tl.style.cssText = "position:absolute;left:10px;right:10px;bottom:8px;display:flex;gap:8px;align-items:center;background:var(--surface);padding:4px 8px;border-radius:8px;border:1px solid var(--ring)";
      tl.innerHTML = `<button class="chip" id="lv-play" title="${t("chip.lv.play")}">▶</button>
        <input type="range" id="lv-slider" min="0" max="1000" value="1000" style="flex:1">
        <select id="lv-speed" title="${t("chip.lv.speed")}">${[60, 600, 3600, 36000].map((v) => `<option value="${v}" ${v === LV.speed ? "selected" : ""}>×${fmt(v)}</option>`).join("")}</select>
        <button class="chip" id="lv-now" title="${t("chip.lv.now_title")}">${t("chip.lv.now")}</button><span class="sub" id="lv-clock"></span>`;
      card.appendChild(tl);
      const pop = document.createElement("div"); pop.id = "lv-pop";
      pop.style.cssText = "position:absolute;inset:0;pointer-events:none;overflow:hidden";
      card.appendChild(pop);
      $("lv-play").onclick = () => { if (LV.follow) lvSeek(0); LV.playing = !LV.playing; LV.follow = false; lvUi(); };
      $("lv-slider").oninput = (e) => { LV.playing = false; LV.follow = false; lvSeek(+e.target.value / 1000); lvUi(); };
      $("lv-speed").onchange = (e) => { LV.speed = +e.target.value; };
      $("lv-now").onclick = () => { LV.follow = true; LV.playing = false; lvSeek(1); lvUi(); };
    }
    tl.hidden = false; $("lv-pop").hidden = false;
    LV.follow = true; LV.playing = false;
    const st = window.__labState?.(); if (st?.live) LV.data = st.live;
    lvSeek(1);
    if (/#chip\/live\/play/.test(location.hash)) {       // #chip/live/play: time-lapse at once
      LV.speed = 600; if ($("lv-speed")) $("lv-speed").value = "600";
      lvSeek(0); LV.follow = false; LV.playing = true;
    }
    lvUi();
    LV.timer = setInterval(lvTick, 100);
  },
  leave() {
    clearInterval(LV.timer); LV.playing = false;
    for (const o of LV.objs) scene?.remove(o); LV.objs = [];
    const die = $("c-3d").closest(".die"); if (die) die.style.gridTemplateColumns = "";
    if ($("lv-tl")) $("lv-tl").hidden = true; if ($("lv-pop")) { $("lv-pop").hidden = true; $("lv-pop").innerHTML = ""; }
    for (const m of Object.values(chip)) if (m?.isMesh && m.material?.emissive) m.material.emissive.setRGB(0, 0, 0);
    if (peMesh) peMesh.material.emissive?.setRGB(0, 0, 0);
    legend();
  },
});
function show2(id, on) { const el = $(id); if (el) el.hidden = !on; }
function lvEvents() { return LV.data?.events || []; }
function lvSpan() {
  const ev = lvEvents(); if (!ev.length) return [Date.now() / 1000 - 1, Date.now() / 1000];
  return [ev[0].t, Math.max(ev[ev.length - 1].t, Date.now() / 1000)];
}
// Reset the chip to "nothing happened yet" and apply every event up to fraction f of the
// session without animation.
function lvSeek(f) {
  const [a, b] = lvSpan(); LV.tv = a + f * (b - a);
  LV.status = {}; LV.sizes = null; LV.base = null; LV.applied = 0; LV.flash = []; LV.waves = []; LV.pops = [];
  if ($("lv-pop")) $("lv-pop").innerHTML = "";
  const ev = lvEvents();
  while (LV.applied < ev.length && ev[LV.applied].t <= LV.tv) lvApply(ev[LV.applied++], false);
  for (const b of Object.keys(LV.scale)) LV.scale[b] = lvTarget(b);
}
function lvData(live) {
  const first = !LV.data?.events?.length;
  LV.data = live;
  if (C.mode === "live" && LV.playing && first) lvSeek(0);   // replay asked before the data came
  if (C.mode !== "live" || !LV.follow) return;
  const ev = lvEvents();
  if (LV.applied > ev.length) lvSeek(1);
  while (LV.applied < ev.length) lvApply(ev[LV.applied++], true);
  LV.tv = Date.now() / 1000; lvUi();
}
function lvTick() {
  const now = performance.now(), dt = LV.last ? (now - LV.last) / 1000 : 0; LV.last = now;
  if (LV.playing) {
    LV.tv += dt * LV.speed;
    const ev = lvEvents();
    // idle stretches of the session (no event for over two minutes) are skipped
    if (LV.applied < ev.length && ev[LV.applied].t - LV.tv > 120) LV.tv = ev[LV.applied].t - 5;
    while (LV.applied < ev.length && ev[LV.applied].t <= LV.tv) lvApply(ev[LV.applied++], true);
    const [, b] = lvSpan();
    if (LV.tv >= b) { LV.playing = false; LV.follow = true; }
    lvUi();
  } else if (LV.follow) { LV.tv = Date.now() / 1000; lvUi(true); }
}
function lvUi(clockOnly) {
  const [a, b] = lvSpan();
  if (!clockOnly && $("lv-slider")) $("lv-slider").value = String(Math.round(1000 * (LV.tv - a) / Math.max(1, b - a)));
  if ($("lv-play")) $("lv-play").textContent = LV.playing ? "❚❚" : "▶";
  if ($("lv-now")) $("lv-now").setAttribute("aria-pressed", LV.follow);
  if ($("lv-clock")) $("lv-clock").textContent = new Date(LV.tv * 1000).toLocaleTimeString(locale(), {hour: "2-digit", minute: "2-digit"});
}
function lvPopup(b, text, color) {
  if (!$("lv-pop")) return;
  LV.pops.push({b, text, color, t0: performance.now()});
  if (LV.pops.length > 6) LV.pops.shift();
}
function lvApply(e, anim) {
  const blocks = e.blocks || [];
  if (e.kind === "edit" || e.kind === "grow") {
    if (!anim) return;
    for (const b of blocks) {
      LV.flash.push({b, t0: performance.now(), color: css(LV_COLOR[e.kind])});
      lvParticles(b, e.kind === "grow" ? 60 : 24, css(LV_COLOR[e.kind]));
      if (e.kind === "grow") { const m = lvMesh(b); if (m && m !== peMesh) { m.scale.set(0.001, 0.001, 0.001); growing.push({m, t0: performance.now()}); } }
    }
    const b = blocks[0], n = e.plus != null ? t("chip.lv.lines", {d: `${e.plus ? "+" + fmt(e.plus) : ""}${e.minus ? " −" + fmt(e.minus) : ""}`}) : "";
    lvPopup(b, e.kind === "grow" ? t("chip.lv.new_module", {b: lvName(b)}) : `${lvName(b)}:${n || t("chip.lv.edit")}`, LV_COLOR[e.kind]);
  } else if (e.kind === "test") {
    for (const b of e.blocks_ok || []) LV.status[b] = "ok";
    for (const b of e.blocks_bad || []) LV.status[b] = "bad";
    if (!anim) return;
    LV.waves.push({t0: performance.now(), ok: e.ok});
    const b = (e.blocks_bad || [])[0] || (e.blocks_ok || [])[0] || "control";
    lvPopup(b, t("chip.lv.test", {label: e.label, r: e.ok ? "PASS" : "FAIL"}), e.ok ? "--good" : "--crit");
  } else if (e.kind === "synth") {
    const prev = LV.sizes; LV.sizes = e.sizes; if (!LV.base) LV.base = e.sizes;
    if (!anim || !prev) return;
    let best = null;
    for (const [b, v] of Object.entries(e.sizes.bits || {})) {
      const p = prev.bits?.[b]; if (!p || p === v) continue;
      const d = (v - p) / p; if (!best || Math.abs(d) > Math.abs(best[1])) best = [b, d];
    }
    if (best) lvPopup(best[0], t("chip.lv.synth", {b: lvName(best[0]), d: `${best[1] > 0 ? "+" : "−"}${fmt(Math.abs(best[1]) * 100, 1)}`}), "--s2");
  } else if (e.kind === "synth_error" && anim) lvPopup("control", t("chip.lv.synth_err"), "--crit");
}
// Block footprint follows its size in bits relative to the first synthesis of the session.
function lvTarget(b) {
  const v = LV.sizes?.bits?.[b], v0 = LV.base?.bits?.[b];
  if (!v || !v0) return 1;
  return Math.min(1.8, Math.max(0.5, Math.sqrt(v / v0)));
}
function lvParticles(b, n, color) {
  const to = lvPos(b); if (!to || !particles) return;
  const live = particles.userData.live, c = new THREE.Color(color);
  for (let i = 0; i < n && live.length < particles.userData.n; i++) {
    const a = Math.random() * Math.PI * 2, r = 30 + Math.random() * 10;
    const from = new THREE.Vector3(to.x + Math.cos(a) * r, 14 + Math.random() * 8, to.z + Math.sin(a) * r);
    live.push({path: [from, to.clone().setY(to.y + 3), to], u: -Math.random() * 0.6, col: c, jit: (Math.random() - 0.5) * 0.6});
  }
}
function lvFrame(now, dt) {
  if (C.mode !== "live" || !THREE || !scene) return;
  const pulse = 0.5 + 0.5 * Math.sin(now / 180);
  const good = new THREE.Color(css("--good")), bad = new THREE.Color(css("--crit"));
  const blocks = new Set([...Object.keys(chip).filter((k) => chip[k]?.isMesh && !k.endsWith("_fill")), "array"]);
  for (const b of blocks) {
    const m = lvMesh(b); if (!m?.material?.emissive) continue;
    const em = m.material.emissive; em.setRGB(0, 0, 0);
    const st = LV.status[b];
    if (st === "ok") em.copy(good).multiplyScalar(0.35);
    if (st === "bad") em.copy(bad).multiplyScalar(0.35 + 0.55 * pulse);
    for (const f of LV.flash) if (f.b === b) {
      const u = (now - f.t0) / 1200; if (u < 1) em.lerp(new THREE.Color(f.color), 1 - u);
    }
    // size: footprint scales smoothly toward the synthesised size
    if (m !== peMesh && !growing.some((g) => g.m === m)) {
      const t = lvTarget(b), cur = LV.scale[b] ?? 1, nxt = cur + (t - cur) * Math.min(1, dt * 2);
      LV.scale[b] = nxt; m.scale.set(nxt, 1, nxt);
    }
  }
  LV.flash = LV.flash.filter((f) => now - f.t0 < 1200);
  // test wave: a ring of light across the die
  for (const w of LV.waves) {
    if (!w.mesh) {
      w.mesh = new THREE.Mesh(new THREE.RingGeometry(0.8, 1.6, 64), new THREE.MeshBasicMaterial({color: css(w.ok ? "--good" : "--crit"), transparent: true, side: THREE.DoubleSide, depthWrite: false}));
      w.mesh.rotation.x = -Math.PI / 2; w.mesh.position.set(-6, 0.4, 3); scene.add(w.mesh); LV.objs.push(w.mesh);
    }
    const u = (now - w.t0) / 1600, r = 1 + u * 40;
    w.mesh.scale.set(r, r, r); w.mesh.material.opacity = Math.max(0, 0.7 * (1 - u));
    if (u >= 1) { scene.remove(w.mesh); LV.objs = LV.objs.filter((o) => o !== w.mesh); w.done = true; }
  }
  LV.waves = LV.waves.filter((w) => !w.done);
  // pop-ups next to their block
  const pop = $("lv-pop"); if (!pop || !camera) return;
  const W = pop.clientWidth, H = pop.clientHeight;
  LV.pops = LV.pops.filter((p) => now - p.t0 < 2600);
  const stack = {};                                   // several pop-ups at one block: one above the other
  pop.innerHTML = LV.pops.map((p) => {
    const v = lvPos(p.b); if (!v) return "";
    const k = stack[p.b] = (stack[p.b] ?? -1) + 1;
    v.y += 3 + (now - p.t0) / 900; v.project(camera);
    const x = (v.x + 1) / 2 * W, y = (1 - v.y) / 2 * H - k * 30, a = Math.min(1, 2.6 - (now - p.t0) / 1000);
    return `<div style="position:absolute;left:${x}px;top:${y}px;transform:translate(-50%,-100%);opacity:${a};background:var(--surface);border:1px solid var(--ring);border-left:3px solid var(${p.color});border-radius:6px;padding:2px 8px;font-size:13px;white-space:nowrap">${esc(p.text)}</div>`;
  }).join("");
}
