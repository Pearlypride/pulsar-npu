// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// Silicon deep zoom: a map-like 2-D viewer of the final GDS of an OpenLane run.
// Tiles come from /api/silicon/tile and are re-rendered from geometry at every level, so
// there is no pixelation from the whole die down to single cells and wires.
//   flat view      one opaque composite tile per position (layers=...), cheap to draw
//   exploded view  one tile per layer, each layer a plane of an oblique stack
// While finer tiles load, the nearest loaded coarser tile is drawn stretched.
//
//   const v = mountSiliconViewer(el, {run: "asic/top4/runs/RUN_...", theme: "auto"});
//   v.setExplode(1); await v.flyThrough(30); v.fullscreen(); v.destroy();

const GROUPS = {
  all: null,
  metal: ["li1", "mcon", "met1", "via", "met2", "via2", "met3", "via3", "met4", "via4", "met5"],
  feol: ["nwell", "diff", "tap", "poly", "licon1"],
};
const MAX_INFLIGHT = 6;
const MAX_TILES = 1400;
const STYLE_ID = "sv2d-style";
const CSS = `
.sv2d{position:relative;width:100%;height:100%;overflow:hidden;user-select:none;-webkit-user-select:none;
  font:12px/1.3 var(--sans,system-ui,-apple-system,"Segoe UI",sans-serif);color:var(--ink,#efe9df);outline:none;
  touch-action:none;background:var(--sv-bg,#1f1d1a)}
.sv2d canvas{position:absolute;inset:0;width:100%;height:100%;display:block;cursor:grab}
.sv2d canvas.drag{cursor:grabbing}
.sv2d .sv-panel{position:absolute;background:color-mix(in srgb,var(--raised,#2d2a26) 88%,transparent);
  backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border:1px solid var(--ring,rgba(255,244,228,.09));
  border-radius:10px;box-shadow:0 4px 18px rgba(0,0,0,.18)}
.sv2d .sv-legend{top:12px;right:12px;padding:6px;width:156px;max-height:calc(100% - 80px);overflow:auto}
.sv2d .sv-legend.collapsed .sv-rows,.sv2d .sv-legend.collapsed .sv-seg{display:none}
.sv2d .sv-head{display:flex;align-items:center;justify-content:space-between;padding:2px 4px 4px;
  color:var(--muted,#8e877b);font-size:11px;letter-spacing:.06em;text-transform:uppercase;cursor:pointer}
.sv2d .sv-seg{display:flex;gap:2px;padding:2px;margin:0 0 4px;background:var(--sunken,rgba(0,0,0,.15));border-radius:7px}
.sv2d .sv-seg button{flex:1;border:0;background:transparent;color:var(--ink2,#c0b8a9);font:inherit;font-size:11px;
  padding:3px 0;border-radius:5px;cursor:pointer}
.sv2d button:focus:not(:focus-visible){outline:none}
.sv2d .sv-seg button.on{background:var(--raised,#2d2a26);color:var(--ink,#efe9df);box-shadow:0 0 0 1px var(--ring,rgba(255,255,255,.08))}
.sv2d .sv-row{display:flex;align-items:center;gap:7px;padding:2px 4px;border-radius:5px;cursor:pointer;color:var(--ink,#efe9df)}
.sv2d .sv-row:hover{background:var(--sunken,rgba(0,0,0,.12))}
.sv2d .sv-row.off{color:var(--muted,#8e877b)}
.sv2d .sv-row.off .sv-sw{opacity:.18}
.sv2d .sv-sw{width:11px;height:11px;border-radius:3px;flex:none;box-shadow:inset 0 0 0 1px rgba(0,0,0,.15)}
.sv2d .sv-n{margin-left:auto;color:var(--muted,#8e877b);font-variant-numeric:tabular-nums;font-size:10.5px}
.sv2d .sv-scale{left:12px;bottom:12px;padding:6px 10px;display:flex;align-items:center;gap:10px;color:var(--ink2,#c0b8a9);
  font-variant-numeric:tabular-nums;font-size:11px}
.sv2d .sv-bar{height:6px;border:1.5px solid var(--ink,#efe9df);border-top:0;box-sizing:border-box}
.sv2d .sv-xy{color:var(--muted,#8e877b);min-width:150px}
.sv2d .sv-xy:empty{display:none}
.sv2d .sv-tools{right:12px;bottom:12px;display:flex;gap:2px;padding:3px}
.sv2d .sv-tools button{border:0;background:transparent;color:var(--ink2,#c0b8a9);width:28px;height:26px;border-radius:6px;
  cursor:pointer;display:grid;place-items:center;padding:0}
.sv2d .sv-tools button:hover{color:var(--ink,#efe9df);background:var(--sunken,rgba(0,0,0,.15))}
.sv2d .sv-tools button.on{color:var(--accent,#d9704c)}
.sv2d .sv-tools svg{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:1.6;stroke-linecap:round;stroke-linejoin:round}
.sv2d .sv-status{left:50%;top:50%;transform:translate(-50%,-50%);padding:14px 18px;min-width:240px;text-align:center;color:var(--ink2,#c0b8a9)}
.sv2d .sv-prog{height:3px;border-radius:2px;background:var(--sunken,rgba(0,0,0,.2));margin-top:10px;overflow:hidden}
.sv2d .sv-prog i{display:block;height:100%;width:0;background:var(--accent,#d9704c);transition:width .4s}
.sv2d.flying .sv-legend,.sv2d.flying .sv-tools{opacity:.35;transition:opacity .6s}
`;
const ICON = {
  minus: '<svg viewBox="0 0 16 16"><path d="M3.5 8h9"/></svg>',
  plus: '<svg viewBox="0 0 16 16"><path d="M3.5 8h9M8 3.5v9"/></svg>',
  fit: '<svg viewBox="0 0 16 16"><path d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10"/></svg>',
  explode: '<svg viewBox="0 0 16 16"><path d="M8 2 14 5 8 8 2 5Z"/><path d="M2 8.2 8 11.2 14 8.2M2 11.2 8 14.2 14 11.2"/></svg>',
  full: '<svg viewBox="0 0 16 16"><path d="M6 2.5H2.5V6M13.5 6V2.5H10M10 13.5h3.5V10M2.5 10v3.5H6"/></svg>',
};

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const easeOut = (t) => 1 - Math.pow(1 - t, 3);
const lerp = (a, b, t) => a + (b - a) * t;
// UI text and numbers follow the Lab language (/static/i18n.js, dictionary /static/i18n/chip.js)
const i18n = window.PULSAR_I18N;
const roleName = (r) => { const k = "chip.role." + r, s = i18n.t(k); return s === k ? r : s; };

function fmtCount(n) {
  if (n >= 1e6) return i18n.fmtFixed(n / 1e6, n >= 1e7 ? 0 : 1) + "M";
  if (n >= 1e3) return i18n.fmtFixed(n / 1e3, n >= 1e4 ? 0 : 1) + "k";
  return String(n);
}
function fmtLen(um) {
  if (um >= 1000) return i18n.t("chip.sv.mm", {n: i18n.fmt(+(um / 1000).toPrecision(3), 3)});
  if (um >= 1) return i18n.t("chip.sv.um", {n: i18n.fmt(+um.toPrecision(3), 3)});
  return i18n.t("chip.sv.nm", {n: i18n.fmt(+(um * 1000).toPrecision(3), 3)});
}

export function mountSiliconViewer(container, opts = {}) {
  const run = opts.run;
  const base = opts.base || "";
  let themePref = opts.theme || "auto";
  if (!document.getElementById(STYLE_ID)) {
    const st = document.createElement("style");
    st.id = STYLE_ID;
    st.textContent = CSS;
    document.head.appendChild(st);
  }
  // ------------------------------------------------------------------ DOM
  const root = document.createElement("div");
  root.className = "sv2d";
  root.tabIndex = 0;
  root.setAttribute("aria-label", i18n.t("chip.sv.aria"));
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d", { alpha: false });
  const legend = el("div", "sv-panel sv-legend");
  const scale = el("div", "sv-panel sv-scale");
  const bar = el("div", "sv-bar");
  const barLabel = el("span", "");
  const xy = el("span", "sv-xy");
  scale.append(bar, barLabel, xy);
  const tools = el("div", "sv-panel sv-tools");
  const status = el("div", "sv-panel sv-status");
  root.append(canvas, legend, scale, tools, status);
  if (getComputedStyle(container).position === "static") container.style.position = "relative";
  container.appendChild(root);
  function el(tag, cls) { const e = document.createElement(tag); if (cls) e.className = cls; return e; }

  // ------------------------------------------------------------------ state
  let geom = null, layers = [], S = 1, ext = [0, 0, 1, 1], maxZ = 0, tag = "";
  let W = 1, H = 1, dpr = 1;
  const view = { cx: 0, cy: 0, s: 1 };            // world um at the centre, CSS px per um
  let targetLs = 0;                                 // log of the target scale (smooth zoom)
  let anchor = null;                                // {sx, sy, wx, wy}: keep wx,wy under sx,sy
  let vel = null;                                   // pan inertia, CSS px per ms
  let explode = 0, explodeTarget = 0, layersReady = false, explodeAsked = 0;
  const vis = {}, visA = {}, fade = {};
  let theme = "dark";
  let mask = "", prevMask = "";
  let destroyed = false, raf = 0, dirty = true, lastT = performance.now(), frameNo = 0;
  let flight = null;                                // active fly-through
  const tweens = new Set();
  const tiles = new Map();                          // key -> {img, state, used, ctrl, url, t}
  let inflight = 0;
  const pinned = new Set();                         // keys never aborted (base levels, prefetch)
  let pollTimer = 0;
  const cleanups = [];

  function resolveTheme() {
    if (themePref === "dark" || themePref === "light") return themePref;
    const dt = document.documentElement.dataset.theme;
    if (dt === "dark" || dt === "light") return dt;
    return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  theme = resolveTheme();

  // ------------------------------------------------------------------ geometry / tiles
  const fitScale = () => Math.min(W, H) * 0.86 / Math.max(ext[2] - ext[0], ext[3] - ext[1], 1e-6);
  const minScale = () => fitScale() * 0.5;
  const maxScale = () => (256 * (1 << maxZ)) / S * 3;
  const level = (s) => clamp(Math.ceil(Math.log2((S * s * Math.min(dpr, 2)) / 256) - 0.3), 0, maxZ);
  const tileUm = (z) => S / (1 << z);

  function layerOpacity(L, z) {
    const p = tileUm(z) / 256;
    const [a, b] = geom.lod_um || [0.05, 0.6];
    const t = clamp(Math.log2(p / a) / Math.log2(b / a), 0, 1);
    return lerp(L.opacity, L.opacity_coarse ?? L.opacity, t);
  }

  function tileURL(kind, z, x, y) {
    const q = new URLSearchParams({ run, z, x, y, theme, v: tag });
    if (kind.startsWith("c:")) q.set("layers", kind.slice(2)); else q.set("layer", kind.slice(2));
    return `${base}/api/silicon/tile?${q}`;
  }
  const keyOf = (kind, z, x, y) => `${theme}|${kind}|${z}/${x}/${y}`;

  function request(kind, z, x, y, prio, pin) {
    const k = keyOf(kind, z, x, y);
    let t = tiles.get(k);
    if (t) {
      t.used = frameNo;
      if (t.state === "err" && performance.now() - t.t > 4000) tiles.delete(k);
      else {
        if (t.state === "queued") t.prio = Math.min(t.prio, prio);
        if (pin && t.state !== "ok") pinned.add(k);
        return t;
      }
    }
    t = { state: "queued", img: null, used: frameNo, prio, url: tileURL(kind, z, x, y), ctrl: null, t: 0 };
    tiles.set(k, t);
    if (pin) pinned.add(k);
    return t;
  }

  function pump() {
    if (inflight >= MAX_INFLIGHT) return;
    const q = [];
    for (const [k, t] of tiles) {
      if (t.state !== "queued") continue;
      if (t.used < frameNo - 1 && !pinned.has(k)) { tiles.delete(k); continue; }
      q.push([t.prio, k, t]);
    }
    q.sort((a, b) => a[0] - b[0]);
    for (const [, k, t] of q) {
      if (inflight >= MAX_INFLIGHT) break;
      load(k, t);
    }
  }

  function load(k, t) {
    t.state = "loading";
    t.ctrl = new AbortController();
    inflight++;
    fetch(t.url, { signal: t.ctrl.signal })
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.headers.get("X-Tile-Empty") ? null : r.blob().then((b) => createImageBitmap(b));
      })
      .then((img) => {
        if (destroyed || tiles.get(k) !== t) { img && img.close && img.close(); return; }
        t.img = img; t.state = "ok"; dirty = true;
      })
      .catch(() => { if (tiles.get(k) === t) { t.state = "err"; t.t = performance.now(); } })
      .finally(() => { inflight--; t.ctrl = null; pinned.delete(k); if (!destroyed) pump(); });
  }

  function abortStale() {
    for (const [k, t] of tiles) {
      if (t.state === "loading" && t.used < frameNo - 2 && !pinned.has(k)) {
        t.ctrl && t.ctrl.abort();
        tiles.delete(k);
      }
    }
  }

  function evict() {
    if (tiles.size <= MAX_TILES) return;
    const old = [...tiles].filter(([k, t]) => t.state !== "loading" && t.used < frameNo - 1 && !pinned.has(k)
                                              && !k.includes("|0/") && !k.includes("|1/"))
      .sort((a, b) => a[1].used - b[1].used);
    for (const [k, t] of old.slice(0, tiles.size - MAX_TILES * 0.85)) {
      t.img && t.img.close && t.img.close();
      tiles.delete(k);
    }
  }

  // nearest drawable source for tile (z, x, y) of a kind: itself or a loaded ancestor
  function source(kind, z, x, y, up = 99) {
    for (let k = 0; k <= Math.min(z, up); k++) {
      const t = tiles.get(keyOf(kind, z - k, x >> k, y >> k));
      if (t && t.state === "ok") {
        t.used = frameNo;
        if (!t.img) return { empty: true };
        const n = 1 << k, sz = 256 / n;
        return { img: t.img, sx: (x & (n - 1)) * sz, sy: (y & (n - 1)) * sz, sw: sz };
      }
    }
    return null;
  }

  // ------------------------------------------------------------------ projection
  // flat-relative screen offset (dx, dy) of world point = ((x - cx) s, -(y - cy) s);
  // exploded layers: screen = centre + A (dx, dy) + (0, off_k)
  function linear() {
    const tilt = smooth(0, 0.6, explode);
    const th = (-38 * Math.PI / 180) * tilt, q = 1 - 0.5 * tilt, k = 1 - 0.48 * tilt;
    const c = Math.cos(th) * k, s = Math.sin(th) * k;
    return [c, q * s, -s, q * c];                   // a, b, c, d (canvas order)
  }
  function inv([a, b, c, d]) { const det = a * d - b * c; return [d / det, -b / det, -c / det, a / det]; }
  function layerOffset(i, n) {
    const sep = smooth(0.2, 1, explode);
    const gap = Math.min(H * 0.44 / Math.max(n - 1, 1), 40);
    return -(i - (n - 1) / 2) * gap * sep;
  }
  function screenToWorld(sx, sy, A = linear()) {
    const [a, b, c, d] = inv(A);
    const ox = sx - W / 2, oy = sy - H / 2;
    const dx = a * ox + c * oy, dy = b * ox + d * oy;
    return [view.cx + dx / view.s, view.cy - dy / view.s];
  }

  // visible tile range at level z for a layer plane with vertical offset off
  function tileRange(z, A, off) {
    const [a, b, c, d] = inv(A);
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const [sx, sy] of [[0, 0], [W, 0], [0, H], [W, H]]) {
      const ox = sx - W / 2, oy = sy - H / 2 - off;
      const dx = a * ox + c * oy, dy = b * ox + d * oy;
      const wx = view.cx + dx / view.s, wy = view.cy - dy / view.s;
      x0 = Math.min(x0, wx); x1 = Math.max(x1, wx); y0 = Math.min(y0, wy); y1 = Math.max(y1, wy);
    }
    const T = tileUm(z), n = 1 << z;
    return [clamp(Math.floor((x0 - ext[0]) / T), 0, n - 1), clamp(Math.floor((x1 - ext[0]) / T), 0, n - 1),
            clamp(Math.floor((ext[3] - y1) / T), 0, n - 1), clamp(Math.floor((ext[3] - y0) / T), 0, n - 1),
            (x0 < ext[0] + S && x1 > ext[0] && y1 > ext[3] - S && y0 < ext[3])];
  }

  // ------------------------------------------------------------------ drawing
  function bg() { return (geom && geom.background && geom.background[theme]) || (theme === "dark" ? "#1f1d1a" : "#f5f0e8"); }

  function drawTile(src, X0, Y0, X1, Y1) {
    if (!src || src.empty) return;
    ctx.drawImage(src.img, src.sx, src.sy, src.sw, src.sw, X0, Y0, X1 - X0, Y1 - Y0);
  }

  function draw() {
    const t0 = dpr;
    ctx.setTransform(t0, 0, 0, t0, 0, 0);
    ctx.globalAlpha = 1;
    ctx.fillStyle = bg();
    ctx.fillRect(0, 0, W, H);
    if (!geom) return;
    const z = level(view.s);
    const T = tileUm(z), s = view.s;
    const drawn = layers.filter((L) => visA[L.name] * fade[L.name] > 0.004);
    frameNo++;
    if (explode < 0.002) {
      // flat: composite tiles, fallbacks: previous mask, then ancestors
      const [tx0, tx1, ty0, ty1, any] = tileRange(z, [1, 0, 0, 1], 0);
      const cz = drawn.every((L) => fade[L.name] >= 0.999);
      if (any && cz && mask) {
        const kind = "c:" + mask, pk = prevMask && prevMask !== mask ? "c:" + prevMask : null;
        const cxT = (view.cx - ext[0]) / T, cyT = (ext[3] - view.cy) / T;
        for (let y = ty0; y <= ty1; y++) for (let x = tx0; x <= tx1; x++) {
          request(kind, z, x, y, Math.hypot(x + 0.5 - cxT, y + 0.5 - cyT));
          let src = source(kind, z, x, y, 0) || (pk && source(pk, z, x, y, 0)) || source(kind, z, x, y)
                    || (pk && source(pk, z, x, y));
          const X0 = Math.round(W / 2 + (ext[0] + x * T - view.cx) * s), X1 = Math.round(W / 2 + (ext[0] + (x + 1) * T - view.cx) * s);
          const Y0 = Math.round(H / 2 - (ext[3] - y * T - view.cy) * s), Y1 = Math.round(H / 2 - (ext[3] - (y + 1) * T - view.cy) * s);
          drawTile(src, X0, Y0, X1, Y1);
        }
        for (let zz = 0; zz <= Math.min(1, z); zz++)        // base levels of the composite
          for (let y = 0; y < 1 << zz; y++) for (let x = 0; x < 1 << zz; x++) request(kind, zz, x, y, -10 + zz, true);
        if (explodeTarget > 0.01) {                        // about to explode: fetch the layers first
          let ok = true;
          for (const L of drawn) for (let y = ty0; y <= ty1; y++) for (let x = tx0; x <= tx1; x++)
            if (request("l:" + L.name, z, x, y, 5 + Math.hypot(x + 0.5 - cxT, y + 0.5 - cyT)).state !== "ok") ok = false;
          layersReady = ok;
        }
      } else if (any && !cz) {
        drawLayers(drawn, z, [1, 0, 0, 1], false);
      }
      dieOutline([1, 0, 0, 1], 0);
      ctx.strokeStyle = theme === "dark" ? "rgba(255,244,228,0.16)" : "rgba(43,41,37,0.16)";
      ctx.lineWidth = 1;
      ctx.stroke();
    } else {
      drawLayers(drawn, z, linear(), true);
    }
    abortStale();
    pump();
    evict();
  }

  // the part of the die the flat view shows: in the exploded view every layer is a card
  // of exactly this region, so the stack stays bounded at any zoom
  function region() {
    return [Math.max(ext[0], view.cx - W / 2 / view.s), Math.max(ext[1], view.cy - H / 2 / view.s),
            Math.min(ext[2], view.cx + W / 2 / view.s), Math.min(ext[3], view.cy + H / 2 / view.s)];
  }
  function dieOutline(A, off, r = ext) {
    const pts = [[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]].map(([x, y]) => {
      const dx = (x - view.cx) * view.s, dy = -(y - view.cy) * view.s;
      return [W / 2 + A[0] * dx + A[2] * dy, H / 2 + off + A[1] * dx + A[3] * dy];
    });
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    return pts;
  }

  function drawLayers(drawn, z, A, stacked) {
    const n = drawn.length, T = tileUm(z), s = view.s;
    const ink = theme === "dark" ? "255,244,228" : "43,41,37";
    const R = region();
    if (R[2] <= R[0] || R[3] <= R[1]) return;
    const n2 = 1 << z;
    const rng = [clamp(Math.floor((R[0] - ext[0]) / T), 0, n2 - 1), clamp(Math.floor((R[2] - ext[0]) / T), 0, n2 - 1),
                 clamp(Math.floor((ext[3] - R[3]) / T), 0, n2 - 1), clamp(Math.floor((ext[3] - R[1]) / T), 0, n2 - 1)];
    drawn.forEach((L, i) => {
      const off = stacked ? layerOffset(i, n) : 0;
      const alpha = visA[L.name] * fade[L.name];
      if (stacked) {                                   // the layer's plate
        const pts = dieOutline(A, off, R);
        ctx.globalAlpha = alpha * smooth(0, 0.5, explode);
        ctx.fillStyle = `rgba(${ink},0.035)`;
        ctx.fill();
        ctx.strokeStyle = `rgba(${ink},0.22)`;
        ctx.lineWidth = 1;
        ctx.stroke();
        const [lx, ly] = pts[1];
        ctx.globalAlpha = alpha * smooth(0.45, 0.9, explode);
        ctx.fillStyle = theme === "dark" ? L.color : L.color_light;
        ctx.font = "500 11px var(--sans, system-ui, sans-serif)";
        ctx.textBaseline = "middle";
        ctx.fillText(L.name, lx + 10, ly);
      }
      const [tx0, tx1, ty0, ty1] = rng;
      const kind = "l:" + L.name;
      ctx.setTransform(dpr * A[0], dpr * A[1], dpr * A[2], dpr * A[3], dpr * W / 2, dpr * (H / 2 + off));
      ctx.save();
      ctx.beginPath();
      ctx.rect((R[0] - view.cx) * s, -(R[3] - view.cy) * s, (R[2] - R[0]) * s, (R[3] - R[1]) * s);
      ctx.clip();
      ctx.globalAlpha = alpha * layerOpacity(L, z);
      const cxT = (view.cx - ext[0]) / T, cyT = (ext[3] - view.cy) / T;
      const ov = stacked ? 0.35 : 0;                  // hide seams under a rotation
      for (let y = ty0; y <= ty1; y++) for (let x = tx0; x <= tx1; x++) {
        request(kind, z, x, y, Math.hypot(x + 0.5 - cxT, y + 0.5 - cyT) + i * 0.01);
        const src = source(kind, z, x, y);
        let X0 = (ext[0] + x * T - view.cx) * s, X1 = (ext[0] + (x + 1) * T - view.cx) * s;
        let Y0 = -(ext[3] - y * T - view.cy) * s, Y1 = -(ext[3] - (y + 1) * T - view.cy) * s;
        if (!stacked) { X0 = Math.round(X0); X1 = Math.round(X1); Y0 = Math.round(Y0); Y1 = Math.round(Y1); }
        drawTile(src, X0 - ov, Y0 - ov, X1 + ov, Y1 + ov);
      }
      ctx.restore();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    });
    ctx.globalAlpha = 1;
  }

  // ------------------------------------------------------------------ overlays
  function updateScale() {
    const target = 110 / view.s;                     // um in ~110 px
    const p = Math.pow(10, Math.floor(Math.log10(target)));
    const nice = [1, 2, 5, 10].map((m) => m * p).filter((v) => v <= target).pop() || p;
    bar.style.width = `${Math.max(8, nice * view.s * (1 - 0.48 * smooth(0, 0.6, explode)))}px`;
    barLabel.textContent = fmtLen(nice);
  }
  let hover = null;
  function updateXY() {
    if (!hover || !geom) { xy.textContent = ""; return; }
    const [wx, wy] = screenToWorld(hover[0], hover[1]);
    const d = view.s > 200 ? 3 : view.s > 20 ? 2 : 1;
    xy.textContent = i18n.t("chip.sv.xy", {x: i18n.fmtFixed(wx, d), y: i18n.fmtFixed(wy, d)});
  }

  function buildLegend() {
    legend.innerHTML = "";
    const head = el("div", "sv-head");
    head.innerHTML = `<span>${i18n.t("chip.sv.layers")}</span><span>▾</span>`;
    head.onclick = () => { legend.classList.toggle("collapsed"); head.lastChild.textContent = legend.classList.contains("collapsed") ? "▸" : "▾"; };
    const seg = el("div", "sv-seg");
    for (const [g, label] of [["all", i18n.t("chip.sv.all")], ["metal", i18n.t("chip.sv.metal")], ["feol", i18n.t("chip.sv.feol")]]) {
      const b = el("button", "");
      b.textContent = label;
      b.dataset.g = g;
      b.onclick = () => setGroup(g);
      seg.appendChild(b);
    }
    const rows = el("div", "sv-rows");
    for (const L of [...layers].reverse()) {             // top of the stack first
      const r = el("div", "sv-row");
      r.dataset.name = L.name;
      r.title = i18n.t("chip.sv.row_title", {name: L.name, role: roleName(L.role), gds: L.gds.join("/"), n: i18n.fmt(L.count)});
      const sw = el("span", "sv-sw");
      sw.style.background = theme === "dark" ? L.color : L.color_light;
      const nm = el("span", "");
      nm.textContent = L.name;
      const ct = el("span", "sv-n");
      ct.textContent = fmtCount(L.count);
      r.append(sw, nm, ct);
      r.onclick = (e) => {
        if (e.altKey || e.metaKey) { for (const M of layers) vis[M.name] = M.name === L.name; }
        else vis[L.name] = !vis[L.name];
        visChanged();
      };
      rows.appendChild(r);
    }
    legend.append(head, seg, rows);
    syncLegend();
  }
  function syncLegend() {
    for (const r of legend.querySelectorAll(".sv-row")) r.classList.toggle("off", !vis[r.dataset.name]);
    const on = layers.filter((L) => vis[L.name]).map((L) => L.name).join(",");
    for (const b of legend.querySelectorAll(".sv-seg button")) {
      const g = GROUPS[b.dataset.g];
      b.classList.toggle("on", on === (g ? layers.filter((L) => g.includes(L.name)) : layers).map((L) => L.name).join(","));
    }
  }
  function setGroup(g) {
    for (const L of layers) vis[L.name] = !GROUPS[g] || GROUPS[g].includes(L.name);
    visChanged();
  }
  function visChanged() {
    const m = layers.filter((L) => vis[L.name]).map((L) => L.name).join(",");
    if (m !== mask) { if (mask) prevMask = mask; mask = m; }
    syncLegend();
    dirty = true;
  }

  function buildTools() {
    const mk = (icon, title, fn) => {
      const b = el("button", "");
      b.innerHTML = ICON[icon]; b.title = title; b.setAttribute("aria-label", title);
      b.onclick = (e) => { e.stopPropagation(); fn(b); };
      tools.appendChild(b);
      return b;
    };
    mk("minus", i18n.t("chip.sv.zout"), () => zoomAt(W / 2, H / 2, 1 / 2));
    mk("plus", i18n.t("chip.sv.zin"), () => zoomAt(W / 2, H / 2, 2));
    mk("fit", i18n.t("chip.sv.fit"), () => fit());
    explodeBtn = mk("explode", i18n.t("chip.sv.explode"), () => setExplode(explodeTarget > 0.5 ? 0 : 1));
    mk("full", i18n.t("chip.sv.full"), () => fullscreen());
  }
  let explodeBtn = null;

  function showStatus(html, frac) {
    if (html == null) { status.style.display = "none"; return; }
    status.style.display = "";
    status.innerHTML = `<div>${html}</div>` + (frac != null ? `<div class="sv-prog"><i style="width:${(frac * 100).toFixed(0)}%"></i></div>` : "");
  }

  // ------------------------------------------------------------------ view control
  function fit(animate = true) {
    const s = fitScale();
    const cx = (ext[0] + ext[2]) / 2, cy = (ext[1] + ext[3]) / 2;
    if (!animate) { view.cx = cx; view.cy = cy; view.s = s; targetLs = Math.log(s); anchor = null; dirty = true; return; }
    const from = { ...view };
    vel = null; anchor = null;
    tween(450, (t) => {
      const e = easeInOut(t);
      view.s = Math.exp(lerp(Math.log(from.s), Math.log(s), e));
      view.cx = lerp(from.cx, cx, e); view.cy = lerp(from.cy, cy, e);
      targetLs = Math.log(view.s);
    });
  }
  function zoomAt(sx, sy, f) {
    if (!geom) return;
    const ls = clamp(targetLs + Math.log(f), Math.log(minScale()), Math.log(maxScale()));
    if (explode > 0.01) { sx = W / 2; sy = H / 2; }
    const [wx, wy] = screenToWorld(sx, sy);
    anchor = { sx, sy, wx, wy };
    targetLs = ls;
    vel = null;
    dirty = true;
  }
  function panBy(dxs, dys) {
    const [a, b, c, d] = inv(linear());
    const dx = a * dxs + c * dys, dy = b * dxs + d * dys;
    view.cx -= dx / view.s; view.cy += dy / view.s;
    clampView();
    dirty = true;
  }
  function clampView() {
    view.cx = clamp(view.cx, ext[0], ext[2]);
    view.cy = clamp(view.cy, ext[1], ext[3]);
  }

  function tween(ms, fn) {
    return new Promise((resolve) => {
      const tw = { t0: performance.now(), ms, fn, resolve };
      tweens.add(tw);
      fn(0);
    });
  }

  // ------------------------------------------------------------------ main loop
  function frame(now) {
    if (destroyed) return;
    raf = requestAnimationFrame(frame);
    const dt = Math.min(64, now - lastT);
    lastT = now;
    let moving = false;
    for (const tw of [...tweens]) {
      const t = clamp((now - tw.t0) / tw.ms, 0, 1);
      tw.fn(t);
      if (t >= 1) { tweens.delete(tw); tw.resolve(); }
      moving = true;
    }
    if (!geom) { if (dirty) { draw(); dirty = false; } return; }
    // smooth zoom about the anchor
    const ls = Math.log(view.s);
    if (Math.abs(targetLs - ls) > 1e-4) {
      view.s = Math.exp(ls + (targetLs - ls) * (1 - Math.exp(-dt / 85)));
      moving = true;
    } else if (view.s !== Math.exp(targetLs)) { view.s = Math.exp(targetLs); moving = true; }
    if (anchor) {
      const A = linear();
      const ox = anchor.sx - W / 2, oy = anchor.sy - H / 2;
      const [a, b, c, d] = inv(A);
      view.cx = anchor.wx - (a * ox + c * oy) / view.s;
      view.cy = anchor.wy + (b * ox + d * oy) / view.s;
      clampView();
      if (Math.abs(targetLs - Math.log(view.s)) <= 1e-4) anchor = null;
    }
    if (vel) {
      panBy(vel[0] * dt, vel[1] * dt);
      const k = Math.exp(-dt / 260);
      vel = [vel[0] * k, vel[1] * k];
      if (Math.hypot(vel[0], vel[1]) < 0.01) vel = null;
      moving = true;
    }
    const waitLayers = explode < 0.002 && explodeTarget > explode && !layersReady && now - explodeAsked < 900;
    if (Math.abs(explodeTarget - explode) > 1e-4 && !flight && !waitLayers) {
      explode += (explodeTarget - explode) * (1 - Math.exp(-dt / 260));
      if (Math.abs(explodeTarget - explode) < 1e-3) explode = explodeTarget;
      moving = true;
    }
    for (const L of layers) {
      const tv = vis[L.name] ? 1 : 0;
      if (visA[L.name] !== tv) {
        visA[L.name] += (tv - visA[L.name]) * (1 - Math.exp(-dt / 120));
        if (Math.abs(tv - visA[L.name]) < 0.01) visA[L.name] = tv;
        moving = true;
      }
    }
    if (moving || dirty) {
      draw();
      updateScale();
      updateXY();
      if (explodeBtn) explodeBtn.classList.toggle("on", explodeTarget > 0.5);
      dirty = false;
    }
  }

  function resize() {
    const r = root.getBoundingClientRect();
    const nw = Math.max(1, r.width), nh = Math.max(1, r.height);
    dpr = window.devicePixelRatio || 1;
    const first = W === 1 && H === 1;
    W = nw; H = nh;
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    if (geom && first) fit(false);
    dirty = true;
  }

  // ------------------------------------------------------------------ input
  const pointers = new Map();
  let pinch = null, track = [];
  function interrupt() { if (flight) flight.abort(); }
  function onDown(e) {
    root.focus({ preventScroll: true });
    interrupt();
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, [e.offsetX, e.offsetY]);
    vel = null; anchor = null; targetLs = Math.log(view.s);
    if (pointers.size === 2) {
      const [p, q] = [...pointers.values()];
      pinch = { d: Math.hypot(p[0] - q[0], p[1] - q[1]), m: [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2] };
    }
    track = [[performance.now(), e.offsetX, e.offsetY]];
    canvas.classList.add("drag");
  }
  function onMove(e) {
    hover = [e.offsetX, e.offsetY];
    if (!pointers.has(e.pointerId)) { updateXY(); return; }
    const prev = pointers.get(e.pointerId);
    pointers.set(e.pointerId, [e.offsetX, e.offsetY]);
    if (pointers.size >= 2 && pinch) {
      const [p, q] = [...pointers.values()];
      const d = Math.hypot(p[0] - q[0], p[1] - q[1]), m = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
      const [wx, wy] = screenToWorld(m[0], m[1]);
      view.s = clamp(view.s * d / Math.max(pinch.d, 1), minScale(), maxScale());
      targetLs = Math.log(view.s);
      const [wx2, wy2] = screenToWorld(m[0], m[1]);
      view.cx += wx - wx2; view.cy += wy - wy2;
      panBy(m[0] - pinch.m[0], m[1] - pinch.m[1]);
      pinch = { d, m };
    } else {
      panBy(e.offsetX - prev[0], e.offsetY - prev[1]);
      track.push([performance.now(), e.offsetX, e.offsetY]);
      if (track.length > 6) track.shift();
    }
  }
  function onUp(e) {
    if (!pointers.has(e.pointerId)) return;
    pointers.delete(e.pointerId);
    if (pointers.size < 2) pinch = null;
    if (pointers.size === 0) {
      canvas.classList.remove("drag");
      const now = performance.now();
      const t = track.filter((p) => now - p[0] < 90);
      if (t.length >= 2) {
        const [a, b] = [t[0], t[t.length - 1]], dtm = Math.max(b[0] - a[0], 8);
        const v = [(b[1] - a[1]) / dtm, (b[2] - a[2]) / dtm];
        if (Math.hypot(v[0], v[1]) > 0.15) vel = v;
      }
    }
  }
  function onWheel(e) {
    e.preventDefault();
    interrupt();
    const k = e.deltaMode === 1 ? 18 : e.deltaMode === 2 ? H : 1;
    const dy = clamp(e.deltaY * k, -600, 600);
    zoomAt(e.offsetX, e.offsetY, Math.exp(-dy * (e.ctrlKey ? 0.011 : 0.0022)));
  }
  function onDbl(e) { interrupt(); zoomAt(e.offsetX, e.offsetY, e.shiftKey ? 0.5 : 2); }
  function onKey(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key;
    let used = true;
    if (k === "+" || k === "=") zoomAt(W / 2, H / 2, 2);
    else if (k === "-" || k === "_") zoomAt(W / 2, H / 2, 0.5);
    else if (k === "0") fit();
    else if (k === "e" || k === "E") setExplode(explodeTarget > 0.5 ? 0 : 1);
    else if (k === "f" || k === "F") fullscreen();
    else if (k === "ArrowLeft") panBy(120, 0);
    else if (k === "ArrowRight") panBy(-120, 0);
    else if (k === "ArrowUp") panBy(0, 120);
    else if (k === "ArrowDown") panBy(0, -120);
    else used = false;
    if (used) { interrupt(); e.preventDefault(); }
  }
  function onLeave() { hover = null; updateXY(); }
  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onUp);
  canvas.addEventListener("pointerleave", onLeave);
  canvas.addEventListener("wheel", onWheel, { passive: false });
  canvas.addEventListener("dblclick", onDbl);
  root.addEventListener("keydown", onKey);
  const ro = new ResizeObserver(resize);
  ro.observe(root);
  cleanups.push(() => ro.disconnect());
  const mq = matchMedia("(prefers-color-scheme: dark)");
  const onScheme = () => setThemeInternal(resolveTheme());
  mq.addEventListener("change", onScheme);
  cleanups.push(() => mq.removeEventListener("change", onScheme));
  const mo = new MutationObserver(onScheme);
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  cleanups.push(() => mo.disconnect());
  const onFs = () => setTimeout(resize, 50);
  document.addEventListener("fullscreenchange", onFs);
  cleanups.push(() => document.removeEventListener("fullscreenchange", onFs));

  function setThemeInternal(t) {
    if (t === theme) return;
    theme = t;
    root.style.setProperty("--sv-bg", bg());
    if (geom) buildLegend();
    dirty = true;
  }

  // ------------------------------------------------------------------ geometry load
  async function loadGeom() {
    try {
      const r = await fetch(`${base}/api/silicon/geom?${new URLSearchParams({ run })}`);
      const g = await r.json();
      if (destroyed) return;
      if (g.error && !g.progress) { showStatus(`GDS: ${g.error}`); return; }
      if (!g.ready) {
        const p = g.progress || {};
        if (p.state === "error") { showStatus(i18n.t("chip.sv.prep_failed", {e: p.error})); return; }
        const frac = p.total ? (p.done || 0) / p.total : 0;
        showStatus(`${i18n.t("chip.sv.preparing")}${p.layer ? ` · ${p.layer}` : ""}` +
                   `<br><span style="color:var(--muted,#8e877b)">${i18n.t("chip.sv.layers_done", {done: p.done || 0, total: p.total || 16})}` +
                   `${p.elapsed_s != null ? ` · ${i18n.t("chip.u.sec", {n: i18n.fmt(p.elapsed_s, 1)})}` : ""}</span>`, frac);
        pollTimer = setTimeout(loadGeom, 1000);
        return;
      }
      geom = g;
      layers = g.layers;
      ext = g.extent_um; S = g.size_um; maxZ = g.max_zoom; tag = g.tag;
      for (const L of layers) { vis[L.name] = true; visA[L.name] = 1; fade[L.name] = 1; }
      mask = layers.map((L) => L.name).join(",");
      root.style.setProperty("--sv-bg", bg());
      showStatus(null);
      buildLegend();
      fit(false);
      // base levels of every layer (fallbacks for the exploded view)
      for (const L of layers) for (let z = 0; z <= Math.min(1, maxZ); z++)
        for (let y = 0; y < 1 << z; y++) for (let x = 0; x < 1 << z; x++) request("l:" + L.name, z, x, y, 50 + z, true);
      applyInitial();
      dirty = true;
      readyResolve();
    } catch (err) {
      if (!destroyed) { showStatus(i18n.t("chip.sv.unreachable")); pollTimer = setTimeout(loadGeom, 2000); }
    }
  }
  let readyResolve;
  const ready = new Promise((r) => (readyResolve = r));

  function applyInitial() {
    const i = opts.initial;
    if (!i) return;
    if (i.layers) { for (const L of layers) vis[L.name] = i.layers.includes(L.name); for (const L of layers) visA[L.name] = vis[L.name] ? 1 : 0; visChanged(); }
    if (i.cx != null) view.cx = i.cx;
    if (i.cy != null) view.cy = i.cy;
    if (i.z != null) view.s = (256 * Math.pow(2, i.z)) / S / Math.min(dpr, 2);
    if (i.umPerPx != null) view.s = 1 / i.umPerPx;
    if (i.explode != null) explode = explodeTarget = i.explode;
    targetLs = Math.log(view.s);
    clampView();
  }

  // ------------------------------------------------------------------ public API
  function setExplode(f) {
    explodeTarget = clamp(+f || 0, 0, 1);
    if (explodeTarget > 0.01 && explode < 0.002) { anchor = null; layersReady = false; explodeAsked = performance.now(); }
    dirty = true;
  }

  function prefetchPath(cx, cy, z0, z1) {
    const kind = "c:" + mask;
    for (let z = z0; z <= z1; z++) {
      const T = tileUm(z), n = 1 << z;
      const fx = (cx - ext[0]) / T - 0.5, fy = (ext[3] - cy) / T - 0.5;
      for (const x of [Math.floor(fx), Math.floor(fx) + 1]) for (const y of [Math.floor(fy), Math.floor(fy) + 1])
        if (x >= 0 && y >= 0 && x < n && y < n) request(kind, z, x, y, 20 + z, true);
    }
    pump();
  }

  async function flyThrough(seconds = 30) {
    await ready;
    if (destroyed) return;
    if (flight) flight.abort();
    const D = Math.max(6, seconds) * 1000;
    const me = { aborted: false };
    me.abort = () => {
      me.aborted = true;
      for (const tw of [...tweens]) { tweens.delete(tw); tw.resolve(); }
    };
    flight = me;
    root.classList.add("flying");
    vel = null; anchor = null;
    const step = (frac, fn) => (me.aborted ? Promise.resolve() : tween(D * frac, fn));
    const order = layers.filter((L) => vis[L.name]);
    const n = order.length;
    try {
      // 1. the whole die, flat
      const from = { ...view, e: explode };
      const fs = fitScale(), fcx = (ext[0] + ext[2]) / 2, fcy = (ext[1] + ext[3]) / 2;
      await step(0.07, (t) => {
        const e = easeInOut(t);
        view.s = Math.exp(lerp(Math.log(from.s), Math.log(fs), e)); targetLs = Math.log(view.s);
        view.cx = lerp(from.cx, fcx, e); view.cy = lerp(from.cy, fcy, e);
        explode = explodeTarget = lerp(from.e, 0, e);
        for (const L of layers) fade[L.name] = lerp(fade[L.name], 1, e);
        dirty = true;
      });
      // 2. explode the stack
      const [hx, hy] = geom.hotspot_um || [fcx, fcy];
      const zDeep = Math.min(maxZ, level(Math.min(maxScale(), W / 7)));
      prefetchPath(hx, hy, level(fs), zDeep);
      const zf = level(fs), nf = 1 << zf;                // the stack's own tiles at die level
      for (const L of order) for (let y = 0; y < nf; y++) for (let x = 0; x < nf; x++) request("l:" + L.name, zf, x, y, 8, true);
      pump();
      await step(0.17, (t) => { explode = explodeTarget = easeInOut(t); dirty = true; });
      // 3. sweep down through the layers: the upper ones fade to ghosts
      await step(0.24, (t) => {
        const f = easeInOut(t) * (n - 2);
        order.forEach((L, i) => { const j = n - 1 - i; fade[L.name] = clamp(1 - (f - j), 0.07, 1); });
        dirty = true;
      });
      await step(0.06, (t) => {
        const e = easeInOut(t);
        order.forEach((L) => { fade[L.name] = lerp(fade[L.name], 1, e); });
        dirty = true;
      });
      // 4. collapse
      await step(0.1, (t) => { explode = explodeTarget = 1 - easeInOut(t); dirty = true; });
      for (const L of layers) fade[L.name] = 1;
      // 5. dive into a dense region down to single cells and wires
      const d0 = { ...view };
      const sDeep = Math.min(maxScale(), W / 7);
      await step(0.28, (t) => {
        const e = easeInOut(t);
        view.s = Math.exp(lerp(Math.log(d0.s), Math.log(sDeep), e)); targetLs = Math.log(view.s);
        const c = easeOut(Math.min(1, t * 1.5));
        view.cx = lerp(d0.cx, hx, c); view.cy = lerp(d0.cy, hy, c);
        dirty = true;
      });
      // 6. resolve: a slow drift back as the last tiles land
      const r0 = { ...view };
      await step(0.08, (t) => {
        const e = easeOut(t);
        view.s = Math.exp(lerp(Math.log(r0.s), Math.log(r0.s / 1.5), e)); targetLs = Math.log(view.s);
        dirty = true;
      });
    } finally {
      for (const L of layers) fade[L.name] = 1;
      explodeTarget = explode = clamp(explode, 0, 1);
      if (me.aborted) explodeTarget = explode > 0.5 ? 1 : 0;
      targetLs = Math.log(view.s);
      if (flight === me) flight = null;
      root.classList.remove("flying");
      dirty = true;
    }
  }

  function fullscreen() {
    if (document.fullscreenElement === container) return document.exitFullscreen();
    if (container.requestFullscreen) return container.requestFullscreen().catch(() => {});
    return Promise.resolve();
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    if (flight) flight.abort();
    cancelAnimationFrame(raf);
    clearTimeout(pollTimer);
    for (const f of cleanups) f();
    canvas.removeEventListener("pointerdown", onDown);
    canvas.removeEventListener("pointermove", onMove);
    canvas.removeEventListener("pointerup", onUp);
    canvas.removeEventListener("pointercancel", onUp);
    canvas.removeEventListener("pointerleave", onLeave);
    canvas.removeEventListener("wheel", onWheel);
    canvas.removeEventListener("dblclick", onDbl);
    root.removeEventListener("keydown", onKey);
    for (const t of tiles.values()) { t.ctrl && t.ctrl.abort(); t.img && t.img.close && t.img.close(); }
    tiles.clear();
    root.remove();
  }

  buildTools();
  showStatus(i18n.t("chip.sv.loading"));
  resize();
  raf = requestAnimationFrame(frame);
  loadGeom();

  return {
    destroy, setExplode, flyThrough, fullscreen, ready,
    setTheme(t) { themePref = t || "auto"; setThemeInternal(resolveTheme()); },
    setLayers(names) { for (const L of layers) vis[L.name] = names.includes(L.name); visChanged(); },
    fit: () => fit(),
    get view() { return { ...view, explode, z: geom ? level(view.s) : 0 }; },
  };
}
