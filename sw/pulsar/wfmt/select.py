# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Offline choice of the weight format of every layer (ADR-0024).

1. *Sensitivity*: every convolution is quantized alone in every candidate format (the
   other layers stay INT8) and the network runs on a calibration set; the loss of a
   (layer, format) pair is the distortion of the network output against the INT8
   network (normalized mean squared error of the dequantized output).
2. *Selection*: per layer the candidates form a memory / loss trade-off curve; its
   convex hull gives a list of moves "layer L: format A -> smaller format B", each with
   a cost (loss added per byte saved). All moves of all layers, sorted by that cost,
   form one sequence; a prefix of it is a configuration. The prefix is cut by the
   budget: the weight memory (``max_bytes``) and / or the allowed loss of the task
   metric (``max_drop``), which is measured on the calibration set for the actual mixed
   configuration, never assumed from the per-layer numbers.

Deterministic: no random numbers (the codebook training has a fixed seed), ties are
broken by layer order and candidate order, and the result does not depend on the
number of worker processes.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field, replace

import numpy as np

from ..compiler.ir import ConvLayer, Network
from ..compiler.layers import ConvSpec, conv_reference
from ..compiler.reference import layer_reference
from .quant import quantize_layer, weight_bytes

DEFAULT_CANDIDATES = ("INT8", "INT4", "CB4", "INT3", "CB3", "INT2", "CB2")


# ----------------------------------------------------------------------------- formats
def apply_formats(net: Network, formats: dict, n: int, hessians: dict | None = None,
                  memo: dict | None = None, **opts) -> Network:
    """A copy of the network with the named convolutions in the given formats
    ({layer name: "INT4" | "CB3" | "TERN" | ...}; layers not named stay as they are).
    ``method="gptq"`` needs ``hessians`` ({layer name: gptq.Hessian}).
    ``memo``: a dict the caller keeps between calls with the same network, hessians and
    options; a layer already quantized to a format is taken from it (a layer's result
    does not depend on the formats of the other layers)."""
    hs = hessians or {}

    def one(L):
        key = (L.name, formats[L.name])
        if memo is not None and key in memo:
            return memo[key]
        q = quantize_layer(L, formats[L.name], n, hess=hs.get(L.name), **opts)
        if memo is not None:
            memo[key] = q
        return q

    layers = [one(L) if isinstance(L, ConvLayer) and L.name in formats else L
              for L in net.layers]
    return replace(net, layers=layers)


def _quant_job(args):
    li, fmt = args
    L = _JOB["net"].layers[li]
    return quantize_layer(L, fmt, _JOB["n"], hess=(_JOB["hess"] or {}).get(L.name),
                          **_JOB["opts"])


def quantize_all(net: Network, n: int, formats, hessians: dict | None = None,
                 workers: int | None = None, **opts) -> dict:
    """Every convolution in every one of ``formats``, in parallel: the ``memo`` dict for
    ``apply_formats`` / ``sensitivity`` / ``choose_formats`` (same options)."""
    jobs = [(li, f) for li, L in enumerate(net.layers) if isinstance(L, ConvLayer)
            for f in formats if f != "INT8"]
    _JOB.update(net=net, n=n, hess=hessians, opts=opts)
    workers = workers or int(os.environ.get("PULSAR_WFMT_JOBS", "0")) or os.cpu_count() or 1
    if workers > 1 and len(jobs) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                                 mp_context=multiprocessing.get_context("fork")) as pool:
            res = list(pool.map(_quant_job, jobs))
    else:
        res = [_quant_job(j) for j in jobs]
    return {(net.layers[li].name, f): q for (li, f), q in zip(jobs, res)}


def uniform_formats(net: Network, fmt: str, skip: tuple = ()) -> dict:
    return {L.name: fmt for L in net.layers if isinstance(L, ConvLayer) and L.name not in skip}


def total_weight_bytes(net: Network, n: int) -> int:
    return sum(weight_bytes(L, n) for L in net.layers if isinstance(L, ConvLayer))


# ----------------------------------------------------------------------------- bias correction
def _conv_acc(L: ConvLayer, x: np.ndarray) -> np.ndarray:
    spec = ConvSpec(L.x.h, L.x.w, L.x.c, L.y.c, L.kh, L.kw, L.stride, L.pad)
    return conv_reference(x, L.w, L.bias, L.x.zero_point, spec).reshape(-1, L.y.c)


def _bias_fix(L: ConvLayer, xs_q: list, xs_ref: list) -> ConvLayer:
    """Move the bias of a packed layer so that the mean of every output channel over the
    calibration set equals that of the INT8 layer on the INT8 network's activations
    (empirical bias correction). xs_q: the layer's inputs in the quantized network,
    xs_ref: in the INT8 network."""
    ref = L.meta["int8"]
    sq, sr = np.asarray(L.w_scale, np.float64), np.asarray(ref.w_scale, np.float64)
    d = np.zeros(L.y.c)
    for xq, xr in zip(xs_q, xs_ref):
        d += (_conv_acc(ref, xr) * sr).mean(axis=0) - (_conv_acc(L, xq) * sq).mean(axis=0)
    bias = np.asarray(L.bias, np.int64) + np.rint(d / len(xs_q) / sq).astype(np.int64)
    bias = np.clip(bias, -(2 ** 31 - 1), 2 ** 31 - 1)          # the accumulator is INT32
    return replace(L, bias=bias, meta={**L.meta, "bias_corrected": True})


def bias_correct(net: Network, xs: list, base: list | None = None,
                 sequential: bool = False) -> Network:
    """Empirical bias correction of every packed convolution on a calibration set.

    Default (local): each layer is corrected on the INT8 network's activations, so its
    bias absorbs only the mean error of its own weights. ``sequential``: each layer is
    corrected on the activations of the already corrected quantized network, so it also
    absorbs the mean error of the layers before it. On ResNet-18 with real images the
    sequential variant collapsed (layer after layer lost variance and the ReLUs died;
    benchmarks/results/wfmt.md), so it is not the default.
    ``base``: cached outputs of the INT8 network per sample (Calibration.base)."""
    int8 = replace(net, layers=[L.meta.get("int8", L) if isinstance(L, ConvLayer) else L
                                for L in net.layers])
    base = base if base is not None else [forward(int8, x) for x in xs]
    idx = {net.input.name: -1, **{L.y.name: k for k, L in enumerate(net.layers)}}
    ref_of = lambda i, name: (np.asarray(xs[i], np.int64) if idx[name] < 0  # noqa: E731
                              else base[i][idx[name]])
    vals = [{net.input.name: np.asarray(x, np.int64)} for x in xs]
    layers, same = [], True                       # same: nothing packed so far
    for k, L in enumerate(net.layers):
        if isinstance(L, ConvLayer) and L.wq is not None:
            xr = [ref_of(i, L.x.name) for i in range(len(xs))]
            L = _bias_fix(L, [v[L.x.name] for v in vals] if sequential else xr, xr)
            same = False
        if sequential:
            for i, v in enumerate(vals):
                v[L.y.name] = base[i][k] if same else \
                    layer_reference(L, *(v[t.name] for t in L.inputs))
        layers.append(L)
    return replace(net, layers=layers)


# ----------------------------------------------------------------------------- evaluation
def forward(net: Network, xq: np.ndarray, cache: list | None = None, start: int = 0) -> list:
    """Outputs of every layer. With ``cache`` (the outputs of another network that is
    identical before layer ``start``) only layers >= start are computed."""
    vals = {net.input.name: np.asarray(xq, np.int64)}
    outs = []
    for k, L in enumerate(net.layers):
        y = cache[k] if cache is not None and k < start else \
            layer_reference(L, *(vals[t.name] for t in L.inputs))
        vals[L.y.name] = y
        outs.append(y)
    return outs


def _metrics(net: Network, out: np.ndarray, ref: np.ndarray, label) -> tuple[float, int, int]:
    o, r = net.output.dequantize(out).reshape(-1), net.output.dequantize(ref).reshape(-1)
    den = float((r ** 2).sum())
    nmse = float(((o - r) ** 2).sum() / den) if den else 0.0
    top = int(o.argmax())
    return nmse, int(top == int(r.argmax())), int(label is not None and top == int(label))


@dataclass
class Score:
    nmse: float            # output distortion against the INT8 network (mean over the set)
    agree: float           # share of samples with the INT8 network's top-1
    accuracy: float | None  # share of correct labels, when labels are given

    def loss_vs(self, base: "Score") -> float:
        """Loss of the task metric against the INT8 network: accuracy drop with labels,
        else the share of samples whose top-1 changed."""
        if self.accuracy is not None and base.accuracy is not None:
            return base.accuracy - self.accuracy
        return 1.0 - self.agree


class Calibration:
    """Calibration set with the cached INT8 run of every sample."""

    def __init__(self, net: Network, xs: list, labels=None):
        self.net = net
        self.xs = [np.asarray(x, np.int64) for x in xs]
        self.labels = None if labels is None else [int(v) for v in labels]
        self.base = [forward(net, x) for x in self.xs]
        self.base_score = self.score(net)

    def score(self, variant: Network, start: int = 0) -> Score:
        nm, ag, ok = [], 0, 0
        for i, x in enumerate(self.xs):
            out = forward(variant, x, self.base[i], start)[-1]
            a, b, c = _metrics(self.net, out, self.base[i][-1],
                               None if self.labels is None else self.labels[i])
            nm.append(a)
            ag += b
            ok += c
        k = len(self.xs)
        return Score(float(np.mean(nm)), ag / k, None if self.labels is None else ok / k)


_JOB: dict = {}


def _sens_job(args):
    li, fmt = args
    cal, n, opts = _JOB["cal"], _JOB["n"], _JOB["opts"]
    known = (_JOB["memo"] or {}).get((cal.net.layers[li].name, fmt))
    L = L0 = known or quantize_layer(cal.net.layers[li], fmt, n,
                                     hess=(_JOB["hess"] or {}).get(cal.net.layers[li].name),
                                     **opts)
    if _JOB["bias"]:                             # alone, the layer sees the INT8 inputs
        k = {t.y.name: j for j, t in enumerate(cal.net.layers)}.get(L.x.name, -1)
        xin = [cal.xs[i] if k < 0 else cal.base[i][k] for i in range(len(cal.xs))]
        L = _bias_fix(L, xin, xin)
    layers = list(cal.net.layers)
    layers[li] = L
    sc = cal.score(replace(cal.net, layers=layers), start=li)
    return (li, fmt, weight_bytes(L, n), sc.nmse, L.wq.meta["weight_nmse"],
            L0 if _JOB["keep"] and known is None else None)


def sensitivity(cal: Calibration, n: int, candidates=DEFAULT_CANDIDATES, skip: tuple = (),
                workers: int | None = None, bias_correction: bool = True,
               hessians: dict | None = None, memo: dict | None = None, **opts) -> dict:
    """{layer name: [{"fmt", "bytes", "nmse", "weight_nmse"}, ...]} in candidate order;
    INT8 is always the first entry. ``memo`` (a dict) receives every quantized layer,
    keyed as in ``apply_formats``, so that the mixes need not quantize them again."""
    net = cal.net
    cands = [c for c in candidates if c != "INT8"]
    convs = [k for k, L in enumerate(net.layers) if isinstance(L, ConvLayer) and L.name not in skip]
    jobs = [(li, f) for li in convs for f in cands]
    _JOB.update(cal=cal, n=n, opts=opts, bias=bias_correction, hess=hessians,
                keep=memo is not None, memo=memo)
    workers = workers or int(os.environ.get("PULSAR_WFMT_JOBS", "0")) or os.cpu_count() or 1
    if workers > 1 and len(jobs) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                                 mp_context=multiprocessing.get_context("fork")) as pool:
            res = list(pool.map(_sens_job, jobs))
    else:
        res = [_sens_job(j) for j in jobs]
    table = {net.layers[li].name: [{"fmt": "INT8", "bytes": weight_bytes(net.layers[li], n, "INT8"),
                                    "nmse": 0.0, "weight_nmse": 0.0}] for li in convs}
    for li, f, nbytes, nmse, wn, q in res:
        if memo is not None and q is not None:
            memo[(net.layers[li].name, f)] = q
        table[net.layers[li].name].append({"fmt": f, "bytes": nbytes, "nmse": nmse,
                                           "weight_nmse": wn})
    return table


# ----------------------------------------------------------------------------- selection
def _hull(options: list) -> list:
    """Lower convex hull of (bytes saved, loss) starting at INT8: the candidates worth
    moving to, in order of increasing saving. Ties keep the earlier candidate."""
    b0 = options[0]["bytes"]
    pts = sorted(((b0 - o["bytes"], o["nmse"], i) for i, o in enumerate(options) if i),
                 key=lambda t: (t[0], t[1], t[2]))
    hull = [(0, 0.0, 0)]
    for p in pts:
        if p[0] <= hull[-1][0]:
            continue                               # no more saving than what we have
        while len(hull) >= 2:
            (x1, y1, _), (x2, y2, _) = hull[-2], hull[-1]
            if (y2 - y1) * (p[0] - x1) >= (p[1] - y1) * (x2 - x1):
                hull.pop()                         # hull[-1] is above the chord
            else:
                break
        hull.append(p)
    return hull


def move_sequence(table: dict) -> list:
    """All hull moves of all layers sorted by cost (loss per byte saved), then by layer
    order. Each move: (layer, fmt, bytes saved by the move, loss added by the move)."""
    moves = []
    for li, (name, options) in enumerate(table.items()):
        h = _hull(options)
        for (x1, y1, _), (x2, y2, i2) in zip(h, h[1:]):
            moves.append(((y2 - y1) / (x2 - x1), li, x2, name, options[i2]["fmt"], x2 - x1, y2 - y1))
    moves.sort(key=lambda m: (m[0], m[1], m[2]))
    return [(m[3], m[4], m[5], m[6]) for m in moves]


@dataclass
class Selection:
    n: int
    formats: dict                   # layer name -> format label (every convolution)
    table: dict                     # the sensitivity table
    moves_applied: int
    moves_total: int
    bytes_int8: int
    bytes: int
    predicted_nmse: float
    score: Score
    base_score: Score
    max_bytes: int | None
    max_drop: float | None
    options: dict = field(default_factory=dict)

    @property
    def loss(self) -> float:
        return self.score.loss_vs(self.base_score)

    @property
    def meets_bytes(self) -> bool:
        return self.max_bytes is None or self.bytes <= self.max_bytes

    @property
    def meets_drop(self) -> bool:
        return self.max_drop is None or self.loss <= self.max_drop + 1e-12

    def config(self) -> dict:
        """The per-layer configuration: plain data, stable key order."""
        return {"n": self.n, "options": self.options, "layers": dict(self.formats)}

    def config_json(self) -> str:
        return json.dumps(self.config(), indent=2) + "\n"

    def report(self) -> str:
        from .formats import Fmt, bits_of
        bits = lambda f: 2 if f == "TERN" else bits_of(Fmt[f])  # noqa: E731
        rows = ["| layer | format | bits | weight bytes | INT8 bytes | output NMSE alone |",
                "|---|---|---:|---:|---:|---:|"]
        for name, f in self.formats.items():
            opt = {o["fmt"]: o for o in self.table.get(name, [])}
            if not opt:
                continue
            rows.append(f"| {name} | {f} | {bits(f)} | {opt[f]['bytes']:,} | "
                        f"{opt['INT8']['bytes']:,} | {opt[f]['nmse']:.2e} |")
        b, s = self.base_score, self.score
        acc = "" if s.accuracy is None else \
            f", accuracy {100 * s.accuracy:.2f} % (INT8 {100 * b.accuracy:.2f} %)"
        rows += ["", f"Weights: {self.bytes:,} bytes ({100 * self.bytes / self.bytes_int8:.1f} % "
                 f"of INT8, {self.bytes_int8:,}). On the calibration set (measured): top-1 equal "
                 f"to INT8 on {100 * s.agree:.2f} % of samples, output NMSE {s.nmse:.2e}{acc}. "
                 "Budget: bytes " + ("no limit" if self.max_bytes is None else
                                     "met" if self.meets_bytes else "NOT met")
                 + ", loss " + ("no limit" if self.max_drop is None else
                                "met" if self.meets_drop else "NOT met") + "."]
        return "\n".join(rows)


def choose_formats(net: Network, xs: list, n: int, *, labels=None, max_bytes: int | None = None,
                   max_drop: float | None = None, candidates=DEFAULT_CANDIDATES,
                   skip: tuple = (), workers: int | None = None, table: dict | None = None,
                   memo: dict | None = None,
                   cal: Calibration | None = None, bias_correction: bool = True,
                   bias_sequential: bool = False, hessians: dict | None = None,
                   **opts) -> tuple[Selection, Network]:
    """Pick a format for every convolution under a budget. Returns the selection and the
    quantized network.

    max_bytes: weight memory budget — the cheapest prefix of the move sequence that fits.
    max_drop:  allowed loss of the task metric on the calibration set (accuracy drop with
               labels, else share of changed top-1) — the longest prefix that stays inside,
               found by bisection and then confirmed by measurement.
    bias_correction: correct the biases of the packed layers on the calibration set
               (``bias_correct``), in the sensitivity runs and in the result.
    Both: the max_drop prefix (smallest memory at the allowed loss); ``meets_bytes`` says
    whether the memory budget was reached. Neither: every layer to its last hull point."""
    import time
    trace = bool(os.environ.get("PULSAR_WFMT_TRACE"))    # timings of the steps on stderr
    t_ = time.time()
    cal = cal or Calibration(net, xs, labels)
    had_table = table is not None
    memo = {} if memo is None else memo    # quantized layers, shared by the measured mixes
    table = table or sensitivity(cal, n, candidates, skip, workers, bias_correction,
                                 hessians, memo, **opts)
    moves = move_sequence(table)
    if trace:
        print(f"wfmt: sensitivity {'given' if had_table else f'{time.time() - t_:.0f} s'}, "
              f"{len(moves)} moves", file=sys.stderr, flush=True)
    convs = [L.name for L in net.layers if isinstance(L, ConvLayer)]
    b8 = sum(weight_bytes(L, n, "INT8") for L in net.layers if isinstance(L, ConvLayer))

    def formats_at(k: int) -> dict:
        f = {name: "INT8" for name in convs}
        for name, fmt, _, _ in moves[:k]:
            f[name] = fmt
        return f

    cache: dict = {}

    def measure(k: int):
        if k not in cache:
            f = formats_at(k)
            ta = time.time()
            qn = apply_formats(net, {a: b for a, b in f.items() if b != "INT8"}, n, hessians,
                               memo, **opts)
            tb = time.time()
            if bias_correction:
                qn = bias_correct(qn, cal.xs, cal.base, sequential=bias_sequential)
            tc = time.time()
            first = next((i for i, L in enumerate(qn.layers)
                          if isinstance(L, ConvLayer) and L.wq is not None), len(qn.layers))
            cache[k] = (qn, cal.score(qn, start=first))
            if trace:
                print(f"wfmt: mix {k}/{len(moves)}: weights {tb - ta:.0f} s, bias {tc - tb:.0f} s, "
                      f"score {time.time() - tc:.0f} s", file=sys.stderr, flush=True)
        return cache[k]

    saved = np.cumsum([0] + [m[2] for m in moves])
    k_mem = None
    if max_bytes is not None:
        k_mem = next((k for k in range(len(moves) + 1) if b8 - saved[k] <= max_bytes), len(moves))
    k = len(moves) if k_mem is None else k_mem
    if max_drop is not None:
        ok = lambda j: measure(j)[1].loss_vs(cal.base_score) <= max_drop + 1e-12  # noqa: E731
        lo, hi = 0, len(moves)                      # largest prefix inside the allowed loss
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if ok(mid):
                lo = mid
            else:
                hi = mid - 1
        while lo > 0 and not ok(lo):                 # the loss is not exactly monotonic
            lo -= 1
        k = lo
    qn, score = measure(k)
    sel = Selection(n, formats_at(k), table, k, len(moves), b8, int(b8 - saved[k]),
                    float(sum(m[3] for m in moves[:k])), score, cal.base_score, max_bytes,
                    max_drop, {**opts, "bias_correction": bias_correction,
                               "bias_sequential": bias_sequential})
    return sel, qn
