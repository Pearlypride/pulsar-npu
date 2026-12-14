# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""A language model on the F2 card, token by token (stage 18, ADR-0030).

The card holds the whole model (pulsar.llm.compile: programs, weights, parameters) in its
memory and the keys / values of the context in the transformer unit. Per token the host
writes two registers (TOKEN, POS), starts the token program and reads NEXT:

    load(b)             the image through PCIS
    init(b)             the init program (shape of the model, one-hot rows)
    token(b, t, pos)    one token -> the ten counters and "next"
    generate(b, prompt, count)   greedy text; counters of every position

All are host sequences of pulsar.f2.session requests (device.Mmio on an F2 instance,
device.ModelCard, the RTL simulation of the CL in sim/aws_f2).

A ``Bundle`` is what the host needs: the image, the two program addresses, the shape and,
when made by benchmarks/llm_f2.py, the reference tokens of the prompts (integer reference,
pulsar.llm.intref), the vocabulary and the cycle model's counters. ``predicted`` runs the
cycle model of a token (the same number for every token and position on the on-chip memory).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import session as ses
from . import spec as S


@dataclass
class Bundle:
    data: bytes
    init_addr: int
    token_addr: int
    init_len: int                 # instructions
    token_len: int
    shape: dict                   # d, heads, hd, ctx, layers
    meta: dict = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    def words(self, which: str) -> list:
        addr, n = (self.init_addr, self.init_len) if which == "init" else (self.token_addr, self.token_len)
        return [int.from_bytes(self.data[addr + 16 * k:addr + 16 * k + 16], "little") for k in range(n)]

    def save(self, path) -> None:
        d = Path(path)
        d.mkdir(parents=True, exist_ok=True)
        (d / "image.bin").write_bytes(self.data)
        (d / "bundle.json").write_text(json.dumps({
            "sha256": self.sha256, "init_addr": self.init_addr, "token_addr": self.token_addr,
            "init_len": self.init_len, "token_len": self.token_len, "shape": self.shape, **self.meta}))

    @classmethod
    def load(cls, path) -> "Bundle":
        d = Path(path)
        j = json.loads((d / "bundle.json").read_text())
        b = cls((d / "image.bin").read_bytes(), j.pop("init_addr"), j.pop("token_addr"), j.pop("init_len"),
                j.pop("token_len"), j.pop("shape"))
        if b.sha256 != j.pop("sha256"):
            raise IOError(f"{d}/image.bin does not match bundle.json")
        b.meta = j
        return b


def bundle_of(img, **meta) -> Bundle:
    """From a compiled image (pulsar.llm.compile.LlmImage)."""
    return Bundle(bytes(img.data[:img.info["bytes"]]), img.init_addr, img.token_addr, len(img.init),
                  len(img.token), dict(img.info["shape"]), dict(meta))


# ------------------------------------------------------------------ host sequences
def load(b: Bundle, progress=None):
    yield from ses.write_mem(0, b.data, progress=progress)
    yield from ses.sync_mem()


def loaded(b: Bundle):
    """Is this image in card memory? Both programs and 4 KiB at eight places compared."""
    n = len(b.data)
    spots = [(b.init_addr, 16 * b.init_len), (b.token_addr, min(16 * b.token_len, 1 << 16))]
    spots += [(k * (n // 8) // 64 * 64, 4096) for k in range(8)]
    for addr, size in spots:
        size = min(size, n - addr)
        if (yield from ses.read_mem(addr, size)) != b.data[addr:addr + size]:
            return False
    return True


def init(b: Bundle):
    return (yield from ses.run_program(b.init_addr))


def token(b: Bundle, tok: int, pos: int):
    yield ("wr", S.CSR_TOKEN, int(tok))
    yield ("wr", S.CSR_POS, int(pos))
    res = yield from ses.run_program(b.token_addr)
    res["next"] = yield ("rd", S.CSR_NEXT)
    return res


def generate(b: Bundle, prompt, count: int, probes: bool = False):
    """Feed the prompt, then generate ``count`` tokens (greedy, on the card). Returns the
    tokens (prompt included) and the counters of every position run."""
    out, runs = [int(t) for t in prompt], []
    if len(out) + count > b.shape["ctx"]:
        raise ValueError("prompt + new tokens exceed the context")
    for pos in range(len(out) + count - 1):
        res = yield from token(b, out[pos], pos)
        if probes:
            res["probes"] = yield from ses.read_probes()
        if pos + 1 >= len(out):
            out.append(res["next"])
        runs.append(res)
    return out, runs


# ------------------------------------------------------------------ the cycle model
def predicted(spec: S.F2Spec, b: Bundle, tok: int = 1, pos: int = 0, timing=None, which: str = "token"):
    """Counters (and port probe) of one run by the cycle model of the F2 path."""
    from pulsar.perf.cyclesim import simulate
    s = b.shape
    sim = simulate(b.words(which), spec.cfg, spec.path(timing or spec.mem, S.PortProbe()),
                   b.init_addr if which == "init" else b.token_addr,
                   tfm={"token": tok, "pos": pos, "d": s["d"], "heads": s["heads"], "hd": s["hd"],
                        "ctx": s["ctx"]})
    return dict(sim.counters), dict(sim.mem.probe.v)


def text_of(b: Bundle, tokens) -> str:
    """Tokens as text with the bundle's vocabulary (sentencepiece pieces)."""
    v = b.meta.get("vocab")
    if not v:
        return " ".join(str(t) for t in tokens)
    return "".join(v[t] for t in tokens if t > 2).replace("▁", " ").strip()


def summary(runs: list, mhz: float) -> dict:
    """Per-token cycles of a list of runs."""
    c = np.array([r["cycles"] for r in runs], np.int64)
    return {"tokens": int(len(c)), "cycles_min": int(c.min()), "cycles_max": int(c.max()),
            "cycles_distinct": int(len(set(c.tolist()))), "cycles_mean": float(c.mean()),
            "ms_per_token": float(c.mean() / mhz / 1e3), "tokens_per_s": float(mhz * 1e6 / c.mean())}
