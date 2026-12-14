# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""A receipt for an answer of the language model (stage 19, ADR-0031) and its check in
software, without an FPGA.

A receipt (JSON, ``FORMAT``) names the model image by its SHA-256, the input tokens, the
output tokens, the integer logits of every step by their SHA-256, the cycles of every token
run, the AFI and the compiler. ``verify`` runs the image's own programs on the golden machine
(``pulsar.golden``: bit-exact with the RTL in simulation, stage 18) and the cycle model on the
same image, and says whether everything matches and, if not, the first place that differs.

The logits of a step are the integer products the ARGMAX operations compare (vocabulary
order, little-endian int64), which is what the hardware decides on. The card returns only
the arg-max token, so in a receipt made from a card run the logit hashes come from the golden
machine on the same image; the receipt says so (``logits_source``).

What a receipt proves: the answer and the time are what this exact image computes. What it
does not prove: which card produced it (nothing on the card signs anything).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

FORMAT = "pulsar-receipt-v1"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def chain(step_hashes: list) -> str:
    """The receipt's logit hash: SHA-256 over the per-step digests, in order."""
    return _sha(b"".join(bytes.fromhex(h) for h in step_hashes))


class Golden:
    """The golden machine on a bundle's image, one token run at a time, with the logits."""

    def __init__(self, bundle, cfg):
        from pulsar.golden.machine import Machine
        from pulsar.isa.encoding import Program
        self.b = bundle
        self.m = Machine(cfg, np.frombuffer(bundle.data, np.uint8))
        self.prog = {w: Program.from_bytes(b"".join(x.to_bytes(16, "little") for x in bundle.words(w)))
                     for w in ("init", "token")}
        self.vocab = bundle.shape["vocab"]
        self.m.run(self.prog["init"], max_insns=10 ** 8)

    def step(self, token: int, pos: int) -> tuple[int, str]:
        """One token run: (next token, SHA-256 of the logits)."""
        lg = np.zeros(self.vocab, np.int64)

        def tap(first, prod):
            lg[first:first + len(prod)] = prod[:max(0, min(len(prod), self.vocab - first))]

        t = self.m.tfm
        t.tap, t.token, t.pos = tap, token, pos
        try:
            self.m.run(self.prog["token"], max_insns=10 ** 8)
        finally:
            t.tap = None
        return int(t.next), _sha(lg.astype("<i8").tobytes())


def predicted_cycles(spec, bundle, points) -> list:
    """The cycle model's cycles of a token run at the given (token, position) points."""
    from pulsar.f2 import llm as L
    return [L.predicted(spec, bundle, tok, pos)[0]["cycles"] for tok, pos in points]


def make(bundle, prompt: list, tokens: list, cycles: list, hardware: dict, compiler: dict,
         cycles_source: str, golden: Golden | None = None, cfg=None) -> dict:
    """A receipt for one sequence: ``tokens`` = prompt + generated (as the card returned them),
    ``cycles`` = one number per token run (positions 0 .. len(tokens) - 2). The logits come
    from the golden machine, which must give the same tokens (else ValueError)."""
    g = golden or Golden(bundle, cfg)
    n = len(tokens) - 1
    assert len(cycles) == n and list(tokens[:len(prompt)]) == list(prompt)
    hashes = []
    for pos in range(n):
        nxt, h = g.step(tokens[pos], pos)
        if pos + 1 >= len(prompt) and nxt != tokens[pos + 1]:
            raise ValueError(f"the golden machine gives token {nxt} at position {pos + 1}, the run {tokens[pos + 1]}")
        hashes.append(h)
    return {"format": FORMAT,
            "model": {"name": bundle.meta.get("model"), "image_sha256": bundle.sha256, "image_bytes": len(bundle.data),
                      "init_addr": bundle.init_addr, "token_addr": bundle.token_addr,
                      "init_len": bundle.init_len, "token_len": bundle.token_len, "shape": bundle.shape},
            "hardware": hardware, "compiler": compiler,
            "input_tokens": list(map(int, prompt)), "output_tokens": list(map(int, tokens[len(prompt):])),
            "cycles": list(map(int, cycles)), "cycles_source": cycles_source,
            "logits_sha256": chain(hashes), "step_logits_sha256": hashes,
            "logits": "integer products compared by ARGMAX, vocabulary order, little-endian int64",
            "logits_source": "golden machine on the image (pulsar.golden; the card returns only the arg-max token)",
            "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def verify(receipt: dict, bundle, tokens: int | None = None, progress=None) -> dict:
    """Check a receipt against a bundle (image + programs) in software. ``tokens``: check only
    the first K token runs (the result says it is partial). Returns
    {"ok", "partial", "checks": [{"name", "ok", "detail"}]} with the first difference."""
    from pulsar.f2 import spec as S
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        return ok

    r = receipt
    if not check("format", r.get("format") == FORMAT, str(r.get("format"))):
        return {"ok": False, "partial": False, "checks": checks}
    m = r["model"]
    check("image", bundle.sha256 == m["image_sha256"],
          f"bundle {bundle.sha256[:16]}…, receipt {m['image_sha256'][:16]}…")
    check("programs", all(getattr(bundle, k) == m[k] for k in ("init_addr", "token_addr", "init_len", "token_len")),
          "init / token program addresses and lengths")
    seq = r["input_tokens"] + r["output_tokens"]
    n = len(seq) - 1
    check("lengths", len(r["cycles"]) == n and len(r["step_logits_sha256"]) == n and len(r["input_tokens"]) >= 1,
          f"{n} token runs: {len(r['cycles'])} cycle counts, {len(r['step_logits_sha256'])} logit hashes")
    check("logit chain", chain(r["step_logits_sha256"]) == r["logits_sha256"], "logits_sha256 = SHA-256 of the step hashes")
    if not all(c["ok"] for c in checks):
        return {"ok": False, "partial": False, "checks": checks}
    hw = r["hardware"]
    spec = S.CONFIGS[hw["config"]]
    if hw.get("memory") == S.MEM_SRAM:
        spec = spec.on_sram()
    k = n if tokens is None else min(tokens, n)
    g = Golden(bundle, spec.cfg)
    p0 = len(r["input_tokens"])
    bad_tok = bad_log = None
    for pos in range(k):
        nxt, h = g.step(seq[pos], pos)
        if bad_tok is None and pos + 1 >= p0 and nxt != seq[pos + 1]:
            bad_tok = (pos + 1, nxt, seq[pos + 1])
        if bad_log is None and h != r["step_logits_sha256"][pos]:
            bad_log = pos
        if progress:
            progress(pos + 1, k)
    check("tokens", bad_tok is None,
          f"{k} token runs on the golden machine" if bad_tok is None else
          f"position {bad_tok[0]}: the golden machine gives {bad_tok[1]}, the receipt {bad_tok[2]}")
    check("logits", bad_log is None,
          f"{k} steps, SHA-256 of the integer logits" if bad_log is None else
          f"step {bad_log} (position {bad_log}): the logits differ")
    if hw.get("memory") == S.MEM_SRAM:
        pts = [(seq[0], 0), (seq[k - 1], k - 1)]
        want = predicted_cycles(spec, bundle, pts)
        cyc = r["cycles"][:k]
        diff = next((i for i, c in enumerate(cyc) if c != want[0]), None)
        check("cycles", want[0] == want[1] and diff is None,
              f"cycle model {want[0]:,} at position 0 and {want[1]:,} at position {k - 1}; " +
              ("every token run equals it" if diff is None else f"token run {diff} has {cyc[diff]:,}"))
    else:
        check("cycles", True, "not checked: through the DDR4 the cycles of a run are not one number (ADR-0031)")
    return {"ok": all(c["ok"] for c in checks), "partial": k < n, "token_runs_checked": k, "checks": checks}


def from_card(run_json: dict, prompt: int, bundle, hardware_extra: dict | None = None,
              compiler: dict | None = None) -> dict:
    """A receipt from a raw card result of ``pulsar-f2 llm`` (first pass of prompt ``prompt``)."""
    from pulsar.f2 import spec as S
    row = [x for x in run_json["rows"] if x["repeat"] == 0][prompt]
    meta = run_json["meta"]
    spec = S.CONFIGS[meta["config"]]
    hw = {"device": meta["device"], "config": meta["config"], "afi": meta["afi"], "memory": meta["memory"],
          "clock_mhz_nominal": spec.clock_mhz, "measured_utc": meta["when_utc"], **(hardware_extra or {})}
    pt = row["prompt_tokens"]                  # pulsar-f2 llm records the count; tests may give the ids
    prompt = row["tokens"][:pt] if isinstance(pt, int) else pt
    return make(bundle, prompt, row["tokens"], row["cycles"], hw, compiler or {},
                "measured: the card's cycle counter, START to DONE of every token run",
                cfg=(spec.on_sram() if meta["memory"] == S.MEM_SRAM else spec).cfg)


def load(path) -> dict:
    return json.loads(Path(path).read_text())
