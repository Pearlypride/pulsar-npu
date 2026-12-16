#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 19 (ADR-0031): receipts for the 8 prompts of session s4 and their check.

  benchmarks/receipts_s4.py      (cloud worker: ~10 min per prompt on the golden machine, in
                                  parallel) -> benchmarks/results/receipts_s4/s4-prompt<k>.json
                                  and verify-<k>.json; docs/evidence/receipts/ gets a copy

Tokens and cycles are the card's (measured on AWS F2, VU47P, first pass of session s4, on-chip
memory); the logit hashes come from the golden machine on the same image (the card returns
only the arg-max token). Making a receipt already requires the golden machine to give the
card's tokens; `pulsar verify` then checks each receipt from scratch, as anyone would.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from pulsar import receipt as R  # noqa: E402
from pulsar.f2 import llm as L  # noqa: E402

SESSION = "s4"
RAW = ROOT / "benchmarks" / "results" / "f2_hw" / "s4" / "sram_llm.json.gz"
BUNDLE = ROOT / "benchmarks" / "results" / "llm_f2_bundle" / "stories15M"
OUT = ROOT / "benchmarks" / "results" / "receipts_s4"
COMMIT = "e1bf963"      # host software of session s4 (benchmarks/results/f2_hw/s4/evidence/repo.txt)
# stage 22: receipts_s4.py <session> <bundle> <commit of the session's host software>
if len(sys.argv) == 4:
    SESSION, COMMIT = sys.argv[1], sys.argv[3]
    RAW = RAW.parents[1] / SESSION / "sram_llm.json.gz"
    BUNDLE = BUNDLE.parent / sys.argv[2]
    OUT = OUT.parent / f"receipts_{SESSION}"


def job(k: int) -> dict:
    raw = json.loads(gzip.decompress(RAW.read_bytes()))
    b = L.Bundle.load(BUNDLE)
    rec = R.from_card(raw, k, b, {"session": SESSION}, {"package": "pulsar 0.0.0", "commit": COMMIT})
    (OUT / f"{SESSION}-prompt{k}.json").write_text(json.dumps(rec, indent=1) + "\n")
    res = R.verify(R.load(OUT / f"{SESSION}-prompt{k}.json"), b)
    (OUT / (f"verify-{k}.json" if SESSION == "s4" else f"verify-{SESSION}-{k}.json")).write_text(json.dumps(res, indent=1) + "\n")
    return {"prompt": k, "ok": res["ok"], "logits": rec["logits_sha256"][:16], "tokens": len(rec["output_tokens"])}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        res = list(ex.map(job, range(8)))
    for r in res:
        print(r, flush=True)
    assert all(r["ok"] for r in res)


if __name__ == "__main__":
    main()
