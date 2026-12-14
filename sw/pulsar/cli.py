# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""``pulsar``: receipts for answers of the language model (stage 19, ADR-0031).

  pulsar receipt --bundle DIR --card RAW.json[.gz] --prompt K [--commit C] --out FILE
      a receipt from a card run (pulsar-f2 llm): tokens and cycles as the card returned
      them, logit hashes from the golden machine on the same image
  pulsar receipt --bundle DIR --tokens 1,9038,2501 --count N [--config n16t] --out FILE
      a receipt without a card: tokens and logits from the golden machine, cycles from the
      cycle model (the receipt says so)
  pulsar verify RECEIPT --bundle DIR [--tokens K] [--json OUT]
      check a receipt in software: image hash, tokens, logits, cycles; exit 0 if it matches
"""
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

from . import __version__
from . import receipt as R


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _json(path: str) -> dict:
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if path.endswith(".gz") else raw)


def _progress(i, n):
    if i == n or i % 16 == 0:
        print(f"\r  {i}/{n} token runs", end="" if i < n else "\n", file=sys.stderr, flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pulsar", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("receipt", help="write a receipt for an answer")
    r.add_argument("--bundle", required=True, help="directory with image.bin and bundle.json")
    r.add_argument("--card", help="raw result of pulsar-f2 llm (.json or .json.gz)")
    r.add_argument("--prompt", type=int, default=0, help="which prompt of the card run")
    r.add_argument("--session", default=None, help="F2 session name, recorded in the receipt")
    r.add_argument("--commit", default=None, help="commit of the host software and compiler")
    r.add_argument("--tokens", default=None, help="without a card: prompt token ids, comma separated")
    r.add_argument("--count", type=int, default=16, help="without a card: tokens to generate")
    r.add_argument("--config", default="n16t")
    r.add_argument("--out", required=True)
    v = sub.add_parser("verify", help="check a receipt in software (no FPGA)")
    v.add_argument("receipt")
    v.add_argument("--bundle", required=True)
    v.add_argument("--tokens", type=int, default=None, help="check only the first K token runs")
    v.add_argument("--json", default=None, help="write the result here as well")
    a = ap.parse_args(argv)

    from pulsar.f2 import llm as L
    from pulsar.f2 import spec as S
    try:
        b = L.Bundle.load(a.bundle)
    except (OSError, ValueError, KeyError) as e:          # a model whose files disagree with each other
        if a.cmd == "receipt":
            raise
        print(f"  FAIL bundle       {e}")
        print(f"{a.receipt}: REJECTED: the model cannot be checked")
        return 1
    if a.cmd == "receipt":
        comp = {"package": f"pulsar {__version__}", "commit": a.commit or _commit()}
        if a.card:
            rec = R.from_card(_json(a.card), a.prompt, b, {"session": a.session} if a.session else None, comp)
        else:
            spec = S.CONFIGS[a.config].on_sram()
            prompt = [int(x) for x in a.tokens.split(",")]
            g = R.Golden(b, spec.cfg)
            seq = list(prompt)
            for pos in range(len(prompt) + a.count - 1):
                nxt, _ = g.step(seq[pos], pos)
                if pos + 1 >= len(seq):
                    seq.append(nxt)
            c = R.predicted_cycles(spec, b, [(seq[0], 0)])[0]
            hw = {"device": "none (software)", "config": a.config, "afi": None, "memory": S.MEM_SRAM,
                  "clock_mhz_nominal": spec.clock_mhz}
            rec = R.make(b, prompt, seq, [c] * (len(seq) - 1), hw, comp,
                         "cycle model (pulsar.perf.cyclesim), no card", cfg=spec.cfg)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
        print(f"wrote {a.out}: {len(rec['input_tokens'])} input and {len(rec['output_tokens'])} output tokens, "
              f"logits {rec['logits_sha256'][:16]}…, cycles {min(rec['cycles']):,} .. {max(rec['cycles']):,}")
        return 0
    rec = R.load(a.receipt)
    res = R.verify(rec, b, a.tokens, progress=_progress)
    for c in res["checks"]:
        print(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['name']:12s} {c['detail']}")
    word = "OK: the receipt matches" if res["ok"] else "REJECTED: the receipt does not match"
    print(f"{a.receipt}: {word}" + (f" (partial: first {res['token_runs_checked']} token runs)" if res.get("partial") else ""))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
