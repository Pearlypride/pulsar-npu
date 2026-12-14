#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 20: the receipt of the video and its check, recorded as a real terminal.

  benchmarks/receipts_s5.py      (cloud worker, ~25 min: the golden machine runs 255 tokens
                                  twice) -> docs/evidence/receipts/s5-prompt0.json, verify-s5-0.json,
                                  s5-verify-ok.cast, s5-verify-rejected.cast

The receipt is made from session s5 (docs/evidence/s5/demo_sram.json, the first prompt,
on-chip memory): the card's tokens and cycles, the golden machine's logit hashes. Then
`pulsar verify` checks it in full, recorded with asciinema; then the same command against a
copy of the model with one weight byte changed and its manifest (bundle.json) updated to the
new image hash, as someone swapping the model would do; recorded too: it is refused at the image
hash. --rejected-only redoes only that second recording.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from pulsar import receipt as R  # noqa: E402
from pulsar.f2 import llm as L  # noqa: E402

RAW = ROOT / "docs" / "evidence" / "s5" / "demo_sram.json"
BUNDLE = ROOT / "benchmarks" / "results" / "llm_f2_bundle" / "stories15M"
OUT = ROOT / "docs" / "evidence" / "receipts"
BAD = ROOT / "build" / "video" / "stories15M-one-byte-changed"
RECEIPT = "docs/evidence/receipts/s5-prompt0.json"
CMD_OK = (f"pulsar verify {RECEIPT} --bundle benchmarks/results/llm_f2_bundle/stories15M "
          "--json docs/evidence/receipts/verify-s5-0.json")
CMD_BAD = f"pulsar verify {RECEIPT} --bundle build/video/stories15M-one-byte-changed"
PULL = ROOT / "benchmarks" / "results" / "receipts_s5"     # the cloud worker copies benchmarks/results back


def rec(cast: Path, cmd: str) -> None:
    import os
    bindir = str(Path(sys.executable).parent)
    subprocess.run([bindir + "/asciinema", "rec", "--overwrite", "-q", "--cols", "100", "--rows", "16", "-c", cmd,
                    str(cast)], cwd=ROOT, check=False, stdin=subprocess.DEVNULL,
                   env={**os.environ, "TERM": "xterm-256color", "PATH": bindir + ":" + os.environ["PATH"]})


def main() -> None:
    only_rejected = "--rejected-only" in sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    b = L.Bundle.load(BUNDLE)
    if not only_rejected:
        ok_cast(b)
    if BAD.exists():
        shutil.rmtree(BAD)
    shutil.copytree(BUNDLE, BAD)
    data = bytearray((BAD / "image.bin").read_bytes())
    off = b.init_addr // 2                       # inside the weights (the programs come last)
    data[off] ^= 0x5A
    (BAD / "image.bin").write_bytes(bytes(data))
    j = json.loads((BAD / "bundle.json").read_text())
    j["sha256"] = hashlib.sha256(bytes(data)).hexdigest()
    (BAD / "bundle.json").write_text(json.dumps(j))
    (OUT / "s5-tamper.txt").write_text(
        f"image.bin byte {off} XOR 0x5A (a weight byte); bundle.json sha256 set to the new image "
        f"({j['sha256']}); the receipt unchanged (image {b.sha256})\n")
    rec(OUT / "s5-verify-rejected.cast", CMD_BAD)
    v = json.loads((OUT / "verify-s5-0.json").read_text())
    PULL.mkdir(parents=True, exist_ok=True)
    for n in ("s5-prompt0.json", "verify-s5-0.json", "s5-verify-ok.cast", "s5-verify-rejected.cast", "s5-tamper.txt"):
        if (OUT / n).exists():
            shutil.copy2(OUT / n, PULL / n)
    print({"ok": v["ok"], "runs": v["token_runs_checked"]})
    assert v["ok"]


def ok_cast(b) -> None:
    commit = (ROOT / "docs/evidence/s5/evidence/repo.txt").read_text().split()[1][:7]   # host software of s5
    r = R.from_card(json.loads(RAW.read_text()), 0, b, {"session": "s5"}, {"package": "pulsar 0.0.0", "commit": commit})
    f = OUT / "s5-prompt0.json"
    f.write_text(json.dumps(r, indent=1) + "\n")
    assert str(f.relative_to(ROOT)) == RECEIPT
    rec(OUT / "s5-verify-ok.cast", CMD_OK)


if __name__ == "__main__":
    main()
