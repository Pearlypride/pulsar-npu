# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Random-initial-state regression (stage 8c, ADR-0022).

Every RTL simulation already starts from a randomized state (Verilator
`--x-initial unique`, `+verilator+rand+reset+2`: every flop and memory word gets a
random power-up value), with one seed per run. This script runs the same tests over
many initial-state seeds (PULSAR_VSEED), so a register whose reset is missing shows up
deterministically instead of as a rare flake. Builds are shared with `make test-rtl`
(the seed is a run-time plusarg), so only the first seed compiles.

  python scripts/random_init.py --seeds 22,904377364 --random 4 -- sim/board/test_board.py
  python scripts/random_init.py --random 32                      # long run, default tests

A failure prints the command that reproduces it.
"""
from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TESTS = ["sim/top/test_top.py", "sim/board/test_board.py"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", default="", help="comma list of fixed initial-state seeds")
    ap.add_argument("--random", type=int, default=0, help="number of fresh random seeds")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("JOBS", "3")))
    ap.add_argument("tests", nargs="*", help="pytest targets (default: test_top + test_board)")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rng = random.SystemRandom()
    seeds += [rng.randrange(1, 2**31) for _ in range(args.random)]
    if not seeds:
        ap.error("no seeds: give --seeds and/or --random")
    tests = args.tests or DEFAULT_TESTS
    python = sys.executable
    failed: list[tuple[int, int]] = []
    t0 = time.monotonic()
    for k, vseed in enumerate(seeds, 1):
        # Stimulus seed fixed to the initial-state seed: a failure is reproduced exactly.
        env = {**os.environ, "PULSAR_VSEED": str(vseed), "PULSAR_SEED": str(vseed)}
        cmd = [python, "-m", "pytest", "-q", "-n", str(args.jobs), "-p", "no:cacheprovider",
               *tests]
        print(f"random-init [{k}/{len(seeds)}] PULSAR_VSEED={vseed}", flush=True)
        rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
        if rc not in (0, 5):
            failed.append((vseed, rc))
    dt = time.monotonic() - t0
    print(f"random-init: {len(seeds) - len(failed)}/{len(seeds)} seeds passed in {dt:.0f} s")
    for vseed, _ in failed:
        print(f"  FAILED  PULSAR_VSEED={vseed} PULSAR_SEED={vseed} "
              f"{python} -m pytest {' '.join(tests)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
