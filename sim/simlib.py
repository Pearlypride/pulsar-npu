# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Shared helpers for PULSAR cocotb testbenches.

* ``run()``   — pytest side: build a toplevel with Verilator and run a cocotb module.
* ``get_seed()`` / ``int_rng()`` / ``corners()`` — reproducible stimulus.
* ``drive()`` / ``read_signed()`` — cocotb side: signed-safe signal access.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILELIST = ROOT / "rtl" / "pulsar.f"
BUILD_ROOT = ROOT / "build" / "sim"


# --------------------------------------------------------------------------- pytest side
def rtl_sources(filelist: Path = FILELIST) -> list[Path]:
    """Sources listed in a Verilator-style .f file (// comments, relative paths,
    -F <nested filelist>)."""
    out = []
    for raw in filelist.read_text().splitlines():
        line = raw.split("//", 1)[0].strip()
        if line.startswith(("-F ", "-f ")):
            out += rtl_sources((filelist.parent / line[3:].strip()).resolve())
        elif line and not line.startswith("+"):
            out.append((filelist.parent / line).resolve())
    return out


def get_seed() -> int:
    """Seed from PULSAR_SEED, else a fresh random one (always printed by the tests)."""
    env = os.environ.get("PULSAR_SEED")
    return int(env) if env else random.SystemRandom().randrange(2**31)


def run(toplevel: str, test_module: str, parameters: dict[str, int], *,
        block: str, extra_env: dict[str, str] | None = None,
        testcase: str | list[str] | None = None, filelist: Path = FILELIST,
        plusargs: list[str] | None = None, waves: bool = False) -> None:
    """Build ``toplevel`` with ``parameters`` and run cocotb tests from ``test_module``.
    ``waves``: Verilator VCD trace (dump.vcd in the build dir, signals down to the third
    hierarchy level; the Lab's virtual bench reads it).

    Every parameter is also exported as ``PULSAR_P_<NAME>`` so the cocotb module
    sees the same values the RTL was elaborated with.
    """
    import cocotb_tools.runner as cocotb_runner

    # Bound C++ compile parallelism per test (pytest-xdist runs several tests at once).
    cocotb_runner.MAX_PARALLEL_BUILD_JOBS = int(os.environ.get("PULSAR_BUILD_JOBS", "2"))

    tag = "_".join(f"{k}{v}" for k, v in parameters.items()) or "default"
    build_dir = BUILD_ROOT / block / tag
    seed = get_seed()
    # Seed of Verilator's randomized initial state (+verilator+rand+reset+2): PULSAR_VSEED,
    # else derived from the stimulus seed. Separate so that a failure can be pinned on the
    # initial state alone, and swept (make test-random-init).
    vseed = int(os.environ.get("PULSAR_VSEED", seed))
    env = {f"PULSAR_P_{k}": str(v) for k, v in parameters.items()}
    env["PULSAR_SEED"] = str(seed)
    env["PULSAR_VSEED"] = str(vseed)
    env.update(extra_env or {})

    runner = cocotb_runner.get_runner("verilator")
    runner.build(
        sources=rtl_sources(filelist),
        hdl_toplevel=toplevel,
        parameters=parameters,
        build_dir=build_dir,
        # Randomize uninitialized state so missing resets show up as mismatches.
        build_args=["--x-assign", "unique", "--x-initial", "unique",
                    *(["--trace-depth", "3"] if waves else []),
                    *os.environ.get("PULSAR_VERILATOR_ARGS", "").split()],   # e.g. -Wno-fatal (diagnosis)
        always=True, waves=waves,
    )
    runner.test(
        hdl_toplevel=toplevel,
        test_module=test_module,
        build_dir=build_dir,
        test_dir=build_dir,
        extra_env=env,
        seed=seed,
        testcase=testcase,
        plusargs=["+verilator+rand+reset+2", f"+verilator+seed+{vseed % (2**31 - 1) + 1}",
                  *(plusargs or [])],
        waves=waves, test_args=["--trace-flush"] if waves else [],
    )


# --------------------------------------------------------------------------- cocotb side
def param(name: str, default: int) -> int:
    return int(os.environ.get(f"PULSAR_P_{name}", default))


def seed_from_env() -> int:
    return int(os.environ.get("PULSAR_SEED", "1"))


def int_rng() -> random.Random:
    return random.Random(seed_from_env())


def corners(bits: int) -> list[int]:
    """Signed corner values of a ``bits``-wide integer."""
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return sorted({lo, lo + 1, -1, 0, 1, hi - 1, hi})


def rand_signed(rng: random.Random, bits: int, corner_prob: float = 0.3) -> int:
    if rng.random() < corner_prob:
        return rng.choice(corners(bits))
    return rng.randrange(-(1 << (bits - 1)), 1 << (bits - 1))


def drive(handle, value: int) -> None:
    """Assign a (possibly negative) int to a signal as its two's-complement bit pattern."""
    handle.value = value & ((1 << len(handle)) - 1)


def read_signed(handle) -> int:
    return handle.value.to_signed()
