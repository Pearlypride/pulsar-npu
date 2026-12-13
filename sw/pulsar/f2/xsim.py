# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""PULSAR in the AWS HDK test bench (XSIM) with the shell's real, encrypted DDR4 controller.

The cocotb tests (sim/aws_f2) replace ``sh_ddr`` with a model; they cannot run under XSIM.
Here the host side is a *trace*: a text file of OCL / PCIS operations that the SystemVerilog
test ``fpga/aws_f2/verif/tests/test_pulsar_trace.sv`` replays through the HDK's shell BFM.
The trace is what ``session.py`` does on an F2 instance, flattened: polls become "read until
(value & mask) == expected", reads of output memory become compares against the golden
model. ``check`` reads the XSIM log back: errors, PULSAR's ten counters per run, and the
cycles against the F2 bound and sampled set (``pulsar-f2 bounds``). The counters are the
first measurement of the real controller behind A2 - A8 of ADR-0021.

Trace operations (hex numbers, one per line; ``#`` starts a comment line):

    M <text>                         print a marker
    W <addr> <value>                 OCL write
    R <addr> <expected> <mask>       OCL read, error unless (value & mask) == expected
    P <addr> <expected> <mask> <n>   OCL poll: up to n reads 100 ns apart until it matches
    K <index> <addr>                 OCL read of a counter, printed as PULSAR_COUNTER
    B <addr> <ndw> <dw0> ...         PCIS write burst (one 4-KiB page at most), dwords LE
    X <addr>                         PCIS read of one beat, discarded (write ordering)
    C <addr> <ndw> <dw0> ...         PCIS read of the beat at addr, the first ndw dwords
                                     compared
    E                                end
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import spec as S

PAGE = 4096
BEAT = 64


@dataclass
class Trace:
    lines: list[str] = field(default_factory=list)
    runs: list[dict] = field(default_factory=list)     # per program run: name, expected y

    def m(self, text: str):
        self.lines.append(f"M {text}")

    def w(self, addr: int, value: int):
        self.lines.append(f"W {addr:x} {value:x}")

    def r(self, addr: int, exp: int, mask: int = 0xFFFF_FFFF):
        self.lines.append(f"R {addr:x} {exp:x} {mask:x}")

    def p(self, addr: int, exp: int, mask: int, n: int):
        self.lines.append(f"P {addr:x} {exp:x} {mask:x} {n:x}")

    def write(self, addr: int, data: bytes):
        """PCIS writes in bursts that never cross a 4-KiB page (AXI), dword granular."""
        assert addr % 4 == 0 and len(data) % 4 == 0
        off = 0
        while off < len(data):
            a = addr + off
            n = min(PAGE - a % PAGE, len(data) - off)
            dws = np.frombuffer(data[off:off + n], "<u4")
            self.lines.append(f"B {a:x} {len(dws):x} " + " ".join(f"{d:x}" for d in dws))
            off += n

    def sync(self, addr: int):
        """session.sync_mem: a PCIS read cannot pass the writes before it; then the CL's
        count of PCIS writes in flight must reach 0."""
        self.lines.append(f"X {addr & ~(BEAT - 1):x}")
        self.p(S.CL_PCIS_WR, 0, 0xFFFF_FFFF, 1000)

    def compare(self, addr: int, data: bytes):
        assert addr % BEAT == 0
        for off in range(0, len(data), BEAT):
            chunk = data[off:off + BEAT]
            chunk += b"\0" * (-len(chunk) % 4)
            dws = np.frombuffer(chunk, "<u4")
            self.lines.append(f"C {addr + off:x} {len(dws):x} " + " ".join(f"{d:x}" for d in dws))

    def text(self) -> str:
        return "\n".join(self.lines + ["E", ""])


def registers(t: Trace, spec: S.F2Spec):
    """session.probe and wait_ddr, the scratch register, and PCIS write strobes."""
    cfg = spec.cfg
    t.m("probe")
    t.r(S.CL_MAGIC, S.MAGIC)
    t.r(S.CL_CONFIG, spec.config_word())
    t.r(S.CSR_ID, cfg.n, 0xFF)
    t.r(S.CL_CLK_MHZ, 250)
    t.m("wait for DDR4 calibration")
    t.p(S.CL_STATUS, 1, 1, 0x100000)
    t.w(S.CL_SCRATCH, 0x1234_5678)
    t.r(S.CL_SCRATCH, 0x1234_5678)
    t.m("PCIS: a page, then an unaligned dword run inside it, read back")
    rng = np.random.default_rng(1)
    base = 0x0300_0000                  # 48 MiB: clear of the network images
    img = bytearray(rng.integers(0, 256, PAGE, dtype=np.uint8).tobytes())
    t.write(base, bytes(img))
    a, n = 0x104, 37 * 4
    patch = rng.integers(0, 256, n, dtype=np.uint8).tobytes()
    img[a:a + n] = patch
    t.write(base + a, patch)
    t.sync(base)
    t.compare(base, bytes(img[:0x200]))
    t.r(S.CL_PCIS_WR, 0)


def network(t: Trace, cm, inputs: list[tuple[str, np.ndarray]], name: str,
            spec: S.F2Spec | None = None):
    """session.load, then session.infer for each input, outputs compared bit by bit.
    ``spec`` with the on-chip memory selected: the run is exact, so PULSAR's cycle counter
    and both port probes are compared with the model in the trace itself."""
    from pulsar.golden.machine import Machine
    sram = spec is not None and spec.memory == S.MEM_SRAM
    if sram:
        from pulsar.compiler.predict import predict
        sim = predict(cm, spec.path(probe=S.PortProbe())).sim
    t.m(f"{name}: load {cm.dram.top} bytes")
    t.write(0, bytes(cm.dram.data[:cm.dram.top]))
    t.sync(0)
    t.compare(cm.prog_addr & ~(BEAT - 1), bytes(cm.dram.data[cm.prog_addr & ~(BEAT - 1):
                                                             cm.prog_addr + 256]))
    for label, xq in inputs:
        img = cm.image_with_input(xq)
        b = cm.x_buf
        n_in = b.rows() * cm.cfg.beat_bytes
        t.m(f"{name} {label}: input")
        t.write(b.addr, bytes(img[b.addr:b.addr + n_in]))
        t.sync(b.addr)
        t.m(f"RUN {len(t.runs)} {name} {label}")
        t.w(S.CSR_STATUS, 0b110)
        t.w(S.CSR_PROG, cm.prog_addr)
        t.w(S.CSR_CTRL, 0b11)
        # DONE set, ERROR clear, BUSY clear; 6.5 ms of polls, ~ 40x the MNIST bound
        t.p(S.CSR_STATUS, 0b010, 0b111, 0x10000)
        for i, _ in enumerate(S.COUNTERS):
            t.lines.append(f"K {i:x} {S.CSR_CNT0 + 4 * i:x}")
        t.w(S.CSR_STATUS, 0b010)
        if sram:
            for i, cname in enumerate(S.COUNTERS):
                t.r(S.CSR_CNT0 + 4 * i, sim.counters[cname])
            for i, pname in enumerate(S.PROBE):
                t.r(S.CL_PROBE_SRAM + 4 * i, sim.mem.probe.v[pname])
                t.r(S.CL_PROBE_DDR + 4 * i, 0)
            t.r(S.CL_STATUS, S.ST_MEM_SEL, S.ST_MEM_SEL | S.ST_SRAM_QFULL | S.ST_BUSY)
        golden = Machine(cm.cfg, img).run(cm.program, max_insns=10 ** 8)
        y = cm.y_buf
        n_out = y.rows() * cm.cfg.beat_bytes
        t.m(f"{name} {label}: output")
        t.compare(y.addr, bytes(golden.dram[y.addr:y.addr + n_out]))
        t.runs.append({"name": name, "label": label, "cm": cm,
                       "memory": S.MEM_SRAM if sram else S.MEM_DDR4})


def build(spec: S.F2Spec, root: Path, mnist_image: str = "7") -> tuple[str, list[dict]]:
    """The trace of the XSIM test: registers, selftest (one random input), MNIST (one test
    image). ResNet-18 is out of reach of an event simulator with a DDR4 model. A
    configuration with the on-chip memory then switches to it (MEM_SEL) and runs MNIST from
    there, INT8 and with AF4 weights when it has the decoder: counters and port probes are
    compared with the exact model inside the trace; then it switches back."""
    from pulsar.board.session import board_network
    from .cli import _input, compile_for, network_for
    t = Trace()
    registers(t, spec)
    rng = np.random.default_rng(0)
    net = board_network("selftest", root)
    cm = compile_for(spec, net)
    x = net.input
    network(t, cm, [("random:0", rng.integers(-128, 128, (x.h, x.w, x.c)))], "selftest")
    net = board_network("mnist", root)
    cm = compile_for(spec, net)
    xq, _ = _input("mnist", net, mnist_image)
    network(t, cm, [(f"image:{mnist_image}", xq)], "mnist")
    if spec.sram_aw:
        on = spec.on_sram()
        t.m("on-chip memory: MEM_SEL = 1")
        t.sync(0)
        t.w(S.CL_MEM_SEL, 1)
        t.p(S.CL_MEM_SEL, 3, 3, 1000)
        network(t, cm, [(f"image:{mnist_image}", xq)], "mnist-sram", on)
        if spec.cfg.w_aff:
            net4 = network_for(spec, "mnist", "AF4")
            cm4 = compile_for(spec, net4)
            network(t, cm4, [(f"image:{mnist_image}", _input("mnist", net4, mnist_image)[0])],
                    "mnist-af4-sram", on)
        if spec.sram_aw > S.SRAM_AW:
            t.m("on-chip memory: a beat in every MiB (one bank each)")
            mib = 1 << 20
            spots = [(b * mib + int(rng.integers(0, mib // BEAT)) * BEAT, rng.bytes(2 * BEAT))
                     for b in range(spec.sram_bytes // mib)]
            for a, d in spots:
                t.write(a, d)
            t.sync(spots[-1][0])
            for a, d in spots:
                t.compare(a, d)
        t.m("back to the DDR4: MEM_SEL = 0")
        t.sync(0)
        t.w(S.CL_MEM_SEL, 0)
        t.p(S.CL_MEM_SEL, 0, 3, 1000)
        # the DDR4 kept the image loaded before: the first beats of the MNIST program
        t.compare(cm.prog_addr & ~(BEAT - 1), bytes(cm.dram.data[cm.prog_addr & ~(BEAT - 1):
                                                                 cm.prog_addr + 256]))
    return t.text(), t.runs


def replay(text: str):
    """The trace as a host sequence (session.py requests): what test_pulsar_trace.sv does,
    for ModelCard and the cocotb CL test bench. Returns the counters of every run; raises
    on the first mismatch."""
    runs: list[dict] = []
    cur: dict = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        op, *f = line.split(" ")
        if op == "M":
            continue
        if op == "E":
            break
        v = [int(x, 16) for x in f]
        if op == "W":
            yield ("wr", v[0], v[1])
        elif op == "R":
            got = yield ("rd", v[0])
            if got & v[2] != v[1]:
                raise AssertionError(f"OCL {v[0]:#x} reads {got:#x}, expected {v[1]:#x}")
        elif op == "P":
            for _ in range(v[3]):
                got = yield ("rd", v[0])
                if got & v[2] == v[1]:
                    break
                yield ("sleep", 100e-9)
            else:
                raise TimeoutError(f"poll of OCL {v[0]:#x}: {got:#x}")
        elif op == "K":
            cur[S.COUNTERS[v[0]]] = yield ("rd", v[1])
            if v[0] == len(S.COUNTERS) - 1:
                runs.append(cur)
                cur = {}
        elif op == "B":
            yield ("mem_wr", v[0], np.array(v[2:2 + v[1]], "<u4").tobytes())
        elif op == "X":
            yield ("mem_rd", v[0], BEAT)
        elif op == "C":
            got = yield ("mem_rd", v[0], BEAT)
            exp = np.array(v[2:2 + v[1]], "<u4").tobytes()
            if got[:len(exp)] != exp:
                raise AssertionError(f"PCIS {v[0]:#x}: {got[:len(exp)].hex()} != {exp.hex()}")
        else:
            raise ValueError(f"trace: unknown operation {op!r}")
    return runs


_COUNTER = re.compile(r"PULSAR_COUNTER (\d+) (\d+) ([0-9a-fA-F]+)")
_ERRORS = re.compile(r"Detected\s+(\d+) errors")


def parse_log(text: str) -> dict:
    """Counters per run, error count, pass / fail from an XSIM log of test_pulsar_trace."""
    runs: dict[int, dict] = {}
    for run, idx, val in _COUNTER.findall(text):
        runs.setdefault(int(run), {})[S.COUNTERS[int(idx)]] = int(val, 16)
    m = _ERRORS.findall(text)
    return {"runs": [runs[k] for k in sorted(runs)],
            "errors": int(m[-1]) if m else None,
            "passed": "*** TEST PASSED ***" in text,
            "mismatches": text.count("***ERROR***")}


def check(log_text: str, spec: S.F2Spec, runs: list[dict]) -> tuple[bool, list[str]]:
    """Pass when the test bench reports no error and every run's cycles are at or below the
    bound. Inside / outside the sampled set is reported (it is what calibration fixes)."""
    from .cli import bounds
    res = parse_log(log_text)
    out = [f"errors: {res['errors']}, mismatches: {res['mismatches']}, "
           f"test bench: {'PASSED' if res['passed'] else 'FAILED'}"]
    ok = res["passed"] and res["errors"] == 0 and len(res["runs"]) == len(runs)
    if len(res["runs"]) != len(runs):
        out.append(f"{len(res['runs'])} of {len(runs)} runs reported counters")
    for run, meas in zip(runs, res["runs"]):
        c = meas["cycles"]
        if run.get("memory") == S.MEM_SRAM:
            b = bounds(spec.on_sram(), run["cm"])
            exact = c == b["ideal"] == b["bound"]
            ok &= exact
            out.append(f"{run['name']} {run['label']}: {c:,} cycles from the on-chip memory; "
                       f"model {b['ideal']:,} ({'EQUAL' if exact else 'DIFFERENT'})")
            continue
        b = bounds(spec, run["cm"])
        lo, hi = b["set"]
        where = "inside the sampled set" if lo <= c <= hi else "OUTSIDE the sampled set"
        within = c <= b["bound"]
        ok &= within
        out.append(f"{run['name']} {run['label']}: {c:,} cycles; set {lo:,}..{hi:,} ({where}); "
                   f"bound {b['bound']:,} ({'within' if within else 'ABOVE'}); "
                   f"ideal {b['ideal']:,}")
    return ok, out


def main(argv=None) -> int:
    import argparse
    import json
    import time
    ap = argparse.ArgumentParser(prog="python -m pulsar.f2.xsim", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace", help="write the host trace of the XSIM test")
    t.add_argument("--config", default="n16", choices=sorted(S.CONFIGS))
    t.add_argument("--out", required=True)
    c = sub.add_parser("check", help="check an XSIM log of test_pulsar_trace")
    c.add_argument("--config", default="n16", choices=sorted(S.CONFIGS))
    c.add_argument("--log", required=True)
    c.add_argument("--json", help="write the result here (state done / failed)")
    c.add_argument("--start", type=int, help="start time (s) of the simulation, for the record")
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    spec = S.CONFIGS[a.config]
    text, runs = build(spec, root)
    if a.cmd == "trace":
        Path(a.out).write_text(text)
        print(f"trace: {len(text.splitlines())} operations, {len(runs)} PULSAR runs -> {a.out}")
        return 0
    log = Path(a.log).read_text(errors="replace")
    ok, lines = check(log, spec, runs)
    for line in lines:
        print(line)
    print("XSIM with the real sh_ddr: " + ("PASS" if ok else "FAIL"))
    if a.json:
        res = parse_log(log)
        rec = {"config": a.config, "kind": "xsim", "state": "done" if ok else "failed",
               "end": int(time.time()), "summary": lines,
               "runs": [{"name": r["name"], "label": r["label"], "counters": m}
                        for r, m in zip(runs, res["runs"])]}
        if a.start:
            rec["start"] = a.start
        Path(a.json).write_text(json.dumps(rec, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
