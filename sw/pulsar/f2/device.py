# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Devices that execute pulsar.f2.session requests.

Mmio       an F2 instance: the AFI's application PF found in sysfs by its PCIe IDs; BAR0
           (OCL) and BAR4 (PCIS -> DDR4) mapped with mmap from the device's resource
           files (resource4_wc, write-combining, for bulk writes when the kernel offers
           it). Needs read/write access to those files (root, or a udev rule; see
           docs/f2-bringup.md). The AFI itself is loaded with the AWS FPGA management tools
           (``afi_load``).
ModelCard  a Python model of the card: CL registers, DDR4 bytes; START runs the program
           with the golden machine (outputs) and the cycle model of the F2 path
           (counters). For the CLI's --model mode and the tests: no F2 needed.
"""
from __future__ import annotations

import mmap
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

from . import spec as S

SYSFS = Path("/sys/bus/pci/devices")


def find_devices(root: Path = SYSFS, vendor: int = S.VENDOR_ID,
                 device: int = S.DEVICE_ID) -> list[Path]:
    """Application PFs of loaded PULSAR AFIs (sorted by PCI address = slot order)."""
    out = []
    for d in sorted(root.glob("*")):
        try:
            v = int((d / "vendor").read_text(), 16)
            dv = int((d / "device").read_text(), 16)
        except (OSError, ValueError):
            continue
        if (v, dv) == (vendor, device):
            out.append(d)
    return out


class Mmio:
    """PULSAR AFI on an F2 FPGA slot."""

    def __init__(self, slot: int = 0, root: Path = SYSFS, window: int = 1 << 30):
        devs = find_devices(root)
        if len(devs) <= slot:
            raise FileNotFoundError(
                f"no PULSAR AFI (PCI {S.VENDOR_ID:04x}:{S.DEVICE_ID:04x}) on slot {slot}; "
                f"found {len(devs)}. Load it first: pulsar-f2 afi-load <agfi-id>")
        self.path = devs[slot]
        self._files, self._maps = [], []
        self.bar0 = self._map("resource0", 0x2000)
        wc = self.path / "resource4_wc"
        self.bar4 = self._map("resource4", window)
        self.bar4_wr = self._map("resource4_wc", window) if wc.exists() else self.bar4

    def _map(self, name: str, size: int) -> mmap.mmap:
        f = open(self.path / name, "r+b", buffering=0)
        size = min(size, os.fstat(f.fileno()).st_size or size)
        m = mmap.mmap(f.fileno(), size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        self._files.append(f)
        self._maps.append(m)
        return m

    def do(self, req):
        op = req[0]
        if op == "rd":
            return struct.unpack_from("<I", self.bar0, req[1])[0]
        if op == "wr":
            struct.pack_into("<I", self.bar0, req[1], req[2] & 0xFFFFFFFF)
            return None
        if op == "mem_wr":
            addr, data = req[1], req[2]
            self.bar4_wr[addr:addr + len(data)] = data
            return None
        if op == "mem_rd":
            addr, n = req[1], req[2]
            return bytes(self.bar4[addr:addr + n])
        if op == "sleep":
            time.sleep(req[1])
            return None
        raise ValueError(op)

    def close(self):
        for m in self._maps:
            m.close()
        for f in self._files:
            f.close()


def afi_load(slot: int, agfi: str) -> str:
    """Load an AFI with the AWS FPGA management tools (sdk_setup.sh, run as root)."""
    out = subprocess.run(["fpga-load-local-image", "-S", str(slot), "-I", agfi, "-H"],
                         capture_output=True, text=True, check=True)
    return out.stdout


def afi_describe(slot: int) -> str:
    out = subprocess.run(["fpga-describe-local-image", "-S", str(slot), "-H"],
                         capture_output=True, text=True, check=True)
    return out.stdout


class ModelCard:
    """The card as a Python model (see module docstring). ``cm``: the compiled network
    the host is going to load (the model runs that program when START names its address);
    ``timing``: DDR4 timing of the cycle model (default the spec's)."""

    def __init__(self, spec: S.F2Spec, cm=None, timing=None, mem_bytes: int = 1 << 28):
        self.spec, self.cm = spec, cm
        self.timing = timing or spec.mem
        self.dram = bytearray(mem_bytes)
        self.regs = {S.CSR_PROG: 0, S.CSR_STATUS: 0, S.CSR_CTRL: 0, S.CL_SCRATCH: 0}
        self.counters = dict.fromkeys(S.COUNTERS, 0)
        self.t = 0.0                       # virtual time (s), advanced by sleeps
        self.hi = {}

    def _cycles(self) -> int:
        return int(self.t * self.spec.clock_mhz * 1e6)

    def do(self, req):
        op = req[0]
        if op == "sleep":
            self.t += req[1]
            return None
        if op == "mem_wr":
            a, data = req[1], req[2]
            self.dram[a:a + len(data)] = data
            return None
        if op == "mem_rd":
            return bytes(self.dram[req[1]:req[1] + req[2]])
        if op == "wr":
            off, v = req[1], req[2]
            if off == S.CSR_CTRL and v & 1:
                self._run()
            elif off == S.CSR_STATUS:
                self.regs[S.CSR_STATUS] &= ~(v & 0b110)
            elif off in (S.CSR_PROG, S.CL_SCRATCH):
                self.regs[off] = v
            return None
        if op == "rd":
            off = req[1]
            cfg = self.spec.cfg
            if off == S.CL_MAGIC:
                return S.MAGIC
            if off == S.CL_CONFIG:
                return cfg.n | (cfg.axi_w << 8)
            if off == S.CL_STATUS:
                return 1 | (2 if self.regs[S.CSR_STATUS] & 2 else 0)
            if off == S.CL_CLK_MHZ:
                return int(self.spec.clock_mhz)
            if off in (S.CL_CYCLES_LO, S.CL_GLOBAL_LO):
                v = self._cycles() if off == S.CL_CYCLES_LO else int(self.t * 1e9 / S.GLOBAL_NS)
                self.hi[off + 4] = v >> 32
                return v & 0xFFFFFFFF
            if off in (S.CL_CYCLES_HI, S.CL_GLOBAL_HI):
                return self.hi.get(off, 0)
            if off == S.CL_PCIS_WR:
                return 0
            if off == S.CSR_ID:
                return 0x5053_0000 | (1 << 8) | cfg.n
            if S.CSR_CNT0 <= off < S.CSR_CNT0 + 4 * len(S.COUNTERS):
                return self.counters[S.COUNTERS[(off - S.CSR_CNT0) // 4]]
            return self.regs.get(off, 0)
        raise ValueError(op)

    def _run(self):
        from pulsar.compiler.predict import predict
        from pulsar.golden.machine import Machine
        cm = self.cm
        if cm is None or self.regs[S.CSR_PROG] != cm.prog_addr:
            self.regs[S.CSR_STATUS] = 0b100          # ERROR: unknown program
            return
        top = cm.dram.top
        img = np.frombuffer(bytes(self.dram[:top]), np.uint8).copy()
        out = Machine(cm.cfg, img).run(cm.program, max_insns=10 ** 8).dram
        self.dram[:top] = bytes(np.asarray(out, np.uint8)[:top])
        pred = predict(cm, self.spec.path(self.timing))
        self.counters = dict(pred.sim.counters)
        self.t += self.counters["cycles"] / (self.spec.clock_mhz * 1e6)
        self.regs[S.CSR_STATUS] = 0b010
