# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Devices that execute pulsar.f2.session requests.

Mmio       an F2 instance: the AFI's application PF found in sysfs by its PCIe IDs; BAR0
           (OCL) and BAR4 (PCIS -> DDR4) mapped with mmap from the device's resource
           files (resource4_wc, write-combining, for bulk writes when the kernel offers
           it). Needs read/write access to those files (root, or a udev rule; see
           docs/f2-bringup.md). The AFI itself is loaded with the AWS FPGA management tools
           (``afi_load``).
ModelCard  a Python model of the card: CL registers, DDR4 bytes and the on-chip memory of
           the configuration (MEM_SEL picks one); START runs the program with the golden
           machine (outputs) and the cycle model of the F2 path (counters, port probes).
           For the CLI's --model mode and the tests: no F2 needed.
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
        # No kernel driver binds the application PF, so memory decoding may be off (the
        # BARs would read all ones): sysfs "enable" turns it on (pci_enable_device).
        en = self.path / "enable"
        try:
            if en.read_text().strip() == "0":
                en.write_text("1")
        except OSError:
            pass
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

    def __init__(self, spec: S.F2Spec, cm=None, timing=None, mem_bytes: int = 1 << 28,
                 phase_from_time: bool = False, llm=None):
        self.spec, self.cm = spec, cm
        # a language model (pulsar.f2.llm.Bundle): its two programs run on a golden machine
        # that keeps the transformer unit's state between runs (stage 18)
        self.llm, self.llm_machine, self.llm_tfm = llm, None, {}
        self.timing = timing or spec.mem
        # False: every run starts at the timing's refresh phase (one cycle count per
        # program). True: the phase follows the card's virtual time, as on hardware.
        self.phase_from_time = phase_from_time
        self.mems = [bytearray(mem_bytes), bytearray(spec.sram_bytes)]
        self.mem_sel = 0                   # CL register MEM_SEL: 0 DDR4, 1 on-chip
        self.regs = {S.CSR_PROG: 0, S.CSR_STATUS: 0, S.CSR_CTRL: 0, S.CL_SCRATCH: 0, S.CSR_TOKEN: 0,
                     S.CSR_POS: 0, S.CSR_NEXT: 0}
        self.counters = dict.fromkeys(S.COUNTERS, 0)
        self.probes = [dict.fromkeys(S.PROBE, 0), dict.fromkeys(S.PROBE, 0)]
        self.run_t = 0
        self.t = 0.0                       # virtual time (s), advanced by sleeps
        self.hi = {}

    def _cycles(self) -> int:
        return int(self.t * self.spec.clock_mhz * 1e6)

    @property
    def dram(self) -> bytearray:
        """The memory in use (MEM_SEL)."""
        return self.mems[self.mem_sel]

    def _addr(self, a: int) -> int:
        # the on-chip memory decodes only the address bits it has (it repeats above)
        return a % len(self.dram) if self.mem_sel else a

    def do(self, req):
        op = req[0]
        if op == "sleep":
            self.t += req[1]
            return None
        if op == "mem_wr":
            a, data = self._addr(req[1]), req[2]
            self.dram[a:a + len(data)] = data
            return None
        if op == "mem_rd":
            a = self._addr(req[1])
            return bytes(self.dram[a:a + req[2]])
        if op == "wr":
            off, v = req[1], req[2]
            if off == S.CSR_CTRL and v & 1:
                self._run()
            elif off == S.CSR_STATUS:
                self.regs[S.CSR_STATUS] &= ~(v & 0b110)
            elif off in (S.CSR_PROG, S.CL_SCRATCH, S.CSR_TOKEN, S.CSR_POS):
                self.regs[off] = v
            elif off == S.CL_MEM_SEL and self.spec.sram_aw:
                self.mem_sel = v & 1
            return None
        if op == "rd":
            off = req[1]
            cfg = self.spec.cfg
            if off == S.CL_MAGIC:
                return S.MAGIC
            if off == S.CL_CONFIG:
                return self.spec.config_word()
            if off == S.CL_STATUS:
                return (1 | (2 if self.regs[S.CSR_STATUS] & 2 else 0)
                        | (S.ST_MEM_SEL if self.mem_sel else 0))
            if off == S.CL_MEM_SEL:
                return 3 * self.mem_sel
            if off == S.CL_RUN_T_LO:
                return self.run_t & 0xFFFFFFFF
            if off == S.CL_RUN_T_HI:
                return self.run_t >> 32
            if S.CL_PROBE_DDR <= off < S.CL_PROBE_SRAM + 64:
                i = (off - S.CL_PROBE_DDR) // 4
                return self.probes[i // 16][S.PROBE[i % 16]]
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

    def _timing(self):
        if self.mem_sel:
            return self.spec.sram
        t = self.timing
        if self.phase_from_time and t.t_refi:
            from dataclasses import replace
            t = replace(t, refresh_phase=(t.refresh_phase + self._cycles()) % t.t_refi)
        return t

    def _run(self):
        from pulsar.compiler.predict import predict
        from pulsar.golden.machine import Machine
        cm = self.cm
        prog = self.regs[S.CSR_PROG]
        b = self.llm
        if b is not None and prog in (b.init_addr, b.token_addr):
            from pulsar.isa.encoding import Program
            from pulsar.perf.cyclesim import simulate
            if self.llm_machine is None:
                self.llm_machine = Machine(self.spec.cfg, np.frombuffer(bytes(self.dram[:len(b.data)]), np.uint8))
            m, which = self.llm_machine, "init" if prog == b.init_addr else "token"
            m.tfm.token, m.tfm.pos = self.regs[S.CSR_TOKEN], self.regs[S.CSR_POS]
            words = b.words(which)
            m.run(Program.from_bytes(b"".join(w.to_bytes(16, "little") for w in words)), max_insns=10 ** 8)
            self.regs[S.CSR_NEXT] = m.tfm.next
            self.llm_tfm.update(token=m.tfm.token, pos=m.tfm.pos)
            sim = simulate(words, self.spec.cfg, self.spec.path(self._timing(), S.PortProbe()), prog,
                           tfm=self.llm_tfm)
        elif cm is not None and prog == cm.prog_addr:
            top = cm.dram.top
            img = np.frombuffer(bytes(self.dram[:top]), np.uint8).copy()
            out = Machine(cm.cfg, img).run(cm.program, max_insns=10 ** 8).dram
            self.dram[:top] = bytes(np.asarray(out, np.uint8)[:top])
            sim = predict(cm, self.spec.path(self._timing(), S.PortProbe())).sim
        else:
            # Another program in card memory (pulsar.f2.hw micro programs): counters from
            # the cycle model; its effect on memory is not modelled.
            from pulsar.perf.cyclesim import simulate
            words = []
            for k in range(4096):
                a = self._addr(prog + 16 * k)
                w = int.from_bytes(self.dram[a:a + 16], "little")
                words.append(w)
                if w & 0xF == 7:                     # END
                    break
            else:
                self.regs[S.CSR_STATUS] = 0b100      # ERROR: no program there
                return
            sim = simulate(words, self.spec.cfg, self.spec.path(self._timing(), S.PortProbe()),
                           prog)
        self.counters = dict(sim.counters)
        # the port that served the run counted, the other one saw nothing
        self.probes = [dict.fromkeys(S.PROBE, 0), dict.fromkeys(S.PROBE, 0)]
        self.probes[self.mem_sel] = dict(sim.mem.probe.v)
        self.run_t = self._cycles()
        self.t += self.counters["cycles"] / (self.spec.clock_mhz * 1e6)
        self.regs[S.CSR_STATUS] = 0b010
