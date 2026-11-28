#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Generate the LiteDRAM DDR3 core of the QMTECH XC7A100T board (phase B, ADR-0018).

One generator, two targets with the same user interface (every user port is in the
PULSAR clock domain, 50 MHz):

  hw   A7DDRPHY (ISERDESE2 / OSERDESE2 / IDELAYE2) + S7PLL from the 50 MHz oscillator:
       sys 100 MHz, sys4x 400 MHz (+ 90 deg for DQS), IDELAYCTRL 200 MHz, pulsar 50 MHz.
       DDR3-800, controller 1:4. Module ``pulsar_litedram_hw``.
  sim  the same controller, crossbar, CDCs and frontends; the PHY is LiteDRAM's
       SDRAMPHYModel built with the *A7DDRPHY's own* PhySettings (read / write latency,
       read / write phases) and the MT41K128M16 timings; clocks are inputs.
       Module ``pulsar_litedram_sim``.

User ports (pulsar domain):
  pulsar_axi   AXI4 slave, 128-bit data, 28-bit byte address, 1-bit IDs (PULSAR DMA)
  loader_wb    Wishbone slave, 32-bit, word addressed                  (UART loader)
  ctrl         AXI4-Lite slave -> LiteDRAM CSRs (DFII software control, PHY delays)
               through an AXI-Lite clock-domain crossing; map in <out>/csr.json.

DDR3 pins: official ChinaQMTECH DDR3.ucf of this core board (all in bank 16), identical
to litex-boards' qmtech_artix7_fgg676 platform. The IO standard follows the bank
voltage (VCCO_16), to be measured on the board: SSTL15 (schematic rail "1V5",
litex-boards) by default, SSTL135 (vendor UCF) with --iostd SSTL135 (docs/board-bringup.md).

Usage: gen_litedram.py --target hw|sim --out DIR [--iostd SSTL15|SSTL135]
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from migen import ClockDomain, ClockDomainsRenamer, Record, Signal

from litex.build.generic_platform import IOStandard, Misc, Pins, Subsignal
from litex.gen import LiteXModule
from litex.soc.integration.export import get_csr_json
from litex.soc.integration.soc_core import SoCCore
from litex.soc.interconnect import wishbone
from litex.soc.interconnect.axi import AXILiteClockDomainCrossing, AXILiteInterface

from litedram.frontend.axi import LiteDRAMAXI2Native, LiteDRAMAXIPort
from litedram.frontend.wishbone import LiteDRAMWishbone2Native
from litedram.modules import MT41K128M16
from litedram.phy import s7ddrphy
from litedram.phy.model import SDRAMPHYModel

SYS_HZ, PULSAR_HZ = 100e6, 50e6
# PULSAR port = controller width (128 bit = one DDR3 BL8 burst of the x16 chip): a
# narrower port goes through LiteDRAM's up-converter, which keeps one read in flight
# (cmd buffer depth 0) and cut the read bandwidth ~6x in simulation (ADR-0018).
AXI_DW, AXI_AW, AXI_IW = 128, 28, 1     # 256 MB; PULSAR N = 8 with AXI_DATA_W = 128

# Official QMTECH DDR3.ucf (XC7A100T-2FGG676 core board), bank 16.
DDR3_PINS = {
    "a": "E17 G17 F17 C17 G16 D16 H16 E16 H14 F15 F20 H15 C18 G15",
    "ba": "B17 D18 A17", "ras_n": "A19", "cas_n": "B19", "we_n": "A18",
    "dm": "A22 C22",
    "dq": "D21 C21 B22 B21 D19 E20 C19 D20 C23 D23 B24 B25 C24 C26 A25 B26",
    "dqs_p": "B20 A23", "dqs_n": "A20 A24",
    "clk_p": "F18", "clk_n": "F19", "cke": "E18", "odt": "G19", "reset_n": "H17",
}
_WIDTHS = {"a": 14, "ba": 3, "ras_n": 1, "cas_n": 1, "we_n": 1, "dm": 2, "dq": 16, "dqs_p": 2,
           "dqs_n": 2, "clk_p": 1, "clk_n": 1, "cke": 1, "odt": 1, "reset_n": 1}


def ddr3_io(iostd: str):
    sub = []
    for name, pins in DDR3_PINS.items():
        std = ("DIFF_" + iostd) if name in ("dqs_p", "dqs_n", "clk_p", "clk_n") else iostd
        extra = [Misc("IN_TERM=UNTUNED_SPLIT_40")] if name in ("dq", "dqs_p", "dqs_n") else []
        sub.append(Subsignal(name, Pins(pins), IOStandard(std), *extra))
    return [("ddram", 0, *sub, Misc("SLEW=FAST"))]


def user_ios(target: str):
    clk_dir = [("pulsar_clk", 0, Pins(1)), ("pulsar_rst", 0, Pins(1))]
    if target == "hw":
        return [("clk50", 0, Pins("U22"), IOStandard("LVCMOS33")), ("rst", 0, Pins(1))] + clk_dir
    return [("sys_clk", 0, Pins(1)), ("sys_rst", 0, Pins(1))] + clk_dir


class _CRG(LiteXModule):
    """hw: one PLL, all clocks phase-related; resets released after PLL lock."""

    def __init__(self, platform):
        from litex.soc.cores.clock import S7IDELAYCTRL, S7PLL
        self.cd_sys = ClockDomain()
        self.cd_sys4x = ClockDomain()
        self.cd_sys4x_dqs = ClockDomain()
        self.cd_idelay = ClockDomain()
        self.cd_pulsar = ClockDomain()
        self.pll = pll = S7PLL(speedgrade=-2)
        self.comb += pll.reset.eq(platform.request("rst"))
        pll.register_clkin(platform.request("clk50"), 50e6)
        pll.create_clkout(self.cd_sys, SYS_HZ)
        pll.create_clkout(self.cd_sys4x, 4 * SYS_HZ)
        pll.create_clkout(self.cd_sys4x_dqs, 4 * SYS_HZ, phase=90)
        pll.create_clkout(self.cd_idelay, 200e6)
        pll.create_clkout(self.cd_pulsar, PULSAR_HZ)
        self.idelayctrl = S7IDELAYCTRL(self.cd_idelay)
        self.comb += [platform.request("pulsar_clk").eq(self.cd_pulsar.clk),
                      platform.request("pulsar_rst").eq(self.cd_pulsar.rst)]
        # create_clkout() already holds every domain's reset until the PLL locks.


class _SimCRG(LiteXModule):
    def __init__(self, platform):
        self.cd_sys = ClockDomain()
        self.cd_pulsar = ClockDomain()
        self.comb += [self.cd_sys.clk.eq(platform.request("sys_clk")),
                      self.cd_sys.rst.eq(platform.request("sys_rst")),
                      self.cd_pulsar.clk.eq(platform.request("pulsar_clk")),
                      self.cd_pulsar.rst.eq(platform.request("pulsar_rst"))]


def a7_settings():
    """PhySettings of the real A7DDRPHY at this clock (used by the simulation model)."""
    pads = Record([(k, w) for k, w in _WIDTHS.items()])
    phy = s7ddrphy.A7DDRPHY(pads, memtype="DDR3", nphases=4, sys_clk_freq=SYS_HZ)
    return phy.settings


class PulsarLiteDRAM(SoCCore):
    # Same CSR map for both targets (the model PHY has no CSRs): the host init code
    # (sw/pulsar/board/ddr3.py) uses one address set.
    csr_map = {"ddrphy": 0, "identifier_mem": 1, "sdram": 2}

    def __init__(self, platform, target: str):
        SoCCore.__init__(self, platform, SYS_HZ, cpu_type=None, integrated_rom_size=0,
                         integrated_sram_size=0, with_uart=False, with_timer=False,
                         with_ctrl=False, bus_standard="axi-lite", ident="PULSAR LiteDRAM",
                         csr_data_width=32)
        self.crg = _CRG(platform) if target == "hw" else _SimCRG(platform)
        module = MT41K128M16(SYS_HZ, "1:4")
        if target == "hw":
            self.ddrphy = phy = s7ddrphy.A7DDRPHY(platform.request("ddram"), memtype="DDR3",
                                                 nphases=4, sys_clk_freq=SYS_HZ)
        else:
            self.ddrphy = phy = SDRAMPHYModel(module, settings=a7_settings(), clk_freq=SYS_HZ)
        self.add_sdram("sdram", phy=phy, module=module, with_soc_interconnect=False)
        xbar = self.sdram.crossbar

        # PULSAR DMA: AXI4, 128-bit, pulsar domain (CDC in the crossbar, no width converter).
        port = xbar.get_port(data_width=AXI_DW, clock_domain="pulsar")
        axi = LiteDRAMAXIPort(data_width=AXI_DW, address_width=AXI_AW, id_width=AXI_IW,
                              clock_domain="pulsar")
        self.axi2native = ClockDomainsRenamer("pulsar")(LiteDRAMAXI2Native(axi, port))
        platform.add_extension(axi.get_ios("pulsar_axi"))
        self.comb += axi.connect_to_pads(platform.request("pulsar_axi"), mode="slave")

        # UART loader: Wishbone, 32-bit, pulsar domain.
        lport = xbar.get_port(data_width=32, clock_domain="pulsar")
        wb = wishbone.Interface(data_width=32, adr_width=AXI_AW - 2)
        self.wb2native = ClockDomainsRenamer("pulsar")(LiteDRAMWishbone2Native(wb, lport))
        platform.add_extension(wb.get_ios("loader_wb"))
        self.comb += wb.connect_to_pads(platform.request("loader_wb"), mode="slave")

        # Host control of the CSRs (init, calibration) from the pulsar domain.
        ctrl_p = AXILiteInterface(data_width=32, address_width=32, clock_domain="pulsar")
        ctrl_s = AXILiteInterface(data_width=32, address_width=32)
        self.ctrl_cdc = AXILiteClockDomainCrossing(ctrl_p, ctrl_s, cd_from="pulsar", cd_to="sys")
        self.bus.add_master(name="ctrl", master=ctrl_s)
        platform.add_extension(ctrl_p.get_ios("ctrl"))
        self.comb += ctrl_p.connect_to_pads(platform.request("ctrl"), mode="slave")


def _plain(v):
    """PhySettings fields may be CSR-backed Signals: report their reset value."""
    return v.reset.value if isinstance(v, Signal) else v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", choices=["hw", "sim"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iostd", choices=["SSTL15", "SSTL135"], default="SSTL15")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.target == "hw":
        from litex.build.xilinx import Xilinx7SeriesPlatform
        platform = Xilinx7SeriesPlatform("xc7a100tfgg676-2", ddr3_io(args.iostd) + user_ios("hw"),
                                         toolchain="openxc7")
    else:
        from litex.build.sim import SimPlatform
        platform = SimPlatform("sim", user_ios("sim"))
    soc = PulsarLiteDRAM(platform, args.target)
    name = f"pulsar_litedram_{args.target}"
    v = platform.get_verilog(soc, name=name)
    cwd = os.getcwd()
    try:                     # Migen writes the memory init files into the working dir
        os.chdir(out)
        v.write(f"{name}.v")
    finally:
        os.chdir(cwd)
    # Memory init files ($readmemh) next to the core: make their paths absolute so the
    # simulator / synthesis find them from any working directory.
    vf = out / f"{name}.v"
    vf.write_text(re.sub(r'\$readmemh\("([^"/]+)"', lambda mo: f'$readmemh("{(out / mo.group(1)).resolve()}"',
                         vf.read_text()))
    csr = json.loads(get_csr_json(soc=soc, csr_regions=soc.csr_regions, constants=soc.constants,
                                  mem_regions=soc.mem_regions))
    phy = soc.ddrphy.settings
    from litedram.init import get_sdram_phy_init_sequence
    seq, _ = get_sdram_phy_init_sequence(phy, soc.sdram.controller.settings.timing)
    csr["pulsar"] = {"target": args.target, "iostd": args.iostd if args.target == "hw" else None,
                     "init_sequence": [list(x) for x in seq],
                     "read_leveling": args.target == "hw", "modules": phy.strobes,
                     "delays": getattr(phy, "delays", 0), "bitslips": getattr(phy, "bitslips", 0),
                     "dfii_phases": phy.nphases, "dfi_bytes": phy.dfi_databits // 8,
                     "sys_hz": SYS_HZ, "pulsar_hz": PULSAR_HZ,
                     "phy": {k: _plain(getattr(phy, k)) for k in ("phytype", "nphases", "rdphase", "wrphase",
                                                         "cl", "cwl", "read_latency",
                                                         "write_latency", "cmd_latency")}}
    (out / "csr.json").write_text(json.dumps(csr, indent=1))
    print(f"wrote {out / (name + '.v')} and csr.json")


if __name__ == "__main__":
    main()
