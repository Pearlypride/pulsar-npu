# PULSAR through an open ASIC flow (SkyWater sky130)

**English** · [Русский](asic.ru.md)

Stage 7c: the RTL that runs on FPGAs goes through OpenLane 2 (OpenROAD, Yosys, Magic,
KLayout, Netgen) with the SkyWater sky130 PDK, to GDS and signoff reports. Nothing here
has been fabricated; the numbers are the flow's own reports (timing and power are
OpenROAD estimates, not silicon measurements).

```bash
asic/run.sh array4      # OpenLane 2.3.10 in Docker (ghcr.io/efabless/openlane2:2.3.10)
asic/run.sh top4        # PDK: Docker volume pulsar-sky130-pdk (ciel, sky130A, sky130_fd_sc_hd)
make lab                # "Chip 3D" → "Кремний": GDS layers in 3D, the flow's steps, metrics
```
Runs land in `asic/<design>/runs/RUN_*` (not committed). The PDK and the image are on
the system partition (Docker), about 1.2 GB per run in the checkout.

## Designs

| design | what | configuration |
|---|---|---|
| `pe1` | one processing element | INT8 × INT8 → INT32 MAC |
| `array4` | the compute core: N × N weight-stationary systolic array | N = 4 (16 PEs, INT8 × INT8 → INT32) |
| `top4` | the whole accelerator (`pulsar_top`) | N = 4, AXI 32 bit, WBUF 16 / ABUF 32 / ACC 16 / PBUF 12 rows, queues of 4, 1 requantization lane, no activation LUT |

Scratchpads become flip-flops (no SRAM macros are used), which is why `top4` uses tiny
buffers: even so, Yosys counts 56.6 k generic cells, 16 k of them flip-flops.

## Results: `array4` (N = 4 array), target 20 ns (50 MHz)

| | |
|---|---|
| die / core | 0.2959 mm² (538.6 × 549.4 µm) / 0.2767 mm² |
| standard cells | 0.1156 mm², 17,085 instances (1,177 flip-flops, 1,257 timing-repair buffers, 3,900 taps), utilization 41.8 % |
| timing (setup slack at 20 ns → estimated Fmax) | tt 25 °C 1.80 V: +11.74 ns → ≈ 121 MHz · ss 100 °C 1.60 V: +4.90 ns → ≈ 66 MHz · ff −40 °C 1.95 V: ≈ 148 MHz; no setup / hold violations in any of the 9 corners |
| power (OpenROAD, default activity, 50 MHz) | 11.2 mW (internal 6.8, switching 4.5, leakage 0.13 µW) — an estimate |
| signoff | DRC: Magic 0, KLayout 0 · LVS: 0 errors · antenna: 4 nets after repair (23 diodes) · max slew: 22 pins in the slow corners |

The Fmax figures are derived from the slack at the 20 ns target (the flow optimised for
50 MHz); a run with a tighter target would be needed to claim them.

## Tiny Tapeout

A sky130 Tiny Tapeout tile is 161 × 111.52 µm (≈ 0.018 mm²); the largest project is
8 × 2 = 16 tiles.

- `pe1` (one PE): 0.0106 mm² of cells (1,725 instances, 69 flip-flops), die 0.0347 mm², DRC / LVS /
  antenna / slew all 0, ≈ 55 (ss) – 93 (tt) MHz, 1.8 mW estimated → **1–2 tiles**.
- `array4`: 0.1156 mm² of standard cells → 16 tiles at the utilization of this run,
  15 at 45 %, 11 at 60 %: **fits only the largest (8 × 2) or a 6 × 2 slot at high
  utilization**. An N = 2 array (4 PEs) would take about a quarter.
- `top4` (whole accelerator): 1.0456 mm² of standard cells (119,601 instances, 16,185 flip-flops), die 2.139 mm²,
  utilization 50.1 % → **98–130 tiles: does not fit Tiny Tapeout** (16 tiles at most). It
  passes DRC (Magic 0, KLayout 0) and LVS (0); typical corner +7.97 ns of setup slack at
  20 ns (≈ 83 MHz), but the slow corner (ss 100 °C 1.60 V) **misses 50 MHz**: setup −1.48 ns
  (88 paths), hold −0.41 ns (41 paths), ≈ 46 MHz; 111 antenna nets and 895 max-slew pins
  remain; power ≈ 89 mW (OpenROAD estimate). Most of the area is flip-flops standing in
  for SRAM: a tapeout would use SRAM macros (sky130 ships 1–2 KB macros) or a larger slot
  (Caravel's user area is ≈ 10 mm²).
- IO: a Tiny Tapeout project has 8 inputs, 8 outputs and 8 bidirectional pins; PULSAR's
  AXI4 master and AXI-Lite slave need a serial wrapper (the UART loader of the FPGA
  boards, or SPI) and memory outside the tile (e.g. a QSPI RAM on the board), with the
  scratchpads reduced further. That wrapper does not exist yet.

---

**Кратко (RU)** — см. [asic.ru.md](asic.ru.md).
