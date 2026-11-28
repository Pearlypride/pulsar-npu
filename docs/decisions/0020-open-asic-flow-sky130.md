# ADR-0020: Open ASIC flow for PULSAR: OpenLane 2 + sky130 in Docker, no SRAM macros yet

- Status: Accepted (flow runs; nothing fabricated)
- Date: 2026-11-29
- Stage: 7c

## Context

Stage 7c asks to take PULSAR N = 4 through an open ASIC flow (OpenLane 2 / OpenROAD,
SkyWater sky130), get GDS and reports (area, frequency, power), show the die's layers and
estimate the Tiny Tapeout footprint, shrinking the configuration if the machine cannot
run the flow. Constraints: no sudo; `/home` nearly full, the system partition has room.

## Decisions

1. **OpenLane 2.3.10 from its Docker image** (`asic/run.sh`): Nix needs root; the pip
   install would need every tool built by hand. Docker is usable without sudo here and
   keeps the image (7.4 GB) and the PDK (Docker volume `pulsar-sky130-pdk`, fetched by
   OpenLane's ciel: sky130A with `sky130_fd_sc_hd`, IO, primitives, SRAM macros) on the
   system partition. Runs go to `asic/<design>/runs/` (not committed).
2. **Two designs** (`asic/array4`, `asic/top4`): the N = 4 array (the compute core) and
   the whole accelerator at N = 4 with tiny scratchpads (WBUF 16, ABUF 32, ACC 16,
   PBUF 12 rows, queues of 4, one requantization lane, no activation LUT). Target
   20 ns (50 MHz, the FPGA board clock), `sky130_fd_sc_hd`, default utilization.
3. **Scratchpads as flip-flops** for now (`pulsar_sram_1r1w` is inferred memory). SRAM
   macros need a wrapper per macro size and port style; that is the next step if a
   tapeout is planned.

## Results

| | `array4` (array N = 4) | `top4` (accelerator N = 4) |
|---|---:|---:|
| die / std-cell area | 0.296 / 0.116 mm² | 2.139 / 1.046 mm² |
| instances (flip-flops) | 17,085 (1,177) | 119,601 (16,185) |
| setup slack at 20 ns: tt 25 °C / ss 100 °C | +11.74 / +4.90 ns | +7.97 / **−1.48 ns** |
| estimated Fmax (from slack): tt / ss | ≈ 121 / ≈ 66 MHz | ≈ 83 / ≈ 46 MHz |
| hold | no violations | ss: −0.41 ns, 41 paths |
| power (OpenROAD estimate, 50 MHz) | 11.2 mW | 89 mW |
| DRC (Magic / KLayout) · LVS | 0 / 0 · 0 | 0 / 0 · 0 |
| antenna nets · max-slew pins | 4 · 22 | 111 · 895 |
| Tiny Tapeout tiles (161 × 111.52 µm) | 11–16 (fits 6 × 2 / 8 × 2) | 98–130 (does not fit; max 16) |

A single processing element (`asic/pe1`, added with the Lab's OpenLane monitor) is 0.0106 mm² of
cells (1,725 instances, 69 flip-flops), die 0.0347 mm², DRC / LVS / antenna / slew all 0,
≈ 55 (ss) – 93 (tt) MHz, 1.8 mW estimated: 1–2 Tiny Tapeout tiles.

## Consequences

- The RTL is ASIC-clean as written (lint, synthesis, DRC, LVS with the same sources as
  the FPGA builds).
- Tiny Tapeout: only a small array fits, and only with an IO wrapper (8 in / 8 out /
  8 bidir pins vs PULSAR's AXI ports) and memory outside the tile. The whole accelerator
  needs SRAM macros and a larger slot; timing closure at 50 MHz in the slow corner
  needs a pass on the post-processing / requantization paths (or a lower clock).
- The Lab's "Silicon" view shows every run's GDS layers, flow steps and these metrics.

---

## Кратко (RU)

PULSAR N = 4 прошёл открытый ASIC-поток (OpenLane 2.3.10 в Docker, sky130): ядро (массив 4×4) —
0,296 мм², DRC/LVS чисто, ≈ 66–121 МГц, 11 мВт, 11–16 плиток Tiny Tapeout; весь ускоритель с
крошечными буферами — 2,14 мм², DRC/LVS чисто, но в медленном углу 50 МГц не держит, 98–130
плиток (в Tiny Tapeout не влезает). Буферы пока на триггерах; для изготовления нужны SRAM-макросы
и обёртка выводов. Образ и PDK — на системном разделе. Один PE (`asic/pe1`) — 0,035 мм², чисто,
≈ 55–93 МГц, 1–2 плитки.
