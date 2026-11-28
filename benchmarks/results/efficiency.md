# Performance and efficiency estimates (stage 5)

**All numbers on this page are estimates** except the cycle counts (cycle-exact,
verified against RTL) and the ECP5 Fmax (nextpnr place & route). Method: ADR-0014.

## Clock

UltraScale+ (KV260) Fmax is **not measured**: there is no open-source P&R for it and
Vivado is not used yet. Results are given for assumed clocks 150, 250, 300 MHz.
Measured reference on ECP5 (nextpnr, out-of-context, -6 speed grade, i9 configuration):

- LFE5U-45F {'N': '8', 'AXI_DATA_W': '64', 'WBUF_ROWS': '512', 'ABUF_ROWS': '2048', 'ACC_ROWS': '256', 'PBUF_ROWS': '48', 'RQ_LANES': '1'}: **46.77 MHz**

## Peak compute (N = 16)

| clock | peak |
|---|---|
| 150 MHz (assumed) | 0.077 TOPS (2·N²·f) |
| 250 MHz (assumed) | 0.128 TOPS (2·N²·f) |
| 300 MHz (assumed) | 0.154 TOPS (2·N²·f) |

## Workloads (KV260 configuration)

| workload | GMAC | cycles (ideal mem) | cycles (DDR model) | effective TOPS @250 MHz (DDR) | energy / inference, µJ (opt – pess) | of it DRAM | TOPS/W (opt – pess) |
|---|---|---|---|---|---|---|---|
| MNIST-CNN | 0.0016 | 24,631 | 26,111 | 0.030 | 54.0 – 142.2 | 54 – 41 % | 0.06 – 0.02 |
| ResNet-18 convolutions (21 layers, sum) | 1.8141 | 9,760,843 | 9,928,840 | 0.091 | 24343.7 – 72190.8 | 30 – 20 % | 0.15 – 0.05 |

TOPS/W here = useful operations (2 per MAC) / estimated **dynamic** energy of the
accelerator and its DRAM traffic; it is independent of the clock. Static power, the
processing system and the board are excluded, so it is not comparable to a board-level
watt-meter number until stage 6 measures one.
