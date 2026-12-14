# ADR-0028: SRAM-only mode on AWS F2 — an on-chip memory with an exact timing contract, chosen by a register

- Status: Accepted
- Date: 2026-12-11
- Stage: 14

## Context

Stage 13 ran PULSAR on a real card (AWS F2, VU47P, ADR-0021). Every output was bit-exact
and every run stayed below the bound, but the number of cycles of a program was not
reproducible: 26,624 … 27,174 for MNIST over 985,675 runs. The counters that do not see the
memory were equal to the model in every run. The spread comes from the DDR4 behind the
shell: its periodic stall is not tied to START, and the controller runs on its own clock
(266.5 MHz against the CL's 250 MHz).

The project's claim is stronger than "below a bound": with no external memory in the loop
the latency of a program is one number, known before the run. That claim had only been
shown in simulation. The owner asked for it on the card: the whole MNIST network — program,
weights, activations — in memory on the chip, the DDR4 in no cycle; 1000+ runs, all with
the same cycle count, equal to the model; the same network through the DDR4 next to it.

## Decisions

1. **The on-chip memory is an AXI4 slave written to the model's contract.**
   `fpga/aws_f2/pulsar_f2_sram.sv`: 2^14 words of 512 bit (1 MiB, 32 UltraRAM blocks), the
   port of `sh_ddr`. Its timing is the contract of the cycle model's memory (`DetAxiMem`)
   with `F2_SRAM = MemTiming(rd_latency=10, rd_gap=1, wr_gap=1, b_latency=4)`: AR and AW
   always accepted, the first beat of a read exactly 10 cycles after its address, one beat
   per cycle, bursts in order, a write response exactly 4 cycles after the last beat. The
   RTL is the twin of that model and is checked against it cycle by cycle (requests,
   responses and data; `sim/aws_f2/test_f2_sram.py`, random traffic with back-pressure).
   The latency is long on purpose: three UltraRAM output registers and two address
   registers make 250 MHz easy; what the mode needs is a latency that never changes, not a
   short one.

2. **It sits behind the path the DDR4 sits behind, and a register chooses.**
   `pulsar_f2_memsel` connects the end of the existing path (upsizer, PCIS mux, register
   slice) either to `sh_ddr` or to the on-chip memory. So the host loads and reads it
   through PCIS exactly as it does the DDR4, and the cycle model of the path (`F2Path`) is
   the same for both: only the `MemTiming` differs. The choice is the register `MEM_SEL`
   (OCL 0x1028); the switch happens only with PULSAR idle and nothing in flight. With the
   on-chip memory chosen, the `sh_ddr` port sees no VALID at all.

   One AFI therefore holds both memories, and the comparison of stage 14 runs on one
   bitstream: same placement, same clock, same host — only the register differs.

3. **A build parameter, the old CL unchanged.** `SRAM_AW` (address bits of 64-byte words;
   0 = no on-chip memory: the path is wired to `sh_ddr` as before). New configuration
   `n16v2`: N = 16, weight decoder v2 (ADR-0027), `SRAM_AW = 14`, port probes. `n16s` is the
   same without the decoder, kept as the fallback had timing failed. `n16` is as it was.

4. **The bound of this mode is the run.** For the on-chip memory `ideal() = wcet() =` the
   timing itself: `pulsar-f2 bounds` prints one number. `pulsar-f2 --mem sram bench / soak`
   fails unless every run takes exactly that number of cycles.

5. **Port probes.** `pulsar_f2_probe`: 16 registers per memory port (requests and beats per
   channel; cycle of the first AR, first and last R, last W, last B; cycles AR / AW / W
   waited, cycles R was awaited, longest gap inside a read burst, cycles a write burst was
   open). Cleared in the first cycle of a program, frozen at its end, read over OCL
   (0x1080 the DDR4 port, 0x10C0 the on-chip port). The model has the same registers
   (`PortProbe`). They show, per run, where the DDR4 moved the cycles — and that the
   unused port stayed silent.

## Alternatives

- **Block RAM instead of UltraRAM**: 1 MiB is 228 RAMB36 against 32 URAM288; the device
  has 960 URAM blocks (not 1,280 as first written; corrected in ADR-0030) that the design does not use otherwise.
- **A second AFI without the DDR4 path**: simpler RTL, but the comparison would be between
  two placements, and the host would need another way to load the memory.
- **Making the DDR4 deterministic** (tie the refresh to START, remove the clock crossing):
  the controller is the shell's encrypted IP; neither can be changed from the CL.
- **A shorter read latency** (5 – 6 cycles without the output registers): faster programs,
  a tighter path on a device where the build met 250 MHz with 0.04 ns of slack before.

## Consequences

- Only networks that fit 1 MiB run in this mode (MNIST: 210 KiB with INT8 weights, 157 KiB with AF4). The
  device has UltraRAM for about 40 times more; the cost is routing and timing, not tried.
- Vivado, post-route, 250 MHz: WNS +0.036 ns (`n16v2`), +0.048 ns (`n16s`); `n16` had
  +0.041 ns. Synthesis cell count of the whole CL with the shell's DDR4 controller:

  | configuration | LUT | FF | UltraRAM | RAMB36 |
  |---|---:|---:|---:|---:|
  | `n16` (stage 8c) | 80,117 | 59,860 | 2 | 56 |
  | `n16s` (+ on-chip memory, select, probes) | 81,450 | 62,540 | 34 | 56 |
  | `n16v2` (+ weight decoder v2) | 83,745 | 63,204 | 34 | 56 |

- A program from the on-chip memory is faster than through the DDR4 (MNIST: 25,212 cycles
  against a median of about 26,900) only because the read latency is 10 cycles instead of
  35; the point of the mode is the spread, which is zero.
- The cycle model gained nothing new for this mode: the memory model existed since stage 2
  and was the specification of the RTL, not a fit to it.

## Outcome on the card (stage 14, measured on AWS F2 (VU47P))

One session, 33 minutes, AFI `agfi-09c0233d5eaca2723` (`n16v2`), 250 MHz. Raw data in
`benchmarks/results/f2_hw/s2/`, report [f2_det.md](../../benchmarks/results/f2_det.md).

- **On-chip memory: 605,554 runs in 6 series, every series one cycle count, equal to the
  model computed before the session.** Self-test 3,671; MNIST INT8 25,212 (5,000 runs, then
  588,554 runs back to back for 5 minutes, then 1,000 more after the DDR4 runs); MNIST AF4
  23,758; MNIST with the `groups` layout 25,708. In the 17,000 runs of the five series that
  recorded them, all 10 counters and all 16 registers of the port equal the model in every
  run, the DDR4 port's registers read 0 and the "queue was full" flag stayed 0. The
  5-minute series recorded the cycle count of every run and compared the memory with the
  loaded image 4 times: 0 bytes differ. No wrong output.
- **DDR4, same bitstream:** MNIST INT8 26,849 / 27,040 / 27,333 cycles (min / median / max),
  464 different values in 5,000 runs; no run above the bound (37,435).
- **Decoder v2 on the card:** MNIST AF4 and ResNet-18 AF4 (50 runs, through the DDR4)
  bit-exact with the golden model. In the model and on the card an INT8 program is longer
  on `n16v2` than on `n16` (MNIST through the DDR4: +136 cycles in the model): every weight
  burst passes the decoder's three stages.
- **The DDR4 model with the shared command path** (`F2_DDR4_BUS`, fitted on stage-13 micro
  programs, [f2_bus.md](../../benchmarks/results/f2_bus.md)) was not fitted to any network
  nor to this session. Its range holds 93 % of the new MNIST runs (the stage-13 model: 17 %),
  its median is 56 cycles above the measured one. It is still not exact: it places the
  wait on the write beats (`w_stall` 904 against a measured median of 95), the card places
  it on the reads that follow (`r_gap` 355 against 136), and for ResNet-18 AF4 neither
  range holds a run (measured median 10,119,369; the two models 10,102,283 and 10,128,734).
- **STORE layouts for the DDR4** (`--store-align`), predicted before the session not to help
  MNIST, do not: `beat` +79, `groups` +282 cycles at the median against the default
  layout. They do what they were made for (`w_stall` 95 -> 43 -> 36), and the extra LOAD
  rows of the wider pitch cost more. The default layout stays; the option stays for
  programs with a different ratio of STORE to LOAD.

**Кратко (RU).** На AWS F2 в CL добавлена память на кристалле: 1 МиБ UltraRAM за тем же
трактом, что и DDR4, с точным контрактом тайминга (чтение — 10 тактов, ответ на запись — 4),
который совпадает с давно существующей моделью памяти. Память выбирается регистром
`MEM_SEL` в одном битстриме, поэтому сравнение с DDR4 честное: та же разводка, та же сеть.
На каждом порту памяти стоят 16 измерительных регистров. Тайминг сошёлся на 250 МГц
(+0,036 нс), частоту понижать не пришлось. Итог на карте: 605 554 прогона из памяти на
кристалле, в каждой серии одно число тактов, равное модели (MNIST 25 212); в 17 000
прогонов, где записывались все счётчики и регистры порта, они тоже равны модели, а порт
DDR4 молчит. Через DDR4 на том же битстриме — 464 разных
значения в 5 000 прогонов. Ограничение: в режим помещаются только сети до 1 МиБ. Модель
общего командного тракта DDR4 (подогнана по данным этапа 13) накрывает 93 % новых прогонов
MNIST вместо 17 %, но точной не стала. Выравнивание STORE в компиляторе на MNIST не
помогает (+79 / +282 такта), как и предсказывала модель; оно оставлено опцией.
