# ADR-0029: 16 MiB of on-chip memory on AWS F2 — banks behind a register tree, a longer but still exact read latency

- Status: Accepted
- Date: 2026-12-13
- Stage: 15

## Context

Stage 14 (ADR-0028) showed the project's claim on a real card for MNIST: with the network
in memory on the chip, 605,554 runs took one number of cycles, the model's. The memory was
1 MiB, so the claim was shown for a toy network only. ResNet-18 with AF4 weights is
13.5 MiB (program, weights, activations). The owner asked for the same proof on it: at
least 16 MiB of UltraRAM, a new AFI, 1000+ runs with one cycle count equal to the model,
the same network through the DDR4 next to it. The known risk was timing: the 1 MiB build
met 250 MHz with 0.036 ns of slack, and 16 MiB is 512 UltraRAM blocks, which do not fit
one region of the device. The owner's rule for that case: lower the frequency and say so,
do not cut the mode.

## Decisions

1. **16 banks of 1 MiB, each exactly the memory of stage 14.**
   `pulsar_f2_sram` with `AW = 18`: 16 instances of `pulsar_f2_sram_bank` (2^14 words of
   512 bit, 32 UltraRAM, three output registers), the block whose timing was already known
   to close. One inferred array of 2^18 words would have left the cascade and the placement
   to the tool.

2. **A register tree to the banks and back, the same number of stages for both ports.**
   The write port and the read address reach a bank through three register stages: one
   common, one per group of four banks, one per bank (`dont_touch`, so the copies stay
   apart and the placer puts each next to its banks; no shift-register extraction). Read
   data comes back through three: a fabric register at the bank, the mux of the group, the
   mux of the groups. The banks are not floorplanned; only the control logic stays in the
   SLR of the memory path. Writes and reads take the same three stages on the way in, so
   a read after a write of the same word sees it, as before.

3. **The read latency becomes 16 cycles (was 10), and stays a constant.**
   `F2_SRAM16 = MemTiming(rd_latency=16, rd_gap=1, wr_gap=1, b_latency=4)`. The contract is
   the same `DetAxiMem`: first beat exactly 16 cycles after the address, then one per cycle,
   write response 4 cycles after the last beat. The model of the mode is the old model with
   one number changed; ideal = bound = the run. `sim/aws_f2/test_f2_sram.py` runs the banked
   memory in lock-step with it (8 and 16 banks, the smallest latency the pipeline allows
   included), `cl_sram` and the XSIM trace write and read a place in every bank.

4. **A new configuration, `n16v3`; `n16v2` and its AFI are untouched.**
   With one bank the module is the stage-14 RTL (no extra stage, latency 10). The CL
   `CONFIG` register already carried the size (log2(bytes) - 16 = 8).

5. **Every F2 session now leaves evidence** (`scripts/f2_run.sh`): the instance as its
   metadata service describes it, `fpga-describe-local-image` of the loaded AFI, the AFI as
   EC2 describes it, the commit of the host software, a termination record, and SHA-256 of
   every raw file made on the instance before the copy. Sessions with such a list are stored
   in the repository byte for byte.

## Alternatives

- **Lower the clock to 200 MHz first**: not needed; and on this shell `clk_main_a0` is fixed
  at 250 MHz, so a slower PULSAR means a second clock domain between PULSAR and the shell's
  ports, which is exactly what the mode exists to avoid. It stays the fallback.
- **Keep latency 10 with fewer stages**: one stage each way across the die did not look
  safe with 0.036 ns of slack to start from; the mode needs a constant latency, not a short
  one.
- **Floorplan the banks by hand**: no data on where they should go before a first build;
  the placer's result met timing.
- **More than 16 MiB**: the device has 960 blocks (30 banks; the 1,280 first written here was wrong, see ADR-0030), nothing needs them yet.

## Consequences

- Vivado 2025.2, post-route, 250 MHz: **WNS +0.002 ns**, TNS 0, WHS +0.010 ns (`n16v2`:
  +0.036 ns). Met, with no margin to speak of: the next addition to this CL should expect
  to spend effort on timing. 514 UltraRAM blocks (512 + the two of PULSAR's scratchpad).
  Build 2,894 s.
- Programs from the 16 MiB memory are slightly slower than from the 1 MiB one (MNIST:
  25,351 cycles against 25,212), because every read burst waits 6 cycles more.
- Networks up to 16 MiB run in the mode: ResNet-18 with AF4 weights does (13.5 MiB), with
  INT8 weights it does not.

## Outcome (measured on AWS F2 (VU47P), 2026-12-13, AFI `agfi-00861003f9dd3d63a`)

- ResNet-18 with AF4 weights from the on-chip memory: **8,206 runs in three series (2,000;
  1,000 after the DDR4 runs; 5,206 in five minutes), every run 10,016,402 cycles
  (40.066 ms)**, the number the model gave before the session. Every output bit-exact.
- The control: self-test 3,755, MNIST INT8 25,351, MNIST AF4 23,864 cycles, 5,000 runs
  each, all equal to the model.
- The same ResNet-18 through the DDR4 on the same bitstream, 2,000 runs: 10,117,954 /
  10,118,917 / 10,121,446 cycles (min / median / max), a spread of 3,492 cycles (14 us);
  about 1 % slower than from the chip.
- Frequency was not lowered: 250 MHz, measured 250.0010 MHz against the host clock.
- Session 65 minutes, $2.15; build instance 56 minutes. Tables:
  `benchmarks/results/f2_det16.md`; raw files, evidence and hashes:
  `benchmarks/results/f2_hw/s3/`.

**Кратко (RU).** Память на кристалле расширена с 1 до 16 МиБ: 16 банков по 1 МиБ (каждый —
ровно память этапа 14), к ним и обратно — дерево регистров по три ступени, чтобы длинные
провода через кристалл не мешали 250 МГц. Цена — латентность чтения 16 тактов вместо 10, но
она по-прежнему константа, поэтому модель режима осталась точной: меняется одно число.
Тайминг сошёлся на 250 МГц с запасом +0,002 нс (почти без запаса), частоту понижать не
пришлось. На карте: ResNet-18 AF4 из памяти на кристалле — 8 206 прогонов, в каждом
10 016 402 такта (40,066 мс), ровно как предсказала модель; через DDR4 на том же битстриме —
от 10 117 954 до 10 121 446 тактов. Каждая сессия F2 теперь оставляет доказательства:
метаданные машины, описание загруженного AFI с самой карты и SHA-256 сырых файлов.
