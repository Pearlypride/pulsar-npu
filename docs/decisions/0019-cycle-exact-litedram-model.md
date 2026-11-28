# ADR-0019: Cycle-exact model of the LiteDRAM memory path

- Status: Accepted (simulation; the board has not been run)
- Date: 2026-11-28
- Stage: 7
- Amends: [ADR-0018](0018-qmtech-ddr3-litedram.md) §5–6 (DDR3 timing model, results)

## Context

ADR-0018 described LiteDRAM with the fixed-latency DDR model of ADR-0012 (`DetAxiMem`
with `QMTECH_DDR3`: read 12, row miss +4, refresh every 391 cycles for 18, write
response 3), calibrated on micro-programs. It bounded every RTL run, but the typical
prediction was off in both directions: self-test 1–2 % low, MNIST 0.7 % high
(≈ 61,000 predicted, 60,576 / 60,580 measured). With block RAM (phase A) and with our
own DDR model (KV260 configuration), the prediction equals the RTL to the cycle. The
question: which part of LiteDRAM's behaviour does the model get wrong, can it be made
exact, and if not, what accuracy is guaranteed.

## What the calibrated model did not describe

Read from the LiteDRAM / LiteX sources of the pinned commits (frontend/axi.py,
frontend/adapter.py, core/crossbar.py, core/bankmachine.py, core/multiplexer.py,
core/refresher.py) and confirmed in the RTL:

| # | mechanism (LiteDRAM, this configuration) | calibrated model |
|---|---|---|
| 1 | **Read reservation**: the AXI frontend accepts a read beat only while fewer than 16 beats are outstanding (`r_buffer` depth 16); ARVALID waits, measured up to 52 cycles | AR always accepted, any number in flight |
| 2 | **One burst per direction in the frontend**: AR / AW sit in a one-entry buffer until their last beat is sent as a 16-byte native command; read and write bursts alternate round-robin at burst granularity; a write command leaves only when its data is in the 16-beat W buffer | per-burst latencies, independent channels |
| 3 | **Bank lock in the crossbar**: a port may only queue commands for one bank at a time; the next bank (the next 2 KiB of the address space) waits until the previous bank's queue is empty. A single port gets no bank parallelism | per-bank open rows, banks independent |
| 4 | **Bank machine**: 8-entry lookahead; open page with auto-precharge when the next queued command targets another row; PRE → tRP → ACT → tRCD with tRAS / tRC / tWR counters | row miss = constant +4 |
| 5 | **Read / write turnaround** in the multiplexer: READ → WRITE through 7 cycles, WRITE → READ after tWTR + WL + tCCD = 5; anti-starvation after 32 (read) / 16 (write) cycles in one direction | none |
| 6 | **Refresh**: timer of 782 sys cycles, request one cycle later, then every bank machine first finishes its command and closes its row, PRE-ALL, tRP, REF, tRFC = 32: ≈ 37 sys cycles; all rows closed afterwards | R / W blocked for 18 PULSAR cycles at a fixed phase; rows stay open |
| 7 | **Write response** when the last beat leaves the frontend buffer for the clock-domain crossing (before the DRAM write) | 3 cycles after the last W beat |
| 8 | **Clock-domain crossings**: three asynchronous FIFOs (command 4, write data 16, read data 16) with 2-flop gray-pointer synchronizers in each direction; read data returns 9 sys cycles after the CAS command | in the constant latency |
| 9 | **ZQCS**: the ZQCS timer's one-cycle pulse must coincide with the end of a refresh sequence (periods 10⁸ and 782 sys cycles): at most once every 391 s, or never | none |

Items 1–6 are queueing interactions, not latencies: a constant fitted on one program
is wrong for another, which is why no calibration made the old model exact.

## Decision

1. **A register-level transcription of the LiteDRAM path in Python**,
   `pulsar.perf.litedram.LiteDramAxi`: AXI frontend (burst-to-beat, buffers,
   reservations, read/write arbiter), the three asynchronous FIFOs with their
   synchronizers, crossbar with bank locks, 8 bank machines (lookahead, row tracking,
   auto-precharge, tRP / tRCD / tRAS / tRC / tWR), multiplexer (command / request
   choosers, tRRD / tFAW / tCCD / tWTR, RTW / WTR, anti-starvation), refresher (timer,
   postponer, sequencer, ZQCS) — the Migen logic of exactly this configuration, two
   clock domains (sys 100 MHz, PULSAR 50 MHz, aligned rising edges). Same interface as
   `DetAxiMem`; the timing of the PHY does not matter (the controller enforces every
   DDR3 timing with its own counters, and the read data path is a fixed delay).
2. **The PULSAR model honours ARREADY / AWREADY**: `pulsar.perf.cyclesim` now models
   the read arbiter's lock (`pulsar_axi_rd_arb`: an address waiting for ARREADY keeps
   the arbiter) and the DMA's AR / AW handshakes. With `DetAxiMem` (ready always 1)
   nothing changes; every earlier prediction is unchanged.
3. **The initial state is an input**: `LiteDramState` (refresh / ZQCS timers, refresh
   sequence in progress, multiplexer state and anti-starvation counters, open rows,
   positions of all round-robin arbiters, timing counters). `idle_at(phase)` gives an
   idle controller at any of the 782 refresh-timer phases;
   `compiler.predict.litedram_phases(cm)` predicts all of them.
4. **Simulation clocking fixed to match the board**: the simulation derived the PULSAR
   clock from the sys clock with a flip-flop; the simulator then updated sys-domain
   flops before PULSAR-domain flops sampled them at the common edge — every crossing
   one sys cycle earlier than with the PLL's phase-aligned outputs (MNIST measured
   60,576 → 60,807 cycles after the fix, +0.4 %). Both clocks now come from one
   counter (`fpga/sim/pulsar_ddr3_mem.sv`), so flops of both domains sample pre-edge
   values, as on the board.
5. The guaranteed bound stays the fast `MemTiming.wcet()` bound of ADR-0018 (cheap, a
   validated upper bound); the exact model is for typical predictions and the latency
   set.

## Validation (simulation)

- **Lock-step against the generated core** (`sim/board_ddr3/test_litedram_model.py`):
  a randomized AXI master (streaming, row hits, same-bank row misses, random
  addresses, store-heavy phases, bursts of 1–32 beats, R / B back-pressure, W gaps,
  idle stretches) drives the RTL and the model; ARREADY, AWREADY, RVALID / RID /
  RLAST, WREADY, BVALID must be equal in every cycle: **1.18 million PULSAR cycles over
  10 seeds, ≈ 465,000 R beats, ≈ 277,000 W beats, ≈ 3,000 refreshes — no difference in
  any cycle** (in CI: 20,000 cycles per run, random seed). Every
  mechanism of the table is reached (precharge, auto-precharge, RTW / WTR,
  anti-starvation, AR and W back-pressure, full read reservation, refresh under
  traffic), except tFAW and two busy bank machines, which a single port cannot reach
  (bank lock, item 3).
- **Board top with PULSAR** (`sim/board_ddr3`, `inference` and `latency`): the
  LiteDRAM state is read from the RTL at the first cycle of every run; the cycle model
  started from it must reproduce **all ten CSR counters**:

| network (N = 8, 50 MHz) | ideal | exact model, all 782 refresh phases | RTL runs = model | bound |
|---|---:|---:|---|---:|
| self-test | 4,309 | 4,476 – 4,549 | 4,513, 4,504, 4,518 (3 of 3 equal) | 5,248 |
| MNIST | 60,019 | 60,791 – 60,949 | 60,807, 60,829 (2 of 2 equal); 300 back-to-back runs at random refresh phases: **300 of 300 equal**, 60,795 – 60,949, all inside the set | 64,144 |

## What is guaranteed

- **In simulation: prediction = RTL to the cycle**, for any program, given LiteDRAM's
  state at the program start — every counter, as with block RAM.
- **On the board the start state is not observable** (the refresh timer phase, the
  ZQCS timer, the arbiter positions left by earlier traffic). The prediction is
  therefore a **set**: the exact latency for each of the 782 refresh phases (table
  above: 1.6 % wide for self-test, 0.26 % for MNIST). The arbiter positions widen
  it a little: a different start position of one arbiter shifts the first accesses by
  a sys cycle, and such a shift can move a later refresh onto another burst — MNIST at
  one phase: 60,798 or 60,849 cycles depending on the crossbar / frontend arbiter
  positions (sampled; not enumerated). The guaranteed bound stays above the whole set.
- **Not covered by the model, to check on the board**:
  1. Clock-domain crossings at the common edge: the first synchronizer flop captures a
     value launched by the other domain on the same edge. With the PLL's aligned
     clocks this is an ordinary synchronous path that nextpnr times (it reports the
     PULSAR ↔ sys paths, 1.2–1.4 ns before routing); if clock skew made it capture the
     new value, a crossing would be one sys cycle earlier. Check: board runs must fall
     inside the predicted set.
  2. ZQCS (item 9): when it happens, one refresh is ≈ 20 sys cycles longer; covered by
     the bound only.
  3. The loader's Wishbone port must be idle during a run (the host protocol does not
     touch DRAM while PULSAR runs).
- Option, not implemented: start PULSAR on the refresh timer's pulse (a signal out of
  the generated core) — the phase at start would be fixed and the board would show one
  exactly predictable number per program, at the cost of up to 7.8 µs before the
  start.

## Consequences

- The DDR3 "typical" prediction of ADR-0018 (±2 %) is replaced by the exact model;
  ADR-0018's calibration items for controller latencies become a consistency check
  (the controller is the same RTL on the board); the IO standard, read leveling and
  CDC items stay.
- Cost: the Python model runs at ≈ 75 µs per PULSAR cycle (MNIST 4.6 s, ResNet-18
  ≈ 40 min per refresh phase) against ≈ 10 µs for `DetAxiMem`; the bound and the
  compiler's quick estimates keep the fast model.
- The model is tied to the pinned LiteDRAM commits and this configuration (1:4, 8
  banks, these timings, one active port): a LiteDRAM update must re-run the
  lock-step test.

---

## Кратко (RU)

Старая модель DDR3 (фиксированные задержки, откалиброванные микротестами) расходилась с
RTL на ±2 %: она не описывала очереди LiteDRAM — резервирование 16 строк буфера чтения
(ARVALID ждёт), блокировку банка в кроссбаре (один порт работает только с одним банком
за раз), упреждающую выборку и автопрекардж банковых автоматов, переключения
чтение↔запись, регенерацию с закрытием всех строк, синхронизаторы CDC. Это очереди, а не
задержки, поэтому калибровка их не лечит. Решение: потактовый перевод логики LiteDRAM на
Python (`pulsar.perf.litedram`) + учёт ARREADY/AWREADY в модели PULSAR. Заодно исправлено
тактирование симуляции (такт PULSAR делился триггером — CDC срабатывал на такт раньше, чем
на плате с PLL). Проверка: сверка с RTL по каждому сигналу AXI каждый такт на случайном
трафике и на всей плате с PULSAR — все 10 счётчиков совпадают до такта (self-test, MNIST).
Гарантия: в симуляции предсказание = RTL до такта при известном состоянии контроллера на
старте. На плате это состояние (фаза таймера регенерации, позиции арбитров) хосту не
видно, поэтому предсказание — набор значений по 782 фазам (self-test: 4 476–4 549); граница
WCET выше всего набора. На плате остаётся проверить синхронизаторы CDC и редкий ZQCS.
