# ADR-0033: A language model on two FPGAs of one f2.12xlarge — feasibility first

- Status: Accepted, with the owner's decision of 2026-12-17 (section "Decision"): the relay
  over two cards is not built; the stage becomes timing first, then stories42M on one card.
- Date: 2026-12-17
- Stage: 23

## Context

Stage 22 left one card at 471,198 cycles per token of stories15M (530.6 tokens per second,
configuration `n16w`, post-route slack +0.001 ns). The quota now allows an f2.12xlarge: two
VU47P cards in one instance. The goal of stage 23 is a larger model, an instruct one if
possible, spread over the two cards, **keeping the two properties that matter: every token
equal to the integer reference, and one cycle count per token equal to the cycle model**,
the hand-over between the cards included.

Rule as before: determinism before speed. Labels: measured / simulation / estimate.

## Step 1: what the study found

All numbers: [llm_two_fpga.md](../../benchmarks/results/llm_two_fpga.md), made by
`benchmarks/llm_two_fpga.py` (software and arithmetic; nothing ran on RTL or on a card).

### 1. Capacity of a card (estimate)

- xcvu47p has 960 UltraRAM blocks. **864 of them are in the CL region of the Small Shell**
  (counted in Vivado on the routed checkpoint of `n16w`, step 1 of the new plan; the study
  first assumed 844 from the "88 %" of the AWS user guide).
- `n16w` as built uses 546 (synthesis): 512 for the 16 MiB memory, 32 for 1 MiB of key / value
  memory, 2 for the wide vector memory.
- All usable UltraRAM gives about 26 MiB per card for weights and key / value memory together,
  against 17 today; two cards 54.5 MB against 33.6 MB. A key / value memory in block RAM
  (2,016 RAMB36 on the device, 76 used) would free a few MiB more.
- The price is timing. The five worst paths of `n16w` are all the same kind: an UltraRAM
  output register to the next register, 3.2 – 3.4 ns of which 91 % is routing, slack +0.001 to
  +0.014 ns. More banks lie farther apart. A larger memory needs one or two more register
  stages in the read tree (a parameter today: read latency 16 cycles; the cycle model has it),
  and even then 250 MHz is not certain.
- The 16 GB of HBM and the DDR4 are DRAM behind controllers with no latency guarantee; on the
  DDR4 we measured a token time that moves (s6b: 2,241 values). Neither can carry "one cycle
  count".

### 2. Candidates

Quality is the integer reference with every activation INT8, as the transformer unit computes,
on windows of 256 tokens (the unit's context). Sizes at 4.5 / 3.5 stored bits per weight.

| model | licence | weights | instruct | AF4 / float perplexity | AF3 / float | AF4, MB | fits two cards today | fits two cards, all UltraRAM (AF4 / AF3) | cycles per token | tokens/s, one sequence |
|---|---|---:|---|---:|---:|---:|---|---|---:|---:|
| stories15M (stage 22) | MIT | 15.2 M | no | 1.099× | 1.339× | 8.5 (image 13.9) | yes (one card) | yes | 471,198, measured | 530.6, measured on one card |
| **stories42M** | MIT | 41.7 M | no | 1.047× | 1.153× | 23.5 (image 31.1) | **yes: 7 layers + (1 layer and the table), 0.9 MB to spare** | yes / yes | 1,228,951, simulation | 197, estimate |
| stories110M | MIT | 109.5 M | no | 1.020× | 1.056× | 61.6 | no | no / yes, tight (47.9 + 4.7 MB of 54.5) | 3.2 M, estimate | 76, estimate |
| SmolLM2-135M-Instruct | Apache-2.0 | 134.5 M | yes | 1.555× | 2.045× | 75.7 | no | no / no (AF3 58.9 MB) | 4.0 M, estimate | 62, estimate |
| Monad (PleIAs) | Apache-2.0 | 56.7 M | yes (reasoning traces) | 1.198× | 1.786× | 31.9 + 8.4 key / value | no | yes / yes | 1.7 M, estimate | 146, estimate |
| Lite-Oute-1-65M-Instruct | Apache-2.0 | 65.0 M | yes | not measured | — | 36.6 | no | yes / yes | 1.9 M, estimate | 128, estimate |
| Minueza-2-96M-Instruct | Apache-2.0 | 96.0 M | yes | not measured | — | 54.0 | no | yes, with no room for key / value memory / yes | 2.8 M, estimate | 87, estimate |

- Perplexity: stories* on TinyStories-valid (32,640 tokens scored), SmolLM2 and Monad on
  WikiText-2 test. Licences as tagged on the model cards, read on 2026-12-17; a wider list with
  the ones rejected (non-commercial, custom, too large, not a Llama block) is in the report.
- **Larger models lose less to 4 bits**: 1.099× → 1.047× → 1.020× from 15 M to 110 M weights.
- **SmolLM2-135M-Instruct answers in software**: "The capital of France is Paris, located in the
  northern part of the country."; "The answer to this question is 2 + 2 = 4."; "1. Red 2. Blue
  3. Green". One of four prompts degenerates into repetition at AF4, and the perplexity ratio
  with INT8 activations is 1.555×. It does not fit two cards in any format we have: 75.7 MB at
  AF4, four cards with all UltraRAM. It also needs grouped-query attention (9 heads, 3 key /
  value heads), which the unit does not have.
- Monad fits two enlarged cards but writes reasoning traces, not answers, and at AF4 the
  first tokens already differ; the two other instruct models have untied tables our loader
  does not take, and their quality is not measured.
- The cycle count of stories42M is the cycle model of a what-if card (n16w with a memory of
  32 MiB, a 2 MiB key / value memory, vectors up to 4,096 and 512 WBUF rows; not built). The same
  what-if card gives 471,198 for stories15M, the measured number. The others are scaled by
  weights from stories42M.

### 3. The link between the cards

Sources: aws-fpga (branch f2) shell interface specification, `cl_ports.vh`, issues 819, 791
and 725; the EC2 F2 page.

- **There is no supported path from card to card.** AWS: no direct FPGA-to-FPGA data path is
  exposed to custom logic on F2; PCIe peer-to-peer is not supported; the CL has no network or
  serial port (the instance's network is the host's). The only path is through the host: card
  A → host memory → card B (registers and the 512-bit PCIS port as we use them now, or PCIM /
  XDMA / DPDK).
- **Clocks.** Each card has its own 250 MHz `clk_main_a0`; nothing documents a common
  reference. The two cards must be treated as asynchronous: a cycle of A is not a cycle of B.
- **Jitter of the host path: no published numbers for F2** (AWS: no benchmarks). Our own
  measurement, one card, session s6b: the host loop ran 508.5 tokens per second against 530.6
  of card time, a mean of 82 µs per token run in Python; **no distribution was recorded**. On
  other hardware an MMIO read is about 1 µs. A virtual machine can stall a host thread for
  milliseconds; pinning to the cores next to the cards, polling instead of interrupts and
  locked memory reduce it, and none of it is a guarantee.
- **What can be deterministic.** Each card's own program: one cycle count on A, one on B, both
  equal to the cycle model, as today. The sum of the two is one number per token. **The time
  between the cards is not cycles of anything and cannot be one number**; it can be measured
  (a histogram and a maximum per session) and bounded in practice, not proven. A hard bound
  would need a wire between the cards, which F2 does not give.
- What crosses per token: the residual vector after the last layer of A (d values of 16 bit,
  1 KB for stories42M) and the embedded next token back from B (the same size).

### 4. Partition

- By layers, as a relay: card A the first layers, card B the rest, the tied table (it is both
  the output head and the embedding) and the arg-max; B embeds the next token and hands it to
  A. Each card keeps the key / value memory of its own layers.
- **A second card adds memory, not speed.** A token passes A and then B; for one sequence the
  time is the sum plus two passes through the host. Two sequences can be interleaved (A works
  on one while B works on the other) for up to twice the total; that is a second step.
- stories42M on `n16w`: 1,228,951 cycles (simulation) = 4.92 ms; with two host passes of 82 µs
  about 197 tokens per second (estimate), against 204 for the A10G at batch 1 on the three
  times smaller stories15M.

### 5. Timing and RTL

Needed for any model above stories15M, on both cards (one bitstream, the role set by the
program):

| change | why | risk |
|---|---|---|
| vector memories and WBUF deeper (vectors to 2,048, WBUF 512 rows) | ffn 1,376 of stories42M; today 1,024 and 256 | block RAM only; small |
| key / value memory 2 MiB (64 UltraRAM, or block RAM) | 7 layers × 256 × 2 × 512 bytes on card A | touches the paths that are critical now |
| export and import of the residual vector (a region of the on-chip memory the host reads and writes between runs) | the hand-over | small if the existing STORE / LOAD of vectors reaches it; to be checked first |
| compiler: a program per card, the table laid out without 2 KiB padding | the table is 12.9 MB where 9.2 MB are data | software only |
| only for stories110M / instruct: memory to ~26 MiB, AF3 on the wide weight path, grouped-query attention, a table longer than one 4 KiB burst | size | **large; 250 MHz unlikely without re-pipelining the memory** |

With 1 ps of slack any build may miss 250 MHz. The plan for that: one more register stage
after the UltraRAM banks first (latency is a parameter of the cycle model, the count stays one
number), a lower clock recipe second; tokens per second are then reported at the clock that
closed.

## Variants

| | what | forecast | risk | work (estimate) |
|---|---|---|---|---|
| **A** | **stories42M on two cards**, memory per card as today (16 MiB), split 7 + 1 layers, hand-over through the host | 1,228,951 cycles (simulation), ~197 tokens/s (estimate); AF4 1.047× float; bit-exact; one cycle count per card | medium: timing at +1 ps; the split has 0.9 MB to spare before the table is repacked | 2 – 3 weeks: compiler split, the RTL of the first three rows, cocotb with two CLs, one build, session s7 |
| B | stories42M on **one** card with ~24 MiB of UltraRAM | the same cycles, no host pass | high: the memory is where timing fails now; it does not use the second card | 2 weeks, mostly timing |
| C | stories110M on two cards: AF3, all UltraRAM, key / value in block RAM | ~3.2 M cycles, ~76 tokens/s (estimates); AF3 1.056× float | high: 52.6 of 54.5 MB, AF3 on the wide path, memory timing, a longer table | 5 – 7 weeks |
| D | SmolLM2-135M-Instruct | does not fit two cards (four with all UltraRAM, f2.48xlarge) | — | not now |
| E | an instruct model that fits (Lite-Oute-65M, Monad) | 128 – 146 tokens/s (estimates) | high: quality unmeasured or poor; untied table or 64 layers of key / value memory | 4 – 6 weeks after a quality check |

## Recommendation (for the owner to decide)

1. **Variant A.** It is the only one that fits the cards nearly as they are, it proves the part
   that is new (two cards, a hand-over, two cycle counts that are each one number, receipts for
   a relay), and its model is better at 4 bits than the one we run.
2. Say plainly in every result: the hand-over goes through the host; its time is **measured**
   per session (histogram, maximum), not a cycle count, and not guaranteed.
3. **No instruct model in this stage.** The one that answers well does not fit two cards. The
   honest road to it is variant A's relay extended to more cards, plus grouped-query attention;
   that is a later stage and a larger instance.
4. Before the build: count the UltraRAM sites of the CL region in Vivado on the n16w checkpoint
   (a few minutes on the build instance) so the capacity stops being an estimate.

## Decision (owner, 2026-12-17)

- **Variant A is not built.** A hand-over through the host breaks "one cycle count from the
  input to the output", which is the thesis of the project. The relay stays in this ADR as a
  possible future, for hardware with a direct link between the chips.
- The IAM policy with `f2.12xlarge` is not applied; the file stays in the repository.
- **The stage is now:** step 1, timing of `n16w` (the count of UltraRAM sites, registers on
  the paths that are critical, a slack of at least +0.1 ns at 250 MHz, a short F2 session s7 on
  the new AFI); step 2, after approval, variant B: stories42M whole on one card.

## Step 1 of the new plan: timing (done)

- **Where the slack went.** Vivado on the routed checkpoint of stage 22: 346 paths of
  `clk_main_a0` under +0.1 ns (10 under +0.02). About half are one kind: the register of the
  read or write address of a memory bank to the UltraRAM blocks of that bank, one register
  for eight columns that lie apart, the worst ones across an SLR boundary (3.1 ns of routing).
  The rest are ordinary paths that the router left where they were once they met 4 ns.
- **What changed.** A bank is eight columns of 64 bit; each has its own copy of the write
  port and the read address in a register next to it (`pulsar_f2_sram_bank`). Place and route
  run with 0.12 ns more clock uncertainty (`small_shell_cl_pnr_user.xdc`), so Vivado keeps
  working on a path until it has that much room.
- **The cycle counts did not change.** The read pipeline of the memory is one stage longer and
  still inside its read latency (16 cycles; 10 for the one-bank memory): the timing contract,
  the cycle model and every program's cycle count are those of stage 22. cocotb: the memory
  against its model (also at the smallest latency, now one more), the CL of every
  configuration, ResNet-18 whole through the CL.
- **Result (Vivado 2025.2, 3,366 s): slack +0.125 ns at 250 MHz** on every clock, hold +0.009 ns
  (the build's own reports say +0.005 ns: they include the 0.12 ns). The clock was not lowered.
  Stage 22: +0.001 ns.
- **Measured on AWS F2 (VU47P), session s7**, AFI `agfi-056f9889c8ad24d17`: 26,520 token runs of
  stories15M from the on-chip memory, every token equal to the reference, **all 471,198
  cycles**, equal to the cycle model in all ten counters (530.6 tokens per second, as in s6b);
  through the DDR4 22,440 runs, no wrong token, 708,988 – 712,108 cycles; selftest 2,997 and
  MNIST AF4 18,126 cycles, equal to the model. 19.7 minutes, $0.65.
  [f2_llm_s7.md](../../benchmarks/results/f2_llm_s7.md), [evidence](../evidence/README.md) 1.5.
- Option E of ADR-0032 asked for +0.05 ns of slack; that condition is now met. It is not part
  of this stage.

## Step 2a: does stories42M fit one card? (no, not as planned)

Compiler and cycle model (simulation), integer reference (software); sites of the CL region
measured in Vivado. [llm_one_card.md](../../benchmarks/results/llm_one_card.md),
`make bench-llm-one-card`.

- **The image with the dense table is 28,053,696 bytes** (table 9,216,000, layers 14,237,696,
  parameter rows and small tables 1,843,712, programs 2,756,208); the key / value memory for
  8 layers and context 256 is 2,097,152. Together 30,150,848 bytes, **930 UltraRAM blocks
  against 864**. The 23.5 MB of the step-1 study counted weights only: programs (one GEMM
  instruction of 16 bytes per tile of 144) and parameter rows (16 bytes in a 64-byte beat)
  add 4.6 MB.
- The dense table itself is a compiler option (`dense_table`), costs no cycles (1,228,951 per
  token in both layouts, one count for every token and position) and saves 3,072,000 bytes.
- Context 128 is not enough (890 blocks). The key / value memory in block RAM is not enough
  alone (866). What reaches a spare of 5 % or more:
  - key / value memory and the programs in block RAM (three 1 MiB banks of the memory built
    from block RAM): 778 blocks, 10.0 % spare, AF4 everywhere (1.047× of float), about 1,140
    of the 1,707 free block RAM tiles (estimate);
  - key / value memory in block RAM and AF3 in a part of the layers: layers 4-7 810 blocks
    (1.084×), MLP 794 (1.100×); attention only 834 (1.075×) is under 5 %. AF3 is not in the
    512-bit weight path of n16w: new decoder RTL;
  - AF3 everywhere, key / value in UltraRAM: 802 blocks, 1.153×;
  - a GEMM instruction that repeats (programs of a few KiB) with context 128: 810 blocks; a
    change of the instruction set and the fetch unit.
- **The table in the DDR4 "for the output only" cannot leave the cycle count alone.** The table
  is tied: the output pass reads all of it in every token (9.2 MB of the 28 MB a token
  reads), and through the DDR4 the count of a token varies (session s7: 2,175 distinct counts
  in 22,440 runs of the same image). Nothing in the image is outside the token.
- Timing at such a fill (forecast, not measured): all three SLRs full of UltraRAM instead of
  63 %, so every bank's address and data cross SLR boundaries with no freedom of placement;
  27 or 28 banks need more groups or one more register stage each way (the read latency and
  with it every cycle count grows by a fixed number; the model follows); block RAM banks need
  their own cascade registers. The clock may have to go down; the report would say so.

Stopped here for the owner's choice; nothing of step 2b is built.

## Пауза 2b (2026-12-17)

Step 2b (variant 4 of step 2a, approved by the owner: key / value memory and programs in block
RAM, everything else in UltraRAM, AF4 everywhere) was put on hold by the owner the day it
started. This is the point to continue from. (Resumed and finished the same day: the next section.)

**Where the code is.** Branch `stage23-2b-wip` (pushed). `main` has nothing of step 2b but
this section. **The branch is not tested**: no cocotb run of the new RTL has finished, no
Vivado run was started. Only this was checked on it: `make lint` is clean and 369 of the 370
Python tests pass. The one that fails is `test_deep_video.py::test_excerpts_equal_the_files`:
the video excerpt of `rtl/tfm/pulsar_tfm.sv` (the key / value memory instance) now has one
more line and must be pinned again.

**Written on the branch (untested unless said).**

- Configuration `n16x` (`sw/pulsar/f2/spec.py`): n16w with 28 MiB of on-chip memory in an
  address space of 32 MiB (25 banks of UltraRAM + 3 of block RAM), key / value memory of
  131,072 rows in block RAM with read latency 8, vectors of 2,048 elements, 512 WBUF rows.
  UltraRAM: 25 x 32 + 2 = 802 of 864 blocks (7.2 % spare; the 778 of step 2a assumed slices
  of 256 KiB). Block RAM, estimate: 3 x 256 + 512 + 80 = 1,360 of 1,788 tiles.
- The image needs no placement of the programs: every bank has the same timing, so the
  compiler only has to stay under 28 MiB (dense image 28,053,696 bytes = 26.75 MiB).
- **No cycle count is expected to change**: the memory keeps the timing of the 16 MiB build
  (read latency 16), and the key / value latency lies inside the fixed 24-cycle flush of a
  pass of the transformer unit (the cycle model has no term for it). So stories42M should
  take the 1,228,951 cycles of step 2a and stories15M on the same bitstream its 471,198.
  Not confirmed in RTL yet.
- RTL: `pulsar_f2_sram` (parameters NBANK, NBRAM; absent banks read as zero),
  `pulsar_f2_sram_bank` (BRAM = 1: 16 columns x 16 blocks of 1,024 x 32 bit, the stages of
  the UltraRAM bank), `pulsar_sram_pipe` (BRAM = 1: slices of 4,096 words in groups of 8
  behind a three-stage register tree), `pulsar_tfm` (VEC_AW, KV_BRAM), parameters through
  `pulsar_top`, `pulsar_cl_core`, `cl_pulsar`, the defines.
- Software: `PulsarConfig.vec_len`, the golden unit sized by it, `compile_llm` uses it;
  `benchmarks/llm_f2.py --card` builds the bundles `stories42M-n16x` (dense table, reference
  tokens, golden machine, cycle model) and `stories15M-n16x` (the image of s6b / s7 with the
  cycle model of n16x); `make llm-one-card`. Never run.
- Tests written, never run to the end: `test_f2_sram_mixed`, `test_f2_sram_mixed_bram`,
  the fourth case of `test_tfm` (MLP of 1,104, key / value in block RAM, latency 8),
  `test_cl_n16x`, and the opt-in `test_cl_llm_bundle` (`LLM_F2_BUNDLE=stories42M-n16x`).
- Floorplan: the slices of the key / value memory are taken out of the SLR2 pblock
  (`small_shell_cl_pnr_user.xdc`). Not tried in Vivado; whether a child cell may sit in the
  parent pblock this way must be checked in the first build.

**Not done.** cocotb of everything above; the bundles; `make ci` on the branch; the Vivado
build (first a synthesis-only run to see how Vivado maps the block RAM memories: the
estimate assumes one RAMB36 per 1,024 x 32 block with byte enables and 15 or 16 per slice of
4,096 x 128); timing (goal +0.05 ns at 250 MHz, else a lower clock); AFI; session s8;
evidence; the GPU comparison; Lab, README.

**Next step when resumed.** On the branch: `make test-rtl PYTEST_ARGS="-x
sim/aws_f2/test_f2_sram.py sim/tfm/test_tfm.py"`, then `make llm-one-card`, then
`make test-rtl PYTEST_ARGS="-k n16x sim/aws_f2/test_cl.py"` and the opt-in bundle test for
both models; then `scripts/f2_instance.sh launch`, `scripts/f2_build.sh n16x --flow SynthCL`.
Known risks: the key / value latency of 8 against the flush of 24 (the unit test decides);
block RAM inference; timing with 93 % of the UltraRAM and about 76 % of the block RAM of
the region in use.

**AWS at the pause.** Nothing running: no F2 instance, no build instance, the CI worker is
terminated (its data volume stays, $6.4 a month). One stopped `t3.medium` in the account
was not started or touched in this stage. AFIs of this stage: `agfi-056f9889c8ad24d17`
(n16w at +0.125 ns, session s7); no AFI of n16x exists. F2 spend: $8.79 in all, $0.65 of it
in stage 23 (s7); step 2 has spent nothing on F2. IAM unchanged.

## Step 2b: stories42M on one card (done, 2026-12-17)

Continued from the pause above on branch `stage23-2b-wip`; everything listed there as untested
was run.

**Simulation.** The whole cocotb suite on the branch: 52 passed, 10 opt-in skipped (the mixed
memory, the block RAM bank, the key / value memory in block RAM with latency 8 inside the
24-cycle flush, `test_cl_n16x`). `make llm-one-card` built the bundles; the golden machine
equals the integer reference on the first 32 tokens of all 8 prompts. `make test-llm-one-card`
(the opt-in `test_cl_llm_bundle`, the whole CL in Verilator, 3 tokens): `stories15M-n16x`
passes in 714 s, `stories42M-n16x` in 1,520 s; tokens and all ten counters equal the cycle
model. **Simulation**: 1,228,951 cycles per token for stories42M, 471,198 for stories15M, as
predicted at the pause: no cycle count changed.

**Vivado 2025.2, r6i.2xlarge.** Synthesis alone (15 min 45 s): 802 UltraRAM, 1,293 RAMB36 and
40 RAMB18 (the estimate was 1,360 tiles), 156,060 flip-flops. Full build 1 h 34 min 37 s, no
negative slack. With the build's over-constraint of 0.12 ns removed
(`analyze_routed.tcl` on the routed checkpoint), **post-route, Vivado**:

| clock | setup slack at the plain constraint |
|---|---:|
| `clk_main_a0`, 250 MHz: the whole of PULSAR | **+0.128 ns** |
| `mmcm_clkout0`: the DDR4 controller (AWS IP) | +0.041 ns |
| `mmcm_clkout6` | +1.681 ns |
| hold, worst | +0.010 ns |

The goal was +0.05 ns at 250 MHz. The design's own clock meets it with +0.128 ns (step 1:
+0.125 ns). The worst clock of the build is the DDR4 controller's, +0.041 ns (step 1: +0.158
ns): **below the goal by 0.009 ns, positive, timing met**. That clock does not drive the
on-chip memory or the cycle counters; the fuller card left the controller less room. The clock
was not lowered: the main clock meets the goal and no path fails. Stated as it is, not as a
goal met on every clock. UltraRAM: 802 of the 864 blocks of the CL region (92.8 %).

**Session s8, measured on AWS F2 (VU47P)**, AFI `agfi-0ff647d70d8be5bcb`, f2.6xlarge, 23.2
minutes, $0.77; summary [f2_llm_s8.md](../../benchmarks/results/f2_llm_s8.md):

| series | token runs | wrong | distinct cycle counts | cycles per token | model |
|---|---:|---:|---:|---:|---:|
| stories42M, on-chip memory (8 prompts, 1 + 10 + 2 passes) | 26,520 | 0 | **1** | **1,228,951** | 1,228,951 = |
| stories42M, through the DDR4 (contrast) | 22,440 | 0 | 3,094 | 1,788,433 .. 1,793,222 | 1,850,147 (phase 0, not a prediction) |
| stories15M on the same bitstream (control) | 6,120 | 0 | 1 | 471,198 | 471,198 = |
| selftest / MNIST AF4 (control) | 2,000 / 2,000 | 0 | 1 / 1 | 2,997 / 17,923 | = / = |
| ResNet-18 AF4, through the DDR4 (control) | 300 | 0 | 277 | 10,190,485 .. 10,193,868 | - |

stories42M from the on-chip memory: 4.916 ms per token, **203.4 tokens per second** of card
time at 250 MHz (clock measured against the host: 250.0027 MHz); every run equals the cycle
model in all ten counters. Through the DDR4 the same image gives 139.6 tokens per second and
3,094 different cycle counts.

**Against a GPU, stories42M** (GPU session g2, **measured on GPU NVIDIA A10G**, the protocol of
stage 19; report [gpu_vs_pulsar_s8.md](../../benchmarks/results/gpu_vs_pulsar_s8.md)):

| system | batch | ms per token (p50) | tokens per second |
|---|---:|---:|---:|
| PULSAR `n16x`, on-chip memory (measured on AWS F2) | 1 | 4.916 (p50 = max) | 203.4 |
| A10G fp32 | 1 | 6.355 | 157.4 |
| A10G fp32, another process loading the GPU | 1 | 5.982 | 167.2 |
| A10G fp32 | 4 / 16 / 64 | 6.618 / 6.870 / 6.897 | 604 / 2,329 / 9,280 in total |

At batch 1 PULSAR is 1.29 times faster per token (1.22 times against the loaded GPU, which ran
faster; the GPU clock was not recorded). In batch mode the GPU's total throughput is 3.0, 11.4
and 45.6 times higher; PULSAR runs one sequence. On stories15M the ratio at batch 1 was 2.60:
the larger model narrows it. Limits of the comparison: the GPU runs the float model from a
Python loop without CUDA graphs or torch.compile, the card runs the AF4 image (1.047 times the
float perplexity, the study above); the GPU ran to the model's context of 1,024, the card to 256 (p50 on
the first 255 positions: 6.337 ms); **int8 on the GPU is not measured** (the mode had not
finished when the instance was terminated). GPU fp32 logits change with the batch size (0 of
88 batched runs bit-equal to batch 1, tokens equal in 88 of 88); bf16 changes tokens too (0 of
88 sequences equal).

**What this does not show.** One card, one sequence at a time, context 256, a TinyStories
model of 42 M weights; nothing here is a statement about larger models or about silicon. It is
an FPGA prototype.

## Other decisions of this stage

- The DMA packer for ResNet-18 on `n16w` is not built. `n16t` stays the configuration for
  CNNs (ResNet-18 from the on-chip memory, one cycle count); `n16w` is the configuration for
  the language model.
- IAM: `fpga/aws_f2/iam/pulsar-f2-builder.stage23.json` is the policy with `f2.12xlarge`
  added to the allowed types and nothing else changed. **It is not applied**; the owner applies
  it. The f2.12xlarge is $3.96 an hour on demand in us-east-1 (third-party price trackers; to
  be confirmed in the price list), so the $40 of the session are about ten hours.

**Кратко (RU).** Этап 23, шаги 0–1: проверка без RTL. (1) Ёмкость: на карте 960 блоков UltraRAM,
в области CL их 864 (посчитано в Vivado), n16w занимает 546; вся UltraRAM даёт около 26 МиБ на
карту вместо 17, но именно память сейчас держит тайминг (запас 1 пс, 91 % пути — трассировка).
(2) Модели: stories42M в AF4 — 1,047× к float, образ 31,1 МБ, помещается на две карты как они
есть (7 слоёв на карте A, слой и таблица на карте B, запас 0,9 МБ); stories110M — только в AF3 и
впритык; SmolLM2-135M-Instruct отвечает осмысленно в софте (1,555× к float), но не помещается на
две карты ни в каком формате и требует GQA. (3) Связь: прямого пути между картами на F2 нет,
только через хост; у карт разные тактовые генераторы; время передачи нельзя выразить одним
числом тактов — его можно только измерять и ограничивать на практике. Число тактов каждой карты
остаётся одним числом, равным модели. (4) Вторая карта даёт память, а не скорость: stories42M —
1 228 951 такт (симуляция), около 197 токенов/с (оценка). (5) Рекомендация: вариант A —
stories42M на двух картах; instruct-модель в этот этап не берём. Политика IAM с f2.12xlarge
подготовлена и не применена; упаковщик DMA не делаем, n16t остаётся конфигурацией для CNN.

**Решение владельца и шаг 1 нового плана (RU).** Эстафету на двух картах не строим: передача
через хост ломает «одно число тактов от входа до выхода»; вариант остаётся в этом ADR на будущее,
политика IAM с f2.12xlarge не применяется. Шаг 1 — тайминг — сделан: половина из 346 путей с
запасом меньше 0,1 нс была регистром адреса банка памяти, который один вёл восемь разнесённых
колонок UltraRAM; теперь у каждой колонки свои регистры, а размещение и трассировка идут с
ужесточением на 0,12 нс. Числа тактов не изменились (лишняя ступень уместилась в задержку чтения
памяти). Запас +0,125 нс на 250 МГц (было +0,001). Сессия s7 на новом AFI, измерено: 26 520
прогонов токена, все токены равны эталону, все по 471 198 тактов, равно модели; MNIST и selftest
равны модели. Шаг 2 (stories42M целиком на одной карте) — после одобрения.

**Шаг 2a (RU).** stories42M в запланированном виде на одну карту не помещается: образ с плотной
таблицей 28 053 696 байт плюс KV 2 097 152 — это 930 блоков UltraRAM при 864 в области CL. В оценке
шага 1 (23,5 МБ) не было программ (2,76 МБ) и строк параметров (1,84 МБ). Варианты с запасом от
5 %: KV и программы в блочную память (778 блоков, качество AF4 1,047×); KV в блочную память и AF3
в части слоёв (810 блоков при 1,084×, 794 при 1,100×; нужен новый декодер); AF3 везде (802, 1,153×);
инструкция GEMM с повтором и контекст 128 (810). Таблицу в DDR4 без влияния на число тактов вынести
нельзя: она читается целиком в каждом токене. Остановлено до решения владельца.

**Шаг 2b (RU), сделан.** stories42M целиком на одной карте, конфигурация `n16x`: 28 МиБ памяти на
кристалле (25 банков UltraRAM и 3 банка блочной памяти, 802 блока UltraRAM из 864), память ключей и
значений в блочной памяти. Числа тактов не изменились. Симуляция: вся прошивка в Verilator равна
потактовой модели на обеих моделях. Vivado: запас +0,128 нс на основном тактовом сигнале 250 МГц
(цель +0,05 выполнена), худший во всей сборке — тактовый сигнал контроллера DDR4, +0,041 нс: ниже
цели на 0,009 нс, но положительный; частоту не понижали. Сессия s8, измерено на AWS F2: 26 520
прогонов токена, 0 неверных, одно число тактов 1 228 951, равно модели; 203,4 токена в секунду.
Через DDR4 — 3 094 разных числа тактов. Контроль на той же прошивке: stories15M 471 198 тактов,
selftest и MNIST равны модели. Сравнение с A10G (сессия g2, измерено на GPU): при пакете 1 PULSAR
быстрее в 1,29 раза (203,4 против 157,4 токена в секунду); в пакетном режиме GPU суммарно выше в
3,0–45,6 раза. int8 на GPU не измерен. Чеки: 8 из 8 проверены.
