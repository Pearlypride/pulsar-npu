# ADR-0030: A small language model whole on the chip of AWS F2 — the plan of stage 18

- Status: Accepted (a plan; every number below is an estimate or a public figure unless it
  says "measured"). Amended as the steps finish.
- Date: 2026-12-14
- Stage: 18

## Context

Stages 11 and 12 took a language model through the weight path in software (ADR-0026 and
its amendments): an integer reference, AF4 weights, SmolLM2-135M at 1.22 × the float
perplexity. Stages 14 and 15 showed on a card that a program whose memory is on the chip
takes one number of cycles, the model's (ADR-0028, ADR-0029). The owner's task for stage 18:
a small language model whole on the chip of one F2 FPGA, generating text token by token,
every token bit-exact with the reference, the cycles of every token equal to the model.

No transformer hardware exists. ADR-0026 lists what is missing.

## What the card really has (a correction)

- The task assumes "one FPGA holds about 69 M weights at 4 bits". That is the stage-11
  estimate (`benchmarks/llm_capacity.py`): every block RAM and UltraRAM of the device
  counted as weight memory.
- What is built and measured is **16 MiB**: 512 UltraRAM in 16 banks (ADR-0029), and it
  met 250 MHz with **+0.002 ns** of slack.
- The VU47P has **960** UltraRAM blocks and 2,016 RAMB36 (AMD DS890, Table 15; public
  figure). ADR-0028 and ADR-0029 say 1,280: that is wrong and is corrected here. 960 blocks
  are 30 banks of 1 MiB at most.
- So the size of the model is set by the memory that exists, not by the 69 M estimate.

## Decision 1: the model is `stories15M` (llama2.c)

| candidate | weights | licence (as declared at the source) | memory at AF4, G = 1 (estimate) | fits 16 MiB |
|---|---:|---|---:|---|
| **karpathy/tinyllamas `stories15M`** | 15,191,712 | MIT (HF card and llama2.c `LICENSE`) | about 10.5 MiB | yes |
| karpathy/tinyllamas `stories42M` | 41,689,600 | MIT | about 28 MiB | no |
| roneneldan/TinyStories-33M (GPT-Neo) | 68,514,048 | no licence field in the metadata | about 43 MiB | no |
| SmolLM2-135M | 134,515,008 | Apache-2.0 | about 80 MiB | no |

- `stories15M`: 6 blocks, width 288, 6 heads of 48, gated SiLU MLP of 768, RMSNorm, rotary
  positions, vocabulary 32,000, output table tied to the embedding, context 256. It is the
  Llama family, the architecture the integer reference of stage 11 already covers.
- The owner's guide was 30 – 60 M weights. The only clean model in that range,
  `stories42M`, needs about 28 MiB with its program and KV cache: 28 of the 30 possible
  banks, on a build that has no timing slack at 16. That is a memory project of its own
  (below, "After this stage"). The code of this stage takes the model's shape as a
  parameter, so the larger model is a rebuild, not a rewrite.
- Memory of `stories15M` (estimate until step 4 compiles it): weights 15.19 M × 4.5 bit =
  8.2 MiB (4 + one side byte per 16 inputs); program about 1 MiB (one GEMM instruction per
  tile); KV cache 6 blocks × 256 positions × 2 × 288 bytes = 0.84 MiB, kept in a memory of
  the transformer unit, not in the 16 MiB; tables and parameters below 0.2 MiB.
- Licence notes, not resolved here: the tokenizer file of llama2.c is the 32,000-token
  vocabulary of Llama 2 (Meta's licence for that file was not read); the training data is
  TinyStories (CDLA-Sharing-1.0). The chip sees token numbers only; the tokenizer runs on
  the host.

## Decision 2: what runs where

- **On the existing array, unchanged**: the seven linear layers of a block and the output
  table, one activation row per layer (M = 1), AF4 weights through decoder v2, compiled by
  the existing backend.
- **A new transformer unit** next to the compute engine, driven by new instructions of the
  compute queue. Every operation has a fixed number of cycles that depends on the model's
  shape only, never on the data:
  - embedding: a `LOAD` whose address is a base plus the token register times a stride
    (the only new thing in the DMA); the same for the rotary table row of the position;
  - residual stream: INT16 with a static exponent per dimension, in a memory of the unit;
    saturating add of a requantized accumulator row;
  - RMSNorm as the integer reference defines it (block normalization, integer square
    root and one division, both a fixed number of iterations, a multiply per element);
  - rotary positions on q and k; k and v of the token go to the KV memory at the position;
  - attention: for every head the scores against **all 256 positions** of the KV memory
    (positions after the current one are masked, not skipped), softmax, the mix with V;
  - gated MLP: SiLU table, element product, requantization;
  - arg-max over the output table's accumulators: the next token, in a register.
- **The context is fixed at 256 and always walked in full.** The time of a token then
  does not depend on its position: one number for every token of a run. The cost is small
  (estimate: below 5 % of a token), because the attention products are small next to the
  weight tiles.
- **One program run per token.** The host writes the token and the position, starts the
  program, reads the next token and the cycle counter. The KV memory keeps its content
  between runs. Greedy decoding (arg-max) on the chip, so the text is a function of the
  prompt alone and can be compared token by token.

Estimate of the token time (not a measurement): the linear layers of stage 11 cost about
0.08 cycles per weight with one activation row; 15.19 M weights give about 1.2 M cycles,
about 200 tokens per second at 250 MHz, before the transformer unit's own cycles.

## Decision 3: the order of work and what stops it

| step | done when | stops the stage if |
|---|---|---|
| 1. model, memory | this ADR; memory table from the compiled image in step 4 | — |
| 2. integer reference in software | perplexity against float on TinyStories validation text, sample stories; the reference is written operation by operation as the hardware will compute | the loss at AF4 makes the text unusable |
| 3. RTL of the transformer unit | every operation equal to the reference bit for bit and to its cycle formula in simulation; a small random model end to end | — |
| 4. compiler | `stories15M` token by token: golden machine = reference; cycle model = RTL on a short run | the image does not fit 16 MiB |
| 5. AFI | timing met; if not at 250 MHz, a lower clock, said so | the unit cannot be placed next to 16 banks |
| 6. F2 session | every token equal to the reference; cycles per token equal to the model; the same through the DDR4 | — |
| 7, 8. Lab, evidence | section "LLM on F2" from the session's raw files; session s4 in `docs/evidence` | — |

Steps 3 to 5 are most of the work: the unit is new RTL of about the size of the compute
engine, with its bit-exact model, its cycle model and its tests, and the build starts
from a CL with no timing margin.

## Alternatives

- **`stories42M` now**: 28 banks of 30, see above.
- **Attention products on the array** (K as activation rows, q as a weight tile): no new
  multipliers, but the probabilities are unsigned and V would have to be stored
  transposed; a 16-lane dot product in the unit is smaller than the plumbing.
- **KV cache in the 16 MiB memory through `STORE` / `LOAD`**: possible (the memory is
  deterministic), but every token would move the whole cache through the DMA.
- **Context that grows with the position** (walk only the filled part): fewer cycles for
  early tokens, a different number for every position; the fixed walk gives one number.
- **Sampling with a temperature**: needs a random source; greedy decoding keeps the output
  comparable bit for bit.

## Risks

- Timing: +0.002 ns before anything is added. The owner's rule applies: lower the clock
  and say so (a second clock domain on this shell), do not cut the mode.
- Quality: stage 12 measured AF4 on 135 M weights; smaller models lose more. Measured in
  step 2 before any RTL.
- The DDR4 comparison needs the same program with the memory behind the DDR4; the KV memory
  stays in the unit in both cases.
- The tokenizer licence (above).

## After this stage

- `stories42M`: more banks (28 of 30) with block RAM for the rest, or the second FPGA of an
  f2.12xlarge (the quota request is open).

## Amendment, 2026-12-14: step 2 measured in software

`benchmarks/llm_f2.py` (`make bench-llm-f2`), the integer reference of stage 11 on
`stories15M`; nothing here ran on RTL or on a card. Data: TinyStories validation text,
32 windows of 256 tokens for calibration, 16 for choices,
the last 256 for the final numbers (65,280 tokens scored). Perplexity:

| weights and activations | bits per weight | held-out | test | test against float |
|---|---:|---:|---:|---:|
| float model | 32 | 2.567 | 5.103 | 1.000× |
| W8 | 8.00 | 2.587 | 5.192 | 1.017× |
| W8, all activations INT8 | 8.00 | 2.627 | 5.260 | 1.031× |
| AF4 GPTQ, G = 8 (128 inputs) | 4.06 | 2.846 | 5.884 | 1.153× |
| AF4 GPTQ, G = 1 (16 inputs) | 4.50 | 2.706 | 5.485 | 1.075× |
| AF4 GPTQ, G = 1, all activations INT8 | 4.50 | 2.744 | 5.579 | 1.093× |
| AF4 GPTQ, G = 1, table INT8 | 6.62 | 2.636 | 5.394 | 1.057× |
| AF4 GPTQ, G = 1, all activations wide (weights only) | 4.50 | 2.660 | 5.383 | 1.055× |

- **Chosen for the hardware: AF4, G = 1, every activation INT8, residual INT16.** It costs
  1.093× the float perplexity on the test windows; the MLP inner path at INT16
  (what stage 11 needed on SmolLM2-135M) would give 1.075×. The difference does not
  pay for a 16-bit product, a 65,536-entry SiLU table per block and INT16 rows into the
  array, so the transformer unit has none of them: the SiLU table has 256 entries.
- The float model itself has 5.10 on the last windows of the file and 2.57 on
  the held-out ones; the ratio to float is what the rows compare.
- Greedy text from four prompts, 96 new tokens each: the integer model writes coherent
  stories; it leaves the float model's text after 6 to 15 tokens
  (`benchmarks/results/llm_f2_stories15M.json`, field `texts`).

**Кратко (RU).** План этапа 18. Оценка «69 млн весов на FPGA» из этапа 11 считала всю
память кристалла; реально построено и измерено 16 МиБ (512 блоков UltraRAM из 960, запас по
таймингу +0,002 нс). Поэтому модель выбрана по существующей памяти: `stories15M` из llama2.c
(MIT, 15,2 млн весов, архитектура Llama, словарь 32 000, контекст 256), около 10,5 МиБ в AF4
вместе с программой. `stories42M` из ориентира 30–60 млн требует около 28 МиБ, то есть 28
банков из 30 возможных; это отдельная работа над памятью. Линейные слои идут на существующем
массиве без изменений. Всё остальное (эмбеддинг, остаточный поток INT16, RMSNorm, ротация
позиций, attention с KV-памятью, вентильный MLP, arg-max) делает новый блок с фиксированным
числом тактов на операцию. Контекст всегда проходится целиком (256 позиций с маской),
поэтому время токена не зависит от позиции: одно число на весь прогон. Один запуск
программы на токен, жадное декодирование на кристалле. Шаги 3–5 (RTL блока, компилятор,
AFI) составляют основную часть работы.

## Amendment, 2026-12-14: steps 3 to 6 done, measured on the card

- **Step 3 (RTL).** The transformer unit is one module, `rtl/tfm/pulsar_tfm.sv`, driven by a
  new instruction VEC (eight operations) and by LOADs whose address is indexed by the TOKEN
  and POS registers ([isa.md](../isa.md)). Its KV memory is 65,536 rows of 128 bits of
  UltraRAM with a pipelined read. Every operation has a fixed length
  (`pulsar.perf.tfm.vec_cycles`). In simulation the unit equals the bit-exact model on three
  shapes, and a small random model through `pulsar_top` and through the F2 CL gives the
  reference tokens with all ten counters equal to the cycle model.
- **Step 4 (compiler).** Indexed blocks are aligned to their bursts (the F2 memory path's
  timing depends on the address inside a 64-byte beat group), so the image grew from 9.99 MB
  to 11,403,408 bytes; the cycle model gives the same counters for every token and position.
- **Step 5 (AFI).** Configuration `n16t`: Vivado 2025.2, 3,911 s on an r6i.2xlarge, post-route
  WNS +0.013 ns and WHS +0.010 ns at 250 MHz, 546 UltraRAM blocks in the synthesis report.
  The frequency was not lowered. AFI `agfi-05420aa03c5406733`.
- **Step 6 (card, session s4).** Measured on AWS F2 (VU47P): 26,520 token runs from the
  on-chip memory, every token bit-exact, 1,741,573 cycles each (one number for every
  position), equal to the cycle model in all ten counters; 143.5 tokens/s of card time.
  Through the DDR4: 22,440 runs, all right, 2,586 different cycle counts between 1,849,633 and
  1,853,935. [benchmarks/results/f2_llm.md](../../benchmarks/results/f2_llm.md),
  [docs/llm-f2.md](../llm-f2.md).
- **Deviations from the request, as planned above.** The model has 15.2 M weights, below the
  30–60 M guide, because the memory that exists is 16 MiB. Not done: HDK XSIM for `n16t`,
  sampling, the tokenizer on the card; the licence of the Llama 2 vocabulary file is open.

**Кратко (RU), 2026-12-14.** Шаги 3–6 выполнены. Блок трансформера — один модуль с командой
VEC и LOAD с индексом по токену и позиции; каждая операция фиксированной длины. AFI `n16t`
собран на 250 МГц с запасом +0,013 нс, частота не понижалась. На карте (сессия s4): 26 520
запусков токена из памяти на кристалле, каждый токен бит в бит с эталоном и каждый за
1 741 573 такта, число равно модели тактов; 143,5 токена/с времени карты. Через DDR4 все
22 440 токенов верные, но тактов от 1 849 633 до 1 853 935 (2 586 разных значений). Модель
меньше ориентира 30–60 млн, потому что построенной памяти 16 МиБ; XSIM для `n16t`,
сэмплирование и токенизатор на карте не делались.
