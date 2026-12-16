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

- xcvu47p has 960 UltraRAM blocks (270.0 Mb, AMD product table); the Small Shell leaves 88 %
  (AWS F2 user guide), 844 blocks if that share is applied flat. **The sites of the CL region
  were not counted in Vivado** (that needs the build instance; one run of a few minutes).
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

## Other decisions of this stage

- The DMA packer for ResNet-18 on `n16w` is not built. `n16t` stays the configuration for
  CNNs (ResNet-18 from the on-chip memory, one cycle count); `n16w` is the configuration for
  the language model.
- IAM: `fpga/aws_f2/iam/pulsar-f2-builder.stage23.json` is the policy with `f2.12xlarge`
  added to the allowed types and nothing else changed. **It is not applied**; the owner applies
  it. The f2.12xlarge is $3.96 an hour on demand in us-east-1 (third-party price trackers; to
  be confirmed in the price list), so the $40 of the session are about ten hours.

**Кратко (RU).** Этап 23, шаги 0–1: проверка без RTL. (1) Ёмкость: на карте 960 блоков UltraRAM,
оболочка оставляет около 844 (оценка), n16w занимает 546; вся UltraRAM даёт около 26 МиБ на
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
