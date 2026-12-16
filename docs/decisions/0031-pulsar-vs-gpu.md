# ADR-0031: PULSAR against a GPU — one answer under any load, the spread of token time, a receipt for an answer (stage 19)

- Status: Accepted; carried out (GPU session g1 2026-12-14, results below)
- Date: 2026-12-14
- Stage: 19

## Context

Stage 18 ran `stories15M` whole on the chip of AWS F2 (session s4, AFI
`agfi-05420aa03c5406733`): 26,520 token runs from the on-chip memory, every token equal to
the integer reference, 1,741,573 cycles each, the cycle model's number (ADR-0030,
`benchmarks/results/f2_llm.md`). The owner's task for stage 19: run the same model on an
ordinary GPU, put both through the same tests and compare honestly. What is compared is
**predictability** (is the answer the same whatever else runs, is the time of a token the
same), **not speed**: the GPU is faster per token, and every document of this stage says so.

## Decision 1: the GPU stand

- AWS `g6.xlarge` (NVIDIA L4, 4 vCPU), fallback `g5.xlarge` (A10G), us-east-1, **on demand**:
  the spot quota for G instances is 0, the on-demand quota is 4 vCPU (read 2026-12-14).
  Price $0.8048 per hour for `g6.xlarge` (AWS Pricing API, 2026-12-14). Limit $10 for all GPU
  work of the stage, power-off 90 minutes after boot (the instance terminates itself, as the
  F2 instances do), terminated after the run.
- Image: AWS Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.7 (Ubuntu 22.04), owner
  `amazon`.
- **Blocker found at the start:** the project's IAM policy allows `RunInstances` for
  r6i / c7a / c7i / m7a / f2 types only; `g6.xlarge` and `g5.xlarge` get
  `UnauthorizedOperation` (dry run, 2026-12-14). The change (policy v6: the two types added to
  `LaunchOnlyTaggedAllowedTypes`) is prepared in `fpga/aws_f2/iam/pulsar-f2-builder.json`;
  the owner applies it. **Applied by the owner** (v6); dry runs of both types then passed.
- **What ran (session g1, 2026-12-14):** `g6.xlarge` got InsufficientInstanceCapacity in all
  five zones, so the fallback `g5.xlarge` (NVIDIA A10G, 24 GB) on demand at $1.006 per hour:
  47 minutes, $0.79 ($0.80 with disk and IPv4). torch 2.7.0+cu128, bitsandbytes 0.51.0
  (installed without work, so int8 ran). Evidence: `docs/evidence/README.md`, section 1.1.

## Decision 2: the same model on the GPU

- The same checkpoint `stories15M.bin` (llama2.c, MIT) and the same tokenizer file as
  stage 18; their SHA-256 are recorded in every raw file.
- A plain PyTorch Llama decoder with a KV cache (`sw/pulsar/gpu/llama.py`), checked on CPU
  against the project's numpy float model (`pulsar.llm.model.forward`): same greedy tokens,
  logits within float rounding.
- Modes: **fp32** (TF32 off, PyTorch's default for matrix products), **bf16** (weights and
  activations), and **INT8** weights through `bitsandbytes` (`Linear8bitLt`) if it installs
  on the image without work; if not, that is written down and the mode is dropped.
- No CUDA graphs, no `torch.compile`, no serving framework: the loop a researcher would
  write. A production server (vLLM, TensorRT-LLM) launches fewer kernels and would be faster
  still; its numerics under batching are a separate question this stage does not measure.

## Decision 3: the test "one answer under any load"

- The 8 prompts of session s4, greedy decoding to the full context (256 positions).
- Step-synchronous batching: every row of a batch is its own sequence from position 0; at
  each step every row takes its next prompt token or its last generated token. This is how
  PULSAR runs a token, and it needs no padding.
- For every mode: each of the 8 prompts at batch 1 (several repeats), and inside batches of
  4, 16 and 64 at a random row with random neighbours (openings of TinyStories validation
  stories), several repeats with new neighbours. Then batch 1 and batch 16 again while a
  second process keeps the same GPU busy with matrix products.
- Recorded for the tracked row at every step: the token, the SHA-256 of its logit row (the
  bytes as computed: fp32 or bf16), the largest absolute difference from the batch-1
  reference run of the same mode. Every run is stored raw.
- **What counts as a match:** *tokens* — the whole token sequence equal to the batch-1 run;
  *bits* — the SHA-256 of the logits equal at every step. The first step that differs is
  reported. Tokens equal with logits different is reported as exactly that. If a mode is
  bit-exact under everything tried, that is reported too.
- **PULSAR:** the card returns the arg-max token, not the logits. Tokens: measured in s4
  (13 passes over the 8 prompts, different orders, after DDR4 runs: all equal the reference).
  Logits: the integer products the arg-max compares, computed by the golden machine running
  the same image (equal to the RTL in simulation, stage 18) — labelled *simulation*. PULSAR
  has no batching; "load" on the card means other runs before and between, and the DDR4
  memory path on the same bitstream. Concurrent load from another tenant on the same card is
  not measured.
- GPU and PULSAR tokens are **not** compared with each other: float and the integer model
  are different numerics (stage 18: the integer model leaves the float text after 6 to 15
  tokens). Each system is compared with itself.

## Decision 4: the spread of token time

- GPU: the time of every decode step with `torch.cuda.Event` (GPU time from the start of the
  step's first kernel to the end of its last, launch gaps included), at batch 1 and under
  load; p50, p99, p99.9, max. All rows of a step share its time.
- PULSAR: the s4 cycle counts divided by 250 MHz (the nominal clock; measured 249.998 MHz).
  On-chip: p50 = p99 = max. DDR4 next to it.
- One figure: the histograms side by side on one millisecond axis, labelled "measured on
  AWS F2 (VU47P)" and "measured on GPU <model>".

## Decision 5: a receipt for an answer

- `pulsar receipt` writes a JSON: SHA-256 of the model image, input tokens, output tokens,
  SHA-256 of the logits (a hash over the per-step hashes, which are kept too), cycles per
  token, the AFI id, the compiler version and commit.
- `pulsar verify <receipt> --bundle <dir>` checks it in software, no FPGA: the image's hash;
  the golden machine runs the image's own programs and must give the same output tokens and
  logit hashes; the cycle model on the image must give the receipt's cycles. It reports
  match / no match and the first place that differs. Full check of 255 tokens ≈ 10 minutes
  on one core (measured locally: 2.35 s per token); `--tokens K` checks a prefix and says so.
- The cycle check: on the on-chip memory the cycle model is token- and position-independent
  (stage 18), so `verify` runs it at the first and the last position checked and requires
  both and every cycle count of the receipt to be that number. Through the DDR4 the cycles of
  a run are not one number; there `verify` says the cycles were not checked.
- **What a receipt proves:** that the claimed answer is what this exact image computes, and
  that the claimed time is the cycle model's for this image. **What it does not prove:** that
  a particular card produced it — nothing on the card signs anything (no key, no
  attestation). That is a later hardware step.
- Receipts for the 8 prompts of s4 go to `docs/evidence/receipts/`.

## Decision 6: the tokenizer licence

**Findings (read 2026-12-14 from the primary sources).**

- `tokenizer.model` of karpathy/llama2.c (the file stage 18 used) has SHA-256 `9e556afd…d347`.
  That is the hash of `tokenizer.model` of the Llama 2 7B weights (the Meta repository on
  Hugging Face hides it from readers without access; the public copy NousResearch/Llama-2-7b-hf
  shows the same hash). The llama2.c README calls it "the default Llama 2 tokenizer". The MIT
  licence of llama2.c covers Karpathy's code, not Meta's file.
- So the vocabulary is **Llama Materials** under the LLAMA 2 Community License (meta-llama/llama,
  `LICENSE`). Section 1.a grants use, reproduction, distribution and derivative works;
  1.b.i asks for a copy of the agreement with any distribution; 1.b.iii asks for a "Notice"
  text file with a fixed attribution line; 1.b.iv binds the use to Meta's Acceptable Use
  Policy; 1.b.v forbids using the materials or their output to improve another large
  language model; section 2 needs a separate licence above 700 million monthly users.
- What this repository distributes: the 32,000 pieces as `vocab` in
  `benchmarks/results/llm_f2_bundle/stories15M/bundle.json` (for turning ids into text). Not
  the `.model` file itself. The stories15M weights are MIT (karpathy/tinyllamas); TinyStories
  is CDLA-Sharing-1.0.

**Decision.** Redistribution with a notice is allowed: `NOTICE` in the root (with the
required attribution line) and `third_party/llama2/LICENSE` (a verbatim copy of the
agreement). Nothing is retrained.

**Kept as options, not done** (only if the Llama terms ever become a problem — for example a
customer who cannot accept 1.b.v or the Acceptable Use Policy):

| Option | Work (estimate) | Cost (estimate) | Effect |
|---|---|---|---|
| A. Own sentencepiece tokenizer (e.g. 4096 pieces, as llama2.c `train_vocab`) on TinyStories + retrain a 15M model with llama2.c `train.py` | 2–3 days of work; training a 15M model is hours on one GPU | a few tens of $ of a g6.xlarge (estimate, not priced) | no Meta material at all; a smaller vocabulary also shrinks the embedding table (32000 × 288 → 4096 × 288) and the arg-max |
| B. Keep the model, drop the text: ship token ids only, the vocabulary downloaded by the user from llama2.c | 0.5 day | 0 | the repository holds no Llama Materials, but the Lab can no longer show text without a download |
| C. Llama 3 or another tokenizer | — | — | not better: same kind of licence |

## Results (measured on GPU NVIDIA A10G, session g1; PULSAR measured on AWS F2, session s4)

Report: `benchmarks/results/gpu_vs_pulsar.md` (generated from the raw files in
`benchmarks/results/gpu_hw/g1/`). Per mode 128 runs of 255 steps: 24 at batch 1, 24 each at
batch 4, 16 and 64, 16 each at batch 1 and 16 under a background load.

| | runs | tokens = batch 1 | logits = batch 1 (bit for bit) | first other logits | earliest other token |
|---|---:|---:|---:|---:|---:|
| GPU fp32, batch 1 repeated (with and without load) | 32 | 32 | **32** | — | — |
| GPU fp32, batch 4 / 16 / 64 (also under load) | 88 | 88 | **0** | step 0 | — |
| GPU bf16, batch 1 repeated | 32 | 32 | **32** | — | — |
| GPU bf16, batch 4 / 16 / 64 | 88 | 22 | **0** | step 0 | position 16 |
| GPU int8 (bitsandbytes), batch 1 repeated | 32 | 32 | **32** | — | — |
| GPU int8, batch 4 / 16 / 64 | 88 | 0 | **0** | step 1 | position 14 |
| PULSAR n16t, on-chip memory | 8 prompts × 13 passes | all | golden machine (simulation) | — | — |

- **The GPU is deterministic at batch 1** in all three modes: every repeat, also while another
  process loaded the GPU, gave the same logits bit for bit. This is written as found.
- **The batch changes the answer.** At batch 4, 16 or 64 the logits of a prompt are never the
  same as at batch 1 (from the first step for fp32 and bf16). In fp32 the differences are
  ≤ 3.6·10⁻⁵ and no token changed; in bf16 they reach 0.31 while the tokens still agree, and
  66 of 88 texts change; in int8 every text changes.
- **What it depends on:** fp32 and bf16 — only the batch size: within one batch size every
  run of a prompt gave the same logits, whatever the neighbours, the row and the load (4 batch
  sizes, 4 different results per prompt). int8 (`Linear8bitLt`, outlier threshold 6.0) —
  also the neighbours: two runs of the same prompt at the same batch size never agreed.
- **The background load changed the time, not the numbers** (checked at batch 1 and 16;
  for int8 at batch 1, where the neighbours do not interfere).
- **Time per token**, all steps (steady = without step 0 and the group's first run):

| | p50, ms | p99, ms | p99.9, ms | max, ms |
|---|---:|---:|---:|---:|
| PULSAR, on-chip memory (20,400 tokens) | 6.966 | 6.966 | 6.966 | 6.966 |
| PULSAR, DDR4 (20,400 tokens) | 7.403 | 7.408 | 7.410 | 7.416 |
| GPU fp32, batch 1 (4,080) | 4.903 | 5.080 | 5.515 | 6.070 |
| GPU fp32, batch 1 under load (4,080) | 5.554 | 5.992 | 7.852 | 8.223 |
| GPU fp32, batch 16 under load (4,080) | 5.706 | 6.236 | 40.640 | 40.731 (steady 8.136) |
| GPU int8, batch 1 (4,080) | 20.653 | 22.679 | 23.219 | 25.394 |
| GPU int8, batch 1 under load (4,080) | 140.987 | 162.493 | 166.408 | 167.295 |

- **Speed, said plainly:** the A10G in fp32 at batch 1 is faster per token than PULSAR
  (4.903 against 6.966 ms p50, 1.42×) from a plain Python loop, and it serves 64 sequences in
  about the same step time. PULSAR's advantage measured here is that its time has no spread
  at all and its answer has no dependence on anything but the input.
- **Stage 22 (ADR-0032), the same GPU data against a later PULSAR session (s6b):** on stories15M
  at batch 1 PULSAR takes 1.885 ms per token, 2.60× faster than the A10G's 4.903 ms; in batch
  mode the GPU's total throughput is higher (12,703 tokens per second at batch 64, 23.9× PULSAR).
  The numbers of this ADR are session s4 and stay as they were;
  [gpu_vs_pulsar_s6b.md](../../benchmarks/results/gpu_vs_pulsar_s6b.md).
- Not explained, written as measured: at batch 16 under load the first step of every run took
  38–43 ms; and under load 1,003 of 4,080 fp32 batch-1 steps were faster than any step without
  load (down to 3.145 ms; the GPU clock was not recorded — a higher clock while busy is a
  hypothesis). The first run of each mode includes initialisation (fp32: 3,064 ms first step)
  and is left out of the tables, as the reference.
- **Limits:** one GPU model (A10G, not the planned L4), one driver, PyTorch eager without CUDA
  graphs; a serving stack may batch differently. Fixed-batch-size serving would make fp32 /
  bf16 repeatable on this GPU; it would not make them equal to batch 1.

## Consequences

- A GPU section in the Lab (RU / EN), `benchmarks/results/gpu_vs_pulsar.md`, the GPU session in
  `docs/evidence` (instance metadata, hashes of the raw files made on the instance,
  CloudTrail).
- Risks: a different GPU or driver can change which modes are bit-exact; the result holds for
  the stand measured. L4 timing under a background process depends on the GPU's time slicing.

**Кратко (RU).** Этап 19 сравнивает предсказуемость, а не скорость: GPU быстрее на токен,
и это написано везде. Стенд — g6.xlarge (L4) по требованию (спот-квота G = 0), лимит $10,
автостоп 90 минут. Блокер: IAM-политика не разрешает g6/g5; правка (v6) подготовлена,
применяет владелец. На GPU та же stories15M в PyTorch, режимы fp32, bf16 и INT8, если
ставится без доработок. Каждый из 8 промптов s4 идёт в батчах 1, 4, 16, 64 со случайными
соседями и под фоновой нагрузкой; сравниваем токены и SHA-256 логитов на каждом шаге с
прогоном батча 1. У PULSAR карта отдаёт только токен; логиты — из золотой машины (симуляция).
Время токена: GPU — CUDA events, p50/p99/p99.9/max; PULSAR — такты s4.
**Итог (сессия g1, A10G вместо L4 — у g6 не было мощностей):** при батче 1 GPU детерминирован
во всех трёх режимах, и под фоновой нагрузкой тоже — пишем как есть. При батче 4/16/64 логиты
всегда другие, чем при батче 1: в fp32 токены не меняются, в bf16 меняются 66 из 88 текстов, в
int8 — все. В fp32/bf16 ответ зависит от размера батча, в int8 — ещё и от соседей; фоновая
нагрузка меняет только время. GPU быстрее: 4,90 мс на токен против 6,97 мс у PULSAR, но его
p99.9 под нагрузкой до 40 мс (fp32) и 166 мс (int8), а у PULSAR p50 = max = 6,966 мс. Чек к ответу
доказывает, что ответ и такты — это то, что считает данный образ; что его выдала конкретная
карта, чек не доказывает (на карте нет подписи). Словарь токенизатора — материал Llama 2: распространять
можно с копией соглашения и NOTICE (добавлены); варианты без Llama описаны, не сделаны.
