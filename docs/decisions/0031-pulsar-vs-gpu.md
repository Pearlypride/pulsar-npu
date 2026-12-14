# ADR-0031: PULSAR against a GPU — one answer under any load, the spread of token time, a receipt for an answer (stage 19)

- Status: Accepted (a plan; amended with measured numbers as the steps finish)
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
  the owner applies it.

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
- **What a receipt proves:** that the claimed answer is what this exact image computes, and
  that the claimed time is the cycle model's for this image. **What it does not prove:** that
  a particular card produced it — nothing on the card signs anything (no key, no
  attestation). That is a later hardware step.
- Receipts for the 8 prompts of s4 go to `docs/evidence/receipts/`.

## Decision 6: the tokenizer licence

The tokenizer file of llama2.c is Meta's Llama 2 sentencepiece model. Its licence terms are
read from the primary sources; if redistribution with a notice is allowed, a NOTICE is added;
if not, the options (an own tokenizer and retraining) are written down with an estimate and
not done.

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
Время токена: GPU — CUDA events, p50/p99/p99.9/max; PULSAR — такты s4. Чек к ответу
доказывает, что ответ и такты — это то, что считает данный образ; что его выдала конкретная
карта, чек не доказывает (на карте нет подписи).
