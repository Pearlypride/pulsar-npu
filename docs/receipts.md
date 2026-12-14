# A receipt for an answer (stage 19)

Русский: [receipts.ru.md](receipts.ru.md). Decision: [ADR-0031](decisions/0031-pulsar-vs-gpu.md),
decision 5. Code: `sw/pulsar/receipt.py`, `sw/pulsar/cli.py`. Receipts of session s4:
[evidence/receipts/](evidence/receipts/).

A receipt is a JSON (`"format": "pulsar-receipt-v1"`) that says what the language model
answered and in how many cycles, so that anyone can check it in software, without an FPGA.

| field | what |
|---|---|
| `model.image_sha256`, `image_bytes`, program addresses and lengths | the compiled model image (weights, parameters, both programs) |
| `input_tokens`, `output_tokens` | token ids of the prompt and of the answer |
| `step_logits_sha256` | per token run: SHA-256 of the integer logits — the products ARGMAX compares, vocabulary order, little-endian int64 |
| `logits_sha256` | SHA-256 over the per-step digests, in order |
| `cycles`, `cycles_source` | cycles of every token run, and where they come from (the card's counter, or the cycle model) |
| `hardware` | device, configuration, AFI, memory, nominal clock, session, time of the run |
| `compiler` | package version and the commit of the host software and compiler |
| `logits_source` | the card returns only the arg-max token; the logit hashes come from the golden machine on the same image |

## Commands

```bash
pulsar receipt --bundle benchmarks/results/llm_f2_bundle/stories15M --card RAW.json.gz --prompt 0 --session s4 --out r.json
```

```bash
pulsar verify docs/evidence/receipts/s4-prompt0.json --bundle benchmarks/results/llm_f2_bundle/stories15M --tokens 8
```

`verify` checks, in order: the format; the image hash; the program addresses; the lengths;
the logit chain; then runs the image's own programs on the golden machine (`pulsar.golden`,
bit-exact with the RTL in simulation, stage 18) and requires the same output tokens and the
same logit hash at every step; then runs the cycle model on the image at the first and the
last position checked and requires every cycle count of the receipt to equal it (on-chip
memory; through the DDR4 the cycles are not one number and are not checked). It prints the
first place that differs and exits 1 if anything differs. The last line says `OK` or
`REJECTED`; a model whose own files disagree (image and `bundle.json`) is `REJECTED` too.
Recorded for the video of stage 20 (`make receipts-s5`, cloud worker): the full check of the
s5 receipt, 255 tokens, took 802 s and ended OK; the same receipt against the model with one
weight byte changed (and its manifest rewritten to match) was refused at the image hash in
0.13 s (`docs/evidence/receipts/s5-verify-{ok,rejected}.cast`).

Time (measured on the development laptop): the golden machine ≈ 2.6 s per token, the cycle
model ≈ 30 s per run. A full receipt of 255 tokens ≈ 12 minutes; `--tokens K` checks a
prefix and says so.

## What a receipt proves, and what it does not

- **Proves:** the answer, the logits of every step and the cycles are exactly what this image
  computes. A changed token, a changed cycle count, a changed logit hash or a changed byte of
  the weights is refused (tests: `sw/tests/test_receipt.py`; in the Lab, the receipt button
  can change one of them on purpose).
- **Does not prove:** that a particular card produced it. Nothing on the card signs anything
  (no key, no attestation). That is a later hardware step.

In the Lab: section "PULSAR against a GPU", button "Check the receipt".
