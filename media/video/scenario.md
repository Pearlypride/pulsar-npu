# Scenario (EN)

[Русская версия](scenario.ru.md) · numbers in `{braces}` are keys of `out/numbers.json`, filled
in by [build.py](build.py) from the evidence files; nothing is typed here. The timing is the
one in `Video.scenes` of build.py; `out/cues.csv` has the exact seconds and frames.

| # | seconds | on screen | data |
|---|---|---|---|
| 1 | 0–3.5 | "A language model on my AI chip" · "Real hardware: AWS F2 FPGA" · the honesty line "An FPGA prototype, not silicon. The GPU is faster; we sell predictability." | — |
| 2 | 3.5–6.7 | Left: a terminal, "Once upon a time" is typed, then the card's text streams in. Right: "cycles per token {sram_cycles}", "{sram_ms} ms for every word", the token number, "the same number N times in a row", a strip of each token's cycles minus the run's median (a flat line). Label **real speed**: the whole answer takes the recorded time (about {real_tokens_per_s} token runs per second on the host). | `docs/evidence/s5/demo_sram.json`, prompt 0: host time `t_ns`, `piece`, `cycles` of every token run; terminal header and summary line from `demo_sram.cast` |
| 3 | 6.7–15.7 | The same recording again, every interval × 20. Label **the same recording, slowed down 20×**. The counter does not change once. | same |
| 4 | 15.7–24.7 | "The same prompt through the DDR4": the same text, the counter jumps ({ddr_min} … {ddr_max}, {ddr_distinct} distinct values in {ddr_runs} token runs), the strip is jagged on the same scale ({strip_cycles}); "the same text: {ddr_same_tokens} of {ddr_total_tokens} tokens equal". Label **slowed down 20×**. | `docs/evidence/s5/demo_ddr.json`, `demo_ddr.cast` |
| 5 | 24.7–32.2 | "Predictability: PULSAR against a GPU". Two histograms of the time per token on one ms axis: PULSAR on-chip memory ({s4_sram_tokens} tokens, {s4_sram_distinct} value) and the GPU {gpu}, bf16, batch 1 with another process loading it ({gpu_hist_tokens} steps, {gpu_hist_min} to {gpu_hist_max} ms). Then: "GPU bf16 batched with other requests: the answer changed in {gpu_batched_changed} of {gpu_batched_runs} runs." "PULSAR: {s4_changed} of {s4_passes}." "The GPU is faster per token. We compare predictability." | `benchmarks/results/f2_hw/s4/*_llm*.json.gz`, `benchmarks/results/gpu_hw/g1/bf16.json.gz`, `env.json.gz` |
| 6 | 32.2–39.2 | "Every answer can be checked again": the recorded terminal of `pulsar verify` on the receipt of scene 2 (sped up, the factor on screen) → **OK**, {verify_runs} tokens checked; then the same command against the model image with one weight byte changed → **REJECTED** (real speed). | `docs/evidence/receipts/s5-prompt0.json`, `s5-verify-ok.cast`, `s5-verify-rejected.cast`, `verify-s5-0.json`, `s5-tamper.txt` |
| 7 | 39.2–44.2 | "PULSAR — an open AI accelerator whose time is known to the cycle." github.com/Pearlypride/pulsar-npu · the honesty line again | — |

## About the wording

- The GPU line names the cause measured in session g1: the answer changes when bf16 runs in a
  **batch with other requests** (batch 4, 16, 64). At batch 1 the GPU repeated itself bit for
  bit in every mode, also under load; the load changed the time, not the numbers. The
  histogram on the right shows that time.
- "ms for every word": a word here is a token (a piece of a word); 6.966 ms is the time of the
  card for one token, cycles / 250 MHz. The host loop around it (PCIe, Python) adds about
  0.05 ms (the median host interval of prompt 0 in s5 is 7.013 ms), which is why the recorded real-time stream runs at slightly less than 1000 / 6.966
  tokens per second.

## Sound points

No music. `out/cues.csv`: scene changes, the first token, every token shown in the slowed
scenes (on-chip: an even tick; DDR4: the same tick at the recorded uneven times), OK and
REJECTED, the end.
