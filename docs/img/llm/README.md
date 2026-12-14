# Pictures for the deck: a language model on PULSAR (stage 20)

PNG at 2×, dark. Rebuilt with `make video-shots` (the two Lab blocks need `make lab` running).
The numbers on them are read from the evidence files, as in the video
([media/video](../../../media/video/README.md)). · Картинки для презентации, PNG 2×, тёмная
тема; пересобираются `make video-shots`; числа — из файлов доказательств, как в ролике.

| file | what | source |
|---|---|---|
| `lab_f2llm.{ru,en}.png` | Lab block "LLM on the F2" | Lab `#f2llm`, `benchmarks/results/f2_llm.json` (s4) |
| `lab_gpuvs.{ru,en}.png` | Lab block "PULSAR against the GPU" | Lab `#gpuvs`, `benchmarks/results/gpu_vs_pulsar.json` (s4, g1) |
| `f2_llm_table.png` | the table of `benchmarks/results/f2_llm.md` | s4 |
| `terminal_counter.{ru,en}.png` | terminal with the card's text and the cycle counter, on-chip memory | `docs/evidence/s5/demo_sram.json`, `.cast` |
| `terminal_ddr4.{ru,en}.png` | the same prompt through the DDR4, the counter jumps | `docs/evidence/s5/demo_ddr.json`, `.cast` |
| `pulsar_vs_gpu.{ru,en}.png` | the two histograms and the line on changed answers | s4, g1 |
| `verify_ok_rejected.{ru,en}.png` | `pulsar verify`: OK, then REJECTED after one weight byte changed | `docs/evidence/receipts/s5-*` |
