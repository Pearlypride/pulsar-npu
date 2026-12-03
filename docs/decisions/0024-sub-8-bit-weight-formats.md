# ADR-0024: Weight formats below 8 bits — packed tiles, a fixed-latency decoder in front of the array, per-layer choice in the compiler

- Status: Accepted
- Date: 2026-12-02
- Stage: 9

## Context

The product goal is a model that lives entirely in on-chip SRAM, with a latency known
to the cycle. Until stage 9 every weight was INT8: one byte per weight in DRAM and in the
weight scratchpad (WBUF). The weights are the largest part of a model (ResNet-18: 11.7 M
weights against 2.5 M activations at the widest layer), so the bytes per weight decide how
much of a model fits.

Constraints taken from the task and from earlier decisions:
- activations stay INT8 (this stage changes the weights only);
- no data-dependent timing anywhere (ADR-0011): the new logic must have a fixed latency
  that the cycle model and the latency bound include;
- the format is chosen per layer from the program, without rebuilding the RTL;
- the INT8 design that is in the timing-closed F2 image (ADR-0021) must not change: same
  cycles, same build;
- the new blocks sit in their own modules and folders, so they can later be kept out of
  the open core if the owner decides so.

## Decisions

1. **Weights are stored packed; the processing elements still multiply INT8 by INT8.**
   A decoder between WBUF and the array turns the stored codes back into INT8 weights.
   The array, the PE, the accumulators and the post-processing are untouched. The saving
   is in memory (DRAM, WBUF, later SRAM) and in the DMA time that loads the weights; the
   multipliers do not get smaller. This keeps one array for every format and makes mixed
   networks free.

2. **Formats** (ISA field `w_fmt`, 3 bits, in each GEMM / CONV):

   | `w_fmt` | name | bits per weight | decoded weight |
   |---|---|---|---|
   | 0 | INT8 | 8 | the byte itself |
   | 1 / 2 / 3 | INT4 / INT3 / INT2 | 4 / 3 / 2 | `sign_extend(code) << w_shift` |
   | 4 / 5 / 6 | CB4 / CB3 / CB2 | 4 / 3 / 2 | `table[code]`, 16 INT8 entries |

   - **INT4 is the main format** (the one a future LLM path will use). INT3 and INT2 use
     the same logic.
   - **Group scale = a left shift per tile** (`w_shift`, 3 bits in the instruction). A
     tile is N input channels × N output channels of one kernel tap. The scale per output
     channel was already free: it is the requantization multiplier (ADR-0008). The shift
     adds the missing dimension — tiles with small weights get a finer grid. The compiler
     can share one shift per tile, per block of N output channels or per layer
     (`scale_group`).
   - **Codebooks**: one table of 16 INT8 entries per block of N output channels, stored
     as a fourth row of that block's parameter set in PBUF (`p_addr + 3`), loaded into a
     register before the tile's burst. Entry 0 is always 0, so channel padding decodes
     to zero. The compiler may train one table for several blocks (`cb_group`).
   - **Ternary** {−1, 0, +1} is a compiler option only: the codes are INT2 codes that
     never use −2, with a fixed shift. No hardware of its own, not a main path.

3. **Packing.** A tile is a little-endian bit stream over `ceil(N·b / 8)` WBUF rows; the
   code of weight (beat k, lane c) is at bits `(k·N + c)·b`. For b = 8 this is exactly
   the old layout, so old programs and DRAM images are valid packed programs. A 3-bit
   beat can straddle two rows; the gearbox keeps the previous row.

4. **Decoder `rtl/wdec/`, latency fixed at 2 cycles.**
   - `pulsar_wunpack`: the bit gearbox (WBUF row → N codes), 1 cycle;
   - `pulsar_wcodebook`: sign-extend + shift, or table lookup, 1 cycle; holds the table;
   - `pulsar_wdec`: the two stages with their valid / last pipeline.

   The latency is the same for every format, INT8 tiles included, and for every data
   value. In `pulsar_compute` the only timing change is that a burst "lands" 2 cycles
   later, so the A-sequencer starts 2 cycles later when the burst limits the tile period.
   A codebook tile also spends 2 front cycles (`F_CB0`, `F_CB1`) loading its table.
   Both are constants of the program, known to the compiler.

5. **Build parameter `W_PACK` (default 0).** With `W_PACK = 0` the decoder is not
   instantiated and the design is the INT8 design of stage 8: same RTL behaviour, same
   cycle counts, the F2 image and its timing are not affected. `W_PACK = 1` adds the
   decoder; then every tile, whatever its format, goes through it. A program with packed
   tiles needs `W_PACK = 1` hardware; the golden machine and the compiler refuse it
   otherwise. `W_PACK` needs N ≥ 4 (the table is 128 bits of a parameter row).

6. **Cycle model and latency bound.** `pulsar.perf.cyclesim` mirrors the two changes
   (the 2-cycle landing delay, the two codebook states); `PulsarConfig.w_pack` selects
   them. The DDR latency bound (ADR-0012) is computed by the same model, so it includes
   the decoder with no extra rule. Packed weights also shorten the weight LOADs, which
   the model sees as fewer beats.

7. **Compiler** (`sw/pulsar/wfmt/`):
   - `formats.py` — packing and the bit-exact decoder model;
   - `quant.py` — quantizers. Integer formats: per-channel clipping search, then the
     shift per group, then a least-squares refit of the channel scales. Codebooks:
     weighted 1-D k-means on channel-normalized weights with deterministic quantile
     initialization (the seed only picks the subsample of very large groups);
   - `select.py` — per-layer choice. Each layer is quantized alone in each candidate
     format and the network runs on a calibration set; the loss is the distortion of the
     network output against the INT8 network. The candidates of all layers give one
     sequence of moves sorted by loss per byte saved; a prefix of it is cut by the weight
     memory budget and / or the allowed loss of the task metric, and the loss of the
     chosen mixed configuration is measured, not summed from the per-layer numbers.
   - `select.bias_correct` — empirical bias correction: the bias of every packed layer
     is moved so that the per-channel mean on the calibration set equals the INT8
     network's. Biases only; the weights and the timing do not change. Two variants:
     *local* (each layer on the INT8 network's activations, the default) and *sequential*
     (each layer on the already corrected quantized network's activations). The
     sequential variant looked best on synthetic images and collapsed ResNet-18 on real
     ones: layer after layer lost variance until the ReLUs died. So the variant is never
     assumed: the benchmarks choose it on a held-out part of the training data, and the
     test set is used only for the final numbers.
   - Output: the per-layer configuration (JSON), the packed weights in the program image
     and a report (format, bits and bytes per layer, measured metric).
   - Deterministic: the same input gives the same configuration; the result does not
     depend on the number of worker processes (tested).

8. **Two 4-bit multiplications in one DSP48E2: evaluated, not built.**
   - The trick packs `a·w1` and `a·w2` into one 27 × 18 multiplication, so the two
     products must share the activation `a`. In this array `a` moves one PE per cycle
     along a row, so two neighbours never see the same `a` in the same cycle; pairing
     them means a different array (two columns per activation stage, a different skew
     and latency) — a second array, not a parameter of this one.
   - The DSP then yields two products packed in one word; the two 32-bit partial-sum
     adders, which today sit in the DSP's post-adder, move to LUTs: about 64 LUTs per
     pair (estimate), 32 k LUTs at N = 32.
   - After the decoder the weights are INT8 again (shift, codebook), so a 4-bit
     multiplier would serve only unshifted INT4 and none of the other formats.
   - On the F2 device (9,024 DSP48E2) the N = 32 array uses 1,024 DSPs, 11 %. DSPs are
     not the limit there.
   - Decision: no. It becomes worth a new ADR only for an INT4-only array on a
     DSP-limited device.

## What was measured

See `benchmarks/results/wfmt.md` (generated by `benchmarks/wfmt_eval.py`): accuracy,
weight bytes and cycles for INT8, INT4, INT3, INT2, the codebooks and the automatic mixed
choice on MNIST and ResNet-18, and the Yosys LUT / FF / DSP estimates with and without
the decoder.

## Consequences

- A model's weights shrink by the bit ratio; the logic grows by the decoder only.
- With `W_PACK = 1`, INT8 tiles pay the 2 cycles too. Networks whose tile period is set
  by the activation rows (M ≥ N + 2) do not slow down at all.
- Codebook tables are per block of N output channels, not per channel: a finer grouping
  needs a wider table store.
- The F2 image of stage 8 has no decoder. A decoder image is a new build (`W_PACK = 1`
  through the CL parameters), not done in this stage.
- Post-training quantization only, and a simple one: rounding to a per-channel grid
  with a clipping search, plus bias correction. It is enough for MNIST and for the
  automatic mixed choice; uniform INT4 on ResNet-18 loses accuracy with it (measured on
  Imagenette, `benchmarks/results/wfmt.md`), and INT3 / INT2 / ternary lose much more.
  The automatic choice exists for exactly this: it keeps the sensitive layers wide.
- **Next step, not in this stage: GPTQ and AdaRound.** (GPTQ was added in stage 10,
  ADR-0025.) Both choose the rounding of each weight from calibration activations instead of rounding to nearest (GPTQ: column by
  column with the inverse Hessian of the layer input; AdaRound: a learned rounding per
  layer). They are the standard way to make 4-bit weights usable without retraining and
  GPTQ is what a 4-bit LLM path needs anyway. They only change the codes the compiler
  writes: the formats, the decoder and the timing of this ADR stay as they are.
  Quantization-aware training is a further option.

## Alternatives considered

- **Narrower multipliers per format** (true INT4 PEs): saves logic, but needs one array
  per format or a reconfigurable PE, and gives up the group shift and the codebooks.
- **Format in a mode register / separate instruction**: one more instruction per change
  and a state the cycle model must track; the free instruction bits are simpler.
- **Per-channel codebooks**: 16 bytes per channel in a table store N times larger, read
  for every tile; left for when a measurement asks for it.
- **Variable-latency decoder that skips itself for INT8 tiles**: the latency would depend
  on the format of neighbouring tiles; a constant is easier to bound and to verify.
