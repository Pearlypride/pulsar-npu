# Weight formats below 8 bits

**English** · [Русский](weight-formats.ru.md)

Stage 9, [ADR-0024](decisions/0024-sub-8-bit-weight-formats.md). Weights can be stored
with 4, 3 or 2 bits instead of 8, so more of a model fits in memory. Activations stay
INT8. The latency stays known to the cycle. Measurements:
[benchmarks/results/wfmt.md](../benchmarks/results/wfmt.md).

## What exists

| part | where | what it does |
|---|---|---|
| decoder | `rtl/wdec/` | unpacks the stored codes into INT8 weights in front of the array; fixed latency of 2 cycles |
| format model | `sw/pulsar/wfmt/formats.py` | packing and the bit-exact model of the decoder |
| quantizers | `sw/pulsar/wfmt/quant.py` | INT4 / INT3 / INT2 with a shift per group, codebooks (k-means), ternary |
| format choice | `sw/pulsar/wfmt/select.py` | sensitivity per layer, then a choice under a budget |
| measurements | `benchmarks/wfmt_eval.py`, `benchmarks/wfmt_imagenette.py` | accuracy, weight bytes and cycles for every format; real top-1 of ResNet-18 on Imagenette |

## Formats

| name | bits | decoded weight | notes |
|---|---|---|---|
| INT8 | 8 | the byte | as before |
| INT4 | 4 | `code << shift` | the main format |
| INT3, INT2 | 3, 2 | `code << shift` | the same logic |
| CB4, CB3, CB2 | 4, 3, 2 | `table[code]` | 16 INT8 entries per block of N output channels |
| TERN | 2 | −64, 0 or +64 | a compiler option: INT2 codes without −2; not a main path |
| AF4, AF3 | 4, 3 | `(code − z) · m` | decoder v2 (stage 12, [ADR-0027](decisions/0027-weight-decoder-v2.md)): 4-bit m and z per output channel and group of G tiles |

- **Scale.** Each output channel has its own scale already: the requantization
  multiplier. The shift is the scale of a group of weights. One group is a tile (N input
  × N output channels of one kernel tap), a block of N output channels, or the layer
  (`scale_group`).
- **Codebook.** Entry 0 is always 0. One table can serve several blocks (`cb_group`).

## Hardware

- Build parameter **`W_PACK`** of `pulsar_top`, default 0.
  - `W_PACK = 0`: no decoder. The design, its cycle counts and the F2 image are those of
    stage 8.
  - `W_PACK = 1`: every weight tile goes through the decoder, INT8 tiles included.
- The format is in the instruction: `w_fmt` and `w_shift` of GEMM / CONV
  ([isa.md](isa.md)). No RTL rebuild to change it; layers of one program can differ.
- Timing, the same for every data value:
  - the burst of a tile lands 2 cycles later than without the decoder;
  - a codebook tile spends 2 more cycles loading its table.
- The cycle model (`pulsar.perf.cyclesim`, `PulsarConfig(w_pack=True)`) has both, so the
  predicted cycles and the DDR latency bound include them.

### Decoder v2 (stage 12, ADR-0027)

- Two more build parameters, both default 0: **`W_AFF`** (needs `W_PACK`) adds the affine
  formats, **`W_ZP`** (needs `W_AFF`) their zero point. `PulsarConfig(w_aff=..., w_zp=...)`.
- ISA: `w_fmt = 7`; `w_shift[2]` = 3-bit codes, `w_shift[1:0]` = which of the four bytes of
  the lane word holds this tile's (m, z).
- Every lane (output channel) c of a tile decodes `(code − z[c]) · m[c]` modulo 2⁸: a 5 × 4-bit
  signed product in the stage that does the shift and the table lookup. Latency stays 3
  cycles for every format. Without `W_ZP`, z = 2^(b−1) (a symmetric grid).
- The bytes come from PBUF row `p_addr + 3`, loaded in the same two cycles as a codebook
  table. One PBUF row holds four groups. A group is G consecutive tiles of the K loop
  (G = 8 at N = 16: 128 inputs per output channel), chosen by the compiler per layer;
  memory 8 / (G · N) bits per weight (0.0625 at G = 8, 0.5 at G = 1).
- `W_PACK = 0` is not touched; `W_PACK = 1, W_AFF = 0` is decoder v1 as before.

## Compiler

```python
from pulsar.wfmt.select import apply_formats, uniform_formats, choose_formats
from pulsar.compiler.backend import compile_network
from pulsar.config import PulsarConfig

cfg = PulsarConfig(w_pack=True)
net4 = apply_formats(net, uniform_formats(net, "INT4"), cfg.n)      # every layer INT4

# automatic: xs = calibration inputs (quantized), labels optional
sel, qnet = choose_formats(net, xs, cfg.n, labels=labels,
                           max_bytes=40_000,        # weight memory budget, and / or
                           max_drop=0.005)          # allowed loss of the task metric
print(sel.report())            # format, bits and bytes per layer, measured metric
open("formats.json", "w").write(sel.config_json())
cm = compile_network(qnet, cfg)                                    # packed weights inside
```

- The choice is **deterministic**: the same network and calibration set give the same
  configuration, with any number of worker processes.
- `max_drop` is checked by measurement on the calibration set for the chosen mix. With
  labels it is an accuracy drop; without labels, the share of inputs whose top-1 changed.
- **Bias correction** (`bias_correct`): after the weights are packed, the bias of every
  packed layer is moved so that the mean of each output channel on the calibration set
  equals the INT8 network's. It changes biases only.
  - *local* (default): each layer is corrected on the INT8 network's activations;
  - *sequential*: each layer on the corrected quantized network's own activations. It
    collapsed ResNet-18 on real images, so do not assume it helps.
  - Choose the variant (none / local / sequential) on held-out training data, never on
    the test set. The benchmarks do this and print the choice.
- Quantization is post-training. The default is rounding to nearest with a clipping
  search; with it uniform INT4 on ResNet-18 loses accuracy and INT3 / INT2 do not work.
  **GPTQ** (next section) chooses the codes on calibration data instead.
- **Weight bytes** in the reports = packed tiles (padded to N channels) + codebooks, each
  counted as the whole parameter row it occupies (4 N bytes per block). The group shift
  costs no memory: it is 3 bits of the tile's instruction.

## GPTQ (stage 10, ADR-0025)

```python
from pulsar.wfmt.gptq import collect_hessians

hs = collect_hessians(net, xs)                    # once per network: INT8 net, calibration inputs
net4 = apply_formats(net, uniform_formats(net, "INT4"), cfg.n, hs, method="gptq")
sel, qnet = choose_formats(net, xs, cfg.n, labels=labels, max_drop=0.01,
                           hessians=hs, method="gptq")
```

- GPTQ picks the code of every weight so that the **output of the layer** on the
  calibration inputs stays close, not the weight itself: it goes through the input
  features one by one, rounds, and moves the rounding error onto the features not yet
  rounded (inverse Hessian of the layer input).
- It changes **weight codes only** (and, for codebooks, the table values; the
  per-channel multiplier is refitted). Format, groups, shifts, program, weight bytes,
  cycles and the latency bound are those of the rounded network. The benchmarks and the
  RTL tests assert this.
- One set of Hessians (taken on the INT8 network) serves every format and the automatic
  choice.
- Deterministic: no random numbers; the same network and calibration set give the same
  image byte for byte with any number of processes.
- Bias correction still follows, chosen per method and per format on held-out training
  data (the sequential variant helps some formats and collapses others).
- Cost: compile time (ResNet-18: about two minutes for the Hessians on 500 images and
  under a minute per uniform format on 64 cores) and a calibration set.
- AdaRound is not implemented: GPTQ reached the stage target (ADR-0025).

### What the accuracy holds for (stage 11)

`make gptq-check` (`benchmarks/gptq_above_int8.py`) checked the stage-10 rows that are above
INT8, with four calibration sets, McNemar's paired test and an independent sample
(Imagewoof: ten ImageNet classes the calibration never saw). Measured, ResNet-18, uniform
INT4 + GPTQ against INT8:

| validation images | no bias correction | local | sequential |
|---|---:|---:|---:|
| Imagenette (the calibration classes) | −2.52 … −0.46 | +0.41 … +0.99 | +0.76 … +2.17 |
| Imagewoof (other classes) | −9.54 … −6.57 | −3.11 … −2.27 | −5.88 … −4.35 |

(points of top-1 over the four calibration sets; INT8 is 78.80 % and 76.89 %.)

- The surplus on Imagenette comes from the bias correction and is adaptation to the ten
  calibration classes, not a better network. Outside those classes the same network is
  2–6 points below INT8.
- So "INT4 + GPTQ loses nothing" is true for the distribution the compiler was calibrated
  on (decoder v1; stage 12 below: decoder v2 holds it on both sets). Calibrate on data that covers what the network will see; an ImageNet-wide number
  needs calibration images of all 1000 classes and was not measured.
- Full tables: `benchmarks/results/wfmt.md`.

### Stage 12: what the formats hold outside the calibration classes

`make bench-imagenette` measures every row on Imagenette (the ten calibration classes) and on
Imagewoof (ten other ImageNet classes, never used for calibration or any choice). ResNet-18,
GPTQ, points against INT8 (78.80 % / 76.89 %):

| weights | of INT8 bytes | Imagenette | Imagewoof |
|---|---:|---:|---:|
| INT4 (shift per tile, v1) | 50.0 % | +1.32 | −4.43 |
| CB4 (codebook, v1) | 50.2 % | +1.25 | −7.99 |
| **AF4** (decoder v2, (m, z) per 128 inputs) | 50.9 % | +0.08 | **−0.97** |
| AF4, (m, z) per 16 inputs | 56.3 % | +0.66 | −0.71 |
| INT3 (v1) | 37.5 % | −0.59 | −11.33 |
| **AF3** (v2) | 38.4 % | −0.51 | **−2.93** |

- Only the decoder-v2 formats keep their accuracy outside the calibration classes: AF4 is
  within 1 point of INT8 on both sets. The v1 formats looked better on the calibration
  classes and lost 4–11 points elsewhere.
- **"INT4 without loss" is not a property of PULSAR's v1 format**: it held on the
  calibration distribution only. With decoder v2, 4 bits cost under 1 point on both sets
  measured here (ResNet-18; ten classes each; not ImageNet-1k).
- The automatic mixes with GPTQ still over-fit the calibration: the "loss ≤ 1 pp" mix
  (25.6 % of the bytes) loses 2.0 points on Imagenette and 38 on Imagewoof. The budget is
  checked on calibration images; it is not a guarantee elsewhere.
- Row scale clipped / not clipped (chosen per format on held-out training images): not
  clipped for INT4 (both methods), clipped for INT3 and the others.
- MNIST, 10,000 test images (INT8 98.20 %): AF4 + GPTQ 98.15 %, AF3 + GPTQ 98.19 %.
- Full tables: `benchmarks/results/wfmt.md`.

## Tests

- `sw/tests/test_gptq.py`: Hessians, codes in range and same shifts as rounding, layer
  error not above rounding, golden machine against the reference, bytewise determinism
  with one and two processes, same program length / bytes / cycles as rounding.
- `sw/tests/test_wfmt.py`: packing, quantizers, golden machine against the reference on
  every format, mixed networks, the budget and determinism of the choice.
- `sim/top/test_top.py`, configurations `N4-wp`, `N8-wp`, `N16-wp`:
  - `wfmt_layers` — every format on GEMM and convolutions, random codes with corner values;
  - `network_wfmt` — a different format in every layer, each format alone, a residual
    network, and the DDR latency bound at random refresh phases; the same networks with
    GPTQ weights must take exactly the cycles of the rounded ones;
  - `resnet_gptq_layers` (`make rtl-gptq`, N = 16) — real ResNet-18 layers with GPTQ
    weights and real activations: RTL = golden machine, cycles within the bound;
  - all older tests also run through the decoder with INT8 tiles.
- `make test-random-init-ci` includes `N4-wp` (random initial state).
- `make synth-wfmt`: Yosys estimates with and without the decoder.
