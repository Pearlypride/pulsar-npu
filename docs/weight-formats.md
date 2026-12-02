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
- Quantization is post-training and simple (round to nearest with a clipping search).
  Uniform INT4 on ResNet-18 loses accuracy; INT3, INT2 and ternary lose more. The
  automatic choice keeps the sensitive layers wide. GPTQ / AdaRound are the next step
  (ADR-0024).
- **Weight bytes** in the reports = packed tiles (padded to N channels) + codebooks, each
  counted as the whole parameter row it occupies (4 N bytes per block). The group shift
  costs no memory: it is 3 bits of the tile's instruction.

## Tests

- `sw/tests/test_wfmt.py`: packing, quantizers, golden machine against the reference on
  every format, mixed networks, the budget and determinism of the choice.
- `sim/top/test_top.py`, configurations `N4-wp`, `N8-wp`, `N16-wp`:
  - `wfmt_layers` — every format on GEMM and convolutions, random codes with corner values;
  - `network_wfmt` — a different format in every layer, each format alone, a residual
    network, and the DDR latency bound at random refresh phases;
  - all older tests also run through the decoder with INT8 tiles.
- `make test-random-init-ci` includes `N4-wp` (random initial state).
- `make synth-wfmt`: Yosys estimates with and without the decoder.
