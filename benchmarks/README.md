# benchmarks/

Stage 6 produces `REPORT.md`: PULSAR vs Jetson Orin Nano vs Coral Edge TPU on
the same models (MNIST-CNN, ResNet-18, small transformer).

## Honesty rules (binding)

Every number in the report carries exactly one label:

| label        | meaning                                                                 |
|--------------|-------------------------------------------------------------------------|
| **measured** | produced by us on real hardware or by our cycle-accurate simulator; the command and commit that produced it are referenced |
| **estimate** | derived from a model (synthesis power estimate, datasheet + assumption); the assumptions are written next to it |
| **cited**    | taken from a vendor or third-party source; link and date are given     |

- Same model, same input resolution, same quantization for every device; accuracy
  is reported next to throughput.
- Batch size, clock frequency and what power was measured (board / chip / rail)
  are stated for every row.
- No number without a label. No invented numbers.

Models and datasets are fetched by scripts into `benchmarks/models/` and
`benchmarks/data/` (git-ignored).
