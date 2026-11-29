# sim/ — RTL verification (cocotb + Verilator)

One directory per block (`sim/pe/`, `sim/array/`, ...), each containing a
`test_<block>.py` with:

- cocotb coroutines (`@cocotb.test()`) that drive the DUT and compare **bit-exactly**
  against `pulsar.golden` (never against expected values computed inside the test);
- a pytest entry point that builds the DUT with Verilator through
  `cocotb_tools.runner` and runs it, parametrized over design parameters
  (e.g. `N ∈ {2, 4, 16}`).

Rules:

- Random tests are seeded; the seed is printed and can be fixed with `PULSAR_SEED=<n>`.
- Every flop and memory starts from a random power-up value (Verilator `--x-initial unique`,
  `+verilator+rand+reset+2`). Its seed is `PULSAR_VSEED=<n>` (default: the stimulus seed).
  `make test-random-init` runs the tests over many such seeds (ADR-0022).
- Every test that uses random data also covers the INT8 corners
  (−128, −1, 0, 1, 127) explicitly.
- Build products and waveforms go to `build/sim/<block>/`, never into the source tree.
- `make test-rtl` runs everything here; `make test-rtl PYTEST_ARGS="-k pe"` filters.

See [ADR-0001](../docs/decisions/0001-verification-flow.md).
