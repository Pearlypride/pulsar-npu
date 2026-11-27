# ADR-0001: Verification flow — cocotb + Verilator, shared golden models

- Status: Accepted
- Date: 2026-11-27
- Stage: 0

## Context

Every RTL block must match a reference model bit-for-bit, across many
parameter values (array size N, buffer depths). The same reference must later
check the compiler and the ISA-level simulator, otherwise "golden" drifts
between the hardware and software halves of the stack. The flow must run in
GitHub Actions on free runners.

## Options

### A. cocotb, classic Makefile flow (`include $(shell cocotb-config --makefiles)`)
+ Most documented. − One Makefile per test, parameters passed as strings,
awkward to sweep N; results not integrated with pytest.

### B. cocotb Python runner (`cocotb_tools.runner`) driven by pytest
+ Parametrization (`@pytest.mark.parametrize("N", ...)`), filtering, JUnit XML,
parallel runs with pytest-xdist, one command for SW and RTL tests.
− Requires cocotb ≥ 2.0 and Verilator ≥ 5.036.

### C. Pure SystemVerilog testbenches (or UVM) in Verilator
+ No Python in the loop, fastest simulation. − Golden models would have to be
reimplemented in SV or exchanged via files; UVM is poorly supported by
open-source simulators; much more code per test.

### D. Icarus Verilog instead of Verilator
+ 4-state, no C++ build. − Much slower on a 16×16 array, weaker SV support.

## Decision

**B.** cocotb 2.x Python runner + pytest, Verilator as the simulator. Golden
models live in `sw/pulsar/golden/` and are imported by both the cocotb tests
and the Python tooling — a single source of truth.

## Consequences

- Toolchain floor: Verilator ≥ 5.036, cocotb ≥ 2.0, Python ≥ 3.10.
- Verilator is 2-state: X-propagation bugs are not caught in simulation.
  Mitigation: explicit reset of all control state, lint for uninitialized
  registers; an Icarus run can be added later for 4-state spot checks.
- `make test` = `pytest sw/tests` + `pytest sim`.

---

## Кратко (RU)

Нужна бит-точная сверка каждого блока с эталоном при разных параметрах, и тот
же эталон должен потом проверять компилятор. Варианты: классический
Makefile-поток cocotb (неудобно перебирать параметры), **Python-раннер cocotb
под pytest**, чистые SV-тестбенчи/UVM (эталон пришлось бы дублировать на SV,
UVM плохо поддерживается открытыми симуляторами), Icarus вместо Verilator
(медленно). **Выбрано: cocotb 2.x runner + pytest + Verilator**, эталонные
модели — в `sw/pulsar/golden/`, общие для RTL-тестов и ПО. Последствия: нужен
Verilator ≥ 5.036; Verilator двузначный (X не ловятся) — компенсируем явным
сбросом управляющих регистров и линтом.
