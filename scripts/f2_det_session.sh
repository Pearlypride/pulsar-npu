#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# The F2 session of stage 14: one bitstream (configuration n16v2), the same network from the
# on-chip memory and through the DDR4. PAID (about $2 per hour): the instance must be up
# (scripts/f2_run.sh up --minutes N; setup) and is terminated by `scripts/f2_run.sh down`.
#
#   scripts/f2_det_session.sh <agfi> [runs]      -> build/f2/hw/s2/*.json on the instance
#
# Every bench checks every output against the golden model; in the on-chip mode pulsar-f2
# exits with an error unless every run takes the model's number of cycles.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
AGFI=${1:?agfi-...}
RUNS=${2:-5000}
O=build/f2/hw/s2
F="$ROOT/scripts/f2_run.sh f2 --config n16v2"
fail=0
step() { echo; echo "=== $*"; "$@" || { echo "*** FAILED ($?): $*"; fail=$((fail + 1)); }; }

"$ROOT/scripts/f2_run.sh" ssh "mkdir -p pulsar/$O/logs"
step $F afi-load "$AGFI"
step $F probe --seconds 20
# 1. the on-chip memory: MEM_SEL = 1, the DDR4 takes part in no cycle
step $F --mem sram run selftest
step $F --mem sram bench selftest --runs "$RUNS" --probes --afi "$AGFI" --out $O/sram_selftest.json
step $F --mem sram bench mnist --runs "$RUNS" --probes --afi "$AGFI" --out $O/sram_mnist.json
step $F --mem sram --wfmt AF4 bench mnist --runs "$RUNS" --probes --afi "$AGFI" --out $O/sram_mnist_af4.json
step $F --mem sram --store-align groups bench mnist --runs 1000 --probes --afi "$AGFI" --out $O/sram_mnist_groups.json
step $F --mem sram soak mnist --minutes 5 --afi "$AGFI" --out $O/sram_soak_mnist.json
# 2. the same programs through the DDR4 (MEM_SEL = 0), the same bitstream
step $F bench selftest --runs "$RUNS" --probes --afi "$AGFI" --out $O/ddr_selftest.json
step $F bench mnist --runs "$RUNS" --probes --afi "$AGFI" --out $O/ddr_mnist.json
step $F --wfmt AF4 bench mnist --runs "$RUNS" --probes --afi "$AGFI" --out $O/ddr_mnist_af4.json
# 3. the compiler's STORE layouts on the DDR4 (benchmarks/results/f2_bus.md)
step $F --store-align beat bench mnist --runs "$RUNS" --probes --afi "$AGFI" --out $O/ddr_mnist_beat.json
step $F --store-align groups bench mnist --runs "$RUNS" --probes --afi "$AGFI" --out $O/ddr_mnist_groups.json
# 4. back to the on-chip memory after the DDR4 runs: the same number again
step $F --mem sram bench mnist --runs 1000 --probes --afi "$AGFI" --out $O/sram_mnist_again.json
# 5. AF4 on a network that needs the DDR4
step $F --wfmt AF4 bench resnet18 --runs 50 --inputs 4 --afi "$AGFI" --out $O/ddr_resnet18_af4.json
echo; echo "session steps failed: $fail"
exit $((fail > 0))
