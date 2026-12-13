#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# The F2 session of stage 15: one bitstream (configuration n16v3, 16 MiB of on-chip memory),
# ResNet-18 with AF4 weights from the on-chip memory and through the DDR4, MNIST again as a
# control. PAID (about $2 per hour): the instance must be up
# (scripts/f2_run.sh up --minutes N --session s3; setup) and is terminated by
# `scripts/f2_run.sh down`.
#
#   scripts/f2_det16_session.sh <agfi> [resnet runs] [session]
#       -> build/f2/hw/<session>/*.json on the instance (scripts/f2_run.sh pull)
#
# The steps run ON THE INSTANCE, detached: a lost connection or a closed laptop does not
# stop them (stage 14 lost its driver half way). This script loads the AFI (which records
# the evidence, scripts/f2_run.sh), starts the steps and follows their log until
# "SESSION DONE"; started again, it only follows.
#
# Every bench checks every output against the golden model; in the on-chip mode pulsar-f2
# exits with an error unless every run takes the model's number of cycles.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
AGFI=${1:?agfi-...}
RUNS=${2:-2000}
S=${3:-s3}
O=build/f2/hw/$S
R="$ROOT/scripts/f2_run.sh"

if ! "$R" ssh "test -f pulsar/$O/logs/session.log"; then
  "$R" ssh "mkdir -p pulsar/$O/logs"
  "$R" f2 --config n16v3 afi-load "$AGFI" || exit 1
  "$R" ssh "cat > pulsar/$O/logs/steps.sh" << EOF
#!/bin/bash
cd ~/pulsar
A=$AGFI; O=$O
F="sudo env PATH=\$PATH:/usr/local/bin .venv/bin/pulsar-f2 --config n16v3"
fail=0
step() { echo; echo "=== \$(date -u +%T) \$*"; "\$@" || { echo "*** FAILED (\$?): \$*"; fail=\$((fail + 1)); }; }
step \$F probe --seconds 20
# 1. the on-chip memory (MEM_SEL = 1): the DDR4 takes part in no cycle
step \$F --mem sram run selftest
step \$F --mem sram bench selftest --runs 5000 --probes --afi \$A --out \$O/sram_selftest.json
step \$F --mem sram bench mnist --runs 5000 --probes --afi \$A --out \$O/sram_mnist.json
step \$F --mem sram --wfmt AF4 bench mnist --runs 5000 --probes --afi \$A --out \$O/sram_mnist_af4.json
step \$F --mem sram --wfmt AF4 bench resnet18 --runs $RUNS --inputs 4 --probes --afi \$A --out \$O/sram_resnet18_af4.json
# 2. the same programs through the DDR4 (MEM_SEL = 0), the same bitstream
step \$F bench mnist --runs 5000 --probes --afi \$A --out \$O/ddr_mnist.json
step \$F --wfmt AF4 bench resnet18 --runs $RUNS --inputs 4 --probes --afi \$A --out \$O/ddr_resnet18_af4.json
# 3. back to the on-chip memory after the DDR4 runs: the same number again, then 5 minutes
step \$F --mem sram --wfmt AF4 bench resnet18 --runs 1000 --inputs 4 --probes --afi \$A --out \$O/sram_resnet18_af4_again.json
step \$F --mem sram --wfmt AF4 soak resnet18 --minutes 5 --afi \$A --out \$O/sram_soak_resnet18_af4.json
echo; echo "session steps failed: \$fail"
echo "SESSION DONE"
EOF
  "$R" ssh "chmod +x pulsar/$O/logs/steps.sh; nohup setsid pulsar/$O/logs/steps.sh > pulsar/$O/logs/session.log 2>&1 < /dev/null & sleep 1; echo started"
fi

until "$R" ssh "grep -q 'SESSION DONE' pulsar/$O/logs/session.log" 2> /dev/null; do sleep 20; done
"$R" ssh "grep -E '^===|cycles min|on-chip memory:|FAILED|bit-exact|WRONG|session steps' pulsar/$O/logs/session.log"
"$R" ssh "grep -q 'session steps failed: 0' pulsar/$O/logs/session.log"
