#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# The F2 session of stage 18 (ADR-0030): one bitstream (configuration n16t: n16v3 plus the
# transformer unit), the language model stories15M whole in the 16 MiB on-chip memory,
# text generated token by token; the same through the DDR4; the networks of stage 15 again
# as a control. PAID (about $2 per hour): the instance must be up
# (scripts/f2_run.sh up --minutes N --session s4; setup) and is terminated by
# `scripts/f2_run.sh down`.
#
#   scripts/f2_llm_session.sh <agfi> [repeats] [session] [bundle] [config] [resnet memory: sram|ddr4] [control bundle]
#       -> build/f2/hw/<session>/*.json on the instance (scripts/f2_run.sh pull)
#
# The bundle (image, reference tokens, cycle model) is made by `make bench-llm-f2` and
# copied by `scripts/f2_run.sh setup`. The steps run ON THE INSTANCE, detached; this script
# loads the AFI (which records the evidence), starts them and follows their log until
# "SESSION DONE"; started again, it only follows.
#
# pulsar-f2 llm exits with an error if any token differs from the integer reference, and in
# the on-chip mode unless every token run takes the cycle model's number of cycles.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
AGFI=${1:?agfi-...}
REP=${2:-10}
S=${3:-s4}
BUNDLE=${4:-stories15M}     # stage 22: stories15M-early (ADR-0032, option A), the same AFI
CONFIG=${5:-n16t}           # stage 22: n16w with the bundle stories15M-n16w (options B + C8 + D)
RESNET_MEM=${6:-sram}       # n16w: ddr4 (its ResNet-18 image, 27.8 MB, does not fit the on-chip memory)
CTL=${7:-}                 # stage 23: a second model on the same bitstream (stories15M-n16x on n16x)
RN=$([ "$RESNET_MEM" = sram ] && echo "--mem sram" || echo "")
RO=$([ "$RESNET_MEM" = sram ] && echo sram || echo ddr)
O=build/f2/hw/$S
R="$ROOT/scripts/f2_run.sh"

if ! "$R" ssh "test -f pulsar/$O/logs/session.log"; then
  "$R" ssh "mkdir -p pulsar/$O/logs"
  "$R" f2 --config "$CONFIG" afi-load "$AGFI" || exit 1
  "$R" ssh "cat > pulsar/$O/logs/steps.sh" << EOF
#!/bin/bash
cd ~/pulsar
A=$AGFI; O=$O; B=build/llm_f2/$BUNDLE
F="sudo env PATH=\$PATH:/usr/local/bin .venv/bin/pulsar-f2 --config $CONFIG"
fail=0
step() { echo; echo "=== \$(date -u +%T) \$*"; "\$@" || { echo "*** FAILED (\$?): \$*"; fail=\$((fail + 1)); }; }
step sha256sum \$B/image.bin \$B/bundle.json
step \$F probe --seconds 20
# 1. the language model from the on-chip memory (MEM_SEL = 1): every prompt to the full context
step \$F --mem sram llm --bundle \$B --reload --probes --afi \$A --out \$O/sram_llm.json
step \$F --mem sram llm --bundle \$B --repeat $REP --afi \$A --out \$O/sram_llm_repeat.json
# 2. the same image and programs through the DDR4 (MEM_SEL = 0), the same bitstream
step \$F llm --bundle \$B --reload --probes --afi \$A --out \$O/ddr_llm.json
step \$F llm --bundle \$B --repeat $REP --afi \$A --out \$O/ddr_llm_repeat.json
# 3. back to the on-chip memory after the DDR4 runs: the same number again
step \$F --mem sram llm --bundle \$B --reload --repeat 2 --afi \$A --out \$O/sram_llm_again.json
$( [ -n "$CTL" ] && cat << CTLEOF
# 3b. control: another model on the same bitstream, from the on-chip memory
step \$F --mem sram llm --bundle build/llm_f2/$CTL --reload --probes --afi \$A --out \$O/sram_ctl_llm.json
step \$F --mem sram llm --bundle build/llm_f2/$CTL --repeat 2 --afi \$A --out \$O/sram_ctl_llm_repeat.json
CTLEOF
)
# 4. control: the networks of stage 15 on this bitstream (the array and the decoder as before)
step \$F --mem sram run selftest
step \$F --mem sram bench selftest --runs 2000 --probes --afi \$A --out \$O/sram_selftest.json
step \$F --mem sram --wfmt AF4 bench mnist --runs 2000 --probes --afi \$A --out \$O/sram_mnist_af4.json
step \$F $RN --wfmt AF4 bench resnet18 --runs 300 --inputs 4 --probes --afi \$A --out \$O/${RO}_resnet18_af4.json
echo; echo "session steps failed: \$fail"
echo "SESSION DONE"
EOF
  "$R" ssh "chmod +x pulsar/$O/logs/steps.sh; nohup setsid pulsar/$O/logs/steps.sh > pulsar/$O/logs/session.log 2>&1 < /dev/null & sleep 1; echo started"
fi

until "$R" ssh "grep -q 'SESSION DONE' pulsar/$O/logs/session.log" 2> /dev/null; do sleep 20; done
"$R" ssh "grep -E '^===|token runs|cycle model:|on-chip memory:|cycles min|FAILED|bit-exact|WRONG|session steps' pulsar/$O/logs/session.log"
"$R" ssh "grep -q 'session steps failed: 0' pulsar/$O/logs/session.log"
