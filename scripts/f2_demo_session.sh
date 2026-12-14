#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# The F2 session of stage 20 (the video): the language model stories15M from the on-chip
# memory, text streamed token by token with the raw events of every token run, recorded as a
# real terminal with asciinema; then the same prompt through the DDR4; then the on-chip memory
# again. PAID (about $2 per hour): the instance must be up
# (scripts/f2_run.sh up --minutes 45 --session s5; setup) and is terminated by
# `scripts/f2_run.sh down`.
#
#   scripts/f2_demo_session.sh <agfi> [session]
#       -> build/f2/hw/<session>/demo_*.json and demo_*.cast on the instance (scripts/f2_run.sh pull)
#
# The steps run ON THE INSTANCE, detached; this script loads the AFI (which records the
# evidence), starts them and follows their log until "SESSION DONE"; started again, it only
# follows. pulsar-f2 demo exits with an error if any token differs from the integer reference.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
AGFI=${1:?agfi-...}
S=${2:-s5}
O=build/f2/hw/$S
R="$ROOT/scripts/f2_run.sh"

if ! "$R" ssh "test -f pulsar/$O/logs/session.log"; then
  "$R" ssh "mkdir -p pulsar/$O/logs; cd pulsar && .venv/bin/pip install -q --disable-pip-version-check asciinema==2.4.0 && .venv/bin/asciinema --version" || exit 1
  "$R" f2 --config n16t afi-load "$AGFI" || exit 1
  "$R" ssh "cat > pulsar/$O/logs/steps.sh" << EOF
#!/bin/bash
cd ~/pulsar
A=$AGFI; O=$O; B=build/llm_f2/stories15M
F="sudo env PATH=\$PATH:/usr/local/bin .venv/bin/pulsar-f2 --config n16t"
export TERM=xterm-256color
fail=0
step() { echo; echo "=== \$(date -u +%T) \$*"; "\$@" || { echo "*** FAILED (\$?): \$*"; fail=\$((fail + 1)); }; }
rec() { local name=\$1; shift; step .venv/bin/asciinema rec --overwrite -q --cols 110 --rows 32 -c "\$*" \$O/\$name.cast < /dev/null; }
step sha256sum \$B/image.bin \$B/bundle.json
step \$F probe --seconds 10
# 1. four prompts from the on-chip memory (MEM_SEL = 1), to the full context, a real terminal recorded
rec demo_sram "\$F --mem sram demo --bundle \$B --reload --prompts 0,1,2,3 --afi \$A --out \$O/demo_sram.json"
# 2. the first prompt through the DDR4 (MEM_SEL = 0), the same bitstream and image
rec demo_ddr "\$F demo --bundle \$B --reload --prompts 0 --afi \$A --out \$O/demo_ddr.json"
# 3. the on-chip memory again after the DDR4
rec demo_sram_again "\$F --mem sram demo --bundle \$B --reload --prompts 0 --afi \$A --out \$O/demo_sram_again.json"
for f in demo_sram demo_ddr demo_sram_again; do test -s \$O/\$f.json || { echo "*** MISSING \$f.json"; fail=\$((fail + 1)); }; done
echo; echo "session steps failed: \$fail"
echo "SESSION DONE"
EOF
  "$R" ssh "chmod +x pulsar/$O/logs/steps.sh; nohup setsid pulsar/$O/logs/steps.sh > pulsar/$O/logs/session.log 2>&1 < /dev/null & sleep 1; echo started"
fi

until "$R" ssh "grep -q 'SESSION DONE' pulsar/$O/logs/session.log" 2> /dev/null; do sleep 15; done
"$R" ssh "grep -E '^===|token runs|FAILED|MISSING|session steps' pulsar/$O/logs/session.log"
"$R" ssh "grep -q 'session steps failed: 0' pulsar/$O/logs/session.log"
