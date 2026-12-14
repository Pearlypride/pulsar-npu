#!/bin/bash
cd ~/pulsar
A=agfi-05420aa03c5406733; O=build/f2/hw/s5; B=build/llm_f2/stories15M
F="sudo env PATH=$PATH:/usr/local/bin .venv/bin/pulsar-f2 --config n16t"
export TERM=xterm-256color
fail=0
step() { echo; echo "=== $(date -u +%T) $*"; "$@" || { echo "*** FAILED ($?): $*"; fail=$((fail + 1)); }; }
rec() { local name=$1; shift; step .venv/bin/asciinema rec --overwrite -q --cols 110 --rows 32 -c "$*" $O/$name.cast < /dev/null; }
step sha256sum $B/image.bin $B/bundle.json
step $F probe --seconds 10
# 1. four prompts from the on-chip memory (MEM_SEL = 1), to the full context, a real terminal recorded
rec demo_sram "$F --mem sram demo --bundle $B --reload --prompts 0,1,2,3 --afi $A --out $O/demo_sram.json"
# 2. the first prompt through the DDR4 (MEM_SEL = 0), the same bitstream and image
rec demo_ddr "$F demo --bundle $B --reload --prompts 0 --afi $A --out $O/demo_ddr.json"
# 3. the on-chip memory again after the DDR4
rec demo_sram_again "$F --mem sram demo --bundle $B --reload --prompts 0 --afi $A --out $O/demo_sram_again.json"
for f in demo_sram demo_ddr demo_sram_again; do test -s $O/$f.json || { echo "*** MISSING $f.json"; fail=$((fail + 1)); }; done
echo; echo "session steps failed: $fail"
echo "SESSION DONE"
