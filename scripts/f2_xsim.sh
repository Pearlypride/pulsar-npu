#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# PULSAR CL in the AWS HDK test bench under XSIM, with the shell's real (encrypted) DDR4
# controller and the 64 GB RDIMM model (docs/f2-bringup.md, step 3; ADR-0021). Runs where
# Vivado is (FPGA Developer AMI): registers, PCIS strobes, the selftest network and an MNIST
# image, outputs compared with the golden model, cycles checked against the F2 bound.
#
#   scripts/f2_xsim.sh [all|prepare|run|check] [n16|n32]
#     prepare: lay out CL_DIR with the test bench and write the host trace (Python, HDK_DIR
#              for the template scripts; no Vivado) - can run on another machine than "run"
#     run:     the HDK make flow under XSIM (needs `source hdk_setup.sh`, Vivado)
#     check:   read the log back: errors, outputs, cycles against the F2 bound (Python)
#     all:     the three in a row (default)
# Log: build/f2/<config>/xsim.log (the Lab shows it); result: build/f2/<config>/xsim.json
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODE=all
case ${1:-} in all|prepare|run|check) MODE=$1; shift ;; esac
CONFIG=${1:-n16}
PY=${PYTHON:-$ROOT/.venv/bin/python}
OUT=$ROOT/build/f2/$CONFIG
CL_DIR=$OUT/cl_pulsar

prepare() {
  : "${HDK_DIR:?set HDK_DIR (aws-fpga branch f2, hdk/) or source hdk_setup.sh}"
  "$ROOT/scripts/f2_build.sh" "$CONFIG" --prepare-only
  mkdir -p "$CL_DIR/verif/scripts" "$CL_DIR/verif/tests" "$OUT/xsim"
  cp "$ROOT"/fpga/aws_f2/verif/scripts/* "$CL_DIR/verif/scripts/"
  cp "$ROOT"/fpga/aws_f2/verif/tests/*.sv "$CL_DIR/verif/tests/"
  # File list in compile order (the HDK's generator globs design/ in arbitrary order; the
  # ISA package must come first).
  "$PY" - "$ROOT" "$CL_DIR/verif/scripts/top.xsim.f" <<'PYEOF'
import sys
from pathlib import Path
root, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root / "sim"))
import simlib
names = [f.name for f in simlib.rtl_sources(root / "fpga" / "aws_f2" / "cl_core.f")]
lines = ["-define CL_NAME=cl_pulsar", "-define DISABLE_VJTAG_DEBUG", "",
         "-include $CL_DIR/design"] + [f"$CL_DIR/design/{n}" for n in names + ["cl_pulsar.sv"]]
lines += ["", "-include $CL_DIR/verif/tests",
          "-f $HDK_COMMON_DIR/verif/tb/filelists/tb.${SIMULATOR}.f", "${TEST_NAME}", ""]
out.write_text("\n".join(lines))
PYEOF
  PYTHONPATH=$ROOT/sw "$PY" -m pulsar.f2.xsim trace --config "$CONFIG" --out "$OUT/xsim/trace.txt"
}

run() {
  : "${HDK_COMMON_DIR:?source aws-fpga/hdk_setup.sh first (aws-fpga branch f2)}"
  command -v xvlog > /dev/null || { echo "xvlog (Vivado) not on PATH"; exit 1; }
  export CL_DIR DONT_GENERATE_FILE_LIST=1    # the test reads ../xsim/trace.txt (see the test)
  start=$(date +%s)
  echo "{\"config\": \"$CONFIG\", \"kind\": \"xsim\", \"start\": $start, \"state\": \"running\"}" \
    > "$OUT/xsim.json"
  set +e
  (cd "$CL_DIR/verif/scripts" && make test_pulsar_trace) 2>&1 | tee "$OUT/xsim.log"
  set -e
  state=$(grep -q "TEST PASSED" "$OUT/xsim.log" && echo done || echo failed)
  echo "{\"config\": \"$CONFIG\", \"kind\": \"xsim\", \"start\": $start, \"end\": $(date +%s), \"state\": \"$state\"}" \
    > "$OUT/xsim.json"
}

check() {
  start=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1])).get('start', 0))" "$OUT/xsim.json" 2>/dev/null || echo 0)
  PYTHONPATH=$ROOT/sw "$PY" -m pulsar.f2.xsim check --config "$CONFIG" --log "$OUT/xsim.log" \
    --start "$start" --json "$OUT/xsim.json"
}

case $MODE in
  prepare) prepare ;;
  run) run ;;
  check) check ;;
  all) prepare; run; check ;;
esac
