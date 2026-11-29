#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Build the PULSAR CL for AWS EC2 F2 (Small Shell) with the HDK: DCP + the tarball that
# create-fpga-image turns into an AFI. Runs on the FPGA Developer AMI (or any x86 host
# with a supported Vivado: 2024.1 - 2025.2 for HDK 2.4.0). docs/f2-bringup.md, ADR-0021.
#
#   source $AWS_FPGA_REPO_DIR/hdk_setup.sh          # aws-fpga, branch f2 (sets HDK_DIR ...)
#   scripts/f2_build.sh [n16|n32] [--flow SynthCL|BuildAll] [more aws_build_dcp_from_cl.py args]
#   scripts/f2_build.sh n16 --prepare-only      # only lay out CL_DIR (needs Python, HDK_DIR)
#   scripts/f2_build.sh n16 --no-prepare        # build a CL_DIR laid out elsewhere (Vivado)
#   scripts/f2_build.sh n32 --dsp on|off        # PE multiply-add in DSP slices (default: the
#                                               # spec's use_dsp; n16 off, n32 on)
#
# Layout: build/f2/<config>/cl_pulsar is the CL_DIR the HDK expects (design/ holds every
# source flat, as the HDK's encrypt step copies design/*.{sv,v,vh}); the HDK writes
# checkpoints, reports and the tarball under it. build/f2/<config>/build.log is the
# Vivado log (the Lab parses it live: utilization, timing, critical path, stages).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
CONFIG=${1:-n16}
shift || true
FLOW=BuildAll
PREPARE_ONLY=0
DSP=""
EXTRA=()
while [ $# -gt 0 ]; do
  case $1 in
    --flow) FLOW=$2; shift 2 ;;
    --prepare-only) PREPARE_ONLY=1; shift ;;
    --no-prepare) PREPARE_ONLY=-1; shift ;;
    --dsp)
      [[ $2 == on || $2 == off ]] || { echo "--dsp takes on|off"; exit 1; }
      DSP=$2; shift 2 ;;
    -t|--tag)   # the tag becomes the manifest's date field, which AWS requires as YY_MM_DD-HHMMSS
      [[ $2 =~ ^[0-9]{2}_[0-9]{2}_[0-9]{2}-[0-9]{6}$ ]] || { echo "--tag must be YY_MM_DD-HHMMSS (AFI manifest date)"; exit 1; }
      EXTRA+=("$1" "$2"); shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

: "${HDK_DIR:?source aws-fpga/hdk_setup.sh first (aws-fpga branch f2)}"
[ "$PREPARE_ONLY" = 1 ] || command -v vivado > /dev/null || { echo "vivado not on PATH"; exit 1; }
PY=${PYTHON:-python3}

OUT=$ROOT/build/f2/$CONFIG
CL_DIR=$OUT/cl_pulsar
if [ "$PREPARE_ONLY" != -1 ]; then
mkdir -p "$CL_DIR/design" "$CL_DIR/build/scripts" "$CL_DIR/build/constraints" \
         "$CL_DIR/build/checkpoints" "$CL_DIR/build/reports"

# --- sources (flat), configuration defines, PCIe IDs
rm -f "$CL_DIR"/design/*
"$PY" - "$ROOT" "$CL_DIR/design" "$CONFIG" "$DSP" <<'EOF'
import shutil, sys
from dataclasses import replace
from pathlib import Path
root, dst, config, dsp = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.path.insert(0, str(root / "sim"))
sys.path.insert(0, str(root / "sw"))
import simlib
from pulsar.f2.spec import CONFIGS
for f in simlib.rtl_sources(root / "fpga" / "aws_f2" / "cl_core.f"):
    shutil.copy(f, dst / f.name)
for name in ("cl_pulsar.sv", "cl_id_defines.vh"):
    shutil.copy(root / "fpga" / "aws_f2" / name, dst / name)
spec = CONFIGS[config] if not dsp else replace(CONFIGS[config], use_dsp=dsp == "on")
(dst / "cl_pulsar_defines.vh").write_text(spec.defines())
print(f"use_dsp={spec.use_dsp}")
print(f"{len(list(dst.iterdir()))} files in {dst}")
EOF

# --- HDK build scripts from the CL template, renamed (what create_new_cl.py does)
for f in build_all.tcl build_level_1_cl.tcl encrypt.tcl aws_build_dcp_from_cl.py; do
  sed "s/CL_TEMPLATE/cl_pulsar/g" "$HDK_DIR/cl/examples/CL_TEMPLATE/build/scripts/$f" \
    > "$CL_DIR/build/scripts/$f"
done
chmod +x "$CL_DIR/build/scripts/aws_build_dcp_from_cl.py"
cp "$ROOT/fpga/aws_f2/build/scripts/synth_cl_pulsar.tcl" "$CL_DIR/build/scripts/"
cp "$ROOT"/fpga/aws_f2/build/constraints/*.xdc "$CL_DIR/build/constraints/"
# The template's XDMA-shell floorplan file is required by the flow even for the Small Shell.
cp "$HDK_DIR/cl/examples/CL_TEMPLATE/build/constraints/xdma_shell_cl_pnr_user.xdc" \
   "$CL_DIR/build/constraints/"

fi
[ "$PREPARE_ONLY" = 1 ] && { echo "CL_DIR=$CL_DIR"; exit 0; }

# --- build. clk_main_a0 is 250 MHz under every group-A recipe; the HDK refuses an explicit
# --clock_recipe_* without the AWS_CLK_GEN IP, which this CL does not use, so the defaults stay.
export CL_DIR
cd "$CL_DIR/build/scripts"
start=$(date +%s)
echo "{\"config\": \"$CONFIG\", \"flow\": \"$FLOW\", \"start\": $start, \"state\": \"running\"}" \
  > "$OUT/build_record.json"
set +e
./aws_build_dcp_from_cl.py --cl cl_pulsar --mode small_shell --flow "$FLOW" \
  "${EXTRA[@]}" 2>&1 | tee "$OUT/build.log"
rc=${PIPESTATUS[0]}
set -e
end=$(date +%s)
state=$([ "$rc" -eq 0 ] && echo done || echo failed)
echo "{\"config\": \"$CONFIG\", \"flow\": \"$FLOW\", \"start\": $start, \"end\": $end, \"state\": \"$state\", \"rc\": $rc}" \
  > "$OUT/build_record.json"
ls -1 "$CL_DIR"/build/checkpoints/*.tar 2> /dev/null | tail -1 || true
exit "$rc"
