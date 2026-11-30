#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Toolchain of the cloud worker (stage 8d, ADR-0023), run by `cloud.sh up` as the login
# user in the synced checkout. Idempotent: everything lands on the data volume and is
# installed only when the pinned version changed, so after the first `up` it takes seconds.
#   OSS CAD Suite (Verilator, Yosys) -> ~/tools/oss-cad-suite   (scripts/versions.env)
#   Verible                          -> ~/.local/bin
#   Python venv with the dev extras  -> ~/pulsar/.venv           (keyed by pyproject.toml)
# OpenLane needs nothing here: asic/run.sh pulls its pinned image and the PDK into Docker
# (on the data volume) on first use.
set -euo pipefail
cd "$(dirname "$0")/../.."
# shellcheck source=../versions.env
source scripts/versions.env

log=$HOME/.cache/pulsar-bootstrap.log
quiet() { "$@" > "$log" 2>&1 || { tail -20 "$log"; exit 1; }; }   # no curl progress bars
quiet scripts/install_oss_cad_suite.sh
echo "bootstrap: OSS CAD Suite $OSS_CAD_SUITE_VERSION"

stamp=$HOME/.local/opt/verible/PULSAR_VERSION
if [ "$(cat "$stamp" 2>/dev/null)" != "$VERIBLE_VERSION" ]; then
  quiet scripts/install_verible.sh
  echo "$VERIBLE_VERSION" > "$stamp"
fi
echo "bootstrap: Verible $VERIBLE_VERSION"

# aws-fpga (branch f2) at the HDK release ADR-0021 pins: sim/aws_f2/test_hdk_wrapper.py checks
# cl_pulsar against the shell's port list, f2_xsim.sh / f2_build.sh --prepare-only use it.
if [ "$(git -C ~/tools/aws-fpga-f2 describe --tags 2>/dev/null)" != v2.4.0 ]; then
  rm -rf ~/tools/aws-fpga-f2
  quiet git clone -q --depth 1 -b v2.4.0 https://github.com/aws/aws-fpga ~/tools/aws-fpga-f2
fi
echo "bootstrap: aws-fpga v2.4.0"

key=$(sha256sum pyproject.toml | cut -c1-16)
if [ "$(cat .venv/PULSAR_DEPS 2>/dev/null)" != "$key" ]; then
  quiet make venv
  echo "$key" > .venv/PULSAR_DEPS
fi
echo "bootstrap: venv $(.venv/bin/python -V 2>&1) (deps $key)"
