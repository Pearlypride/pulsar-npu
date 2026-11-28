#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
# PULSAR through the open ASIC flow: OpenLane 2 (Docker) + SkyWater sky130 (stage 7c).
# Usage: asic/run.sh <design dir under asic/> [extra openlane args]
# The PDK lives in the Docker volume pulsar-sky130-pdk (fetched by OpenLane's ciel on
# first use); runs are written to asic/<design>/runs/.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
D=${1:?design dir, e.g. array4}; shift || true
IMG=${OPENLANE_IMAGE:-ghcr.io/efabless/openlane2:2.3.10}
exec docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v pulsar-sky130-pdk:/pdk -v "$ROOT:$ROOT" -w "$ROOT/asic/$D" "$IMG" \
  openlane --pdk-root /pdk --pdk sky130A config.json "$@"
