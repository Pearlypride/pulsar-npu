#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Install the openXC7 open-source Artix-7 flow (nextpnr-himbaechel xilinx uarch +
# prjxray fasm2frames / xc7frames2bit + prjxray-db) into ~/tools/openxc7 WITHOUT sudo:
# build dependencies (boost, eigen, ...) come from conda-forge via micromamba, the build
# itself is openXC7's official toolchain-sources-builder.sh at the pinned release, plus
# the chip database of the dies in OPENXC7_DIES (default xc7a100t).
# Yosys is taken from the OSS CAD Suite. Usage: scripts/install_openxc7.sh
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=versions.env
source "$here/versions.env"
PREFIX="${OPENXC7_DIR:-$HOME/tools/openxc7}"
DEPS="${OPENXC7_DEPS_DIR:-$HOME/tools/openxc7-deps}"
WORK="${OPENXC7_WORK:-$HOME/tools/openxc7-src}"
mkdir -p "$PREFIX" "$WORK" "$HOME/tools/bin"

MM="$HOME/tools/bin/micromamba"
if [ ! -x "$MM" ]; then
  curl -fsSL -o "$MM" \
    "https://github.com/mamba-org/micromamba-releases/releases/download/${MICROMAMBA_VERSION}/micromamba-linux-64"
  chmod +x "$MM"
fi
# Eigen is the HeAP placer's linear solver, so its version changes placements: openXC7
# validated hardware with Eigen 3.4.0 (nextpnr .github/workflows/demos.yml) -> pinned.
# Java (openjdk) generates FASM's ANTLR parser.
PKGS=(boost-cpp "eigen=3.4.0" ninja pkg-config libuuid zlib libffi readline bison flex openjdk)
if [ ! -x "$DEPS/bin/java" ]; then
  "$MM" create -y -q -p "$DEPS" -c conda-forge "${PKGS[@]}"
elif ! grep -q "EIGEN_MAJOR_VERSION 4" "$DEPS/include/eigen3/Eigen/Version" 2>/dev/null; then
  "$MM" install -y -q -p "$DEPS" -c conda-forge "eigen=3.4.0"
fi
export CMAKE_PREFIX_PATH="$DEPS"
export CPATH="$DEPS/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$DEPS/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$DEPS/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PKG_CONFIG_PATH="$DEPS/lib/pkgconfig"
export PATH="$DEPS/bin:$PATH"

builder="$WORK/toolchain-sources-builder.sh"
curl -fsSL -o "$builder" \
  "https://raw.githubusercontent.com/openXC7/toolchain-installer/${OPENXC7_INSTALLER_VERSION}/toolchain-sources-builder.sh"
cd "$WORK"
# Source the official builder, replace only its apt/sudo dependency step.
INSTALL_PREFIX="$PREFIX" JOBS="${JOBS:-6}" bash -c "
  set -eo pipefail
  source '$builder'
  check_dependencies() { echo 'dependencies: conda-forge env $DEPS (no apt)'; }
  main prjxray nextpnr
"
# Runtime library path for the conda-built binaries.
cat > "$PREFIX/env.sh" <<ENV
source "$PREFIX/export.sh"
export LD_LIBRARY_PATH="$DEPS/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
ENV
# Chip database per die (the package / speed grade are chosen with --device at P&R):
# ~70 s and ~3 GB RAM per die.
for die in ${OPENXC7_DIES:-xc7a100t}; do
  db="$PREFIX/chipdb/chipdb-$die.bin"
  [ -f "$db" ] && continue
  mkdir -p "$PREFIX/chipdb"
  (
    source "$PREFIX/env.sh"
    python3 "$PREFIX/share/nextpnr/himbaechel/uarch/xilinx/gen/xilinx_gen.py" \
      --xray "$PRJXRAY_DB_DIR/artix7" --device "$die" --bba "$PREFIX/chipdb/$die.bba"
    "$PREFIX/bin/bbasm" --l "$PREFIX/chipdb/$die.bba" "$db"
    rm -f "$PREFIX/chipdb/$die.bba"
  )
done
echo "openXC7 installed in $PREFIX (source $PREFIX/env.sh)"
