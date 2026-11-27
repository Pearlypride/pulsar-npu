#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Install the pinned OSS CAD Suite (Verilator, Yosys, nextpnr, ...) for Linux x86_64.
#   scripts/install_oss_cad_suite.sh            # -> ~/tools/oss-cad-suite
#   OSS_CAD_SUITE_DIR=/opt/oss-cad-suite scripts/install_oss_cad_suite.sh
# The archive is streamed into tar, so only the unpacked size (~3 GB) is needed on disk.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=versions.env
source "$here/versions.env"

VERSION="${OSS_CAD_SUITE_VERSION}"
DEST="${OSS_CAD_SUITE_DIR:-$HOME/tools/oss-cad-suite}"
url="https://github.com/YosysHQ/oss-cad-suite-build/releases/download/${VERSION}/oss-cad-suite-linux-x64-${VERSION//-/}.tgz"

if [ -f "$DEST/PULSAR_VERSION" ] && [ "$(cat "$DEST/PULSAR_VERSION")" = "$VERSION" ]; then
  echo "OSS CAD Suite $VERSION already installed in $DEST"
  exit 0
fi

parent=$(dirname "$DEST")
mkdir -p "$parent"
staging=$(mktemp -d "$parent/.oss-cad-suite.XXXXXX")
trap 'rm -rf "$staging"' EXIT

echo "Downloading and unpacking $url"
curl -fL --progress-bar "$url" | tar -xz -C "$staging"
echo "$VERSION" > "$staging/oss-cad-suite/PULSAR_VERSION"

rm -rf "$DEST"
mv "$staging/oss-cad-suite" "$DEST"
echo "Installed OSS CAD Suite $VERSION to $DEST"
"$DEST/bin/verilator" --version
"$DEST/bin/yosys" -V
