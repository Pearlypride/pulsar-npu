#!/usr/bin/env bash
# Install a pinned Verible release (static Linux x86_64 build).
# Used by CI and for local setup:
#   scripts/install_verible.sh               # -> ~/.local/opt/verible, symlinks in ~/.local/bin
#   VERIBLE_PREFIX=/opt/verible scripts/install_verible.sh
set -euo pipefail

VERIBLE_VERSION="${VERIBLE_VERSION:-v0.0-4298-g085eef05}"
PREFIX="${VERIBLE_PREFIX:-$HOME/.local/opt/verible}"
BIN_DIR="${VERIBLE_BIN_DIR:-$HOME/.local/bin}"

tarball="verible-${VERIBLE_VERSION}-linux-static-x86_64.tar.gz"
url="https://github.com/chipsalliance/verible/releases/download/${VERIBLE_VERSION}/${tarball}"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "Downloading $url"
curl -fsSL -o "$tmp/$tarball" "$url"
mkdir -p "$PREFIX"
tar -xzf "$tmp/$tarball" -C "$PREFIX" --strip-components=1

mkdir -p "$BIN_DIR"
for tool in verible-verilog-lint verible-verilog-format verible-verilog-syntax; do
  ln -sf "$PREFIX/bin/$tool" "$BIN_DIR/$tool"
done
echo "Installed Verible $VERIBLE_VERSION to $PREFIX (symlinks in $BIN_DIR)"
"$BIN_DIR/verible-verilog-lint" --version | head -1
