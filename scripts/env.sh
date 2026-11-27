# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Development environment for PULSAR. Usage (from any directory):
#   source scripts/env.sh
# Puts OSS CAD Suite tools and Verible on PATH and activates .venv if present.
# The Makefile applies the same PATH logic itself, so `make` works without this.

_pulsar_root=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)
export PULSAR_ROOT="$_pulsar_root"
export OSS_CAD_SUITE_DIR="${OSS_CAD_SUITE_DIR:-$HOME/tools/oss-cad-suite}"

_pulsar_path_prepend() {
  case ":$PATH:" in *":$1:"*) ;; *) [ -d "$1" ] && PATH="$1:$PATH" ;; esac
}
# Only bin/ is used (not the suite's `environment` script), so the suite's
# bundled Python does not replace the project venv.
_pulsar_path_prepend "$HOME/.local/bin"
_pulsar_path_prepend "$OSS_CAD_SUITE_DIR/bin"
export PATH

if [ -f "$_pulsar_root/.venv/bin/activate" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
  # shellcheck disable=SC1091
  source "$_pulsar_root/.venv/bin/activate"
fi
unset -f _pulsar_path_prepend
unset _pulsar_root
