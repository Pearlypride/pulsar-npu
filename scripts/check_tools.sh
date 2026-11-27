#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Report the toolchain PULSAR needs. Exit code 1 if a required tool is missing
# or too old; optional tools only produce a warning.
set -u

PYTHON="${PYTHON:-python3}"
# cocotb 2.x requires Verilator >= 5.036.
MIN_VERILATOR="5.036"

status=0
ok()   { printf '  \033[32mok\033[0m    %-24s %s\n' "$1" "$2"; }
warn() { printf '  \033[33mwarn\033[0m  %-24s %s\n' "$1" "$2"; }
fail() { printf '  \033[31mFAIL\033[0m  %-24s %s\n' "$1" "$2"; status=1; }

ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }

# Space-separated tool names to downgrade from required to optional (e.g. in a
# CI job that does not need them): OPTIONAL_TOOLS="verible-verilog-lint ..."
OPTIONAL_TOOLS="${OPTIONAL_TOOLS:-}"

check_bin() {  # name required(1/0) version-cmd...
  local name=$1 required=$2; shift 2
  case " $OPTIONAL_TOOLS " in *" $name "*) required=0 ;; esac
  if command -v "$name" >/dev/null 2>&1; then
    ok "$name" "$("$@" 2>&1 | head -1)"
  elif [ "$required" = 1 ]; then
    fail "$name" "not found in PATH"
  else
    warn "$name" "not found (optional)"
  fi
}

echo "EDA tools:"
if command -v verilator >/dev/null 2>&1; then
  v=$(verilator --version | awk '{print $2}')
  if ver_ge "$v" "$MIN_VERILATOR"; then ok verilator "$v"
  else fail verilator "$v (< $MIN_VERILATOR required by cocotb 2.x)"; fi
else
  fail verilator "not found in PATH"
fi
check_bin yosys 1 yosys -V
check_bin verible-verilog-lint 1 verible-verilog-lint --version
check_bin verible-verilog-format 1 verible-verilog-format --version
check_bin nextpnr-ecp5 0 nextpnr-ecp5 --version
check_bin gtkwave 0 gtkwave --version

echo "Python ($PYTHON):"
"$PYTHON" - <<'EOF' || status=1
import importlib, sys
print(f"  ok    {'python':<24} {sys.version.split()[0]}")
bad = 0
for mod, required in [("numpy", True), ("pytest", True), ("cocotb", True),
                      ("cocotbext.axi", True), ("xdist", True),
                      ("onnx", False), ("onnxruntime", False)]:
    try:
        m = importlib.import_module(mod)
        print(f"  \033[32mok\033[0m    {mod:<24} {getattr(m, '__version__', '?')}")
    except ImportError:
        tag = "\033[31mFAIL\033[0m" if required else "\033[33mwarn\033[0m"
        print(f"  {tag}  {mod:<24} not installed{'' if required else ' (optional)'}")
        bad |= required
sys.exit(bad)
EOF

exit $status
