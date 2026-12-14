#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Fail if a source file (tracked or new, not ignored) lacks the SPDX header
# in its first 5 lines. Documentation (*.md), data files and the raw files of the
# evidence package (docs/evidence/s*/, kept as the instance wrote them) are exempt.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

expected="SPDX-License-Identifier: Apache-2.0"
missing=0
while IFS= read -r f; do
  [ -f "$f" ] || continue
  case "$f" in
    docs/evidence/s[0-9]*/*) continue ;;   # raw files of a session, byte for byte under their hash list
    *.sv|*.svh|*.v|*.py|*.sh|*.env|*.f|*.ys|*.tcl|*.yml|*.yaml|*.toml|Makefile|*/Makefile) ;;
    *) continue ;;
  esac
  if ! head -n 5 "$f" | grep -q "$expected"; then
    echo "missing SPDX header: $f"
    missing=1
  fi
done < <(git ls-files --cached --others --exclude-standard)

if [ "$missing" -eq 0 ]; then
  echo "spdx-check: all source files carry '$expected'"
fi
exit "$missing"
