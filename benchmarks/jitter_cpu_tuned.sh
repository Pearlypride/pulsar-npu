#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Tuned CPU run of the jitter benchmark (stage 7): ONNX Runtime with ONE thread, pinned
# to a shielded core, governor "performance", long warm-up. Needs root, everything is
# runtime-only and restored on exit:
#   * cpufreq governor -> performance on every CPU (restored to the saved values);
#   * the core pair SHIELD (default 6,7 = one P-core with both hyper-threads on the
#     i5-13420H) is removed from user.slice, system.slice and init.scope with cgroup v2
#     AllowedCPUs, so no other task of the system runs there (kernel threads and
#     interrupts still can: there is no isolcpus / nohz_full, that needs a reboot);
#   * the benchmark runs as the invoking user in its own transient unit, AllowedCPUs and
#     CPUAffinity = CORE (6), nice -10; the sibling thread (7) stays idle.
# Writes build/jitter/ort_<net>_cpu_tuned.{npy,json}; then `benchmarks/jitter.py
# --skip-ort` adds the "CPU tuned" row next to the default one.
#
# Usage: sudo benchmarks/jitter_cpu_tuned.sh            (RUNS=10000 WARMUP=1000 CORE=6)
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run with sudo: sudo $0" >&2; exit 1; }
U=${SUDO_USER:?run through sudo from your user}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CORE=${CORE:-6}
SHIELD=${SHIELD:-6,7}
NCPU=$(nproc --all)
ALL="0-$((NCPU - 1))"
REST=${REST:-$(python3 -c "s={int(x) for x in '$SHIELD'.split(',')}; print(','.join(str(c) for c in range($NCPU) if c not in s))")}
RUNS=${RUNS:-10000}
WARMUP=${WARMUP:-1000}
PY=${PY:-/home/$U/tools/ortgpu/bin/python}
[ -x "$PY" ] || PY=$ROOT/.venv/bin/python

declare -A GOV
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do GOV[$g]=$(cat "$g"); done
restore() {
  for g in "${!GOV[@]}"; do echo "${GOV[$g]}" > "$g" || true; done
  for u in user.slice system.slice init.scope; do
    systemctl set-property --runtime "$u" AllowedCPUs="$ALL" || true
  done
  echo "restored: governors, AllowedCPUs=$ALL"
}
trap restore EXIT

for g in "${!GOV[@]}"; do echo performance > "$g"; done
for u in user.slice system.slice init.scope; do
  systemctl set-property --runtime "$u" AllowedCPUs="$REST"
done
sleep 5     # let migrated tasks settle

TURBO=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo "?")
TUNING=$(printf '{"governor": "performance", "core": %s, "shielded_cpus": "%s", "others_on": "%s", "nice": -10, "threads": 1, "warmup": %s, "intel_pstate_no_turbo": "%s", "isolcpus": false}' \
  "$CORE" "$SHIELD" "$REST" "$WARMUP" "$TURBO")
mkdir -p "$ROOT/build/jitter"
chown "$U" "$ROOT/build/jitter"
for net in mnist resnet18; do
  model=$ROOT/benchmarks/models/${net/mnist/mnist_cnn}_int8.onnx
  inputs=$ROOT/build/jitter/inputs_$net.npy
  [ -f "$model" ] && [ -f "$inputs" ] || { echo "$net: model or inputs missing (run jitter.py once)"; continue; }
  echo "== $net: $RUNS runs, 1 thread on CPU $CORE (shielded $SHIELD)"
  systemd-run --quiet --wait --pipe --collect --uid="$U" --slice=pulsar-bench.slice \
    -p AllowedCPUs="$CORE" -p CPUAffinity="$CORE" -p Nice=-10 \
    -p WorkingDirectory="$ROOT" -E HOME="/home/$U" -E JITTER_TUNING="$TUNING" \
    "$PY" "$ROOT/benchmarks/jitter_ort.py" "$model" "$inputs" cpu1 "$RUNS" \
    "$ROOT/build/jitter/ort_${net}_cpu_tuned.npy" "$WARMUP"
done
echo "done; now: benchmarks/jitter.py --skip-ort"
