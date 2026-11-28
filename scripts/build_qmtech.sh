#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Build a bitstream for the QMTECH XC7A100T DDR3 core board with the open openXC7 flow:
#   Yosys synth_xilinx -> nextpnr-himbaechel (xilinx) -> fasm2frames -> xc7frames2bit
#
# Usage: scripts/build_qmtech.sh [pulsar|blink|bridge] [KEY=VALUE ...]
#   pulsar (default): fpga/qmtech_xc7a100t/pulsar_qmtech_top.sv, parameters as KEY=VALUE
#                     (PLL_DIV: core clock = 1000 MHz / PLL_DIV, default 20 = 50 MHz; BAUD, N, ...); blink: qmtech_blink_top.sv (bring-up);
#   bridge: openFPGALoader's spiOverJtag bridge for this package (SPI flash writes),
#           sources fetched at OPENFPGALOADER_BRIDGE_SHA (scripts/versions.env).
# Env: SEEDS (P&R seeds to try, "1 2 3 4 5"), MARGIN (required Fmax / clock, 1.1),
#      PLACER (heap), THREADS (4), OUT (build/fpga/<tag>).
# Needs scripts/install_openxc7.sh (toolchain + chip database) and the OSS CAD Suite.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=/dev/null
X7=${OPENXC7_DIR:-$HOME/tools/openxc7}
source "$X7/env.sh"
# Yosys from the OSS CAD Suite; the openXC7 tools by absolute path, because the OSS CAD
# Suite ships its own nextpnr-himbaechel without the xilinx uarch.
YOSYS=${YOSYS:-$HOME/tools/oss-cad-suite/bin/yosys}
NEXTPNR="$X7/bin/nextpnr-himbaechel"

PART=xc7a100tfgg676-2      # XC7A100T-2FGG676I on the board (ADR-0015)
FABRIC=xc7a100t
CHIPDB="$X7/chipdb/chipdb-$FABRIC.bin"
BRD="$ROOT/fpga/qmtech_xc7a100t"
DESIGN=${1:-pulsar}
[ $# -gt 0 ] && shift

declare -A P=()
for kv in "$@"; do P[${kv%%=*}]=${kv#*=}; done
case "$DESIGN" in
  pulsar)
    TOP=pulsar_qmtech_top
    mapfile -t SRCS < <(python3 - "$BRD/board.f" <<'PY'
import sys
sys.path.insert(0, sys.argv[1].rsplit("/fpga/", 1)[0] + "/syn")
from pathlib import Path
from run_yosys import read_filelist
print("\n".join(str(f) for f in read_filelist(Path(sys.argv[1]))[0]))
PY
)
    CLK=$(python3 -c "print(round(1000 / ${P[PLL_DIV]:-20}, 3))") ;;
  blink)
    TOP=qmtech_blink_top
    SRCS=("$ROOT/fpga/common/pulsar_uart_rx.sv" "$ROOT/fpga/common/pulsar_uart_tx.sv"
          "$BRD/qmtech_blink_top.sv")
    CLK=50 ;;
  bridge)
    source "$ROOT/scripts/versions.env"
    TOP=spiOverJtag
    SRC="$ROOT/build/fpga/bridge-src"
    mkdir -p "$SRC"
    for f in xilinx_spiOverJtag.v spiOverJtag_core.v; do
      [ -f "$SRC/$f" ] || curl -fsSL -o "$SRC/$f" \
        "https://raw.githubusercontent.com/trabucayre/openFPGALoader/$OPENFPGALOADER_BRIDGE_SHA/spiOverJtag/$f"
    done
    SRCS=("$SRC/xilinx_spiOverJtag.v" "$SRC/spiOverJtag_core.v")
    XDC="$BRD/spi_bridge.xdc"
    CLK=12 ;;
  *) echo "unknown design $DESIGN (pulsar|blink|bridge)" >&2; exit 2 ;;
esac
XDC=${XDC:-$BRD/qmtech_xc7a100t.xdc}
TAG=$DESIGN
for k in "${!P[@]}"; do TAG+="_$k${P[$k]}"; done
OUT=${OUT:-$ROOT/build/fpga/$TAG}
mkdir -p "$OUT"
CHP=""
for k in "${!P[@]}"; do CHP+=" -chparam $k ${P[$k]}"; done

if [ ! -f "$CHIPDB" ]; then
  echo "chip database missing: run scripts/install_openxc7.sh" >&2; exit 1
fi

echo "[1/4] yosys -> $OUT/$TOP.json"
# nextpnr-xilinx cannot legalise 12-long PCOUT->PCIN cascades, so the board top limits
# the array's chains to 4 (DSP_CHAIN, ADR-0015). DSP_MULTONLY=1 instead keeps DSP48E1
# as plain multipliers (post-adders in carry logic; routes worse).
DSPOPT=""
[ "${DSP_MULTONLY:-0}" = 1 ] && DSPOPT="scratchpad -set xilinx_dsp.multonly 1;"
"$YOSYS" -q -l "$OUT/yosys.log" -p "read_verilog -sv -defer ${SRCS[*]}; hierarchy -top $TOP$CHP; \
  $DSPOPT synth_xilinx -flatten -abc9 -arch xc7 -top $TOP; tee -q -o $OUT/stat.txt stat; write_json $OUT/$TOP.json"

# Place & route. The achieved Fmax depends a lot on the placement (55-69 MHz for the
# same N = 8 netlist, ADR-0015), so seeds are tried until every clock reaches the
# target with margin: --freq = MARGIN x clock (default 1.1). A bitstream that misses
# timing is never produced silently.
TARGET=$(python3 -c "print(round(${CLK} * ${MARGIN:-1.1}, 3))")
ok=0
for seed in ${SEEDS:-${SEED:-1} 2 3 4 5}; do
  echo "[2/4] nextpnr-himbaechel ($PART, clock $CLK MHz, target $TARGET MHz, seed $seed)"
  "$NEXTPNR" --chipdb "$CHIPDB" --device "$PART" --json "$OUT/$TOP.json" \
    -o "xdc=$XDC" -o "fasm=$OUT/$TOP.fasm" \
    --freq "$TARGET" --seed "$seed" --timing-allow-fail \
    --router router2 -o hold-fix --placer "${PLACER:-heap}" --placer-heap-timingweight 60 \
    --threads "${THREADS:-4}" --report "$OUT/report.json" -l "$OUT/nextpnr.log" \
    > /dev/null 2>&1 || { tail -30 "$OUT/nextpnr.log"; exit 1; }
  # timing after routing: every clock must PASS at the target
  final=$(sed -n '/Routing complete/,$p' "$OUT/nextpnr.log" | grep "Max frequency for clock" || true)
  echo "$final" | sed 's/^/      /'
  if [ -n "$final" ] && ! echo "$final" | grep -q FAIL; then ok=1; break; fi
done
if [ $ok != 1 ]; then
  echo "timing not met at $TARGET MHz with seeds ${SEEDS:-${SEED:-1} 2 3 4 5}: lower the clock" \
       "(PLL_DIV) or MARGIN" >&2
  exit 1
fi

echo "[3/4] fasm2frames"
"$X7/venv/bin/fasm2frames" --part "$PART" --db-root "$PRJXRAY_DB_DIR/artix7" "$OUT/$TOP.fasm" > "$OUT/$TOP.frames"
echo "[4/4] xc7frames2bit -> $OUT/$TOP.bit"
"$X7/bin/xc7frames2bit" --part_file "$PRJXRAY_DB_DIR/artix7/$PART/part.yaml" --part_name "$PART" \
  --frm_file "$OUT/$TOP.frames" --output_file "$OUT/$TOP.bit"

grep -E "Max frequency for clock|Info: +[A-Z0-9_]+: +[0-9]+/ *[0-9]+" "$OUT/nextpnr.log" | tail -30
if [ "$DESIGN" = bridge ]; then  # the name openFPGALoader expects for --bridge
  cp "$OUT/$TOP.bit" "$OUT/spiOverJtag_$PART.bit"
  OUT_BIT="$OUT/spiOverJtag_${PART%-*}.bit"; mv "$OUT/spiOverJtag_$PART.bit" "$OUT_BIT"
  ls -la "$OUT_BIT"
else
  ls -la "$OUT/$TOP.bit"
fi
