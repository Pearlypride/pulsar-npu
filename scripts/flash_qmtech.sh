#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Program the QMTECH XC7A100T core board through a CH347 JTAG adapter (openFPGALoader).
#
#   scripts/flash_qmtech.sh detect              JTAG chain: must show IDCODE 0x03631093
#   scripts/flash_qmtech.sh sram  <file.bit>    configure the FPGA now (lost on power-off)
#   scripts/flash_qmtech.sh flash <file.bit>    write the on-board SPI flash (N25Q064A,
#                                               8 MiB) through the spiOverJtag bridge
#   scripts/flash_qmtech.sh flash-detect        read the flash JEDEC ID through the bridge
#
# Env: CABLE (ch347_jtag = CH347T, USB 1a86:55dd; ch347f_jtag = CH347F, 1a86:55de),
#      FREQ (JTAG clock in Hz, default 6000000), BRIDGE (bridge bitstream; built by
#      `scripts/build_qmtech.sh bridge` if missing).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PATH="$HOME/tools/oss-cad-suite/bin:$PATH"
CABLE=${CABLE:-ch347_jtag}
FREQ=${FREQ:-6000000}
PART=xc7a100tfgg676
BRIDGE=${BRIDGE:-$ROOT/build/fpga/bridge/spiOverJtag_$PART.bit}
OFL=(openFPGALoader -c "$CABLE" --freq "$FREQ")

need_bit() {
  [ -f "${1:-}" ] || { echo "bitstream not found: ${1:-<missing>}" >&2; exit 2; }
}
need_bridge() {
  [ -f "$BRIDGE" ] || "$ROOT/scripts/build_qmtech.sh" bridge
}

case "${1:-}" in
  detect)
    "${OFL[@]}" --detect ;;
  sram)
    need_bit "${2:-}"
    "${OFL[@]}" --fpga-part "$PART" "$2" ;;
  flash)
    need_bit "${2:-}"; need_bridge
    "${OFL[@]}" --fpga-part "$PART" --bridge "$BRIDGE" -f --verify "$2"
    echo "flash written; press PROG (SW1) or power-cycle to boot from it" ;;
  flash-detect)
    need_bridge
    "${OFL[@]}" --fpga-part "$PART" --bridge "$BRIDGE" --detect -f ;;
  *)
    sed -n '5,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
