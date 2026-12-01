#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# One command to flash the application, leaving the model partition alone.
#
#   tools/flash.sh              # COM8 at 921600
#   PORT=COM9 tools/flash.sh
#
# The app is at 0x20000 (see partitions.csv); the bootloader, partition
# table and model partition are not touched, so this does not need the model to
# be re-sent.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROJ="$ROOT"
PY="${PYTHON:-C:/Espressif/tools/python/v6.1.1/venv/Scripts/python.exe}"
PORT="${PORT:-COM8}"

"$PY" -m esptool --chip esp32p4 -p "$PORT" -b "${BAUD:-921600}" \
    --before default-reset --after hard-reset \
    write-flash 0x20000 "$PROJ/build/needle2_p4.bin"
