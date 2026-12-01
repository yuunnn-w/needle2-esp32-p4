#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Write a model into its raw flash partition, where the firmware finds it at boot
# and copies it into PSRAM (1.3 s for needle2; the reason it is not run from
# flash directly is in docs/models.md).
#
#   tools/flash_model.sh                       # models/needle2.cact -> 0x1A0000
#   MODEL=needle3 tools/flash_model.sh         # 33.7 MB: does not fit the
#                                              # 0xD20000 partition in
#                                              # partitions.csv
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${MODEL:-needle2}"
SRC="$ROOT/models/$MODEL.cact"
PY="${PYTHON:-C:/Espressif/tools/python/v6.1.1/venv/Scripts/python.exe}"
PORT="${PORT:-COM8}"
OFFSET="${OFFSET:-0x1A0000}"     # the "model" partition in partitions.csv

[ -f "$SRC" ] || { echo "no $SRC - run tools/get_model.sh $MODEL first"; exit 1; }

"$PY" -m esptool --chip esp32p4 -p "$PORT" -b "${BAUD:-921600}" \
    --before default-reset --after no-reset \
    write-flash "$OFFSET" "$SRC"
