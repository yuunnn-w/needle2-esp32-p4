#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# One command to measure the board: reset it, wait for the firmware to load the
# model, and collect what it prints.
#
#   tools/measure.sh
#   TOKENS=24 tools/measure.sh      # longer run (attention grows with the window)
#   PORT=COM9 tools/measure.sh
#
# The firmware benchmarks itself at boot - decode in both core modes with the
# per-phase profile, prefix priming, and one self-test request whose token stream
# is the correctness gate - so that part is collected without touching the
# console. The `!bench` runs on top of it are what produce a repeatable number at
# a chosen length; each one is confirmed by expecting its own output line, and a
# missing line is reported rather than silently missing from the log.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROJ="$ROOT"
PY="${PYTHON:-C:/Espressif/tools/python/v6.1.1/venv/Scripts/python.exe}"
PORT="${PORT:-COM8}"
TOKENS="${TOKENS:-12}"
LOG="$PROJ/logs/measure_$(date +%Y%m%d_%H%M%S).log"

[ -f "$PROJ/build/needle2_p4.elf" ] || { echo "no build - run tools/build.sh first"; exit 1; }

EXPECT="expect --timeout 200 EVT READY"
for i in 1 2; do
    EXPECT="$EXPECT
send !bench $TOKENS
expect --timeout 60 bench cores=2 tokens=$TOKENS"
done
EXPECT="$EXPECT
send !free
expect --timeout 60 MEM now
exit"

printf '%s\n' "$EXPECT" \
    | "$PY" -m esp_idf_monitor -p "$PORT" -b 115200 "$PROJ/build/needle2_p4.elf" >"$LOG" 2>&1

echo "=== $LOG"
grep -aE '^EVT (bench|prof|ready|cq|trimmed|prefix|done|coldstart|sessions=[12]|second_session)|^CONF|^ACT|^MEM |^---- ' "$LOG"
if grep -q "timed out" "$LOG"; then
    echo "--- note: a console line did not arrive; the boot profile above is complete,"
    echo "    the requested \`!bench $TOKENS\` runs may be missing. Only one monitor can"
    echo "    hold the port, and a second one attached mid-boot drops what it typed."
fi
