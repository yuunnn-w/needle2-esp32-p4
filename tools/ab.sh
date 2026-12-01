#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# A/B cycle for one optimization step: build, flash app, capture boot benchmark +
# `!bench 12` phase profile, then print the lines that decide keep/revert.
#
#   tools/ab.sh <tag>            -> logs/ab_<tag>.log + summary on stdout
#   tools/ab.sh <tag> --no-build -> skip the build (already built)
#
# The firmware prints everything we need at boot on its own: decode benchmark in
# both core modes, per-phase profile, prefix priming time, and the built-in
# self-test request (whose token stream is the correctness gate against the PC
# harness in host/).
set -u
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
PY="C:/Espressif/tools/python/v6.1.1/venv/Scripts/python.exe"
IDFPS="C:/Espressif/eim/idf.ps1"
TAG="${1:-run}"
NOBUILD="${2:-}"
LOG="$PROJ/logs/ab_${TAG}.log"

cd "$PROJ" || exit 1

if [ "$NOBUILD" != "--no-build" ]; then
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$IDFPS" \
        -ProjectDir "$PROJ" -Cmd "build" >/tmp/ab_build.log 2>&1
    if [ $? -ne 0 ]; then
        echo "BUILD FAILED ($TAG)"; tail -30 /tmp/ab_build.log; exit 2
    fi
    tail -2 /tmp/ab_build.log
fi

"$PY" -m esptool --chip esp32p4 -p COM8 -b 921600 --before default-reset \
    --after no-reset write-flash 0x20000 build/needle2_p4.bin >/tmp/ab_flash.log 2>&1
if [ $? -ne 0 ]; then
    echo "FLASH FAILED ($TAG)"; tail -20 /tmp/ab_flash.log; exit 3
fi
grep -E "^Wrote" /tmp/ab_flash.log

printf 'expect --timeout 400 READY\nsend !micro\nexpect --timeout 120 micro stream\nsend !bench 12\nexpect --timeout 300 bench cores=2\nexpect --timeout 60 confpool\nexit\n' \
    | "$PY" -m esp_idf_monitor -p COM8 -b 115200 build/needle2_p4.elf >"$LOG" 2>&1

echo "=== $TAG ==="
grep -aE "^EVT (micro|bench|prof|prefix|prefill|done|trimmed|ready)|^CONF|^ACT|^MEM (after_model_open|after_prime)" "$LOG"
