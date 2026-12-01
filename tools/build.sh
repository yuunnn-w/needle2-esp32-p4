#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# One command to build the firmware.
#
#   tools/build.sh              # build for esp32p4
#   tools/build.sh -DND_SINK_LIBM_LOG=ON
#   tools/build.sh -DND_ROPE_EXACT=OFF build
#
# A bare -D is enough: `build` is added when the arguments ask for nothing else,
# because idf.py with only configuration flags does nothing at all.
#
# -D switches live in the CMake cache, so they persist across runs: to go back to
# the default build after an experiment, pass the same switch as =OFF (or delete
# build/CMakeCache.txt). What is currently in the cache is visible in
# build/compile_commands.json.
#
# Everything goes through the ESP-IDF wrapper that this machine uses
# (C:\Espressif\eim\idf.ps1), which is what clears MSYSTEM and sets PYTHONUTF8;
# calling idf.py from Git Bash directly silently does nothing.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROJ="$ROOT"
IDFPS="${IDF_WRAPPER:-C:/Espressif/eim/idf.ps1}"

if [ ! -f "$IDFPS" ]; then
    echo "no ESP-IDF wrapper at $IDFPS - set IDF_WRAPPER to your idf.ps1, or run"
    echo "  idf.py -C $PROJ build yourself with the ESP-IDF environment active"
    exit 1
fi

ARGS="$*"
case " $ARGS " in
    *" build "*|*" flash "*|*" flash-all "*|*" app-flash "*|*" clean "*|*" fullclean "*|*" menuconfig "*|*" config "*|*" reconfigure "*|*" ninja "*|*" size "*|*" partition_table "*|*" native "*) ;;
    *) ARGS="${ARGS:+$ARGS }build" ;;
esac

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$IDFPS" \
    -ProjectDir "$PROJ" -Cmd "$ARGS"
