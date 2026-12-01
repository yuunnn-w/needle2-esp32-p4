#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Fetch a Needle model into models/ and print what it is, so a board run can be
# matched to the file it used (see docs/models.md for the expected size/CRC).
#
#   tools/get_model.sh needle2
#   PROXY=http://192.168.0.108:7890 tools/get_model.sh needle3
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="${1:-needle2}"
DIR="$ROOT/models"
OUT="$DIR/$NAME.cact"

mkdir -p "$DIR"
if [ -f "$OUT" ]; then
    echo "already have $OUT"
else
    ARGS=(-L --fail --progress-bar)
    [ -n "${PROXY:-}" ] && ARGS+=(--proxy "$PROXY")
    curl "${ARGS[@]}" -o "$OUT.part" \
        "https://huggingface.co/Cactus-Compute/$NAME/resolve/main/$NAME.cact"
    mv "$OUT.part" "$OUT"
fi

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
    for c in "C:/Espressif/tools/python/v6.1.1/venv/Scripts/python.exe" python3 python; do
        if command -v "$c" >/dev/null 2>&1 && "$c" -c "print(1)" >/dev/null 2>&1; then
            PY="$c"
            break
        fi
    done
fi

if [ -n "$PY" ]; then
    "$PY" - "$OUT" <<'EOF'
import sys, zlib
d = open(sys.argv[1], "rb").read()
print("%s  %d bytes  crc32=%08x" % (sys.argv[1], len(d), zlib.crc32(d) & 0xFFFFFFFF))
EOF
else
    wc -c "$OUT"
fi
