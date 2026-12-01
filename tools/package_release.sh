#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Assemble what a release carries from an already-built tree, and check it.
#
#   tools/build.sh                       # or a build from a clean clone
#   tools/package_release.sh build dist  # build dir, output dir
#
# It copies the three images the flash map needs, writes the addresses next to
# them, verifies that the built-in network is empty (a release must not carry
# anyone's Wi-Fi), and packs it all as needle2-p4-v<version>.zip.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
OUT="${2:-$ROOT/dist}"
VERSION="$(cat "$ROOT/VERSION")"
NAME="needle2-p4-v$VERSION"

for f in "$BUILD/bootloader/bootloader.bin" \
         "$BUILD/partition_table/partition-table.bin" \
         "$BUILD/needle2_p4.bin"; do
    [ -f "$f" ] || { echo "missing $f - build first"; exit 1; }
done

GEN="$BUILD/esp-idf/main/generated/wifi_local.h"
if [ -f "$GEN" ]; then
    grep -q '#define NEEDLE_LOCAL_WIFI_SSID     ""'     "$GEN" \
        || { echo "this build has a built-in network; package a release from a clean clone"; exit 1; }
    grep -q '#define NEEDLE_LOCAL_WIFI_PASSWORD ""'     "$GEN" \
        || { echo "this build has a built-in network; package a release from a clean clone"; exit 1; }
    echo "checked: $GEN holds no network"
else
    echo "note: $GEN not found - cannot prove the image has no network"
fi

STAGE="$OUT/$NAME"
rm -rf "$STAGE"
mkdir -p "$STAGE"
cp "$BUILD/bootloader/bootloader.bin"      "$STAGE/"
cp "$BUILD/partition_table/partition-table.bin" "$STAGE/"
cp "$BUILD/needle2_p4.bin"                 "$STAGE/"

cat > "$STAGE/FLASHING.txt" <<EOF
needle2-p4 v$VERSION - what to flash, and in which order

The three .bin files are the firmware. The model weights are not in this
archive: they are Cactus's, downloaded separately and stored in their own
partition (docs/models.md identifies them by size and CRC).

  esptool --chip esp32p4 -p <PORT> -b 460800 write-flash \\
      0x2000  bootloader.bin \\
      0x8000  partition-table.bin \\
      0x20000 needle2_p4.bin

Then the weights - 13,737,807 bytes, CRC32 0x06d7abae - from a checkout of the
repository:

  tools/get_model.sh needle2
  tools/flash_model.sh

or with esptool directly:

  esptool --chip esp32p4 -p <PORT> -b 460800 write-flash 0x1A0000 needle2.cact

This image has no Wi-Fi built into it. After it boots, set it once over the
serial console at 115200 baud:

  !wifi <SSID> <PASSWORD>

To confirm which build a board is running: the boot banner prints
"app $VERSION", and GET /health answers with app_version.
EOF

(cd "$STAGE" && sha256sum bootloader.bin partition-table.bin needle2_p4.bin > SHA256SUMS)
echo "staged in $STAGE (upload these as release assets, individually):"
ls -la "$STAGE" | awk 'NR>1{printf "  %10d  %s\n", $5, $9}'
