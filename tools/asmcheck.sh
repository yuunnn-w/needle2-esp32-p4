#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Compile an engine source with the exact device flags and show what the
# compiler actually emitted. Faster than a build+flash+run cycle whenever the
# question is only about instruction counts or dependency chains.
#
#   tools/asmcheck.sh components/needle/src/nd_quant.c lut2_rows
#   tools/asmcheck.sh components/needle/src/nd_quant.c lut2_rows -O3 -ffast-math
set -u
cd "$(dirname "$0")/.." || exit 1

TC="C:/Espressif/tools/riscv32-esp-elf/esp-15.2.0_20251204/riscv32-esp-elf/bin"
MARCH="-mabi=ilp32f -march=rv32imafcb_zicsr_zifencei_zaamo_zalrsc_xesploop_xespv -mtune=esp-base"
INC="-I components/needle/include -I build/config -I C:/Espressif/v6.1.1/esp-idf/components/esp_common/include -I C:/Espressif/v6.1.1/esp-idf/components/heap/include -I C:/Espressif/v6.1.1/esp-idf/components/esp_timer/include"

SRC="${1:?source file}"; shift
FUNC="${1:?function name to show}"; shift

"$TC/riscv32-esp-elf-gcc.exe" -c -std=gnu17 -Wall -Wextra -Werror -DESP_PLATFORM \
    $MARCH $INC "$@" "$SRC" -o /tmp/asmcheck.o || exit 1

echo "=== flags: $* ==="
"$TC/riscv32-esp-elf-objdump.exe" -d /tmp/asmcheck.o > /tmp/asmcheck.asm

echo "--- instruction histogram, whole object ---"
grep -aE '^\s+[0-9a-f]+:' /tmp/asmcheck.asm | awk '{print $3}' | sort | uniq -c | sort -rn | head -12
total=$(grep -acE '^\s+[0-9a-f]+:' /tmp/asmcheck.asm)
echo "total instructions: $total"

echo "--- $FUNC ---"
awk -v fn="$FUNC" 'BEGIN{p=0}
  /^[0-9a-f]+ <[^.]*>:/ { if ($0 ~ "<" fn ">:") p=1; else if (p) exit }
  p{print}' /tmp/asmcheck.asm
