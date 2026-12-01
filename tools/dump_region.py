# SPDX-License-Identifier: GPL-3.0-only
"""Read or erase a raw flash region through the ROM bootloader.

This board's UART bridge only delivers short read-flash responses reliably
(<=768 bytes), so the dump is assembled from small chunks in one connection.

Usage:
  python dump_region.py dump   <addr> <size> <out.bin>
  python dump_region.py erase  <addr> <size>
"""
import sys

from esptool import connect_esp

PORT = "COM8"
CHIP = "esp32p4"
CHUNK = 768


def main():
    action = sys.argv[1]
    addr = int(sys.argv[2], 0)
    size = int(sys.argv[3], 0)
    out = sys.argv[4] if len(sys.argv) > 4 else None

    esp = connect_esp(port=PORT, chip=CHIP, initial_baud=115200)
    name = getattr(esp, "get_chip_name", lambda: getattr(esp, "chip", "?"))()
    print(f"connected: {name} {getattr(esp, 'ROM_VER', '')} flash {getattr(esp, 'flash_size', '?')}")

    if action == "erase":
        esp.erase_region(addr, size)
        print(f"erased {size} bytes at {addr:#x}")
        return

    data = bytearray()
    while len(data) < size:
        n = min(CHUNK, size - len(data))
        data += esp.read_flash(addr + len(data), n)
    with open(out, "wb") as f:
        f.write(bytes(data))
    print(f"read {len(data)} bytes from {addr:#x} into {out}")
    print(f"first 16 bytes: {bytes(data[:16]).hex()}")
    tail = bytes(data[-8:])
    print(f"last 8 bytes:  {tail.hex()}")


if __name__ == "__main__":
    main()
