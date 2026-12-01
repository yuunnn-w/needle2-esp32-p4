# SPDX-License-Identifier: GPL-3.0-only
"""Reset the board through COM8 and print what it writes to the console.

Usage: python serial_capture.py [seconds]   (default 25)

The port is held by this process for the whole time, so nothing else can be
flashing or monitoring at the same moment.
"""
import sys
import time

import serial
from esptool.reset import HardReset

PORT = "COM8"
BAUD = 115200


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 25.0
    port = serial.Serial(PORT, BAUD)
    port.reset_input_buffer()
    HardReset(port)()
    print(f"# captured {PORT} for {seconds:.1f} s after hard reset", flush=True)
    end = time.time() + seconds
    got = 0
    while time.time() < end:
        n = port.in_waiting
        if n:
            sys.stdout.write(port.read(n).decode("utf-8", "replace"))
            sys.stdout.flush()
            got += n
        else:
            time.sleep(0.05)
    port.close()
    print(f"\n# {got} bytes captured", flush=True)


if __name__ == "__main__":
    main()
