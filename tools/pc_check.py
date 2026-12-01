#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Run the PC harness on the same three requests the board is asked, and compare
the answers with the ones recorded in tests/expected/.

    python3 tools/pc_check.py --build                 # configure, build, check
    python3 tools/pc_check.py --harness build-host/needle_host \
            --model models/needle2.cact

This is the part of the test suite that needs no hardware. It checks the thing
the project promises: the generated text, reasoning and tool arguments are the
same on every platform and do not move when the engine changes. `confidence` is
printed but not compared, because docs/accuracy.md shows a 1e-4 shift in it is
normal between builds; the text is what has to be identical.

The expected files came from a run that also matched the board character for
character (`tools/pc_board_parity.py`), so a failure here means the engine's
output moved, not that a reference was written from one platform's quirks.
Exits non-zero on any difference.
"""

import argparse
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from http_matrix import QUERIES  # noqa: E402


def run_harness(harness, model, text, timeout):
    out = subprocess.run([harness, model, text], capture_output=True,
                         text=True, encoding="utf-8", errors="replace",
                         timeout=timeout).stdout
    m = re.search(r"^RAW (.*)$", out, re.S | re.M)
    if m is None:
        raise RuntimeError("no RAW line in harness output:\n" + out[-2000:])
    conf = re.search(r"^CONF ([0-9.]+)", out, re.M)
    return m.group(1), (conf.group(1) if conf else "?")


def build_host(compiler):
    cmd = ["cmake", "-S", os.path.join(ROOT, "host"), "-B",
           os.path.join(ROOT, "build-host"), "-G", "Ninja"]
    if compiler:
        cmd.append("-DCMAKE_C_COMPILER=" + compiler)
    subprocess.run(cmd, check=True)
    subprocess.run(["cmake", "--build", os.path.join(ROOT, "build-host")], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="configure and build host/ first")
    ap.add_argument("--compiler", default="", help="C compiler for the host build")
    ap.add_argument("--harness", default=os.path.join(ROOT, "build-host", "needle_host"))
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "needle2.cact"))
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()

    if a.build:
        build_host(a.compiler or None)
    if not os.path.exists(a.model):
        print("no %s - run tools/get_model.sh needle2 first" % a.model)
        return 2
    harness = a.harness + (".exe" if os.name == "nt" and not a.harness.endswith(".exe") else "")
    if not os.path.exists(harness):
        print("no %s - build it with tools/pc_check.py --build" % harness)
        return 2

    failed = 0
    for name, text in QUERIES:
        want_path = os.path.join(ROOT, "tests", "expected", name + ".txt")
        got, conf = run_harness(harness, a.model, text, a.timeout)
        if not os.path.exists(want_path):
            print("%-12s MISSING EXPECTED (%s)" % (name, want_path))
            failed += 1
            continue
        want = open(want_path, encoding="utf-8").read().rstrip("\n")
        got = got.rstrip("\n")     # the harness ends its RAW line with a newline
        if got == want:
            print("%-12s IDENTICAL  conf=%s  %d characters" % (name, conf, len(got)))
        else:
            failed += 1
            print("%-12s DIFFERS" % name)
            print("  expected: %r" % want[:160])
            print("  got:      %r" % got[:160])
    print("RESULT:", "ok" if failed == 0 else "%d problem(s)" % failed)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
