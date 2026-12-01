#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Ask the PC harness and the board the same questions and compare the answers
character for character.

    python tools/pc_board_parity.py --host 192.168.0.126:8080

The PC side is `needle_host` (the same C engine, one thread, portable C only);
the board side is the HTTP server's reconstructed token stream: reasoning content
wrapped back into its tags, tool calls back into their JSON. Text, reasoning and
tool arguments have to match exactly; `confidence` and the timings are printed
but not compared, because docs/accuracy.md shows those are the parts that
legitimately differ between a fused and an unfused build.

Exits non-zero on any difference, which is what makes it usable as the
correctness gate for a change to the engine.
"""

import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from http_matrix import QUERIES, get  # noqa: E402


def pc_answer(harness, model, text, timeout):
    out = subprocess.run([harness, model, text], capture_output=True,
                         text=True, timeout=timeout).stdout
    m = re.search(r"^RAW (.*)$", out, re.S | re.M)
    if m is None:
        raise RuntimeError("no RAW block in harness output:\n" + out)
    c = re.search(r"^CONF ([0-9.]+)", out, re.M)
    return m.group(1), (c.group(1) if c else "?")


def board_answer(answer):
    """Rebuild what the model emitted from the API's fields."""
    msg = answer["choices"][0]["message"]
    parts = []
    if msg.get("reasoning_content"):
        parts.append("<think>%s</think>" % msg["reasoning_content"])
    if msg.get("tool_calls"):
        calls = [{"name": c["function"]["name"],
                  "arguments": json.loads(c["function"]["arguments"])}
                 for c in msg["tool_calls"]]
        parts.append("<tool_call>%s</tool_call>"
                     % json.dumps(calls, separators=(",", ":"), ensure_ascii=False))
    if msg.get("content"):
        parts.append(msg["content"])
    return "\n".join(parts)


def normalise(text):
    return re.sub(r"\s+", " ", text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.0.126:8080")
    ap.add_argument("--harness", default="build-host/needle_host.exe")
    ap.add_argument("--model", default="models/needle2.cact")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()

    if not os.path.exists(args.harness):
        print("no harness at %s - build it first:\n  cmake -S host -B "
              "build-host && cmake --build build-host" % args.harness)
        return 2

    bad = 0
    for name, text in QUERIES:
        try:
            pc, pc_conf = pc_answer(args.harness, args.model, text, args.timeout)
        except Exception as exc:
            print("%-10s PC FAILED %s" % (name, exc))
            bad += 1
            continue
        try:
            ans = get(args.host, "/v1/chat/completions",
                      {"model": "needle2", "max_tokens": args.max_tokens,
                       "messages": [{"role": "user", "content": text}]},
                      timeout=args.timeout + 30)
            board = board_answer(ans)
        except Exception as exc:
            print("%-10s board FAILED %s" % (name, exc))
            bad += 1
            continue

        a, b = normalise(pc), normalise(board)
        print("%-10s pc_chars=%d board_chars=%d %s"
              % (name, len(a), len(b), "IDENTICAL" if a == b else "DIFFERS"))
        if a != b:
            bad += 1
            print("  PC   : %s" % a)
            print("  BOARD: %s" % b)
        print("           conf pc=%s board=%s" % (pc_conf, ans.get("confidence")))

    print("RESULT: %s" % ("token-for-token identical" if bad == 0
                          else "%d problem(s)" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
