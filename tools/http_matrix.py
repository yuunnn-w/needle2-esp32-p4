#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Run the same set of requests against the board several times and report
whether the answers are identical and whether the heap is stable.

    python tools/http_matrix.py --host 192.168.0.126:8080
    python tools/http_matrix.py --rounds 5

This is how docs/evidence/http_*.txt is produced: one line per request with a
hash of everything the model generated, then the three API edges the README
describes (a 64-token cap, a request with no user message, an unknown path),
15 repeated reads of /health and /v1/models, and /health before and after the
whole run. It exits non-zero if any request fails, if the same query gives a
different answer on a later round, if those edges answer something other than
400 / 404 / finish_reason=length, if a repeated read differs, or if free heap
drops more than --max-heap-drop bytes between the first and last health check (a
little drift is normal: the HTTP server and its JSON buffers are not exactly the
same size for every answer length). The last read waits two seconds first - a
request that has just finished still has buffers on their way back to the heap,
and counting those would call a finished request a leak.
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request

QUERIES = [
    ("kitchen-30", "dim the kitchen lights to 30 percent"),
    ("kitchen-80", "make the kitchen lights 80"),
    ("two-calls", "turn off the bathroom lights and set the living room to 45 percent"),
]


def rpc(host, path, payload=None, timeout=90, method=None):
    url = "http://%s%s" % (host, path)
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
                                headers={"Content-Type": "application/json"},
                                method=method or ("POST" if payload else "GET"))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode())


def get(host, path, payload=None, timeout=90):
    return rpc(host, path, payload, timeout)[1]


def fingerprint(answer):
    """Everything the model produced, as one hash: text, reasoning, tool calls."""
    choice = answer["choices"][0]
    msg = choice["message"]
    parts = [
        choice.get("finish_reason") or "",
        json.dumps(msg.get("content"), sort_keys=True),
        json.dumps(msg.get("reasoning_content"), sort_keys=True),
        json.dumps(msg.get("tool_calls"), sort_keys=True),
    ]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def health_line(h):
    return ("health: internal_free=%s largest_internal_block=%s psram_free=%s "
            "clock=%s" % (h.get("internal_free"), h.get("largest_internal_block"),
                          h.get("psram_free"), h.get("clock")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.0.126:8080")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--max-heap-drop", type=int, default=4096)
    args = ap.parse_args()

    first = get(args.host, "/health", timeout=20)
    print(health_line(first))

    seen = {}
    bad = 0
    for rnd in range(1, args.rounds + 1):
        for name, text in QUERIES:
            try:
                ans = get(args.host, "/v1/chat/completions",
                          {"model": "needle2", "max_tokens": args.max_tokens,
                           "messages": [{"role": "user", "content": text}]})
            except Exception as exc:
                print("round %d %-10s FAILED %s" % (rnd, name, exc))
                bad += 1
                continue
            usage = ans.get("usage", {})
            timings = ans.get("timings", {})
            msg = ans["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            fp = fingerprint(ans)
            print("round %d %-10s tokens=%-3s decode_ms=%-5s conf=%s calls=%d %s"
                  % (rnd, name, usage.get("completion_tokens"),
                     timings.get("decode_ms"), ans.get("confidence"), len(calls), fp))
            prev = seen.setdefault(name, fp)
            if prev != fp:
                print("   MISMATCH vs round 1: %s" % prev)
                bad += 1

    # The three things the README claims about the API's edges.
    two_calls = dict(QUERIES)["two-calls"]
    trunc = get(args.host, "/v1/chat/completions",
                {"model": "needle2", "max_tokens": 64,
                 "messages": [{"role": "user", "content": two_calls}]})
    t_choice = trunc["choices"][0]
    print("truncated  max_tokens=64 finish_reason=%s calls=%d conf=%s"
          % (t_choice.get("finish_reason"),
             len(t_choice["message"].get("tool_calls") or []),
             trunc.get("confidence")))
    if t_choice.get("finish_reason") != "length" or t_choice["message"].get("tool_calls"):
        print("   UNEXPECTED: a 64-token cap should end the turn at 'length'")
        bad += 1

    for label, path, payload, want in [
        ("no user message", "/v1/chat/completions", {"model": "needle2"}, 400),
        ("unknown path", "/v1/nonsense", None, 404),
    ]:
        try:
            status, _ = rpc(args.host, path, payload, timeout=20)
        except urllib.error.HTTPError as exc:
            status = exc.code
        except Exception as exc:
            status = "error: %s" % exc
        print("%-16s -> %s (want %s)" % (label, status, want))
        if status != want:
            bad += 1

    # Repeated reads must not drift the heap. /v1/models carries a wall-clock
    # `created` field, so it is compared with that field removed; /health numbers
    # are compared exactly, and the spread across the reads is what matters -
    # a server that leaks loses bytes monotonically instead of wobbling.
    frees = []
    models_seen = set()
    for _ in range(15):
        h = get(args.host, "/health", timeout=20)
        m = get(args.host, "/v1/models", timeout=20)
        frees.append(h["internal_free"])
        models_seen.add(json.dumps({k: v for k, v in m.items() if k != "created"},
                                  sort_keys=True))
    spread = max(frees) - min(frees)
    print("15x GET /health: internal_free min=%d max=%d spread=%d"
          % (min(frees), max(frees), spread))
    print("15x GET /v1/models: %s" % ("identical" if len(models_seen) == 1
                                      else "%d variants" % len(models_seen)))
    if spread > args.max_heap_drop or len(models_seen) != 1:
        bad += 1

    # Give the server a moment to hand back what the last request was still
    # holding; reading the heap in that moment reports a finished request as a
    # leak. Verified separately: the same port reads its earlier figure again a
    # few seconds later.
    time.sleep(2)
    last = get(args.host, "/health", timeout=20)
    print(health_line(last))
    drop = (first.get("internal_free") or 0) - (last.get("internal_free") or 0)
    print("internal_free change over %d rounds: %d bytes" % (args.rounds, drop))
    if drop > args.max_heap_drop:
        print("LEAK: more than --max-heap-drop")
        bad += 1

    print("RESULT: %s" % ("stable" if bad == 0 else "%d problem(s)" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
