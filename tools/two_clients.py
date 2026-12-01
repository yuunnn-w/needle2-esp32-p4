#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Ask the board the same thing on both ports, at the same time, and check what
comes back.

    python tools/two_clients.py --host 192.168.0.126
    python tools/two_clients.py --host 192.168.0.126 --scenario prefill

Every scenario is measured twice: the same requests run one after the other
first, then released together, one per port. The two numbers are the pair that
answers the only question that matters about a two-lane server - what a second
client actually saves - and the difference between them is not a guess about
scheduling, it is wall time on the LAN.

What has to hold, and what the script fails on:

1. LANE IDENTITY. The same request on both ports must give the same answer,
   token for token - same text, same tool calls, same confidence. The second
   model instance is opened over the same weights and given the first one's
   primed prefix by copy (nd_model_state_save/load), so a difference here would
   mean the copy is wrong, not the scheduler.

2. TWO CLIENTS AT ONCE. Two requests released together must finish faster than
   the same two run one after the other, and each one's own numbers - which
   come from the board's JSON, not from this client's clock - must be the same
   request in both modes. A pair that only queues fails.

3. PREFILL BESIDE DECODE. One request with a long prompt (its cost is mostly
   prefill) beside one with a short prompt (all decode). A server that can only
   queue work makes the short one wait for the long one's 20 s of prefill; a
   server with two sessions does not.

The per-request numbers are the board's own prefill_ms / decode_ms / usage, so
they are the same numbers /health and the README quote. Exits non-zero on a
failed request, a differing answer, a changed answer between the two modes, or a
pair that shows no overlap.
"""

import argparse
import hashlib
import json
import sys
import threading
import time
import urllib.request

SHORT = "dim the kitchen lights to 30 percent"
BALANCED = "turn off the bathroom lights and set the living room to 45 percent"
# ~140 prompt tokens of scene-setting before the request, so this one is paid for
# in prefill: the half of the workload a second client can hide behind. Sized to
# stay inside the model's 256-position window (the tool prefix pins 105 of them),
# because a prompt past the window is a stress case, not something a client sends.
LONG = (
    "Before the request, some context about the room so the answer has something "
    "to work with. The kitchen has four lights: the ceiling fixture, two "
    "under-cabinet strips, and a small lamp over the table. The household rule is "
    "that evening light in the kitchen stays below half brightness, and that the "
    "table lamp is the only light that goes above 80 percent. The living room is "
    "separate and has two lights, the bathroom has one. With that in mind: turn "
    "off the bathroom lights and set the living room to 45 percent"
)

_ERR = "_error"          # set on a response dict when the request itself failed

SCENARIOS = {
    "identity": {
        "title": "the same request on both lanes, one at a time",
        "queries": [SHORT, SHORT],
        "note": "two model instances must answer identically",
    },
    "balanced": {
        "title": "two clients wanting the same amount of work",
        "queries": [BALANCED, BALANCED],
        "note": "both lanes busy to the end: this is the aggregate rate",
    },
    "prefill": {
        "title": "a long prompt being prefilled beside a short request",
        "queries": [LONG, SHORT],
        "note": "prefill of one request while the other decodes",
    },
}


def chat(host, port, text, max_tokens):
    url = "http://%s:%d/v1/chat/completions" % (host, port)
    body = json.dumps({
        "model": "needle2",
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": text}],
    }).encode()
    req = urllib.request.Request(url, data=body,
                                headers={"Content-Type": "application/json"},
                                method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=240) as resp:
        raw = resp.read().decode()
    ans = json.loads(raw)
    ans["_port"] = port
    return ans, time.time() - t0


def health(host, port):
    with urllib.request.urlopen("http://%s:%d/health" % (host, port), timeout=20) as r:
        return json.loads(r.read().decode())


def fingerprint(ans):
    """Everything the model produced, as one hash: text, reasoning, tool calls."""
    if _ERR in ans:
        return "request-failed:" + ans[_ERR]
    choice = ans["choices"][0]
    msg = choice["message"]
    parts = [
        choice.get("finish_reason") or "",
        json.dumps(msg.get("content"), sort_keys=True),
        json.dumps(msg.get("reasoning_content"), sort_keys=True),
        json.dumps(msg.get("tool_calls"), sort_keys=True),
    ]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def usage(ans):
    if _ERR in ans:
        return (0, 0, 0.0, 0.0)
    u = ans.get("usage", {})
    t = ans.get("timings", {})
    return (int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0),
            float(t.get("prefill_ms") or 0.0), float(t.get("decode_ms") or 0.0))


def show(label, ans, wall):
    if _ERR in ans:
        return "%-14s port=%-5d REQUEST FAILED: %s" % (label, ans["_port"], ans[_ERR])
    p, c, pm, dm = usage(ans)
    per = (dm / c) if c else 0.0
    return ("%-14s port=%-5d prompt=%-3d gen=%-3d prefill_ms=%-7.0f decode_ms=%-7.0f "
            "ms/token=%-5.0f client_s=%-5.1f conf=%-6s %s"
            % (label, ans["_port"], p, c, pm, dm, per, wall, ans.get("confidence"),
               fingerprint(ans)))


def run_concurrent(host, ports, queries, max_tokens):
    out = {}
    barrier = threading.Barrier(len(ports))

    def work(port, text):
        barrier.wait()                     # both threads leave on the same tick
        try:
            ans, wall = chat(host, port, text, max_tokens)
        except Exception as exc:          # a dropped connection is a result too
            out[port] = ({_ERR: str(exc), "_port": port}, 0.0)
            return
        out[port] = (ans, wall)

    threads = [threading.Thread(target=work, args=(p, q)) for p, q in zip(ports, queries)]
    t0 = time.time()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return time.time() - t0, out


def totals(results):
    gen = sum(usage(a)[1] for a, _ in results.values())
    prompt = sum(usage(a)[0] for a, _ in results.values())
    return gen, prompt


def scenario(host, ports, key, max_tokens):
    sc = SCENARIOS[key]
    bad = 0
    print()
    print("== %s (%s) ==" % (sc["title"], sc["note"]))

    print("one after the other:")
    seq = {}
    seq_wall = 0.0
    for port, text in zip(ports, queries_of(key)):
        ans, wall = chat(host, port, text, max_tokens)
        seq[port] = (ans, wall)
        seq_wall += wall
        print("  %s" % show("sequential", ans, wall))
    g_seq, _ = totals(seq)
    print("  wall=%.1f s tokens=%d aggregate_tps=%.2f" % (seq_wall, g_seq, g_seq / seq_wall))

    print("at the same time:")
    span, pair = run_concurrent(host, ports, queries_of(key), max_tokens)
    for port in ports:
        print("  %s" % show("concurrent", *pair[port]))
    g_con, _ = totals(pair)
    print("  wall=%.1f s tokens=%d aggregate_tps=%.2f gain=x%.2f"
          % (span, g_con, g_con / span, (g_con / span) / (g_seq / seq_wall)))

    for port in ports:
        if fingerprint(pair[port][0]) != fingerprint(seq[port][0]):
            print("  port %d answered differently in the two modes" % port)
            bad += 1
    if key == "identity":
        a, b = (fingerprint(pair[p][0]) for p in ports)
        print("  same request, two model instances: %s vs %s -> %s"
              % (a, b, "identical" if a == b else "DIFFERENT"))
        if a != b:
            bad += 1
    if key == "prefill":
        # The point of this scenario is not the pair's total - one request is
        # seven times the size of the other - it is that the short request is
        # not made to wait for the long one.
        quickest = min(pair[p][1] for p in ports)
        longest = max(seq[p][1] for p in ports)
        print("  shortest client %.1f s while the longest request alone takes %.1f s"
              % (quickest, longest))
        if quickest > 0.5 * longest:
            print("  the short request was queued behind the long one")
            bad += 1
    elif span >= 0.95 * seq_wall:
        print("  no overlap: the pair took as long as the two run in sequence")
        bad += 1
    return bad


def queries_of(key):
    return SCENARIOS[key]["queries"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.0.126")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--scenario", default="all",
                    help="identity | balanced | prefill | all")
    args = ap.parse_args()

    ports = [args.port, args.port + 1]
    bad = 0

    print("== what the board says about itself ==")
    for port in ports:
        try:
            h = health(args.host, port)
        except Exception as exc:
            print("port %d: /health failed: %s" % (port, exc))
            return 1
        print("port %d: status=%s model_instances=%s http_lanes=%s internal_free=%s "
              "psram_free=%s" % (port, h.get("status"), h.get("model_instances"),
                                 h.get("http_lanes"), h.get("internal_free"),
                                 h.get("psram_free")))
        if h.get("model_instances", 0) < 2:
            print("the board is running one model instance: two clients would queue, "
                  "not run together (!sessions 2, or NEEDLE_SESSIONS=2)")
            return 1

    keys = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    for key in keys:
        bad += scenario(args.host, ports, key, args.max_tokens)

    print()
    print("RESULT: %s" % ("ok" if bad == 0 else "%d problem(s)" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
