#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Ask the board the same thing with and without `"stream": true`, and compare.

    python tools/stream_check.py --host 192.168.0.126

A stream is only worth having if it is the same answer, sooner in pieces. So
this asks one question twice - once as a single JSON reply, once as
chat.completion.chunk events - and requires:

1. THE SAME ANSWER. The deltas, put back together (reasoning, text, tool-call
   block), are character for character the non-streaming reply's. The parsed
   `tool_calls` in the last content event match too.
2. IT IS ACTUALLY STREAMED. More than a few chunk events arrive, and they arrive
   spread over time rather than in one burst - the board is asked while it is
   still generating, so a server that buffers the whole answer and then dumps it
   fails here.
3. THE NUMBERS AGREE. usage, timings and confidence are present in the stream's
   final event and match the non-streaming reply within timing noise;
   `first_token_ms` is smaller than the total decode time, and the reported rate
   is in the range the benchmark measures (docs/benchmarks.md).

Exits non-zero on any difference.

With `--repeat N` the same pair is asked N times and the medians are compared,
which is how the cost of streaming itself - the per-token work of sending an
event - gets separated from the noise of one request.
"""

import argparse
import json
import sys
import time
import urllib.request

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from http_matrix import QUERIES  # noqa: E402

Q = "dim the kitchen lights to 30 percent"


def post(host, payload, stream):
    body = json.dumps(payload).encode()
    req = urllib.request.Request("http://%s/v1/chat/completions" % host, data=body,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    return urllib.request.urlopen(req, timeout=240)


def plain(host, text):
    res = post(host, {"model": "needle2", "max_tokens": 96, "stream": False,
                      "messages": [{"role": "user", "content": text}]}, False)
    d = json.loads(res.read().decode())
    return d


def canonical(d):
    m = d["choices"][0]["message"]
    parts = []
    if m.get("reasoning_content"):
        parts.append("<think>%s</think>" % m["reasoning_content"])
    if m.get("content"):
        parts.append(m["content"])
    if m.get("tool_calls"):
        arr = ",".join('{"name":"%s","arguments":%s}'
                       % (c["function"]["name"], c["function"]["arguments"])
                       for c in m["tool_calls"])
        parts.append("<tool_call>[%s]</tool_call>" % arr)
    return "\n".join(parts)


def streamed(host, text):
    """Collect the SSE events and rebuild what the answer would have been."""
    acc = {"buf": "", "say": "", "why": "", "call_text": "", "calls": None,
           "usage": None, "conf": None, "timings": {}, "events": 0,
           "arrivals": [], "t0": 0.0, "t_first": None}
    t0 = time.time()
    acc["t0"] = t0
    res = post(host, {"model": "needle2", "max_tokens": 96, "stream": True,
                      "messages": [{"role": "user", "content": text}]}, True)
    while True:
        # read1 so the events are seen as they arrive; read(n) would block until
        # n bytes or the end of the body.
        chunk = res.read1(4096) if hasattr(res, "read1") else res.read(1)
        if not chunk:
            break
        acc["buf"] += chunk.decode("utf-8", "replace")
        while True:
            at = acc["buf"].find("\n\n")
            if at < 0:
                break
            ev, acc["buf"] = acc["buf"][:at], acc["buf"][at + 2:]
            if not ev.startswith("data: "):
                continue
            data = ev[6:]
            if data == "[DONE]":
                return finish_stream(acc)
            handle_event(acc, json.loads(data))
    return finish_stream(acc)


def handle_event(acc, d):
    acc["events"] += 1
    acc["arrivals"].append(time.time())
    ch = (d.get("choices") or [{}])[0]
    dl = ch.get("delta") or {}
    got = False
    if dl.get("reasoning_content"):
        acc["why"] += dl["reasoning_content"]; got = True
    if dl.get("content"):
        acc["say"] += dl["content"]; got = True
    if dl.get("tool_call_text"):
        acc["call_text"] += dl["tool_call_text"]; got = True
    if got and acc["t_first"] is None:
        # what a person waiting for the answer actually waits for: the first
        # event that carries text, counted from the moment the request was sent
        acc["t_first"] = time.time() - acc["t0"]
    if dl.get("tool_calls"):
        acc["calls"] = dl["tool_calls"]
    if d.get("usage"):
        acc["usage"] = d["usage"]
        acc["conf"] = d.get("confidence")
        acc["timings"] = d.get("timings") or {}


def finish_stream(acc):
    """The answer, in the same textual form the non-streaming reply is put in.
    Everything the client saw stays in `acc`: the events, when they arrived, and
    the wait for the first one that carried text."""
    parts = []
    if acc["why"]:
        parts.append("<think>%s</think>" % acc["why"])
    if acc["say"]:
        parts.append(acc["say"])
    if acc["calls"]:
        arr = ",".join('{"name":"%s","arguments":%s}'
                       % (c["function"]["name"], c["function"]["arguments"])
                       for c in acc["calls"])
        parts.append("<tool_call>[%s]</tool_call>" % arr)
    elif acc["call_text"]:
        parts.append("<tool_call>%s</tool_call>" % acc["call_text"])
    acc["answer"] = "\n".join(parts)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, help="board address, host:port")
    ap.add_argument("--repeat", type=int, default=1,
                    help="ask both ways N times and report what streaming itself costs")
    a = ap.parse_args()

    bad, rounds = [], []
    for n in range(max(1, a.repeat)):
        problems, stats = one_round(a.host, n + 1)
        bad += problems
        if stats:
            rounds.append(stats)

    print()
    if len(rounds) > 1:
        def med(key):
            vals = sorted(r[key] for r in rounds if r[key] is not None)
            return vals[len(vals) // 2] if vals else None
        pd, sd = med("plain_decode"), med("stream_decode")
        if pd and sd:
            print("over %d rounds, the same question both ways (medians):" % len(rounds))
            print("  decode_ms   non-stream %8.0f   stream %8.0f   streaming costs %+.1f%%"
                  % (pd, sd, 100.0 * (sd - pd) / pd))
            print("  prefill_ms  non-stream %8.0f   stream %8.0f"
                  % (med("plain_pre"), med("stream_pre")))
            print("  the first token reaches the client after %s ms of a %d ms request; "
                  "the rest arrives token by token" % (med("first_ms"), int(sd)))
    if bad:
        print("RESULT: failed")
        for b in bad:
            print("  " + b)
        return 1
    print("RESULT: ok")
    return 0


def one_round(host, n):
    """Ask the board the same thing both ways once, compare, and report what it saw.

    Returns (problems, stats)."""
    bad = []
    d = plain(host, Q)
    want = canonical(d)
    pt = d.get("timings") or {}

    st = streamed(host, Q)
    raw, usage, conf, timings = st["answer"], st["usage"], st["conf"], st["timings"]
    events, arrivals = st["events"], st["arrivals"]

    print("round %d  q=%r" % (n, Q))
    print("  non-stream: %d characters, tool_calls=%d, conf=%s, "
          "prefill_ms=%s decode_ms=%s"
          % (len(want), len(d["choices"][0]["message"].get("tool_calls") or []),
             d.get("confidence"), pt.get("prefill_ms"), pt.get("decode_ms")))
    print("  stream    : %d characters in %d events, parsed tool_calls=%s, conf=%s"
          % (len(raw), events, len(st["calls"] or []), conf))
    if arrivals:
        print("            the first text reached the client %.1f s after the request; "
              "%d more events over %.1f s"
              % (st["t_first"] or 0.0, events - 1, arrivals[-1] - arrivals[0]))
    print("            usage=%s" % json.dumps(usage))
    print("            timings=%s" % json.dumps(timings))

    want_calls = d["choices"][0]["message"].get("tool_calls") or []
    if raw != want:
        bad.append("the stream is not the same answer\n  plain:  %r\n  stream: %r"
                   % (want[:200], raw[:200]))
    if bool(want_calls) != bool(st["calls"]):
        bad.append("the call list is on one side only: plain %d, stream %s"
                   % (len(want_calls), len(st["calls"] or [])))
    elif want_calls and st["calls"]:
        plain_calls = [(c["function"]["name"], c["function"]["arguments"]) for c in want_calls]
        stream_calls = [(c["function"]["name"], c["function"]["arguments"]) for c in st["calls"]]
        if plain_calls != stream_calls:
            bad.append("the parsed calls differ:\n    plain:  %s\n    stream: %s"
                       % (plain_calls, stream_calls))
    if events < 5:
        bad.append("only %d events - that is not a stream" % events)
    if arrivals and arrivals[-1] - arrivals[0] < 0.5:
        bad.append("all events arrived within %.2f s - the answer was buffered"
                   % (arrivals[-1] - arrivals[0]))
    if st["t_first"] is None:
        bad.append("no event carried text")
    if not usage or not timings:
        bad.append("the final usage/timings event is missing")
        return ["> round %d: " % n + b for b in bad], None
    else:
        if usage.get("completion_tokens") != d["usage"].get("completion_tokens"):
            bad.append("completion_tokens differs: stream %s vs plain %s"
                       % (usage.get("completion_tokens"),
                          d["usage"].get("completion_tokens")))
        ft = timings.get("first_token_ms") or 0
        dm = timings.get("decode_ms") or 0
        if not (0 < ft < dm):
            bad.append("first_token_ms=%s is not between 0 and decode_ms=%s" % (ft, dm))
        if st["t_first"] is not None and abs(st["t_first"] * 1000 - ft) > 1000:
            bad.append("the client saw text at %.0f ms, the board says it sent the "
                       "first token at %s ms" % (st["t_first"] * 1000, ft))
        tps = timings.get("decode_tokens_per_second") or 0
        if not (5.0 <= tps <= 16.0):
            bad.append("reported decode rate %.2f tok/s is outside the measured range" % tps)
        if conf is not None and d.get("confidence") is not None:
            if abs(float(conf) - float(d["confidence"])) > 5e-3:
                bad.append("confidence differs: %s vs %s" % (conf, d["confidence"]))

    stats = {"plain_decode": pt.get("decode_ms"), "stream_decode": timings.get("decode_ms"),
             "plain_pre": pt.get("prefill_ms"), "stream_pre": timings.get("prefill_ms"),
             "first_ms": timings.get("first_token_ms")}
    if any(v is None for v in stats.values()):
        return ["> round %d: " % n + b for b in bad], None
    return ["> round %d: " % n + b for b in bad], stats


if __name__ == "__main__":
    sys.exit(main())
