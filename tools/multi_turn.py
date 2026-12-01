#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Send a conversation to the board in more than one request, and check what a
lane remembers between them.

    python tools/multi_turn.py --host 192.168.0.126

A port keeps the tokens it has already decoded, so a second request that repeats
the earlier turns of a conversation should pay only for what is new. This script
measures that over HTTP:

1. WHAT IT SAVES. The second request reports
   usage.prompt_tokens_details.cached_tokens: how many of its prompt tokens the
   lane took from what it had already decoded instead of running them again.
   prefill_ms follows the same tokens, so a second request that re-decodes the
   whole conversation fails this check.

2. THE ANSWER IS STILL THE MODEL'S. The follow-up turn gets a real answer with a
   real confidence, and the plain request that comes afterwards gets exactly the
   answer it got before the conversation existed. A lane that mixes up two
   conversations fails.

3. A CLIENT THAT REWROTE AN EARLIER ANSWER. If an assistant turn comes back
   changed, the remembered tokens belong to a different conversation, and the
   request has to fall back to decoding and still answer. Reuse is allowed to
   miss; wrong output is not.

Whether continuing from remembered tokens means the same thing to the model as
decoding those tokens in one piece is not checked here - the two requests do not
carry the same token ids, because the tokens a model produced are not always the
tokens the same text encodes to. The board answers that question itself with
`!convcheck`, which runs the same ids both ways and compares the answers.

Exits non-zero if a request fails, nothing is reused on the second request, the
reused request is not clearly cheaper, or a plain request changes after a
conversation ran on the same port.
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request

TURN1 = "turn off the bathroom lights"
TURN2 = "now set the kitchen lights to 30 percent"

_ERR = "_error"


def chat(host, port, messages, max_tokens):
    url = "http://%s:%d/v1/chat/completions" % (host, port)
    body = json.dumps({
        "model": "needle2",
        "max_tokens": max_tokens,
        "messages": messages,
    }).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            raw = resp.read().decode()
        ans = json.loads(raw)
    except urllib.error.HTTPError as e:
        ans = {_ERR: "%s %s" % (e.code, e.read().decode()[:200])}
    except Exception as e:                                    # noqa: BLE001
        ans = {_ERR: repr(e)}
    ans["_port"] = port
    return ans, time.time() - t0


def asst_message(ans):
    """The assistant turn of a reply, in the shape a client would send back."""
    msg = ans["choices"][0]["message"]
    out = {"role": "assistant"}
    for k in ("content", "reasoning_content", "tool_calls"):
        if msg.get(k) is not None:
            out[k] = msg[k]
    return out


def fingerprint(ans):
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


def stats(ans):
    u = ans.get("usage", {})
    t = ans.get("timings", {})
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    return (int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0),
            int(cached or 0), float(t.get("prefill_ms") or 0.0),
            float(t.get("decode_ms") or 0.0))


def show(label, ans, wall):
    if _ERR in ans:
        return "%-22s port=%-5d REQUEST FAILED: %s" % (label, ans["_port"], ans[_ERR])
    p, c, cached, pm, dm = stats(ans)
    return ("%-22s port=%-5d prompt=%-3d gen=%-3d cached=%-3d prefill_ms=%-7.0f "
            "decode_ms=%-7.0f client_s=%-5.1f conf=%-6s %s"
            % (label, ans["_port"], p, c, cached, pm, dm, wall,
               ans.get("confidence"), fingerprint(ans)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", required=True)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--port", type=int, default=8080, help="the lane that keeps state")
    ap.add_argument("--cold-port", type=int, default=8081,
                    help="the lane asked to decode the same conversation from scratch")
    a = ap.parse_args()

    failed = []

    def need(cond, what):
        if not cond:
            failed.append(what)

    print("conversation: %r then %r" % (TURN1, TURN2))
    print()

    # 1. First turn on the state-keeping lane.
    r1, w1 = chat(a.host, a.port, [{"role": "user", "content": TURN1}], a.max_tokens)
    print(show("turn 1", r1, w1))
    need(_ERR not in r1, "the first turn failed")
    if _ERR in r1:
        print("\nRESULT: failed\n  " + "\n  ".join(failed))
        return 1
    base = stats(r1)

    # 2. Same lane, second turn, with the first turn and its answer sent back.
    msgs = [{"role": "user", "content": TURN1}, asst_message(r1),
            {"role": "user", "content": TURN2}]
    r2, w2 = chat(a.host, a.port, msgs, a.max_tokens)
    print(show("turn 2 (reused)", r2, w2))
    need(_ERR not in r2, "the second turn failed")

    # 3. The other lane, the whole conversation at once, nothing remembered.
    rc, wc = chat(a.host, a.cold_port, msgs, a.max_tokens)
    print(show("turn 2 (cold)", rc, wc))
    need(_ERR not in rc, "the cold run failed")

    if _ERR not in r2 and _ERR not in rc:
        s2, sc = stats(r2), stats(rc)
        print()
        print("reused: prompt=%d cached=%d prefill=%.0f ms" % (s2[0], s2[2], s2[3]))
        print("cold:   prompt=%d cached=%d prefill=%.0f ms" % (sc[0], sc[2], sc[3]))
        print("answers: reused=%s cold=%s (the cold lane re-tokenises the quoted"
              % (fingerprint(r2), fingerprint(rc)))
        print("         answer, so these ids are not the same - see !convcheck)")
        print()
        need(s2[2] >= base[0], "nothing was reused: cached=%d, the first turn alone "
                               "was %d tokens" % (s2[2], base[0]))
        need(s2[3] < sc[3] / 2.0, "the reused request did not get cheaper: "
                                  "%.0f ms vs %.0f ms" % (s2[3], sc[3]))
        need(s2[1] > 0, "the reused request produced no answer")

    # 4. A client that rewrote the earlier answer: the lane has to fall back.
    rewritten = [{"role": "user", "content": TURN1},
                 {"role": "assistant", "content": "The bathroom lights are off."},
                 {"role": "user", "content": TURN2}]
    r3, w3 = chat(a.host, a.port, rewritten, a.max_tokens)
    print(show("turn 2 (rewritten)", r3, w3))
    need(_ERR not in r3, "the rewritten-history request failed")
    if _ERR not in r3:
        s3 = stats(r3)
        need(s3[2] == 0, "the rewritten history was reused anyway: cached=%d" % s3[2])

    # 5. The lane still answers an ordinary single-turn request correctly.
    r4, w4 = chat(a.host, a.port, [{"role": "user", "content": TURN1}], a.max_tokens)
    print(show("turn 1 again", r4, w4))
    need(_ERR not in r4, "a plain request after a conversation failed")
    need(fingerprint(r4) == fingerprint(r1),
         "a plain request changed after the conversation: %s vs %s"
         % (fingerprint(r1), fingerprint(r4)))

    print()
    if failed:
        print("RESULT: failed")
        for f in failed:
            print("  " + f)
        return 1
    print("RESULT: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
