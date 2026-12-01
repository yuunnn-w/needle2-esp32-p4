#!/usr/bin/env python3
"""Talk to the board's inference server the way you would talk to OpenAI.

  python3 examples/chat.py --host 192.168.1.20:8080 "dim the kitchen lights to 30 percent"
  python3 examples/chat.py --host 192.168.1.20:8080 --chat

Prints the answer, the reasoning block if the model produced one, and the tool
calls it requested. With --chat each line is another turn of one conversation:
the earlier turns and the answers to them are sent back along with the new one,
and the port reuses the tokens it already decoded for them instead of running
them again, which the last line of each reply reports as `reused`.

No dependencies beyond the standard library.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request


def post(base: str, path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def assistant_turn(msg: dict) -> dict:
    """A reply back in the shape a client keeps it in. The board matches this
    against what it already decoded, so the tokens of an answer it wrote are not
    run a second time."""
    out = {"role": "assistant", "content": msg.get("content")}
    for key in ("reasoning_content", "tool_calls"):
        if msg.get(key):
            out[key] = msg[key]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1:8080", help="board address, host:port")
    ap.add_argument("--model", default="needle2")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--chat", action="store_true",
                    help="keep one conversation going, one line per turn")
    ap.add_argument("query", nargs="?", help="what to ask the device")
    args = ap.parse_args()

    base = args.host if "://" in args.host else "http://" + args.host

    try:
        health = json.loads(urllib.request.urlopen(base + "/health", timeout=10).read())
    except (urllib.error.URLError, TimeoutError) as e:
        print(f"board not reachable at {base}: {e}", file=sys.stderr)
        return 2
    print(f"board status: {health.get('status')}  model: {health.get('model')}  "
          f"ip: {health.get('ip')}")

    def ask(messages: list) -> dict:
        out = post(base, "/v1/chat/completions", {
            "model": args.model,
            "max_tokens": args.max_tokens,
            "messages": messages,
        })
        choice = out["choices"][0]
        msg = choice["message"]
        if msg.get("reasoning_content"):
            print("\nreasoning:")
            print(msg["reasoning_content"])
        if msg.get("content"):
            print("\ncontent:")
            print(msg["content"])
        for call in msg.get("tool_calls") or []:
            fn = call["function"]
            print(f"\ntool_call: {fn['name']} {fn['arguments']}")
        used = out.get("usage") or {}
        reused = (used.get("prompt_tokens_details") or {}).get("cached_tokens")
        tail = f"  reused: {reused}/{used.get('prompt_tokens')} prompt tokens" if reused else ""
        print(f"\nfinish_reason: {choice['finish_reason']}  "
              f"confidence: {out.get('confidence')}  usage: {used}")
        print(f"timings: {out.get('timings')}{tail}")
        return msg

    if not args.chat:
        if not args.query:
            print("give a request, or --chat", file=sys.stderr)
            return 2
        ask([{"role": "user", "content": args.query}])
        return 0

    messages = []
    if args.query:
        messages.append({"role": "user", "content": args.query})
    print("one request per line; an empty line ends the conversation")
    while True:
        while not messages or messages[-1]["role"] == "assistant":
            try:
                line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                return 0
            if not line:
                return 0
            messages.append({"role": "user", "content": line})
        try:
            answer = ask(messages)
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"request failed: {e}", file=sys.stderr)
            return 1
        messages.append(assistant_turn(answer))


if __name__ == "__main__":
    sys.exit(main())
