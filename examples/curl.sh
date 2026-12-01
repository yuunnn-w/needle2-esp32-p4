#!/usr/bin/env bash
# The endpoints, with curl - including the same question asked with
# `"stream": true`. Point it at the board the firmware printed:
#
#   BOARD=192.168.0.126:8080 examples/curl.sh
#
# Output is pretty-printed when a usable python is around, and raw otherwise.
set -euo pipefail
BOARD="${BOARD:-127.0.0.1:8080}"
HOST="${BOARD%%:*}"
PORT="${BOARD##*:}"
SECOND="$HOST:$((PORT + 1))"      # the second lane, when the board runs two

# The first interpreter here that actually runs: `python3` is a stub that does
# nothing on some Windows installs.
PY=""
for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "print(1)" >/dev/null 2>&1; then
        PY="$cand"
        break
    fi
done

pretty() {
    if [ -n "$PY" ]; then
        "$PY" -m json.tool
    else
        cat
        echo            # curl's output has no trailing newline of its own
    fi
}

ask() {   # ask() <host:port> <text>
    curl -sS --max-time 90 "http://$1/v1/chat/completions" \
         -H 'Content-Type: application/json' \
         -d "{
               \"model\": \"needle2\",
               \"max_tokens\": 96,
               \"messages\": [
                 {\"role\": \"user\", \"content\": \"$2\"}
               ]
             }"
}

echo "--- GET /health"
curl -sS --max-time 20 "http://${BOARD}/health" | pretty

echo "--- GET /v1/models"
curl -sS --max-time 20 "http://${BOARD}/v1/models" | pretty

echo "--- POST /v1/chat/completions"
ask "$BOARD" "dim the kitchen lights to 30 percent" | pretty

# A request on each port at the same time. With two model instances resident
# (NEEDLE_SESSIONS=2, the default) these are served side by side, one core
# each; with one instance the second one queues behind the first.
echo "--- two clients at once: $BOARD and $SECOND"
if [ "${SKIP_CONCURRENT:-0}" != "1" ]; then
    T0=$(date +%s)
    ask "$BOARD" "dim the kitchen lights to 30 percent" | pretty &
    ask "$SECOND" "turn off the bathroom lights and set the living room to 45 percent" | pretty &
    wait
    echo "both answered in $(( $(date +%s) - T0 )) s"
fi

# The same request asked with "stream": true. -N stops curl from buffering, so
# the events print as they arrive; each answer is a run of `data:` lines ending
# with [DONE]. The parts are shown here as they come off the wire, unmodified.
echo "--- POST /v1/chat/completions, streamed"
curl -sSN --max-time 90 "http://${BOARD}/v1/chat/completions" \
     -H 'Content-Type: application/json' \
     -d '{
           "model": "needle2",
           "max_tokens": 96,
           "stream": true,
           "messages": [
             {"role": "user", "content": "dim the kitchen lights to 30 percent"}
           ]
         }' \
  | sed -n 's/^data: /  chunk: /p' | sed -n '1,8p;$p'

# One conversation in two requests, on one port. The second request carries the
# first one's answer back as the assistant turn, so that port starts from the
# tokens it already decoded instead of running them again - the number it skipped
# is usage.prompt_tokens_details.cached_tokens. Needs python3 to pass the first
# answer through; SKIP_CONVERSATION=1 leaves this out.
echo "--- second turn of one conversation: $BOARD"
if [ "${SKIP_CONVERSATION:-0}" != "1" ] && [ -n "$PY" ]; then
    BOARD=$BOARD "$PY" - <<'PY'
import json, os, urllib.request

board = os.environ["BOARD"]
q1 = "turn off the bathroom lights"


def ask(messages):
    body = json.dumps({"model": "needle2", "max_tokens": 96,
                       "messages": messages}).encode()
    req = urllib.request.Request("http://%s/v1/chat/completions" % board,
                                 data=body,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    return json.loads(urllib.request.urlopen(req, timeout=120).read().decode())


first = ask([{"role": "user", "content": q1}])
m = first["choices"][0]["message"]
print("turn 1: %s" % json.dumps(m.get("tool_calls") or m.get("content")))

answer = {"role": "assistant", "content": m.get("content")}
for key in ("reasoning_content", "tool_calls"):
    if m.get(key):
        answer[key] = m[key]

again = ask([{"role": "user", "content": q1}, answer,
             {"role": "user", "content": "and the kitchen lights to 30 percent"}])
mm = again["choices"][0]["message"]
print("turn 2: %s" % json.dumps(mm.get("tool_calls") or mm.get("content")))
print("turn 2 reused %s of %s prompt tokens, prefill %s ms"
      % (again["usage"].get("prompt_tokens_details", {}).get("cached_tokens"),
         again["usage"].get("prompt_tokens"),
         again["timings"].get("prefill_ms")))
PY
fi
