# Changelog

[English](CHANGELOG.md) · [简体中文](CHANGELOG.zh-CN.md)

Version numbers are the ones the firmware reports: the boot banner (`app x.y.z`), `GET /health` → `app_version`, and `GET /v1/models`. The number lives in the `VERSION` file, and the release tag is `vx.y.z`.

## 0.2.1 - 2026-12-01

The page gets what you need to keep using it: a way to start over, a picture of how much of the model's window the conversation is taking, and rates in tokens per second.

- `GET /` has a **New conversation** button. It drops the turns above from what the page sends and resets the panel; the port still holds what it decoded, so a question that repeats an earlier one can still be continued from it.
- `GET /v1/models` now reports `context: {"positions": 256, "prefix_positions": 105}` - the two numbers a client needs in order to say how much room a conversation has left. The page draws that as a bar with the tool prefix marked out separately from what the port decoded for you: the two turns the page suggests read `233 of 256 positions`, `23 left`.
- Every answer now shows tokens per second beside the milliseconds: `prefill 1909 ms (40.9 tok/s, incl. reused) · decode 6875 ms (7.3 tok/s) · 50 tokens · first token 2509 ms · confidence 0.8709 · 60 prompt tokens reused, not decoded again`. A prompt rate above the hardware's ~10 tok/s is labelled `incl. reused`, because it comes from continuing a conversation rather than from going faster.
- Nothing about the model, the wire format or the measurements changed: `acceptance_v021.txt` and `bench_convcheck_v021.txt` are the same suite the 0.2.0 section describes, run again on this build.

## 0.2.0 - 2026-12-01

The answer comes out a piece at a time, and the board now serves a page you can talk to in a browser.

New:

- `POST /v1/chat/completions` accepts `"stream": true` and answers with `chat.completion.chunk` events over server-sent events: the model's reasoning as `delta.reasoning_content`, its text as `delta.content`, the call block as `delta.tool_call_text` while it is being written, then the parsed `tool_calls` with the reason the answer stopped, then the same `usage`, `confidence` and `timings` an ordinary reply carries plus `first_token_ms`. Put back together, a stream is character-for-character what the same request without `"stream"` returns - `tools/stream_check.py` asks the board both ways and fails if the text, the parsed calls, the token counts or the confidence differ, and it also fails if the events arrive in one burst instead of spread over time.
- What that costs: for a 16-token question answered in 23 tokens, the first text reaches the client 1.9-2.2 s after the request (the board's own `first_token_ms` is 1846-1850 ms) and the rest arrives token by token; the whole answer still finishes in about the same 4.1-4.2 s. Sending costs 2.0% of the decode time - 50 ms over 23 tokens, about 2 ms per token - and nothing at all in prefill. The two sides of that measurement are in `docs/benchmarks.md`, from `stream_cost_v020.txt`.
- A client that goes away stops the work: closing the tab drops the socket, the send fails, and generation ends there instead of running to the token limit for nobody. The board prints `EVT stream stopped session=… after=… ms=…`.
- `GET /` is a demo page held in the firmware (`main/web/index.html`, embedded as bytes, no CDN, no build step): a chat transcript that types itself out, the reasoning beside it, the call as its JSON, and a panel that reads the device while it works - time to the first token, tokens/second and ms/token per token, prefill time and prompt size, prompt tokens taken from the conversation instead of decoded again, the confidence, a bar for every token's interval, and memory/uptime/version from `/health`. `GET /endpoints` is the same route list as text.
- `tests/engine_tests.c`: 30 checks of the parts that can be wrong before a model is loaded - the container's directory, the tokenizer, the quantised dot-product paths against a plain-C reference, the tool-call grammar, and per-instance state. They need weights and a tool schema but no board, and CI runs them on every push to `main`.
- A model blob that is short, or whose tensor records fall outside the bytes given, is now refused (`nd_cact_open` returns -6) instead of parsed and read past the end.

Unchanged: the engine, the weights, and every answer. The same three questions still produce 94, 159 and 292 characters, identical between a PC build and the board, and the decode benchmark lands where it always has - 98-100 ms per token depending on the boot (`bench_convcheck_v020.txt`, and the spread in `docs/benchmarks.md`).

## 0.1.0 - 2026-12-01

First published release. Runs Cactus Needle 2 (27 layers, 512 hidden, 8192-token vocabulary, 13.7 MB of weights) entirely in PSRAM on an ESP32-P4, and answers the OpenAI chat-completions API over the LAN.

What it does:

- Decodes at 97-99 ms per token (10.2 tokens/s) with both cores, under a
  constrained grammar, so `tool_calls` always parse - including two calls in one
  answer. Prefill costs the same per token as generation.
- Serves two clients at once: one model instance per port, 8080 and 8081, with a
  request that is alone still using both cores. Two clients reach 11.8-12.2
  tokens/s together.
- Keeps a conversation: a port remembers the tokens it decoded, so a follow-up
  turn pays only for its new tokens. Same-id comparison on the board
  (`!convcheck`) shows continuing and decoding from scratch give the same answer;
  over HTTP a second turn went from 9.4 s of prefill to 2.2 s.
- Asks for Wi-Fi as its first action and retries an unreachable network forever;
  a board has an address about 7 s after power-on, and its ports answer at about
  26 s, which is what loading the model and priming the tool prefix costs.
- Matches a PC build of the same engine token for token; the checks that
  demonstrate it are `tools/pc_check.py` (no hardware) and
  `tools/pc_board_parity.py` (with a board).

What it does not do, and why: no streaming or multiple choices; at most four messages per request; the model sees 256 positions, of which the tool prefix takes 105, so a conversation is about 150 tokens deep; the tool set is fixed when the firmware is built; two model instances are the most this board's memory holds.

Measured limits of this hardware, with the numbers behind them in `docs/benchmarks.md`: reading weight bytes tops out at 314 MB/s with two cores, and the matvec's own instruction floor is the same height. Every stage that only reads weights runs at 74-90% of that; every stage that does arithmetic runs at 78-95% of what this core's operations cost. Directions measured and rejected: DMA prefetch, deeper load pipelines, fixed-point Hadamard, fewer Sinkhorn rounds, keeping weights in internal RAM, splitting the matvec's float tail across cores, batching prefill, and storing the primed prefix on the TF card.
