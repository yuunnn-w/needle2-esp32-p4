# Changelog

[English](CHANGELOG.md) · [简体中文](CHANGELOG.zh-CN.md)

Version numbers are the ones the firmware reports: the boot banner (`app x.y.z`), `GET /health` → `app_version`, and `GET /v1/models`. The number lives in the `VERSION` file, and the release tag is `vx.y.z`.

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
