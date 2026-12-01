# Needle 2 on ESP32-P4

[English](README.md) · [简体中文](README.zh-CN.md) · [Changelog](CHANGELOG.md)

[![ci](https://github.com/yuunnn-w/needle2-esp32-p4/actions/workflows/ci.yml/badge.svg)](https://github.com/yuunnn-w/needle2-esp32-p4/actions/workflows/ci.yml)

An inference engine for the Cactus **Needle 2** model on an ESP32-P4 module: 27 layers, 512 hidden, 4 mHC lanes, 8192-token vocabulary, everything resident in PSRAM, decoding at about 10 tokens/second on a 400 MHz dual-core RISC-V with no accelerator and no floating-point SIMD.

It answers the same HTTP API as Cactus's own `cactus/server.py`, so a client written against Cactus talks to this board and gets text plus parsed `tool_calls`. A serial console runs the same engine and measures it.

```
$ curl http://192.168.0.126:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"needle2","max_tokens":96,
         "messages":[{"role":"user","content":
           "turn off the bathroom lights and set the living room to 45 percent"}]}'

{"id":"chatcmpl-584","object":"chat.completion","created":1796081538,"model":"needle2",
 "choices":[{"index":0,"message":{"role":"assistant","content":null,
   "reasoning_content":"\nbathroom -> room 'bathroom', off -> percent 0; living room -> room 'living_room', 45 percent -> percent 45\n",
   "tool_calls":[{"id":"call_0","type":"function","function":
     {"name":"set_brightness","arguments":"{\"room\":\"bathroom\",\"percent\":0}"}},
    {"id":"call_1","type":"function","function":
     {"name":"set_brightness","arguments":"{\"room\":\"living_room\",\"percent\":45}"}}]},
  "logprobs":null,"finish_reason":"tool_calls"}],
 "usage":{"prompt_tokens":23,"completion_tokens":81,"total_tokens":104},
 "confidence":0.9944,
 "timings":{"prefill_ms":2287,"decode_ms":10286,"decode_tokens_per_second":7.87}}
```

`content` is null when the answer is a call instead of text. `finish_reason` is `stop` when the model only reasons and calls nothing. That is what the board returns, not an illustration - `examples/curl.sh` prints it. `confidence` also tells you whether the turn was cut off: the same request capped at 64 tokens ends with `finish_reason: length`, no `tool_calls`, and a confidence of 0.0002.

## Numbers

Every number here was measured on this board; `docs/benchmarks.md` names the file each one came from.

| case | result |
|---|---|
| decode, both cores | 98-99 ms per token (10.1-10.2 tokens/s), generating 12 tokens starting from an empty cache |
| decode, one core | 126 ms per token |
| an 81-token answer, cache nearly full | 7.8-7.9 tokens/s |
| a short request (16 prompt + 23 generated tokens) | 1.6 s + 2.5 s |
| two clients at once, one per port | 172-213 ms per token each; 11.8-12.2 tokens/s while both are generating; a pair of identical requests finishes 1.19-1.31x sooner, and no request waits behind another one |
| a second turn of one conversation, continued from the tokens that port already decoded | 39 of its 59 prompt tokens are not decoded again: 3.0 s of prefill instead of 8.7 s, same answer (`convcheck_shipped.txt`) |
| power-on to a loaded model | 2.2 s (1.65 s of it is copying the weights from flash) |
| tool prefix prepared once at boot | 9.7-9.9 s, so no request pays it |

`docs/benchmarks.md` breaks a token down into its stages and compares each one with what this chip can do; `docs/accuracy.md` covers what the fast integer kernels cost in the confidence figure and what is reproducible between a PC and this board. Every number there names the run it came from; the serial captures themselves stay on the machine that measured them (`docs/evidence/` is not published, it carries LAN addresses and local paths), and the commands that produce them are all in this repository.

## Requirements

- An ESP32-P4 with PSRAM. Developed on the Waveshare ESP32-P4-Module-DEV-KIT (16 MB flash, 32 MB PSRAM). `sdkconfig.defaults` sets the PSRAM to HEX 250 MHz, the top setting the part supports: measured against 80 MHz on the same board that is worth 30% of the decode speed, and going down from 250 to 200 MHz costs 4% (`docs/benchmarks.md` carries the curve).
- ESP-IDF v6.1.1 for `esp32p4` (installed with `eim`), plus a Python with `esptool` and `esp_idf_monitor`. CI is pinned to that version: a newer patch of the same minor release builds a bigger second-stage bootloader, which does not fit ahead of the partition table at its standard offset (0x8000). If you want a newer IDF, move `CONFIG_PARTITION_TABLE_OFFSET` (and `nvs` in `partitions.csv`) and re-flash the whole map.
- Wi-Fi comes from an ESP32-C6 on the module, driven over SDIO by [ESP-Hosted](https://github.com/espressif/esp-hosted); the P4 has no radio. The dependency is declared in `main/idf_component.yml`.
- For the PC reference build: any C99 compiler. It builds with GCC (`-Wall -Wextra -Wshadow -Werror`, no warnings) and with Visual Studio. Only `components/needle/port/esp32p4/` is architecture-specific; the engine itself is plain C with no platform headers, so it runs unmodified on a PC.

## Build, flash, run

```bash
tools/get_model.sh needle2          # downloads the 13.7 MB model into models/
tools/build.sh                      # build for esp32p4
tools/flash.sh                      # app to 0x20000 on COM8 (PORT=COM9 to change)
tools/flash_model.sh                # model to its own partition at 0x1A0000
tools/measure.sh                    # reset, benchmark twice, print the per-stage breakdown
```

### Using a release image

A release under `…/releases` carries the three binaries the flash map needs, and a `FLASHING.txt` with the addresses:

```bash
esptool --chip esp32p4 -p COM8 -b 460800 write-flash \
    0x2000  bootloader.bin \
    0x8000  partition-table.bin \
    0x20000 needle2_p4.bin
```

The weights are not in the release (they come from Cactus, and `docs/models.md` identifies them by size and CRC); with the repository checked out, `tools/flash_model.sh` puts them in their partition. A published image has no network built into it - use `!wifi <SSID> [PASSWORD]` once, or build your own with `main/wifi_local.cmake` as below. The boot banner (`app x.y.z`) and `GET /health` (`app_version`) report which build a board is running, so a release can be matched to the device it is on.

### The network it boots into

The board asks for Wi-Fi as the first thing it does, before the weights are read, so association overlaps loading; it is addressable about 7 s after power-on. If the access point is not up yet it keeps trying - ten attempts in quick succession, then one every 15 s, indefinitely - so a board that boots before its router comes back on its own.

Two ways to give it a network:

```bash
cp main/wifi_local.example.cmake main/wifi_local.cmake   # then put your SSID and password in it
```
`main/wifi_local.cmake` is ignored by git, so the credentials are compiled into the image on your machine and nothing private is pushed. A build without one gets an empty file written for it and waits for the console instead; fill the file in and the next build picks it up.

```
!wifi 我的SSID 我的密码      # stored in NVS on the board, and wins over the built-in one
!wifi hex:<hex of the UTF-8 name> <password>   # for a non-ASCII name, which terminals re-encode
!wifi clear             # forget NVS and fall back to what the image was built with
```

`!net` reports the address, the network name and where the credentials came from (`creds=compiled` or `creds=nvs`). The board prints its address (`needle_net: got ip 192.168.0.126`). Then:

```bash
BOARD=192.168.0.126:8080 examples/curl.sh
examples/chat.py --host 192.168.0.126:8080 "dim the kitchen lights to 30 percent"
```

## The HTTP server

| | |
|---|---|
| `GET /` | the demo page: a chat box, the tool calls, and a live panel of what the device is doing (served from flash, no external assets) |
| `GET /endpoints` | the same route list as text, for a terminal |
| `GET /health` | ready state, the firmware version (`app_version`), free memory, IP, whether the clock was set, how many model instances and ports are live |
| `GET /v1/models` | the model, its `max_new_tokens`, the tools it can call, and its context (`positions`, `prefix_positions`) |
| `POST /v1/chat/completions` | reads `messages`, `max_tokens` and `stream`; returns `content`, `tool_calls`, `reasoning_content`, `usage`, `finish_reason`, plus `confidence` and `timings` |

The message and response shapes are the OpenAI chat-completions ones, within a subset that follows what a small device can actually do: one choice per request, and `temperature`, `n`, `top_p`, `stop`, `tools` and `tool_choice` are accepted and ignored - decoding is deterministic, and the tool set is fixed when the firmware is built, because the schema is part of the primed prefix. `GET /v1/models` reports the tools this board has, so a client can check it instead of guessing. Anything outside the five paths above is a 404. There is no authentication and no TLS: the server is meant for a network you already trust.

Two ports are served, `8080` and `8081`, one model instance each (`NEEDLE_SESSIONS`, default 2; `!sessions 1|2` changes it at runtime and the second port appears or goes away with it). One port cannot serve two requests at the same time: esp_http_server runs a single task per instance, so the handler blocks the loop that would accept the next request. With two ports, a request that is the only one in flight uses both cores, and two requests each use one core.

### Streaming

`"stream": true` answers with `text/event-stream` and the OpenAI chunk shape:

```bash
curl -N http://192.168.0.126:8080/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model":"needle2","stream":true,"max_tokens":96,
          "messages":[{"role":"user","content":"dim the kitchen lights to 30 percent"}]}'

data: {"id":"chatcmpl-73",…,"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}
data: {"id":"chatcmpl-73",…,"delta":{"tool_call_text":"[{\"name\":\"set"}}…
data: {"id":"chatcmpl-73",…,"delta":{"tool_calls":[{"id":"call_0",…}]},"finish_reason":"tool_calls"}]}
data: {"id":"chatcmpl-73",…,"choices":[],"usage":{…},"confidence":0.9994,
       "timings":{"first_token_ms":1848,"prefill_ms":1600,"decode_ms":2553,…}}
data: [DONE]
```

The model's `<think>` block is streamed as `delta.reasoning_content` and any plain text as `delta.content`, both as they are produced. The call block arrives twice by design: `delta.tool_call_text` carries its characters live (that is what the page shows typing itself out), and the parsed `tool_calls` array is in the last content event, where a non-streaming reply puts it. A client that only knows the standard fields still gets reasoning and text as they come and a well-formed call list at the end. The final event carries the same `usage`, `confidence` and `timings` a non-streaming reply would, plus `first_token_ms`.

`tools/stream_check.py` asks the board the same question both ways and fails unless the reassembled stream is character-for-character the non-streaming answer, the events really arrive spread over time, and the two sets of numbers agree.

What it costs: 2.0% of the decode time, about 2 ms per token, and nothing in prefill. For a 23-token answer the first characters reach the client 1.9-2.2 s into a request that finishes at 4.1-4.2 s, instead of all of it arriving at the end. Both sides of that measurement are in `docs/benchmarks.md`. A client that goes away mid-answer is not billed for the rest: the failed write stops generation, and the board logs `EVT stream stopped`.

### The demo page

`GET /` returns a single self-contained HTML file (no CDN, no build step, no fonts): a ChatGPT-style transcript with the reasoning collapsed beside the answer, tool calls shown as their JSON, and a side panel that reads the device while it works - time to the first token, tokens/second and ms/token updated per token, prefill time and prompt size, how many prompt tokens were taken from the conversation instead of decoded again, the confidence of the answer, a bar for every token's interval, and the board's memory/uptime/version polled from `/health`. Every number in the panel is the one the device reported for that request; ask a second question on the same port and `reused` is what it did not have to decode again. `page_two_turn_v021.txt` is two turns typed into the page: the second asked 78 prompt tokens and reused 60 of them, so its prompt cost 1.9 s.

Under that, a section for the conversation itself: how much of the model's window it occupies, drawn as a bar with the tool prefix kept visibly separate from what the port decoded for you, plus the turn count and how many positions are left before the oldest unpinned tokens start being dropped. The numbers come from `/v1/models` (`context.positions`, `context.prefix_positions`) and from each reply's `usage`. "New conversation" in the header starts over: the page stops sending the turns above, and the panel resets.

Each answer ends with its own line of figures, in both units:

```
prefill 1909 ms (40.9 tok/s, incl. reused) · decode 6875 ms (7.3 tok/s) · 50 tokens ·
first token 2509 ms · confidence 0.8709 · 60 prompt tokens reused, not decoded again
```

A prompt rate above the ~10 tok/s this hardware does is marked `incl. reused` - it is faster because the turn was continued, not because the device got faster.

The page is `main/web/index.html`, embedded into the image at build time, and served with the exact bytes the repository has.

### Conversations

`messages` is read in full, not just the last entry: a request can carry the turns that came before it, and the port answers it with that history in mind. Each port keeps the tokens it decoded for the conversation on it, so a follow-up turn pays only for its own new tokens instead of running the earlier turns again. `usage.prompt_tokens_details.cached_tokens` says how many it skipped.

This is only used when the conversation in the request matches, token for token, what that port already decoded - which is what happens when a client sends back the answer the same port gave it. It falls back to decoding everything when the history was rewritten, when the port has been used for a benchmark or another conversation since, or when a client edits the assistant's text. `docs/benchmarks.md` has the measured cost of a second turn with and without it, and `!convcheck` on the serial console proves that continuing from remembered tokens gives the same answer, token for token, as decoding those same tokens in one piece.

The last message has to be from the user. Earlier turns are limited to four messages, one message's text to 2048 bytes and the whole request body to 6 KB - longer is answered with a 400 rather than with a silently shortened prompt. `system`, `tool` and `function` roles are not part of this prompt (the tool schemas are rendered once at boot, before any request), so a request carrying them gets a 400 too. The model attends to 256 positions; the tool prefix pins 105 of them, so about 150 tokens of conversation are in the cache at once - both of those numbers are in `GET /v1/models` as `context.positions` and `context.prefix_positions`, which is how a client can count what is left instead of hard-coding it. Past that the engine's bounded window drops the oldest tokens that are not pinned, which is what it already does for one long request - and a lane stops remembering a conversation once it no longer fits in the 1024 ids it holds.

## Checking a change

Three of the checks need no hardware, and they are what continuous integration runs on every push to `main` (`.github/workflows/ci.yml`): the ESP-IDF build of the firmware, the PC build of the engine with its unit tests and a comparison of the answers against `tests/expected/`, and the doc rules. Run them before touching a board:

```bash
python3 tools/pc_check.py --build                              # build host/, then the three answers
./build-host/engine_tests models/needle2.cact tools/lights.json  # container, tokenizer, quant paths, grammar
python3 tools/check_docs.py                                  # what the docs promise about themselves
```

The rest needs the device. These commands only read from the board, and each exits non-zero if a result differs from the last run. Run them before and after any change to the engine.

```bash
tools/measure.sh                                              # decode benchmark, self-test answer and confidence
python tools/pc_board_parity.py --host 192.168.0.126:8080    # PC and board, compared character by character
python tools/http_matrix.py --host 192.168.0.126:8080 --rounds 5
python tools/two_clients.py --host 192.168.0.126             # same request on both ports, two clients at once
python tools/multi_turn.py --host 192.168.0.126              # a conversation over two requests, one port
python tools/stream_check.py --host 192.168.0.126:8080        # streamed and non-streamed, same answer
```

and, over the serial console, `!convcheck` (a two-turn conversation answered the same way on two ports, one continuing from remembered tokens and one decoding them again).

What each command checks, and what is safe to change, is in `CONTRIBUTING.md`.

They are expected to report: 30 engine checks passing on a PC with no board in sight; three answers identical between PC and board (94, 159 and 292 characters); 15 requests identical to themselves over five rounds with memory ending within a couple of hundred bytes of where it started; identical answers on both ports; a second turn that reuses the first one's tokens and answers faster than a port that did not have them; and a stream that reassembles into exactly the non-streaming answer, arriving piece by piece with a first token about 1.8 s into the request.

## Serial console

Plain text is a request. Commands:

```
!bench [n]      decode benchmark and per-stage breakdown
!convcheck      the same two-turn conversation on both ports: one continued from
                remembered tokens, one with those tokens decoded again. The
                answers have to be identical
!conv 0|1       explain on the serial log why a conversation was not reused
!sessions 1|2   how many model instances are in memory: 1 uses both cores per request,
                2 serves two clients at the same time
!cores 1|2      turn the two-core row split on or off
!sink [n]       how many Sinkhorn rounds the gates run (20 matches the model)
!two [n]        two model streams at once, one per core, and what a second instance costs
!free           memory report
!think 0|1      show or hide the model's reasoning text
!net, !wifi     network state and credentials
!model card|flash, !sd ...        load weights from the TF card or from flash
!micro, !fwht, !quant, !log, !arith, !stages, !libm, !dma, !cq ...
                measurements only: individual kernels, individual stages, memory
                bandwidth, what each platform's math library returns, which kernel a
                path uses
```

## Layout

```
VERSION                  the release number: app descriptor, boot banner, /health
CHANGELOG.md             what each version contains (.zh-CN.md for the Chinese one)
.github/workflows/ci.yml  what runs on a push to main (see "Checking a change")
tests/                   engine_tests.c (the checks that need no hardware) and
                         expected/ - the answers pc_check.py compares against
CMakeLists.txt           the ESP-IDF project entry point (this directory is the project root)
partitions.csv           the flash map: app at 0x20000, model at 0x1A0000
sdkconfig.defaults       what a fresh clone builds its sdkconfig from (PSRAM, networking, session count)
main/                    the firmware: startup, model loading, serial console, HTTP server
                         web/index.html - the demo page, embedded into the image as bytes
                         (wifi_local.example.cmake - template for a network built
                         into your own machine's image; the copy you make is ignored)
components/needle/       the engine: portable C in src/ and include/,
                         hand-written PIE assembly in port/esp32p4/
host/                    PC harness: the same engine, one thread, for comparison,
                         and the engine tests
examples/                curl.sh, chat.py
tools/                   build.sh, flash.sh, flash_model.sh, get_model.sh, measure.sh,
                         pc_check.py and package_release.sh, check_docs.py (the rules
                         the docs keep),
                         http_matrix.py, two_clients.py, multi_turn.py, stream_check.py,
                         pc_board_parity.py, ab.sh (an A/B cycle on the board),
                         sinktest.c and the .cact inspection scripts
docs/                    benchmarks.md, accuracy.md, models.md - each with a .zh-CN.md
                         version - and evidence/, the local captures each number
                         names; that directory is not published
```

`tools/` holds the entry points a user runs; the measurements that only exist to check a claim live in the same place. Build output (`build/`, `build-host*/`), the downloaded weights, and serial logs are ignored by `.gitignore`.

`cmake -S host -B build-host && cmake --build build-host` builds the engine on a PC with no Espressif code at all. That is how the board's output is checked word for word against a second implementation.

## Optional switches

| flag | effect |
|---|---|
| `!cq lut` | decode weights through float tables instead of integer kernels: 1.87x slower, confidence differs by 1e-4 |
| `-DND_SINK_LIBM_LOG=ON` | use the C library's `logf` in the Sinkhorn instead of the engine's: 1 ms per token, confidence differs by 1e-4 |
| `!sink <n>`, `--sink <n>`, `-DND_SINKHORN=<n>` | run fewer than the reference model's 20 Sinkhorn rounds in the mHC gates. Measured: 1.2% faster, different and worse answers, so it stays at 20 |
| `-DND_ROPE_EXACT=OFF` | build the rotary table with `powf` again. The default builds it only from operations the IEEE standard guarantees to be exact, which makes the table identical on a PC and on this board and costs nothing |
| `-DND_ROPE_F64=ON` | compute the per-token `cos`/`sin` in double. That makes the whole rotary path identical on both platforms, costs 0.8 ms per token, and moves the reported confidence down |
| `-DNEEDLE_NO_FMA=ON` | disable fused multiply-add, which is what a PC build does. Costs 4 ms per token and reports a *lower* confidence than the faster default |

The last three are recorded in `docs/accuracy.md`, with the measurements and why the defaults are what they are. The short version: the confidence figure is not a quality scale, because the model's own normalisation step turns a 1e-7 arithmetic difference into a 1e-4 change in it, in whichever direction it happens to go. What is the same in every one of these builds is the answer: the same tokens, the same tool calls, the same arguments.

## Status

Working and verified on the board: loading the model from flash into PSRAM, decoding under the tool grammar (`tool_calls` parse, including two calls in one answer), serving over the LAN with steady memory across repeated requests, matching a PC implementation token for token, two clients at the same time, a conversation split across requests continuing from the tokens already decoded and answering exactly as decoding those tokens again would, and clean builds on three toolchains.

Known limits:

- The decode speed is set by how fast the weights can be read out of PSRAM, not by the code: every stage that only reads weights runs at 74-90% of the measured bandwidth ceiling and within 3% of the same kernel's cost with the data already in cache. `docs/benchmarks.md` has the stage-by-stage numbers.
- Two model instances is the most this board can hold: a second one takes 5.5 MB of PSRAM and leaves 94 KB of contiguous internal memory. Three requests on two cores would only split the same work finer.
- Prefill is not batched. Prompt tokens cost the same as generated ones. Counted on the kernels this engine runs, a batch could share only the weight reads and the per-group constant decode - about 4 ms out of the 101 ms a prompt token costs, because the masked weights cannot be held while the next token is multiplied - and it would need the forward pass rewritten; `docs/benchmarks.md` has the count. A conversation's later turns no longer re-decode the earlier ones (`cached_tokens` above), but the first turn of a long prompt still pays the full per-token cost.
- A turn the model answered without writing any reasoning is not recognised when a client sends it back, so a conversation containing one is decoded again instead of continued: rebuilding that turn from the JSON fields does not produce the bytes the model actually wrote. A normal turn - reasoning, then the call - is recognised, and that is the path `multi_turn.py` measures.
- The confidence number is build-dependent (0.9994 on the board, 0.9995 on a PC for the same answer). Read it together with the build that produced it.
- SNTP needs a reachable NTP server; without one `created` is 0. The ESP-Hosted coprocessor on this module reports a version-mismatch warning while working correctly.
- Needle 3 does not fit on this board: its engram tables are 58% of its weights and leave no room for a KV cache. See `docs/models.md`.

## License

GNU General Public License v3.0 - see `LICENSE`. The engine in `components/needle` is derived from [needle-2-esp32](https://github.com/andrisgauracs/needle-2-esp32), which is Apache-2.0; that part keeps its original licence and attribution, and the combined work is distributed under GPL-3.0, which Apache-2.0 is compatible with. The container format, the quantisation and the shape of the HTTP API follow [Cactus](https://github.com/cactus-compute/cactus). `NOTICE` says exactly which part came from where. Model weights are downloaded separately from Cactus Compute under the terms on their model cards and are not covered by this licence.
