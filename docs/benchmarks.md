# Benchmarks: what a token costs on this board

[English](benchmarks.md) · [简体中文](benchmarks.zh-CN.md)

Board: Waveshare ESP32-P4-Module-DEV-KIT, dual-core RISC-V LX7 at 400 MHz, 16 MB flash, 32 MB PSRAM in HEX 250 MHz mode. Model `needle2.cact`: 27 layers, 512 hidden, 8 query heads / 4 KV heads of 64, KV cache 256 positions, 4 mHC lanes. Every number below was measured on this board; the file it came from is named in each table. Those files are the firmware's own serial output, with the Wi-Fi network name replaced by `<network>` and nothing else changed - they live in `docs/evidence/` on the machine that measured them and are not published (they carry LAN addresses and local paths). Each one is the output of a command in this repository: `tools/measure.sh`, `!bench`, `!micro`, `!stages`, `!arith`, `!quant`, `!log`, `!fwht`, `!dma`, `!cq`, `!convcheck`, and the `tools/*.py` checks, so a claim can be re-measured instead of taken on trust.

## Reproducing it

```bash
tools/build.sh && tools/flash.sh
tools/measure.sh                          # two `!bench 12` runs plus the boot breakdown
TOKENS=24 tools/measure.sh                # a longer run is slower per token: attention reads more cache
python tools/http_matrix.py --host <board>:8080 --rounds 5
python tools/two_clients.py --host <board>
python tools/multi_turn.py --host <board>           # one conversation, asked in two requests
python tools/stream_check.py --host <board>:8080 --repeat 3  # the same answer with and without "stream"
python tools/pc_board_parity.py --host <board>:8080
```

Over the serial console, `!convcheck` answers the same two-turn conversation two ways - one port continuing from tokens it kept, the other decoding those same tokens again - and compares the ids and the answers.

The firmware measures itself at boot and prints it all: the load time (`EVT coldstart copy=… open=… trim=… total=…`), decode with both core modes and a per-stage breakdown (`EVT bench`, `EVT prof`), the one self-test request whose output is compared against the PC, and `EVT sessions=2 … ms=…` for opening a second model instance. `!micro`, `!fwht`, `!quant`, `!log`, `!arith`, `!stages`, `!libm`, `!cq`, `!dma`, `!two` and `!sink` measure individual kernels, individual stages, memory bandwidth and two streams at once; they are for checking a claim, not part of the model.

One thing to know about the serial port: attaching or detaching `esp_idf_monitor` resets the board, and it takes about half a minute to rejoin Wi-Fi. A network test run in that window fails on connect, which looks like a server problem and is not - the acceptance runs in `docs/evidence/` say which came after which.

One thing to know about `!micro`: its largest case (1024 rows x 2048) builds 131 KB of float lookup tables in internal RAM, which does not fit while two model instances are resident - it prints `ERR micro_alloc` and moves on. Run `!sessions 1` first if you want those rows. The bandwidth cases (`w8`), the attention cases and the matvec split probe size their own buffers and always run.

One thing to know when re-running a comparison build: CMake keeps the value a build directory was first configured with, so pass the flag again (`tools/build.sh -DND_ROPE_EXACT=OFF`) or delete `build/CMakeCache.txt`. A fresh clone builds the defaults.

A fresh clone does reproduce the configuration these numbers were measured with: `sdkconfig.defaults` fixes the PSRAM mode, the cache-line size, the session and socket counts, and turns off ESP-Hosted's pin presets for Espressif's own P4 boards, because this module is not one of them. A build made from a clean clone was flashed and answered the request matrix and the conversation test exactly as the captures here do (`clean_clone_run.txt`).

The toolchain matters for one thing worth knowing before a build fails mysteriously: CI pins ESP-IDF to v6.1.1, the version everything here was measured with. A newer patch of the same minor release builds a larger second-stage bootloader, and at the standard partition-table offset (0x8000) it no longer fits - the build stops with `Bootloader binary size … is too large for partition table offset`. Moving `CONFIG_PARTITION_TABLE_OFFSET` and `nvs` in `partitions.csv` later is the way to accept a newer IDF; it changes the flash map, so the whole device has to be re-flashed.

## Measured numbers

| case | result | source |
|---|---|---|
| decode, both cores, 12 tokens from an empty cache | 98-99 ms/token (10.1-10.2 tokens/s) | `acceptance_final.txt` 1190, 1190; `measure_20261201_062217.log` 1177, 1177; `normsplit.log` 1181, 1180; `measure_default_coldstart.log` 1177, 1177; `ship_default_board.log` 1177, 1177; `two_probe_baseline.log` 1176, 1175; `sessions_default_measure.log` 1184, 1184, `sessions_measure_1.log` 1188, 1187, `sessions_final_measure.log` 1189, 1188, `parity_and_baseline_after_sampler_fix.txt` 1183, 1183 |
| decode, both cores, 8 tokens | 87-88 ms/token | same files, boot measurement |
| decode, one core | 125-126 ms/token | same files; unchanged by anything added since |
| one long answer (81 tokens, cache nearly full) | 127-128 ms/token, 7.8-7.9 tokens/s | `http_matrix.py` output in `two_lane_matrix_final.txt` (10320-10347 ms of decode per request, 5 rounds) |
| one short request (16 input + 23 generated tokens) | 1.6 s + 2.5 s | `two_lane_matrix_final.txt`, `ship_default_board.log` |
| a second turn of one conversation, continued from what that port already decoded | 20 new prompt tokens in 3.0 s, 39 taken from memory; the same 59 tokens decoded again cost 8.7 s. The answer is the same 48 tokens either way | `convcheck_shipped.txt` |
| the same short request asked with `"stream": true` | 23 tokens in 24 events, first text 1.9-2.2 s after the request, decode 2.0% slower, prefill unchanged | `stream_cost_v020.txt` |
| power-on to a loaded model | 2.15-2.21 s | `sessions_final_measure.log` |
| tool prefix prepared once at boot | 9.7-9.9 s for 105 positions | every boot log |
| opening a second model instance | 250 ms, and it copies the prepared prefix instead of re-doing it | `sessions_final_measure.log` |
| before the norm-split change | 99-100 ms/token | `measure_20261201_052918.log`, `measure_20261201_044033.log`, `measure_20261201_041955.log` |

Compare changes against the 12-token number: it includes the cache filling up, which is what a real request does. The 8-token number is faster only because attention has fewer positions to read.

Everything above was measured again on the 0.2.0 build (`acceptance_v020.txt` for the network half, `bench_convcheck_v020.txt` for the serial half, one board, one boot each): `!bench 12` reported 1185 and 1201 ms in the same boot (99-100 ms per token, inside the spread described below), the request matrix returned the same answer hashes on both ports, `!convcheck` reported `same_ids=212/212 same_first_turn=1 same_answer=1`, two concurrent clients came in at 213 ms/token each where the 0.1.0 capture measured 215 - the same figure within the run-to-run spread - and the PC and the board still produced the same 94, 159 and 292 characters. Streaming, the page and the hardware-free tests changed what the server sends; nothing about what the model produces moved. Reading the heap after a run of streamed and ordinary requests, taken five at a time, returns to the same level (`heap_after_streams_v020.txt`): sending a piece at a time costs no memory that stays away.

0.2.1 changes what the server reports (one more field in `/v1/models`) and what the page draws, and nothing in the engine. The same suite on that build (`acceptance_v021.txt`, `bench_convcheck_v021.txt`) gives 1181 and 1177 ms for `!bench 12`, the same answer hashes on both ports, `!convcheck` with `same_ids=212/212 same_answer=1`, two clients at 209-210 ms/token, a continued second turn at 2.2 s against 9.3 s cold, and answers identical to the PC; streaming measured there is +1.6% with the first token at 1836-1838 ms (`stream_cost_v021.txt`).

## How stable these numbers are

Repeated runs of the same version and the same command:

| case | spread |
|---|---|
| the two `!bench 12` runs inside one boot | 1-3 ms out of ~1180 |
| three boots of the same build, minutes apart | 1175, 1175, 1175, 1175, 1177, 1178 ms |
| the first boot right after `tools/flash.sh` | 1164, 1165 ms - a board state effect, not a code effect |

So: absolute numbers carry about ±1%, and a single run of anything smaller than that means nothing. Only back-to-back measurements count; the two rotary-trig settings in `docs/accuracy.md` were decided that way (three boots each, ranges 1175-1178 against 1184-1186, which do not overlap). Across builds the two-core figures have moved by up to 2% with no explanation found: the one-core figures and the single-kernel measurements are identical (`micro_w8p4.log` 10039.3 ns/pass against `micro_after_sessions.log` 10041.7), so it is in how the two cores cooperate, and none of the changes there showed an effect when measured in the same boot.

## Two clients at the same time

`NEEDLE_SESSIONS=2` (the default; `!sessions 1|2` at runtime) keeps a second model in memory over the same weights, copies the prepared tool prefix into it instead of processing it again, and serves a second port. Each port needs its own esp_http_server instance: one instance is one task, and a task that is answering a request cannot accept another one.

| what was asked | one after the other | at the same time |
|---|---|---|
| the same 23-token request on both ports | 8.4-8.5 s | 6.5-6.8 s (1.23-1.31x) |
| two identical 81-token requests | 25.5-25.9 s, 6.3 tokens/s | 21.0-21.4 s, 7.6-7.7 tokens/s (1.19-1.22x) |
| a 139-token input beside a short request | the short one would be waiting when the long one finishes at 30.0 s | the short one answers in 6.6-6.8 s |
| per-token speed, either client | 107-128 ms | 172-213 ms |

Sources: `http_conversation_matrix.txt` (the current build: three rounds on each port, the two-client test, the PC comparison, and a two-request conversation on one port), `acceptance_shipped.txt` (the build before the conversation work), `acceptance_after_priority_fix.txt`, `two_clients_server.txt`. A matched pair gains 1.19-1.31x; the exact number depends on how evenly the two clients' work is matched, which is the point of the second bullet below. What this shows:

- Two clients together reach 11.8-12.2 tokens/s of generation when both are doing the same short work (`two_streams5.log`, `two_streams6.log` measure the raw streams), or 7.1-7.7 tokens/s counting a whole pair of requests end to end, against 10.1-10.2 for one request using both cores. The board's ceiling is the number of weight bytes two cores can read per second, so serving two requests side by side is worth about 20%, not 100%.
- A request that is the only one in flight still gets both cores; the split is chosen per request. Measured in one boot: 1184, 1183 ms for 12 tokens with one instance, 1194 with a second opened (`sessions_ab.log`); with the pool on by default the same measurement is 1182-1190 ms (`acceptance_after_priority_fix.txt`, `sessions_final_measure.log`). A single request keeps both cores either way, so the pool costs memory and not decode speed.
- Two model instances give identical answers, and turning the two-core split off does not change an answer either: `two_lane_matrix_final.txt` (5 rounds on 8080, 3 on 8081, same output and same confidence throughout), `acceptance_after_priority_fix.txt`, `no_split_determinism.log` (same request with `!cores 1`), `pc_state.txt` (the copied prefix produces the same 292-character answer and the same `CONF 0.9945` as never copying it).
- A helper on core 0 must sit below the task that drives the module's Wi-Fi coprocessor. ESP-Hosted runs its SDIO task at `EH_HOST_DEFLT_TASK_PRIORITY` (22). With the core-0 helper created at `configMAX_PRIORITIES-2` (23), the second lane starved the radio: after two rounds neither port accepted connections, while the board itself stayed up - 7 failed requests in `two_lane_stall_before_priority_fix.txt`. One level lower, three rounds on each port pass and the single-request speed is untouched: 1182 ms for 12 tokens in both builds (`acceptance_after_priority_fix.txt`).

- Two instances is the limit. A second one needs 5.47 MB of PSRAM and leaves 94 KB of contiguous internal memory (`sessions_final_measure.log`). Three requests on two cores would only split the same work finer.
- `!sessions 1|2` works while the server runs and moves the second port with it (`sessions_toggle.log`: closing returns 5.4 MB of PSRAM, `!bench` is unchanged at 1183 ms, reopening copies the prefix again and port 8081 comes back). It is not free: closing and reopening leaves less contiguous internal memory than a boot that only opened one session (94 KB at boot, 39 KB after a close-and-reopen). Set the number you want in `NEEDLE_SESSIONS`; treat the console command as a way to measure the difference, not something to do per request.

Anything the step that picks the next token keeps in `static` storage belongs to the program rather than to a model, so two sessions running at the same time overwrite each other's working lists and one request can be answered slightly differently depending on whether another client is running. All of that state is allocated per model for this reason (`m->s_cand`, `m->s_score`). Seeing it at all requires asking both ports: `http_matrix.py` keeps one lane busy and does not exercise it, `two_clients.py` does.

## Continuing a conversation

A port keeps the token ids it decoded for the conversation it is serving, so a request that repeats those turns starts from them instead of decoding them again. It only does that when three things hold: the ids it kept are the start of the ids the request asks for, the model is still standing where those ids end (checked against `pos`, `eg_pos` and the recent-token history, because a benchmark or another conversation moves them), and there is something new to add. Otherwise the request replays from the primed tool prefix, as it always did. `tools/multi_turn.py` measures the HTTP path; `!convcheck` compares the two paths with identical ids.

| asking the same second turn | decoded again | continued |
|---|---|---|
| prefill | 8.7 s (59 tokens) | 3.0 s (20 tokens, 39 already decoded) |
| the answer | 48 tokens, `CONF 0.9994` | the same 48 tokens, `CONF 0.9925` |

Source: `convcheck_shipped.txt` - the board runs both paths in one boot and reports `same_ids=212/212 same_first_turn=1 same_answer=1`, so the ids handed to the two paths are equal and the answers are equal. What is not equal is the confidence figure, by 7e-3 here: it pools the tokens processed for the request, and a continued turn processes fewer prompt tokens than the same conversation decoded from the start. Read a continued turn's confidence as being about that answer, not as comparable with a cold turn's; `docs/accuracy.md` says the same in the accuracy terms.

Re-encoding an answer does not give back the tokens that produced it: the same assistant text came to 56 ids where the model had generated 46. That is why a remembered assistant turn is matched by its text and then answered with the ids kept for it, and why a client that edits an answer, or asks a different port, gets a correct answer with no reuse: the same three-message conversation asked to a port that had not seen it cost 9.5 s of prefill, and asked to the port that wrote the answer, 2.2 s (`multi_turn_shipped.txt`).

## What streaming costs

`"stream": true` does not change what the model produces, only when the client sees it. `tools/stream_check.py --host <board>:8080 --repeat 3` asks the board the same question both ways three times and compares the two; the table is what it reported (`stream_cost_v020.txt`), for a 16-token question answered in 23 tokens.

| | asked normally | asked with `"stream": true` |
|---|---|---|
| the answer | 94 characters, one parsed call, `CONF 0.9994` | the same 94 characters put back from 23 deltas, the same parsed call, `CONF 0.9994` |
| prefill | 1597-1598 ms | 1598-1602 ms |
| decode | 2501-2510 ms | 2550-2557 ms |
| when the client can start reading | after 4.1-4.2 s, all at once | after 1.9-2.2 s, one token at a time |

The model's own work is identical in both columns, so the 50 ms that the median request gains over 23 tokens is the cost of the answer leaving the device: about 2 ms per token, bought with the first characters arriving roughly two seconds earlier. `first_token_ms` (1846-1850 ms) is counted by the board at the moment it starts generating; the client's 1.9-2.2 s is that plus the request's own trip across the network. `stream_check.py` fails if the two disagree by more than a second, which is what makes the numbers on the demo page the device's rather than the browser's.

The call block is sent twice on purpose: as its characters (`delta.tool_call_text`), and parsed (`delta.tool_calls`) in the event that carries `finish_reason`. The characters are what a page types out; the parsed form is what a program uses to call a function. A non-streaming reply carries only the second one, so neither path changes what the model decided.

The last frame is `[DONE]`, and it has to be followed by a zero-length chunk, because that is what tells HTTP the body is finished. Without it a complete answer left `curl` reading for 60 s after `[DONE]` had already arrived; `sse_done()` sends both, and the captured request in `acceptance_v020.txt` ends by itself in 12 s. The page stops reading at `[DONE]` rather than waiting for the stream to close.

A client that goes away is not billed for the rest: the failed write is noticed on the next token and generation stops there, which the board reports as `EVT stream stopped session=… after=… ms=…`. `stream_stopped_v020.txt` is that pair - the same streamed request fetched to the end (42 events) and then cut off after 3 s (8 events), after which the board stopped at 11 tokens instead of running to the 96 it was asked for.

## Startup

| stage | time | what it is |
|---|---|---|
| flash to PSRAM | 1647 ms | 13,762,560 bytes read from the `model` partition (1.27 s of reading, the rest is the CRC32 over the copy) |
| `nd_model_open` | 130-191 ms | read the container, bind 27 × 14 tensors, build the quantisation and rotary tables. It varies this much between boots of the same build, so nothing smaller than ~50 ms inside it can be measured |
| `trim_model` | 370 ms | drop the 24,753 bytes past the end of the container, re-verify at 13,737,807 bytes |
| total to a loaded model | 2.15-2.21 s | `EVT coldstart` in every boot log |
| tool prefix, once | 9.7-9.9 s | 105 positions, 93-95 ms each |
| second model instance | 250 ms | `EVT second_session=1 ms=250`, includes copying the 3,842,204 bytes of prefix state |
| Wi-Fi starts trying | 0.2 s after reset | `net_network_start()` runs before the weights are read, so association overlaps loading |
| Wi-Fi has an address | 7.3-9.8 s | `I (7343) needle_net: got ip` - when the network was asked for only after the model was ready the same line read `I (27826)` (`network_at_boot.txt`) |
| HTTP ports open | ~25 s | `needle_net: serving on 2 lanes`; this is what the model load and the prefix add up to, the network is not in the way |

An access point that is not there is retried forever: ten attempts about 2.4 s apart, then one every 15 s (`NEEDLE_WIFI_MAX_RETRY`, `NEEDLE_WIFI_RETRY_S`). Giving up after ten would have needed someone to type `!wifi` again, and a device on a socket has nobody.

Three quarters of startup is one read of the weights from flash. That is why the weights stay in PSRAM and why everything after this point is limited by memory.

Keeping that prefix outside RAM was tried, on the TF card, because the engine can already write and read it as a blob (`nd_model_state_save/load` - the same 3,842,204 bytes the second model instance is started from). It stays out for two measured reasons. Flash has no room: the model partition runs to 15.4 MB of a 16 MB chip. The card cannot be reached at that point in a boot: ESP-Hosted brings up the SD host for the module's ESP32-C6 at 1.16 s after reset, and a card mount attempted after that reports `sd_host_sdmmc_controller_add_slot: slot is not available`, so the prefix got decoded again on every boot anyway. Writing it after priming does go through (3.84 MB in 1.25-2.8 s, 1.4-3.1 MB/s), but on one of those boots the card transfer collided with the radio's own association (`sdmmc_io: sdmmc_send_cmd returned 0x107`), the firmware aborted and the board reset (`prefix_on_card.txt`). Nine seconds off a boot that happens once is not worth a boot that can fail, so priming stays a boot cost.

### The PSRAM interface, at three clocks

The bus mode is HEX (8 data lines) in all three rows; only the clock changes. Each row is its own build, flash and boot, measured the same way.

| PSRAM clock | streaming weight bytes, one core | two cores | decode | source |
|---|---|---|---|---|
| 80 MHz | 175.0 MB/s | 175.7 MB/s - **no gain from the second core** | 126 ms/Token | `psram_clock_ab.txt` |
| 200 MHz | 232.7 MB/s | 284.1 MB/s | 101 ms/Token | same |
| 250 MHz (shipped) | 244.2 MB/s | 314.3 MB/s | 97 ms/Token | same |

Two things fall out of this. Bandwidth ×1.79 buys speed ×1.30, and the last step (+10.6% bandwidth from 200 to 250 MHz) buys 4.2% - the token is not waiting on the bus. And at 80 MHz one core already saturates it: a pass takes the same 12.1 ms with one core and with two, so the second core adds nothing there. That is where the shipped `CONFIG_SPIRAM_SPEED_250M` is worth its 30%.

## What the chip can do, measured here

| capability | measured | how |
|---|---|---|
| reading weights that are not in cache yet, from PSRAM, one core | 212 MB/s | `!micro` `w8`: 1024×2048 int8, 2.1 MB per pass |
| same, rows split across both cores | 308 MB/s | same, `cores=2` (`micro_w8p4.log`) |
| CPU copy over PSRAM | 191 MB/s | `!micro stream` |
| 2-3 DMA copies over the same PSRAM | 257-263 MB/s | `!dma` (`dma3.log`, `dma4.log`) |
| CPU reads while both cores compute | 178-187 MB/s total | `!dma` |
| reading a 68 KB buffer in internal memory | 343 MB/s | `!micro stream` |
| one 2-bit code-mask dot product, everything in internal memory, one core | 0.77 cycles per weight | `!micro mask_pie`; the same dot product in C is 39.3 |
| the same dot product with its data already in cache, inside the model | ~2.0 cycles per weight | `!micro`, 512×512 cases |
| one int8 weight read, best form found | 1.7 cycles per weight | `micro_w8p4.log` |
| quantising one activation value | 21.4 cycles | `!quant` (`quant_probe.log`) |
| one Hadamard butterfly, float | 8.7 cycles | `!fwht` (`fwht_pie.log`) |
| one Hadamard butterfly, int16 through PIE | 3.9 cycles | `!fwht`; but see below, it does not make the stage faster |
| one vector instruction in a load-compute-store chain | ~4 core cycles for 8 values | `!fwht` (`fwht_pie.log`) |
| one Sinkhorn logarithm | 83 cycles | `!log` (`ab_log2.log`) |

Four directions were closed by these measurements:

- **Copying weights ahead of use (DMA) does not help.** A background copy costs little CPU, but a CPU read and a DMA transfer together reach only 187 MB/s, less than two cores issuing their own loads (308 MB/s). `dma1.log` … `dma5.log`.
- **Deeper load pipelines do not help with two cores.** Keeping two or four weight registers in flight instead of one is 12% faster on one core and 18% slower on two (`micro_w8p4.log`): splitting the rows already hides the wait, and a deeper pipeline just asks for the same bus earlier.
- **Doing the Hadamard transform in fixed point does not help.** The PIE int16 version (`nd_fwht_s16`, measured by `!fwht`) handles 8 values per instruction, but 43% of the butterflies in each group pair values *inside* one register, which per-lane add/subtract cannot do, and PIE has no cheap way to fetch two lanes by index. Measured on the model's own group shape: 14.25 cycles per butterfly against 8.67 for the float code it would replace, before counting the conversions around it (`fwht_pie.log`).
- **The 2-bit matvec already uses its fastest form.** `!cq pie1|fl|pf` compares three versions of the same kernel: 105, **100**, 100 ms/token (`ab_cqpie.log`). The default (`fl`) folds each activation read into the multiply that consumes it; adding a separate prefetch instruction changes nothing measurable.

## Where a token goes

Measured on 12 tokens with both cores; sub-stages are already inside the stage above them. Source: `measure_20261201_062217.log` (1177 ms), with `normsplit.log` (1181, 1180) as the same build measured again; the last column is the build before the norm split. Reproduction of these figures is ±0.4 ms per stage.

| stage | ms | share | before |
|---|---|---|---|
| 2-bit projection matrices (q, k, v, gate, out per layer) | 37.5-37.6 | 38.3% | 37.5 |
| attention (q·k, softmax, V, rope, norms around it) | 12.5-12.6 | 12.7% | 12.8 |
| mHC phi matrices | 11.1-11.2 | 11.3% | 11.4 |
| Hadamard (MLP) | 8.1 | 8.3% | 8.4 |
| normalisation | 6.2 | 6.3% | 6.2 |
| preparing and tabulating activations for the matrices | 4.9 | 5.0% | 5.1 |
| mHC gating (sigmoid + Sinkhorn) | 4.6 | 4.7% | 4.7 |
| mHC lane mixing | 3.8-3.9 | 3.9% | 4.3 |
| engram | 2.1 | 2.1% | 2.1 |
| confidence pool | 2.1 | 2.1% | 2.2 |
| - MLP activation 2.5, MLP transform 2.7, attention gate 2.1, KV quantising 1.2 | | | 2.5 / 2.7 / 2.4 / 1.2 |
| - phi prepare 3.6, phi multiply 5.4, phi quantise 2.0 | | | 3.7 / 5.6 / 2.0 |
| embedding | 0.3 | 0.3% | 0.3 |
| **total** | **98** | | 100 |

Splitting a stage does not show up as that stage's own number falling: the split ends with a wait on the core that asked for it, so the win appears as other stages shrinking and the total falling.

## How close each stage is to the hardware limit

What one token has to read, from the tensor sizes the engine reports:

| what | per token |
|---|---|
| 2-bit projection weights, 27 layers × 5 matrices | ~8.6 MB |
| mHC phi weights (int8) | 1.33 MB |
| KV cache read with a full cache, 27 × 8 heads × 256 × 64 | 3.54 MB |
| **total** | **~13.4 MB** |

At the measured 308 MB/s for two cores, reading alone is **43.5 ms per token**:

| stage | bytes | read limit | measured | share of the limit |
|---|---|---|---|---|
| 2-bit projections | 8.6 MB | 27.9 ms | 37.5 ms | 74% |
| phi matrices | 1.33 MB | 4.3 ms | 5.6 ms | 77% |
| KV read inside attention | 3.54 MB | 11.5 ms | ≤ 12.8 ms (the rest of attention is arithmetic) | ≥ 90% |

The 2-bit projections have a second limit that does not involve the bus at all: the same kernel with all of its data in internal memory needs 0.77 cycles per weight, which over 28.3 M weights split between two cores is **27.2 ms per token** - within 3% of the read limit. That is why four attempts to overlap reading with arithmetic changed nothing: the stage is already at both limits. The 9-10 ms above them is one quantisation group's 32-byte burst followed by that group's multiply and float work on the same core, and `fl` already recovers what this hardware allows (42.6, 37.6, 37.5 ms for the three kernel variants).

The other ~45 ms of a token is arithmetic on data already in memory. Its limit is the cost of individual operations (below), and against that limit the stages now run at 78-95%. The only way under a float limit on this chip is the integer vector unit, measured at ~4 core cycles per instruction for 8 values - a factor of two, not eight - and it needs data that is already integer. The activations arrive as float from a Hadamard that is faster in float than in int16 (above), and every stage that would consume an integer activation is a transcendental function. So the transcendental stages set the cost of the rest. Lowering them was measured rather than assumed: cutting the Sinkhorn rounds from 20 to 10 saves about 1.2% and changes the model's answers (`sinkhorn_rounds_board.log`, and the PC side in `docs/accuracy.md`), so 20 stays.

What is left, and what it is worth:

1. The element-wise float stages (~23 ms). Their limit is the per-operation cost below; they are at 78-95% of it. Going lower needs an all-integer activation pipeline, which the two measurements above say this chip does not have.
2. Splitting the parts that are not split. Closed for what pays: the activation functions, the attention gate and the confidence pool were already split, and the norm scale tables and per-head norms are split now (100 → 98 ms). What is left is left for measured reasons: `apply_rope` takes 11 µs per call and a split of it costs 13.8 µs; the Sinkhorn has no independent part to hand over; every sum inside a norm would be added in a different order. A dispatch plus wait costs 8.3 µs (`!micro sync`).
3. Processing prompt tokens in batches. Input tokens cost the same as generated ones - the server reports it: 2316 ms for 23 prompt tokens (**101 ms each**) and 10344 ms for 81 generated tokens (`ab_log2.log`). A batch reads the weights once for B tokens instead of B times, so what can be saved is only the part of the kernel that is not per-token work, and that can be counted on the kernel this project runs. In the 2-bit code-mask matvec (`port/esp32p4/pie_gemv.S`), one quantisation group of 128 weights costs about 52 instructions: 2 weight loads, 16 masks, 8 shifts, 16 multiply-accumulates, and about a dozen that turn the group's integer sum into a float and add it to the row. Of those, only the 2 weight loads and the 6 that fetch and unbias the group's norm and coefficient are shared by every token in the batch. The masks and shifts cannot be: the vector unit has eight registers, so a group's masked codes cannot sit there while the next token is multiplied, and its horizontal accumulator holds one sum at a time, so a group has to be finished - multiply, take the sum out, clear the accumulator - before the next token starts. Four tokens therefore cost near 184 instructions where four separate calls cost 208: **1.13x on the largest stage, which is ~4 ms back out of the 101 ms an input token costs** (the phi matrices add under 1 ms, and nothing at all comes off a generated token). The rest of the price is the forward pass rebuilt a layer at a time (per-token state, per-token rotary tables, causal masking inside the batch, engram history in token order), compared against the current path before any of it is trusted. Repeated prompt tokens in this server mostly come from a conversation, and a conversation's second turn does not re-decode them at all (see "Continuing a conversation"). Counted like this, batching prefill is not worth what it costs, so it is not implemented.

4. Taking the matvec's float tail off the core that reads. Each group ends with about a dozen instructions that turn its integer sum into a float and add it to the row - none of that touches the bus, so another core could do it while this one kept reading. Tried and measured (`!micro`, `matvec_tail_split.txt`): the stream without the tail is 0.71 cycles per weight, the tail is 0.12, and the kernel as shipped is 0.83. The two phases add exactly, so splitting them only re-divides the same work - the best balanced split (one core streams 41.5% of the rows and does every tail, the other streams the rest) puts both cores back at 0.415 cycles per weight, which is what they do now. The split itself is sound: the sums and the C tail reproduce the shipped kernel's row values bit for bit (`maxabs = 0`). What is left over in the model - the 10 ms between 37.5 and the two floors - is the other code of 27 layers displacing this kernel's caches, which no arrangement of this kernel's own instructions addresses.

## What one operation costs on this core

`!arith` measures each loop shape on a 2048-element buffer in internal memory with the data already in cache, one core, 3000 passes (`arith_probe.log`).

| loop shape | cycles per element | used by |
|---|---|---|
| `d += a[i]*b[i]`, one dependent chain | 7.05 | - |
| same, 2 independent chains | 4.53 | - |
| same, 4 independent chains | **3.78** | every sum in the engine: dot products, scaling, the mHC inner loops |
| same, 8 independent chains | 3.41 | - |
| read, multiply, store | 8.05 | the scaling half of every norm |
| read, read, multiply-add, store | 9.06 | residual adds, engram injection |
| read, add, **divide**, store | 27.16 | the end of every sigmoid |
| float to int8 with clamping | 14.09 | quantising |
| one `nd_expf` | 61.76 | activation functions, attention gate, softmax, Sinkhorn |
| one `nd_log1n` | 78.42 (83.4 on the Sinkhorn's own arguments) | Sinkhorn |

- **Sums are at the core's limit.** Four chains cost 3.78, eight cost 3.41: this FPU is not pipelined, and every sum in the engine already uses four chains. That is within 10% of what the hardware issues for float data, and no rewriting of those loops buys more.
- **Division is not a hidden cost.** The same loop without the divide is 8.05, so `div.s` is about 19 cycles. Replacing the divide at the end of a sigmoid would trade model accuracy for under 1 ms per token. Not done.
- **The transcendental functions set the floor for the rest.** One sigmoid is one `exp` plus one divide: ~100 cycles per element. Counting the elements this model actually processes gives the limits below; “worked out” means the operation counts were read from `nd_model.c` and multiplied by the measured costs, not measured as a separate implementation.

| stage | operations per token | worked-out limit | measured | share |
|---|---|---|---|---|
| mHC gating (20 Sinkhorn rounds per layer, one core) | 27 × (656 exp + 160 log + 8 sigmoid) | 3.6 ms | 4.7 ms | 77% |
| mHC mixing (one norm across 2048 values plus two mixing passes) | 27 × (2048 dot + 2048 scale + 2048 fold + 8192 blend) | 3.4 ms | 4.3 ms | 79% |
| activation functions in the MLP and attention | 27,648 elements | 3.5 ms | 4.9 ms | 71% |
| the sum loops on their own | - | 3.41 (8 chains) against the 3.78 used | - | 90% |

Normalisation, activation preparation and the two quantising sub-stages are not in that table: their work goes through several helpers, and giving them an honest limit would need separate implementations, which were not built. A stage with no limit next to it is a stage whose cost has not been checked; this says so instead of filling in a number.

Reading these tables together answers “how close to the hardware is this”: the stages that move weight bytes run at 74-90% of the measured bandwidth ceiling and within 3% of the same kernel's cost when its data is already in memory; the stages that do arithmetic run at 78-95% of what this core's own operations allow, and their sums at 90% of its float throughput. The remaining 5-25% is the second and third arrays of an element-wise loop, its writes, and the part of a matvec's reading that is not overlapped. Both are measured, and nothing tried removed them.

## Each stage measured on its own

`!stages` calls the model's own stage functions on its own buffers a few hundred times and multiplies by how often a token calls them (counts read from `nd_model.c`). `stages_probe.log`, compared with the in-model breakdown in `measure_20261201_052918.log`.

| stage | µs per call, both cores | one core | per token, measured alone | in-model stage (which is larger) |
|---|---|---|---|---|
| norm across the 2048 flattened lanes | 60.8 | 60.8 | 1.64 ms | mixing: 4.3 ms |
| mixing pass 1 (fold lanes) | 19.8 | 23.0 | 0.54 ms | mixing |
| mixing pass 2 (blend and write) | 59.8 | 101.7 | 1.61 ms | mixing |
| normalisation (three per layer plus the final one) | 41.2 | 41.2 | 3.38 ms | normalisation: 6.2 ms |
| per-head normalisation | 43.6 | 43.6 | 2.36 ms | normalisation |
| rotary application | 11.0 | 10.9 | 0.60 ms | normalisation |
| Sinkhorn 4×4, 20 rounds | 139.2 | 140.8 | 3.76 ms | gating: 4.7 ms |
| dot product over 512 | 4.93 | 4.93 | - | the inner loop of all of the above |

- Normalisation costs 6.34 ms measured alone and 6.2 ms inside a token: there is nothing left to win there, and its cost is the per-operation table above.
- Mixing is at 88% and gating at 80% of their own standalone cost (3.79 ms becomes 4.3, 3.8 becomes 4.7). That 1.2 ms is the whole remaining interference budget on the arithmetic side: 27 layers of other code displacing the branch predictors and the cache of the core that is not doing the matrix work.
- The Sinkhorn runs at 95% of its own exponentials and logarithms: 55,678 cycles measured for one 4×4 matrix, against 53,061 for the 20 rounds × (32 exp + 8 log) it performs. Its length is not ours to shorten - `cactus/cactus/model/architecture.py` runs the same 20 rounds.
- The split's cost is measurable here: mixing pass 2 is the only stage a split genuinely halves (101.7 → 59.8 µs); pass 1 saves 3.2 of 23.0 µs because the handshake is a third of the work; a single normalisation call at 41 µs would become 20.6 + 8.3 = 28.9, which across 82 calls is worth 1.0 ms, and the 2048-value norm would gain 21.9 µs per call, worth 0.6 ms. Both are smaller than the 1.2 ms of interference above, which is why neither is done.
- The engine's dot product measures 3.86 cycles per element against 3.78 for the same shape in `!arith`: 2% from the primitive it is built from.

## The norm split, in detail

A stage whose elements are independent can be handed to the other core and every element comes out identical; a sum cannot, because two half-sums are a different order of addition. So the scaling halves of the norms (`norm_scale_rows`, only for ranges long enough to pay for the handshake: 1024 plain values, 512 with a float16 scale) and the per-head norms (whole heads, `zhead_rows`) are split, and every dot product stays on one core.

| stage | before, µs | after | change |
|---|---|---|---|
| norm across 2048 values | 60.8 | 51.9 | -15% |
| normalisation | 41.2 | 36.9 | -10% |
| per-head normalisation | 43.6 | 32.3 | -26% |
| rotary application | 11.0 | 11.0 | not split: half of it plus a handshake is 13.8 µs, more than it would save |
| Sinkhorn | 139.2 | 138.8 | not split: rounds depend on each other |
| mixing, dot products | unchanged | unchanged | already split, or deliberately not |

The token went from 100 to **98 ms** (`measure_20261201_062217.log`, `normsplit.log`); the short case from 89 to 87 ms/token; one-core decode stayed at 125-126 ms, as it must. Because splitting independent work changes no bits, this was accepted on measurement: the PC output and `CONF 0.9995` unchanged (`pc_after_normsplit.txt`), the board's self-test unchanged, and the README's example request returning the same reasoning, the same two calls, the same 81 tokens. Those confidence figures are from the `powf` rotary table; with the table this project ships, the same requests read 1e-4 higher (0.9944 for that example, `http_example_response.json`).

