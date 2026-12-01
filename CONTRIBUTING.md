# Contributing

[English](CONTRIBUTING.md) · [简体中文](CONTRIBUTING.zh-CN.md)

## Before you change anything

Start with the three that need no device - they are what CI runs on every push to `main`:

```bash
python3 tools/pc_check.py --build       # PC build of the engine, answers vs tests/expected/
./build-host/engine_tests models/needle2.cact tools/lights.json  # the engine's own checks
python3 tools/check_docs.py            # the rules the docs keep for themselves
```

Then, with a board attached:

```bash
tools/build.sh && tools/flash.sh && tools/measure.sh
python tools/pc_board_parity.py --host <board>:8080
python tools/http_matrix.py --host <board>:8080 --rounds 3
python tools/two_clients.py --host <board>
python tools/multi_turn.py --host <board>
python tools/stream_check.py --host <board>:8080
```

and over the serial console `!convcheck`, which answers the same two-turn conversation two ways - one port continuing from the tokens it already decoded, the other decoding those same tokens again - and compares them.

Run them before and after your change, and keep the output in `docs/evidence/` if a number in the docs depends on it - that directory is not published, and neither are the captures inside it. Every number in `README.md` and `docs/` names the run it came from; a claim with no named run behind it should not be added, and a claim that cannot be re-measured with the commands above should not be made.

## What is safe to change

- Work that is independent per element (a norm's scaling pass, an activation function, a matrix row) can be split across the two cores; the output is bit-identical, so it can be accepted on timing alone.
- Work that adds up a result (a dot product, a softmax, a normalisation sum) must stay on one core. Two half-sums are a different order of addition, and on this model that changes the answer: the mHC Sinkhorn turns a 1e-7 difference into a 1e-4 change in the confidence the model reports.
- Anything that changes rounding, a transcendental function, or the number of Sinkhorn iterations changes the model. If you change one, quote the answer text and the confidence from both the PC and the board, not just a benchmark.
- A port that continues a conversation uses the tokens it kept from the previous request. That is only correct when the request's ids match the kept ones and the model is still standing where they ended, which is what `conv_pos`/`conv_egpos`/`conv_hist` are checked against. If you touch what a session holds (the primed prefix, `nd_model_rewind`, `nd_model_rewind_conf`, the ids recorded in `conv[]`), `!convcheck` has to report `same_ids=1 same_answer=1`.
- Speed numbers carry about ±1%. Only back-to-back measurements in the same boot count as evidence; see "How stable these numbers are" in `docs/benchmarks.md`.

## House rules

- `components/needle/` is portable C plus the ESP32-P4 assembly in its `port/` directory. Nothing in `src/` may include an Espressif header; that is what keeps the PC harness honest as a reference.
- A machine can build with its own network by copying `main/wifi_local.example.cmake` to `main/wifi_local.cmake`. That file is ignored, and no SSID or password belongs in a commit; the captures in `docs/evidence/` write the network name as `<network>`.
- Keep the five board checks (`pc_board_parity`, `http_matrix`, `two_clients`, `multi_turn`, `stream_check`) and `!convcheck` working. They are the test suite.
- Comments say why something is the way it is and name the measurement behind it. If a number moved, update the comment and the doc that quotes it.
- Documentation is plain: describe what was measured and what follows. No changelog-style narration, and no claim about a change smaller than the measurement's own uncertainty.
