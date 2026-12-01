# Accuracy: what the fast kernels cost, and what is the same on every machine

[English](accuracy.md) · [简体中文](accuracy.zh-CN.md)

Every number here was measured either on this board (ESP32-P4, 400 MHz dual-core, PSRAM at HEX 250 MHz) or with `host` on a PC, always with `models/needle2.cact`. The commands that produce them are given, so a claim can be re-checked instead of argued about. The capture files named below are kept in `docs/evidence/` on the machine that measured them and are not published - see the note at the top of `benchmarks.md`.

The short version:

- The arithmetic the engine writes itself - the PIE kernels, `nd_expf`, `nd_log1n`, the float16 conversion - is meant to come out the same everywhere, and it does: the twenty values the `!libm` command prints are identical bit for bit on a PC and on this board (`docs/evidence/libm_current_both.txt`).
- Three things are *not* the same by construction, and each was measured against the confidence the model reports: the rotary frequency table (fixed - it is now built only from operations the IEEE standard guarantees to be exact, and is identical on both platforms), the `cos`/`sin` used once per token (can be made identical at a cost of 0.8 ms per token; measured and left off), and fused multiply-add (cannot be turned off without giving up the speed).
- A 1e-7 difference in one operation shows up as a 1e-4 difference in the reported confidence, in a direction nothing predicts. So the confidence figures below are not a quality ranking and no switch here is offered as one. What is the same in every configuration is the answer: the same tokens, the same tool calls.

## Why a 1e-7 difference is visible at all

The mHC mixing matrices are made doubly-stochastic by 20 rounds of Sinkhorn done in log space (`components/needle/src/nd_model.c`, `sinkhorn`). Each round takes one logarithm per row and per column: 160 per layer, **4320 per token**. On this model's real weights the iteration is badly conditioned - one `phi_res` spans a log range of 1313 and is nowhere near converged after 20 rounds - so a 1e-7 difference per call does not wash out; it accumulates into the mixing matrix and changes the number the model reports about itself.

That is also why the normalisation stays in log space: forming the matrix as ordinary floats first changes it by 6e-5, which the 27 layers turn into 0.9941 → 0.9929 on the third self-test question. That is a different model, not a rounding detail. `tools/sinktest.c` compares both forms against a float64 calculation.

## The two logarithms, measured on the board

`!log` walks the range the Sinkhorn actually produces (each row is reduced by its own maximum first, so the value handed to `log` is in [1,8]) and reports cycles per call, with `log((double)x)` as the reference:

| version | cycles per call | largest error against double |
|---|---|---|
| the C library's `logf` (general purpose) | 172.8 | 1.188e-7 |
| `nd_log1n`, current | 83.4 | 1.546e-7 |
| `nd_log1n`, previous version | 88.1 | 1.821e-7 |

Both errors are within one ulp of a float32 result on that range (an ulp is 1.2e-7 below 2 and 2.4e-7 above it). The previous version was not, which is why it was replaced.

## Self-test confidence on both machines

These two tables compare the logarithms only, and predate the change to the rotary table: with the table built the way this project builds it now, the board figures read 1e-4 higher (the PC side is in `docs/evidence/pc_table_builds.txt`). Each column differs from its neighbour by the logarithm alone.

PC:

```bash
cmake -S host -B build-host            # nd_log1n
cmake -S host -B build-host-libmlog -DND_SINK_LIBM_LOG=ON
```

| question | `nd_log1n` | `logf` | previous `nd_log1n` |
|---|---|---|---|
| dim the kitchen lights to 30 percent | 0.9995 | 0.9995 | 0.9994 |
| make the kitchen lights 80 | 0.9996 | 0.9996 | 0.9996 |
| turn off the bathroom lights and set the living room to 45 percent | 0.9936 | 0.9941 | 0.9934 |

Board (`docs/evidence/ab_log2.log`, `docs/evidence/ab_log_libm.log`; the console asks the same questions, `-DND_SINK_LIBM_LOG=ON` builds the other version):

| question | `nd_log1n` | `logf` |
|---|---|---|
| dim the kitchen lights to 30 percent | 0.9993 | 0.9994 - 0.9995 |
| turn off the bathroom lights / living room 45 | 0.9955 | 0.9950 |

**The generated answer is the same in every one of these builds**: same tokens, same `<tool_call>` JSON, same arguments, same number of calls. Only the confidence moves, and it moves in opposite directions on different questions - which is what noise through a badly conditioned iteration looks like, not a systematic loss.

## The confidence of a continued turn

`confidence` is a mean over the tokens a request processes: every token's final hidden state is folded into a running pool, and the head reads that pool when the request ends. The pool belongs to the request rather than to the conversation, so it is put back to where the primed prefix left it at the start of every request (`nd_model_rewind_conf`) - including when the request continues a conversation and so processes fewer prompt tokens.

| the same second turn | what gets pooled | confidence |
|---|---|---|
| decoded from the tool prefix | 59 prompt + 48 generated | 0.9994 |
| continued from remembered tokens | 20 prompt + 48 generated | 0.9925 |

The answer is the same 48 tokens in both rows (`convcheck_shipped.txt`); the number differs by 7e-3 because the two requests pooled different sets of prompt tokens. Read a continued turn's confidence as a statement about that answer, not as comparable with a cold turn's, and do not take a shift of a few thousandths between those two paths as a change in the model.

## What the fast matrix path costs, measured in the same run

The remaining difference between the PC numbers and the board's is not the logarithm; it is the integer matrix path: the 2-bit code-mask kernels and the int8 phi weights add up each group's products as integers inside the PIE accumulator and scale once per group, instead of adding tens of millions of float products per token.

`docs/evidence/ab_cqlut.log` is one boot that changes only that switch (its speed numbers are from that build; with the settings this project ships, the same trade is 98 ms/token):

| `!cq` mode | 12-token run, both cores | self-test confidence |
|---|---|---|
| `int` (default: PIE integer kernels) | **100 ms/token** | 0.9993 |
| `lut` (float table lookups) | **187 ms/token** | 0.9994 |

So the fast path buys 1.87x speed for 1e-4 of reported confidence. That is the trade this project makes, and it accounts for about 1e-4 of the distance between the PC's 0.9995 and that board's 0.9993; in the shipped configuration the board reports 0.9994, so the distance is 1e-4. The rest of that distance is measured below, and it turns out to be more than one thing.

## The PC/board difference, item by item

Both logarithm versions decode at 99-100 ms/token and 101 ms/token - which is the 0.96 ms the `!log` numbers predict for 4320 calls.

**Number of cores: no.** `cores_conf.log` asks the self-test question with the work split across both cores and with `!cores 1`:

| board setting | self-test confidence | request time |
|---|---|---|
| both cores (default) | 0.9993 | 2474 ms, 23 tokens |
| one core (`!cores 1`) | 0.9993 | 3647 ms, 23 tokens |

**The C library: no.** `nd_libm_fingerprint` evaluates the expressions the engine takes from the library - `sqrtf`, `cosf`/`sinf` at the arguments the rotary tables actually reach, `powf` in exactly the `1/theta^(2i/head_dim)` form the code uses, `expf`, `logf` - plus the engine's own `nd_expf`/`nd_log1n` and four values built at run time so no compiler can pre-calculate them, and returns their raw bits. `!libm` on the board and `needle_host --libm` on a PC print the same list in the same order: **20 values, all identical bit for bit** (`libm_current_both.txt`). The library is not where the two machines disagree.

**Fused multiply-add: yes, worth 1e-4 on its own.** The ESP32-P4 executes `a*b + d` as one instruction `fmadd.s`, which rounds once. A PC build with no fused instruction compiles the same source as a multiply and then an add, which rounds twice; the default PC build on this machine contains 500 `addss` and 400 `mulss` in `nd_model.c` and no fused instruction at all. Changing only that flag moves the number:

| build | self-test confidence | decode |
|---|---|---|
| PC, default (multiply then add) | 0.9995 | 70 tokens/s |
| PC, `-mfma -mavx2` (fused) | **0.9994** | - |
| board, default (fused) | 0.9993 | **98 ms/token** |
| board, `-DNEEDLE_NO_FMA=ON` (not fused) | **0.9994** | 101 ms/token |

(`pc_fma.txt`, `nofma.log`, `restored.log`.) Every row here was measured with the `powf` rotary table; with the table this project ships, the board reads 0.9994 and only the PC row would change, which the next section measures. The answer text, the tool calls and their arguments are the same in all four. So: the reported confidence is sensitive to arithmetic detail at the 1e-7 level, the badly conditioned Sinkhorn amplifies it, the direction is the same on both machines, and fused multiply-add alone accounts for 1e-4 of it.

**The rotary tables: that is the rest.** Making the fusion behaviour match does not make the two machines agree, so `!libm` was extended to ask directly about the tables the model uses rather than about a few test points. All twenty values come out identical, but the tables built with `powf` (what the engine used to do, and what `-DND_ROPE_EXACT=OFF` still does) do not (`libm_pc2.txt`, `libm_board2.log`):

| value | PC | board |
|---|---|---|
| combined bits of the 32 frequencies `1/theta^(2i/64)` (theta = 100000) | 0x0f4b00dd | 0x0f4b00db |
| combined bits of `cosf(pos * inv[i])` for pos = 1 / 20 / 105 / 130 | 0x00586d44, 0x0094bda7, 0x82827a85, 0x0156f6d2 | 0x00586d45, 0x0094bda4, 0x82827a84, 0x0156f6d7 |
| the same for `sinf(pos * inv[i])` | 0x0f9e83d2, 0x83512d85, 0x057716ff, 0x8047fc06 | 0x0f9e83d5, 0x83512d87, 0x057716f2, 0x8047fc06 |

One or two units in the last place, at every position tried, on the values fed to all 27 layers. That is exactly the size that the Sinkhorn turns into 1e-4 of confidence, so the whole PC/board distance is now accounted for: about 1e-4 from multiply-and-add being fused, about 1e-4 from `powf`/`cosf`/`sinf` differing by an ulp in the rotary frequencies.

Why a library may differ here: IEEE 754 requires `+ - * / sqrt fma` to be exact to the rounding, and does **not** require that of `pow`, `exp`, `log`, `sin`, `cos` - a few ulp is conforming. picolibc on the P4 and this PC's library both conform and differ. `cosf(1)`, `cosf(87.3)` and `cosf(300.7)` happened to agree; the model's own frequencies do not.

## Building the table only from operations that are guaranteed: measured, and now the default

`rope_inv_exact` in `components/needle/src/nd_model.c` does this, and `-DND_ROPE_EXACT=OFF` brings the old behaviour back. Here `head_dim/2 = 32 = 2^5`, so `theta^(-2i/64)` is five correctly rounded square roots of `1/theta` combined according to the bits of `i`: at most five multiplications per entry, and no `powf` anywhere. A geometry it cannot express (`head_dim/2` not a power of two) falls back to `powf`.

`docs/evidence/rope_exact_pc.txt` and `docs/evidence/rope_exact_board.log` are the exact-construction build on the two machines; `docs/evidence/libm_pc2.txt` and `docs/evidence/rope_default_board_restored.log` are the `powf` build:

| value | `powf` table, PC / board | exact table, PC / board |
|---|---|---|
| the 32 frequencies | 0x0f4b00dd / 0x0f4b00db - **differ** | 0x0f4b0125 / 0x0f4b0125 - **identical** |
| cosine bits, pos = 1 / 20 / 105 / 130 | 0x00586d44 0x0094bda7 0x82827a85 0x0156f6d2 / 0x00586d45 0x0094bda4 0x82827a84 0x0156f6d7 - differ at all four positions, 1-5 ulp | 0x00586d43 0x0094bddc 0x828279f5 0x0156f670 / 0x00586d42 0x0094bddc 0x828279f3 0x0156f678 - differ at three positions, 1-8 ulp |
| sine bits, same positions | 0x0f9e83d2 0x83512d85 0x057716ff 0x8047fc06 / 0x0f9e83d5 0x83512d87 0x057716f2 0x8047fc06 - differ at three | 0x0f9e83cc 0x83512a7a 0x0577160c 0x8047fb22 / 0x0f9e83cd 0x83512a7a 0x0577160c 0x8047fb22 - **identical at three, one ulp at pos 1** |

Building the table was the part that looked fixable, and it is fixed: with the exact construction the frequency table is identical on both machines and three of the four sine checks stop disagreeing.

What it costs, from the startup line the firmware prints (`EVT coldstart …`):

| build | loading the model (see the note: this step is not repeatable to that precision) | 12-token run, both cores | board self-test | PC answers: kitchen / lights-80 / living-45 |
|---|---|---|---|---|
| `powf` table (`-DND_ROPE_EXACT=OFF`) | 202.8 ms (one sample) | 1177 ms = 98.1 ms/token | 0.9993 | 0.9995 / 0.9996 / 0.9936 |
| exact table (the default) | 130-191 ms over five starts | 1177 ms = 98.1 ms/token | **0.9994** | 0.9995 / 0.9996 / **0.9945** |

(`measure_default_coldstart.log`, `ship_default_board.log`, `rope_exact_coldstart.log`, `pc_table_builds.txt`.) The rest of the start-up is unaffected: 1647 ms to copy 13.7 MB from flash and 370 ms to trim the container, 2.20 s in total.

The frequency table is built once, while loading the model, never per token, so there is no per-token cost to measure - and the decode is indeed the same in both builds (1177 ms against 1177 ms, within the few milliseconds that identical builds differ by between runs). `powf` is simply the slower way to make 32 numbers. That is not measurable in the loading step either: that step varies from 130 to 191 ms between starts of the same build, which is wider than any difference between the two constructions, so no saving at start-up is claimed. Taken together with the table being identical on both machines and the reported confidence being equal or better on every question measured - the only one that moved at all is the badly conditioned one, and it moved up - the exact table is the default and the library call is the option.

**This is not the same as getting identical results everywhere, and the test that proves it failed.** If the two sources of difference were independent, removing both would leave the board matching the PC (which is not fused and now uses the same table). It does not:

| build | self-test confidence | decode |
|---|---|---|
| board, exact table, fused (default) | 0.9994 | 98 ms/token |
| board, exact table, not fused | **0.9992** | 102 ms/token |
| PC, exact table, not fused | 0.9995 | 70 tokens/s |

(`ship_nofma_board.log`, `pc_table_builds.txt`.) Removing the table difference and the fusion difference at once is *worse* than removing either one. That is what a badly conditioned 20-round iteration does to a 1e-7 perturbation: there is no scale of “closeness to exact arithmetic” that maps onto reported confidence, so neither option can be sold as an accuracy setting. They are settings about reproducibility, and the one that costs nothing is the table.

## The last source of difference: the `cos`/`sin` computed per token. Available, priced, not used

The remaining disagreement was those calls themselves: with identical tables the two machines compute the **same arguments** and still get answers 1-8 ulp apart, because IEEE says nothing about `sin`/`cos`.

That can be closed without writing a trigonometric function by hand: `nd_cos_f` / `nd_sin_f` in `nd_model.c` compute the function in **double** and round to float once (`-DND_ROPE_F64=ON`). A correct double result is within a few double ulp - about 1e-16 - of the true value, while a float has 1e-7 of room, so both machines round to the same float. The angle itself is already the same everywhere: `pos` and `rope_inv[i]` are exact in double, a double multiply is correctly rounded, and rounding that product to float is exactly what a float multiply produces.

It works. `rope_f64_off_board.log` against `trig_f64_pc.txt` and `trig_f64_board.log` (the command prints the bits of the tables the model really uses, and the three values themselves):

| value | float version, PC / board | double version, PC / board |
|---|---|---|
| the 32 frequencies | 0x0f4b0125 / 0x0f4b0125 - same | 0x0f4b0125 / 0x0f4b0125 - same |
| cosines at pos 1 / 20 / 105 / 130 | 0x00586d43 0x0094bddc 0x828279f5 0x0156f670 / 0x00586d42 0x0094bddc 0x828279f3 0x0156f678 - **differ at three** | 0x00586d43 0x0094bd90 0x828279d4 0x0156f664 / the same - **all four identical** |
| sines at the same positions | 0x0f9e83cc 0x83512a7a 0x0577160c 0x8047fb22 / 0x0f9e83cd 0x83512a7a 0x0577160c 0x8047fb22 - **differs at one** | 0x0f9e83cc 0x83512b9f 0x0577162e 0x8047fafb / the same - **all four identical** |

Nine out of nine: every rotary value the model uses is now the same bits on both machines. What it costs and what it buys, measured as three boots per configuration (12 tokens each, both cores):

| build | 12-token run over three boots | board self-test | PC answers: kitchen / lights-80 / living-45 |
|---|---|---|---|
| float `cosf`/`sinf` (default) | 1175, 1175, 1175, 1175, 1177, 1178 ms | 0.9994 | 0.9995 / 0.9996 / 0.9945 |
| `-DND_ROPE_F64=ON` | 1184, 1184, 1184, 1185, 1184, 1186 ms | 0.9993 | 0.9995 / 0.9996 / **0.9929** |

(`rope_f64_off_board.log`, `rope_f64_on_measure_1.log`, `rope_f64_on_measure_2.log`, `rope_f64_on_measure_3.log`, `pc_rope_f64.txt`.) The two ranges do not overlap, which is why the price can be stated: 64 double calls per token cost **0.8 ms per token** (98 → 99). In exchange the model's own confidence went *down* on the board and down by 1.6e-3 on the one PC question that reacts to anything - the same non-monotone behaviour described above.

So the last property that “reproducibility would give you if you tried hard enough” is available, priced, and off: it makes the rotary path identical on both machines and changes no number anyone reads for the better. The default stays with float, and `!libm` prints both sides so the claim can be checked instead of taken on trust.

## The same source on a third compiler, on this same PC

`host` also builds with Visual Studio (`cmake -S host -B build-host` picks it up when no generator is named; the warning flags are set per compiler in `host/CMakeLists.txt`). That is a third C library on the same model and the same machine, and it agrees with what the board says:

| build | rotary table | cosine/sine bits | answers: kitchen / lights-80 / living-45 |
|---|---|---|---|
| GCC (w64devkit), the reference path here | 0x0f4b0125 | as in `trig_f64_pc.txt` | 0.9995 / 0.9996 / 0.9945 |
| MSVC (UCRT) | 0x0f4b0125 - the same | identical to the GCC row | **0.9994** / 0.9996 / **0.9935** |

`pc_toolchains.txt` and `pc_msvc_build.txt`. The generated answer is the same in both (the difference between their `RAW` blocks is empty). So a shift of two thousandths in reported confidence is not a PC-versus-microcontroller story either: two PC compilers on the same machine differ by the same amount. This is why the engine promises one thing and not the other: the same tokens everywhere, the same bytes in the tables it computes, and a confidence figure that has to be read together with the build that produced it.

## Running fewer Sinkhorn rounds: measured, and why 20 stays

The iteration count is the one remaining knob that looks like free speed: the gates spend 4.7 ms per token in 540 Sinkhorn calls, and the matrix sizes are 4x4 and 2x2. `!sink <n>` on the board and `--sink <n>` in the PC harness change it at run time, and `-DND_SINKHORN=<n>` sets the compiled default, so this can be measured on any machine.

Board, one boot, `!bench 12` between changes:

| rounds | 12-token run | the 81-token example request |
|---|---|---|
| 20 (default) | 1181, 1190 ms | 81 tokens, confidence 0.9944 |
| 15 | 1167 ms | 82 tokens, 0.9897 |
| 10 | 1166 ms | - |
| 20 again | 1190 ms | - |

(`sinkhorn_rounds_board.log`.) So 10 rounds buys about 1.2% - and the answer itself changes, one extra token and a different argument set. On the deterministic PC path the same reduction is much worse:

| rounds | kitchen-30 | kitchen-80 | bathroom + living room |
|---|---|---|---|
| 20 | 0.9995, 23 tokens | 0.9996, 43 tokens | 0.9945, 81 tokens |
| 15 | 0.9938, 23 tokens | 0.9890, 49 tokens | 0.9557, 90 tokens |
| 12 | - | - | 0.3016, 90 tokens |
| 10 | - | - | 0.0363, 88 tokens |
| 6 | - | - | 0.0000, 96 tokens (cut off) |

The gates are not near their fixed point after 20 rounds, so removing rounds is not "slightly less accurate arithmetic" - it changes the mixing matrices, and the model starts giving different and clearly worse answers. A 1.2% speed gain is not worth a different model, so 20 stays as the default and the knob stays available for anyone who wants to see this for themselves.

## What counts as a safe change here

Two rules, both following from the measurements above:

- **Dividing up work that does not depend on itself is exact, and is allowed.** Any stage whose elements are independent - the scaling half of a normalisation, an activation function, an attention gate, the per-item work of the confidence pool - can be handed to the other core in ranges, and every element comes out identical because it is the same arithmetic. That is how the norm scaling and the per-head normalisations came to be divided (100 → 98 ms/token), and the change was accepted only after `docs/evidence/pc_after_normsplit.txt` showed the PC answer and `CONF 0.9995` unchanged and the board's self-test unchanged at 0.9993 (that capture is from the `powf` table; the same check reads 0.9994 now). The current form of that check is `tools/pc_board_parity.py`: it asks the PC and the board the same three questions and compares the answers character by character (`docs/evidence/pc_board_parity.txt`: 94, 159 and 292 characters, all identical).
- **Dividing up a sum changes the model, and is not allowed.** Two half-sums added together are a different order of addition. The mHC Sinkhorn showed what that costs here: a 6e-7 difference per call moved the third self-test question's confidence by 7e-4. That is why every dot product inside a normalisation stays on one core, even though splitting it would be worth about a millisecond per token.

## What this project keeps, and why

`nd_log1n` stays in the default build: it is 2.1x cheaper than `logf`, within one ulp on the only range it is called with, and on the deterministic PC path it reproduces `logf`'s answers for the confidence on two of the three self-test questions. `logf` remains selectable with `-DND_SINK_LIBM_LOG=ON` (PC and board) so the comparison can be repeated on other inputs.

The rotary table went the other way: the exact construction is the default because it costs nothing during generation, is identical on both machines and is never worse in any confidence measured here; `-DND_ROPE_EXACT=OFF` stays in both build systems (`cmake -S host -B build-host -DND_ROPE_EXACT=OFF`, or `tools/build.sh -DND_ROPE_EXACT=OFF`) so the comparison can be repeated.

The trigonometry on top of that table stays in float. `-DND_ROPE_F64=ON` does deliver the property - nine rotary values identical between this board and a PC - but it costs 0.8 ms per token and moved the model's own confidence the wrong way on both machines. Something that costs speed and buys no agreement in the numbers anyone reads is an option, not a default; the option is there and the command prints both sides so the trade can be measured again. One caution when changing either default in an existing build directory: CMake keeps the value it was first configured with, so an older directory needs `-DND_ROPE_EXACT=ON` passed once, or its `CMakeCache.txt` removed.

Read the third question's confidence as a range, not a value: it is the badly conditioned one, and every 1e-7 change in that logarithm moves it by several 1e-4, not always in the same direction across questions. What is stable across all of these builds and settings is the answer: the same tokens, the same `<tool_call>` arguments, the same number of calls.
