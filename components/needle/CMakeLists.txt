# This component is the engine. It is derived from
# https://github.com/andrisgauracs/needle-2-esp32 (Apache-2.0); the repository's
# LICENSE and NOTICE say what came from there and what was added here.
# src/ has no arch-specific code; the ESP_PLATFORM allocation hooks in nd_model.h
# are what route buffers to PSRAM, and port/esp32p4/ holds the only exceptions.
set(needle_srcs
    "src/nd_cact.c" "src/nd_quant.c" "src/nd_model.c"
    "src/nd_tokenizer.c" "src/nd_grammar.c" "src/nd_sample.c")

# The only arch-specific files in the component: hand-written PIE assembly, which
# exists on the P4 (xespv) and nowhere else in this family.
if("${IDF_TARGET}" STREQUAL "esp32p4")
    list(APPEND needle_srcs "port/esp32p4/pie_dot.S" "port/esp32p4/pie_gemv.S"
                            "port/esp32p4/pie_attn.S" "port/esp32p4/pie_fwht.S")
endif()

idf_component_register(SRCS ${needle_srcs}
                       INCLUDE_DIRS "include"
                       REQUIRES heap esp_timer)

# Per-phase timing counters; off by default because the timers add work per layer.
target_compile_options(${COMPONENT_LIB} PRIVATE -DND_PROFILE -Wshadow)

# -DND_SINK_LIBM_LOG=1 replaces the engine's Sinkhorn logarithm with libm's
# logf(), which is how the two were compared on the board (`!log`, and the
# self-test confidence each one produces). Off by default.
if(ND_SINK_LIBM_LOG)
    target_compile_options(${COMPONENT_LIB} PRIVATE -DND_SINK_LIBM_LOG)
endif()

# -DNEEDLE_NO_FMA=ON turns off multiply-add contraction for the component. It
# exists for comparison, not for speed: the ESP32-P4 FPU executes fmadd.s (one
# rounding) where a PC build without an FMA target compiles the same expression
# as mulss+addss (two), and that difference alone moves this model's reported
# confidence by ~1e-4 with the generated text unchanged. Measured in
# ../docs/accuracy.md. With it off the engine is a few ms a token slower.
if(NEEDLE_NO_FMA)
    target_compile_options(${COMPONENT_LIB} PRIVATE -ffp-contract=off)
endif()

# -DND_ROPE_EXACT (default ON) builds the rotary frequency table from
# correctly-rounded square roots and products instead of powf(). IEEE guarantees
# those operations and not powf(), so this is what makes the table bit-identical
# between the P4 and a PC; it costs nothing at decode (the table is built once at
# model open) and costs nothing measurable there. Measured both ways in ../docs/accuracy.md.
# Pass -DND_ROPE_EXACT=OFF to get the library form back and compare.
# -DND_SINKHORN=N changes how many Sinkhorn rounds the mHC gates run. The default
# 20 is what the reference model runs, and the gate matrices are nowhere near
# converged after 20 rounds, so a smaller number is a different model, not a
# faster one: measured at 10 rounds on the board, one extra token appeared in a
# tool call and the reported confidence moved from 0.9944 to 0.9891. It exists to
# price that trade, not to be enabled. See docs/accuracy.md.
set(ND_SINKHORN 20 CACHE STRING "Sinkhorn rounds for the mHC gates (reference model: 20)")
target_compile_definitions(${COMPONENT_LIB} PRIVATE ND_SINKHORN=${ND_SINKHORN})

option(ND_ROPE_EXACT "Build the rotary table from exact operations" ON)
if(ND_ROPE_EXACT)
    target_compile_options(${COMPONENT_LIB} PRIVATE -DND_ROPE_EXACT)
endif()

# -DND_ROPE_F64=ON computes the per-token rotary cos/sin in double and rounds to
# float once. That makes those tables bit-identical between the P4 and a PC (the
# probe prints them: `!libm`), which the float form does not: two conformant
# cosf/sinf differ by 1-8 ulp. It costs 0.6 ms a token and does not make the two
# platforms report the same confidence, so it is off by default. Measured in
# ../docs/accuracy.md.
option(ND_ROPE_F64 "Compute the rotary cos/sin in double, round to float" OFF)
if(ND_ROPE_F64)
    target_compile_options(${COMPONENT_LIB} PRIVATE -DND_ROPE_F64)
endif()
