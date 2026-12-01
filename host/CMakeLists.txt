cmake_minimum_required(VERSION 3.16)
project(needle_host C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Warning flags, in the form each compiler understands. The engine is plain C with
# no platform headers, so the host harness builds with either toolchain; keeping
# the flags guarded is what lets someone with Visual Studio run the same reference
# path (and /fsanitize=address with it) that the -Werror GCC build runs here.
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wno-unused-parameter -Wshadow -Werror)
elseif(MSVC)
  add_compile_options(/W4)
endif()

# -DND_SINK_LIBM_LOG=ON puts libm's logf back where nd_log1n is: the two were
# compared with this, on the PC harness, against each other and against a float64
# reference implementation of the same iteration.
option(ND_SINK_LIBM_LOG "Use libm logf in the mHC Sinkhorn" OFF)
if(ND_SINK_LIBM_LOG)
    add_compile_definitions(ND_SINK_LIBM_LOG)
endif()

# -DND_ROPE_EXACT (default ON) is the same switch as in the IDF build: the
# rotary table comes from the correctly-rounded square-root construction rather
# than powf(), which is how the two tables were compared byte for byte
# (`needle_host --libm` and the board's !libm). Pass =OFF for the powf form.
option(ND_ROPE_EXACT "Build the rotary table from exact operations" ON)
if(ND_ROPE_EXACT)
    add_compile_definitions(ND_ROPE_EXACT)
endif()

# -DND_ROPE_F64=ON is the same switch as in the IDF build: the per-token rotary
# cos/sin are computed in double and rounded to float, which is what makes those
# tables bit-identical on both platforms. Off by default (0.6 ms a token, no
# change in what the model reports); ../docs/accuracy.md has both measurements.
option(ND_ROPE_F64 "Compute the rotary cos/sin in double, round to float" OFF)
if(ND_ROPE_F64)
    add_compile_definitions(ND_ROPE_F64)
endif()

set(ENGINE ${CMAKE_CURRENT_SOURCE_DIR}/../components/needle)
file(GLOB ENGINE_SRC ${ENGINE}/src/*.c)

add_library(needle_engine STATIC ${ENGINE_SRC})
target_include_directories(needle_engine PUBLIC ${ENGINE}/include)
if(NOT MSVC)
    target_link_libraries(needle_engine PUBLIC m)
endif()

# Host-only diagnostics: -DND_DEBUG_SINK=ON prints the numeric range of every
# mHC sinkhorn input, which is how a kernel rewrite gets checked against the
# real value distribution instead of a synthetic one.
option(ND_DEBUG_SINK "print mHC sinkhorn input ranges" OFF)
if(ND_DEBUG_SINK)
  target_compile_definitions(needle_engine PRIVATE ND_SINK_DEBUG)
endif()

add_executable(needle_host harness.c)
target_link_libraries(needle_host PRIVATE needle_engine)

# The engine tests: same library, no hardware. Built here because this is the
# CMake project that already compiles the engine portably; run it with
#   ./build-host/engine_tests models/needle2.cact tools/lights.json
add_executable(engine_tests ${CMAKE_CURRENT_SOURCE_DIR}/../tests/engine_tests.c)
target_include_directories(engine_tests PRIVATE ${ENGINE}/include)
target_link_libraries(engine_tests PRIVATE needle_engine)
