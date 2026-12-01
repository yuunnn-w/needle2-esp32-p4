/* nd_quant.h - Cactus-Quants kernels.
 *
 * A CQ tensor stores, per group of `group` weights, a codebook index per
 * weight plus one FP16 group norm. The logical weights are
 *
 *     w_group = (codebook[idx] * norm) @ H,     H = Walsh(group)/sqrt(group)
 *
 * H is symmetric and orthonormal, so for a matvec we never have to
 * materialise w:
 *
 *     <w_group, x_group> = <(cb[idx] * norm) @ H, x_group>
 *                        = <cb[idx] * norm, H @ x_group>
 *
 * i.e. transform the *activation* once per group (O(in log group)) and every
 * output row then costs one codebook lookup and one multiply-add per weight,
 * with no dequantised weights in RAM. That is what makes a 45M-parameter model
 * tractable on an LX7 reading weights straight out of flash.
 */
#ifndef ND_QUANT_H
#define ND_QUANT_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "nd_cact.h"

/* The GEMV inner loop runs ~45M times per token. On the ESP32 the definitions
 * are placed in IRAM so they are not fetched through the instruction cache
 * from flash. Applied at the definition only: repeating it on the prototype
 * makes GCC emit conflicting section names. */
#ifdef ESP_PLATFORM
#include "esp_attr.h"
#define ND_HOT IRAM_ATTR
#else
#define ND_HOT
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Round-to-nearest-even to a 32-bit integer, written as the instruction.
 *
 * Every quantiser here runs once per element of the activation it prepares, and
 * lrintf() is a library call: on the P4 that call was most of the cost of the
 * preparation phases. `fcvt.w.s` with the rounding mode spelled out is the same
 * round-to-nearest-even answer the library produces by default, in one
 * instruction. The portable branch is what a build without the FPU conversion
 * would do anyway, and it is left in place so the PC reference and the device
 * quantise identically. */
static inline int32_t nd_rni(float v)
{
#if defined(__riscv)
    int32_t q;

    __asm__("fcvt.w.s %0, %1, rne" : "=r"(q) : "f"(v));
    return q;
#else
    return (int32_t)lrintf(v);
#endif
}

/* v rounded to a signed byte, saturating at +-127. */
static inline int8_t nd_q8(float v)
{
    int32_t q = nd_rni(v);

    if (q > 127)
        q = 127;
    if (q < -127)
        q = -127;
    return (int8_t)q;
}

/* Largest magnitude in a block of floats, found without the FPU.
 *
 * IEEE-754 binary floats order as unsigned integers once the sign bit is
 * cleared, so max(|x|) is a max over masked bit patterns - one integer `max`
 * per element, no compare-and-branch and nothing through the FPU.
 *
 * `fmaxf()` is not the cheap alternative it looks like: picolibc's definition
 * tests both operands for signalling NaN through a library call, and measured on
 * the P4 that doubled the cost of every loop it was put in (27.7 -> 52.5 cycles
 * per quantised element, `!quant`). A NaN in an activation would win here and
 * lose there; an activation carrying a NaN is already wrong wherever it goes.
 */
static inline float nd_max_abs(const float *x, uint32_t n)
{
    uint32_t best = 0;
    uint32_t j;

    for (j = 0; j < n; j++) {
        uint32_t bits;

        memcpy(&bits, &x[j], sizeof(bits));
        bits &= 0x7FFFFFFFu;
        if (bits > best)
            best = bits;
    }

    {
        float v;
        memcpy(&v, &best, sizeof(v));
        return v;
    }
}

/* IEEE half -> float.
 *
 * Inline and branch-free on the normal-number path: this is called once per
 * norm scale, per MLP diagonal and per confidence probe element, which adds up
 * to >100K calls per token. As an out-of-line call it cost more than the
 * arithmetic it feeds. Subnormals and inf/nan fall back to the slow path. */
float nd_f16_slow(uint16_t h);

static inline float nd_f16(uint16_t h)
{
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t bits;
    float    f;

    if (e == 0u || e == 0x1Fu)
        return nd_f16_slow(h);

    bits = ((uint32_t)(h & 0x8000u) << 16) |
           ((e + (127u - 15u)) << 23) |
           ((uint32_t)(h & 0x3FFu) << 13);
    memcpy(&f, &bits, 4);
    return f;
}

/* exp(x), ~5x faster than libm's and accurate to ~1e-7 relative.
 *
 * silu, the attention gate, the engram alpha, Sinkhorn and the attention
 * softmax together make ~30K exponential calls per token; on an LX7 that is
 * software-emulated and measurable. Range-reduce to 2^k * 2^f with f in
 * [-0.5, 0.5], evaluate 2^f with a degree-5 polynomial, and apply 2^k by
 * assembling the exponent field directly. */
static inline float nd_expf(float x)
{
    float    z, f, p;
    int      k;
    uint32_t bits;
    float    scale;

    if (x > 88.0f)  return 3.4028235e38f;
    if (x < -88.0f) return 0.0f;

    z = x * 1.44269504f;               /* x / ln 2 */
    k = (int)(z + (z >= 0.0f ? 0.5f : -0.5f));
    f = z - (float)k;

    p = 0.0013333f;
    p = p * f + 0.0096181f;
    p = p * f + 0.0555041f;
    p = p * f + 0.2402265f;
    p = p * f + 0.6931472f;
    p = p * f + 1.0f;

    bits = (uint32_t)(k + 127) << 23;  /* 2^k */
    memcpy(&scale, &bits, 4);
    return p * scale;
}

/* ln(x) on x in [1,16], |error| ~1e-7 absolute.
 *
 * Only useful in one place, and only because that place guarantees the narrow
 * domain: the mHC Sinkhorn reduces each row (or column) against its own maximum
 * first, so the sum of exponentials it takes the logarithm of contains the
 * maximum's own term exp(0) = 1 and is at most `lanes` - it lands in [1,8] on
 * any model this engine accepts.
 *
 * So: round x to its nearest integer k, take ln(k) from a table, and correct
 * with ln(x) = ln(k) + 2*atanh((x-k)/(x+k)). On that interval |u| <= 1/4, the
 * series truncated after u^9 leaves under 5e-8, and there is no exponent
 * decomposition and no loop. Measured on the board against a double-precision
 * reference over [1,8]: this reaches 1.2e-7 absolute, the same as libm's
 * general-purpose logf, at 88 cycles a call against logf's 172 (`!log`). The
 * version this replaced - which halved x into [1,2] and used eight terms - cost
 * 1.8e-7, and that difference is visible in the model.
 *
 * It is visible because the iteration is ill-conditioned on needle2's real inputs
 * (one phi_res has a log range of 1313 and is nowhere near its fixed point after
 * ND_SINKHORN iterations): 4320 calls a token, and 6e-7 of error per call moved
 * the third self-test query's confidence by 7e-4. `-DND_SINK_LIBM_LOG=1` builds
 * logf in its place if you want to compare them on your own inputs. */
static inline float nd_log1n(float x)
{
    static const float LN_INT[17] = {
        0.0000000f, 0.0000000f, 0.6931472f, 1.0986123f, 1.3862944f,
        1.6094379f, 1.7917595f, 1.9459101f, 2.0794415f, 2.1972246f,
        2.3025851f, 2.3978953f, 2.4849066f, 2.5649494f, 2.6390573f,
        2.7080502f, 2.7725887f
    };
    float r, u, u2, s;
    int   k;

    if (x < 1.0f || x > 16.0f)          /* outside the domain this is written for */
        return logf(x);

    k = (int)(x + 0.5f);
    r = x - (float)k;
    if (r == 0.0f)
        return LN_INT[k];

    u  = r / (x + (float)k);
    u2 = u * u;
    s = 0.1111111f;                  /* 1/9 */
    s = s * u2 + 0.1428571f;         /* 1/7 */
    s = s * u2 + 0.2f;               /* 1/5 */
    s = s * u2 + 0.3333333f;         /* 1/3 */
    s = s * u2 + 1.0f;
    return LN_INT[k] + 2.0f * u * s;
}

/* In-place unnormalised fast Walsh-Hadamard transform. `n` must be a power
 * of two. Apply 1/sqrt(n) yourself if you want the orthonormal H. */
void nd_fwht(float *x, uint32_t n);

/* The same transform on int16 lanes, each stage divided by two: the result is
 * H x / n. `x` must be 16-byte aligned and `n` a power of two >= 16.
 * nd_fwht_s16_scalar is the identical arithmetic with no vector unit in it,
 * which is the number `!fwht` compares it against. */
void nd_fwht_s16(int16_t *x, uint32_t n);
void nd_fwht_s16_scalar(int16_t *x, uint32_t n);

/* Scratch an activation needs before nd_cq_gemv: `in_pad` floats. */
uint32_t nd_cq_scratch(const nd_tensor *t);

/* Prepare an activation for one or more matvecs that share a reduction axis:
 * zero-pads x to in_pad and applies the orthonormal H per group.
 * `xh` must hold nd_cq_scratch(t) floats. Reusable across every tensor with
 * the same (shape[1], group). */
void nd_cq_prepare(const nd_tensor *t, const float *x, float *xh);

/* y[0..out) = W @ x, where `xh` came from nd_cq_prepare on the same tensor. */
void nd_cq_gemv_prepared(const nd_cact *c, const nd_tensor *t, const void *blob,
                         const float *xh, float *y);

/* Same, but only rows [r0, r0+nrows). The mHC phi tensors stack every layer
 * into one tensor, so a layer's slice is a row range. */
void nd_cq_gemv_rows(const nd_cact *c, const nd_tensor *t, const void *blob,
                     const float *xh, uint32_t r0, uint32_t nrows, float *y);

/* Convenience: prepare + matvec. `scratch` holds nd_cq_scratch(t) floats. */
void nd_cq_gemv(const nd_cact *c, const nd_tensor *t, const void *blob,
                const float *x, float *scratch, float *y);

/* ---- 2-bit lookup path -------------------------------------------------
 *
 * At 2 bits the per-weight work (extract index, index the codebook, load the
 * activation, multiply-add) is ~6 instructions, and it repeats for every
 * output row. Since the activation is fixed across rows, precompute instead:
 * for each adjacent PAIR of reduction positions, tabulate the 16 possible
 * partial sums. The inner loop then becomes one indexed load and one add per
 * pair - no multiplies at all.
 *
 * The table is 16 floats per pair (in_pad/2 pairs), built once per prepared
 * activation and shared by every tensor that reduces over it.
 */
static inline uint32_t nd_cq_lut_floats(uint32_t in_pad)
{
    return in_pad / 2 * 16;
}

/* ---- optional row-level parallelism ------------------------------------
 *
 * Every GEMV here is embarrassingly parallel across output rows: each row
 * reads its own slice of weights and writes one output. The engine stays
 * single-threaded and portable by default; a platform can install a splitter
 * (the ESP32 build hands half the rows to the second core) and every matvec
 * picks it up. */
typedef void (*nd_row_fn)(void *ctx, uint32_t r0, uint32_t r1);
extern void (*nd_parallel_rows)(nd_row_fn fn, void *ctx, uint32_t nrows);

/* Build the pair table from an already-prepared activation. */
void nd_cq_lut_build(const nd_cact *c, const float *xh, uint32_t in_pad,
                            float *lut);

/* y[0..out) = W @ x for a 2-bit tensor, via the pair table. */
void nd_cq_gemv_lut2(const nd_tensor *t, const void *blob,
                            const float *lut, float *y);

/* Same through the narrow walk (8 weights per step instead of 16). Kept beside
 * the production one so `!micro` can time them in the same run. */
void nd_cq_gemv_lut2_narrow(const nd_tensor *t, const void *blob,
                                  const float *lut, float *y);

/* One matvec in a multi-tensor dispatch: which tensor, where its packed weights
 * are, and where its output goes. */
typedef struct {
    const nd_tensor *t;
    const void      *blob;
    float           *y;
} nd_lut2_spec;

/* All of them over one shared pair table, as a single row split. */
void nd_cq_gemv_lut2_multi(const nd_lut2_spec *specs, uint32_t n,
                                 const float *lut);

/* A row slice of one 4-bit tensor, for tensors that stack every layer into a
 * single table. */
typedef struct {
    const nd_tensor *t;
    const void      *blob;
    float           *y;
    uint32_t         base, nrows;
} nd_row_spec;

/* The phi slices share one prepared activation; dispatching them together costs
 * one core handshake per layer instead of three. */
void nd_cq_gemv_rows_multi(const nd_cact *c, const nd_row_spec *specs,
                                 uint32_t n, const float *xh);

/* ---- 2-bit code-mask path (integer accumulation, no per-weight lookup) ---
 *
 * A 2-bit code is two bits, and every function of two bits is exactly
 *
 *     cb[c] = A + B*u + C*v + D*u*v     u = c&1   v = (c>>1)&1
 *     A = cb[0]  B = cb[1]-cb[0]  C = cb[2]-cb[0]  D = cb[3]-cb[1]-cb[2]+cb[0]
 *
 * For the needle2 codebook (-0.133172, -0.039902, 0.040035, 0.13346) D comes
 * out at 1.5e-4 against a spread of 0.267 - two orders below the terms kept -
 * so cb[c] = A + B*u + C*v is exact to within what the 2-bit weights themselves
 * carry. Splitting the group dot product along that identity,
 *
 *     sum_j cb[c_j]*x_j = A*sum_j x_j + B*sum_j u_j*x_j + C*sum_j v_j*x_j
 *
 * the first sum does not depend on the row at all (one float per quantisation
 * group, built with the activation), and the other two are masks over the
 * packed codes: mask bit plane u with a constant and multiply-add it against a
 * quantised copy of x, mask bit plane v likewise. On the vector unit that is
 * 16 weights per instruction, with no table, no gather and no cache pressure -
 * which is the whole point, because the pair table costs one indexed load and
 * one add per *pair* of weights and is instruction-bound at ~3 cycles a weight.
 *
 * Both masks accumulate into one accumulator (the vector unit has exactly one
 * scalar accumulator, XACC) because the two codebook coefficients are folded
 * into the scales of two quantised copies of the activation, xa and xb:
 *
 *     B*sum(u*x) + C*sum(v*x) = k * sum_j ( u_j*xa_j + 2*v_j*xb_j )
 *     xa_j = round(x_j * 127*B / (M*mx))   xb_j = round(x_j * 127*C / (2*M*mx))
 *     k    = M*mx/127                      M = max(|B|,|C|), mx = max_j |x_j|
 *
 * so the masks are only ever 1 and 2, and each copy fills the int8 range up to
 * 127 or 63. The cost is quantisation of x to 8 bits: on simulated groups of
 * 128 with N(0,1) activations that adds ~1% of a typical output magnitude, and
 * on the real model it left the generated tokens unchanged for every query
 * tried (measurements and the phase tables: README.md §8.5.1-8.5.4).
 */
#define ND_CQ_INT_OFF (-1)       /* use the pair table */
#define ND_CQ_INT_ON  0          /* use the code-mask path */

extern int nd_cq_int_mode;       /* ND_CQ_INT_* ; the engine obeys it at runtime */
extern int nd_cq_int_pie;        /* 0 = C row kernel, 1 = PIE, 2 = PIE with the
                                    activation load folded into the multiply,
                                    3 = that plus a prefetch of the next code line */

/* The vector kernel is written for one group width; a tensor with any other
 * group runs the C reference rather than guessing. */
#define ND_CQ_INT_GROUP 128u

/* Bytes of quantised activation (two int8 copies) and per-group floats. */
uint32_t nd_cq_int_act_bytes(uint32_t in_pad);
uint32_t nd_cq_int_coef_floats(uint32_t ngroup);

/* Build both quantised copies and the per-group constants from an
 * already-prepared activation.
 *
 * `xq` is ordered the way the vector kernel reads it. The weight at index j of
 * a group lives in byte j>>2 of the packed row, at bits 2*(j&3) and
 * 2*(j&3)+1; its two activation values go to plane block (j&3), at offsets
 * (j>>2) for xa and group/4 + (j>>2) for xb. So one group is four plane
 * blocks of group/2 bytes each, and a plane block is 16 vector loads' worth of
 * activations in the order the masked code bytes arrive in.
 *
 * `coef[g*2+0] = A * sum(x_group)` (row-independent, exact float),
 * `coef[g*2+1] = k` as above. The group norms are applied per group per row as
 * before: `y[r] = sum_g norm[r][g] * (coef[g][0] + coef[g][1] * sum_int)`.
 */
void nd_cq_int_build(const nd_cact *c, const float *xh, uint32_t in_pad,
                     uint32_t group, int8_t *xq, float *coef);

/* One 2-bit matvec in an integer batch: which tensor, where its packed rows
 * are, where its output goes. `norms` is derived from the blob. */
typedef struct {
    const nd_tensor *t;
    const void      *blob;
    float           *y;
} nd_int_spec;

/* y = W @ x for every spec, over one shared pair of quantised activations.
 * Portable C reference (and the oracle the vector kernel is checked against);
 * on esp32p4 the same call dispatches to port/esp32p4/pie_gemv.S unless
 * nd_cq_int_pie is 0 or the tensor's group is not ND_CQ_INT_GROUP. */
void nd_cq_gemv_int_multi(const nd_int_spec *specs, uint32_t n, uint32_t in_pad,
                          uint32_t group, const int8_t *xq, const float *coef);

/* Run the portable kernel for rows [r0, r0+nrows) of one spec, on the calling
 * thread. Exported so `!micro` has an exact expectation to compare the vector
 * kernel against. */
void nd_cq_int_rows_ref(const nd_int_spec *sp, uint32_t in_pad, uint32_t group,
                        const int8_t *xq, const float *coef,
                        uint32_t r0, uint32_t nrows);

/* ---- 4-bit codebooks applied once: int8 weights --------------------------
 *
 * The 4-bit codebook has interaction terms 15% of its own spread, so it is not
 * affine in its code bits and the mask kernels above do not apply to it. What
 * does apply is decoding it once, at open, into one signed byte per weight: a
 * token then reads a byte per weight and no table at all. The arithmetic and
 * the error budget are spelled out at the head of the section in nd_quant.c.
 *
 * A `w8` blob is [rows][in_pad] int8 weights followed by the tensor's fp16
 * group norms - the shape the matvec kernels already expect. Build one with
 * nd_cq_w8_encode and keep the tensor for its geometry.
 */
extern int nd_cq_w8_mode;        /* 0 = leave 4-bit tensors on the table path */
extern int nd_cq_w8_pie;         /* 0 = one-deep PIE walk, 1 = two slots per
                                  * stream, 2 = four slots per stream */

uint32_t nd_cq_w8_bytes(const nd_tensor *t);          /* bytes to allocate */
/* One row of quantised activation plus the slack the deepest walk reads past
 * its end: the four-slot pipeline is four 16-byte blocks ahead. */
uint32_t nd_cq_w8_act_bytes(uint32_t in_pad);
uint32_t nd_cq_w8_coef_floats(uint32_t ngroup);

void nd_cq_w8_encode(const nd_cact *c, const nd_tensor *t, const void *blob,
                     int8_t *w8);
/* Portable rows for a w8 blob, same argument shape as the vector kernels: the
 * exact expectation `!micro` compares them against. */
void nd_cq_w8_rows_ref(const int8_t *w, const uint16_t *norms, const int8_t *xq,
                       const float *coef, float *y, uint32_t in_pad,
                       uint32_t group, uint32_t r0, uint32_t r1);
/* From an already-prepared activation: the int8 copy of it and the per-group
 * scale that undoes both scales. coef[g][0] is 0 - there is no offset term. */
void nd_cq_w8_prepare(const nd_cact *c, const float *xh, uint32_t in_pad,
                      uint32_t group, int8_t *xq, float *coef);

/* One dequantised tensor in a batch: geometry, where its int8 blob is, where
 * its output goes, and which rows of it this call owns. */
typedef struct {
    const nd_tensor *t;
    const int8_t    *w8;
    float           *y;
    uint32_t         r0, nrows;
} nd_w8_spec;

void nd_cq_gemv_w8_multi(const nd_w8_spec *specs, uint32_t n, uint32_t in_pad,
                         uint32_t group, const int8_t *xq, const float *coef);

/* A quad table (one byte -> one lookup -> four weights) was tried on the
 * ESP32-S3 and removed: it forced group-outer iteration, used only 32 bytes of
 * every 64-byte cache line, and measured 38% slower there. On the P4 the row
 * order stays sequential, so the only costs are the table size and the build.
 * Floats needed: in_pad/4 * 256 = 64 * in_pad, i.e. 8x the pair table. */
uint32_t nd_cq_quad_floats(uint32_t in_pad);

/* Quad table for an already-prepared activation (same xh as nd_cq_lut_build). */
void nd_cq_quad_build(const nd_cact *c, const float *xh, uint32_t in_pad,
                            float *quad);

/* y[0..out) = W @ x for a 2-bit tensor, via the quad table. */
void nd_cq_gemv_quad(const nd_tensor *t, const void *blob, const float *quad,
                            float *y);

/* y[i] = W[ids[i]] . x, for a prepared activation. Used to score only the
 * tokens a grammar currently permits instead of the whole 8192-row vocabulary. */
void nd_cq_gemv_gather(const nd_cact *c, const nd_tensor *t, const void *blob,
                              const float *xh, const uint32_t *ids, uint32_t n,
                              float *y);

/* ---- PIE (xespv), esp32p4 only ------------------------------------------
 *
 * A 128-bit fixed-point SIMD unit with no intrinsics, so everything that uses
 * it is hand-written assembly in port/esp32p4/. Two shapes live there:
 *
 *   pie_dot.S   - int8 x int16 dot product, which is what the attention score
 *                 is. Both operands must be 16-byte aligned and n a multiple
 *                 of 16.
 *   pie_gemv.S  - the 2-bit code-mask matvec described above: shift the packed
 *                 codes of a group so the next bit plane sits in bits 0-1, mask
 *                 with a constant, multiply-add against the matching block of
 *                 the quantised activation. 16 weights per multiply, one
 *                 accumulator for both bit planes. Written for rows of
 *                 ND_CQ_INT_GROUP weights: a row is ngroup*32 packed bytes, a
 *                 group's two activation blocks are 256 consecutive bytes of
 *                 `xq`, a group's two coefficients are 2 consecutive floats.
 */
#if defined(__riscv_xespv)
#define ND_HAVE_PIE 1
int32_t nd_pie_dot_i8_i16(const int8_t *k, const int16_t *q16, uint32_t n);

void nd_pie_gemv2_rows(const uint8_t *packed, const uint16_t *norms,
                       const int8_t *xq, const float *coef, float *y,
                       uint32_t ngroup, uint32_t r0, uint32_t r1);

/* Same walk, with each activation load folded into the multiply that consumes
 * it (VMULAS.S8.XACC.LD.IP). Identical result, 16 fewer instructions per group. */
void nd_pie_gemv2_rows_fl(const uint8_t *packed, const uint16_t *norms,
                          const int8_t *xq, const float *coef, float *y,
                          uint32_t ngroup, uint32_t r0, uint32_t r1);

/* fl plus a scalar prefetch of the next 64-byte line of packed codes. */
void nd_pie_gemv2_rows_pf(const uint8_t *packed, const uint16_t *norms,
                          const int8_t *xq, const float *coef, float *y,
                          uint32_t ngroup, uint32_t r0, uint32_t r1);

/* Same walk, stopped at each group's integer sum: ngroup int32 per row, written
 * from the start of `sums` (rows r0..r1-1), which is what lets a caller process
 * a block at a time out of internal RAM. Measurement only - `!micro mask_stream`
 * prices the read/mask/multiply stream on its own, without the dozen float
 * instructions a group ends with. */
void nd_pie_gemv2_rows_is(const uint8_t *packed, const uint16_t *norms,
                          const int8_t *xq, const float *coef, float *sums,
                          uint32_t ngroup, uint32_t r0, uint32_t r1);

/* Matvec over int8 weights: 16 weights per multiply, nothing to mask. */
void nd_pie_w8_rows(const int8_t *w, const uint16_t *norms, const int8_t *xq,
                    const float *coef, float *y, uint32_t ngroup,
                    uint32_t r0, uint32_t r1);
/* Same walk with two / four registers per stream, so a load finishes while the
 * slots between it and its use are being multiplied. Identical result. */
void nd_pie_w8_rows_p2(const int8_t *w, const uint16_t *norms, const int8_t *xq,
                       const float *coef, float *y, uint32_t ngroup,
                       uint32_t r0, uint32_t r1);
void nd_pie_w8_rows_p4(const int8_t *w, const uint16_t *norms, const int8_t *xq,
                       const float *coef, float *y, uint32_t ngroup,
                       uint32_t r0, uint32_t r1);

/* Attention output accumulation: 16 output lanes of one head, all attended
 * positions, in QACC. See port/esp32p4/pie_attn.S. `_f` folds each block load
 * into the previous position's accumulate and reads 16 bytes past the end. */
void nd_pie_vacc16(const int8_t *v, const int8_t *wq, uint32_t nkeys,
                   int32_t *out);
void nd_pie_vacc16_f(const int8_t *v, const int8_t *wq, uint32_t nkeys,
                     int32_t *out);

/* One Hadamard stage with stride `len` (>= 8) on int16 lanes, divided by two.
 * nd_quant.c's nd_fwht_s16 calls it for every stage wide enough to pair whole
 * registers. See port/esp32p4/pie_fwht.S. */
void nd_pie_fwht_stage(int16_t *x, uint32_t n, uint32_t len);
#endif

/* Reconstruct one dequantised output row into `w` (shape[1] floats).
 * Used for validation and for the engram tables, which are gathered by row
 * rather than streamed as a matvec. `scratch` holds in_pad floats. */
void nd_cq_dequant_row(const nd_cact *c, const nd_tensor *t, const void *blob,
                       uint32_t row, float *scratch, float *w);

#ifdef __cplusplus
}
#endif
#endif /* ND_QUANT_H */
