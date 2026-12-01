#include "nd_quant.h"

#include <math.h>
#include <string.h>

float nd_f16_slow(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x3FFu;
    uint32_t bits;

    if (exp == 0) {
        if (man == 0) {
            bits = sign; /* +-0 */
        } else {
            /* Subnormal: renormalise into a float32 exponent. */
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                exp--;
            }
            man &= 0x3FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13); /* inf / nan */
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }

    {
        float f;
        memcpy(&f, &bits, 4);
        return f;
    }
}

/* Radix-2 butterfly between two offsets of the same block.
 *
 * Every element of a stage takes part in exactly one butterfly, so the
 * butterflies of one stage are independent of each other: carrying four of them
 * with eight live values computes the same sums in the same order as doing them
 * one at a time, bit for bit. What goes away is the loop around each one - and
 * at 128 elements a stage is mostly loop, which is why this is spelled out.
 */
#define ND_FW_B(x, p, q) do {                                        \
    float a_ = (x)[p], b_ = (x)[q];                                 \
    (x)[p] = a_ + b_;                                               \
    (x)[q] = a_ - b_;                                               \
} while (0)

ND_HOT void nd_fwht(float *x, uint32_t n)
{
    uint32_t len;

    for (len = 1; len < n; len <<= 1) {
        uint32_t step = len << 1;
        uint32_t i = 0;

        /* The two narrowest stages have one and two butterflies per block, so
         * four butterflies come from four blocks instead of from one. */
        if (len == 1) {
            for (; i + 8 <= n; i += 8) {
                ND_FW_B(x, i,     i + 1);
                ND_FW_B(x, i + 2, i + 3);
                ND_FW_B(x, i + 4, i + 5);
                ND_FW_B(x, i + 6, i + 7);
            }
            for (; i + 2 <= n; i += 2)
                ND_FW_B(x, i, i + 1);
        } else if (len == 2) {
            for (; i + 8 <= n; i += 8) {
                ND_FW_B(x, i,     i + 2);
                ND_FW_B(x, i + 1, i + 3);
                ND_FW_B(x, i + 4, i + 6);
                ND_FW_B(x, i + 5, i + 7);
            }
            for (; i + 4 <= n; i += 4) {
                ND_FW_B(x, i,     i + 2);
                ND_FW_B(x, i + 1, i + 3);
            }
        } else {
            for (; i < n; i += step) {
                uint32_t j = 0;

                for (; j + 4 <= len; j += 4) {
                    ND_FW_B(x, i + j,     i + j + len);
                    ND_FW_B(x, i + j + 1, i + j + 1 + len);
                    ND_FW_B(x, i + j + 2, i + j + 2 + len);
                    ND_FW_B(x, i + j + 3, i + j + 3 + len);
                }
                for (; j < len; j++)
                    ND_FW_B(x, i + j, i + j + len);
            }
        }
    }
}

/* ------------------------------------------------- fixed-point Hadamard
 *
 * The same transform nd_fwht does in float, done on 8-lane int16 values so the
 * PIE unit can do eight butterflies at a time. Each stage divides by two, which
 * bounds every lane by the largest input magnitude (no overflow in a stage, so
 * the saturating adds never saturate) and makes the result H x / n instead of
 * H x; the engine wants H x / sqrt(n), and the missing 1/sqrt(n) is a constant
 * the quantiser already folds into its per-group coefficients.
 *
 * Rounding is the hardware's - round half away from zero, applied by SAR to
 * each product - and nd_fwht_s16_scalar reproduces it lane for lane, which is
 * what lets `!fwht` measure the vector unit against the same arithmetic rather
 * than against a different one. */
static ND_HOT int16_t s16_half(int32_t v)
{
    if (v >= 0)
        return (int16_t)((v + 1) >> 1);
    return (int16_t)(-((-v + 1) >> 1));
}

static ND_HOT void fwht_stage_s16(int16_t *x, uint32_t n, uint32_t len)
{
    uint32_t i, j;

    for (i = 0; i < n; i += len << 1) {
        for (j = i; j < i + len; j++) {
            int32_t a = x[j], b = x[j + len];

            x[j]       = s16_half(a + b);
            x[j + len] = s16_half(a - b);
        }
    }
}

void nd_fwht_s16_scalar(int16_t *x, uint32_t n)
{
    uint32_t len;

    for (len = 1; len < n; len <<= 1)
        fwht_stage_s16(x, n, len);
}

/* `x` must be 16-byte aligned and `n` a power of two, at least 16: the vector
 * stages pair whole registers, and the three narrowest stages (stride 1, 2, 4)
 * pair values inside one register, which is not what VADD/VSUB lanes do. */
void nd_fwht_s16(int16_t *x, uint32_t n)
{
    uint32_t len;

    for (len = 1; len < n; len <<= 1) {
#if defined(ND_HAVE_PIE)
        if (len >= 8u) {
            nd_pie_fwht_stage(x, n, len);
            continue;
        }
#endif
        fwht_stage_s16(x, n, len);
    }
}

uint32_t nd_cq_scratch(const nd_tensor *t)
{
    return nd_cq_in_pad(t);
}

/* Each quantisation group transforms independently, and for the mHC phi
 * tensors that is 16 groups of 2048/128 - enough work that leaving it on one
 * core costs more than the handshake to split it. */
typedef struct {
    float   *xh;
    uint32_t g;
    float    scale;
} prep_ctx;

static ND_HOT void prep_rows(void *vc, uint32_t g0, uint32_t g1)
{
    const prep_ctx *c = (const prep_ctx *)vc;
    uint32_t        gi;

    for (gi = g0; gi < g1; gi++) {
        float   *blk = c->xh + (size_t)gi * c->g;
        uint32_t  j;

        nd_fwht(blk, c->g);
        for (j = 0; j < c->g; j++)
            blk[j] *= c->scale;
    }
}

void nd_cq_prepare(const nd_tensor *t, const float *x, float *xh)
{
    uint32_t in_pad = nd_cq_in_pad(t);
    uint32_t g      = t->group;
    prep_ctx ctx;

    memcpy(xh, x, t->shape[1] * sizeof(float));
    if (in_pad > t->shape[1])
        memset(xh + t->shape[1], 0, (in_pad - t->shape[1]) * sizeof(float));

    ctx.xh    = xh;
    ctx.g      = g;
    ctx.scale  = 1.0f / sqrtf((float)g);

    nd_parallel_rows(prep_rows, &ctx, in_pad / g);
}

typedef struct {
    const uint8_t  *packed;
    const uint16_t *norms;
    const float    *xh, *cb;
    float          *y;
    uint32_t        ngroup, g, bits, rowbytes, base;
} gemv_ctx;

/* Sum over one group of cb[idx] * xh[j], for the common packings.
 * Indices are an LSB-first bitstream per row: index k occupies bits
 * [k*bits, (k+1)*bits). */
static ND_HOT float dot_group(const uint8_t *p, uint32_t bit_off, uint32_t bits,
                       uint32_t g, const float *cb, const float *xh)
{
    float    s = 0.0f;
    uint32_t j;

    /* Four independent accumulators: a single running sum serialises on the
     * FPU's add latency, which dominates this loop on an LX7. */
    if (bits == 2 && (bit_off & 7u) == 0) {
        const uint8_t *q = p + (bit_off >> 3);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (j = 0; j < g; j += 8) {
            uint8_t b0 = q[0], b1 = q[1];
            q += 2;
            s0 += cb[b0 & 3u]        * xh[j];
            s1 += cb[(b0 >> 2) & 3u] * xh[j + 1];
            s2 += cb[(b0 >> 4) & 3u] * xh[j + 2];
            s3 += cb[(b0 >> 6) & 3u] * xh[j + 3];
            s0 += cb[b1 & 3u]        * xh[j + 4];
            s1 += cb[(b1 >> 2) & 3u] * xh[j + 5];
            s2 += cb[(b1 >> 4) & 3u] * xh[j + 6];
            s3 += cb[(b1 >> 6) & 3u] * xh[j + 7];
        }
        return (s0 + s1) + (s2 + s3);
    }
    if (bits == 4 && (bit_off & 7u) == 0) {
        const uint8_t *q = p + (bit_off >> 3);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (j = 0; j < g; j += 4) {
            uint8_t b0 = q[0], b1 = q[1];
            q += 2;
            s0 += cb[b0 & 15u] * xh[j];
            s1 += cb[b0 >> 4]  * xh[j + 1];
            s2 += cb[b1 & 15u] * xh[j + 2];
            s3 += cb[b1 >> 4]  * xh[j + 3];
        }
        return (s0 + s1) + (s2 + s3);
    }

    /* Generic bit reader (covers bits == 3, and any unaligned start). Only
     * fetches the second byte when the field actually straddles, so the last
     * index of the last row never reads past the blob. */
    for (j = 0; j < g; j++) {
        uint32_t b   = bit_off + j * bits;
        uint32_t byt = b >> 3;
        uint32_t sh  = b & 7u;
        uint32_t w   = p[byt];
        if (sh + bits > 8)
            w |= (uint32_t)p[byt + 1] << 8;
        s += cb[(w >> sh) & ((1u << bits) - 1u)] * xh[j];
    }
    return s;
}

/* Row-range variant. `base` shifts the tensor row that output i maps to, so
 * the mHC phi tensors (all 27 layers stacked into one tensor) can hand out a
 * per-layer slice and still be split across cores. */
static ND_HOT void gemv_rows_offset(void *vc, uint32_t i0, uint32_t i1)
{
    const gemv_ctx *c = (const gemv_ctx *)vc;
    uint32_t        i;

    for (i = i0; i < i1; i++) {
        uint32_t        r   = c->base + i;
        const uint8_t  *row = c->packed + (size_t)r * c->rowbytes;
        const uint16_t *nrm = c->norms + (size_t)r * c->ngroup;
        float           acc = 0.0f;
        uint32_t        gi;

        for (gi = 0; gi < c->ngroup; gi++)
            acc += nd_f16(nrm[gi]) *
                   dot_group(row, gi * c->g * c->bits, c->bits, c->g, c->cb,
                             c->xh + (size_t)gi * c->g);
        c->y[i] = acc;
    }
}

ND_HOT void nd_cq_gemv_rows(const nd_cact *c, const nd_tensor *t, const void *blob,
                     const float *xh, uint32_t r0, uint32_t nrows, float *y)
{
    const uint8_t *packed   = (const uint8_t *)blob;
    uint32_t       out      = t->shape[0];
    uint32_t       rowbytes = nd_cq_row_bytes(t);
    gemv_ctx       ctx;

    ctx.packed   = packed;
    ctx.norms    = (const uint16_t *)(const void *)(packed +
                       (size_t)out * rowbytes);
    ctx.xh       = xh;
    ctx.cb       = nd_cact_codebook(c, t->bits);
    ctx.y        = y;
    ctx.ngroup   = nd_cq_groups(t);
    ctx.g        = t->group;
    ctx.bits     = t->bits;
    ctx.rowbytes = rowbytes;
    ctx.base     = r0;

    nd_parallel_rows(gemv_rows_offset, &ctx, nrows);
}



typedef struct {
    const nd_cact     *c;
    const nd_row_spec *specs;
    const float       *xh;
    uint32_t           n;
} row_multi_ctx;

static ND_HOT void row_multi_rows(void *vc, uint32_t r0, uint32_t r1)
{
    const row_multi_ctx *mc = (const row_multi_ctx *)vc;
    uint32_t             acc = 0;
    uint32_t             s;

    for (s = 0; s < mc->n; s++) {
        const nd_row_spec *sp = &mc->specs[s];
        uint32_t           lo = acc, hi = acc + sp->nrows;
        uint32_t           a = (r0 > lo) ? r0 : lo;
        uint32_t           b = (r1 < hi) ? r1 : hi;
        const uint8_t     *packed = (const uint8_t *)sp->blob;
        uint32_t           out      = sp->t->shape[0];
        uint32_t           rowbytes = nd_cq_row_bytes(sp->t);
        gemv_ctx           c;

        acc = hi;
        if (a >= b)
            continue;

        c.packed   = packed;
        c.norms    = (const uint16_t *)(const void *)(packed +
                         (size_t)out * rowbytes);
        c.xh       = mc->xh;
        c.cb       = nd_cact_codebook(mc->c, sp->t->bits);
        c.y        = sp->y;
        c.ngroup   = nd_cq_groups(sp->t);
        c.g        = sp->t->group;
        c.bits     = sp->t->bits;
        c.rowbytes = rowbytes;
        c.base     = sp->base;

        gemv_rows_offset(&c, a - lo, b - lo);
    }
}

void nd_cq_gemv_rows_multi(const nd_cact *c, const nd_row_spec *specs,
                           uint32_t n, const float *xh)
{
    row_multi_ctx mc;
    uint32_t       total = 0;
    uint32_t       s;

    for (s = 0; s < n; s++)
        total += specs[s].nrows;

    mc.c     = c;
    mc.specs = specs;
    mc.xh    = xh;
    mc.n     = n;

    nd_parallel_rows(row_multi_rows, &mc, total);
}

static ND_HOT void gemv_rows_generic(void *vc, uint32_t r0, uint32_t r1)
{
    const gemv_ctx *c = (const gemv_ctx *)vc;
    uint32_t        r;

    for (r = r0; r < r1; r++) {
        const uint8_t  *row = c->packed + (size_t)r * c->rowbytes;
        const uint16_t *nrm = c->norms + (size_t)r * c->ngroup;
        float           acc = 0.0f;
        uint32_t        gi;

        for (gi = 0; gi < c->ngroup; gi++)
            acc += nd_f16(nrm[gi]) *
                   dot_group(row, gi * c->g * c->bits, c->bits, c->g, c->cb,
                             c->xh + (size_t)gi * c->g);
        c->y[r] = acc;
    }
}

ND_HOT void nd_cq_gemv_prepared(const nd_cact *c, const nd_tensor *t, const void *blob,
                         const float *xh, float *y)
{
    const uint8_t *packed   = (const uint8_t *)blob;
    uint32_t       out      = t->shape[0];
    uint32_t       rowbytes = nd_cq_row_bytes(t);
    gemv_ctx       ctx;

    ctx.packed   = packed;
    ctx.norms    = (const uint16_t *)(const void *)(packed +
                       (size_t)out * rowbytes);
    ctx.xh       = xh;
    ctx.cb       = nd_cact_codebook(c, t->bits);
    ctx.y        = y;
    ctx.ngroup   = nd_cq_groups(t);
    ctx.g        = t->group;
    ctx.bits     = t->bits;
    ctx.rowbytes = rowbytes;

    nd_parallel_rows(gemv_rows_generic, &ctx, out);
}

/* One table per pair of reduction positions: independent, and 256 of them per
 * projection, so this splits over the cores the same way the matvec does. */
typedef struct {
    const float *xh, *cb;
    float       *lut;
} lutb_ctx;

static ND_HOT void lutb_rows(void *vc, uint32_t p0, uint32_t p1)
{
    const lutb_ctx *c = (const lutb_ctx *)vc;
    uint32_t        p;

    /* T[i0 | (i1 << 2)] = cb[i0]*xh[2p] + cb[i1]*xh[2p+1], matching the
     * LSB-first packing (the low 2 bits of a nibble are the earlier weight). */
    for (p = p0; p < p1; p++) {
        float  x0 = c->xh[2 * p];
        float  x1 = c->xh[2 * p + 1];
        const float *cb = c->cb;
        float  a0 = cb[0] * x0, a1 = cb[1] * x0, a2 = cb[2] * x0, a3 = cb[3] * x0;
        float  b0 = cb[0] * x1, b1 = cb[1] * x1, b2 = cb[2] * x1, b3 = cb[3] * x1;
        float *T  = c->lut + (size_t)p * 16;

        T[0]  = a0 + b0; T[1]  = a1 + b0; T[2]  = a2 + b0; T[3]  = a3 + b0;
        T[4]  = a0 + b1; T[5]  = a1 + b1; T[6]  = a2 + b1; T[7]  = a3 + b1;
        T[8]  = a0 + b2; T[9]  = a1 + b2; T[10] = a2 + b2; T[11] = a3 + b2;
        T[12] = a0 + b3; T[13] = a1 + b3; T[14] = a2 + b3; T[15] = a3 + b3;
    }
}

ND_HOT void nd_cq_lut_build(const nd_cact *c, const float *xh, uint32_t in_pad,
                            float *lut)
{
    lutb_ctx ctx;

    ctx.xh  = xh;
    ctx.cb  = nd_cact_codebook(c, 2);
    ctx.lut = lut;

    nd_parallel_rows(lutb_rows, &ctx, in_pad / 2);
}

/* One group's contribution: 8 weights per iteration, four table lookups. */
static ND_HOT float dot_group_lut2(const uint8_t *q, const float *T, uint32_t g)
{
    float    s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    uint32_t j;

    for (j = 0; j < g; j += 8) {
        uint8_t b0 = q[0], b1 = q[1];
        q += 2;
        s0 += T[b0 & 15u];
        s1 += T[16 + (b0 >> 4)];
        s2 += T[32 + (b1 & 15u)];
        s3 += T[48 + (b1 >> 4)];
        T += 64;                      /* 4 pairs consumed */
    }
    return (s0 + s1) + (s2 + s3);
}

/* Same pair table, sixteen weights per step instead of eight. Nothing is
 * removed - the point is to have eight table loads in flight rather than four,
 * because the measured cost of the narrow form is ~3.2 core cycles per weight
 * against ~2.5 instructions per weight. */
static ND_HOT float dot_group_lut2_x4(const uint8_t *q, const float *T, uint32_t g)
{
    float    s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float    s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    uint32_t j = 0;

    for (; j + 16 <= g; j += 16) {
        uint8_t b0 = q[0], b1 = q[1], b2 = q[2], b3 = q[3];
        q += 4;
        s0 += T[  0 + (b0 & 15u)];
        s1 += T[ 16 + (b0 >> 4)];
        s2 += T[ 32 + (b1 & 15u)];
        s3 += T[ 48 + (b1 >> 4)];
        s4 += T[ 64 + (b2 & 15u)];
        s5 += T[ 80 + (b2 >> 4)];
        s6 += T[ 96 + (b3 & 15u)];
        s7 += T[112 + (b3 >> 4)];
        T += 128;                     /* 8 pairs consumed */
    }
    for (; j < g; j += 8) {
        uint8_t b0 = q[0], b1 = q[1];
        q += 2;
        s0 += T[b0 & 15u];
        s1 += T[16 + (b0 >> 4)];
        s2 += T[32 + (b1 & 15u)];
        s3 += T[48 + (b1 >> 4)];
        T += 64;
    }
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

/* ---- 2-bit quad table ---------------------------------------------------
 *
 * One table entry per (group of four columns, weight byte): the byte itself is
 * the index, so the inner loop has no nibble extraction and one add per four
 * weights instead of two. That is the only way found to get under ~2.5
 * instructions per weight on the pair table. The price is a table 8x the pair
 * table - 64 * in_pad floats - and a build that costs ~32K adds per prepared
 * activation. Both are measured, not assumed; see tools/ab.sh and !micro.
 *
 * Value for byte b of quad q = P0[b & 15] + P1[b >> 4], where P0/P1 are the
 * pair tables for columns (4q, 4q+1) and (4q+2, 4q+3). */
uint32_t nd_cq_quad_floats(uint32_t in_pad)
{
    return in_pad / 4 * 256;
}

void nd_cq_quad_build(const nd_cact *c, const float *xh, uint32_t in_pad,
                      float *quad)
{
    const float *cb = nd_cact_codebook(c, 2);
    uint32_t     q;

    for (q = 0; q < in_pad / 4; q++) {
        float   p0[16], p1[16];
        float   a0, a1, a2, a3, b0, b1, b2, b3;
        float  *Q = quad + (size_t)q * 256;
        uint32_t i, j;

        a0 = cb[0] * xh[4 * q];      a1 = cb[1] * xh[4 * q];
        a2 = cb[2] * xh[4 * q];      a3 = cb[3] * xh[4 * q];
        b0 = cb[0] * xh[4 * q + 1];  b1 = cb[1] * xh[4 * q + 1];
        b2 = cb[2] * xh[4 * q + 1];  b3 = cb[3] * xh[4 * q + 1];
        p0[0]  = a0 + b0; p0[1]  = a1 + b0; p0[2]  = a2 + b0; p0[3]  = a3 + b0;
        p0[4]  = a0 + b1; p0[5]  = a1 + b1; p0[6]  = a2 + b1; p0[7]  = a3 + b1;
        p0[8]  = a0 + b2; p0[9]  = a1 + b2; p0[10] = a2 + b2; p0[11] = a3 + b2;
        p0[12] = a0 + b3; p0[13] = a1 + b3; p0[14] = a2 + b3; p0[15] = a3 + b3;

        a0 = cb[0] * xh[4 * q + 2];  a1 = cb[1] * xh[4 * q + 2];
        a2 = cb[2] * xh[4 * q + 2];  a3 = cb[3] * xh[4 * q + 2];
        b0 = cb[0] * xh[4 * q + 3];  b1 = cb[1] * xh[4 * q + 3];
        b2 = cb[2] * xh[4 * q + 3];  b3 = cb[3] * xh[4 * q + 3];
        p1[0]  = a0 + b0; p1[1]  = a1 + b0; p1[2]  = a2 + b0; p1[3]  = a3 + b0;
        p1[4]  = a0 + b1; p1[5]  = a1 + b1; p1[6]  = a2 + b1; p1[7]  = a3 + b1;
        p1[8]  = a0 + b2; p1[9]  = a1 + b2; p1[10] = a2 + b2; p1[11] = a3 + b2;
        p1[12] = a0 + b3; p1[13] = a1 + b3; p1[14] = a2 + b3; p1[15] = a3 + b3;

        for (i = 0; i < 16; i++)
            for (j = 0; j < 16; j++)
                Q[i * 16 + j] = p0[j] + p1[i];
    }
}

static ND_HOT float dot_group_quad(const uint8_t *q, const float *Q, uint32_t g)
{
    float    s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    uint32_t j;

    for (j = 0; j < g; j += 16) {
        s0 += Q[q[0]];
        s1 += Q[256 + q[1]];
        s2 += Q[512 + q[2]];
        s3 += Q[768 + q[3]];
        q += 4;
        Q += 1024;                  /* 4 quads consumed */
    }
    return (s0 + s1) + (s2 + s3);
}

typedef struct {
    const uint8_t   *packed;
    const uint16_t  *norms;
    const float     *quad;
    float           *y;
    uint32_t         ngroup, gbytes, gquads, g, rowbytes;
} quad_ctx;

static ND_HOT void quad_rows(void *vc, uint32_t r0, uint32_t r1)
{
    const quad_ctx *c = (const quad_ctx *)vc;
    uint32_t        r;

    for (r = r0; r < r1; r++) {
        const uint8_t  *row = c->packed + (size_t)r * c->rowbytes;
        const uint16_t *nrm = c->norms + (size_t)r * c->ngroup;
        float           acc = 0.0f;
        uint32_t        gi;

        for (gi = 0; gi < c->ngroup; gi++)
            acc += nd_f16(nrm[gi]) *
                   dot_group_quad(row + (size_t)gi * c->gbytes,
                                  c->quad + (size_t)gi * c->gquads * 256, c->g);
        c->y[r] = acc;
    }
}

void nd_cq_gemv_quad(const nd_tensor *t, const void *blob, const float *quad,
                     float *y)
{
    const uint8_t *packed   = (const uint8_t *)blob;
    uint32_t       out      = t->shape[0];
    uint32_t       g        = t->group;
    uint32_t       rowbytes = nd_cq_row_bytes(t);
    quad_ctx       ctx;

    ctx.packed   = packed;
    ctx.norms    = (const uint16_t *)(const void *)(packed +
                       (size_t)out * rowbytes);
    ctx.quad     = quad;
    ctx.y        = y;
    ctx.ngroup   = nd_cq_groups(t);
    ctx.g        = g;
    ctx.gbytes   = g / 4;
    ctx.gquads   = g / 4;
    ctx.rowbytes = rowbytes;

    nd_parallel_rows(quad_rows, &ctx, out);
}

/* ---- 2-bit code-mask path ------------------------------------------------
 *
 * The portable form of the kernel described in nd_quant.h: one weight at a
 * time, masks instead of table lookups, integer accumulators. It is not the
 * fast one - it exists so that `!micro` has an exact expectation to hold the
 * vector kernel to, and so that a wrong device result can be traced back to a
 * number instead of to a difference between two implementations.
 */
/* On by default: on the P4 the mask path reads only the packed codes, where the
 * pair table reads the codes plus a table several times their size, and that is
 * the difference between 122 ms and 37 ms per token in the projection phase.
 * `!cq lut` puts the table path back. */
int nd_cq_int_mode = ND_CQ_INT_ON;

/* Which of port/esp32p4/pie_gemv.S to run: 0 = the C row kernel even on the
 * P4, 1 = load-then-multiply, 2 = load folded into the multiply (the default:
 * 37.0 ms vs 42.1 ms of projection time per token), 3 = that plus a code-line
 * prefetch, which measured the same as 2 and is kept only for comparison. */
int nd_cq_int_pie = 2;

/* xa and xb, int8, plus one 16-byte block of slack: the folded-load kernel
 * keeps the activation walk one block ahead, so its last load of a row reads
 * one block past the end. */
uint32_t nd_cq_int_act_bytes(uint32_t in_pad)
{
    return in_pad * 2u + 16u;
}

uint32_t nd_cq_int_coef_floats(uint32_t ngroup)
{
    return ngroup * 2u;
}

/* Quantising an activation goes through nd_q8 in nd_quant.h: the rounding there
 * is written as the FPU conversion rather than as lrintf(), and `!quant` on the
 * board measured the two as the same speed. What is not the same is going
 * through the FPU at all, which is why the maximum below is taken in the integer
 * domain.
 *
 * Both builders here work on one quantisation group at a time and groups are
 * independent, so they go through nd_parallel_rows like the Hadamard above them
 * does: unsplit, this phase was one core's worth of work in the middle of every
 * layer. */
typedef struct {
    const float *xh;
    int8_t      *xq;
    float       *coef;
    uint32_t     group, half;
    float        A, B, C, M;
} cq2_ctx;

static ND_HOT void cq2_group(const cq2_ctx *k, uint32_t g)
{
    const float *blk = k->xh + (size_t)g * k->group;
    int8_t      *xg  = k->xq + (size_t)g * k->group * 2;
    float       *cf  = k->coef + (size_t)g * 2;
    float        mx, s = 0.0f, ka, kb;
    uint32_t     best = 0, j;

    /* One pass for both: the running sum, and the largest magnitude as a bit
     * pattern. nd_max_abs does the second alone; here the sum is already walking
     * the same bytes. */
    for (j = 0; j < k->group; j++) {
        uint32_t bits;

        memcpy(&bits, &blk[j], sizeof(bits));
        s    += blk[j];
        bits &= 0x7FFFFFFFu;
        if (bits > best)
            best = bits;
    }
    memcpy(&mx, &best, sizeof(mx));

    if (mx == 0.0f) {
        cf[0] = 0.0f;
        cf[1] = 0.0f;
        memset(xg, 0, k->group * 2);
        return;
    }

    ka = 127.0f * k->B / (k->M * mx);          /* |xa| <= 127            */
    kb = 127.0f * k->C / (2.0f * k->M * mx);   /* |2*xb| <= 127          */

    for (j = 0; j < k->group; j++) {
        int8_t   *pl = xg + (j & 3u) * (k->half * 2);
        uint32_t  p  = j >> 2;

        pl[p]        = nd_q8(blk[j] * ka);
        pl[k->half + p] = nd_q8(blk[j] * kb);
    }

    cf[0] = k->A * s;                  /* row-independent part        */
    cf[1] = k->M * mx / 127.0f;       /* undoes both scales           */
}

static ND_HOT void cq2_rows(void *vc, uint32_t g0, uint32_t g1)
{
    const cq2_ctx *k = (const cq2_ctx *)vc;
    uint32_t       g;

    for (g = g0; g < g1; g++)
        cq2_group(k, g);
}

void nd_cq_int_build(const nd_cact *c, const float *xh, uint32_t in_pad,
                     uint32_t group, int8_t *xq, float *coef)
{
    const float *cb = nd_cact_codebook(c, 2);
    cq2_ctx      k;

    k.xh    = xh;
    k.xq    = xq;
    k.coef  = coef;
    k.group = group;
    k.half  = group / 4;
    k.A     = cb[0];
    k.B     = cb[1] - cb[0];
    k.C     = cb[2] - cb[0];
    k.M     = (fabsf(k.B) > fabsf(k.C)) ? fabsf(k.B) : fabsf(k.C);
    if (k.M == 0.0f)
        k.M = 1.0f;

    nd_parallel_rows(cq2_rows, &k, in_pad / group);
}

typedef struct {
    const uint8_t  *packed;
    const uint16_t *norms;
    const int8_t   *xq;
    const float    *coef;
    float          *y;
    uint32_t        ngroup, group, rowbytes;
} int_ctx;

/* One row: per quantisation group, the integer mask sum over both code planes,
 * then the group's norm and coefficients that turn it into a float. Same
 * arithmetic as the vector kernel, one weight at a time. */
static ND_HOT void int_row(const int_ctx *c, const uint8_t *row,
                           const uint16_t *nrm, float *yout)
{
    uint32_t half = c->group / 4;
    float    acc  = 0.0f;
    uint32_t g;

    for (g = 0; g < c->ngroup; g++) {
        const uint8_t *rp  = row + (size_t)g * half;
        const int8_t  *xg  = c->xq + (size_t)g * c->group * 2;
        const float   *cf  = c->coef + (size_t)g * 2;
        int32_t        sum = 0;
        uint32_t       k, p;

        /* The vector kernel shifts the codes down two bits per plane; indexing
         * the plane directly is the same sum. */
        for (p = 0; p < 4u; p++) {
            const int8_t *pl = xg + p * (half * 2);
            uint32_t      sh = 2u * p;

            for (k = 0; k < half; k++) {
                uint8_t b = rp[k];
                sum += (int32_t)((b >> sh) & 1u) * pl[k];
                sum += (int32_t)((b >> (sh + 1u)) & 1u) * 2 * pl[half + k];
            }
        }
        acc += nd_f16(nrm[g]) * (cf[0] + cf[1] * (float)sum);
    }
    *yout = acc;
}

static ND_HOT void int_rows(void *vc, uint32_t r0, uint32_t r1)
{
    const int_ctx *c = (const int_ctx *)vc;
    uint32_t        r;

    for (r = r0; r < r1; r++)
        int_row(c, c->packed + (size_t)r * c->rowbytes,
                c->norms + (size_t)r * c->ngroup, &c->y[r]);
}

/* Same rows, vector unit. A group width other than the one the assembly was
 * written for quietly falls back to the C kernel above. */
static ND_HOT void int_rows_pick(const int_ctx *c, uint32_t r0, uint32_t r1)
{
#if defined(ND_HAVE_PIE)
    if (nd_cq_int_pie && c->group == ND_CQ_INT_GROUP) {
        if (nd_cq_int_pie >= 3)
            nd_pie_gemv2_rows_pf(c->packed, c->norms, c->xq, c->coef, c->y,
                                 c->ngroup, r0, r1);
        else if (nd_cq_int_pie >= 2)
            nd_pie_gemv2_rows_fl(c->packed, c->norms, c->xq, c->coef, c->y,
                                 c->ngroup, r0, r1);
        else
            nd_pie_gemv2_rows(c->packed, c->norms, c->xq, c->coef, c->y,
                              c->ngroup, r0, r1);
        return;
    }
#endif
    int_rows((void *)c, r0, r1);
}

void nd_cq_int_rows_ref(const nd_int_spec *sp, uint32_t in_pad, uint32_t group,
                        const int8_t *xq, const float *coef,
                        uint32_t r0, uint32_t nrows)
{
    uint32_t       rowbytes = nd_cq_row_bytes(sp->t);
    const uint8_t *packed   = (const uint8_t *)sp->blob;
    int_ctx        c;

    c.packed   = packed;
    c.norms    = (const uint16_t *)(const void *)(packed +
                     (size_t)sp->t->shape[0] * rowbytes);
    c.xq       = xq;
    c.coef     = coef;
    c.y        = sp->y;
    c.ngroup   = in_pad / group;
    c.group    = group;
    c.rowbytes = rowbytes;

    int_rows(&c, r0, r0 + nrows);
}

typedef struct {
    const nd_int_spec *specs;
    uint32_t           n;
    uint32_t           in_pad, group;
    const int8_t      *xq;
    const float       *coef;
} int_multi_ctx;

static ND_HOT void int_multi_rows(void *vc, uint32_t r0, uint32_t r1)
{
    const int_multi_ctx *mc = (const int_multi_ctx *)vc;
    uint32_t             acc = 0;
    uint32_t             s;

    for (s = 0; s < mc->n; s++) {
        const nd_int_spec *sp = &mc->specs[s];
        uint32_t out      = sp->t->shape[0];
        uint32_t rowbytes = nd_cq_row_bytes(sp->t);
        uint32_t lo = acc, hi = acc + out;
        uint32_t a = (r0 > lo) ? r0 : lo;
        uint32_t b = (r1 < hi) ? r1 : hi;
        int_ctx  c;

        acc = hi;
        if (a >= b)
            continue;

        c.packed   = (const uint8_t *)sp->blob;
        c.norms    = (const uint16_t *)(const void *)((const uint8_t *)sp->blob +
                         (size_t)out * rowbytes);
        c.xq       = mc->xq;
        c.coef     = mc->coef;
        c.y        = sp->y;
        c.ngroup   = mc->in_pad / mc->group;
        c.group    = mc->group;
        c.rowbytes = rowbytes;

        int_rows_pick(&c, a - lo, b - lo);
    }
}

void nd_cq_gemv_int_multi(const nd_int_spec *specs, uint32_t n, uint32_t in_pad,
                          uint32_t group, const int8_t *xq, const float *coef)
{
    int_multi_ctx mc;
    uint32_t       total = 0;
    uint32_t       s;

    for (s = 0; s < n; s++)
        total += specs[s].t->shape[0];

    mc.specs  = specs;
    mc.n      = n;
    mc.in_pad = in_pad;
    mc.group  = group;
    mc.xq     = xq;
    mc.coef   = coef;

    nd_parallel_rows(int_multi_rows, &mc, total);
}

/* ---- 4-bit codebooks, applied once at open --------------------------------
 *
 * The 4-bit codebook is not affine in its code bits: its interaction terms are
 * 15% of its own spread, where the 2-bit one's are 0.06%. So the mask kernel
 * above cannot carry it. What it does allow is applying the codebook once, at
 * open, and keeping one signed byte per weight:
 *
 *   w8[row*in_pad + j] = round(cb4[c_j] * 127 / max|cb4|)
 *   y[r] = sum_g norm[r][g] * (coef[g][0] + coef[g][1] * sum_j w8[j] * xq[j])
 *   coef[g][0] = 0,  coef[g][1] = max|cb4| * mx_g / 127^2,
 *   xq[j]      = round(x_j * 127 / mx_g)
 *
 * A token then reads one byte per weight and no table, where the table path
 * reads the codes plus a per-group table several times their size. The weights
 * carry at most half an int8 step, a twelfth of the step the 4-bit codebook
 * already has, so this is noise well under the quantisation the model was
 * trained with - and it is checked against the table path, query for query, in
 * the PC harness.
 *
 * The Hadamard that CQ folds into a group stays on the activation side, exactly
 * as in the 2-bit mask path: (H a) . (H b) is a . b up to the group scale both
 * sides already apply, so raw codebook values are the right partner for a
 * transformed activation.
 */
int nd_cq_w8_mode = 1;
int nd_cq_w8_pie  = 0;

static float cq_codebook_max(const nd_cact *c, uint32_t bits)
{
    const float *cb = nd_cact_codebook(c, bits);
    float        m  = 0.0f;
    uint32_t     k;

    if (!cb)
        return 0.0f;
    for (k = 0; k < (1u << bits); k++)
        if (fabsf(cb[k]) > m)
            m = fabsf(cb[k]);
    return m;
}

/* One row is in_pad weight bytes; the tensor's fp16 group norms follow its
 * rows, in the same [row][group] order they have in a packed tensor. Plus a
 * little slack past the end: the deepest load pipeline reads four 16-byte blocks
 * past the row it is on, and the norms offset is measured from the start of the
 * weights, so the slack only has to exist. */
uint32_t nd_cq_w8_bytes(const nd_tensor *t)
{
    uint32_t in_pad = nd_cq_in_pad(t);

    return t->shape[0] * (in_pad + nd_cq_groups(t) * 2u) + 160u;
}

uint32_t nd_cq_w8_act_bytes(uint32_t in_pad)
{
    return in_pad + 64u;
}

uint32_t nd_cq_w8_coef_floats(uint32_t ngroup)
{
    return ngroup * 2u;
}

void nd_cq_w8_encode(const nd_cact *c, const nd_tensor *t, const void *blob,
                     int8_t *w8)
{
    const uint8_t  *packed   = (const uint8_t *)blob;
    uint32_t        out      = t->shape[0];
    uint32_t        g        = t->group;
    uint32_t        ngroup   = nd_cq_groups(t);
    uint32_t        in_pad   = ngroup * g;
    uint32_t        rowbytes = nd_cq_row_bytes(t);
    const float    *cb       = nd_cact_codebook(c, t->bits);
    float           scale    = 127.0f / cq_codebook_max(c, t->bits);
    uint32_t        r, gi, j;

    for (r = 0; r < out; r++) {
        const uint8_t *p = packed + (size_t)r * rowbytes;
        int8_t        *w = w8 + (size_t)r * in_pad;

        /* Same bit order the table path decodes with (nd_cq_dequant_row),
         * without the norm or the Hadamard: those belong to the activation. */
        for (gi = 0; gi < ngroup; gi++) {
            uint32_t bit_off = gi * g * t->bits;

            for (j = 0; j < g; j++) {
                uint32_t b   = bit_off + j * t->bits;
                uint32_t byt = b >> 3;
                uint32_t sh  = b & 7u;
                uint32_t v   = p[byt];

                if (sh + t->bits > 8u)
                    v |= (uint32_t)p[byt + 1] << 8;
                w[gi * g + j] = nd_q8(cb[(v >> sh) & ((1u << t->bits) - 1u)] * scale);
            }
        }
    }
    memcpy(w8 + (size_t)out * in_pad, packed + (size_t)out * rowbytes,
           (size_t)out * ngroup * 2u);
}

typedef struct {
    const float *xh;
    int8_t      *xq;
    float       *coef;
    uint32_t     group;
    float        cmax;
} cqw8_ctx;

static ND_HOT void cqw8_group(const cqw8_ctx *k, uint32_t g)
{
    const float *blk = k->xh + (size_t)g * k->group;
    int8_t      *xg  = k->xq + (size_t)g * k->group;
    float       *cf  = k->coef + (size_t)g * 2;
    float        mx, s;
    uint32_t     j;

    mx = nd_max_abs(blk, k->group);
    if (mx == 0.0f) {
        cf[0] = cf[1] = 0.0f;
        memset(xg, 0, k->group);
        return;
    }
    s = 127.0f / mx;
    for (j = 0; j < k->group; j++)
        xg[j] = nd_q8(blk[j] * s);
    cf[0] = 0.0f;
    cf[1] = k->cmax * mx / (127.0f * 127.0f);
}

static ND_HOT void cqw8_rows(void *vc, uint32_t g0, uint32_t g1)
{
    const cqw8_ctx *k = (const cqw8_ctx *)vc;
    uint32_t        g;

    for (g = g0; g < g1; g++)
        cqw8_group(k, g);
}

void nd_cq_w8_prepare(const nd_cact *c, const float *xh, uint32_t in_pad,
                      uint32_t group, int8_t *xq, float *coef)
{
    cqw8_ctx k;

    k.xh    = xh;
    k.xq    = xq;
    k.coef  = coef;
    k.group = group;
    k.cmax  = cq_codebook_max(c, 4);

    nd_parallel_rows(cqw8_rows, &k, in_pad / group);
}

typedef struct {
    const int8_t   *w;
    const uint16_t *norms;
    const int8_t   *xq;
    const float    *coef;
    float          *y;
    uint32_t        ngroup, group;
} w8_ctx;

/* One row, one weight at a time: what the vector kernel is checked against, and
 * the path every build without PIE takes. */
static ND_HOT void w8_row(const w8_ctx *c, const int8_t *wr,
                          const uint16_t *nrm, float *yout)
{
    float    acc = 0.0f;
    uint32_t g, j;

    for (g = 0; g < c->ngroup; g++) {
        const int8_t *wg = wr + (size_t)g * c->group;
        const int8_t *xg = c->xq + (size_t)g * c->group;
        const float  *cf = c->coef + (size_t)g * 2;
        int32_t       sum = 0;

        for (j = 0; j < c->group; j++)
            sum += (int32_t)wg[j] * (int32_t)xg[j];
        acc += nd_f16(nrm[g]) * (cf[0] + cf[1] * (float)sum);
    }
    *yout = acc;
}

static ND_HOT void w8_rows(void *vc, uint32_t r0, uint32_t r1)
{
    const w8_ctx *c = (const w8_ctx *)vc;
    uint32_t        r;

    for (r = r0; r < r1; r++)
        w8_row(c, c->w + (size_t)r * c->ngroup * c->group,
               c->norms + (size_t)r * c->ngroup, &c->y[r - r0]);
}

static ND_HOT void w8_rows_pick(const w8_ctx *c, uint32_t r0, uint32_t r1)
{
#if defined(ND_HAVE_PIE)
    if (c->group == ND_CQ_INT_GROUP) {
        if (nd_cq_w8_pie >= 2)
            nd_pie_w8_rows_p4(c->w, c->norms, c->xq, c->coef, c->y,
                              c->ngroup, r0, r1);
        else if (nd_cq_w8_pie >= 1)
            nd_pie_w8_rows_p2(c->w, c->norms, c->xq, c->coef, c->y,
                              c->ngroup, r0, r1);
        else
            nd_pie_w8_rows(c->w, c->norms, c->xq, c->coef, c->y,
                           c->ngroup, r0, r1);
        return;
    }
#endif
    w8_rows((void *)c, r0, r1);
}

void nd_cq_w8_rows_ref(const int8_t *w, const uint16_t *norms, const int8_t *xq,
                       const float *coef, float *y, uint32_t in_pad,
                       uint32_t group, uint32_t r0, uint32_t r1)
{
    w8_ctx c = { w, norms, xq, coef, y, in_pad / group, group };

    w8_rows(&c, r0, r1);
}

typedef struct {
    const nd_w8_spec *specs;
    uint32_t          n;
    uint32_t          in_pad, group;
    const int8_t     *xq;
    const float      *coef;
} w8_multi_ctx;

/* Several tensors that share one quantised activation, split as one row range:
 * the mHC phi slices are 4 + 4 + 16 rows per layer and one handshake covers all
 * three. `y` is written from row 0 of each spec. */
static ND_HOT void w8_multi_rows(void *vc, uint32_t r0, uint32_t r1)
{
    const w8_multi_ctx *mc = (const w8_multi_ctx *)vc;
    uint32_t            acc = 0;
    uint32_t            s;

    for (s = 0; s < mc->n; s++) {
        const nd_w8_spec *sp = &mc->specs[s];
        uint32_t out      = sp->t->shape[0];
        uint32_t lo = acc, hi = acc + sp->nrows;
        uint32_t a = (r0 > lo) ? r0 : lo;
        uint32_t b = (r1 < hi) ? r1 : hi;
        w8_ctx   c;

        acc = hi;
        if (a >= b)
            continue;

        c.w      = sp->w8;
        c.norms  = (const uint16_t *)(const void *)(sp->w8 + (size_t)out * mc->in_pad);
        c.xq     = mc->xq;
        c.coef   = mc->coef;
        c.y      = sp->y + (a - lo);       /* both kernels write from index 0 of y */
        c.ngroup = mc->in_pad / mc->group;
        c.group  = mc->group;

        w8_rows_pick(&c, sp->r0 + (a - lo), sp->r0 + (b - lo));
    }
}

void nd_cq_gemv_w8_multi(const nd_w8_spec *specs, uint32_t n, uint32_t in_pad,
                         uint32_t group, const int8_t *xq, const float *coef)
{
    w8_multi_ctx mc;
    uint32_t       total = 0;
    uint32_t       s;

    for (s = 0; s < n; s++)
        total += specs[s].nrows;

    mc.specs  = specs;
    mc.n      = n;
    mc.in_pad = in_pad;
    mc.group  = group;
    mc.xq     = xq;
    mc.coef   = coef;

    nd_parallel_rows(w8_multi_rows, &mc, total);
}

/* Default splitter: run everything on the calling thread. */
static void rows_serial(nd_row_fn fn, void *ctx, uint32_t nrows)
{
    fn(ctx, 0, nrows);
}

void (*nd_parallel_rows)(nd_row_fn fn, void *ctx, uint32_t nrows) = rows_serial;

typedef struct {
    const nd_tensor *t;
    const uint8_t   *packed;
    const uint16_t  *norms;
    const float     *lut;
    float           *y;
    uint32_t         ngroup, gbytes, gpairs, g, rowbytes;
} lut2_ctx;

static ND_HOT void lut2_rows(void *vc, uint32_t r0, uint32_t r1)
{
    const lut2_ctx *c = (const lut2_ctx *)vc;
    uint32_t        r;

    for (r = r0; r < r1; r++) {
        const uint8_t  *row = c->packed + (size_t)r * c->rowbytes;
        const uint16_t *nrm = c->norms + (size_t)r * c->ngroup;
        float           acc = 0.0f;
        uint32_t        gi;

        for (gi = 0; gi < c->ngroup; gi++)
            acc += nd_f16(nrm[gi]) *
                   dot_group_lut2(row + (size_t)gi * c->gbytes,
                                  c->lut + (size_t)gi * c->gpairs * 16, c->g);
        c->y[r] = acc;
    }
}

static ND_HOT void lut2_rows_x4(void *vc, uint32_t r0, uint32_t r1)
{
    const lut2_ctx *c = (const lut2_ctx *)vc;
    uint32_t        r;

    for (r = r0; r < r1; r++) {
        const uint8_t  *row = c->packed + (size_t)r * c->rowbytes;
        const uint16_t *nrm = c->norms + (size_t)r * c->ngroup;
        float           acc = 0.0f;
        uint32_t        gi;

        for (gi = 0; gi < c->ngroup; gi++)
            acc += nd_f16(nrm[gi]) *
                   dot_group_lut2_x4(row + (size_t)gi * c->gbytes,
                                     c->lut + (size_t)gi * c->gpairs * 16, c->g);
        c->y[r] = acc;
    }
}

static ND_HOT void lut2_run(const nd_tensor *t, const void *blob,
                            const float *lut, float *y, int wide)
{
    const uint8_t *packed   = (const uint8_t *)blob;
    uint32_t       out      = t->shape[0];
    uint32_t       g        = t->group;
    uint32_t       rowbytes = nd_cq_row_bytes(t);
    lut2_ctx       ctx;

    ctx.t        = t;
    ctx.packed   = packed;
    ctx.norms    = (const uint16_t *)(const void *)(packed +
                       (size_t)out * rowbytes);
    ctx.lut      = lut;
    ctx.y        = y;
    ctx.ngroup   = nd_cq_groups(t);
    ctx.g        = g;
    ctx.gbytes   = g / 4;              /* 2 bits per weight */
    ctx.gpairs   = g / 2;
    ctx.rowbytes = rowbytes;

    nd_parallel_rows(wide ? lut2_rows_x4 : lut2_rows, &ctx, out);
}

/* y[0..out) = W @ x for a 2-bit tensor, via the pair table. */
ND_HOT void nd_cq_gemv_lut2(const nd_tensor *t, const void *blob,
                            const float *lut, float *y)
{
    lut2_run(t, blob, lut, y, 1);
}

/* The same matvec through the narrow (8-weights-per-step) walk, kept beside
 * the wide one so `!micro` can time them in the same run. */
ND_HOT void nd_cq_gemv_lut2_narrow(const nd_tensor *t, const void *blob,
                                   const float *lut, float *y)
{
    lut2_run(t, blob, lut, y, 0);
}

/* Several matvecs that share one prepared activation and one pair table: the
 * attention block computes q, k, v and the gate from the same hidden state.
 * As four separate calls that is four core handshakes per layer and four
 * uneven row splits; as one dispatch the handshakes are a quarter of the
 * number and 1536 rows divide evenly instead of 512 and 256. */
typedef struct {
    const nd_lut2_spec *specs;
    const float        *lut;
    uint32_t            n;
} lut2_multi_ctx;

static ND_HOT void lut2_multi_rows(void *vc, uint32_t r0, uint32_t r1)
{
    const lut2_multi_ctx *mc = (const lut2_multi_ctx *)vc;
    uint32_t              acc = 0;
    uint32_t              s;

    for (s = 0; s < mc->n; s++) {
        const nd_lut2_spec *sp = &mc->specs[s];
        uint32_t out      = sp->t->shape[0];
        uint32_t rowbytes = nd_cq_row_bytes(sp->t);
        uint32_t lo       = acc, hi = acc + out;
        uint32_t a = r0 > lo ? r0 : lo;
        uint32_t b = r1 < hi ? r1 : hi;

        acc = hi;
        if (a >= b)
            continue;

        {
            lut2_ctx c;

            c.t        = sp->t;
            c.packed   = (const uint8_t *)sp->blob;
            c.norms    = (const uint16_t *)(const void *)((const uint8_t *)sp->blob +
                              (size_t)out * rowbytes);
            c.lut      = mc->lut;
            c.y        = sp->y;
            c.ngroup   = nd_cq_groups(sp->t);
            c.g        = sp->t->group;
            c.gbytes   = sp->t->group / 4;
            c.gpairs   = sp->t->group / 2;
            c.rowbytes = rowbytes;

            /* Local row indices: y and the packed rows are per-tensor, the
             * concatenated range only decides which core gets which slice. */
            lut2_rows_x4(&c, a - lo, b - lo);
        }
    }
}

void nd_cq_gemv_lut2_multi(const nd_lut2_spec *specs, uint32_t n,
                           const float *lut)
{
    lut2_multi_ctx mc;
    uint32_t        total = 0;
    uint32_t        s;

    for (s = 0; s < n; s++)
        total += specs[s].t->shape[0];

    mc.specs = specs;
    mc.n     = n;
    mc.lut   = lut;

    nd_parallel_rows(lut2_multi_rows, &mc, total);
}

ND_HOT void nd_cq_gemv_gather(const nd_cact *c, const nd_tensor *t, const void *blob,
                              const float *xh, const uint32_t *ids, uint32_t n,
                              float *y)
{
    const uint8_t  *packed   = (const uint8_t *)blob;
    uint32_t        out      = t->shape[0];
    uint32_t        g        = t->group;
    uint32_t        ngroup   = nd_cq_groups(t);
    uint32_t        rowbytes = nd_cq_row_bytes(t);
    const uint16_t *norms    = (const uint16_t *)(const void *)(packed +
                                (size_t)out * rowbytes);
    const float    *cb       = nd_cact_codebook(c, t->bits);
    uint32_t        i;

    for (i = 0; i < n; i++) {
        const uint8_t  *row = packed + (size_t)ids[i] * rowbytes;
        const uint16_t *nrm = norms + (size_t)ids[i] * ngroup;
        float           acc = 0.0f;
        uint32_t        gi;

        for (gi = 0; gi < ngroup; gi++)
            acc += nd_f16(nrm[gi]) *
                   dot_group(row, gi * g * t->bits, t->bits, g, cb,
                             xh + (size_t)gi * g);
        y[i] = acc;
    }
}

void nd_cq_gemv(const nd_cact *c, const nd_tensor *t, const void *blob,
                const float *x, float *scratch, float *y)
{
    nd_cq_prepare(t, x, scratch);
    nd_cq_gemv_prepared(c, t, blob, scratch, y);
}

void nd_cq_dequant_row(const nd_cact *c, const nd_tensor *t, const void *blob,
                       uint32_t row, float *scratch, float *w)
{
    const uint8_t  *packed   = (const uint8_t *)blob;
    uint32_t        out      = t->shape[0];
    uint32_t        g        = t->group;
    uint32_t        ngroup   = nd_cq_groups(t);
    uint32_t        rowbytes = nd_cq_row_bytes(t);
    const uint16_t *norms    = (const uint16_t *)(const void *)(packed +
                                (size_t)out * rowbytes);
    const float    *cb       = nd_cact_codebook(c, t->bits);
    const uint8_t  *p        = packed + (size_t)row * rowbytes;
    const uint16_t *nrm      = norms + (size_t)row * ngroup;
    float           scale    = 1.0f / sqrtf((float)g);
    uint32_t        gi;

    for (gi = 0; gi < ngroup; gi++) {
        float   *blk    = scratch + (size_t)gi * g;
        float    norm   = nd_f16(nrm[gi]);
        uint32_t bit_off = gi * g * t->bits;
        uint32_t j;

        for (j = 0; j < g; j++) {
            uint32_t b   = bit_off + j * t->bits;
            uint32_t byt = b >> 3;
            uint32_t sh  = b & 7u;
            uint32_t v   = p[byt];
            if (sh + t->bits > 8)
                v |= (uint32_t)p[byt + 1] << 8;
            blk[j] = cb[(v >> sh) & ((1u << t->bits) - 1u)] * norm;
        }
        nd_fwht(blk, g);
        for (j = 0; j < g; j++)
            blk[j] *= scale;
    }
    memcpy(w, scratch, t->shape[1] * sizeof(float));
}
