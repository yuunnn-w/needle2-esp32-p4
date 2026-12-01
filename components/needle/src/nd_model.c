#include "nd_model.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef ND_SINK_DEBUG
#include <stdio.h>
#endif

#include "nd_quant.h"
#include "nd_sample.h"      /* ND_SAMPLE_MAX_CAND, the sampling scratch below */

uint64_t nd_prof[ND_P_COUNT];

#ifdef ESP_PLATFORM
#include "esp_timer.h"
#define ND_NOW_US() ((uint64_t)esp_timer_get_time())
#else
#include <time.h>
#define ND_NOW_US() ((uint64_t)(clock() * (1000000.0 / CLOCKS_PER_SEC)))
#endif

/* The per-phase counters are a build-time choice; the wall clock above is also
 * what nd_model_stage_bench times with, which is a run-time request. */
#ifdef ND_PROFILE
#define ND_T0(v) uint64_t v = ND_NOW_US()
#define ND_T1(v, slot) nd_prof[slot] += ND_NOW_US() - (v)
#else
#define ND_T0(v) ((void)0)
#define ND_T1(v, slot) ((void)0)
#endif

#define ND_EPS      1e-6f
#define ND_EG_HIST  16      /* >= (taps-1)*dilation + 1 = 10, power of two */
#ifndef ND_SINKHORN
#define ND_SINKHORN 20
#endif

/* How many Sinkhorn rounds the mHC gates run. The reference model in
 * cactus/cactus/model/architecture.py uses 20 and on its weights that iteration
 * is still far from its fixed point after 20, so the count is part of the model,
 * not a tuning knob - it is a variable only so `!sink` can show what the rest
 * costs. See docs/accuracy.md. */
int nd_sinkhorn_rounds = ND_SINKHORN;

/* A head's output is accumulated 16 lanes at a time, and the V cache is stored
 * in that order (see nd_model.h). */
#define ND_VGROUPS(hd) (((hd) + 15u) / 16u)

/* Engram hash constants (architecture.py). */
#define ND_EG_SEED  0x9E3779B9u
#define ND_EG_PRIME 0x01000193u

/* ------------------------------------------------------------------ utils */

static ND_HOT float sigmoidf_(float x)
{
    if (x >= 0.0f) {
        float e = nd_expf(-x);
        return 1.0f / (1.0f + e);
    }
    {
        float e = nd_expf(x);
        return e / (1.0f + e);
    }
}

/* ------------------------------------------------- splitable element phases
 *
 * The matvec phases are already split across the two cores by the row hook. The
 * elementwise phases around them were not, and on needle2 they are not small:
 * silu is 4.2 ms a token, the attention gate 3.5 ms, the confidence pool 3.5 ms
 * - ~11 ms a token running on one core while the other one waits. Each of these
 * is a map over independent elements (or independent probes), so the same hook
 * applies with the index range standing in for rows.
 *
 * The split has a cost: a handshake is ~8 µs. A range only gets split when its
 * own work is comfortably larger than that, which for these maps means a few
 * hundred transcendental evaluations. */
#define ND_SPLIT_MIN 128u

/* The splitable maps themselves (silu_rows, agate_rows, pool_rows) are defined
 * with the vector kernels they use, further down. */

/* FP16 tensors are read element-wise; they are small (norm scales, gates). */
static ND_HOT float fp16_get(const nd_model *m, const nd_tensor *t, size_t i)
{
    const uint16_t *p = (const uint16_t *)nd_cact_data(&m->c, t);
    return nd_f16(p[i]);
}

/* ----------------------------------------------------- small vector kernels
 *
 * Every reduction here is four independent accumulators over four elements.
 * The single-accumulator form is a multiply-add chain: on an in-order core the
 * next element cannot start until the previous link retires, which costs ~4-5
 * cycles per element instead of the two loads and one FMA it actually needs.
 * Grouping changes which terms are added first, so results differ in the last
 * bits only.
 */

/* a . b */
static ND_HOT float dot_f32(const float *a, const float *b, uint32_t n)
{
    float    d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint32_t i = 0;

    for (; i + 4 <= n; i += 4) {
        d0 += a[i]     * b[i];
        d1 += a[i + 1] * b[i + 1];
        d2 += a[i + 2] * b[i + 2];
        d3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; i++)
        d0 += a[i] * b[i];
    return (d0 + d1) + (d2 + d3);
}

/* o += w * v */
static ND_HOT void axpy_f32(float *o, float w, const float *v, uint32_t n)
{
    uint32_t i = 0;

    for (; i + 4 <= n; i += 4) {
        o[i]     += w * v[i];
        o[i + 1] += w * v[i + 1];
        o[i + 2] += w * v[i + 2];
        o[i + 3] += w * v[i + 3];
    }
    for (; i < n; i++)
        o[i] += w * v[i];
}

/* o *= s */
static ND_HOT void scale_f32(float *o, float s, uint32_t n)
{
    uint32_t i = 0;

    for (; i + 4 <= n; i += 4) {
        o[i]     *= s;
        o[i + 1] *= s;
        o[i + 2] *= s;
        o[i + 3] *= s;
    }
    for (; i < n; i++)
        o[i] *= s;
}

/* q . k where k is the int8 KV cache: every element is a signed byte load, an
 * int->float conversion and a multiply-add, so the same chain argument applies
 * with more force. */
static ND_HOT float dot_qk_i8(const float *q, const int8_t *k, uint32_t n)
{
    float    d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint32_t i = 0;

    for (; i + 4 <= n; i += 4) {
        d0 += q[i]     * (float)k[i];
        d1 += q[i + 1] * (float)k[i + 1];
        d2 += q[i + 2] * (float)k[i + 2];
        d3 += q[i + 3] * (float)k[i + 3];
    }
    for (; i < n; i++)
        d0 += q[i] * (float)k[i];
    return (d0 + d1) + (d2 + d3);
}

/* o += w * v, v from the int8 V cache. Replaced by the 16-lane accumulate in
 * attn_heads, which is the same sum one multiply at a time. */

/* out[i] = silu(out[i] * inv * d2[i]) - the Hadamard MLP's activation. One
 * independent transcendental per element, which is what makes it ~100 cycles an
 * element and worth a handshake. */
typedef struct {
    float          *out;
    const uint16_t *d2;
    float           inv;
} silu_ctx;

static ND_HOT void silu_rows(void *vc, uint32_t i0, uint32_t i1)
{
    const silu_ctx *c = (const silu_ctx *)vc;
    uint32_t        i;

    for (i = i0; i < i1; i++) {
        float z = c->out[i] * c->inv * nd_f16(c->d2[i]);
        c->out[i] = z * sigmoidf_(z);
    }
}

/* attn[i] *= sigmoid(gate[i]) - the same shape of work again. */
typedef struct {
    float       *attn;
    const float *gate;
} agate_ctx;

static ND_HOT void agate_rows(void *vc, uint32_t i0, uint32_t i1)
{
    const agate_ctx *c = (const agate_ctx *)vc;
    uint32_t         i;

    for (i = i0; i < i1; i++)
        c->attn[i] *= sigmoidf_(c->gate[i]);
}

/* Fold one hidden cell into the running softmax pool over probes [k0, k1). The
 * reduction axis is the model dimension, which stays inside one probe's slice, so
 * probes are the unit that divides. */
typedef struct {
    nd_model      *m;
    const float   *cell;
    const float   *probes;
    float          inv_s;
} pool_ctx;

static ND_HOT void pool_rows(void *vc, uint32_t k0, uint32_t k1)
{
    const pool_ctx *c = (const pool_ctx *)vc;
    nd_model       *m  = c->m;
    uint32_t        dm = m->d_model;
    uint32_t        k;

    for (k = k0; k < k1; k++) {
        const float *pr = c->probes + (size_t)k * dm;
        float       *ac = m->pool_acc + (size_t)k * dm;
        float        mx = m->pool_max[k];
        float        z, w;

        z = dot_f32(pr, c->cell, dm) * c->inv_s;

        if (z > mx) {
            float rescale = nd_expf(mx - z);
            scale_f32(ac, rescale, dm);
            m->pool_sum[k] *= rescale;
            m->pool_max[k] = mx = z;
        }
        w = nd_expf(z - mx);
        m->pool_sum[k] += w;
        axpy_f32(ac, w, c->cell, dm);
    }
}

/* The scale half of a norm: out[i] = x[i] * inv, or (1 + scale[i]) * x[i] * inv.
 *
 * Nothing in this map crosses an element index, so the range divides between the
 * cores exactly as matvec rows do - and, which is the point of splitting this
 * half and not the whole norm, every element comes out bit for bit the same
 * whichever core writes it. The reduce that produces `inv` is deliberately left
 * on one core: summing two halves and adding them is a different summation
 * order, and on this model a changed order is a model change, not a faster one.
 *
 * The thresholds are costs, not a guess. A plain scale is a load-multiply-store
 * at 8.05 cycles an element, the one with an fp16 scale is 28 (`!stages`), and a
 * dispatch and barrier is 8.3 us (`!micro sync`), so splitting pays from about
 * 1024 plain elements or 512 fp16-scaled ones. */
typedef struct {
    const float    *x;
    float          *out;
    const uint16_t *scale;          /* null for the plain form */
    float           inv;
} norm_ctx;

static ND_HOT void norm_scale_rows(void *vc, uint32_t i0, uint32_t i1)
{
    const norm_ctx *n = (const norm_ctx *)vc;
    uint32_t        i;

    if (!n->scale) {
        for (i = i0; i < i1; i++)
            n->out[i] = n->x[i] * n->inv;
        return;
    }
    for (i = i0; i < i1; i++)
        n->out[i] = (1.0f + nd_f16(n->scale[i])) * n->x[i] * n->inv;
}

static ND_HOT void norm_scale(const float *x, float *out, const uint16_t *scale,
                             uint32_t n, float inv)
{
    uint32_t i;

    if (n < (scale ? 512u : 1024u)) {
        if (!scale) {
            for (i = 0; i < n; i++)
                out[i] = x[i] * inv;
        } else {
            for (i = 0; i < n; i++)
                out[i] = (1.0f + nd_f16(scale[i])) * x[i] * inv;
        }
        return;
    }
    {
        norm_ctx nc;

        nc.x     = x;
        nc.out   = out;
        nc.scale = scale;
        nc.inv   = inv;
        nd_parallel_rows(norm_scale_rows, &nc, n);
    }
}

/* out = x * rsqrt(mean(x^2) + eps) */
static ND_HOT void rms_unit(const float *x, uint32_t n, float *out)
{
    float ss = dot_f32(x, x, n);

    norm_scale(x, out, NULL, n, 1.0f / sqrtf(ss / (float)n + ND_EPS));
}

/* ZCRMSNorm: (1 + scale) * x / sqrt(mean(x^2) + eps) */
static ND_HOT void zcrms(const nd_model *m, const nd_tensor *scale, const float *x,
                  uint32_t n, float *out)
{
    const uint16_t *s  = (const uint16_t *)nd_cact_data(&m->c, scale);
    float           ss = dot_f32(x, x, n);

    norm_scale(x, out, s, n, 1.0f / sqrtf(ss / (float)n + ND_EPS));
}

/* In-place per-head ZCRMSNorm over head_dim, shared scale across heads.
 *
 * A head is the unit here: its reduce and its scale stay together and on one
 * core, so handing whole heads to the second core is bit-exact for every
 * element, and 8 heads x 64 elements is 43 us of work - well above the 8.3 us a
 * split costs. */
typedef struct {
    const uint16_t *s;
    float          *x;
    uint32_t        dim;
} zhead_ctx;

static ND_HOT void zhead_rows(void *vc, uint32_t h0, uint32_t h1)
{
    const zhead_ctx *c = (const zhead_ctx *)vc;
    uint32_t         h, i;

    for (h = h0; h < h1; h++) {
        float  *v   = c->x + (size_t)h * c->dim;
        float   ss  = dot_f32(v, v, c->dim);
        float   inv = 1.0f / sqrtf(ss / (float)c->dim + ND_EPS);

        for (i = 0; i < c->dim; i++)
            v[i] = (1.0f + nd_f16(c->s[i])) * v[i] * inv;
    }
}

static ND_HOT void zcrms_heads(const nd_model *m, const nd_tensor *scale, float *x,
                        uint32_t nheads, uint32_t dim)
{
    zhead_ctx c;

    c.s   = (const uint16_t *)nd_cact_data(&m->c, scale);
    c.x   = x;
    c.dim = dim;
    nd_parallel_rows(zhead_rows, &c, nheads);
}

/* Rotary cosine and sine, as the model's tables need them: a double angle in, a
 * float value out.
 *
 * The float form is the default. The double form (-DND_ROPE_F64=ON) exists
 * because cosf/sinf are the last thing in the engine two platforms are allowed
 * to disagree about - IEEE 754 requires + - * / sqrt fma to be correctly rounded
 * and says nothing about sin/cos/pow/exp/log, and picolibc here against a host
 * libc there differs by 1-8 ulp on the model's own angles. Computing in double
 * and rounding once removes that disagreement without writing a transcendental by
 * hand: a conformant double implementation sits a few ulp of double (~1e-16
 * relative) from the true value while a float result has 1e-7 of slack, so the
 * two platforms land on the same bits. Measured, both ways, in
 * docs/accuracy.md - and what it costs is 0.6 ms a token for not moving the
 * model's reported confidence in any direction worth having, which is why it is
 * a switch. The angle itself is already platform-independent either way: pos and
 * rope_inv[i] are exact in double, a double multiply is correctly rounded, and
 * rounding that product to float is what a float multiply would have produced.
 *
 * Cost is 2*(head_dim/2) = 64 calls per token, once, shared by all layers. */
#ifdef ND_ROPE_F64
static float nd_cos_f(double angle) { return (float)cos(angle); }
static float nd_sin_f(double angle) { return (float)sin(angle); }
#else
static float nd_cos_f(double angle) { return cosf((float)angle); }
static float nd_sin_f(double angle) { return sinf((float)angle); }
#endif

/* GPT-NeoX style half-split rotary, against cos/sin precomputed once per
 * token (the position is the same for all 27 layers). */
static ND_HOT void apply_rope(const nd_model *m, float *x, uint32_t nheads, uint32_t dim)
{
    uint32_t half = dim / 2;
    uint32_t h, i;

    for (h = 0; h < nheads; h++) {
        float *v = x + (size_t)h * dim;
        for (i = 0; i < half; i++) {
            float c  = m->rope_cos[i];
            float s  = m->rope_sin[i];
            float x1 = v[i];
            float x2 = v[i + half];
            v[i]        = x1 * c - x2 * s;
            v[i + half] = x2 * c + x1 * s;
        }
    }
}

/* Doubly-stochastic normalisation of a lanes x lanes matrix, in log space.
 *
 * Log space is not decoration. The reference implementation (_sinkhorn in
 * cactus/model/architecture.py) iterates logsumexp on rows and columns, and
 * materialising the matrix as floats first is not the same computation:
 * needle2's phi_res reaches a log range of 1313 on some layer (1e-570), a row
 * of it underflows to all zeros, and a zero row cannot be normalised at all.
 * Running the identical iteration on the values themselves instead cost 6e-5
 * on the mixing matrix, which the 27 layers amplify into CONF 0.9941 -> 0.9929
 * on the third self-test query, and that is a model change, not a rounding
 * difference. ../tools/sinktest.c measures both forms against a float64
 * reference, and docs/accuracy.md records what each one does to the model.
 *
 * What *is* worth changing is how the logarithm is obtained: 160 per layer,
 * 4320 per token. Because each row (column) is reduced against its own maximum
 * first, the value handed to log is always in [1, n] - the maximum's own term
 * is exp(0) = 1 - so it gets nd_log1n, a table of ln(k) plus a short atanh
 * correction on that interval, instead of a general-purpose logarithm. Measured
 * on the board: 88 cycles a call against libm logf's 172, and the same 1.2e-7
 * absolute error logf reaches there (`!log`).
 *
 * Which logarithm is used is left buildable rather than asserted, because this
 * iteration is ill-conditioned enough that the choice shows up in the model's own
 * confidence. With logf in its place the three self-test queries report
 * 0.9995 / 0.9996 / 0.9941; with the series, 0.9994 / 0.9996 / 0.9934 - same
 * tokens, same tool calls, same arguments. `-DND_SINK_LIBM_LOG=ON` builds the
 * logf version, and docs/accuracy.md carries both sets of numbers. */
#if defined(ND_SINK_LIBM_LOG)
#define ND_SINK_LOG(x) logf(x)
#else
#define ND_SINK_LOG(x) nd_log1n(x)
#endif

static ND_HOT void sinkhorn(float *a, uint32_t n)
{
    uint32_t it, i, j;

#ifdef ND_SINK_DEBUG
    {
        static int budget = 27;
        float hi = a[0], lo = a[0];
        for (i = 1; i < n * n; i++) {
            if (a[i] > hi) hi = a[i];
            if (a[i] < lo) lo = a[i];
        }
        if (budget-- > 0)
            printf("SINK spread=%.1f min=%.1f max=%.1f\n",
                   (double)(hi - lo), (double)lo, (double)hi);
    }
#endif

    for (it = 0; it < (uint32_t)nd_sinkhorn_rounds; it++) {
        for (i = 0; i < n; i++) {           /* rows */
            float mx  = a[i * n];
            float sum = 0.0f;
            for (j = 1; j < n; j++)
                if (a[i * n + j] > mx) mx = a[i * n + j];
            for (j = 0; j < n; j++)
                sum += nd_expf(a[i * n + j] - mx);
            {
                float lse = mx + ND_SINK_LOG(sum);
                for (j = 0; j < n; j++)
                    a[i * n + j] -= lse;
            }
        }
        for (j = 0; j < n; j++) {           /* columns */
            float mx  = a[j];
            float sum = 0.0f;
            for (i = 1; i < n; i++)
                if (a[i * n + j] > mx) mx = a[i * n + j];
            for (i = 0; i < n; i++)
                sum += nd_expf(a[i * n + j] - mx);
            {
                float lse = mx + ND_SINK_LOG(sum);
                for (i = 0; i < n; i++)
                    a[i * n + j] -= lse;
            }
        }
    }
    for (i = 0; i < n * n; i++)
        a[i] = nd_expf(a[i]);
}

/* ------------------------------------------------------------------- open */

/* Every integer matvec kernel here decodes group norms branch-free and carries
 * no sign bit, which is exact for positive normal fp16 numbers and wrong for
 * subnormals, infinities and negative norms. Scanning the quantised tensors once
 * at open makes that a checked precondition instead of a silent numeric
 * difference between two kernels: needle2.cact has 294,912 2-bit group norms
 * (fp16 exponents 9..22) and 10,368 4-bit ones (16..24), all of them positive
 * and normal. */
static int norms_are_plain_fp16(const nd_cact *c)
{
    uint32_t i;

    for (i = 0; i < c->n; i++) {
        nd_tensor      t;
        const uint8_t *blob;
        const uint16_t *nrm;
        size_t         n, j;

        if (nd_cact_tensor(c, i, &t) != 0 || t.dtype != ND_DT_CQ)
            continue;
        blob = (const uint8_t *)nd_cact_data(c, &t);
        if (!blob)
            return 0;
        nrm = (const uint16_t *)(const void *)(blob +
                    (size_t)t.shape[0] * nd_cq_row_bytes(&t));
        n = (size_t)t.shape[0] * nd_cq_groups(&t);
        for (j = 0; j < n; j++) {
            uint32_t e = ((uint32_t)nrm[j] >> 10) & 0x1Fu;
            if (nrm[j] & 0x8000u)
                return 0;
            if (e == 0u || e == 0x1Fu)
                return 0;
        }
    }
    return 1;
}

/* Rotary inverse frequencies, theta^(-2i/head_dim), built only from the two
 * operations IEEE 754 requires to be correctly rounded: division and square
 * root. powf is not one of them - a conformant library may be a few ulp off -
 * and picolibc on the P4 differs from a host libc by 1-2 ulp on exactly these
 * values, which is one of the two things that make a board and a PC report
 * different confidences for the same model (docs/accuracy.md has the
 * measurement, and !libm / `needle_host --libm` is the probe that compares the
 * tables directly).
 *
 * Write half = head_dim/2 = 2^k, and s_m for the m-fold square root of
 * 1/theta, i.e. theta^(-1/2^m), each step correctly rounded. Then
 *
 *     theta^(-2^j/2^k) = s_(k-j)
 *     theta^(-i/2^k)   = product over the set bits j of i of s_(k-j)
 *
 * so every entry is at most k multiplications of values built from k
 * correctly-rounded square roots: a couple of ulp of accumulated error - the
 * same size as a good powf - but the same bits on every platform that follows
 * IEEE. Geometry this does not describe (head_dim/2 not a power of two) returns
 * 0 and the caller uses powf.
 *
 * Behind -DND_ROPE_EXACT, which is ON: the default build uses this table. It is
 * what makes the frequency table bit-identical between this board and a PC
 * (docs/accuracy.md, `!libm` and `needle_host --libm`), it is free at decode -
 * the table is built once here, not per token - and it is cheaper than the powf
 * it replaces, and it costs nothing that can be measured: the decode benchmark is
 * identical either way, and the open phase where the table is built varies 129-191
 * ms between boots of the same build. Pass -DND_ROPE_EXACT=OFF for the library
 * form, which is the comparison the numbers in docs/ were produced with before
 * this became the default. */
#ifdef ND_ROPE_EXACT
static int rope_inv_exact(nd_model *m)
{
    uint32_t half = m->head_dim / 2;
    float    s[ND_ROPE_MAX];
    uint32_t k = 0, i, j;

    if (half == 0u || half > ND_ROPE_MAX)
        return 0;
    while ((1u << k) < half)
        k++;
    if ((1u << k) != half)
        return 0;

    s[0] = 1.0f / m->c.h.rope_theta;
    for (i = 1; i <= k; i++)
        s[i] = sqrtf(s[i - 1]);

    for (i = 0; i < half; i++) {
        float v = 1.0f;

        for (j = 0; j <= k; j++)
            if (i & (1u << j))
                v *= s[k - j];
        m->rope_inv[i] = v;
    }
    return 1;
}
#else
/* The default build: always take the powf path. A stub rather than an #ifdef at
 * the call site, so there is one place that decides which table builder runs. */
static int rope_inv_exact(const nd_model *m)
{
    (void)m;
    return 0;
}
#endif

static void bind_layer(nd_model *m, uint32_t i)
{
    uint32_t   b = 1 + i * 14;
    nd_layer  *L = &m->layer[i];
    nd_tensor *slots[14] = {
        &L->norm_in, &L->q_proj, &L->k_proj, &L->v_proj, &L->q_norm,
        &L->k_norm, &L->gate_proj, &L->out_proj, &L->post_norm,
        &L->attn_gate, &L->pre_hada, &L->d1, &L->d2, &L->d3
    };
    uint32_t k;
    for (k = 0; k < 14; k++)
        nd_cact_tensor(&m->c, b + k, slots[k]);
}

int nd_model_open(nd_model *m, const void *blob, size_t size)
{
    uint32_t base, s, i;
    int      rc;

    memset(m, 0, sizeof(*m));
    rc = nd_cact_open(&m->c, blob, size);
    if (rc != 0)
        return rc;

    m->d_model    = m->c.h.d_model;
    m->n_layers   = m->c.h.num_layers;
    m->n_heads    = m->c.h.num_heads;
    m->n_kv_heads = m->c.h.num_kv_heads;
    m->head_dim   = m->c.h.head_dim;
    m->attn_dim   = m->c.h.attn_dim;
    m->kv_dim     = m->n_kv_heads * m->head_dim;
    m->lanes      = m->c.h.mhc_lanes;
    m->vocab      = m->c.h.vocab_size;
    m->window     = m->c.h.kv_window ? m->c.h.kv_window : m->c.h.max_seq_len;
    m->n_sites    = m->c.h.num_sites;

    if (m->lanes > ND_MAX_LANES || m->n_sites > ND_MAX_SITES)
        return -10;

    /* Canonical positional layout, verified against the shipped blob. */
    nd_cact_tensor(&m->c, 0, &m->embedding);

    m->layer = (nd_layer *)ND_ALLOC(sizeof(nd_layer) * m->n_layers);
    if (!m->layer)
        return -11;
    for (i = 0; i < m->n_layers; i++)
        bind_layer(m, i);

    base = 1 + m->n_layers * 14;
    nd_cact_tensor(&m->c, base + 0, &m->mhc_a_pre);
    nd_cact_tensor(&m->c, base + 1, &m->mhc_a_post);
    nd_cact_tensor(&m->c, base + 2, &m->mhc_a_res);
    nd_cact_tensor(&m->c, base + 3, &m->mhc_b_pre);
    nd_cact_tensor(&m->c, base + 4, &m->mhc_b_post);
    nd_cact_tensor(&m->c, base + 5, &m->mhc_b_res);
    nd_cact_tensor(&m->c, base + 6, &m->mhc_phi_pre);
    nd_cact_tensor(&m->c, base + 7, &m->mhc_phi_post);
    nd_cact_tensor(&m->c, base + 8, &m->mhc_phi_res);
    base += 9;

    for (s = 0; s < m->n_sites; s++) {
        nd_cact_tensor(&m->c, base + s * 4 + 0, &m->engram[s].tables);
        nd_cact_tensor(&m->c, base + s * 4 + 1, &m->engram[s].key_proj);
        nd_cact_tensor(&m->c, base + s * 4 + 2, &m->engram[s].value_proj);
        nd_cact_tensor(&m->c, base + s * 4 + 3, &m->engram[s].taps);
    }
    base += m->n_sites * 4;
    nd_cact_tensor(&m->c, base, &m->final_norm);

    /* Probe heads, if this blob carries them. Layout after final_norm:
     * a manifest of H head codes (1 contrastive, 2 confidence), then H fixed
     * triples [probes, proj, bias]; the tokenizer is the final tensor. */
    {
        uint32_t after = base + 1;
        uint32_t extra = (m->c.n > after + 1) ? m->c.n - after - 1 : 0;

        if (extra >= 4) {
            nd_tensor manifest;
            uint32_t  heads, k;

            nd_cact_tensor(&m->c, after, &manifest);
            heads = (extra - 1) / 3;
            for (k = 0; k < heads && k < manifest.shape[0]; k++) {
                float code = fp16_get(m, &manifest, k);
                if (code > 1.5f && code < 2.5f) {   /* confidence */
                    nd_cact_tensor(&m->c, after + 1 + k * 3 + 0, &m->conf_probes);
                    nd_cact_tensor(&m->c, after + 1 + k * 3 + 1, &m->conf_proj);
                    nd_cact_tensor(&m->c, after + 1 + k * 3 + 2, &m->conf_bias);
                    /* proj is (1, n_probes*d_model); probes is (P, d_model) */
                    if (m->conf_probes.shape[1] == m->d_model &&
                        m->conf_proj.shape[1] ==
                            m->conf_probes.shape[0] * m->d_model) {
                        m->n_probes = m->conf_probes.shape[0];
                        m->has_conf = 1;
                    }
                }
            }
        }
    }

    /* The tokenizer is the single RAW tensor, last in canon order. */
    for (i = m->c.n; i-- > 0;) {
        nd_tensor t;
        nd_cact_tensor(&m->c, i, &t);
        if (t.dtype == ND_DT_RAW) {
            if (nd_tok_init(&m->tok, nd_cact_data(&m->c, &t), (size_t)t.nbytes) == 0)
                m->tok_ready = 1;
            break;
        }
    }

    /* ---- buffers ---- */
    {
        uint32_t dm  = m->d_model;
        uint32_t nl  = m->lanes * dm;
        size_t   kvn = (size_t)m->n_layers * m->window * m->kv_dim;
        size_t   vn  = (size_t)m->n_layers * m->n_kv_heads
                     * ND_VGROUPS(m->head_dim) * m->window * 16;
        size_t   scn = (size_t)m->n_layers * m->window * m->n_kv_heads;

        m->lane      = (float *)ND_ALLOC_FAST(sizeof(float) * nl);
        m->lane_next = (float *)ND_ALLOC_FAST(sizeof(float) * nl);
        m->nx        = (float *)ND_ALLOC_FAST(sizeof(float) * nl);
        m->xh        = (float *)ND_ALLOC_FAST(sizeof(float) * (nl > dm ? nl : dm));
        m->lut       = (float *)ND_ALLOC_FAST(sizeof(float) * nd_cq_lut_floats(dm));

        /* Code-mask path, sized for the widest 2-bit matvec in the model. Both
         * widths share one buffer, the int16 one being the larger. */
        m->cq_group = m->layer[0].q_proj.group;
        m->cq_pad   = m->cq_group ? nd_cq_in_pad(&m->layer[0].q_proj) : 0u;
        if (m->cq_pad) {
            m->xq    = (uint8_t *)ND_ALLOC_FAST_A16(
                           nd_cq_int_act_bytes(m->cq_pad));
            m->icoef = (float *)ND_ALLOC_FAST(sizeof(float) *
                           nd_cq_int_coef_floats(m->cq_pad / m->cq_group));
        }
        m->norms_plain = m->cq_pad ? norms_are_plain_fp16(&m->c) : 0;

        /* The 4-bit mHC phi tensors are matvec'd in full, 24 rows every layer,
         * so their codebook is worth applying once here: decode them to int8
         * weights in 1.35 MB of PSRAM at open and a token reads a byte per
         * weight instead of a code stream plus a per-group table. Only for
         * tensors the kernel was written for, and only all three at once - the
         * batch shares one quantised activation, so it needs one in_pad. */
        {
            const nd_tensor *pt[3] = { &m->mhc_phi_pre, &m->mhc_phi_post,
                                       &m->mhc_phi_res };
            uint32_t t;

            m->w8_pad = 0;
            for (t = 0; t < 3; t++) {
                m->w8[t] = NULL;
                if (!m->norms_plain || pt[t]->dtype != ND_DT_CQ ||
                    pt[t]->bits != 4u || pt[t]->group != ND_CQ_INT_GROUP ||
                    nd_cq_in_pad(pt[t]) != nd_cq_in_pad(pt[0]))
                    continue;
                /* A16 because the vector kernel reads these bytes with 128-bit
                 * loads, and every row of the blob is in_pad bytes after that. */
                m->w8[t] = (int8_t *)ND_ALLOC_A16(nd_cq_w8_bytes(pt[t]));
                if (!m->w8[t])
                    continue;
                nd_cq_w8_encode(&m->c, pt[t], nd_cact_data(&m->c, pt[t]), m->w8[t]);
            }
            if (m->w8[0] && m->w8[1] && m->w8[2]) {
                m->w8_pad   = nd_cq_in_pad(pt[0]);
                m->w8_group = pt[0]->group;
                m->xq8 = (int8_t *)ND_ALLOC_FAST_A16(nd_cq_w8_act_bytes(m->w8_pad));
                m->w8coef = (float *)ND_ALLOC_FAST(sizeof(float) *
                              nd_cq_w8_coef_floats(m->w8_pad / m->w8_group));
                if (!m->xq8 || !m->w8coef)
                    m->w8_pad = 0;
            }
            if (!m->w8_pad)
                for (t = 0; t < 3; t++)
                    ND_FREE(m->w8[t]);
        }

        m->u         = (float *)ND_ALLOC_FAST(sizeof(float) * dm);
        m->ublk      = (float *)ND_ALLOC_FAST(sizeof(float) * dm);
        uint32_t dpow = 1;
        while (dpow < dm)
            dpow <<= 1;

        m->n1        = (float *)ND_ALLOC_FAST(sizeof(float) * dm);
        m->n2        = (float *)ND_ALLOC_FAST(sizeof(float) * dpow);
        m->y         = (float *)ND_ALLOC_FAST(sizeof(float) * dm);
        m->tmp       = (float *)ND_ALLOC_FAST(sizeof(float) * dm);
        m->tmp2      = (float *)ND_ALLOC_FAST(sizeof(float) * dm);
        m->q         = (float *)ND_ALLOC_FAST(sizeof(float) * m->attn_dim);
        m->kbuf      = (float *)ND_ALLOC_FAST(sizeof(float) * m->kv_dim);
        m->vbuf      = (float *)ND_ALLOC_FAST(sizeof(float) * m->kv_dim);
        m->gate      = (float *)ND_ALLOC_FAST(sizeof(float) * m->attn_dim);
        m->attn      = (float *)ND_ALLOC_FAST(sizeof(float) * m->attn_dim);
        m->aout      = (float *)ND_ALLOC_FAST(sizeof(float) * dm);
        m->rope_inv  = (float *)ND_ALLOC_FAST(sizeof(float) * (m->head_dim / 2));
        m->rope_cos  = (float *)ND_ALLOC_FAST(sizeof(float) * (m->head_dim / 2));
        m->rope_sin  = (float *)ND_ALLOC_FAST(sizeof(float) * (m->head_dim / 2));
        m->eg_k      = (float *)ND_ALLOC(sizeof(float) * m->n_sites * dm);
        m->eg_v      = (float *)ND_ALLOC(sizeof(float) * m->n_sites * dm);
        m->eg_hist   = (float *)ND_ALLOC(sizeof(float) * m->n_sites * ND_EG_HIST * dm);
        m->logits    = (float *)ND_ALLOC(sizeof(float) * m->vocab);
        m->row       = (float *)ND_ALLOC_FAST(sizeof(float) * (dm > 128 ? dm : 128));
        /* The KV cache is what the attention score loads through, so it is
         * aligned for the 128-bit PIE loads (see port/esp32p4/pie_dot.S). */
        m->k_cache   = (int8_t *)ND_ALLOC_A16(kvn);
        m->v_cache   = (int8_t *)ND_ALLOC_A16(vn);
        m->q16       = (int16_t *)ND_ALLOC_FAST_A16(sizeof(int16_t) * m->n_heads * m->head_dim);
        /* Attention's two passes keep one score and one quantised weight per
         * head per window position; both are indexed by head, so the two cores
         * never touch the same entry. */
        m->score     = (float *)ND_ALLOC_FAST_A16(sizeof(float) * m->n_heads * m->window);
        m->wq8       = (int8_t *)ND_ALLOC_FAST_A16((size_t)m->n_heads * m->window);
        m->k_scale   = (float *)ND_ALLOC(sizeof(float) * scn);
        m->v_scale   = (float *)ND_ALLOC(sizeof(float) * scn);

        if (m->has_conf) {
            m->probes_f = (float *)ND_ALLOC_FAST(sizeof(float) * m->n_probes * dm);
            m->pool_acc = (float *)ND_ALLOC_FAST(sizeof(float) * m->n_probes * dm);
            m->pool_max = (float *)ND_ALLOC_FAST(sizeof(float) * m->n_probes);
            m->pool_sum = (float *)ND_ALLOC_FAST(sizeof(float) * m->n_probes);
            if (!m->probes_f || !m->pool_acc || !m->pool_max || !m->pool_sum) {
                nd_model_close(m);
                return -13;
            }
        }

        /* Sampling scratch. The candidate list and the subset scores belong to
         * the model, not to the process: with two sessions open, two samplers
         * run at the same time and a static array between them answers one
         * request with the other one's candidates. */
        m->s_cand  = (uint32_t *)ND_ALLOC(sizeof(uint32_t) * ND_SAMPLE_MAX_CAND);
        m->s_score = (float *)ND_ALLOC(sizeof(float) * ND_SAMPLE_MAX_CAND);

        if (!m->lane || !m->lane_next || !m->nx || !m->xh || !m->lut || !m->u || !m->ublk ||
            !m->n1 || !m->n2 || !m->y || !m->tmp || !m->tmp2 || !m->q ||
            !m->kbuf || !m->vbuf || !m->gate || !m->attn || !m->aout ||
            !m->rope_inv || !m->rope_cos || !m->rope_sin ||
            !m->eg_k || !m->eg_v || !m->eg_hist || !m->logits ||
            !m->row || !m->k_cache || !m->v_cache || !m->k_scale || !m->v_scale ||
            !m->q16 || !m->score || !m->wq8 || !m->s_cand || !m->s_score ||
            (m->cq_pad && (!m->xq || !m->icoef))) {
            nd_model_close(m);
            return -12;
        }
    }

    /* Expand the confidence probes to float32 once; pool_cell would otherwise
     * convert 8*512 halves per hidden cell, ~114K conversions per token. */
    if (m->has_conf) {
        const uint16_t *pr = (const uint16_t *)nd_cact_data(&m->c, &m->conf_probes);
        uint32_t        k;
        for (k = 0; k < m->n_probes * m->d_model; k++)
            m->probes_f[k] = nd_f16(pr[k]);
    }

    /* Rotary inverse frequencies: the library form unless the build asked for
     * the correctly-rounded construction above (see ND_ROPE_EXACT). */
    if (!rope_inv_exact(m)) {
        for (i = 0; i < m->head_dim / 2; i++)
            m->rope_inv[i] = 1.0f / powf(m->c.h.rope_theta,
                                         (float)(2 * i) / (float)m->head_dim);
    }

    nd_model_reset(m);
    return 0;
}

void nd_model_close(nd_model *m)
{
    if (!m)
        return;
    if (m->tok_ready)
        nd_tok_free(&m->tok);
    ND_FREE(m->layer);
    ND_FREE(m->lane); ND_FREE(m->lane_next); ND_FREE(m->nx); ND_FREE(m->xh);
    ND_FREE(m->u); ND_FREE(m->ublk); ND_FREE(m->n1); ND_FREE(m->n2);
    ND_FREE(m->y); ND_FREE(m->tmp); ND_FREE(m->tmp2);
    ND_FREE(m->q); ND_FREE(m->kbuf); ND_FREE(m->vbuf); ND_FREE(m->gate);
    ND_FREE(m->attn); ND_FREE(m->aout); ND_FREE(m->q16);
    ND_FREE(m->rope_inv); ND_FREE(m->rope_cos); ND_FREE(m->rope_sin);
    ND_FREE(m->eg_k); ND_FREE(m->eg_v); ND_FREE(m->eg_hist);
    ND_FREE(m->logits); ND_FREE(m->row);
    ND_FREE(m->xq); ND_FREE(m->icoef);
    ND_FREE(m->xq8); ND_FREE(m->w8coef);
    ND_FREE(m->w8[0]); ND_FREE(m->w8[1]); ND_FREE(m->w8[2]);
    ND_FREE(m->k_cache); ND_FREE(m->v_cache);
    ND_FREE(m->k_scale); ND_FREE(m->v_scale);
    ND_FREE(m->score); ND_FREE(m->wq8);
    ND_FREE(m->snap_eg_hist);
    ND_FREE(m->snap_pool_acc); ND_FREE(m->snap_pool_max); ND_FREE(m->snap_pool_sum);
    ND_FREE(m->s_cand); ND_FREE(m->s_score);
    ND_FREE(m->probes_f);
    ND_FREE(m->pool_acc); ND_FREE(m->pool_max); ND_FREE(m->pool_sum);
    memset(m, 0, sizeof(*m));
}

/* Cache slot for an absolute position. Sinks occupy the first n_sink slots
 * permanently; everything after rings through the remainder. */
static uint32_t kv_slot(const nd_model *m, uint32_t p)
{
    if (p < m->n_sink)
        return p;
    return m->n_sink + (p - m->n_sink) % (m->window - m->n_sink);
}

/* Recent-context slots kept free no matter how long the pinned prefix is. */
#define ND_MIN_RECENT 64

void nd_model_set_sink(nd_model *m, uint32_t n)
{
    /* The prefix must be pinned *entirely*: a partially pinned prefix leaves
     * its tail in the ring, where a long generation wraps around and silently
     * overwrites part of the tool schema. */
    uint32_t cap = (m->window > ND_MIN_RECENT) ? m->window - ND_MIN_RECENT : 0;
    m->n_sink = (n > cap) ? cap : n;
}

/* Fold one hidden cell into the running softmax pool.
 *
 * probe_pool() softmaxes probe·cell/sqrt(d) over every cell of every token,
 * then takes the weighted mean. Streaming it with a running max keeps the
 * result identical to the batch computation while holding only the
 * accumulator, which is what makes this affordable on the ESP32. */
static ND_HOT void pool_cell(nd_model *m, const float *cell)
{
    pool_ctx pc;

    pc.m      = m;
    pc.cell   = cell;
    pc.probes = m->probes_f;
    pc.inv_s  = 1.0f / sqrtf((float)m->d_model);

    if (m->n_probes >= 2) nd_parallel_rows(pool_rows, &pc, m->n_probes);
    else                  pool_rows(&pc, 0, m->n_probes);
}

float nd_model_confidence(nd_model *m)
{
    const uint16_t *proj;
    float           logit;
    uint32_t        k, i;

    if (!m->has_conf)
        return -1.0f;

    proj  = (const uint16_t *)nd_cact_data(&m->c, &m->conf_proj);
    logit = nd_f16(*(const uint16_t *)nd_cact_data(&m->c, &m->conf_bias));

    for (k = 0; k < m->n_probes; k++) {
        const float *ac  = m->pool_acc + (size_t)k * m->d_model;
        float        inv = (m->pool_sum[k] > 0.0f) ? 1.0f / m->pool_sum[k] : 0.0f;
        for (i = 0; i < m->d_model; i++)
            logit += nd_f16(proj[(size_t)k * m->d_model + i]) * ac[i] * inv;
    }
    return sigmoidf_(logit);
}

int nd_model_snapshot(nd_model *m)
{
    size_t egn = (size_t)m->n_sites * ND_EG_HIST * m->d_model;

    if (!m->snap_eg_hist) {
        m->snap_eg_hist = (float *)ND_ALLOC(sizeof(float) * egn);
        if (!m->snap_eg_hist)
            return -1;
        if (m->has_conf) {
            m->snap_pool_acc = (float *)ND_ALLOC_FAST(sizeof(float) * m->n_probes * m->d_model);
            m->snap_pool_max = (float *)ND_ALLOC_FAST(sizeof(float) * m->n_probes);
            m->snap_pool_sum = (float *)ND_ALLOC_FAST(sizeof(float) * m->n_probes);
            if (!m->snap_pool_acc || !m->snap_pool_max || !m->snap_pool_sum)
                return -1;
        }
    }

    nd_model_set_sink(m, m->pos);
    m->snap_pos    = m->pos;
    m->snap_eg_pos = m->eg_pos;
    memcpy(m->snap_hist, m->hist, sizeof(m->hist));
    memcpy(m->snap_eg_hist, m->eg_hist, sizeof(float) * egn);
    if (m->has_conf) {
        memcpy(m->snap_pool_acc, m->pool_acc,
               sizeof(float) * m->n_probes * m->d_model);
        memcpy(m->snap_pool_max, m->pool_max, sizeof(float) * m->n_probes);
        memcpy(m->snap_pool_sum, m->pool_sum, sizeof(float) * m->n_probes);
    }
    m->has_snap = 1;
    return 0;
}

/* The pool is the only part of the session state that belongs to one answer
 * rather than to the tokens decoded so far, so it is restored on its own. */
static void restore_pool(nd_model *m)
{
    if (!m->has_conf)
        return;
    if (m->snap_pool_acc) {
        memcpy(m->pool_acc, m->snap_pool_acc,
               sizeof(float) * m->n_probes * m->d_model);
        memcpy(m->pool_max, m->snap_pool_max, sizeof(float) * m->n_probes);
        memcpy(m->pool_sum, m->snap_pool_sum, sizeof(float) * m->n_probes);
        return;
    }
    {
        uint32_t k;

        memset(m->pool_acc, 0, sizeof(float) * m->n_probes * m->d_model);
        for (k = 0; k < m->n_probes; k++) {
            m->pool_max[k] = -INFINITY;
            m->pool_sum[k] = 0.0f;
        }
    }
}

void nd_model_rewind(nd_model *m)
{
    size_t egn = (size_t)m->n_sites * ND_EG_HIST * m->d_model;

    if (!m->has_snap) {
        nd_model_reset(m);
        return;
    }
    m->pos    = m->snap_pos;
    m->eg_pos = m->snap_eg_pos;
    memcpy(m->hist, m->snap_hist, sizeof(m->hist));
    memcpy(m->eg_hist, m->snap_eg_hist, sizeof(float) * egn);
    restore_pool(m);
}

void nd_model_rewind_conf(nd_model *m)
{
    restore_pool(m);
}

/* ------------------------------------------------- primed-prefix state export

 Priming a fixed prefix (the tool schema) costs minutes of decoding, and what it
 produces depends only on the weights and on that prefix. These three functions
 turn the resulting session state into an opaque byte blob and back, so a board
 can skip the priming on the next boot and resume from the same bits.

 The payload is session state and nothing else: the KV cache and its per-vector
 scales, the engram history, the recent token ids, the confidence pool, and the
 position/sink counters. Scratch buffers and everything derived from the weights
 are not part of it, and a blob whose header does not match this model's
 geometry, length and payload checksum is refused rather than trusted.

 The key covers geometry and primed length, not the weights or the prefix text.
 A caller storing blobs must mix its own identity hash (model CRC, tool schema)
 into the name it saves under - see `prime_prefix()` in the firmware.

 The public types and prototypes are in nd_model.h. */

static size_t st_kv(const nd_model *m)
{
    return (size_t)m->n_layers * m->window * m->kv_dim;
}
static size_t st_sc(const nd_model *m)
{
    return (size_t)m->n_layers * m->window * m->n_kv_heads;
}
static size_t st_eg(const nd_model *m)
{
    return (size_t)m->n_sites * ND_EG_HIST * m->d_model;
}

static uint32_t st_sum(const uint8_t *p, size_t n)
{
    const uint32_t *w = (const uint32_t *)(const void *)p;
    uint32_t        a = 0;
    size_t          i, words = n / sizeof(*w);

    for (i = 0; i < words; i++)
        a += w[i];
    for (i = words * sizeof(*w); i < n; i++)        /* trailing bytes, if any */
        a += p[i];
    return a;
}

size_t nd_model_state_size(const nd_model *m)
{
    /* k_cache + v_cache, then k_scale + v_scale, then the engram history. */
    size_t n = 2 * st_kv(m) + 2 * (4 * st_sc(m)) + 4 * st_eg(m);

    if (m->has_conf)
        n += 4 * (size_t)m->n_probes * m->d_model + 8 * m->n_probes;
    return n;
}

static uint32_t st_key(const nd_model *m, uint32_t pos)
{
    const uint32_t f[] = { m->d_model, m->n_layers, m->n_heads, m->n_kv_heads,
                           m->head_dim, m->window, m->vocab, m->lanes,
                           m->n_sites, m->n_probes, pos };
    uint32_t k = 2166136261u;
    size_t   i;

    for (i = 0; i < sizeof(f) / sizeof(f[0]); i++) {
        k ^= f[i];
        k *= 16777619u;
    }
    return k;
}

uint32_t nd_model_state_key(const nd_model *m)
{
    return st_key(m, m->pos);
}

long nd_model_state_save(const nd_model *m, uint8_t *dst, size_t cap)
{
    nd_model_state h;
    size_t n = nd_model_state_size(m), o = sizeof(h);
    uint8_t *p;

    if (!m->k_cache || !m->v_cache || !m->k_scale || !m->v_scale || !m->eg_hist)
        return -1;
    if (cap < o + n)
        return -1;

    h.magic = ND_STATE_MAGIC; h.version = ND_STATE_VERSION;
    h.key   = nd_model_state_key(m);
    h.pos   = m->pos; h.n_sink = m->n_sink; h.eg_pos = m->eg_pos;
    h.n_layers = m->n_layers; h.window = m->window; h.kv_dim = m->kv_dim;
    h.n_kv_heads = m->n_kv_heads; h.d_model = m->d_model;
    h.n_sites = m->n_sites; h.n_probes = m->n_probes;
    memcpy(h.hist, m->hist, sizeof(h.hist));
    h.payload = (uint32_t)n;

    p = dst + o;
    memcpy(p, m->k_cache, st_kv(m));          p += st_kv(m);
    memcpy(p, m->v_cache, st_kv(m));          p += st_kv(m);
    memcpy(p, m->k_scale, 4 * st_sc(m));      p += 4 * st_sc(m);
    memcpy(p, m->v_scale, 4 * st_sc(m));      p += 4 * st_sc(m);
    memcpy(p, m->eg_hist, 4 * st_eg(m));      p += 4 * st_eg(m);
    if (m->has_conf) {
        memcpy(p, m->pool_acc, 4 * (size_t)m->n_probes * m->d_model);
        p += 4 * (size_t)m->n_probes * m->d_model;
        memcpy(p, m->pool_max, 4 * m->n_probes); p += 4 * m->n_probes;
        memcpy(p, m->pool_sum, 4 * m->n_probes); p += 4 * m->n_probes;
    }
    h.sum = st_sum(dst + o, n);
    memcpy(dst, &h, sizeof(h));
    return (long)(o + n);
}

int nd_model_state_load(nd_model *m, const uint8_t *src, size_t len)
{
    const nd_model_state *h = (const nd_model_state *)(const void *)src;
    size_t n = nd_model_state_size(m), o = sizeof(*h);
    const uint8_t *p;

    if (len < o)
        return -1;
    if (h->magic != ND_STATE_MAGIC || h->version != ND_STATE_VERSION)
        return -1;
    if (h->n_layers != m->n_layers || h->window != m->window ||
        h->kv_dim != m->kv_dim || h->n_kv_heads != m->n_kv_heads ||
        h->d_model != m->d_model || h->n_sites != m->n_sites ||
        h->n_probes != m->n_probes)
        return -1;
    if (h->payload != (uint32_t)n || len != o + n)
        return -1;
    if (st_sum(src + o, n) != h->sum)
        return -1;
    if (h->key != st_key(m, h->pos))       /* geometry + primed length */
        return -1;

    m->pos    = h->pos;
    m->n_sink = h->n_sink;
    m->eg_pos = h->eg_pos;
    memcpy(m->hist, h->hist, sizeof(m->hist));

    p = src + o;
    memcpy(m->k_cache, p, st_kv(m));          p += st_kv(m);
    memcpy(m->v_cache, p, st_kv(m));          p += st_kv(m);
    memcpy(m->k_scale, p, 4 * st_sc(m));      p += 4 * st_sc(m);
    memcpy(m->v_scale, p, 4 * st_sc(m));      p += 4 * st_sc(m);
    memcpy(m->eg_hist, p, 4 * st_eg(m));      p += 4 * st_eg(m);
    if (m->has_conf) {
        memcpy(m->pool_acc, p, 4 * (size_t)m->n_probes * m->d_model);
        p += 4 * (size_t)m->n_probes * m->d_model;
        memcpy(m->pool_max, p, 4 * m->n_probes); p += 4 * m->n_probes;
        memcpy(m->pool_sum, p, 4 * m->n_probes); p += 4 * m->n_probes;
    }
    return 0;
}

void nd_model_reset(nd_model *m)
{
    m->pos    = 0;
    m->n_sink = 0;
    m->has_snap = 0;
    m->eg_pos = 0;
    if (m->has_conf) {
        uint32_t k;
        memset(m->pool_acc, 0, sizeof(float) * m->n_probes * m->d_model);
        for (k = 0; k < m->n_probes; k++) {
            m->pool_max[k] = -INFINITY;
            m->pool_sum[k] = 0.0f;
        }
    }
    memset(m->hist, 0, sizeof(m->hist));
    if (m->eg_hist)
        memset(m->eg_hist, 0,
               sizeof(float) * m->n_sites * ND_EG_HIST * m->d_model);
}

/* ------------------------------------------------- projection dispatch
 *
 * A batch of matvecs that share one prepared activation, in whichever kernel is
 * currently selected: the pair table (portable, float arithmetic) or the code
 * mask (integer arithmetic, one vector instruction per 16 weights on the P4).
 * `!cq` picks between them at runtime, which is how they are A/B-measured in
 * one firmware. Preparing the activation and running the matvec stay two
 * calls because the profile counters time those phases apart.
 */
typedef struct {
    const nd_tensor *t;
    float           *y;
} nd_proj;

#define ND_MAX_PROJ 4

/* The integer path only takes 2-bit tensors of the group the buffers were
 * sized for, and only after open has checked what its kernel assumes about the
 * group norms. */
static ND_HOT int cq_use_int(const nd_model *m, const nd_tensor *t)
{
    return nd_cq_int_mode != ND_CQ_INT_OFF && m->norms_plain &&
           t->bits == 2u && t->group == m->cq_group &&
           nd_cq_in_pad(t) <= m->cq_pad;
}

/* `xh` is the usual destination; the engram keeps its activation there and
 * needs a different one. */
static ND_HOT void cq_prepare(nd_model *m, const nd_tensor *t, const float *x,
                              float *dst, int use_int)
{
    uint32_t in_pad = nd_cq_in_pad(t);

    nd_cq_prepare(t, x, dst);
    if (use_int)
        nd_cq_int_build(&m->c, dst, in_pad, t->group, (int8_t *)m->xq,
                        m->icoef);
    else
        nd_cq_lut_build(&m->c, dst, in_pad, m->lut);
}

static ND_HOT void cq_gemv(nd_model *m, const nd_tensor *pt, const nd_proj *ps,
                           uint32_t n, int use_int)
{
    if (use_int) {
        nd_int_spec sp[ND_MAX_PROJ];
        uint32_t    i;

        for (i = 0; i < n; i++) {
            sp[i].t    = ps[i].t;
            sp[i].blob = nd_cact_data(&m->c, ps[i].t);
            sp[i].y    = ps[i].y;
        }
        nd_cq_gemv_int_multi(sp, n, nd_cq_in_pad(pt), pt->group,
                             (const int8_t *)m->xq, m->icoef);
        return;
    }

    {
        nd_lut2_spec sp[ND_MAX_PROJ];
        uint32_t     i;

        for (i = 0; i < n; i++) {
            sp[i].t    = ps[i].t;
            sp[i].blob = nd_cact_data(&m->c, ps[i].t);
            sp[i].y    = ps[i].y;
        }
        nd_cq_gemv_lut2_multi(sp, n, m->lut);
    }
}

/* ----------------------------------------------------------------- engram */

/* k/v for the current token at every engram site. */
static ND_HOT void engram_step(nd_model *m, uint32_t token)
{
    uint32_t orders = m->c.h.num_orders;
    uint32_t heads  = m->c.h.engram_tables / (orders ? orders : 1);
    uint32_t slots  = m->c.h.engram_slots;
    uint32_t sub    = m->c.h.engram_sub_dim;
    uint32_t dil    = m->c.h.engram_dilation;
    uint32_t taps   = m->c.h.engram_conv_taps;
    uint32_t dm     = m->d_model;
    uint32_t s, oi, h, j;

    /* Shift the token history: hist[0] is the current token. */
    for (j = 7; j > 0; j--)
        m->hist[j] = m->hist[j - 1];
    m->hist[0] = token;

    for (s = 0; s < m->n_sites; s++) {
        float   *e = m->xh; /* reused: engram e is d_model long, xh is >= that */
        uint32_t table = 0;

        for (oi = 0; oi < orders; oi++) {
            uint32_t order = m->c.h.orders[oi];
            for (h = 0; h < heads; h++, table++) {
                uint32_t seed = ND_EG_SEED * (oi * heads + h + 1);
                uint32_t acc  = seed;
                uint32_t idx;
                int      ok   = (m->pos + 1 >= order); /* enough history */

                for (j = 0; j < order; j++) {
                    uint32_t tk = (j <= m->pos) ? m->hist[j] : 0u;
                    acc = (acc ^ tk) * ND_EG_PRIME;
                }
                acc ^= acc >> 15;
                idx = acc % slots;

                if (ok) {
                    nd_tensor *tt = &m->engram[s].tables;
                    nd_cq_dequant_row(&m->c, tt, nd_cact_data(&m->c, tt),
                                      table * slots + idx, m->row,
                                      e + (size_t)table * sub);
                } else {
                    memset(e + (size_t)table * sub, 0, sizeof(float) * sub);
                }
            }
        }

        /* k = key_proj @ e, raw v = value_proj @ e */
        {
            nd_tensor *kp = &m->engram[s].key_proj;
            nd_tensor *vp = &m->engram[s].value_proj;
            float     *vraw = m->eg_hist + ((size_t)s * ND_EG_HIST +
                                            (m->eg_pos % ND_EG_HIST)) * dm;
            /* e currently lives in xh; prepare needs its own output, so use
             * tmp2 as the transformed activation buffer. */
            {
                int      use = cq_use_int(m, kp);
                nd_proj  ps[2] = { { kp, m->eg_k + (size_t)s * dm }, { vp, vraw } };

                cq_prepare(m, kp, e, m->tmp2, use);
                cq_gemv(m, kp, ps, 2, use);
            }
        }

        /* Dilated causal tap convolution over the raw v history. */
        {
            const uint16_t *tp = (const uint16_t *)nd_cact_data(&m->c,
                                                               &m->engram[s].taps);
            float *out = m->eg_v + (size_t)s * dm;
            uint32_t d;

            memset(out, 0, sizeof(float) * dm);
            for (j = 0; j < taps; j++) {
                uint32_t back = j * dil;
                const float *src;
                if (back > m->pos)
                    continue;  /* tap_ok */
                src = m->eg_hist + ((size_t)s * ND_EG_HIST +
                                    ((m->eg_pos - back) % ND_EG_HIST)) * dm;
                for (d = 0; d < dm; d++)
                    out[d] += nd_f16(tp[j * dm + d]) * src[d];
            }
        }
    }
    m->eg_pos++;
}

/* ------------------------------------------------------------- attention */

/* Two passes over one range of heads: score, then accumulate.
 *
 * A running max is the usual way to avoid a second pass, and it was the right
 * choice while the accumulate was a float loop: it computes every q.k once and
 * rescales the accumulator as it goes. It is not the right shape for the vector
 * unit. The accumulate is where the time is - 664 core cycles per position for
 * 64 float accumulate, against 25 for the same sum 16 lanes at a time in QACC -
 * and an integer accumulator can only run over weights that are already fixed.
 * So the scores are kept, one float per position per head, the softmax weights
 * are quantised once per head, and each q.k is still computed exactly once.
 * Heads are independent, so the range splits across cores exactly like GEMV
 * rows, and the score and weight buffers are indexed by head. */
typedef struct {
    nd_model *m;
    uint32_t  li, nkv, rep, hd, sinks, rfirst, rcount, window;
    float     scale;
    int16_t  *q16;                 /* [head][head_dim] fixed-point copy of q */
    float    *score;               /* [head][window] q.k, then the softmax weights */
    int8_t   *wq8;                 /* [head][window] those weights, scaled to int8 */
} attn_ctx;

/* One position's q . k. With an int16 copy of the head this is a PIE (128-bit
 * fixed-point) dot product over the int8 K cache; without one - no PIE in the
 * build, or a head width that is not a multiple of 16 - it is the scalar walk.
 * The decision is made once per head, so the inner loop has no branch. */
static ND_HOT float dot_score(const float *qh, const int16_t *qh16, const int8_t *kp,
                              uint32_t hd, float qinv)
{
#ifdef ND_HAVE_PIE
    if (qh16)
        return (float)nd_pie_dot_i8_i16(kp, qh16, hd) * qinv;
#else
    (void)qh16;
    (void)qinv;
#endif
    return dot_qk_i8(qh, kp, hd);
}

static ND_HOT void attn_heads(void *vc, uint32_t h0, uint32_t h1)
{
    const attn_ctx *c   = (const attn_ctx *)vc;
    nd_model       *m   = c->m;
    uint32_t        hd  = c->hd;
    uint32_t        nkv = c->nkv;
    uint32_t        li  = c->li;
    uint32_t        win = c->window;
    uint32_t        h;

    for (h = h0; h < h1; h++) {
        const float *qh  = m->q + (size_t)h * hd;
        float       *oh  = m->attn + (size_t)h * hd;
        float       *sc  = c->score + (size_t)h * win;
        int8_t      *wq  = c->wq8  + (size_t)h * win;
        uint32_t     kvh = h / c->rep;
        size_t       vb  = ((size_t)li * nkv + kvh) * ND_VGROUPS(hd) * win * 16;
        uint32_t     run, p, n = 0;
        float        mx = -INFINITY, denom = 0.0f, big = 0.0f;
#ifdef ND_HAVE_PIE
        int16_t     *qh16 = ((hd & 15u) == 0u) ? c->q16 + (size_t)h * hd : NULL;
        float        qinv = 1.0f;
#else
        const int16_t *qh16 = NULL;
        const float    qinv = 1.0f;
#endif

#ifdef ND_HAVE_PIE
        /* One scale per head per token: the int16 copy of q costs 64 rounding
         * operations and buys back 64 byte-load/convert/FMA triples per
         * attended position. */
        if (qh16) {
            float    amax, s;
            uint32_t i;

            amax = nd_max_abs(qh, hd);
            if (amax > 0.0f) {
                s    = 32767.0f / amax;
                qinv = amax / 32767.0f;
            } else {
                s = 1.0f;
            }
            for (i = 0; i < hd; i++)
                qh16[i] = (int16_t)nd_rni(qh[i] * s);
        }
#endif

        /* Pass 1: q.k for every position this token may attend - the pinned
         * sinks first, then the most recent part of the window - and the max. */
        for (run = 0; run < 2; run++) {
            uint32_t base  = run ? c->rfirst : 0;
            uint32_t count = run ? c->rcount : c->sinks;

            for (p = 0; p < count; p++) {
                uint32_t sl  = kv_slot(m, base + p);
                size_t   kb  = ((size_t)li * win + sl) * m->kv_dim + (size_t)kvh * hd;
                size_t   sb  = ((size_t)li * win + sl) * nkv + kvh;
                float    dot = dot_score(qh, qh16, m->k_cache + kb, hd, qinv);

                sc[n++] = dot * m->k_scale[sb] * c->scale;
            }
        }
        for (p = 0; p < n; p++)
            if (sc[p] > mx)
                mx = sc[p];

        /* Pass 2: the softmax. `denom` is the float sum of the weights, which
         * is what the output is divided by at the end; `sc` is overwritten with
         * each weight times that position's v scale, and `big` is the largest
         * of those - the unit the integer accumulation is then in. */
        n = 0;
        for (run = 0; run < 2; run++) {
            uint32_t base  = run ? c->rfirst : 0;
            uint32_t count = run ? c->rcount : c->sinks;

            for (p = 0; p < count; p++) {
                uint32_t sl = kv_slot(m, base + p);
                size_t   sb = ((size_t)li * win + sl) * nkv + kvh;
                float    w  = nd_expf(sc[n] - mx);
                float    s  = w * m->v_scale[sb];
                float    a  = fabsf(s);

                denom   += w;
                sc[n++]  = s;
                if (a > big)
                    big = a;
            }
        }
        {
            float inv = (big > 0.0f) ? 127.0f / big : 0.0f;
            uint32_t i;

            for (i = 0; i < n; i++)
                wq[i] = nd_q8(sc[i] * inv);
        }

        memset(oh, 0, sizeof(float) * hd);

        /* Accumulate: 16 output lanes of one head, over every position, in the
         * vector unit - or the same integer sum one multiply at a time where
         * there is no vector unit, so both build the same output. */
        {
            uint32_t ng = ND_VGROUPS(hd), g;
            float    conv = big / 127.0f;

            for (g = 0; g < ng; g++) {
                const int8_t *vg = m->v_cache + vb + (size_t)g * win * 16;
                uint32_t      ln = (hd - g * 16u < 16u) ? hd - g * 16u : 16u;
                uint32_t      i;

#ifdef ND_HAVE_PIE
                if (qh16) {
                    int32_t acc[16] __attribute__((aligned(16)));

                    nd_pie_vacc16(vg, wq, n, acc);
                    for (i = 0; i < ln; i++)
                        oh[g * 16u + i] += (float)acc[i] * conv;
                    continue;
                }
#endif
                {
                    int32_t acc[16];

                    for (i = 0; i < 16u; i++)
                        acc[i] = 0;
                    for (i = 0; i < n; i++) {
                        const int8_t *vp = vg + (size_t)i * 16;
                        uint32_t      j;

                        for (j = 0; j < ln; j++)
                            acc[j] += (int32_t)wq[i] * (int32_t)vp[j];
                    }
                    for (i = 0; i < ln; i++)
                        oh[g * 16u + i] += (float)acc[i] * conv;
                }
            }
        }

        scale_f32(oh, 1.0f / denom, hd);
    }
}

static ND_HOT void attention(nd_model *m, uint32_t li, const float *xin, float *out)
{
    const nd_layer *L    = &m->layer[li];
    uint32_t        hd   = m->head_dim;
    uint32_t        nh   = m->n_heads;
    uint32_t        nkv  = m->n_kv_heads;
    uint32_t        slot = kv_slot(m, m->pos);
    size_t          kvbase = ((size_t)li * m->window + slot) * m->kv_dim;
    size_t          scbase = ((size_t)li * m->window + slot) * nkv;
    uint32_t        i, kh;

    /* q, k, v and the gate all reduce over the same activation, so one
     * prepare and one per-activation table serve all four. */
    {
        int use = cq_use_int(m, &L->q_proj);

        { ND_T0(tp);
          cq_prepare(m, &L->q_proj, xin, m->xh, use);
          ND_T1(tp, ND_P_PREP); }
        { ND_T0(tg);
          const nd_proj ps[4] = {
              { &L->q_proj,    m->q    },
              { &L->k_proj,    m->kbuf },
              { &L->v_proj,    m->vbuf },
              { &L->gate_proj, m->gate },
          };
          cq_gemv(m, &L->q_proj, ps, 4, use);
          ND_T1(tg, ND_P_PROJ); }
    }

    { ND_T0(tn);
    zcrms_heads(m, &L->q_norm, m->q, nh, hd);
    zcrms_heads(m, &L->k_norm, m->kbuf, nkv, hd);

    apply_rope(m, m->q, nh, hd);
    apply_rope(m, m->kbuf, nkv, hd);

    /* Store this position's k/v as symmetric int8, one scale per head. */
    { ND_T0(tkv);
    for (kh = 0; kh < nkv; kh++) {
        float mk = nd_max_abs(m->kbuf + (size_t)kh * hd, hd);
        float mv = nd_max_abs(m->vbuf + (size_t)kh * hd, hd);
        {
            float ks = (mk > 0.0f) ? mk / 127.0f : 1.0f;
            float vs = (mv > 0.0f) ? mv / 127.0f : 1.0f;
            /* One reciprocal per head instead of one division per element. */
            float ki = 1.0f / ks;
            float vi = 1.0f / vs;
            m->k_scale[scbase + kh] = ks;
            m->v_scale[scbase + kh] = vs;
            /* v is stored by 16-lane group: one contiguous run of 16-byte
             * positions per group, which is the order the accumulate reads. */
            {
                size_t   vb   = (((size_t)li * nkv + kh) * ND_VGROUPS(hd) * m->window
                                 + slot) * 16;
                size_t   gstep = (size_t)m->window * 16;

                for (i = 0; i < hd; i++) {
                    m->k_cache[kvbase + kh * hd + i] = nd_q8(m->kbuf[kh * hd + i] * ki);
                    m->v_cache[vb + (i / 16u) * gstep + (i % 16u)] = nd_q8(m->vbuf[kh * hd + i] * vi);
                }
            }
        }
    }
    ND_T1(tkv, ND_P_KVQ); }
    ND_T1(tn, ND_P_NORM); }

    /* Attend to the pinned sinks [0, n_sink) plus the most recent
     * (window - n_sink) positions. With n_sink == 0 this is a plain sliding
     * window; the two runs are visited without materialising a score buffer. */
    { ND_T0(ta);
    {
        attn_ctx actx;
        uint32_t rcap = m->window - m->n_sink;

        actx.m      = m;
        actx.li     = li;
        actx.nkv    = nkv;
        actx.rep    = nh / nkv;
        actx.hd     = hd;
        actx.scale  = 1.0f / sqrtf((float)hd);
        actx.q16    = m->q16;
        actx.window = m->window;
        actx.score  = m->score;
        actx.wq8    = m->wq8;
        actx.sinks  = (m->n_sink < m->pos + 1) ? m->n_sink : m->pos + 1;

        if (m->pos + 1 <= m->n_sink) {
            actx.rfirst = m->pos + 1;
            actx.rcount = 0;
        } else {
            actx.rcount = m->pos + 1 - m->n_sink;
            if (actx.rcount > rcap)
                actx.rcount = rcap;
            actx.rfirst = m->pos + 1 - actx.rcount;
        }
        nd_parallel_rows(attn_heads, &actx, nh);
    }
    ND_T1(ta, ND_P_ATTN); }

    /* Gate, then project back to d_model. */
    { ND_T0(tn2);
    { ND_T0(tga);
      agate_ctx ac = { m->attn, m->gate };
      if (m->attn_dim >= ND_SPLIT_MIN) nd_parallel_rows(agate_rows, &ac, m->attn_dim);
      else                             agate_rows(&ac, 0, m->attn_dim);
      ND_T1(tga, ND_P_AGATE); }
    ND_T1(tn2, ND_P_NORM); }

    {
        int use2 = cq_use_int(m, &L->out_proj);

        { ND_T0(tp2);
          cq_prepare(m, &L->out_proj, m->attn, m->xh, use2);
          ND_T1(tp2, ND_P_PREP); }
        { ND_T0(tg2);
          const nd_proj ps[1] = { { &L->out_proj, out } };
          cq_gemv(m, &L->out_proj, ps, 1, use2);
          ND_T1(tg2, ND_P_PROJ); }
    }
}

/* -------------------------------------------------------- Hadamard MLP */

static ND_HOT void hadamard_mlp(nd_model *m, uint32_t li, const float *x, float *out)
{
    const nd_layer *L  = &m->layer[li];
    uint32_t        dm = m->d_model;
    uint32_t        n  = 1;
    const uint16_t *d1, *d2, *d3;
    float           inv;
    uint32_t        i;

    while (n < dm)
        n <<= 1;
    inv = 1.0f / sqrtf((float)n);

    d1 = (const uint16_t *)nd_cact_data(&m->c, &L->d1);
    d2 = (const uint16_t *)nd_cact_data(&m->c, &L->d2);
    d3 = (const uint16_t *)nd_cact_data(&m->c, &L->d3);

    for (i = 0; i < dm; i++)
        out[i] = nd_f16(d1[i]) * x[i];
    for (i = dm; i < n; i++)
        out[i] = 0.0f;

    { ND_T0(tf1); nd_fwht(out, n); ND_T1(tf1, ND_P_FWHT); }
    { ND_T0(tsl);
      silu_ctx sc = { out, d2, inv };
      if (n >= ND_SPLIT_MIN) nd_parallel_rows(silu_rows, &sc, n);
      else                   silu_rows(&sc, 0, n);
      ND_T1(tsl, ND_P_SILU); }
    { ND_T0(tf2); nd_fwht(out, n); ND_T1(tf2, ND_P_FWHT); }
    for (i = 0; i < n; i++)
        out[i] *= inv * nd_f16(d3[i]);
}

/* ------------------------------------------------------------------ block */

/* u <- block(u); the engram injection happens first when this layer is a site. */
static ND_HOT void block(nd_model *m, uint32_t li, float *u)
{
    const nd_layer *L  = &m->layer[li];
    uint32_t        dm = m->d_model;
    float           inv_s = 1.0f / sqrtf((float)dm);
    uint32_t        s, i;

    for (s = 0; s < m->n_sites; s++) {
        if (m->c.h.sites[s] != li)
            continue;
        {
            const float *ek = m->eg_k + (size_t)s * dm;
            const float *ev = m->eg_v + (size_t)s * dm;
            float        alpha;

            rms_unit(u, dm, m->n1);
            rms_unit(ek, dm, m->n2);
            alpha = sigmoidf_(dot_f32(m->n1, m->n2, dm) * inv_s);
            axpy_f32(u, alpha, ev, dm);
        }
    }

    /* attention sub-block */
    zcrms(m, &L->norm_in, u, dm, m->n1);
    attention(m, li, m->n1, m->aout);
    zcrms(m, &L->post_norm, m->aout, dm, m->n2);
    {
        float g = sigmoidf_(fp16_get(m, &L->attn_gate, 0));
        for (i = 0; i < dm; i++)
            u[i] += g * m->n2[i];
    }

    /* Hadamard MLP sub-block. The MLP writes into a padded buffer, so n2 must
     * hold next_pow2(d_model) floats; for d_model=512 that is exact. */
    { ND_T0(tm);
    zcrms(m, &L->pre_hada, u, dm, m->n1);
    hadamard_mlp(m, li, m->n1, m->n2);
    ND_T1(tm, ND_P_MLP); }
    for (i = 0; i < dm; i++)
        u[i] += m->n2[i];
}

/* ------------------------------------------------------------ mHC mixing */

/* The lane mixing is a lanes-by-lanes matrix applied across lanes of dm
 * elements: u = hpre . lanes, then lanes' = hres . lanes + hpost . y. Nothing
 * in either half crosses an element index, so the element range divides
 * between cores exactly like GEMV rows, and four elements per step keeps four
 * accumulation chains in flight - the inner lanes loop is short enough that a
 * single chain per element is what the core spends its time waiting for. */
typedef struct {
    nd_model   *m;
    const float *hpre, *hres, *hpost;
    uint32_t     n, dm;
    int          mode;                 /* 0 = fold lanes into u, 1 = blend */
} mhc_ctx;

static ND_HOT void mhc_rows(void *vc, uint32_t i0, uint32_t i1)
{
    const mhc_ctx *c = (const mhc_ctx *)vc;
    nd_model      *m  = c->m;
    const float   *lane = m->lane;
    uint32_t       n  = c->n;
    uint32_t       dm = c->dm;
    uint32_t       i  = i0;

    if (c->mode == 0) {
        for (; i + 4 <= i1; i += 4) {
            float    a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            uint32_t j;

            for (j = 0; j < n; j++) {
                const float *v = lane + (size_t)j * dm;
                float        h = c->hpre[j];

                a0 += h * v[i];     a1 += h * v[i + 1];
                a2 += h * v[i + 2]; a3 += h * v[i + 3];
            }
            m->u[i]     = a0;
            m->u[i + 1] = a1;
            m->u[i + 2] = a2;
            m->u[i + 3] = a3;
        }
        for (; i < i1; i++) {
            float    acc = 0.0f;
            uint32_t j;

            for (j = 0; j < n; j++)
                acc += c->hpre[j] * lane[(size_t)j * dm + i];
            m->u[i] = acc;
        }
        return;
    }

    for (; i + 4 <= i1; i += 4) {
        float    u0 = m->u[i]     - m->ublk[i];
        float    u1 = m->u[i + 1] - m->ublk[i + 1];
        float    u2 = m->u[i + 2] - m->ublk[i + 2];
        float    u3 = m->u[i + 3] - m->ublk[i + 3];
        uint32_t j;

        for (j = 0; j < n; j++) {
            float    a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            uint32_t k;

            for (k = 0; k < n; k++) {
                const float *v = lane + (size_t)k * dm;
                float        h = c->hres[j * n + k];

                a0 += h * v[i];     a1 += h * v[i + 1];
                a2 += h * v[i + 2]; a3 += h * v[i + 3];
            }
            {
                float *dst = m->lane_next + (size_t)j * dm;
                float  hp  = c->hpost[j];

                dst[i]     = a0 + hp * u0;
                dst[i + 1] = a1 + hp * u1;
                dst[i + 2] = a2 + hp * u2;
                dst[i + 3] = a3 + hp * u3;
            }
        }
        m->u[i]     = u0;
        m->u[i + 1] = u1;
        m->u[i + 2] = u2;
        m->u[i + 3] = u3;
    }
    for (; i < i1; i++) {
        float    uy = m->u[i] - m->ublk[i];
        uint32_t j;

        for (j = 0; j < n; j++) {
            float    acc = 0.0f;
            uint32_t k;

            for (k = 0; k < n; k++)
                acc += c->hres[j * n + k] * lane[(size_t)k * dm + i];
            m->lane_next[(size_t)j * dm + i] = acc + c->hpost[j] * uy;
        }
        m->u[i] = uy;
    }
}

/* ------------------------------------------------------------------- step */

const float *nd_model_step(nd_model *m, uint32_t token)
{
    const float *hidden = nd_model_step_hidden(m, token);
    return nd_model_logits_all(m, hidden);
}

const float *nd_model_logits_all(nd_model *m, const float *hidden)
{
    ND_T0(tl);
    nd_cq_gemv(&m->c, &m->embedding, nd_cact_data(&m->c, &m->embedding),
               hidden, m->xh, m->logits);
    ND_T1(tl, ND_P_LOGITS);
    return m->logits;
}

void nd_model_logits_subset(nd_model *m, const float *hidden,
                            const uint32_t *ids, uint32_t n, float *out)
{
    ND_T0(tl);
    nd_cq_prepare(&m->embedding, hidden, m->xh);
    nd_cq_gemv_gather(&m->c, &m->embedding, nd_cact_data(&m->c, &m->embedding),
                      m->xh, ids, n, out);
    ND_T1(tl, ND_P_LOGITS);
}

ND_HOT const float *nd_model_step_hidden(nd_model *m, uint32_t token)
{
    uint32_t dm    = m->d_model;
    uint32_t n     = m->lanes;
    uint32_t nl    = n * dm;
    float    escale = sqrtf((float)dm);
    float    inv_n  = 1.0f / (float)n;
    uint32_t i, j, li;

    { ND_T0(te0);
    /* Rotary tables for this position, shared by every layer. */
    for (i = 0; i < m->head_dim / 2; i++) {
        double angle = (double)m->pos * (double)m->rope_inv[i];
        m->rope_cos[i] = nd_cos_f(angle);
        m->rope_sin[i] = nd_sin_f(angle);
    }

    /* Embedding (tied), scaled. */
    nd_cq_dequant_row(&m->c, &m->embedding, nd_cact_data(&m->c, &m->embedding),
                      token, m->xh, m->tmp);
    for (i = 0; i < dm; i++)
        m->tmp[i] *= escale;
    if (m->has_conf)
        pool_cell(m, m->tmp);       /* cells[0] = x0 */
    for (j = 0; j < n; j++)
        for (i = 0; i < dm; i++)
            m->lane[j * dm + i] = m->tmp[i];
    ND_T1(te0, ND_P_EMBED); }

    { ND_T0(te); engram_step(m, token); ND_T1(te, ND_P_ENGRAM); }

    for (li = 0; li < m->n_layers; li++) {
        float hpre[ND_MAX_LANES], hpost[ND_MAX_LANES];
        float hres[ND_MAX_LANES * ND_MAX_LANES];
        mhc_ctx cx;
        float a_pre  = fp16_get(m, &m->mhc_a_pre, li);
        float a_post = fp16_get(m, &m->mhc_a_post, li);
        float a_res  = fp16_get(m, &m->mhc_a_res, li);
        uint32_t lane_id = li % n;

        { ND_T0(tm2);
        rms_unit(m->lane, nl, m->nx);
        ND_T1(tm2, ND_P_MIX); }

        /* The phi tensors stack all layers; this layer owns a row slice. The
         * three slices share one prepared activation, so they go out as one
         * row split: 24 rows divided evenly instead of 4 + 4 + 16 each with
         * their own handshake. */
        { ND_T0(tphi);
        if (m->w8_pad && nd_cq_w8_mode) {
            /* Codebook already in the bytes: no table to build, no table to
             * read, one byte per weight. */
            nd_w8_spec ws[3] = {
                { &m->mhc_phi_pre,  m->w8[0], hpre,  li * n,     n     },
                { &m->mhc_phi_post, m->w8[1], hpost, li * n,     n     },
                { &m->mhc_phi_res,  m->w8[2], hres,  li * n * n, n * n },
            };
            { ND_T0(tq);
            nd_cq_prepare(&m->mhc_phi_pre, m->nx, m->xh);
            ND_T1(tq, ND_P_PHIPREP); }
            { ND_T0(tk);
            nd_cq_w8_prepare(&m->c, m->xh, m->w8_pad, m->w8_group,
                             m->xq8, m->w8coef);
            ND_T1(tk, ND_P_PHIQ); }
            { ND_T0(tg);
            nd_cq_gemv_w8_multi(ws, 3, m->w8_pad, m->w8_group, m->xq8, m->w8coef);
            ND_T1(tg, ND_P_PHIG); }
        } else {
            nd_row_spec sp[3] = {
                { &m->mhc_phi_pre,  nd_cact_data(&m->c, &m->mhc_phi_pre),  hpre,  li * n,     n     },
                { &m->mhc_phi_post, nd_cact_data(&m->c, &m->mhc_phi_post), hpost, li * n,     n     },
                { &m->mhc_phi_res,  nd_cact_data(&m->c, &m->mhc_phi_res),  hres,  li * n * n, n * n },
            };
            nd_cq_prepare(&m->mhc_phi_pre, m->nx, m->xh);
            nd_cq_gemv_rows_multi(&m->c, sp, 3, m->xh);
        }
        ND_T1(tphi, ND_P_PHI); }

        /* mHC gating: the lane mixing coefficients. Its own slot, because it
         * is per-layer library math with no element loop to divide up. */
        { ND_T0(tg1);
        for (j = 0; j < n; j++) {
            float pre_off  = 8.0f * (j == lane_id ? 1.0f : 0.0f) - 4.0f;
            float post_off = -4.0f * (j == lane_id ? 0.0f : 1.0f);
            hpre[j]  = sigmoidf_(a_pre * hpre[j] +
                                 fp16_get(m, &m->mhc_b_pre, li * n + j) + pre_off);
            hpost[j] = 2.0f * sigmoidf_(a_post * hpost[j] +
                                 fp16_get(m, &m->mhc_b_post, li * n + j) + post_off);
        }
        for (i = 0; i < n * n; i++)
            hres[i] = a_res * hres[i] + fp16_get(m, &m->mhc_b_res, li * n * n + i);
        sinkhorn(hres, n);
        ND_T1(tg1, ND_P_GATE); }

        { ND_T0(tm3);
        cx.m    = m;
        cx.hpre = hpre;
        cx.hres = hres;
        cx.hpost = hpost;
        cx.n    = n;
        cx.dm   = dm;
        cx.mode = 0;
        nd_parallel_rows(mhc_rows, &cx, dm);           /* u = hpre . lanes */
        ND_T1(tm3, ND_P_MIX); }

        /* y = block(u) - u */
        memcpy(m->ublk, m->u, sizeof(float) * dm);
        block(m, li, m->u);

        { ND_T0(tm4);
        cx.mode = 1;                                   /* blend + lanes' */
        nd_parallel_rows(mhc_rows, &cx, dm);
        {
            float *swap = m->lane;
            m->lane      = m->lane_next;
            m->lane_next = swap;
        }
        ND_T1(tm4, ND_P_MIX); }

        if (m->has_conf) {
            /* collect_hidden yields the mean over lanes for each layer. */
            for (i = 0; i < dm; i++) {
                float acc = 0.0f;
                for (j = 0; j < n; j++)
                    acc += m->lane[j * dm + i];
                m->n1[i] = acc * inv_n;
            }
            { ND_T0(tc); pool_cell(m, m->n1); ND_T1(tc, ND_P_CONF); }
        }
    }

    /* Mean over lanes, final norm, tied-embedding logits. */
    for (i = 0; i < dm; i++) {
        float acc = 0.0f;
        for (j = 0; j < n; j++)
            acc += m->lane[j * dm + i];
        m->tmp[i] = acc * inv_n;
    }
    zcrms(m, &m->final_norm, m->tmp, dm, m->y);

    m->pos++;
    return m->y;
}

/* ------------------------------------------------------------ stage benching
 *
 * Measurement only: one elementwise stage of the forward pass, run on the
 * model's own buffers `passes` times, so `!stages` can hold a stage against the
 * same stage as it runs inside a token. The difference between the two is what
 * the rest of the token does to it - cache pressure, branch prediction, whether
 * the work is split - not what the algorithm costs, and that difference is the
 * part an optimization could still reach.
 *
 * Only scratch buffers are written (lane, lane_next, nx, u, ublk, n1, n2, q,
 * y). Nothing that carries a conversation is - pos, hist, the KV cache, the
 * engram history, the confidence pool - and every scratch buffer here is
 * re-derived from the embedding and the weights at the start of the next step,
 * so measuring cannot change what the model says next.
 *
 * Returns the microseconds the `passes` took; main.c knows how many times each
 * stage runs in a token and prints it next to the profile line it belongs to.
 */
uint64_t nd_model_stage_bench(nd_model *m, int stage, uint32_t passes)
{
    uint32_t dm = m->d_model, n = m->lanes, nl = n * dm;
    uint32_t p, i;
    float    hpre[ND_MAX_LANES], hpost[ND_MAX_LANES];
    float    hres[ND_MAX_LANES * ND_MAX_LANES];
    mhc_ctx  cx;
    int64_t  t0;

    for (i = 0; i < n; i++) {
        hpre[i]  = 0.5f + 0.1f * (float)i;
        hpost[i] = 1.0f - 0.05f * (float)i;
    }
    for (i = 0; i < n * n; i++)
        hres[i] = 20.0f * (float)i - 300.0f;     /* log-domain, as phi_res gives */

    t0 = (int64_t)ND_NOW_US();
    switch (stage) {
    case ND_ST_RMS2048:                          /* what starts every layer */
        for (p = 0; p < passes; p++)
            rms_unit(m->lane, nl, m->nx);
        break;
    case ND_ST_ZCRMS:                            /* norm_in / post_norm / pre_hada */
        for (p = 0; p < passes; p++)
            zcrms(m, &m->layer[0].norm_in, m->u, dm, m->n1);
        break;
    case ND_ST_ZCRMS_HEADS:                      /* q_norm, k_norm */
        for (p = 0; p < passes; p++)
            zcrms_heads(m, &m->layer[0].q_norm, m->q, m->n_heads, m->head_dim);
        break;
    case ND_ST_ROPE:                             /* q, kbuf */
        for (p = 0; p < passes; p++)
            apply_rope(m, m->q, m->n_heads, m->head_dim);
        break;
    case ND_ST_MIX0:                             /* u = hpre . lanes */
        cx.m = m; cx.hpre = hpre; cx.hres = hres; cx.hpost = hpost;
        cx.n = n; cx.dm = dm; cx.mode = 0;
        for (p = 0; p < passes; p++)
            nd_parallel_rows(mhc_rows, &cx, dm);
        break;
    case ND_ST_MIX1:                             /* blend + lanes' */
        cx.m = m; cx.hpre = hpre; cx.hres = hres; cx.hpost = hpost;
        cx.n = n; cx.dm = dm; cx.mode = 1;
        for (p = 0; p < passes; p++)
            nd_parallel_rows(mhc_rows, &cx, dm);
        break;
    case ND_ST_SINK:                             /* 20 logsumexp iterations, 4x4 */
        for (p = 0; p < passes; p++)
            sinkhorn(hres, n);
        break;
    case ND_ST_DOT:                              /* the reduce loop on its own */
        for (p = 0; p < passes; p++)
            m->y[0] = dot_f32(m->n1, m->n2, dm);
        break;
    default:
        break;
    }
    return ND_NOW_US() - (uint64_t)t0;
}

/* Measurement only: what the C library this build links against answers for the
 * few expressions the engine borrows from it. The engine's own arithmetic
 * (nd_expf, nd_log1n, nd_f16, the PIE kernels) is meant to come out the same on
 * every platform; what is not the same by construction is anything from libm -
 * and the engine does use libm: a sqrtf in every norm, the logf the Sinkhorn can
 * be built with, and the double cos/sin the rotary tables are rounded from once a
 * token. nd_libm_fp_names is exported with it so the board (`!libm`) and the PC
 * harness (`needle_host --libm`) print the same list in the same order and the
 * two can be compared bit for bit. */
const char *const nd_libm_fp_names[ND_FP_COUNT] = {
    "sqrtf(2)", "sqrtf(0.5)", "sqrtf(1234.5678)",
    "cosf(1)", "sinf(1)", "cosf(87.3)", "sinf(87.3)",
    "cosf(300.7)", "sinf(300.7)",
    "powf(10000,0.03125)", "powf(10000,1.96875)",
    "expf(-1.5)", "logf(3.5)",
    "nd_log1n(3.7) [engine]", "nd_expf(-2.25) [engine]",
    "s*s", "s/3", "s*s*s", "1/(s*s)",
    "nd_rope_cos(1)", "nd_rope_sin(87.3)", "nd_rope_cos(300.7)"
};

/* `seed` is a parameter and not a literal in the expressions below so that no
 * compiler can fold them: the last four exist to show what a platform does with
 * a denormal product, a denormal quotient, an underflow and an overflow, and
 * that is only visible when the value is actually computed. Both callers pass
 * the same 1e-20. The final three are the rotary tables' own form - double in,
 * float out - so the probe compares what the model actually uses. */
void nd_libm_fingerprint(uint32_t out[ND_FP_COUNT], float seed)
{
    float v[ND_FP_COUNT];
    int   i;

    v[0]  = sqrtf(2.0f);
    v[1]  = sqrtf(0.5f);
    v[2]  = sqrtf(1234.5678f);
    v[3]  = cosf(1.0f);
    v[4]  = sinf(1.0f);
    v[5]  = cosf(87.3f);
    v[6]  = sinf(87.3f);
    v[7]  = cosf(300.7f);
    v[8]  = sinf(300.7f);
    v[9]  = 1.0f / powf(10000.0f, (float)(2 * 1) / 64.0f);   /* rope_inv, i=1  */
    v[10] = 1.0f / powf(10000.0f, (float)(2 * 63) / 64.0f);  /* rope_inv, i=63 */
    v[11] = expf(-1.5f);
    v[12] = logf(3.5f);
    v[13] = nd_log1n(3.7f);
    v[14] = nd_expf(-2.25f);
    v[15] = seed * seed;                    /* 1e-40: denormal      */
    v[16] = seed / 3.0f;                   /* denormal quotient     */
    v[17] = seed * seed * seed;            /* 1e-60: underflow      */
    v[18] = 1.0f / (seed * seed);          /* 1e40: overflow        */
    v[19] = nd_cos_f(1.0);
    v[20] = nd_sin_f(87.3);
    v[21] = nd_cos_f(300.7);

    for (i = 0; i < ND_FP_COUNT; i++)
        memcpy(&out[i], &v[i], sizeof(out[i]));
}

/* The rotary tables the model actually runs on: the `rope_inv` built at open
 * (whatever form that took) and the per-token `cosf/sinf` applied to it at a
 * list of positions, reduced to one checksum for the table and two per
 * position. This is the comparison that matters: not whether two platforms agree
 * on a handful of probed points, but whether they agree on the values fed to all
 * 27 layers. */
void nd_rope_fingerprint(const nd_model *m, const uint32_t *pos,
                        uint32_t npos, uint32_t out[])
{
    uint32_t half = m->head_dim / 2;
    uint32_t p, i, u;

    if (half > ND_ROPE_MAX)
        half = ND_ROPE_MAX;

    out[0] = 0;
    for (i = 0; i < half; i++) {
        memcpy(&u, &m->rope_inv[i], sizeof(u));
        out[0] ^= u;
    }
    for (p = 0; p < npos; p++) {
        uint32_t cs = 0, ss = 0;

        for (i = 0; i < half; i++) {
            double a = (double)pos[p] * (double)m->rope_inv[i];
            float  c = nd_cos_f(a);
            float  s = nd_sin_f(a);

            memcpy(&u, &c, sizeof(u)); cs ^= u;
            memcpy(&u, &s, sizeof(u)); ss ^= u;
        }
        out[1 + 2 * p] = cs;
        out[2 + 2 * p] = ss;
    }
}
