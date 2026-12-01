/* SPDX-License-Identifier: GPL-3.0-only */
/* Does the engine's Sinkhorn match the reference, and how well?

 * The reference is _sinkhorn in cactus/model/architecture.py and in
 * upstream needle-2-esp32's tools/ref_forward.py: 20 rounds of logsumexp on rows then
 * columns, then exp. The reference numbers in float64; the engine runs in
 * float32 on a microcontroller. This file compares float32 variants against the
 * float64 result on inputs shaped like the model's own, because the iteration is
 * ill-conditioned there and a change that looks like "same math, fewer cycles"
 * can move the model's confidence by 1e-3.
 *
 * Build (host): gcc -O2 -I ../components/needle/include -o sinktest sinktest.c -lm
 * Run:          ./sinktest
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "nd_quant.h"

#define ND_SINKHORN 20

/* --------------------------------------------------------------- references */

static void sinkhorn_ref(double *a, int n)
{
    int it, i, j;

    for (it = 0; it < ND_SINKHORN; it++) {
        for (i = 0; i < n; i++) {                     /* rows */
            double mx = a[i * n], sum = 0.0;
            for (j = 1; j < n; j++)
                if (a[i * n + j] > mx) mx = a[i * n + j];
            for (j = 0; j < n; j++)
                sum += exp(a[i * n + j] - mx);
            {
                double lse = mx + log(sum);
                for (j = 0; j < n; j++)
                    a[i * n + j] -= lse;
            }
        }
        for (j = 0; j < n; j++) {                     /* columns */
            double mx = a[j], sum = 0.0;
            for (i = 1; i < n; i++)
                if (a[i * n + j] > mx) mx = a[i * n + j];
            for (i = 0; i < n; i++)
                sum += exp(a[i * n + j] - mx);
            {
                double lse = mx + log(sum);
                for (i = 0; i < n; i++)
                    a[i * n + j] -= lse;
            }
        }
    }
    for (i = 0; i < n * n; i++)
        a[i] = exp(a[i]);
}

/* ------------------------------------------------------------------ float32 */

/* What the engine does today. */
static void sinkhorn_nd(float *a, uint32_t n)
{
    uint32_t it, i, j;

    for (it = 0; it < ND_SINKHORN; it++) {
        for (i = 0; i < n; i++) {
            float mx = a[i * n], sum = 0.0f;
            for (j = 1; j < n; j++) if (a[i * n + j] > mx) mx = a[i * n + j];
            for (j = 0; j < n; j++) sum += nd_expf(a[i * n + j] - mx);
            {
                float lse = mx + nd_log1n(sum);
                for (j = 0; j < n; j++) a[i * n + j] -= lse;
            }
        }
        for (j = 0; j < n; j++) {
            float mx = a[j], sum = 0.0f;
            for (i = 1; i < n; i++) if (a[i * n + j] > mx) mx = a[i * n + j];
            for (i = 0; i < n; i++) sum += nd_expf(a[i * n + j] - mx);
            {
                float lse = mx + nd_log1n(sum);
                for (i = 0; i < n; i++) a[i * n + j] -= lse;
            }
        }
    }
    for (i = 0; i < n * n; i++)
        a[i] = nd_expf(a[i]);
}

/* What it did while the log came from libm. */
static void sinkhorn_libm(float *a, uint32_t n)
{
    uint32_t it, i, j;

    for (it = 0; it < ND_SINKHORN; it++) {
        for (i = 0; i < n; i++) {
            float mx = a[i * n], sum = 0.0f;
            for (j = 1; j < n; j++) if (a[i * n + j] > mx) mx = a[i * n + j];
            for (j = 0; j < n; j++) sum += nd_expf(a[i * n + j] - mx);
            {
                float lse = mx + logf(sum);
                for (j = 0; j < n; j++) a[i * n + j] -= lse;
            }
        }
        for (j = 0; j < n; j++) {
            float mx = a[j], sum = 0.0f;
            for (i = 1; i < n; i++) if (a[i * n + j] > mx) mx = a[i * n + j];
            for (i = 0; i < n; i++) sum += nd_expf(a[i * n + j] - mx);
            {
                float lse = mx + logf(sum);
                for (i = 0; i < n; i++) a[i * n + j] -= lse;
            }
        }
    }
    for (i = 0; i < n * n; i++)
        a[i] = nd_expf(a[i]);
}

/* Log space only for the reduction, matrix materialised as floats: the form the
 * engine does NOT use, kept here because it was the tempting one. */
static void sinkhorn_linear(float *a, uint32_t n)
{
    uint32_t it, i, j;
    float hi = a[0];

    for (i = 1; i < n * n; i++) if (a[i] > hi) hi = a[i];
    for (i = 0; i < n * n; i++) a[i] = nd_expf(a[i] - hi);

    for (it = 0; it < ND_SINKHORN; it++) {
        for (i = 0; i < n; i++) {
            float sum = 0.0f;
            for (j = 0; j < n; j++) sum += a[i * n + j];
            if (sum > 0.0f) { float inv = 1.0f / sum; for (j = 0; j < n; j++) a[i * n + j] *= inv; }
        }
        for (j = 0; j < n; j++) {
            float sum = 0.0f;
            for (i = 0; i < n; i++) sum += a[i * n + j];
            if (sum > 0.0f) { float inv = 1.0f / sum; for (i = 0; i < n; i++) a[i * n + j] *= inv; }
        }
    }
}

/* ------------------------------------------------------------------ scoring */

/* Worst relative difference against the reference, and mass error (the mixing
 * matrix is applied to a lane stack, so what matters is how much weight lands on
 * the wrong lane). */
static void score(const float *x, const double *r, uint32_t n, float *rel, float *mass)
{
    uint32_t i, j;

    *rel = 0.0f;
    *mass = 0.0f;
    for (i = 0; i < n; i++) {
        float mr = 0.0f;
        for (j = 0; j < n; j++) {
            float a = x[i * n + j];
            double b = r[i * n + j];
            float d = (float)fabsf(a - (float)b);
            float m = fmaxf(fabsf(a), (float)fabs(b));
            if (m > 1e-30f && d / m > *rel) *rel = d / m;
            mr += a;
        }
        {
            double br = 0.0;
            for (j = 0; j < n; j++) br += r[i * n + j];
            if (fabsf(mr - (float)br) > *mass) *mass = fabsf(mr - (float)br);
        }
    }
}

int main(void)
{
    const float spreads[] = { 2.0f, 5.6f, 33.8f, 100.0f, 531.0f, 1313.0f, 2126.8f };
    uint32_t s, k;
    srand(12345);

    /* 1. Accuracy of the two logarithms themselves. */
    {
        float wl = 0.0f, wn = 0.0f, smin = 1e30f, smax = 0.0f;

        for (k = 0; k < 200000; k++) {
            float x = 1.0f + 7.0f * (float)rand() / (float)RAND_MAX;   /* [1,8] */
            double r = log((double)x);
            float dl = (float)fabs((double)logf(x) - r);
            float dn = (float)fabs((double)nd_log1n(x) - r);
            if (dl > wl) wl = dl;
            if (dn > wn) wn = dn;
        }
        for (k = 0; k < 20000; k++) {
            float a[16], mx, sum = 0.0f;
            uint32_t j;
            for (j = 0; j < 16; j++) a[j] = -1000.0f * (float)rand() / (float)RAND_MAX;
            mx = a[0];                       /* as the engine does: a real element */
            for (j = 1; j < 16; j++) if (a[j] > mx) mx = a[j];
            for (j = 0; j < 16; j++) sum += nd_expf(a[j] - mx);
            if (sum < smin) smin = sum;
            if (sum > smax) smax = sum;
        }
        printf("log on [1,8]: libm abs err max %.2e, nd_log1n abs err max %.2e\n",
               wl, wn);
        printf("sum-of-exponentials over a random row of 16: min %.4f max %.4f (n=16 -> [1,16])\n\n",
               smin, smax);
    }

    printf("%9s %14s %14s %14s %14s\n",
           "spread", "nd vs ref", "libm vs ref", "linear vs ref", "nd mass err");
    for (s = 0; s < sizeof(spreads) / sizeof(spreads[0]); s++) {
        float w_nd = 0.0f, w_lm = 0.0f, w_ln = 0.0f, m_nd = 0.0f;

        for (k = 0; k < 400; k++) {
            float af[16], bf[16], cf[16];
            double ar[16];
            uint32_t i;
            float sp = spreads[s], hi = 20.0f;
            float r_nd, r_lm, r_ln, ms;

            for (i = 0; i < 16; i++) {
                af[i] = hi - sp * (float)rand() / (float)RAND_MAX;
                ar[i] = (double)af[i];
            }
            memcpy(bf, af, sizeof af);
            memcpy(cf, af, sizeof af);

            sinkhorn_ref(ar, 4);
            sinkhorn_nd(af, 4);
            sinkhorn_libm(bf, 4);
            sinkhorn_linear(cf, 4);

            score(af, ar, 4, &r_nd, &ms);
            score(bf, ar, 4, &r_lm, &ms);
            score(cf, ar, 4, &r_ln, &ms);
            if (r_nd > w_nd) w_nd = r_nd;
            if (r_lm > w_lm) w_lm = r_lm;
            if (r_ln > w_ln) w_ln = r_ln;
            if (ms > m_nd) m_nd = ms;
        }
        printf("%9.1f %14.3e %14.3e %14.3e %14.3e\n", spreads[s], w_nd, w_lm, w_ln, m_nd);
    }
    return 0;
}
