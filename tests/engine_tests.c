/* SPDX-License-Identifier: GPL-3.0-only */
/* Engine tests that need no hardware.

   ./build-host/engine_tests models/needle2.cact [tools/lights.json]

   What is checked is the part of the engine that has one right answer:

   - the .cact container: a good blob parses, every tensor's bytes lie inside it,
     a truncated blob and a damaged magic are refused rather than half-read;
   - the tokenizer: the same text encodes to the same ids, the ids decode back
     to the text, and an output array that is too small comes back as an error
     instead of a partial encoding;
   - the two quantised matvec paths: the float-table path and the integer
     code-mask path agree on the same weights and activation, and the C
     reference agrees with the production path bit for bit - the same property
     the board's `!micro` checks against its hand-written kernels;
   - the tool-call grammar: a valid call is accepted and reported complete, an
     undeclared tool name is rejected byte by byte, and a half-written call is
     not complete;
   - per-model state: two open models do not share their sampling buffers, which
     is what lets two clients be served at the same time.

   Exits non-zero if any check fails. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "nd_cact.h"
#include "nd_grammar.h"
#include "nd_model.h"
#include "nd_quant.h"
#include "nd_tokenizer.h"

static int checks, failures;

static void ok(int cond, const char *what)
{
    checks++;
    if (cond) {
        printf("  ok    %s\n", what);
    } else {
        failures++;
        printf("  FAIL  %s\n", what);
    }
}

static unsigned char *read_file(const char *path, size_t *out)
{
    FILE *f = fopen(path, "rb");
    unsigned char *buf;
    size_t n;

    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    n = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    buf = malloc(n + 1);
    if (buf && fread(buf, 1, n, f) == n) buf[n] = 0; else { free(buf); buf = NULL; }
    fclose(f);
    if (buf) *out = n;
    return buf;
}

/* ------------------------------------------------------------------ container */

static void test_container(const unsigned char *blob, size_t size)
{
    nd_cact c;
    uint32_t i, n2 = 0;
    int bad_bounds = 0, bad_bits = 0;

    printf("container\n");
    ok(nd_cact_open(&c, blob, size) == 0, "a complete .cact parses");
    ok(c.n > 0 && c.n == c.h.num_tensors, "the tensor count matches the header");

    for (i = 0; i < c.n; i++) {
        nd_tensor t;
        const void *p;
        if (nd_cact_tensor(&c, i, &t) != 0) { bad_bounds = 1; break; }
        p = nd_cact_data(&c, &t);
        if ((const unsigned char *)p < c.base ||
            (const unsigned char *)p + t.nbytes > c.base + c.size)
            bad_bounds = 1;
        if (t.dtype == ND_DT_CQ) {
            if (t.bits != 2u && t.bits != 3u && t.bits != 4u) bad_bits = 1;
            if (t.bits == 2u && t.group > 0) n2++;
        }
    }
    ok(!bad_bounds, "every tensor's bytes lie inside the blob");
    ok(!bad_bits, "every quantised tensor declares 2, 3 or 4 bits");
    ok(n2 > 0, "the model has 2-bit quantised tensors");

    {
        nd_cact c2;
        uint32_t i2;
        size_t data_end = 0;
        unsigned char *cut = malloc(size);
        ok(cut != NULL, "allocated a copy for the damage tests");
        if (cut) {
            memcpy(cut, blob, size);
            /* One byte past the end of the container is padding the parser does
             * not need; the interesting case is cutting into a tensor's bytes. */
            for (i2 = 0; i2 < c.n; i2++) {
                nd_tensor t;
                if (nd_cact_tensor(&c, i2, &t) != 0) continue;
                if ((size_t)t.offset + t.nbytes > data_end)
                    data_end = (size_t)t.offset + t.nbytes;
            }
            ok(nd_cact_open(&c2, cut, data_end - 1) != 0,
               "a blob cut inside a tensor's bytes is refused");
            cut[3] ^= 0xFF;                     /* inside the magic */
            ok(nd_cact_open(&c2, cut, size) != 0, "a damaged magic is refused");
            free(cut);
        }
    }
}

/* ----------------------------------------------------------------- tokenizer */

static void test_tokenizer(const nd_tokenizer *tok)
{
    static const char *TEXTS[] = {
        "dim the kitchen lights to 30 percent",
        "turn off the bathroom lights and set the living room to 45 percent",
        "\xe5\x8f\xb0\xe7\x81\xaf\xe8\xb0\x83\xe4\xbd\x8e",   /* Chinese, UTF-8 */
    };
    size_t k;

    printf("tokenizer\n");
    for (k = 0; k < sizeof(TEXTS) / sizeof(TEXTS[0]); k++) {
        uint32_t a[256], b[256];
        char back[1024];
        int na = nd_tok_encode(tok, TEXTS[k], strlen(TEXTS[k]), a, 256);
        int nb = nd_tok_encode(tok, TEXTS[k], strlen(TEXTS[k]), b, 256);
        int dn = na > 0 ? nd_tok_decode(tok, a, (uint32_t)na, back, sizeof(back)) : -1;

        ok(na > 0, "text encodes to ids");
        ok(na == nb && memcmp(a, b, sizeof(uint32_t) * (size_t)na) == 0,
           "the same text encodes to the same ids");
        ok(dn > 0 && strcmp(back, TEXTS[k]) == 0, "the ids decode back to the text");
    }
    {
        uint32_t few[2];
        ok(nd_tok_encode(tok, TEXTS[0], strlen(TEXTS[0]), few, 2) == -1,
           "an output array that is too small is an error, not a truncation");
    }
}

/* ---------------------------------------------------------------- quantised */

static void find_test_tensor(const nd_cact *c, nd_tensor *t)
{
    uint32_t i;

    memset(t, 0, sizeof(*t));
    for (i = 0; i < c->n; i++) {
        nd_tensor x;
        if (nd_cact_tensor(c, i, &x) != 0) continue;
        if (x.dtype == ND_DT_CQ && x.bits == 2u && x.group == 128u &&
            x.shape[0] >= 8 && x.shape[1] >= 128) { *t = x; return; }
    }
}

static void test_quant_paths(const nd_cact *c)
{
    nd_tensor t;
    uint32_t in_pad, rows, ngroup, i, r;
    float *xh, *lut, *ya, *yb, *yc;
    int8_t *xq;
    float *coef;
    double worst_abs = 0.0, worst_mag = 0.0;
    int bitexact = 1;

    printf("quantised matvec paths\n");
    find_test_tensor(c, &t);
    if (t.shape[0] < 8) { ok(0, "no 2-bit tensor of the tested shape to compare"); return; }

    in_pad = nd_cq_in_pad(&t);
    rows   = t.shape[0];
    ngroup = in_pad / t.group;

    xh  = malloc(sizeof(float) * in_pad);
    lut = malloc(sizeof(float) * nd_cq_lut_floats(in_pad));
    ya  = malloc(sizeof(float) * rows);
    yb  = malloc(sizeof(float) * rows);
    yc  = malloc(sizeof(float) * rows);
    xq  = malloc(nd_cq_int_act_bytes(in_pad));
    coef = malloc(sizeof(float) * nd_cq_int_coef_floats(ngroup));
    ok(xh && lut && ya && yb && yc && xq && coef, "allocated the comparison buffers");
    if (!xh || !lut || !ya || !yb || !yc || !xq || !coef) return;

    for (i = 0; i < in_pad; i++) {
        float s = sinf((float)i * 12.9898f) * 43758.5453f;
        xh[i] = (float)(((int)(s * 1000.0) % 2000) - 1000) / 700.0f;
    }

    nd_cq_lut_build(c, xh, in_pad, lut);
    nd_cq_gemv_lut2(&t, nd_cact_data(c, &t), lut, ya);

    nd_cq_int_build(c, xh, in_pad, t.group, xq, coef);
    {
        nd_int_spec sp = { &t, nd_cact_data(c, &t), yb };
        nd_cq_gemv_int_multi(&sp, 1, in_pad, t.group, xq, coef);
    }
    for (r = 0; r < rows; r++) {
        double d = fabs((double)ya[r] - (double)yb[r]);
        double n = fabs((double)ya[r]);
        if (d > worst_abs) worst_abs = d;
        if (n > worst_mag) worst_mag = n;
    }
    printf("  note  tensor %ux%u 2-bit: max |lut-int| = %.4f, max |value| = %.3f\n",
           rows, in_pad, worst_abs, worst_mag);
    ok(worst_abs < 0.02 * worst_mag + 1e-3,
       "the float-table path and the integer code-mask path agree to within 2% of the values");

    {
        /* The production dispatch and the one-weight-at-a-time reference must
         * agree exactly; that is the property `!micro` holds the hand-written
         * kernels to on the board. */
        nd_int_spec sp = { &t, nd_cact_data(c, &t), yc };
        nd_cq_int_rows_ref(&sp, in_pad, t.group, xq, coef, 0, rows);
        for (r = 0; r < rows; r++) if (yb[r] != yc[r]) bitexact = 0;
    }
    ok(bitexact, "the production integer path matches the C reference bit for bit");

    /* `nd_cq_dequant_row` (the row form used by the engram tables and the
     * embedding) is not checked against the packed paths here: the two put the
     * format's in-group Hadamard on opposite sides of the product, and a test
     * that only restates one convention over again would be noise. The two
     * paths that actually run per token are compared above. */
    free(xh); free(lut); free(ya); free(yb); free(yc); free(xq); free(coef);
}

/* ------------------------------------------------------------------ grammar */

static const char *VALID_CALL =
    "[{\"name\":\"set_brightness\",\"arguments\":{\"room\":\"kitchen\",\"percent\":30}}]";

static int feed(nd_gstate *s, const char *text)
{
    for (; *text; text++)
        if (!nd_gstate_byte(s, *text))
            return 0;
    return 1;
}

static void test_grammar(const char *schema)
{
    nd_grammar g;
    nd_gstate st;
    const char *err = NULL;
    char *compact = malloc(strlen(schema) + 16);

    printf("tool-call grammar\n");
    ok(compact != NULL, "allocated a schema buffer");
    if (!compact) return;
    ok(nd_json_compact(schema, strlen(schema), compact, strlen(schema) + 16) > 0,
       "a pretty-printed schema compacts to the form the model was trained on");
    ok(nd_grammar_compile(&g, compact, strlen(compact), &err) == 0,
       "the schema compiles into a grammar");

    nd_gstate_init(&st, &g);
    nd_gstate_open(&st);
    ok(feed(&st, VALID_CALL) && nd_gstate_complete(&st), "a valid call is accepted");

    nd_gstate_init(&st, &g);
    nd_gstate_open(&st);
    ok(!feed(&st, "[{\"name\":\"turn_off_the_moon\",\"arguments\":{}}]"),
       "an undeclared tool name is rejected");

    nd_gstate_init(&st, &g);
    nd_gstate_open(&st);
    feed(&st, "[{\"name\":\"set_brightness\",\"arguments\":{\"room\":\"kitchen\"");
    ok(!nd_gstate_complete(&st), "a half-written call is not complete");

    free(compact);
}

/* ------------------------------------------------------- per-model state */

static void test_two_models(const unsigned char *blob, size_t size)
{
    nd_model a, b;

    printf("per-model state\n");
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    ok(nd_model_open(&a, blob, size) == 0, "a first model instance opens");
    ok(nd_model_open(&b, blob, size) == 0, "a second opens over the same weights");
    if (a.s_cand && b.s_cand) {
        ok(a.s_cand != b.s_cand && a.s_score != b.s_score,
           "the two instances do not share their sampling buffers");
    } else {
        ok(0, "sampling buffers were not allocated");
    }
    nd_model_close(&a);
    nd_model_close(&b);
}

int main(int argc, char **argv)
{
    const char *model_path = argc > 1 ? argv[1] : "models/needle2.cact";
    const char *schema_path = argc > 2 ? argv[2] : "tools/lights.json";
    size_t size = 0, ssize = 0;
    unsigned char *blob = read_file(model_path, &size);
    unsigned char *schema = blob ? read_file(schema_path, &ssize) : NULL;
    nd_cact c;
    nd_tokenizer tok;
    uint32_t ti;
    int tok_found = 0;

    if (!blob) { fprintf(stderr, "no model blob: %s\n", model_path); return 2; }
    if (nd_cact_open(&c, blob, size) != 0) { fprintf(stderr, "bad blob\n"); return 2; }

    /* The tokenizer is the blob's one RAW tensor, the same way nd_model_open
     * finds it - the tests must not depend on the model being open. */
    memset(&tok, 0, sizeof(tok));
    for (ti = c.n; ti-- > 0;) {
        nd_tensor t;
        nd_cact_tensor(&c, ti, &t);
        if (t.dtype == ND_DT_RAW) {
            tok_found = nd_tok_init(&tok, nd_cact_data(&c, &t), (size_t)t.nbytes) == 0;
            break;
        }
    }
    if (!tok_found) { fprintf(stderr, "no tokenizer tensor in %s\n", model_path); return 2; }

    test_container(blob, size);
    test_tokenizer(&tok);
    test_quant_paths(&c);
    if (schema) test_grammar((const char *)schema);
    else fprintf(stderr, "note: %s not found, skipping the grammar checks\n", schema_path);
    test_two_models(blob, size);

    nd_tok_free(&tok);
    free(schema);
    free(blob);

    printf("\n%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
