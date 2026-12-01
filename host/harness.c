/* SPDX-License-Identifier: GPL-3.0-only */
/* Same flow as the firmware, on the PC: open the .cact, prime the tool prefix,
 * answer one request, print the tokens and the timings. This is the parity
 * reference for the ESP32 build — the engine has no arch-specific kernels, so
 * host and device output should match token for token.
 *
 * usage: needle_host <model.cact> ["request text"]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "nd_grammar.h"
#include "nd_model.h"
#include "nd_quant.h"
#include "nd_sample.h"
#include "nd_tokenizer.h"
#include "../main/tools_schema.h"

#define MAX_NEW 96

static double now_s(void)
{
    return (double)clock() / CLOCKS_PER_SEC;
}

static uint8_t *slurp(const char *path, size_t *out)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    size_t n = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(n);
    if (!b || fread(b, 1, n, f) != n) {
        fprintf(stderr, "cannot read %s\n", path);
        fclose(f);
        free(b);
        return NULL;
    }
    fclose(f);
    *out = n;
    return b;
}

static void run(nd_model *m, nd_grammar *g, const char *query, int show_think)
{
    static uint32_t ids[512];
    static char     out[1024];
    static char     suf[2048];        /* same bound the firmware gives a turn */
    nd_sampler      smp;
    const float    *lg = NULL;
    uint32_t        w = 0, produced = 0;
    int             trace = getenv("NEEDLE_TRACE") != NULL;

    snprintf(suf, sizeof(suf), "\n%s<|im_end|>\n<|im_start|>assistant\n", query);
    nd_model_rewind(m);
    nd_sampler_init(&smp, &m->tok, g);

    int n = nd_tok_encode_ex(&m->tok, suf, strlen(suf), ids,
                             sizeof(ids) / sizeof(ids[0]), 0);
    if (n < 0) {
        printf("ERR prompt_too_long\n");
        return;
    }
    double t0 = now_s();
    for (int i = 0; i < n; i++)
        lg = nd_model_step_hidden(m, ids[i]);
    double pre = now_s() - t0;
    printf("EVT prefill tokens=%d ms=%.0f tps=%.1f\n", n, pre * 1000, n / pre);

    if (!show_think) {
        uint32_t forced[8], nf = 0, tmp[4];
        forced[nf++] = ND_THINK_START_ID;
        forced[nf++] = ND_THINK_END_ID;
        int tn = nd_tok_encode_ex(&m->tok, "\n", 1, tmp, 4, 0);
        for (int i = 0; i < tn; i++)
            forced[nf++] = tmp[i];
        forced[nf++] = ND_TOOL_CALL_START_ID;
        for (uint32_t i = 0; i < nf; i++) {
            char pc[128];
            nd_sample_accept(&smp, forced[i]);
            nd_tok_decode_ex(&m->tok, &forced[i], 1, pc, sizeof(pc), 0);
            fputs(pc, stdout);
            if (w + strlen(pc) < sizeof(out) - 1) {
                strcpy(out + w, pc);
                w += strlen(pc);
            }
            lg = nd_model_step_hidden(m, forced[i]);
        }
    }

    t0 = now_s();
    for (int i = 0; i < MAX_NEW; i++) {
        uint32_t id = nd_sample_hidden(m, &smp, lg);
        char     piece[256];
        if (id == (uint32_t)-1) {
            printf("ERR no_legal_token\n");
            break;
        }
        if (trace) {
            float   b1 = -1e30f, b2 = -1e30f;
            uint32_t i1 = 0, i2 = 0, k;
            for (k = 0; k < m->vocab; k++) {
                if (lg[k] > b1) { b2 = b1; i2 = i1; b1 = lg[k]; i1 = k; }
                else if (lg[k] > b2) { b2 = lg[k]; i2 = k; }
            }
            printf("LGT %u pick=%u top=%u %.6f second=%u %.6f gap=%.6f\n",
                   i, id, i1, (double)b1, i2, (double)b2, (double)(b1 - b2));
        }
        if (id == ND_EOS_ID || id == ND_IM_END_ID)
            break;
        nd_sample_accept(&smp, id);
        nd_tok_decode_ex(&m->tok, &id, 1, piece, sizeof(piece), 0);
        fputs(piece, stdout);
        fflush(stdout);
        if (w + strlen(piece) < sizeof(out) - 1) {
            strcpy(out + w, piece);
            w += strlen(piece);
        }
        produced++;
        lg = nd_model_step_hidden(m, id);
    }
    out[w] = '\0';
    double dec = now_s() - t0;
    printf("\nCONF %.4f\n", nd_model_confidence(m));
    printf("EVT done tokens=%u ms=%.0f tps=%.1f\n", produced, dec * 1000,
           produced ? produced / dec : 0.0);
    printf("RAW %s\n", out);
}

/* The same probe `!libm` prints on the board, so the two lists can be compared
 * line by line: `needle_host <model.cact> --libm`. */
static void print_fingerprints(const nd_model *m)
{
    static const uint32_t POS[] = { 1u, 20u, 105u, 130u };
    uint32_t fp[ND_FP_COUNT];
    uint32_t rp[1 + 2 * (sizeof(POS) / sizeof(POS[0]))];
    int      i;
    size_t   k;

    nd_libm_fingerprint(fp, 1.0e-20f);
    printf("EVT libm side=pc\n");
    for (i = 0; i < ND_FP_COUNT; i++)
        printf("EVT libm %-26s 0x%08x\n", nd_libm_fp_names[i], (unsigned)fp[i]);

    nd_rope_fingerprint(m, POS,
                        (uint32_t)(sizeof(POS) / sizeof(POS[0])), rp);
    printf("EVT rope theta=%g head_dim=%u half=%u\n",
           (double)m->c.h.rope_theta, (unsigned)m->c.h.head_dim,
           (unsigned)(m->c.h.head_dim / 2));
    printf("EVT rope inv_table_xor             0x%08x\n", (unsigned)rp[0]);
    for (k = 0; k < sizeof(POS) / sizeof(POS[0]); k++)
        printf("EVT rope cos@pos=%-4u 0x%08x   sin@pos=%-4u 0x%08x\n",
               (unsigned)POS[k], (unsigned)rp[1 + 2 * k],
               (unsigned)POS[k], (unsigned)rp[2 + 2 * k]);
}

int main(int argc, char **argv)
{
    int         libm_mode = 0, state_mode = 0;
    const char *query = SELFTEST_QUERY;

    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.cact> [request]   |   %s <model.cact> "
                        "--libm   |   %s <model.cact> --state [request]\n",
                argv[0], argv[0], argv[0]);
        return 2;
    }
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--libm") == 0)
            libm_mode = 1;
        else if (strcmp(argv[i], "--state") == 0)
            state_mode = 1;
        else if (strcmp(argv[i], "--sink") == 0 && i + 1 < argc)
            nd_sinkhorn_rounds = atoi(argv[++i]);   /* 20 = what the model uses */
        else
            query = argv[i];
    }

    size_t    size = 0;
    uint8_t  *blob = slurp(argv[1], &size);
    if (!blob)
        return 1;

    static nd_model m;
    if (nd_model_open(&m, blob, size) != 0) {
        fprintf(stderr, "nd_model_open failed\n");
        return 1;
    }
    printf("EVT ready layers=%u d_model=%u heads=%u/%u window=%u vocab=%u lanes=%u\n",
           m.n_layers, m.d_model, m.n_heads, m.n_kv_heads, m.window, m.vocab, m.lanes);

    if (libm_mode) {
        print_fingerprints(&m);
        nd_model_close(&m);
        free(blob);
        return 0;
    }

    /* NEEDLE_CQ=lut puts the 2-bit matvecs back on the float pair table and
     * NEEDLE_W8=off leaves the 4-bit mHC tensors on their table path. Both are
     * how those kernels get compared against each other on the real model,
     * rather than on synthetic groups. */
    {
        const char *cq = getenv("NEEDLE_CQ");
        const char *w8 = getenv("NEEDLE_W8");
        if (cq && strcmp(cq, "lut") == 0)
            nd_cq_int_mode = ND_CQ_INT_OFF;
        if (w8 && strcmp(w8, "off") == 0)
            nd_cq_w8_mode = 0;
        printf("EVT cq=%s w8=%d/%d int_pad=%u norms_plain=%d\n",
               (nd_cq_int_mode == ND_CQ_INT_OFF) ? "lut" : "int",
               nd_cq_w8_mode, m.w8_pad != 0, (unsigned)m.cq_pad, m.norms_plain);
    }

    static nd_grammar g;
    const char       *gerr = NULL;
    if (nd_grammar_compile(&g, TOOLS_JSON, strlen(TOOLS_JSON), &gerr) != 0) {
        fprintf(stderr, "grammar: %s\n", gerr ? gerr : "?");
        return 1;
    }

    /* prime the prefix exactly like the firmware does */
    static uint32_t ids[512];
    static char     pre[2048];
    snprintf(pre, sizeof(pre), "<|im_start|>user\n<tools>%s</tools>", TOOLS_JSON);
    nd_model_reset(&m);
    ids[0] = ND_BOS_ID;
    int n = nd_tok_encode(&m.tok, pre, strlen(pre), ids + 1,
                          sizeof(ids) / sizeof(ids[0]) - 1);
    n += 1;
    double t0 = now_s();
    for (int i = 0; i < n; i++)
        nd_model_step_hidden(&m, ids[i]);
    nd_model_snapshot(&m);
    printf("EVT prefix tokens=%d ms=%.0f sink=%u\n", n, (now_s() - t0) * 1000, m.n_sink);

    /* --state proves the exportable prefix state: write it out, wipe the model
     * back to a cold reset, load it back, and answer the request from that. If
     * the answer is identical to the primed path, the blob is a complete
     * description of the state - which is what the firmware relies on when it
     * skips priming after reading /sd/… . */
    if (state_mode) {
        size_t   need = sizeof(nd_model_state) + nd_model_state_size(&m);
        uint8_t *st = (uint8_t *)malloc(need);
        long     got = -1;

        if (!st) {
            printf("ERR state_no_memory %zu\n", need);
            return 1;
        }
        got = nd_model_state_save(&m, st, need);
        if (got > 0) {
            int rc;

            nd_model_reset(&m);
            rc = nd_model_state_load(&m, st, (size_t)got);
            if (rc == 0)
                nd_model_snapshot(&m);
            printf("EVT state bytes=%ld key=%08x pos=%u sink=%u load=%d\n",
                   got, (unsigned)nd_model_state_key(&m), (unsigned)m.pos,
                   (unsigned)m.n_sink, rc);
        } else {
            printf("ERR state_save %ld\n", got);
        }
        free(st);
    }

    printf("---- request: %s ----\n", query);
    run(&m, &g, query, 1);

    nd_model_close(&m);
    free(blob);
    return 0;
}
