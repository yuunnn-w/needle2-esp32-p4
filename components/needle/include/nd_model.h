/* nd_model.h - Simple Attention Network forward pass, one token at a time.
 *
 * Architecture (needle/model/architecture.py), per layer, over 4 hyper-
 * connection lanes:
 *
 *   nx        = rms_unit(flatten(lanes))                 (4*d_model)
 *   h_pre     = sigmoid(a_pre * nx@phi_pre + b_pre + pre_off)
 *   u         = sum_j h_pre[j] * lane[j]
 *   y         = block(u) - u
 *   h_post    = 2*sigmoid(a_post * nx@phi_post + b_post + post_off)
 *   h_res     = sinkhorn(a_res * (nx@phi_res) + b_res)
 *   lane'[j]  = sum_k h_res[j][k]*lane[k] + h_post[j]*y
 *
 * and block() is engram-inject -> ZCRMSNorm -> gated GQA attention ->
 * ZCRMSNorm -> gated residual -> ZCRMSNorm -> Hadamard MLP -> residual.
 *
 * The KV cache is a per-layer ring buffer of the last kv_window positions,
 * stored int8 with a per-vector scale. At kv_bits=8 the model was not
 * post-trained against a codebook (configure_deploy zeroes KV_BITS), so plain
 * symmetric int8 is faithful and costs 3.5 MB instead of 14 MB of float.
 */
#ifndef ND_MODEL_H
#define ND_MODEL_H

#include <stddef.h>
#include <stdint.h>

#include "nd_cact.h"
#include "nd_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Route large buffers to PSRAM on the ESP32; plain malloc elsewhere.
 * ND_ALLOC/ND_FREE are defined by the ESP-IDF component build. */
#ifdef ESP_PLATFORM
/* The weights are mmap'd from flash, but activations, the KV cache and the
 * confidence pool must live in PSRAM - internal SRAM is only ~380 KB. */
#include "esp_heap_caps.h"
#ifndef ND_ALLOC
#define ND_ALLOC(n) heap_caps_malloc((n), MALLOC_CAP_SPIRAM)
#endif
#ifndef ND_FREE
#define ND_FREE(p) heap_caps_free(p)
#endif
/* Small per-token scratch is touched on every weight; keeping it in internal
 * SRAM instead of PSRAM matters far more than its size does. */
#ifndef ND_ALLOC_FAST
#define ND_ALLOC_FAST(n) heap_caps_malloc((n), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
#endif
/* PIE's 128-bit loads fault-free-but-wrong on addresses that are not 16-byte
 * aligned, so anything a vector load walks through comes from one of these. */
#ifndef ND_ALLOC_A16
#define ND_ALLOC_A16(n) heap_caps_aligned_alloc(16, (n), MALLOC_CAP_SPIRAM)
#endif
#ifndef ND_ALLOC_FAST_A16
#define ND_ALLOC_FAST_A16(n) heap_caps_aligned_alloc(16, (n), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
#endif
#else
#include <stdlib.h>
#ifndef ND_ALLOC
#define ND_ALLOC(n) malloc(n)
#endif
#ifndef ND_FREE
#define ND_FREE(p) free(p)
#endif
#ifndef ND_ALLOC_FAST
#define ND_ALLOC_FAST(n) malloc(n)
#endif
#ifndef ND_ALLOC_A16
#define ND_ALLOC_A16(n) malloc(n)
#endif
#ifndef ND_ALLOC_FAST_A16
#define ND_ALLOC_FAST_A16(n) malloc(n)
#endif
#endif

#define ND_MAX_LANES 8
#define ND_MAX_SITES 4

typedef struct {
    nd_tensor norm_in, q_proj, k_proj, v_proj, q_norm, k_norm;
    nd_tensor gate_proj, out_proj, post_norm, attn_gate, pre_hada;
    nd_tensor d1, d2, d3;
} nd_layer;

typedef struct {
    nd_tensor tables, key_proj, value_proj, taps;
} nd_engram;

typedef struct {
    nd_cact       c;
    nd_tokenizer  tok;
    int           tok_ready;

    uint32_t      d_model, n_layers, n_heads, n_kv_heads, head_dim;
    uint32_t      attn_dim, kv_dim, lanes, vocab, window;

    nd_layer     *layer;
    nd_tensor     mhc_a_pre, mhc_a_post, mhc_a_res;
    nd_tensor     mhc_b_pre, mhc_b_post, mhc_b_res;
    nd_tensor     mhc_phi_pre, mhc_phi_post, mhc_phi_res;
    nd_engram     engram[ND_MAX_SITES];
    uint32_t      n_sites;
    nd_tensor     embedding, final_norm;

    /* Confidence head (optional; present in needle2.cact). Pooling is a
     * softmax over every hidden cell of every token, which materialised
     * naively would be ~12 MB. It is accumulated online instead - running max
     * and running weighted sum per probe - so it costs P*d_model floats. */
    int           has_conf;
    nd_tensor     conf_probes, conf_proj, conf_bias;
    uint32_t      n_probes;
    float        *probes_f;     /* [n_probes][d_model], fp16 expanded once */
    float        *pool_acc;     /* [n_probes][d_model] */
    float        *pool_max;     /* [n_probes] */
    float        *pool_sum;     /* [n_probes] */

    /* ---- session state ---- */
    uint32_t      pos;          /* absolute position of the next token */
    uint32_t      n_sink;       /* leading positions pinned in the KV cache */
    int8_t       *k_cache;      /* [layer][window][kv_dim] */
    /* Same bytes, different order: [layer][kv_head][16-lane group][window][16].
     * The attention output accumulation walks 16 output lanes over every
     * position, so a group's positions have to be contiguous for that walk to
     * read each byte once (see port/esp32p4/pie_attn.S). */
    int8_t       *v_cache;
    float        *k_scale;      /* [layer][window][n_kv_heads] */
    float        *v_scale;
    float        *score;        /* [head][window] attention scores, then weights */
    int8_t       *wq8;          /* [head][window] those weights, x127/head max */

    /* Snapshot of session state after a fixed prompt prefix, so the prefix is
     * prefilled once and every later request resumes from it. The prefix's KV
     * lives in the pinned sink slots, which the ring never overwrites, so only
     * the non-KV state has to be copied. */
    int           has_snap;
    uint32_t      snap_pos, snap_eg_pos;
    uint32_t      snap_hist[8];
    float        *snap_eg_hist;
    float        *snap_pool_acc, *snap_pool_max, *snap_pool_sum;

    uint32_t      hist[8];      /* recent token ids, for engram n-grams */
    float        *eg_hist;      /* [site][ND_EG_HIST][d_model] raw engram v */
    uint32_t      eg_pos;

    /* ---- scratch ---- */
    float        *lane;         /* [lanes][d_model] */
    float        *lane_next;
    float        *nx;           /* [lanes*d_model] */
    float        *xh;           /* gemv activation scratch, max in_pad */
    float        *lut;          /* 2-bit pair table over xh */
    /* Code-mask path state (see nd_quant.h): quantised activation laid out by
     * code bit plane, plus three floats per quantisation group. Sized for the
     * largest 2-bit tensor this model can hand to a matvec. */
    uint8_t      *xq;
    float        *icoef;
    uint32_t      cq_pad, cq_group;   /* what xq was sized for; 0 disables it */

    /* The mHC phi tensors, decoded to int8 once (nd_cq_w8_*). Null when the
     * model decided to keep them on the table path. */
    int8_t       *w8[3];              /* [phi_pre, phi_post, phi_res] */
    int8_t       *xq8;
    float        *w8coef;
    uint32_t      w8_pad, w8_group;   /* what xq8 was sized for; 0 disables it */
    int           norms_plain;        /* every CQ group norm is positive normal fp16 */
    float        *lut4;         /* 2-bit quad table, one group live */
    float        *gacc;         /* per-row accumulator for lut4 */
    float        *u, *ublk;     /* lane mix, and its pre-block copy */
    float        *n1, *n2;      /* block-local norm / sub-block output */
    float        *y, *tmp, *tmp2;
    float        *q, *kbuf, *vbuf, *gate, *attn, *aout;
    int16_t      *q16;          /* int16 copy of q for the PIE score path */
    float        *rope_inv;     /* [head_dim/2] inverse frequencies */
    float        *rope_cos;     /* [head_dim/2] for the current position */
    float        *rope_sin;
    float        *eg_k, *eg_v;  /* [site][d_model] for the current token */
    float        *logits;       /* [vocab] */
    float        *row;          /* dequant scratch for engram table rows */
    /* Sampling scratch: the token ids the grammar currently allows, and their
     * scores, ND_SAMPLE_MAX_CAND entries each. Per model rather than per
     * process - two sessions over one set of weights sample at the same time,
     * and a candidate list they both write into mixes their answers. */
    uint32_t     *s_cand;
    float        *s_score;
} nd_model;

/* Open a model over a `.cact` blob used in place (may be mmap'd flash).
 * Returns 0 on success. */
int  nd_model_open(nd_model *m, const void *blob, size_t size);
void nd_model_close(nd_model *m);

/* Clear the KV cache and conversation position. */
void nd_model_reset(nd_model *m);

/* Pin the first `n` positions in the KV cache so the sliding window can never
 * evict them. Needle renders the tool schemas at the head of the prompt and
 * relies on them staying visible for the whole turn; without pinning, a long
 * prompt plus a long generation scrolls the <tools> block out and the model
 * starts inventing tool names. Call after prefilling the pinned prefix.
 * `n` is clamped to leave at least half the window for recent context. */
void nd_model_set_sink(nd_model *m, uint32_t n);

/* Freeze the current position as a reusable prefix: pins it as the KV sink and
 * snapshots the engram/confidence state. Returns 0 on success. */
int  nd_model_snapshot(nd_model *m);

/* Resume from the snapshot, discarding everything decoded since. */
void nd_model_rewind(nd_model *m);

/* Put only the confidence pool back to the snapshot, and leave the KV cache, the
 * engram history and the position where they are. A caller that keeps answering
 * a conversation it has already started wants a fresh pool for the new answer,
 * and does not want to decode the tokens it already has. */
void nd_model_rewind_conf(nd_model *m);

/* ---- primed-prefix state, exportable ------------------------------------
 *
 * Priming a fixed prefix (the tool schema) costs minutes of decoding, and what
 * it produces depends only on the weights and on that prefix. These turn the
 * resulting session state into an opaque byte blob and back, so a board can skip
 * the priming on the next boot and resume from the same bits.
 *
 *   nd_model_state_size  bytes of payload a save() writes
 *   nd_model_state_key   identity of (model geometry + primed length)
 *   nd_model_state_save  header + payload into dst, returns total bytes or -1
 *   nd_model_state_load  installs such a blob; 0, or -1 if it is foreign,
 *                        truncated, corrupt, or for a different geometry
 *
 * The payload is session state and nothing else - the KV cache and its
 * per-vector scales, the engram history, the recent token ids, the confidence
 * pool, and the position/sink counters. Scratch buffers and anything derived from
 * the weights are not part of it. The key covers geometry and primed length but
 * not the weights or the prefix text, so a caller storing blobs must mix its own
 * identity (model CRC, tool schema hash) into the name it saves under. */

#define ND_STATE_MAGIC   0x5350444Eu   /* "NDPS" */
#define ND_STATE_VERSION 1u

typedef struct {
    uint32_t magic, version, key;
    uint32_t pos, n_sink, eg_pos;
    uint32_t n_layers, window, kv_dim, n_kv_heads, d_model, n_sites, n_probes;
    uint32_t hist[8];
    uint32_t payload;                  /* bytes following this header */
    uint32_t sum;                      /* 32-bit word sum over the payload */
} nd_model_state;

size_t   nd_model_state_size(const nd_model *m);
uint32_t nd_model_state_key(const nd_model *m);
long     nd_model_state_save(const nd_model *m, uint8_t *dst, size_t cap);
int      nd_model_state_load(nd_model *m, const uint8_t *src, size_t len);

/* Feed one token at the current position and return logits[vocab].
 * The pointer stays valid until the next call. */
const float *nd_model_step(nd_model *m, uint32_t token);

/* Same, but stops before the vocabulary projection and returns the final
 * normalised hidden state. Prefill never looks at logits, and constrained
 * decoding only needs a handful of rows, so computing all 8192 is waste. */
const float *nd_model_step_hidden(nd_model *m, uint32_t token);

/* Full logits from a hidden state returned by nd_model_step_hidden. */
const float *nd_model_logits_all(nd_model *m, const float *hidden);

/* Logits for `n` specific tokens only, written to `out`. */
void nd_model_logits_subset(nd_model *m, const float *hidden,
                            const uint32_t *ids, uint32_t n, float *out);

/* Per-phase microsecond counters, filled when ND_PROFILE is compiled in.
 * Indices: 0 attn projections (2-bit LUT), 1 attention itself, 2 Hadamard MLP,
 * 3 mHC phi (4-bit), 4 engram, 5 logits (4-bit), 6 prepare+LUT build,
 * 7 confidence pool, 8 embedding+rope+lane seeding, 9 mHC lane mixing,
 * 10 norms, rope application and KV quantisation around attention,
 * 11 mHC gating (sigmoid gates + sinkhorn).
 * The last four are sub-phases of two of the above: 12/13 sit inside 2,
 * 14/15 inside 10. A sub-phase is priced to find out where its parent's time
 * actually goes, so the counters overlap and do not sum to 100%. */
enum { ND_P_PROJ, ND_P_ATTN, ND_P_MLP, ND_P_PHI, ND_P_ENGRAM,
       ND_P_LOGITS, ND_P_PREP, ND_P_CONF, ND_P_EMBED, ND_P_MIX,
       ND_P_NORM, ND_P_GATE,
       ND_P_SILU, ND_P_FWHT, ND_P_AGATE, ND_P_KVQ,
       ND_P_PHIPREP, ND_P_PHIG, ND_P_PHIQ,
       ND_P_COUNT };
extern uint64_t nd_prof[ND_P_COUNT];

/* Measurement only, and not part of the forward pass: run one elementwise
 * stage of a token on the model's own scratch buffers `passes` times, so a
 * stage can be held against the same stage as it runs inside a token. Returns
 * the microseconds taken. See `!stages` in the firmware console. */
enum { ND_ST_RMS2048, ND_ST_ZCRMS, ND_ST_ZCRMS_HEADS, ND_ST_ROPE,
       ND_ST_MIX0, ND_ST_MIX1, ND_ST_SINK, ND_ST_DOT,
       ND_ST_COUNT };
uint64_t nd_model_stage_bench(nd_model *m, int stage, uint32_t passes);

/* Measurement only: what this build's C library returns for the handful of
 * expressions the engine borrows from it - the rotary table (square roots at
 * open, double cos/sin rounded to float once a token), the sqrtf every norm
 * takes, and the logf the Sinkhorn can be built to use. The names are exported
 * with the values so `!libm` on the board and `needle_host --libm` on a PC print
 * the same list in the same order and the two can be compared bit for bit. */
#define ND_FP_COUNT 22
#define ND_ROPE_MAX 64
extern const char *const nd_libm_fp_names[ND_FP_COUNT];
void nd_libm_fingerprint(uint32_t out[ND_FP_COUNT], float seed);
/* nd_rope_fingerprint writes 1 + 2 * npos checksums into `out`: the table the
 * model built at open, then cos/sin over that table at each position asked for.
 * See its comment in nd_model.c. */
void nd_rope_fingerprint(const nd_model *m, const uint32_t *pos,
                        uint32_t npos, uint32_t out[]);

/* Sinkhorn rounds used when normalising the mHC gates. 20 is what the reference
 * model runs; changing it changes the model, not just its accuracy - see the
 * comment where it is defined and the measurement in docs/accuracy.md. */
extern int nd_sinkhorn_rounds;

/* Calibrated confidence over everything fed so far, in [0,1].
 * Returns -1 if the blob carries no confidence head. */
float nd_model_confidence(nd_model *m);

#ifdef __cplusplus
}
#endif
#endif /* ND_MODEL_H */
