/* SPDX-License-Identifier: GPL-3.0-only */
/* needle2 on the Waveshare ESP32-P4-Module-DEV-KIT.

 * Flow: read the .cact out of the `model` flash partition into PSRAM, run the
 * model there, and keep the TF card as the offline copy of the weights.
 *
 * Console commands (type a line, press enter):
 *   <text>             run one request against the declared tools
 *   !bench [n]         decode benchmark with a cold KV cache
 *   !two [n]           two whole tokens at once, one per core, on a second model
 *                      instance over the same weights: aggregate tokens/second and
 *                      what a second session costs in PSRAM
 *   !sessions 1|2      how many model instances are in service: 1 gives every
 *                      request both cores, 2 lets two clients be served at the
 *                      same time (one core each). The HTTP server answers on both
 *                      ports either way.
 *   !cores 1|2         single-core or the two-core row split
 *   !sink [n]          how many Sinkhorn rounds the mHC gates run. 20 is what the
 *                      reference model runs; changing it changes the model, and it
 *                      is here so the cost of those rounds can be measured. 
 *   !convcheck         answer the same two-turn conversation two ways on the two
 *                      lanes - one continued from remembered tokens, one with
 *                      those same tokens decoded again - and compare them.
 *   !free              heap report
 *   !think 0|1         turn the <think> block on/off
 *   !micro             synthetic GEMV/attention probes on the model's own shapes
 *   !dma               what the copy engines can do: PSRAM->internal RAM alone,
 *                      next to two busy cores, and reading the staged copy back
 *   !net               HTTP server and Wi-Fi status
 *   !wifi <ssid> [pw]  set Wi-Fi credentials (kept in NVS) and reconnect
 *   !sd info           card identity and which access path is live
 *   !sd format         make the card FAT32-mountable (erases the card)
 *   !sd file write     save the model as /sd/needle2.cact and verify it
 *   !sd file load      read that file into a second PSRAM buffer and time it
 *   !sd write          raw-sector variant of the two above (no filesystem)
 *   !sd load
 *   !model card        run from the card file instead of the flash partition
 *   !model flash       back to the flash partition
 *
 * The engine under components/needle is derived from
 * https://github.com/andrisgauracs/needle-2-esp32 and is no longer that project
 * unchanged: the ESP32-P4 PIE kernels, the two-core row split, the int8 path for
 * the 4-bit mHC tensors, the bounded KV window, the phase profiler and the probes
 * behind !micro/!fwht/!quant/!log/!arith/!stages/!dma are this project's. See ../NOTICE.
 */
#include <inttypes.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "driver/sdmmc_host.h"
#include "esp_async_memcpy.h"
#include "esp_app_desc.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "sdkconfig.h"
#include "esp_partition.h"
#include "esp_psram.h"
#include "esp_rom_crc.h"
#include "esp_rom_sys.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "sd_pwr_ctrl_by_on_chip_ldo.h"
#include "sdmmc_cmd.h"
#include "soc/soc_caps.h"

#include "nd_grammar.h"
#include "nd_model.h"
#include "nd_quant.h"
#include "nd_sample.h"
#include "nd_tokenizer.h"
#include "tools_schema.h"

#include "net_iface.h"

#define MODEL_LABEL   "model"
#define SD_BASE       "/sd"
#define SD_MODEL_FILE SD_BASE "/needle2.cact"
#define SD_LDO_CHANNEL 4
#define SD_RAW_SECTOR 0x100000u      /* 128 MB into the card: clear of MBR/GPT */
#define RAW_MAGIC     0x324C444Eu    /* 'NDL2' */
#define READ_CHUNK    (64 * 1024)
#define MAX_NEW       96
#define ND_LINE_MAX   256
#define WORKER_STACK  4096

static nd_model     s_model;
static nd_grammar   s_grammar;
static uint8_t     *s_blob;                  /* the model, resident in PSRAM */
static size_t       s_blob_size;
static int          s_show_think = 1;

static bool         sd_fat_open(bool allow_format);
static int          prime_prefix(void);
static void         heap_report(const char *stage);

/* ------------------------------------------------- GEMV row helpers, one per core
 * Every matvec in the engine is independent across output rows, so the row range
 * is halved and the other core runs the other half. The engine exposes this as
 * the nd_parallel_rows hook; installing a splitter is the whole dual-core story.
 *
 * A splitter always hands its half to the helper on the *other* core from the
 * caller's, which is what lets either session of the pool below use both cores
 * when it is the only request in flight. The core-1 helper exists from boot; the
 * core-0 one is started with the second session, because it has no other use and
 * leaving it out keeps a one-session board exactly the machine it was before. */

typedef struct {
    SemaphoreHandle_t go, done;
    nd_row_fn         fn;
    void             *ctx;
    uint32_t          r0, r1;
    TaskHandle_t      task;
} nd_helper;

static nd_helper s_h[2];                     /* s_h[c] runs on core c */
static int       s_dual = 1;

static void helper_task(void *arg)
{
    const int c = (int)(size_t)arg;

    for (;;) {
        xSemaphoreTake(s_h[c].go, portMAX_DELAY);
        s_h[c].fn(s_h[c].ctx, s_h[c].r0, s_h[c].r1);
        xSemaphoreGive(s_h[c].done);
    }
}

/* Hand the second half of the rows to one helper and wait for it. */
static void rows_split(nd_row_fn fn, void *ctx, uint32_t nrows, int helper)
{
    uint32_t half = nrows / 2;

    /* Below this the handshake costs more than the work it saves. */
    if (half < 2 || helper < 0 || helper > 1 || !s_h[helper].go) {
        fn(ctx, 0, nrows);
        return;
    }
    s_h[helper].fn  = fn;
    s_h[helper].ctx = ctx;
    s_h[helper].r0  = half;
    s_h[helper].r1  = nrows;
    xSemaphoreGive(s_h[helper].go);
    fn(ctx, 0, half);
    xSemaphoreTake(s_h[helper].done, portMAX_DELAY);
}

/* One installed splitter per core a request can be running on: a request on
 * core 0 hands the second half to the core-1 helper, a request on core 1 to the
 * core-0 helper. Which one to install is known once per request, from the
 * session it belongs to, rather than by asking the kernel at every matvec -
 * about 400 questions a token. Measured against asking, that turned out to be
 * nothing this benchmark can see (1184-1189 ms per 12 tokens either way); it is
 * written this way because the answer is fixed per request, not because the
 * lookup was slow. The two HTTP lanes are pinned, so for them the answer cannot
 * be wrong; a request from the console, which is not pinned, could in principle
 * be moved to the other core mid-run and then split against a helper on its own
 * core. That is slower, never incorrect - and it is why the console is a
 * measurement tool and not the serving path. */
static void rows_dual_core(nd_row_fn fn, void *ctx, uint32_t nrows)
{
    rows_split(fn, ctx, nrows, 1);
}

static void rows_dual_core1(nd_row_fn fn, void *ctx, uint32_t nrows)
{
    rows_split(fn, ctx, nrows, 0);
}

static void rows_one_core(nd_row_fn fn, void *ctx, uint32_t nrows)
{
    fn(ctx, 0, nrows);
}

/* The helper on core 1 may sit above everything: nothing else is scheduled
 * there. The helper on core 1's counterpart must not, because core 0 carries the
 * SDIO task that talks to the module's ESP32-C6 (ESP-Hosted runs it at
 * EH_HOST_DEFLT_TASK_PRIORITY, 22) - a compute helper above it starves the radio
 * path and TCP connections stall mid-request. That was measured, not assumed:
 * with the core-0 helper at configMAX_PRIORITIES-2, a request on the second port
 * timed out at the client after 90 s while the board itself stayed up. */
#define ND_HELPER_PRIO_CLEAN (configMAX_PRIORITIES - 2)
#ifdef CONFIG_ESP_HOSTED_HOST_DEFLT_TASK_PRIORITY
#define ND_HELPER_PRIO_NET   (CONFIG_ESP_HOSTED_HOST_DEFLT_TASK_PRIORITY - 1)
#else
#define ND_HELPER_PRIO_NET   21
#endif

static bool helper_start(int core)
{
    char name[8];
    const UBaseType_t prio = core ? ND_HELPER_PRIO_CLEAN : ND_HELPER_PRIO_NET;

    s_h[core].go   = xSemaphoreCreateBinary();
    s_h[core].done = xSemaphoreCreateBinary();
    snprintf(name, sizeof(name), "nd_h%d", core);
    if (!s_h[core].go || !s_h[core].done ||
        xTaskCreatePinnedToCore(helper_task, name, WORKER_STACK, (void *)(size_t)core,
                               prio, &s_h[core].task,
                               core) != pdPASS) {
        /* A helper that does not exist must not be handed work: the splitter
         * checks the semaphore before it uses one. */
        if (s_h[core].go) vSemaphoreDelete(s_h[core].go);
        if (s_h[core].done) vSemaphoreDelete(s_h[core].done);
        s_h[core].go = NULL;
        s_h[core].done = NULL;
        s_h[core].task = NULL;
        return false;
    }
    return true;
}

static void helper_stop(int core)
{
    if (!s_h[core].task)
        return;
    vTaskDelete(s_h[core].task);          /* only ever called while it is idle */
    s_h[core].task = NULL;
    if (s_h[core].go) vSemaphoreDelete(s_h[core].go);
    if (s_h[core].done) vSemaphoreDelete(s_h[core].done);
    s_h[core].go = NULL;
    s_h[core].done = NULL;
}

static void worker_start(void)
{
    /* Only the core-1 helper is created up front: that is what a request running
     * on core 0 needs, and it is the whole machine for a board with one session.
     * The core-0 helper belongs to the second session and is started with it.
     * Whether a helper exists before or after the model is allocated was measured
     * both ways and makes no difference this benchmark can see; creating it later
     * just keeps the single-session configuration exactly as it was. */
    s_dual = helper_start(1);
    nd_parallel_rows = s_dual ? rows_dual_core : rows_one_core;
    printf("EVT cores=%d (row-split %s)\n", s_dual ? 2 : 1,
           s_dual ? "installed" : "off");
    fflush(stdout);
}

/* ---------------------------------------------------------------- sessions
 *
 * A benchmark wants one request at a time on the whole machine. A server wants
 * two clients answered at once. Same engine; what changes is how many model
 * instances are resident and which core a request runs on.
 *
 * Session 0 is the model every probe and benchmark uses. Session 1 is a second
 * nd_model opened over the same weights already in PSRAM: the weights are
 * read-only and shared, so the cost is only what a session keeps for itself -
 * KV cache, engram history, scratch - which measured 5.4 MB of PSRAM and 124 KB
 * of internal RAM. Two is the ceiling, measured: the third instance does not
 * fit. See docs/benchmarks.md.
 *
 * The primed tool prefix is copied, not re-derived: nd_model_state_save hands
 * over the 3.8 MB of prefix state and nd_model_state_load installs it, so a new
 * session starts from the same bits in tens of milliseconds instead of the 9.7 s
 * the prefix costs to decode. The key and checksum in that header are what make
 * a silent mismatch impossible - a blob from a different geometry or a different
 * primed length is refused, not trusted.
 *
 * Two sessions in service is not two sessions busy. The row split is chosen per
 * request by how many requests are actually in flight: one request halves its
 * rows across both cores (98 ms/token), two requests each run whole on the core
 * their session pins to (138-169 ms/token, 11.8-12.2 tok/s between them). A
 * token's rows are all of the weights, so two cores computing one token and two
 * cores computing one token each are the same work; the split is the better use
 * of them only while nothing else is running. */

#define MAX_SESSIONS 2
#define SESS_IDS_MAX 512
/* The chat text of one turn: the turn's own words plus the block markers around
 * it. The HTTP layer accepts a message up to NET_TEXT_MAX, so this is sized to
 * hold one of those with the markers, and `turn_text` refuses anything that does
 * not fit instead of answering a prompt whose tail was cut off. */
#define SESS_SUF_MAX 2048
#define SESS_TEXT_MAX (SESS_SUF_MAX - 80)
/* A lane that is answering a conversation holds the ids of every turn it has
 * fed, so that the next turn does not pay for the ones before it. The model's
 * own context window is 256 positions, and the primed tool prefix takes 105 of
 * them, so 1024 ids is far past what a conversation here can use. */
#define CONV_MAX     1024
#define PREFIX_MAX   512
/* One answer's text, kept so that a client sending that answer back as the
 * assistant turn of the next request can be matched to the tokens that produced
 * it. Same size the HTTP layer hands the engine for a reply. */
#define SESS_ANS_MAX 2048

typedef struct {
    nd_model         *m;                  /* what this session answers with */
    SemaphoreHandle_t lock;               /* one request at a time in one session */
    uint32_t         *cand;               /* the conversation a request asks for */
    uint32_t         *conv;               /* what this session has already fed it */
    uint32_t          n_conv;             /* 0 until a request has run here */
    uint32_t          conv_pos;           /* the model state conv ends at, for the */
    uint32_t          conv_egpos;         /* checks that keep a stale conv from */
    uint32_t          conv_hist[8];       /* being reused as a live sequence */
    int               conv_reason;        /* why the last request did or did not */
    uint32_t          conv_matched;       /* reuse: kept for the serial log and */
    uint32_t          conv_had;           /* for `!conv` */
    char             *ans_text;           /* what the last answer in conv said */
    uint32_t          ans_start, ans_end; /* and the ids of it, in conv[] */
    int               conv_force_cold;    /* decode it again anyway: `!convcheck`
                                           * asks for this to hold the two paths
                                           * against each other */
    char             *suf;                /* per-session prompt buffers: two sessions */
    int               core;               /* the core its lane's task is pinned to */
    int               run_core;           /* the core the request in it is on */
    bool              live;
} nd_session;

static nd_model      s_second;                    /* session 1's instance */
static nd_session    s_sess[MAX_SESSIONS];
static int           s_sessions;                  /* sessions in service */
static atomic_int    s_busy;                      /* bit per session generating */

/* Which splitter the next matvec gets. Decided at the edges of a request, not
 * inside one, and safe either way: rows are independent, a request already
 * running can have its mode changed underneath it, and only one request is ever
 * in a helper's handshake at a time because a second one starts by turning the
 * handshakes off. */
static void split_mode_update(void)
{
    int mask = atomic_load(&s_busy);
    int n = (mask & 1) + ((mask >> 1) & 1);
    int idx;

    if (!s_dual || n > 1) {
        nd_parallel_rows = rows_one_core;
        return;
    }
    idx = (n == 1) ? ((mask & 2) ? 1 : 0) : 0;
    nd_parallel_rows = (s_sess[idx].run_core == 1) ? rows_dual_core1 : rows_dual_core;
}

static bool session_buffers(nd_session *sx)
{
    /* The lock belongs to the slot, not to a session: a request queued on a
     * session that is being closed still has to be able to take it, find the
     * session gone, and answer 503. */
    if (!sx->lock)
        sx->lock = xSemaphoreCreateMutex();
    sx->cand = heap_caps_malloc(sizeof(uint32_t) * CONV_MAX, MALLOC_CAP_SPIRAM);
    sx->conv = heap_caps_malloc(sizeof(uint32_t) * CONV_MAX, MALLOC_CAP_SPIRAM);
    sx->suf  = heap_caps_malloc(SESS_SUF_MAX, MALLOC_CAP_SPIRAM);
    sx->ans_text = heap_caps_malloc(SESS_ANS_MAX, MALLOC_CAP_SPIRAM);
    if (!sx->lock || !sx->cand || !sx->conv || !sx->suf || !sx->ans_text) {
        if (sx->cand)     heap_caps_free(sx->cand);
        if (sx->conv)     heap_caps_free(sx->conv);
        if (sx->suf)      heap_caps_free(sx->suf);
        if (sx->ans_text) heap_caps_free(sx->ans_text);
        sx->cand = NULL;
        sx->conv = NULL;
        sx->suf  = NULL;
        sx->ans_text = NULL;
        return false;
    }
    sx->n_conv = 0;
    sx->ans_start = sx->ans_end = 0;
    return true;
}

static void session_buffers_free(nd_session *sx)
{
    if (sx->cand)     heap_caps_free(sx->cand);
    if (sx->conv)     heap_caps_free(sx->conv);
    if (sx->suf)      heap_caps_free(sx->suf);
    if (sx->ans_text) heap_caps_free(sx->ans_text);
    sx->cand = NULL;
    sx->conv = NULL;
    sx->suf  = NULL;
    sx->ans_text = NULL;
    sx->n_conv = 0;
    sx->ans_start = sx->ans_end = 0;
}

static bool session_open(int idx)
{
    nd_session *sx = &s_sess[idx];

    if (sx->live)
        return true;

    if (idx == 0) {
        sx->m    = &s_model;
        sx->core = 0;
        if (!session_buffers(sx)) {
            printf("ERR session 0 out of memory\n");
            return false;
        }
        sx->live = true;
        s_sessions = 1;
        return true;
    }

    /* Start from the snapshot, not from wherever the last request left the live
     * state, and hold the first session while reading it: a request in flight
     * there is writing the same KV cache this export is copying. */
    if (!s_sess[0].lock)
        return false;
    xSemaphoreTake(s_sess[0].lock, portMAX_DELAY);
    nd_model_rewind(&s_model);
    size_t  cap = sizeof(nd_model_state) + nd_model_state_size(&s_model);
    uint8_t *buf = heap_caps_malloc(cap, MALLOC_CAP_SPIRAM);
    long    got;

    if (!buf) {
        xSemaphoreGive(s_sess[0].lock);
        printf("ERR session 1: no room for a %u byte prefix copy\n", (unsigned)cap);
        return false;
    }
    got = nd_model_state_save(&s_model, buf, cap);
    xSemaphoreGive(s_sess[0].lock);
    if (got < 0) {
        heap_caps_free(buf);
        printf("ERR session 1: prefix export failed\n");
        return false;
    }
    heap_report("before_session_1");
    if (nd_model_open(&s_second, s_blob, s_blob_size) != 0) {
        heap_caps_free(buf);
        nd_model_close(&s_second);        /* whatever a failed open did allocate */
        printf("ERR session 1: could not open a second instance\n");
        return false;
    }
    if (nd_model_state_load(&s_second, buf, (size_t)got) != 0) {
        heap_caps_free(buf);
        nd_model_close(&s_second);
        printf("ERR session 1: prefix import rejected\n");
        return false;
    }
    heap_caps_free(buf);
    if (nd_model_snapshot(&s_second) != 0) {
        nd_model_close(&s_second);
        printf("ERR session 1: could not pin the copied prefix\n");
        return false;
    }
    if (!session_buffers(sx)) {
        nd_model_close(&s_second);
        printf("ERR session 1 out of memory\n");
        return false;
    }
    sx->m    = &s_second;
    sx->core = 1;                     /* not the core the first session is on */
    sx->live = true;
    s_sessions = 2;
    /* A request on the second session runs on core 1, so the half of its row
     * split has to go to the other core. Created here rather than at boot: a
     * task stack taken before the model is opened moves every hot buffer the
     * first model is already using, and that costs measurable time. */
    if (!s_h[0].task && !helper_start(0))
        printf("EVT sessions=2 without a core-0 helper: the second lane runs "
               "whole on one core\n");
    heap_report("with_session_1");
    printf("EVT sessions=2 prefix_copied=%ld bytes positions=%u sink=%u key=%08X\n",
           got, (unsigned)s_second.pos, (unsigned)s_second.n_sink,
           (unsigned)nd_model_state_key(&s_second));
    fflush(stdout);
    return true;
}

static void session_close(int idx)
{
    nd_session *sx = &s_sess[idx];

    if (!sx->live)
        return;
    /* Retire it first, then wait for whatever is already inside: a request that
     * is queued on this lock gets it back with the session gone and answers 503
     * instead of generating on a closed model. */
    sx->live = false;
    s_sessions--;
    xSemaphoreTake(sx->lock, portMAX_DELAY);
    if (idx == 1) {
        nd_model_close(&s_second);
        /* The core-0 helper is only used by a request running on core 1. Retire
         * it when nothing is generating: a caller waiting for a helper that has
         * been deleted would wait forever. */
        if (atomic_load(&s_busy) == 0)
            helper_stop(0);
    }
    sx->m = NULL;
    session_buffers_free(sx);
    xSemaphoreGive(sx->lock);
    split_mode_update();
    heap_report("session_closed");
    printf("EVT sessions=%d\n", s_sessions);
    fflush(stdout);
}

/* A lane is served by its own task on its own core, so a request belongs to the
 * session its port is mapped to, and waits there if that session is busy. Only a
 * lane with no session of its own - a board running one instance - is pointed at
 * whichever one exists. */
static nd_session *session_acquire(int want)
{
    nd_session *sx = NULL;
    int i;

    if (want >= 0 && want < MAX_SESSIONS && s_sess[want].live) {
        sx = &s_sess[want];
    } else {
        for (i = 0; i < MAX_SESSIONS; i++) {
            if (s_sess[i].live) {
                sx = &s_sess[i];
                break;
            }
        }
    }
    if (!sx)
        return NULL;
    if (xSemaphoreTake(sx->lock, pdMS_TO_TICKS(180000)) != pdTRUE)
        return NULL;
    if (!sx->live || !sx->m) {              /* closed while this request was queued */
        xSemaphoreGive(sx->lock);
        return NULL;
    }

    atomic_fetch_or(&s_busy, 1 << (int)(sx - s_sess));
    sx->run_core = xPortGetCoreID();     /* asked once, not at every matvec */
    split_mode_update();
    return sx;
}

static void session_release(nd_session *sx)
{
    atomic_fetch_and(&s_busy, ~(1 << (int)(sx - s_sess)));
    split_mode_update();
    xSemaphoreGive(sx->lock);
}

/* ------------------------------------------------------------------ helpers */

static void heap_report(const char *stage)
{
    printf("MEM %-16s internal=%7u/%7u  psram=%9u/%9u\n", stage,
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
    fflush(stdout);
}

/* Pull one string/number field out of a generated arguments object. The grammar
 * guarantees the field exists and has the declared type, so this is extraction,
 * not validation. */
static bool arg_str(const char *json, const char *key, char *out, size_t cap)
{
    char pat[64];
    const char *p;
    size_t n = 0;

    snprintf(pat, sizeof(pat), "\"%s\":\"", key);
    p = strstr(json, pat);
    if (!p)
        return false;
    p += strlen(pat);
    while (*p && *p != '"' && n + 1 < cap) {
        if (*p == '\\' && p[1])
            p++;
        out[n++] = *p++;
    }
    out[n] = '\0';
    return n > 0;
}

static double arg_num(const char *json, const char *key, double dflt)
{
    char pat[64];
    const char *p;

    snprintf(pat, sizeof(pat), "\"%s\":", key);
    p = strstr(json, pat);
    if (!p)
        return dflt;
    return strtod(p + strlen(pat), NULL);
}

/* -------------------------------------------------------------------- tools */

typedef void (*tool_fn)(const char *args);

static void tool_set_brightness(const char *args)
{
    char room[32] = "";
    double percent;

    if (!arg_str(args, "room", room, sizeof(room))) {
        printf("ACT none\n");
        fflush(stdout);
        return;
    }
    percent = arg_num(args, "percent", -1);
    /* Wire the real actuator here (LED PWM / DSI backlight / relay). The demo
     * prints the call so a run can be scored from the serial log alone. */
    printf("ACT set_brightness room=%s percent=%.0f\n", room, percent);
    fflush(stdout);
}

static const struct {
    const char *name;
    tool_fn     fn;
} TOOL_TABLE[] = {
    { "set_brightness", tool_set_brightness },
};

static void dispatch_call(const char *generated)
{
    const char *call = strstr(generated, "<tool_call>");
    const char *args;
    char        name[ND_GR_STRLEN] = "";
    size_t      i;

    if (!call || !arg_str(call, "name", name, sizeof(name))) {
        printf("ACT none\n");
        fflush(stdout);
        return;
    }
    args = strstr(call, "\"arguments\"");
    for (i = 0; i < sizeof(TOOL_TABLE) / sizeof(TOOL_TABLE[0]); i++) {
        if (!strcmp(TOOL_TABLE[i].name, name)) {
            TOOL_TABLE[i].fn(args ? args : call);
            return;
        }
    }
    printf("ERR no_handler_for %s\n", name);
    fflush(stdout);
}

/* ---------------------------------------------------------------- the model */

static uint32_t model_crc(void)
{
    return (uint32_t)esp_rom_crc32_le(0, s_blob, s_blob_size);
}

/* End of the last tensor record: the real length of a .cact. The flash
 * partition is rounded up, so trimming to this makes the byte count and the
 * CRC match the file on a PC exactly. */
static size_t cact_end(const nd_cact *c)
{
    size_t end = 0;
    for (uint32_t i = 0; i < c->n; i++) {
        nd_tensor t;
        if (nd_cact_tensor(c, i, &t) != 0)
            continue;
        if (t.offset + t.nbytes > end)
            end = (size_t)t.offset + t.nbytes;
    }
    return end;
}

static void trim_model(void)
{
    size_t real = cact_end(&s_model.c);
    if (real && real < s_blob_size) {
        printf("EVT trimmed %zu -> %zu bytes (container end) crc32=0x%08x\n",
               s_blob_size, real, (unsigned)esp_rom_crc32_le(0, s_blob, real));
        s_blob_size = real;
    }
}

static bool load_model_from_partition(void)
{
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40,
                                                          MODEL_LABEL);
    if (!part) {
        printf("ERR no_model_partition\n");
        return false;
    }
    printf("EVT model partition=%s offset=0x%x size=%u\n", part->label,
           (unsigned)part->address, (unsigned)part->size);

    /* 64-byte aligned: the archive aligns its tensor blobs to 64, and PIE loads
     * silently read the wrong bytes if an esp.vld.* address is misaligned. */
    s_blob = heap_caps_aligned_alloc(64, part->size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_blob) {
        printf("ERR no_psram_for_model size=%u\n", (unsigned)part->size);
        return false;
    }
    s_blob_size = part->size;

    int64_t t0 = esp_timer_get_time();
    for (size_t done = 0; done < s_blob_size; done += READ_CHUNK) {
        size_t n = (s_blob_size - done) < READ_CHUNK ? (s_blob_size - done) : READ_CHUNK;
        if (esp_partition_read(part, done, s_blob + done, n) != ESP_OK) {
            printf("ERR partition_read at %zu\n", done);
            return false;
        }
    }
    double secs = (esp_timer_get_time() - t0) / 1e6;
    printf("EVT flash->psram %zu bytes in %.3f s = %.2f MB/s crc32=0x%08x\n",
           s_blob_size, secs, s_blob_size / 1e6 / secs, (unsigned)model_crc());
    fflush(stdout);
    return true;
}

/* Same thing from the card file. Only used by `!model card`. */
static bool load_model_from_card(void)
{
    if (!sd_fat_open(false))
        return false;
    struct stat st;
    if (stat(SD_MODEL_FILE, &st) != 0 || st.st_size <= 0) {
        printf("ERR no %s — put it there with !sd file write\n", SD_MODEL_FILE);
        return false;
    }
    size_t size = (size_t)st.st_size;
    s_blob = heap_caps_aligned_alloc(64, size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_blob) {
        printf("ERR no_psram_for %zu bytes\n", size);
        return false;
    }
    s_blob_size = size;

    FILE *f = fopen(SD_MODEL_FILE, "rb");
    if (!f) {
        printf("ERR open %s\n", SD_MODEL_FILE);
        return false;
    }
    int64_t t0 = esp_timer_get_time();
    size_t done = 0;
    while (done < size) {
        size_t n = fread(s_blob + done, 1, size - done, f);
        if (n == 0)
            break;
        done += n;
    }
    fclose(f);
    double secs = (esp_timer_get_time() - t0) / 1e6;
    if (done != size) {
        printf("ERR short read %zu/%zu\n", done, size);
        return false;
    }
    printf("EVT card->psram %zu bytes in %.3f s = %.2f MB/s crc32=0x%08x\n",
           done, secs, done / 1e6 / secs, (unsigned)model_crc());
    fflush(stdout);
    return true;
}

static bool model_swap(bool from_card)
{
    bool had2 = s_sess[1].live;

    /* Both sessions point at s_blob, so the blob cannot be freed under them. */
    if (had2)
        session_close(1);
    if (s_sess[0].live)
        session_close(0);
    nd_model_close(&s_model);
    if (s_blob) {
        heap_caps_free(s_blob);
        s_blob = NULL;
        s_blob_size = 0;
    }
    heap_report("model_released");

    bool ok = from_card ? load_model_from_card() : load_model_from_partition();
    if (!ok)
        return false;
    if (nd_model_open(&s_model, s_blob, s_blob_size) != 0) {
        printf("ERR model_open after swap\n");
        return false;
    }
    trim_model();
    printf("EVT model source=%s layers=%u d_model=%u\n", from_card ? "TF card" : "flash partition",
           (unsigned)s_model.n_layers, (unsigned)s_model.d_model);
    heap_report("model_opened");
    if (prime_prefix() < 0)
        return false;
    if (!session_open(0))
        return false;
    if (had2)
        session_open(1);
    return true;
}

static void bench_decode(int n)
{
#ifdef ND_PROFILE
    memset(nd_prof, 0, sizeof(nd_prof));
#endif
    int64_t t = esp_timer_get_time();
    for (int i = 0; i < n; i++)
        nd_model_step_hidden(&s_model, (uint32_t)(100 + i));
    double ms = (esp_timer_get_time() - t) / 1000.0;
    printf("EVT bench cores=%d tokens=%d ms=%.0f ms_per_tok=%.0f tps=%.3f caller_core=%d\n",
           s_dual ? 2 : 1, n, ms, ms / n, n / (ms / 1000.0), (int)xPortGetCoreID());
#ifdef ND_PROFILE
    static const char *PN[ND_P_COUNT] = { "proj2bit", "attention", "hadamard",
                                          "mhc_phi4", "engram", "logits4",
                                          "prep+lut", "confpool", "embed",
                                          "mix", "norm", "gate",
                                          "mlp_silu", "mlp_fwht", "attn_gate",
                                          "kvquant", "phi_prep", "phi_gemv",
                                          "phi_quant" };
    for (int p = 0; p <= ND_P_GATE; p++)
        printf("EVT prof %-10s %8.1f ms  %5.1f%%\n", PN[p],
               nd_prof[p] / 1000.0 / n, 100.0 * nd_prof[p] / 1000.0 / ms);
    printf("EVT prof (below: sub-phases, already inside the parent line above)\n");
    for (int p = ND_P_GATE + 1; p < ND_P_COUNT; p++)
        printf("EVT prof %-10s %8.1f ms  %5.1f%%\n", PN[p],
               nd_prof[p] / 1000.0 / n, 100.0 * nd_prof[p] / 1000.0 / ms);
#endif
    fflush(stdout);
}

/* -------------------------------------------------- two streams at once
 *
 * What a server with two clients actually gets. Two model instances over the same
 * weights, each running the whole forward pass on its own core, with the row
 * split off - two half-tokens on two cores is what the split already does for
 * one token, so the interesting question is whether *two whole tokens* on two
 * cores still run at the single-core rate. They read every weight byte twice, so
 * PSRAM traffic doubles and the memory system decides the answer.
 *
 * This is a measurement, not a feature: it says whether "prefill one request
 * while decoding another" is worth building, and what it costs in PSRAM. */
static volatile int      s_two_n;
static SemaphoreHandle_t s_two_start;
static volatile int64_t  s_two_span[2][2];        /* [stream][0..1] = start, end */
static SemaphoreHandle_t s_two_end;

/* Both streams wait on one counting semaphore released twice, so they enter at
 * the same instant without either one spinning in front of the task that has to
 * release it. (A binary semaphore given twice is not the same thing: the second
 * give is dropped, and the stream that was meant to run beside the other one
 * starts whenever something else frees the semaphore - which is exactly how the
 * first version of this probe measured "two streams" as their sum.) */
static void two_task(void *arg)
{
    const int     id = (int)(size_t)arg;          /* 0 or 1, passed as the handle */
    nd_model     *m  = s_sess[id].m;
    int           n  = s_two_n;
    int64_t       t;

    xSemaphoreTake(s_two_start, portMAX_DELAY);
    t = esp_timer_get_time();
    if (n < 0) {
        /* `!two cpu`: arithmetic only, no model, no PSRAM. If these two loops do
         * not overlap on the timeline then the probe - not the engine - is what
         * is serialising them, and nothing below can be trusted. */
        volatile uint32_t acc = 0;
        for (uint32_t i = 0; i < 30000000u; i++)
            acc += i * 2654435761u;
        if (acc == 1u)
            printf("!\n");
    } else {
        for (int i = 0; i < n; i++)
            nd_model_step_hidden(m, (uint32_t)(100 + i));
    }
    s_two_span[id][0] = t;
    s_two_span[id][1] = esp_timer_get_time();
    printf("EVT two stream id=%d core=%d start=%lld end=%lld ms=%.0f\n",
           id, (int)xPortGetCoreID(), (long long)t,
           (long long)s_two_span[id][1],
           (double)(s_two_span[id][1] - t) / 1000.0);
    fflush(stdout);
    xSemaphoreGive(s_two_end);
    vTaskDelete(NULL);
}

static void cmd_two_streams(int n)
{
    TaskHandle_t ta = NULL, tb = NULL;
    int64_t      t, ov;
    double       ms, span0, span1;
    bool         cpu_only = (n < 0);
    bool         made = false;

    if (n == 0 || n > 64)
        n = 12;

    if (cpu_only) {
        printf("EVT two mode=cpu (arithmetic only, no model, no PSRAM)\n");
    } else {
        made = !s_sess[1].live && session_open(1);
        if (!s_sess[1].live) {
            printf("ERR two_streams — no room for a second session\n");
            return;
        }
        printf("EVT two state_bytes=%u\n",
               (unsigned)nd_model_state_size(s_sess[1].m));
        /* One core per stream. The row split would make the two streams wait for
         * each other, which is the opposite of what is being measured. */
        nd_parallel_rows = rows_one_core;
    }

    /* Both sessions are held for the length of the probe: a request from the
     * network landing in the middle of it would move the row split and read the
     * same KV cache these streams are writing. */
    if (!cpu_only) {
        xSemaphoreTake(s_sess[0].lock, portMAX_DELAY);
        xSemaphoreTake(s_sess[1].lock, portMAX_DELAY);
    }

    s_two_n = n;
    s_two_span[0][0] = s_two_span[0][1] = 0;
    s_two_span[1][0] = s_two_span[1][1] = 0;
    if (!s_two_start) {                       /* created once, reused by !two */
        s_two_start = xSemaphoreCreateCounting(2, 0);
        s_two_end   = xSemaphoreCreateCounting(2, 0);
    }
    if (!s_two_start || !s_two_end ||
        xTaskCreatePinnedToCore(two_task, "nd_s0", 8192, (void *)(size_t)0, 5, &ta,
                                0) != pdPASS ||
        xTaskCreatePinnedToCore(two_task, "nd_s1", 8192, (void *)(size_t)1, 5, &tb,
                                1) != pdPASS) {
        printf("ERR two_streams — could not create both tasks\n");
        if (!cpu_only) {
            xSemaphoreGive(s_sess[0].lock);
            xSemaphoreGive(s_sess[1].lock);
            if (made)
                session_close(1);
            nd_parallel_rows = s_dual ? rows_dual_core : rows_one_core;
        }
        return;
    }

    /* Release both streams from a priority above theirs. The console task this
     * runs from is at the IDF default priority, so without this the first give
     * lets stream 0 preempt the caller on its own core and the second give - the
     * one that was supposed to start the other core's stream - happens only when
     * stream 0 finishes. That is how "two streams" gets measured as their sum. */
    UBaseType_t was = uxTaskPriorityGet(NULL);
    vTaskPrioritySet(NULL, 20);
    t = esp_timer_get_time();
    xSemaphoreGive(s_two_start);
    xSemaphoreGive(s_two_start);      /* counting semaphore: both streams released */
    vTaskPrioritySet(NULL, was);
    for (int k = 0; k < 2; k++) {
        if (xSemaphoreTake(s_two_end, pdMS_TO_TICKS(60000)) != pdTRUE) {
            printf("ERR two_streams stream %d did not finish in 60 s\n", k);
            if (!cpu_only) {
                xSemaphoreGive(s_sess[0].lock);
                xSemaphoreGive(s_sess[1].lock);
                if (made)
                    session_close(1);
                nd_parallel_rows = s_dual ? rows_dual_core : rows_one_core;
            }
            fflush(stdout);
            return;
        }
    }
    ms = (esp_timer_get_time() - t) / 1000.0;

    /* Overlap of the two measured intervals: that number, not the wall time, is
     * what "concurrency" means here. */
    span0 = (double)(s_two_span[0][1] - s_two_span[0][0]) / 1000.0;
    span1 = (double)(s_two_span[1][1] - s_two_span[1][0]) / 1000.0;
    ov = (s_two_span[0][1] < s_two_span[1][1] ? s_two_span[0][1] : s_two_span[1][1]) -
         (s_two_span[0][0] > s_two_span[1][0] ? s_two_span[0][0] : s_two_span[1][0]);
    printf("EVT two wall=%.0f ms stream0=%.0f ms stream1=%.0f overlap=%.0f ms (%.0f%% of "
           "the shorter stream)\n", ms, span0, span1, (double)ov / 1000.0,
           (ov > 0 ? 100.0 * (double)ov / (span0 < span1 ? span0 * 1000.0
                                                         : span1 * 1000.0) : 0.0));
    if (!cpu_only) {
        printf("EVT two streams=2 tokens=%d aggregate_tps=%.3f\n",
               n, (2.0 * n) / (ms / 1000.0));

        /* One stream at a time, same code path, as the control. */
        t = esp_timer_get_time();
        for (int i = 0; i < n; i++)
            nd_model_step_hidden(s_sess[0].m, (uint32_t)(100 + i));
        ms = (esp_timer_get_time() - t) / 1000.0;
        printf("EVT two control_single ms=%.0f ms_per_tok=%.1f tps=%.3f\n",
               ms, ms / n, n / (ms / 1000.0));

        xSemaphoreGive(s_sess[0].lock);
        xSemaphoreGive(s_sess[1].lock);
        if (made) {
            session_close(1);
        } else {
            printf("EVT two sessions kept — the server has two lanes now; "
                   "!sessions 1 gives the memory back\n");
        }
    }
    nd_parallel_rows = s_dual ? rows_dual_core : rows_one_core;
    fflush(stdout);
}

/* -------------------------------------------------- synthetic GEMV benching
 * The model's own 2-bit GEMV kernels, on a tensor of the shape every attention
 * and MLP projection uses (512 rows x 512 reduction, group 128), so a kernel
 * change can be measured in cycles per weight before it is put in front of the
 * model. The earlier version of this bench varied table size and weight-stream
 * size independently and showed the answer is neither: the pair walk costs a
 * flat ~3.2 core cycles per weight whether the weights sit in PSRAM or in
 * internal SRAM, with a 4 KiB or a 32 KiB table. It is instruction-bound.
 * So what is compared here is the kernels themselves.
 */
typedef struct {
    nd_tensor t;
    uint8_t  *blob;                 /* packed rows, then the fp16 norms */
    float    *lut, *quad, *xh, *y;
    float    *yref, *yint, *icoef; /* float reference, C integer reference */
    int8_t   *xq;                  /* code-mask path's quantised activation */
    uint32_t  rows, in_pad, rowbytes;
    size_t    nbytes;
} micro_t;

#define MICRO_GROUP 128u            /* every needle2 tensor uses group=128 */

static void micro_free(micro_t *m)
{
    heap_caps_free(m->blob); heap_caps_free(m->lut); heap_caps_free(m->quad);
    heap_caps_free(m->xh);   heap_caps_free(m->y);   heap_caps_free(m->xq);
    heap_caps_free(m->yref); heap_caps_free(m->yint); heap_caps_free(m->icoef);
    memset(m, 0, sizeof(*m));
}

static bool micro_prep(micro_t *m, uint32_t rows, uint32_t cols, bool with_quad)
{
    uint32_t in_pad   = (cols + MICRO_GROUP - 1) / MICRO_GROUP * MICRO_GROUP;
    uint32_t rowbytes = in_pad / 4;                 /* 2 bits per weight */
    uint32_t ngroup   = in_pad / MICRO_GROUP;
    size_t   wbytes   = (size_t)rows * rowbytes;
    uint32_t s        = 0x9E3779B9u;
    uint16_t *nrm;
    uint32_t  i;

    memset(m, 0, sizeof(*m));
    m->rows      = rows;
    m->in_pad    = in_pad;
    m->rowbytes  = rowbytes;
    m->nbytes    = wbytes + (size_t)rows * ngroup * 2;

    m->blob = heap_caps_aligned_alloc(64, m->nbytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    m->lut  = heap_caps_aligned_alloc(64, (size_t)nd_cq_lut_floats(in_pad) * sizeof(float),
                MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    m->xh   = heap_caps_aligned_alloc(64, (size_t)in_pad * sizeof(float),
                MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    m->y    = heap_caps_aligned_alloc(64, (size_t)rows * sizeof(float),
                MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    m->quad = with_quad
                ? heap_caps_aligned_alloc(64, (size_t)nd_cq_quad_floats(in_pad) * sizeof(float),
                        MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
                : NULL;
    m->xq    = heap_caps_aligned_alloc(16, nd_cq_int_act_bytes(in_pad),
                     MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    m->icoef = heap_caps_aligned_alloc(16,
                     sizeof(float) * nd_cq_int_coef_floats(in_pad / MICRO_GROUP),
                     MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    m->yref  = heap_caps_aligned_alloc(64, (size_t)rows * sizeof(float),
                     MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    m->yint  = heap_caps_aligned_alloc(64, (size_t)rows * sizeof(float),
                     MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!m->blob || !m->lut || !m->xh || !m->y || !m->xq || !m->icoef ||
        !m->yref || !m->yint || (with_quad && !m->quad)) {
        printf("ERR micro_alloc rows=%u cols=%u quad=%d\n",
               (unsigned)rows, (unsigned)cols, (int)with_quad);
        micro_free(m);
        return false;
    }

    for (i = 0; i < wbytes; i++) {                  /* xorshift, same every run */
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        m->blob[i] = (uint8_t)(s >> 13);
    }
    nrm = (uint16_t *)(void *)(m->blob + wbytes);
    for (i = 0; i < rows * ngroup; i++)
        nrm[i] = 0x3C00;                            /* norm = 1.0 */
    for (i = 0; i < in_pad; i++)
        m->xh[i] = 0.1f + 0.9f * (float)((i * 37u) % 101u) / 101.0f;
    nd_cq_lut_build(&s_model.c, m->xh, in_pad, m->lut);

    m->t.dtype    = ND_DT_CQ;
    m->t.ndim     = 2;
    m->t.shape[0] = rows;
    m->t.shape[1] = cols;
    m->t.group    = MICRO_GROUP;
    m->t.bits     = 2;

    /* What the code-mask kernels are measured against: the float pair table on
     * the same weights and the same prepared activation, and the quantised
     * activation the integer kernels will read. */
    nd_cq_gemv_lut2(&m->t, m->blob, m->lut, m->yref);
    nd_cq_int_build(&s_model.c, m->xh, in_pad, MICRO_GROUP, m->xq, m->icoef);
    return true;
}

/* kernel: 0 = pair table through the production wide walk, 1 = the same table
 * through the old narrow walk, 2 = quad table, 3 = code mask through the
 * portable C rows, 4 = code mask through the PIE kernel, 5 = the same PIE walk
 * with the activation load folded into the multiply, 6 = that plus a prefetch of
 * the next line of codes. Only the kernel changes between cases, so a difference
 * in cycles per weight is the change being asked about. */
static void micro_run_kernel(micro_t *m, int kernel)
{
    if (kernel == 0)
        nd_cq_gemv_lut2(&m->t, m->blob, m->lut, m->y);
    else if (kernel == 1)
        nd_cq_gemv_lut2_narrow(&m->t, m->blob, m->lut, m->y);
    else if (kernel == 2)
        nd_cq_gemv_quad(&m->t, m->blob, m->quad, m->y);
    else {
        nd_int_spec sp = { &m->t, m->blob, m->y };
        nd_cq_int_pie = (kernel == 4) ? 1 : (kernel == 5) ? 2 : (kernel == 6) ? 3 : 0;
        nd_cq_gemv_int_multi(&sp, 1, m->in_pad, MICRO_GROUP, m->xq, m->icoef);
    }
}

/* Worst difference against a reference row set. Relative where the reference is
 * big enough for a ratio to mean something, absolute elsewhere. */
static void micro_diff(const float *got, const float *ref, uint32_t n,
                       double *rel, double *abs_)
{
    uint32_t i;

    *rel = 0.0;
    *abs_ = 0.0;
    for (i = 0; i < n; i++) {
        double d = fabs((double)got[i] - (double)ref[i]);
        double r = fabs((double)ref[i]);
        if (d > *abs_)
            *abs_ = d;
        if (r > 1e-3 && d / r > *rel)
            *rel = d / r;
    }
}

static void micro_case(micro_t *m, const char *tag, int cores, int kernel)
{
    void (*save)(nd_row_fn, void *, uint32_t) = nd_parallel_rows;
    double weights, us, cyc, tbl, rel_v = 0.0, abs_v = 0.0, rel_c = 0.0, abs_c = 0.0;
    int    it;

    nd_parallel_rows = (cores == 2) ? rows_dual_core : rows_one_core;

    micro_run_kernel(m, kernel);

    {
        int64_t t0 = esp_timer_get_time();
        for (it = 0; it < 4; it++)
            micro_run_kernel(m, kernel);
        us = (double)(esp_timer_get_time() - t0) / 4.0;
    }
    nd_parallel_rows = save;

    if (kernel >= 3) {
        micro_diff(m->y, m->yref, m->rows, &rel_v, &abs_v);
        if (kernel == 3)
            memcpy(m->yint, m->y, (size_t)m->rows * sizeof(float));
        else
            micro_diff(m->y, m->yint, m->rows, &rel_c, &abs_c);
    }

    tbl = (kernel >= 3) ? (double)nd_cq_int_act_bytes(m->in_pad) / 1024.0
          : (kernel == 2 ? nd_cq_quad_floats(m->in_pad) : nd_cq_lut_floats(m->in_pad))
            * (double)sizeof(float) / 1024.0;
    weights = (double)m->rows * (double)m->in_pad;
    /* Cycle counts are per core: a two-core split halves wall time per weight,
     * so multiply the wall seconds by the number of cores doing the work. */
    cyc = us * 1e-6 * 400e6 * (double)cores / weights;
    printf("EVT micro %-9s rows=%4u in_pad=%4u tbl=%5.0fKiB stream=%5uKiB cores=%d "
           "us/pass=%8.1f ns/weight=%5.1f cyc/weight=%5.2f sum=%.6f",
           tag, (unsigned)m->rows, (unsigned)m->in_pad, tbl,
           (unsigned)((size_t)m->rows * m->rowbytes / 1024u), cores, us,
           us * 1000.0 / weights, cyc, (double)m->y[0]);
    if (kernel == 3)
        printf(" vs_float maxrel=%.2e maxabs=%.2e", rel_v, abs_v);
    else if (kernel == 4)
        printf(" vs_float maxrel=%.2e maxabs=%.2e vs_C maxrel=%.2e maxabs=%.2e",
               rel_v, abs_v, rel_c, abs_c);
    printf("\n");
    fflush(stdout);
}

/* The tail of the code-mask walk in C: take each group's integer sum, turn it
 * into norm * (pre + k * sum), and add that into the row. This is the work the
 * other core would have to do, and doing it here is also how the split kernel is
 * checked - the row values have to come out the same as the single-pass kernel. */
static void split_tail_c(const uint16_t *nrm, const float *icoef, uint32_t ngroup,
                         const int32_t *sums, uint32_t nrows, float *out)
{
    uint32_t r, g;

    for (r = 0; r < nrows; r++) {
        float acc = 0.0f;
        for (g = 0; g < ngroup; g++) {
            float t = (float)sums[(size_t)r * ngroup + g] * icoef[g * 2 + 1]
                                                    + icoef[g * 2];
            acc = acc + nd_f16(nrm[(size_t)r * ngroup + g]) * t;
        }
        out[r] = acc;
    }
}

/* One line of the split probe, in the same units `!micro` reports elsewhere. */
static void split_report(const char *tag, uint32_t rows, uint32_t in_pad,
                         size_t wbytes, double weights, double us)
{
    printf("EVT micro %-13s rows=%4u in_pad=%4u cores=1 us/pass=%8.1f ns/weight=%5.2f "
           "cyc/weight=%5.2f MB/s=%6.1f\n",
           tag, (unsigned)rows, (unsigned)in_pad, us, us * 1000.0 / weights,
           us * 1e-6 * 400e6 / weights, (double)wbytes / 1e6 / (us / 1e6));
}

/* Pricing the one arithmetic-side idea that has not been tried. A group of 128
 * weights costs about 52 instructions in this kernel: two weight reads, sixteen
 * masks, eight shifts, sixteen multiply-accumulates, and a dozen instructions
 * that take the sum out and turn it into a float added into the row. That last
 * part never touches the memory bus, so if another core did it while this core
 * kept reading, the stage could in principle move from 37.5 ms towards the 27.9
 * ms the reads alone need. What decides it is how long the read/mask/multiply
 * stream takes on its own - and that is directly measurable: run the same walk
 * with the tail removed, then add the tail back in C.
 *
 * The shape is the one a real split would use: rows in blocks, the sums in a
 * small internal buffer that both halves share, nothing written twice. The
 * weights are 1024 rows x 2048 of 2-bit codes - 512 KB, four times the L2 - so
 * every row is a miss the way it is in the model. It sets its own buffers up
 * rather than borrowing `micro_t`, because that harness also builds 131 KB of
 * float tables and those no longer fit in internal RAM once the HTTP server is
 * running. */
#define SPLIT_ROWS  1024u
#define SPLIT_COLS  2048u
#define SPLIT_BLOCK 128u                 /* 128 rows x 16 groups x 4 = 8 KiB */

static void micro_mask_split(void)
{
#ifdef ND_HAVE_PIE
    uint32_t in_pad   = SPLIT_COLS, ngroup = in_pad / MICRO_GROUP;
    uint32_t rowbytes = in_pad / 4;
    size_t   wbytes   = (size_t)SPLIT_ROWS * rowbytes;
    uint8_t *blob = heap_caps_aligned_alloc(64,
                        wbytes + (size_t)SPLIT_ROWS * ngroup * sizeof(uint16_t),
                        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    int8_t  *xq   = heap_caps_aligned_alloc(16, nd_cq_int_act_bytes(in_pad),
                        MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    float   *xh    = heap_caps_malloc((size_t)in_pad * sizeof(float), MALLOC_CAP_INTERNAL);
    float   *icoef = heap_caps_malloc(2 * ngroup * sizeof(float), MALLOC_CAP_INTERNAL);
    float   *ref   = heap_caps_malloc((size_t)SPLIT_ROWS * sizeof(float), MALLOC_CAP_INTERNAL);
    float   *got   = heap_caps_malloc((size_t)SPLIT_ROWS * sizeof(float), MALLOC_CAP_INTERNAL);
    int32_t *sums  = heap_caps_malloc((size_t)SPLIT_BLOCK * ngroup * sizeof(int32_t),
                        MALLOC_CAP_INTERNAL);
    const uint16_t *nrm = (const uint16_t *)(const void *)(blob + wbytes);
    double weights = (double)SPLIT_ROWS * (double)in_pad;
    double us_all = 0.0, us_is = 0.0, us_both = 0.0, rel, abs_;
    uint32_t r, b0;
    int      it;
    uint32_t sh = 0x9E3779B9u;

    if (!blob || !xq || !xh || !icoef || !ref || !got || !sums) {
        printf("ERR micro_split_alloc\n");
        goto out;
    }

    /* Codes like the model's (every byte different), norms of 1.0 so the two
     * paths can be compared, and a full activation built through the engine's
     * own preparation. */
    for (size_t i = 0; i < wbytes; i++) {
        sh ^= sh << 13; sh ^= sh >> 7; sh ^= sh << 17;
        blob[i] = (uint8_t)sh;
    }
    for (r = 0; r < SPLIT_ROWS * ngroup; r++) ((uint16_t *)(void *)nrm)[r] = 0x3C00;
    for (r = 0; r < in_pad; r++) {
        sh ^= sh << 13; sh ^= sh >> 7; sh ^= sh << 17;
        xh[r] = 0.1f + (float)(sh & 0xFFFF) / 65536.0f;
    }
    nd_cq_int_build(&s_model.c, xh, in_pad, MICRO_GROUP, xq, icoef);

    nd_pie_gemv2_rows_fl(blob, nrm, xq, icoef, ref, ngroup, 0, SPLIT_ROWS);
    {
        int64_t t0 = esp_timer_get_time();
        for (it = 0; it < 4; it++)
            nd_pie_gemv2_rows_fl(blob, nrm, xq, icoef, ref, ngroup, 0, SPLIT_ROWS);
        us_all = (double)(esp_timer_get_time() - t0) / 4.0;
    }
    {
        int64_t t0 = esp_timer_get_time();
        for (it = 0; it < 4; it++)
            for (b0 = 0; b0 < SPLIT_ROWS; b0 += SPLIT_BLOCK)
                nd_pie_gemv2_rows_is(blob, nrm, xq, icoef, (float *)sums, ngroup,
                                     b0, b0 + SPLIT_BLOCK);
        us_is = (double)(esp_timer_get_time() - t0) / 4.0;
    }
    for (b0 = 0; b0 < SPLIT_ROWS; b0 += SPLIT_BLOCK) {
        nd_pie_gemv2_rows_is(blob, nrm, xq, icoef, (float *)sums, ngroup,
                             b0, b0 + SPLIT_BLOCK);
        split_tail_c(nrm, icoef, ngroup, sums, SPLIT_BLOCK, got + b0);
    }
    micro_diff(got, ref, SPLIT_ROWS, &rel, &abs_);
    printf("EVT micro split_check rows=%4u in_pad=%4u maxabs=%.3e maxrel=%.3e %s\n",
           (unsigned)SPLIT_ROWS, (unsigned)in_pad, abs_, rel,
           (abs_ < 1e-3) ? "ok" : "MISMATCH");
    {
        int64_t t0 = esp_timer_get_time();
        for (it = 0; it < 4; it++)
            for (b0 = 0; b0 < SPLIT_ROWS; b0 += SPLIT_BLOCK) {
                nd_pie_gemv2_rows_is(blob, nrm, xq, icoef, (float *)sums, ngroup,
                                     b0, b0 + SPLIT_BLOCK);
                split_tail_c(nrm, icoef, ngroup, sums, SPLIT_BLOCK, got + b0);
            }
        us_both = (double)(esp_timer_get_time() - t0) / 4.0;
    }
    split_report("mask_onepass", SPLIT_ROWS, in_pad, wbytes, weights, us_all);
    split_report("mask_stream", SPLIT_ROWS, in_pad, wbytes, weights, us_is);
    split_report("mask_stream+t", SPLIT_ROWS, in_pad, wbytes, weights, us_both);
out:
    heap_caps_free(blob); heap_caps_free(xq); heap_caps_free(xh);
    heap_caps_free(icoef); heap_caps_free(ref); heap_caps_free(got);
    heap_caps_free(sums);
    fflush(stdout);
#endif
}

/* The quad table buys its shorter inner loop with a longer build; time both
 * builds so the trade is measured on both sides. */
static void micro_builds(micro_t *m)
{
    double us_lut, us_quad;
    int    it;
    {
        int64_t t0 = esp_timer_get_time();
        for (it = 0; it < 8; it++)
            nd_cq_lut_build(&s_model.c, m->xh, m->in_pad, m->lut);
        us_lut = (double)(esp_timer_get_time() - t0) / 8.0;
    }
    {
        int64_t t0 = esp_timer_get_time();
        for (it = 0; it < 8; it++)
            nd_cq_quad_build(&s_model.c, m->xh, m->in_pad, m->quad);
        us_quad = (double)(esp_timer_get_time() - t0) / 8.0;
    }
    printf("EVT micro build_pair in_pad=%4u us=%8.1f  (2 per token/layer-set)\n",
           (unsigned)m->in_pad, us_lut);
    printf("EVT micro build_quad in_pad=%4u us=%8.1f ratio=%.1fx\n",
           (unsigned)m->in_pad, us_quad, us_quad / us_lut);
    fflush(stdout);
}

static void micro_stream(micro_t *m)
{
    const uint32_t *p = (const uint32_t *)(const void *)m->blob;
    size_t n = m->nbytes / 4;
    uint32_t acc = 0;
    size_t   i;
    double   ms;
    int64_t  t0 = esp_timer_get_time();

    for (i = 0; i < n; i++)
        acc += p[i];
    ms = (esp_timer_get_time() - t0) / 1000.0;
    printf("EVT micro stream    bytes=%7u ms=%8.1f MB/s=%6.1f crc=%08x\n",
           (unsigned)m->nbytes, ms, (double)m->nbytes * 1000.0 / (1e6 * ms),
           (unsigned)acc);
    fflush(stdout);
}

/* What a row dispatch costs, so "is this loop worth splitting" is answered
 * with a number instead of a guess: the same trivial function called on one
 * core and handed to the second core. */
static void noop_rows(void *vc, uint32_t r0, uint32_t r1)
{
    *(volatile float *)vc = (float)(r0 + r1);
}

static void micro_sync(void)
{
    float   sink = 0.0f;
    void (*save)(nd_row_fn, void *, uint32_t) = nd_parallel_rows;
    double  us1, us2;
    int     it;
    {
        int64_t t0;
        nd_parallel_rows = rows_one_core;
        t0 = esp_timer_get_time();
        for (it = 0; it < 2000; it++)
            noop_rows(&sink, 0, 256);
        us1 = (double)(esp_timer_get_time() - t0) / 2000.0;
    }
    {
        int64_t t0;
        nd_parallel_rows = rows_dual_core;
        t0 = esp_timer_get_time();
        for (it = 0; it < 2000; it++)
            rows_dual_core(noop_rows, &sink, 256);
        us2 = (double)(esp_timer_get_time() - t0) / 2000.0;
    }
    nd_parallel_rows = save;
    printf("EVT micro sync      dispatch one_core=%6.2f us  two_core=%6.2f us  handshake=%6.2f us\n",
           us1, us2, us2 - us1);
    fflush(stdout);
}

#ifdef ND_HAVE_PIE
/* The PIE dot product against the scalar one it would replace: same shape as
 * an attention score (64 int8 against 64 int16), 16-byte aligned buffers, and
 * values across the whole range of both types - the alignment rule and any
 * accumulator surprise only show up at full range. */
static void micro_pie(void)
{
    const uint32_t N = 64, DOT_LOOP = 4096;
    int8_t  *k = heap_caps_aligned_alloc(16, N * sizeof(int8_t),
                         MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    int16_t *q = heap_caps_aligned_alloc(16, N * sizeof(int16_t),
                         MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    uint32_t s = 0x243F6A88u, t, it;
    int32_t  ref = 0, got = 0;
    volatile int32_t keep = 0;
    double   us_s, us_p;

    if (!k || !q) {
        printf("ERR micro_pie_alloc\n");
        heap_caps_free(k); heap_caps_free(q);
        return;
    }
    for (t = 0; t < N; t++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        k[t] = (int8_t)(s >> 11);                  /* spans -128..127 */
        q[t] = (int16_t)((s >> 7) ^ 0x4000u);      /* spans the int16 range */
    }
    for (t = 0; t < N; t++)
        ref += (int32_t)k[t] * (int32_t)q[t];

    got = nd_pie_dot_i8_i16(k, q, N);

    {
        int64_t t0 = esp_timer_get_time();
        for (it = 0; it < DOT_LOOP; it++)
            keep += nd_pie_dot_i8_i16(k, q, N);
        us_p = (double)(esp_timer_get_time() - t0) / (double)DOT_LOOP;
    }
    {
        int64_t t0 = esp_timer_get_time();
        for (it = 0; it < DOT_LOOP; it++) {
            int32_t acc = 0;
            for (t = 0; t < N; t++)
                acc += (int32_t)k[t] * (int32_t)q[t];
            keep += acc;
        }
        us_s = (double)(esp_timer_get_time() - t0) / (double)DOT_LOOP;
    }

    printf("EVT micro pie       n=%u match=%d ns/dot scalar=%6.1f pie=%6.1f speedup=%.2fx "
           "ref=%ld got=%ld keep=%ld\n",
           (unsigned)N, (got == ref), us_s * 1000.0, us_p * 1000.0, us_s / us_p,
           (long)ref, (long)got, (long)keep);
    fflush(stdout);
    heap_caps_free(k); heap_caps_free(q);
}
#endif /* ND_HAVE_PIE */

#ifdef ND_HAVE_PIE
/* One group, one row, hand-made codes and activations, so every expected sum
 * is countable by hand. This is what tells a wrong mask, a wrong plane walk or
 * a wrong accumulator extraction apart from a merely inaccurate kernel.
 *
 * Codes are 32 bytes = 128 weights; the activation blocks are tagged with the
 * plane they belong to (1..4), so a sum says which planes were read.
 */
static void micro_mask_probe(void)
{
    /* Every byte of the group is the same code byte; the activation blocks are
     * tagged with the plane number, so the returned sum says which planes were
     * read and with which bit. "xa" probes expect 32 lanes x tag; "xb" probes
     * expect 32 lanes x 2 x tag, because the second mask is the value 2. */
    static const struct {
        uint8_t code;
        int     tag_xb;
        int32_t expect;
    } PROBES[] = {
        { 0x00, 0,   0 },
        { 0xFF, 0, 320 },     /* u set in all four planes: 32*(1+2+3+4)   */
        { 0x01, 0,  32 },     /* plane 0 u                                 */
        { 0x02, 1,  64 },     /* plane 0 v: 32*2*1                        */
        { 0x04, 0,  64 },     /* plane 1 u                                */
        { 0x08, 1, 128 },     /* plane 1 v                                */
        { 0x10, 0,  96 },     /* plane 2 u                                */
        { 0x20, 1, 192 },     /* plane 2 v                                */
        { 0x40, 0, 128 },     /* plane 3 u                                */
        { 0x80, 1, 256 },     /* plane 3 v                                */
    };
    uint8_t   *buf  = heap_caps_aligned_alloc(16, 128, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    int8_t    *xq   = heap_caps_aligned_alloc(16, nd_cq_int_act_bytes(128),
                                              MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    float     *coef = heap_caps_aligned_alloc(16, 2 * sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    float     *yp   = heap_caps_aligned_alloc(16, sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    nd_tensor  t;
    nd_int_spec sp;
    size_t p;

    if (!buf || !xq || !coef || !yp) {
        printf("ERR micro_probe_alloc\n");
        heap_caps_free(buf); heap_caps_free(xq);
        heap_caps_free(coef); heap_caps_free(yp);
        return;
    }

    memset(&t, 0, sizeof(t));
    t.dtype    = ND_DT_CQ;
    t.ndim     = 2;
    t.shape[0] = 1;                    /* one row  */
    t.shape[1] = 128;                  /* one group */
    t.group    = 128;
    t.bits     = 2;
    sp.t    = &t;
    sp.blob = buf;                     /* norms live right after the 32 code bytes */
    sp.y    = yp;

    coef[0] = 0.0f;                    /* the row-independent term is not what is */
    coef[1] = 1.0f;                    /* being tested here                        */
    buf[32] = 0x00;
    buf[33] = 0x3C;                    /* one fp16 norm, 1.0f */

    for (p = 0; p < sizeof(PROBES) / sizeof(PROBES[0]); p++) {
        int   i;
        float got_p, got_f, got_pf, got_c;

        memset(buf, PROBES[p].code, 32);
        for (i = 0; i < 256; i++) {
            int plane = i / 64, half = (i % 64) / 32;
            xq[i] = (int8_t)((half == PROBES[p].tag_xb) ? plane + 1 : 0);
        }

        nd_pie_gemv2_rows(buf, (const uint16_t *)(void *)(buf + 32), xq, coef, yp,
                          1, 0, 1);
        got_p = *yp;
        nd_pie_gemv2_rows_fl(buf, (const uint16_t *)(void *)(buf + 32), xq, coef, yp,
                             1, 0, 1);
        got_f = *yp;
        nd_pie_gemv2_rows_pf(buf, (const uint16_t *)(void *)(buf + 32), xq, coef, yp,
                             1, 0, 1);
        got_pf = *yp;
        nd_cq_int_rows_ref(&sp, 128, 128, xq, coef, 0, 1);
        got_c = *yp;

        printf("EVT micro probe code=%02x arr=%s expect=%ld pie=%.9g fl=%.9g pf=%.9g c=%.9g %s\n",
               PROBES[p].code, PROBES[p].tag_xb ? "xb" : "xa",
               (long)PROBES[p].expect, (double)got_p, (double)got_f, (double)got_pf,
               (double)got_c,
               (got_p == (float)PROBES[p].expect && got_f == (float)PROBES[p].expect &&
                got_pf == (float)PROBES[p].expect &&
                got_c == (float)PROBES[p].expect) ? "ok" : "MISMATCH");
        fflush(stdout);
    }

    heap_caps_free(buf); heap_caps_free(xq);
    heap_caps_free(coef); heap_caps_free(yp);
}

/* The int8 matvec, checked against an expectation written out here rather than
 * against the engine's own portable rows: coefficient 1, norm 1, so an output is
 * literally the sum of the byte products. A wrong vector kernel shows up here as
 * a shift or a lane order, not as a model that quietly produces the wrong
 * sentence. The shapes include one group per row, which is where the multi-slot
 * pipelines have the least to work with: a row is exactly four blocks, so their
 * slots turn over at the row boundary. */
static void (*const W8_KERNELS[3])(const int8_t *, const uint16_t *,
                                   const int8_t *, const float *, float *,
                                   uint32_t, uint32_t, uint32_t) = {
    nd_pie_w8_rows, nd_pie_w8_rows_p2, nd_pie_w8_rows_p4
};
static const char *const W8_NAMES[3] = { "w8", "w8_p2", "w8_p4" };

static void micro_w8_probe(void)
{
    enum { ROWS = 3, INP_MAX = 256, NG_MAX = INP_MAX / 128 };
    int8_t *w8 = heap_caps_aligned_alloc(16, ROWS * INP_MAX + ROWS * NG_MAX * 2 + 160,
                   MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    int8_t *xq = heap_caps_aligned_alloc(16, INP_MAX + 64,
                   MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    float    coef[2 * NG_MAX], y1[ROWS], y2[ROWS];
    uint16_t *nrm = (uint16_t *)(void *)(w8 + ROWS * INP_MAX);
    uint32_t  r, g, j, inp, v, s = 0x85EBC16Du;

    if (!w8 || !xq) {
        printf("ERR micro_w8_probe_alloc\n");
        heap_caps_free(w8); heap_caps_free(xq);
        return;
    }
    for (r = 0; r < (uint32_t)ROWS * INP_MAX; r++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        w8[r] = (int8_t)(s & 0xFF);
    }
    for (j = 0; j < INP_MAX; j++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        xq[j] = (int8_t)((s >> 7) & 0xFF);
    }
    for (g = 0; g < ROWS * NG_MAX; g++)
        nrm[g] = 0x3C00;                       /* 1.0f */
    for (g = 0; g < NG_MAX; g++) {
        coef[2 * g]     = 0.0f;
        coef[2 * g + 1] = 1.0f;
    }

    for (inp = 128; inp <= INP_MAX; inp += 128) {
        uint32_t ng = inp / 128;

        for (v = 0; v < 3; v++) {
            static const uint32_t SLICE[2][2] = { { 0, ROWS }, { 1, 2 } };
            int k;

            for (k = 0; k < 2; k++) {
                uint32_t r0 = SLICE[k][0], r1 = SLICE[k][1];
                double   worst = 0.0;

                memset(y1, 0, sizeof(y1));
                W8_KERNELS[v](w8, nrm, xq, coef, y1, ng, r0, r1);

                for (r = r0; r < r1; r++) {
                    float acc = 0.0f;

                    for (g = 0; g < ng; g++) {
                        int32_t sum = 0;
                        for (j = 0; j < 128u; j++)
                            sum += (int32_t)w8[r * inp + g * 128u + j]
                                 * (int32_t)xq[g * 128u + j];
                        acc += (float)sum;
                    }
                    y2[r - r0] = acc;
                }
                for (r = 0; r < r1 - r0; r++) {
                    double d = fabs((double)y1[r] - (double)y2[r]);
                    if (d > worst)
                        worst = d;
                }
                printf("EVT micro w8_probe %-6s rows=%u cols=%u slice=%u..%u "
                       "got=%.0f ref=%.0f maxabs=%.0f %s\n",
                       W8_NAMES[v], (unsigned)ROWS, (unsigned)inp,
                       (unsigned)r0, (unsigned)r1, (double)y1[0], (double)y2[0],
                       worst, worst < 0.5 ? "ok" : "MISMATCH");
                fflush(stdout);
            }
        }
    }

    heap_caps_free(w8); heap_caps_free(xq);
}

/* The phi path priced on a cold tensor. 1024 rows x 2048 int8 weights is 2 MiB
 * of weight stream - sixteen times the L2 - which is the shape the mHC
 * projections really walk, while the 512x512 cases above stay cached and price
 * the arithmetic instead. Every variant is compared bit-for-bit against the
 * portable rows first, so what differs between the lines is the pipeline depth
 * and nothing else.
 *
 * What is being tested: one register per stream makes every multiply wait for
 * the load that refills the register it has just read. Two and four registers
 * per stream move that wait four (two) blocks away from the use.
 */
static void micro_w8_run(const nd_w8_spec *sp, uint32_t in_pad,
                         const int8_t *xq, const float *coef)
{
    nd_cq_gemv_w8_multi(sp, 1, in_pad, 128, xq, coef);
}

static void micro_w8_case(const char *tag, int cores, const nd_w8_spec *sp,
                          uint32_t in_pad, const int8_t *xq, const float *coef,
                          const float *yref, uint32_t rows)
{
    double weights = (double)rows * in_pad, bytes = weights + (double)rows * (in_pad / 128u) * 2.0;
    double us, cyc, worst = 0.0;
    int    it;
    void (*save)(nd_row_fn, void *, uint32_t) = nd_parallel_rows;

    nd_parallel_rows = (cores == 2) ? rows_dual_core : rows_one_core;
    micro_w8_run(sp, in_pad, xq, coef);
    for (it = 0; it < 3; it++)
        micro_w8_run(sp, in_pad, xq, coef);
    {
        int64_t t0 = esp_timer_get_time();
        for (it = 0; it < 3; it++)
            micro_w8_run(sp, in_pad, xq, coef);
        us = (double)(esp_timer_get_time() - t0) / 3.0;
    }
    nd_parallel_rows = save;

    for (it = 0; it < (int)rows; it++) {
        double d = fabs((double)sp->y[it] - (double)yref[it]);
        if (d > worst)
            worst = d;
    }
    cyc = us * 1e-6 * 400e6 * (double)cores / weights;
    printf("EVT micro %-9s rows=%4u in_pad=%4u cores=%d us/pass=%8.1f "
           "ns/weight=%5.2f cyc/weight=%5.2f MB/s=%6.1f maxabs=%.1e %s\n",
           tag, (unsigned)rows, (unsigned)in_pad, cores, us,
           us * 1000.0 / weights, cyc, bytes / (us * 1e-6) / 1e6,
           worst, worst == 0.0 ? "bitexact" : "DIFFERS");
    fflush(stdout);
}

static void micro_w8_gemv(void)
{
    enum { ROWS = 1024, INP = 2048, NG = INP / 128 };
    int8_t  *w8   = heap_caps_aligned_alloc(64, (size_t)ROWS * (INP + NG * 2) + 160,
                      MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    int8_t  *xq   = heap_caps_aligned_alloc(64, INP + 64,
                      MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    float   *coef = heap_caps_aligned_alloc(64, NG * 2u * sizeof(float),
                      MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    float   *y    = heap_caps_aligned_alloc(64, (size_t)ROWS * sizeof(float),
                      MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    float   *yref = heap_caps_aligned_alloc(64, (size_t)ROWS * sizeof(float),
                      MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    uint16_t *nrm = (uint16_t *)(void *)(w8 + (size_t)ROWS * INP);
    nd_tensor t;
    nd_w8_spec sp;
    uint32_t  i, v, c;
    uint32_t  s = 0x243F6A88u;
    int       save = nd_cq_w8_pie;

    memset(&t, 0, sizeof(t));

    if (!w8 || !xq || !coef || !y || !yref) {
        printf("ERR micro_w8_gemv_alloc\n");
        heap_caps_free(w8); heap_caps_free(xq);
        heap_caps_free(coef); heap_caps_free(y); heap_caps_free(yref);
        return;
    }
    for (i = 0; i < (uint32_t)ROWS * INP; i++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        w8[i] = (int8_t)((s >> 8) & 0xFF);
    }
    for (i = 0; i < (uint32_t)ROWS * NG; i++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        nrm[i] = (uint16_t)(0x2C00u + ((s >> 3) & 0x1FFFu));   /* positive normals */
    }
    for (i = 0; i < (uint32_t)INP; i++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        xq[i] = (int8_t)((s >> 4) & 0xFF);
    }
    for (i = 0; i < (uint32_t)NG; i++) {
        coef[2 * i]     = 0.0f;
        coef[2 * i + 1] = 1e-4f;
    }

    t.dtype    = ND_DT_CQ;
    t.ndim     = 2;
    t.shape[0] = ROWS;
    t.shape[1] = INP;
    t.group    = 128;
    t.bits     = 4;
    sp.t = &t; sp.w8 = w8; sp.y = y; sp.r0 = 0; sp.nrows = ROWS;

    nd_cq_w8_rows_ref(w8, nrm, xq, coef, yref, INP, 128, 0, ROWS);

    for (v = 0; v < 3; v++) {
        nd_cq_w8_pie = (int)v;
        for (c = 1; c <= 2; c++)
            micro_w8_case(W8_NAMES[v], (int)c, &sp, INP, xq, coef, yref,
                          (uint32_t)ROWS);
    }
    nd_cq_w8_pie = save;

    /* The same tensors with the walk starting in the middle of the blob, which
     * is what a layer's row slice does: the pipelined kernels carry their slots
     * across that boundary, so it has to stay bit-exact there too. */
    {
        enum { R0 = 311, NR = 706 };

        for (v = 0; v < 3; v++) {
            double worst = 0.0;
            int    it;

            nd_cq_w8_pie = (int)v;
            sp.r0 = R0; sp.nrows = NR;
            memset(y, 0, (size_t)NR * sizeof(float));
            micro_w8_run(&sp, INP, xq, coef);
            for (it = 0; it < NR; it++) {
                double d = fabs((double)y[it] - (double)yref[R0 + it]);
                if (d > worst)
                    worst = d;
            }
            printf("EVT micro w8_slice %-6s r0=%u rows=%u maxabs=%.1e %s\n",
                   W8_NAMES[v], (unsigned)R0, (unsigned)NR, worst,
                   worst == 0.0 ? "bitexact" : "DIFFERS");
            fflush(stdout);
        }
        nd_cq_w8_pie = save;
    }

    heap_caps_free(w8); heap_caps_free(xq);
    heap_caps_free(coef); heap_caps_free(y); heap_caps_free(yref);
}

/* ---- attention, priced per attended position -----------------------------
 *
 * One token walks n_layers x n_heads positions of the KV window, and each of
 * them does three things: a q.k dot against the int8 K row, one exp for the
 * running softmax, and 64 accumulate into the head's output. The model profile
 * has one number for all three together, so they are measured apart here on
 * buffers with the model's own sizes and strides: positions MA_KV bytes apart
 * (that is n_kv_heads * head_dim), 64 of them per head.
 *
 * The last two lines are the proposed replacement for the scalar accumulate -
 * the same sum, 16 lanes at a time, with the position's blocks contiguous.
 */
#define MA_WINDOW 256u
#define MA_HD     64u
#define MA_KV     256u
#define MA_HEADS  216u          /* 27 layers x 8 heads: what one token walks */

/* What attention did per position before this existed: the engine's old
 * float-weight, one-lane-at-a-time accumulate, kept here so the number it costs
 * stays measurable after the code is gone. */
static void attn_axpy(float *o, float w, const int8_t *v, uint32_t n)
{
    uint32_t i = 0;

    for (; i + 4 <= n; i += 4) {
        o[i]     += w * (float)v[i];
        o[i + 1] += w * (float)v[i + 1];
        o[i + 2] += w * (float)v[i + 2];
        o[i + 3] += w * (float)v[i + 3];
    }
    for (; i < n; i++)
        o[i] += w * (float)v[i];
}

static void micro_attn(void)
{
    int8_t   *kc = heap_caps_aligned_alloc(64, (size_t)MA_WINDOW * MA_KV,
                     MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    int8_t   *vc = heap_caps_aligned_alloc(64, (size_t)MA_WINDOW * MA_KV,
                     MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    int8_t   *vt = heap_caps_aligned_alloc(64, ((size_t)MA_WINDOW + 1) * 16,
                     MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    int8_t   *wq = heap_caps_aligned_alloc(16, MA_WINDOW,
                     MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    int16_t  *q16 = heap_caps_aligned_alloc(16, MA_HD * sizeof(int16_t),
                     MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    float    *oh = heap_caps_aligned_alloc(64, MA_HD * sizeof(float),
                     MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    float     xs[MA_WINDOW], ew;
    int32_t   got[64], want[64], acc;
    uint32_t  p, i, it, s32;
    double    us;

    /* Both cores split the heads of a layer, so a per-token figure divides the
     * head visits by two. */
#define MA_TOKEN(us) ((us) / 1000.0 * (double)MA_HEADS / 2.0)

    if (!kc || !vc || !vt || !wq || !q16 || !oh) {
        printf("ERR micro_attn_alloc\n");
        heap_caps_free(kc); heap_caps_free(vc); heap_caps_free(vt);
        heap_caps_free(wq); heap_caps_free(q16); heap_caps_free(oh);
        return;
    }

    s32 = 0x9E3779B9u;
    for (p = 0; p < MA_WINDOW * MA_KV; p++) {
        s32 ^= s32 << 13; s32 ^= s32 >> 17; s32 ^= s32 << 5;
        kc[p] = (int8_t)(s32 & 0xFF);
        vc[p] = (int8_t)((s32 >> 8) & 0xFF);
    }
    for (p = 0; p < MA_WINDOW; p++) {
        for (i = 0; i < 16; i++)
            vt[p * 16 + i] = vc[p * MA_KV + i];     /* group 0, same values */
        wq[p] = (int8_t)((p * 7u) % 101u) - 50;
        xs[p] = -3.0f + 6.0f * (float)p / (float)MA_WINDOW;
    }
    for (i = 0; i < MA_HD; i++)
        q16[i] = (int16_t)((i * 37u) % 601u) - 300;
    memset(oh, 0, sizeof(float) * MA_HD);

    /* 1: q . k, the PIE dot the model already uses. */
    {
        int32_t sink = 0;
        int64_t t0 = esp_timer_get_time();
        for (it = 0; it < 4; it++)
            for (p = 0; p < MA_WINDOW; p++)
                sink += nd_pie_dot_i8_i16(kc + (size_t)p * MA_KV, q16, MA_HD);
        us = (double)(esp_timer_get_time() - t0) / 4.0;
        printf("EVT attn score   ns/pos=%7.1f cyc/pos=%6.1f per_token=%6.1f ms (n=%u)\n",
               us * 1000.0 / MA_WINDOW, us * 1e-6 * 400e6 / MA_WINDOW,
               MA_TOKEN(us), (unsigned)sink);
    }

    /* 2: the scalar accumulate, as the model does it today. */
    {
        float sink = 0.0f;
        int64_t t0 = esp_timer_get_time();
        for (it = 0; it < 4; it++)
            for (p = 0; p < MA_WINDOW; p++)
                attn_axpy(oh, 0.01f * (float)(int)wq[p],
                          vc + (size_t)p * MA_KV, MA_HD);
        (void)sink;
        us = (double)(esp_timer_get_time() - t0) / 4.0;
        printf("EVT attn axpy    ns/pos=%7.1f cyc/pos=%6.1f per_token=%6.1f ms "
               "cyc/lane=%5.2f\n",
               us * 1000.0 / MA_WINDOW, us * 1e-6 * 400e6 / MA_WINDOW,
               MA_TOKEN(us), us * 1e-6 * 400e6 / MA_HD);
    }

    /* 3: one exp per position, which is what the running softmax costs. */
    {
        ew = 0.0f;
        int64_t t0 = esp_timer_get_time();
        for (it = 0; it < 4; it++)
            for (p = 0; p < MA_WINDOW; p++)
                ew += nd_expf(xs[p]);
        us = (double)(esp_timer_get_time() - t0) / 4.0;
        printf("EVT attn exp     ns/pos=%7.1f cyc/pos=%6.1f per_token=%6.1f ms "
               "(sum=%.3f)\n",
               us * 1000.0 / MA_WINDOW, us * 1e-6 * 400e6 / MA_WINDOW,
               MA_TOKEN(us), (double)ew);
    }

    /* 4: lane order. One position, weight 1, v lanes 1..16 - the stored values
     * say which QACC half holds which group of lanes. */
    {
        int bad = 0;
        int32_t expect[16];

        for (i = 0; i < 16; i++)
            vt[i] = (int8_t)(i + 1);   /* vt is 64-byte aligned; a stack array
                                        * would not be, and a misaligned PIE load
                                        * reads the wrong bytes without saying so */
        wq[0] = 1;
        nd_pie_vacc16(vt, wq, 1, got);
        for (i = 0; i < 16; i++)
            expect[i] = (int32_t)(i + 1);
        for (i = 0; i < 16; i++)
            if (got[i] != expect[i])
                bad++;
        printf("EVT attn lanes   got=%3ld %3ld %3ld %3ld %3ld %3ld %3ld %3ld %3ld %3ld "
               "%3ld %3ld %3ld %3ld %3ld %3ld map=%s\n",
               (long)got[0], (long)got[1], (long)got[2], (long)got[3], (long)got[4],
               (long)got[5], (long)got[6], (long)got[7], (long)got[8], (long)got[9],
               (long)got[10], (long)got[11], (long)got[12], (long)got[13],
               (long)got[14], (long)got[15], bad ? "BROKEN" : "identity");
        fflush(stdout);
    }

    /* 5: four groups over all positions - what one head's output accumulation
     * would cost - and the same sums done one integer at a time. */
    {
        int bad = 0;
        uint32_t g;

        for (g = 0; g < 4; g++) {
            for (i = 0; i < 16; i++) {
                acc = 0;
                for (p = 0; p < MA_WINDOW; p++)
                    acc += (int32_t)wq[p] *
                           (int32_t)vt[(size_t)g * MA_WINDOW * 16 + (size_t)p * 16 + i];
                want[g * 16 + i] = acc;
            }
            nd_pie_vacc16(vt + (size_t)g * MA_WINDOW * 16, wq, MA_WINDOW,
                          got + g * 16);
            for (i = 0; i < 16; i++)
                if (got[g * 16 + i] != want[g * 16 + i])
                    bad++;
        }

        {
            int64_t t0 = esp_timer_get_time();
            for (it = 0; it < 4; it++)
                for (g = 0; g < 4; g++)
                    nd_pie_vacc16(vt + (size_t)g * MA_WINDOW * 16, wq, MA_WINDOW,
                                  got + g * 16);
            us = (double)(esp_timer_get_time() - t0) / 4.0;
            printf("EVT attn vacc    us/head=%7.1f ns/pos=%6.1f cyc/pos=%5.1f "
                   "per_token=%6.1f ms match=%d\n",
                   us, us * 1000.0 / MA_WINDOW, us * 1e-6 * 400e6 / MA_WINDOW,
                   us / 1000.0 * MA_HEADS, bad);
        }
        {
            int64_t t0 = esp_timer_get_time();
            for (it = 0; it < 4; it++)
                for (g = 0; g < 4; g++)
                    nd_pie_vacc16_f(vt + (size_t)g * MA_WINDOW * 16, wq, MA_WINDOW,
                                    got + g * 16);
            us = (double)(esp_timer_get_time() - t0) / 4.0;
            for (g = 0; g < 4; g++)
                nd_pie_vacc16_f(vt + (size_t)g * MA_WINDOW * 16, wq, MA_WINDOW,
                                got + g * 16);
            bad = 0;
            for (g = 0; g < 4; g++)
                for (i = 0; i < 16; i++)
                    if (got[g * 16 + i] != want[g * 16 + i])
                        bad++;
            printf("EVT attn vacc_f  us/head=%7.1f ns/pos=%6.1f cyc/pos=%5.1f "
                   "per_token=%6.1f ms match=%d\n",
                   us, us * 1000.0 / MA_WINDOW, us * 1e-6 * 400e6 / MA_WINDOW,
                   us / 1000.0 * MA_HEADS, bad);
        }
        fflush(stdout);
    }

    heap_caps_free(kc); heap_caps_free(vc); heap_caps_free(vt);
    heap_caps_free(wq); heap_caps_free(q16); heap_caps_free(oh);
#undef MA_TOKEN
}
#endif /* ND_HAVE_PIE */

/* -------------------------------------------------- the group Hadamard, priced
 *
 * nd_cq_prepare transforms every quantisation group of an activation before a
 * codebook matvec reads it, and the mHC phi tensors do that once a layer: 16
 * groups of 128, 27 times a token. It is pure arithmetic on internal RAM, so
 * cycles per butterfly is the whole story and the shape here is the one the
 * engine actually meets. The naive body is written out again below because it is
 * what this function replaced, and the number it cost has to stay measurable.
 */
static void fwht_naive(float *x, uint32_t n)
{
    uint32_t len;

    for (len = 1; len < n; len <<= 1) {
        uint32_t i, j;

        for (i = 0; i < n; i += len << 1)
            for (j = i; j < i + len; j++) {
                float a = x[j], b = x[j + len];
                x[j]       = a + b;
                x[j + len] = a - b;
            }
    }
}

#define FW_GROUPS 16u                       /* 2048 floats: the phi activation  */
#define FW_N      128u                      /* the model's quantisation group   */
#define FW_PASSES 400u
#define FW_BFLY   ((uint64_t)FW_GROUPS * (FW_N / 2u) * 7u)

static void fwht_run(float *buf, int engine, uint32_t passes)
{
    uint32_t g, p;

    for (p = 0; p < passes; p++)
        for (g = 0; g < FW_GROUPS; g++) {
            if (engine)
                nd_fwht(buf + (size_t)g * FW_N, FW_N);
            else
                fwht_naive(buf + (size_t)g * FW_N, FW_N);
        }
}

#define FW_BYTES ((size_t)FW_GROUPS * FW_N * sizeof(float))
#define FW16_BYTES ((size_t)FW_GROUPS * FW_N * sizeof(int16_t))

static void fwht_run16(int16_t *buf, int pie, uint32_t passes)
{
    uint32_t g, p;

    for (p = 0; p < passes; p++)
        for (g = 0; g < FW_GROUPS; g++) {
            if (pie)
                nd_fwht_s16(buf + (size_t)g * FW_N, FW_N);
            else
                nd_fwht_s16_scalar(buf + (size_t)g * FW_N, FW_N);
        }
}

/* The same stages with the divide by two carried exactly: the only difference
 * left for the fixed-point kernels is the rounding they do at each stage. */
static void fwht_half_double(double *x, uint32_t n)
{
    uint32_t len, i, j;

    for (len = 1; len < n; len <<= 1)
        for (i = 0; i < n; i += len << 1)
            for (j = i; j < i + len; j++) {
                double a = x[j], b = x[j + len];

                x[j]       = (a + b) / 2.0;
                x[j + len] = (a - b) / 2.0;
            }
}

/* The int16 path, which is what a PIE Hadamard needs: eight lanes per
 * operation instead of one, and a stage that halves so no lane can overflow.
 * The vector kernel and the scalar one must agree exactly - they are the same
 * arithmetic - and both are measured against the same transform done in double.
 * The input is the float sample quantised to int16 with 14 bits of headroom,
 * which is the range the engine would hand it. */
static void fwht_probe_fixed(void)
{
    int16_t *src16 = heap_caps_aligned_alloc(64, FW16_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    int16_t *z1    = heap_caps_aligned_alloc(64, FW16_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    int16_t *z2    = heap_caps_aligned_alloc(64, FW16_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    double  *ref   = heap_caps_malloc((size_t)FW_GROUPS * FW_N * sizeof(double), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    uint32_t i;
    double   us[2], worst = 0.0, refmax = 0.0;

    if (!src16 || !z1 || !z2 || !ref) {
        printf("ERR fwht16_alloc\n");
        heap_caps_free(src16); heap_caps_free(z1); heap_caps_free(z2);
        heap_caps_free(ref);
        return;
    }
    for (i = 0; i < FW_GROUPS * FW_N; i++) {
        uint32_t s = i * 2654435761u;
        float    v = (float)((int)(s ^ (s >> 11)) % 20000) / 1000.0f - 10.0f;

        src16[i] = (int16_t)(v * 1000.0f >= 0.0f ? v * 1000.0f + 0.5f
                                                  : v * 1000.0f - 0.5f);
    }

    memcpy(z1, src16, FW16_BYTES);
    memcpy(z2, src16, FW16_BYTES);
    fwht_run16(z1, 0, 1);
    fwht_run16(z2, 1, 1);
    for (i = 0; i < FW_GROUPS * FW_N; i++) {
        if (z1[i] != z2[i]) {
            double d = (double)z1[i] - (double)z2[i];

            if (fabs(d) > worst)
                worst = fabs(d);
        }
    }
    printf("EVT fwht16 scalar vs pie %s\n",
           worst == 0.0 ? "bitexact" : "DIFFERS");
    fflush(stdout);

    for (i = 0; i < FW_GROUPS * FW_N; i++)
        ref[i] = (double)src16[i];
    for (i = 0; i < FW_GROUPS; i++)
        fwht_half_double(ref + (size_t)i * FW_N, FW_N);
    worst = 0.0;
    for (i = 0; i < FW_GROUPS * FW_N; i++) {
        double d = fabs((double)z1[i] - ref[i]);

        if (fabs(ref[i]) > refmax)
            refmax = fabs(ref[i]);
        if (d > worst)
            worst = d;
    }
    printf("EVT fwht16 rounding vs double maxabs=%.3e rel=%.3e refmax=%.1f\n",
           worst, refmax > 0.0 ? worst / refmax : 0.0, refmax);
    fflush(stdout);

    for (i = 0; i < 2; i++) {
        int64_t t0 = esp_timer_get_time();

        fwht_run16(i ? z2 : z1, (int)i, FW_PASSES);
        us[i] = (double)(esp_timer_get_time() - t0) / (double)FW_PASSES;
        printf("EVT fwht16 %-7s groups=%u n=%u us/transform=%9.3f ns/bfly=%6.2f "
               "cyc/bfly=%5.2f\n",
               i ? "pie" : "scalar16", (unsigned)FW_GROUPS, (unsigned)FW_N,
               us[i], us[i] * 1000.0 / (double)FW_BFLY,
               us[i] * 1e-6 * 400e6 / (double)FW_BFLY);
        fflush(stdout);
    }
    printf("EVT fwht16 speedup=%.2fx\n", us[0] / us[1]);
    fflush(stdout);

    heap_caps_free(src16); heap_caps_free(z1); heap_caps_free(z2);
    heap_caps_free(ref);
}

static void fwht_probe(void)
{
    float *src = heap_caps_aligned_alloc(64, FW_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    float *y1  = heap_caps_aligned_alloc(64, FW_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    float *y2  = heap_caps_aligned_alloc(64, FW_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    uint32_t i;
    double   us[2], worst = 0.0;

    if (!src || !y1 || !y2) {
        printf("ERR fwht_alloc\n");
        heap_caps_free(src); heap_caps_free(y1); heap_caps_free(y2);
        return;
    }
    for (i = 0; i < FW_GROUPS * FW_N; i++) {
        uint32_t s = i * 2654435761u;
        src[i] = (float)((int)(s ^ (s >> 11)) % 20000) / 1000.0f - 10.0f;
    }

    /* One transform each from the same input, compared before anything is timed:
     * a stage of a Hadamard has no freedom in what it adds to what. */
    memcpy(y1, src, FW_BYTES);
    memcpy(y2, src, FW_BYTES);
    fwht_run(y1, 0, 1);
    fwht_run(y2, 1, 1);
    for (i = 0; i < FW_GROUPS * FW_N; i++) {
        double d = fabs((double)y1[i] - (double)y2[i]);
        if (d > worst)
            worst = d;
    }
    printf("EVT fwht compare maxabs=%.3e %s\n", worst,
           worst == 0.0 ? "bitexact" : "DIFFERS");
    fflush(stdout);

    for (i = 0; i < 2; i++) {
        int64_t t0 = esp_timer_get_time();

        fwht_run(i ? y2 : y1, (int)i, FW_PASSES);
        us[i] = (double)(esp_timer_get_time() - t0) / (double)FW_PASSES;
        printf("EVT fwht %-7s groups=%u n=%u us/transform=%9.3f ns/bfly=%6.2f "
               "cyc/bfly=%5.2f\n",
               i ? "engine" : "naive", (unsigned)FW_GROUPS, (unsigned)FW_N,
               us[i], us[i] * 1000.0 / (double)FW_BFLY,
               us[i] * 1e-6 * 400e6 / (double)FW_BFLY);
        fflush(stdout);
    }
    printf("EVT fwht speedup=%.2fx\n", us[0] / us[1]);
    fflush(stdout);

    heap_caps_free(src); heap_caps_free(y1); heap_caps_free(y2);
    fwht_probe_fixed();
}

/* ------------------------------------------------ the core's own arithmetic,
 * priced per primitive
 *
 * Every elementwise stage in the profile - the norms, the lane mixing, the
 * gating, the quantiser, the softmax - is a count of a handful of primitives.
 * "How close to the core's compute is this stage" therefore needs the core's
 * rate for those primitives, which is what this measures: on an internal-RAM
 * buffer the size the engine uses, warm, with one / two / four / eight
 * independent chains in flight so a latency limit can be told apart from an
 * issue limit. The loops are the shapes the engine's own code writes -
 * `ar_fma4` is `dot_f32`, `ar_scale` is the second half of `rms_unit`,
 * `ar_pack` is the inner step of the quantiser, `ar_exp` is silu, the attention
 * gate and Sinkhorn.
 */
#define AR_N      2048u
#define AR_PASSES 3000u
#define AR_TCUSTOM 300u

static float  *s_ar_a, *s_ar_b, *s_ar_o, *s_ar_l;
static int8_t *s_ar_i;
static volatile float s_ar_sink;

static void ar_fma1(void)
{
    float d = 0.0f;
    uint32_t i;

    for (i = 0; i < AR_N; i++)
        d += s_ar_a[i] * s_ar_b[i];
    s_ar_sink = d;
}

static void ar_fma2(void)
{
    float d0 = 0.0f, d1 = 0.0f;
    uint32_t i = 0;

    for (; i + 2 <= AR_N; i += 2) {
        d0 += s_ar_a[i]     * s_ar_b[i];
        d1 += s_ar_a[i + 1] * s_ar_b[i + 1];
    }
    s_ar_sink = d0 + d1;
}

/* dot_f32, axpy_f32 and the lane-mixing inner loops are all this shape. */
static void ar_fma4(void)
{
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint32_t i = 0;

    for (; i + 4 <= AR_N; i += 4) {
        d0 += s_ar_a[i]     * s_ar_b[i];
        d1 += s_ar_a[i + 1] * s_ar_b[i + 1];
        d2 += s_ar_a[i + 2] * s_ar_b[i + 2];
        d3 += s_ar_a[i + 3] * s_ar_b[i + 3];
    }
    s_ar_sink = (d0 + d1) + (d2 + d3);
}

static void ar_fma8(void)
{
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t i = 0;

    for (; i + 8 <= AR_N; i += 8) {
        d0 += s_ar_a[i]     * s_ar_b[i];
        d1 += s_ar_a[i + 1] * s_ar_b[i + 1];
        d2 += s_ar_a[i + 2] * s_ar_b[i + 2];
        d3 += s_ar_a[i + 3] * s_ar_b[i + 3];
        d4 += s_ar_a[i + 4] * s_ar_b[i + 4];
        d5 += s_ar_a[i + 5] * s_ar_b[i + 5];
        d6 += s_ar_a[i + 6] * s_ar_b[i + 6];
        d7 += s_ar_a[i + 7] * s_ar_b[i + 7];
    }
    s_ar_sink = ((d0 + d1) + (d2 + d3)) + ((d4 + d5) + (d6 + d7));
}

/* out = x * s: one load, one multiply, one store, nothing dependent. This is
 * the second half of rms_unit and the zcrms scale. */
static void ar_scale(void)
{
    const float s = 1.7f;
    uint32_t i;

    for (i = 0; i < AR_N; i++)
        s_ar_o[i] = s_ar_a[i] * s;
    s_ar_sink = s_ar_o[0];
}

/* out += w * v: load, load, multiply-add, store - what engram's alpha inject
 * and the residual adds in block() are. */
static void ar_axpy(void)
{
    const float w = 0.6f;
    uint32_t i = 0;

    for (; i + 4 <= AR_N; i += 4) {
        s_ar_o[i]     += w * s_ar_a[i];
        s_ar_o[i + 1] += w * s_ar_a[i + 1];
        s_ar_o[i + 2] += w * s_ar_a[i + 2];
        s_ar_o[i + 3] += w * s_ar_a[i + 3];
    }
    s_ar_sink = s_ar_o[0];
}

/* float -> signed byte: load, convert to int, two clamps, byte store. The
 * quantiser's per-element step, on its own, without the maximum pass. */
static void ar_pack(void)
{
    uint32_t i;

    for (i = 0; i < AR_N; i++)
        s_ar_i[i] = nd_q8(s_ar_a[i] * 0.5f);
    s_ar_sink = (float)s_ar_i[0];
}

/* The division sigmoidf_ ends with, on its own: load, add, divide, store. The
 * gap between this and `scale` is what a float divide costs. */
static void ar_div(void)
{
    uint32_t i;

    for (i = 0; i < AR_N; i++)
        s_ar_o[i] = 1.0f / (1.0f + s_ar_a[i]);
    s_ar_sink = s_ar_o[0];
}

/* One exponential each: the transcendental that silu, the attention gate,
 * softmax and Sinkhorn are all waiting on. */
static void ar_exp(void)
{
    uint32_t i;

    for (i = 0; i < AR_N; i++)
        s_ar_o[i] = nd_expf(s_ar_a[i]);
    s_ar_sink = s_ar_o[0];
}

/* One Sinkhorn logarithm each, on the domain nd_log1n is written for. */
static void ar_log(void)
{
    uint32_t i;

    for (i = 0; i < AR_N; i++)
        s_ar_o[i] = nd_log1n(s_ar_l[i]);
    s_ar_sink = s_ar_o[0];
}

static void arith_probe(void)
{
    static const struct {
        const char *name;
        void (*fn)(void);
        uint32_t passes;
    } V[] = {
        { "fma1",   ar_fma1,   AR_PASSES },
        { "fma2",   ar_fma2,   AR_PASSES },
        { "fma4",   ar_fma4,   AR_PASSES },
        { "fma8",   ar_fma8,   AR_PASSES },
        { "scale",  ar_scale,  AR_PASSES },
        { "axpy",   ar_axpy,   AR_PASSES },
        { "div",    ar_div,    AR_PASSES },
        { "pack",   ar_pack,   AR_PASSES },
        { "exp",    ar_exp,    AR_TCUSTOM },
        { "log",    ar_log,    AR_TCUSTOM },
    };
    size_t k;
    uint32_t i;

    s_ar_a = (float *)heap_caps_aligned_alloc(64, AR_N * sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    s_ar_b = (float *)heap_caps_aligned_alloc(64, AR_N * sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    s_ar_o = (float *)heap_caps_aligned_alloc(64, AR_N * sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    s_ar_l = (float *)heap_caps_aligned_alloc(64, AR_N * sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    s_ar_i = (int8_t *)heap_caps_aligned_alloc(64, AR_N, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!s_ar_a || !s_ar_b || !s_ar_o || !s_ar_l || !s_ar_i) {
        printf("ERR arith_alloc\n");
        heap_caps_free(s_ar_a); heap_caps_free(s_ar_b);
        heap_caps_free(s_ar_o); heap_caps_free(s_ar_l);
        heap_caps_free(s_ar_i);
        return;
    }
    for (i = 0; i < AR_N; i++) {
        uint32_t s = i * 2654435761u;
        s_ar_a[i] = (float)((int)(s ^ (s >> 11)) % 2000) / 1000.0f - 1.0f;
        s_ar_b[i] = (float)((int)(s ^ (s >> 7)) % 2000) / 1000.0f - 1.0f;
        s_ar_l[i] = 1.37f + 0.61f * (float)(i % 10);   /* in nd_log1n's domain */
        s_ar_o[i] = 0.0f;
    }

    printf("EVT arith n=%u buffer=internal-RAM warm\n", (unsigned)AR_N);
    for (k = 0; k < sizeof(V) / sizeof(V[0]); k++) {
        double us;
        int64_t t0;
        uint32_t p;

        V[k].fn();                       /* warm the caches and the branch predictor */
        t0 = esp_timer_get_time();
        for (p = 0; p < V[k].passes; p++)
            V[k].fn();
        us = (double)(esp_timer_get_time() - t0) / (double)V[k].passes;
        printf("EVT arith %-6s us/pass=%9.3f ns/element=%6.2f cyc/element=%5.2f\n",
               V[k].name, us, us * 1000.0 / (double)AR_N,
               us * 1e-6 * 400e6 / (double)AR_N);
        fflush(stdout);
    }
    printf("EVT arith sink=%g\n", (double)s_ar_sink);

    heap_caps_free(s_ar_a); heap_caps_free(s_ar_b);
    heap_caps_free(s_ar_o); heap_caps_free(s_ar_l);
    heap_caps_free(s_ar_i);
    s_ar_a = s_ar_b = s_ar_o = s_ar_l = NULL;
    s_ar_i = NULL;
}

/* ------------------------------------------------- each stage against itself
 *
 * The profile prices a stage inside a token. This prices the same function, on
 * the same buffers, running alone and warm. The difference between the two is
 * what the rest of the token does to it - evicted lines, branch predictors
 * thrashed by 27 layers of other code, a second core that is only half used -
 * and that difference is the only part a change could still win back.
 *
 * calls/token is read off the forward pass: rms_unit over the lanes is once a
 * layer (27), zcrms is three a layer plus the final norm (82), q_norm/k_norm
 * and their rope are two a layer (54 each), the two lane-mixing passes are one
 * a layer each, and the Sinkhorn is one a layer.
 */
static void stages_probe(void)
{
    static const struct {
        const char   *name;
        int           stage;
        uint32_t      calls;
        uint32_t      passes;
        const char   *phase;
    } S[] = {
        { "rms2048",  ND_ST_RMS2048,     27u, 400u,  "mix"  },
        { "zcrms",    ND_ST_ZCRMS,       82u, 400u,  "norm" },
        { "zcrmshead",ND_ST_ZCRMS_HEADS, 54u, 600u,  "norm" },
        { "rope",     ND_ST_ROPE,        54u, 600u,  "norm" },
        { "mixfold",  ND_ST_MIX0,        27u, 400u,  "mix"  },
        { "mixblend", ND_ST_MIX1,        27u, 400u,  "mix"  },
        { "sinkhorn", ND_ST_SINK,        27u, 200u,  "gate" },
        { "dot512",   ND_ST_DOT,          0u, 1000u, "-"    },
    };
    size_t k;

    if (!s_model.layer) {
        printf("ERR stages: no model\n");
        return;
    }
    printf("EVT stages cores=%d layers=%u d_model=%u lanes=%u (the same functions the profile times inside a token)\n",
           s_dual ? 2 : 1, (unsigned)s_model.n_layers, (unsigned)s_model.d_model,
           (unsigned)s_model.lanes);
    for (k = 0; k < sizeof(S) / sizeof(S[0]); k++) {
        uint64_t us = nd_model_stage_bench(&s_model, S[k].stage, S[k].passes);
        double   per = (double)us / (double)S[k].passes;

        printf("EVT stage %-10s us/call=%8.3f cyc/call=%9.0f calls/token=%3u "
               "ms/token=%6.2f (in the profile under: %s)\n",
               S[k].name, per, per * 400.0, (unsigned)S[k].calls,
               per * (double)S[k].calls / 1000.0, S[k].phase);
        fflush(stdout);
    }
}

/* ------------------------------------------------ the activation quantiser,
 * priced one instruction-scheme at a time
 *
 * Per group of an activation: find the largest magnitude, then map every element
 * to a signed byte through that scale. Two ways to do the maximum - a compare
 * and a conditional branch, or the FPU's own fmax.s - and two ways to do the
 * rounding - the library's lrintf(), or the FPU conversion written out. Which of
 * these four is fastest is a property of this core, not of the code, and it was
 * measured because a change that removes a library call was expected to be a win
 * and turned out not to be one.
 */
#define QU_GRP    128u
#define QU_INP    2048u
#define QU_PASSES 300u

static void qu_variant(int v, const float *x, int8_t *out)
{
    uint32_t g, j;

    for (g = 0; g < QU_INP / QU_GRP; g++) {
        const float *blk = x + (size_t)g * QU_GRP;
        int8_t      *og  = out + (size_t)g * QU_GRP;
        float        mx, k;

        if (v >> 1 == 2) {                  /* integer bit-pattern max */
            mx = nd_max_abs(blk, QU_GRP);
        } else if (v >> 1 == 1) {           /* picolibc's fmaxf       */
            mx = 0.0f;
            for (j = 0; j < QU_GRP; j++)
                mx = fmaxf(mx, fabsf(blk[j]));
        } else {
            mx = 0.0f;
            for (j = 0; j < QU_GRP; j++) {
                float a = fabsf(blk[j]);
                if (a > mx)
                    mx = a;
            }
        }
        k = 127.0f / mx;
        for (j = 0; j < QU_GRP; j++) {
            float   q = blk[j] * k;
            int32_t i;

            if (v & 1)
                i = nd_rni(q);
            else
                i = (int32_t)lrintf(q);
            if (i > 127)
                i = 127;
            if (i < -127)
                i = -127;
            og[j] = (int8_t)i;
        }
    }
}

static const char *const QU_NAME[6] = {
    "branch+lrint", "branch+fcvt", "fmax+lrint",
    "fmax+fcvt", "intbit+lrint", "intbit+fcvt"
};

static void quant_probe(void)
{
    float  *x = heap_caps_aligned_alloc(64, QU_INP * sizeof(float),
                MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    int8_t *o = heap_caps_aligned_alloc(64, QU_INP, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    int8_t *ref = malloc(QU_INP);
    uint32_t i, v;

    if (!x || !o || !ref) {
        printf("ERR quant_alloc\n");
        free(ref);
        heap_caps_free(x); heap_caps_free(o);
        return;
    }
    for (i = 0; i < QU_INP; i++) {
        uint32_t s = i * 2246822219u;
        s ^= s >> 13; s *= 3266489917u; s ^= s >> 16;
        x[i] = ((float)(int32_t)s) / 2147483648.0f * 6.0f;
    }

    for (v = 0; v < 6; v++) {
        int64_t  t0 = esp_timer_get_time();
        uint32_t p, diff = 0;
        double   us;

        for (p = 0; p < QU_PASSES; p++)
            qu_variant((int)v, x, o);
        us = (double)(esp_timer_get_time() - t0) / (double)QU_PASSES;

        if (v == 0)
            memcpy(ref, o, QU_INP);
        for (i = 0; i < QU_INP; i++)
            diff += (o[i] != ref[i]) ? 1u : 0u;

        printf("EVT quant %-13s us/pass=%8.2f ns/element=%6.2f cyc/element=%5.2f "
               "vs_first differing=%u\n",
               QU_NAME[v], us, us * 1000.0 / QU_INP,
               us * 1e-6 * 400e6 / QU_INP, (unsigned)diff);
        fflush(stdout);
    }

    free(ref);
    heap_caps_free(x); heap_caps_free(o);
}

/* -------------------------------------------------- the Sinkhorn logarithm

 * The mHC Sinkhorn takes 4320 logarithms a token, each of a value in [1,8], and
 * the iteration is ill-conditioned enough that the choice of logarithm shows up
 * in the self-test confidence: on the three self-test queries, this series and
 * libm's logf produce the same tokens with confidences 7e-4 apart. What is being
 * measured here is the only thing that can decide between them - cycles per call,
 * and error against a double-precision reference on the interval actually used. */
#define LG_N      512
#define LG_PASSES 400u

static volatile float lg_sink;

static void log_probe(void)
{
    static float x[LG_N];
    uint32_t i, p;
    double   err[2];
    int      v;

    for (i = 0; i < LG_N; i++)
        x[i] = 1.0f + 7.0f * ((double)i / (double)(LG_N - 1));

    for (v = 0; v < 2; v++) {
        int64_t t0 = esp_timer_get_time();
        float   acc = 0.0f;

        err[v] = 0.0;
        for (p = 0; p < LG_PASSES; p++)
            for (i = 0; i < LG_N; i++)
                acc += v ? nd_log1n(x[i]) : logf(x[i]);
        lg_sink = acc;

        for (i = 0; i < LG_N; i++) {
            double want = log((double)x[i]);
            double got  = v ? (double)nd_log1n(x[i]) : (double)logf(x[i]);
            double d    = fabs(got - want);
            if (d > err[v])
                err[v] = d;
        }

        printf("EVT log %-9s calls=%u ns/call=%7.2f cyc/call=%6.2f "
               "max_abs_err_vs_double=%.3e\n",
               v ? "nd_log1n" : "logf", (unsigned)(LG_N * LG_PASSES),
               (double)(esp_timer_get_time() - t0) * 1000.0 / (double)(LG_N * LG_PASSES),
               (double)(esp_timer_get_time() - t0) * 1e-6 * 400e6 / (double)(LG_N * LG_PASSES),
               err[v]);
        fflush(stdout);
    }
}

static void micro_run(void)
{
    static const struct {
        const char *tag;
        uint32_t    rows, cols;
        int         quad;
        int         cold;
    } CASES[] = {
        { "512x512", 512, 512, 1, 0 },   /* q/gate/out projections, mHC in_pad    */
        { "256x512", 256, 512, 0, 0 },   /* k/v projections: 4 heads x 64 rows     */
        /* 1024 rows x 2048 = 528 KiB of weights, four times the L2, so every
         * packed row is a miss the way they are in the model. The 512x512 case
         * fits in the cache and its cycles per weight are not what a token
         * actually pays. */
        { "1024x2048", 1024, 2048, 0, 1 },
    };
    size_t c;
    int save_mode = nd_cq_int_mode, save_pie = nd_cq_int_pie;

    /* The cases below switch kernels through the engine's own globals; without
     * this the last case measured would also be the one the next `!bench` runs. */
    micro_sync();

    /* First, because the cases below run for minutes and this one is what a
     * decision about the matvec's float tail needs. */
    micro_mask_split();
#ifdef ND_HAVE_PIE
    micro_pie();
    micro_mask_probe();
    micro_w8_probe();
    micro_w8_gemv();
    micro_attn();
#endif
    for (c = 0; c < sizeof(CASES) / sizeof(CASES[0]); c++) {
        micro_t m;
        if (!micro_prep(&m, CASES[c].rows, CASES[c].cols, CASES[c].quad))
            continue;
        if (CASES[c].cold) {
#ifdef ND_HAVE_PIE
            micro_case(&m, "mask_c",   1, 3);
            micro_case(&m, "mask_pie", 1, 4);
            micro_case(&m, "mask_fl",  1, 5);
            micro_case(&m, "mask_pf",  1, 6);
            micro_case(&m, "mask_pie", 2, 4);
            micro_case(&m, "mask_fl",  2, 5);
            micro_case(&m, "mask_pf",  2, 6);
#endif
            micro_stream(&m);
            micro_free(&m);
            continue;
        }
        if (m.quad)
            micro_builds(&m);
        micro_case(&m, "wide",   1, 0);
        micro_case(&m, "narrow", 1, 1);
        if (m.quad)
            micro_case(&m, "quad", 1, 2);
        micro_case(&m, "mask_c", 1, 3);
#ifdef ND_HAVE_PIE
        micro_case(&m, "mask_pie", 1, 4);
        micro_case(&m, "mask_fl",  1, 5);
        micro_case(&m, "mask_pf",  1, 6);
        micro_case(&m, "mask_pie", 2, 4);
        micro_case(&m, "mask_fl",  2, 5);
        micro_case(&m, "mask_pf",  2, 6);
#endif
        micro_case(&m, "wide",   2, 0);
        micro_case(&m, "narrow", 2, 1);
        if (m.quad)
            micro_case(&m, "quad", 2, 2);
        micro_stream(&m);
        micro_free(&m);
    }
    nd_cq_int_mode = save_mode;
    nd_cq_int_pie  = save_pie;
}

/* Print what this build's C library returns for the expressions the engine
 * borrows from it. The same list printed by the PC harness (`needle_host
 * --libm`) is the comparison: the engine's own math is the same code on both,
 * so anywhere the two differ is a library difference, and a library difference
 * in the rotary tables or a norm scale is exactly the kind of thing that shows
 * up as a PC/board difference in the model's reported confidence. */
static void libm_probe(void)
{
    static const uint32_t POS[] = { 1u, 20u, 105u, 130u };   /* real positions */
    uint32_t fp[ND_FP_COUNT];
    uint32_t rp[1 + 2 * (sizeof(POS) / sizeof(POS[0]))];
    int      i;

    nd_libm_fingerprint(fp, 1.0e-20f);
    printf("EVT libm side=board\n");
    for (i = 0; i < ND_FP_COUNT; i++)
        printf("EVT libm %-26s 0x%08x\n", nd_libm_fp_names[i], (unsigned)fp[i]);

    if (s_model.layer) {
        size_t k;

        nd_rope_fingerprint(&s_model, POS,
                            (uint32_t)(sizeof(POS) / sizeof(POS[0])), rp);
        printf("EVT rope theta=%g head_dim=%u half=%u\n",
               (double)s_model.c.h.rope_theta, (unsigned)s_model.c.h.head_dim,
               (unsigned)(s_model.c.h.head_dim / 2));
        printf("EVT rope inv_table_xor             0x%08x\n", (unsigned)rp[0]);
        for (k = 0; k < sizeof(POS) / sizeof(POS[0]); k++)
            printf("EVT rope cos@pos=%-4u 0x%08x   sin@pos=%-4u 0x%08x\n",
                   (unsigned)POS[k], (unsigned)rp[1 + 2 * k],
                   (unsigned)POS[k], (unsigned)rp[2 + 2 * k]);
    } else {
        printf("EVT rope skipped: no model loaded\n");
    }
    fflush(stdout);
}

/* ---------------------------------------------------------- DMA staging probe
 *
 * The next structural idea on this board is not another kernel. It is stopping
 * the cores from being the thing that pulls weights out of PSRAM: a token reads
 * 8.85 MB of 2-bit weights plus 3.5 MB of KV cache, and the cores pay ~0.85
 * core-cycles per weight because each access is a cache fill - three times the
 * cost the same kernel shows when its weights happen to be in cache. ESP32-P4
 * has copy engines for exactly this (AHB-GDMA, AXI-GDMA and a 2D-DMA), and
 * esp_async_memcpy() drives them: copy the next tensor slice into internal RAM
 * while the math runs on the previous one, then read from internal RAM.
 *
 * Four numbers decide whether that is worth building, and no datasheet gives
 * their interaction: how fast the copy engine runs alone; how much of it survives
 * while both cores are busy (it shares the memory system they are using); what a
 * core pays to read the staged copy; and what the CPU's own memcpy costs, which
 * is the thing being replaced. `!dma` measures all four. */

static volatile int s_dma_n;

static bool dma_count_cb(async_memcpy_handle_t h, async_memcpy_event_t *e, void *arg)
{
    (void)h; (void)e; (void)arg;
    s_dma_n++;
    return false;
}

/* Submit, allowing for the driver's backlog being full. */
static bool dma_submit(async_memcpy_handle_t h, void *dst, void *src, size_t n)
{
    int try;

    for (try = 0; try < 100000; try++) {
        if (esp_async_memcpy(h, dst, src, n, dma_count_cb, NULL) == ESP_OK)
            return true;
        esp_rom_delay_us(2);
    }
    printf("ERR dma submit failed after %d tries\n", try);
    return false;
}

static bool dma_wait(int target)
{
    int64_t t0 = esp_timer_get_time();

    while (s_dma_n < target) {
        if (esp_timer_get_time() - t0 > 5000000) {
            printf("ERR dma wait timeout %d/%d\n", s_dma_n, target);
            return false;
        }
    }
    return true;
}

/* Busy work for both cores: a fixed amount of float FMA over internal RAM, with
 * no memory traffic of its own, so a DMA running next to it is the only thing
 * that can slow it down. 500 iterations is ~23 ms on two cores. */
#define DMA_BUSY_N     4096u
#define DMA_BUSY_ITERS 500u

typedef struct {
    float       *a;
    const float *b;
    uint32_t     iters;
} busy_ctx;

static void busy_rows(void *vc, uint32_t i0, uint32_t i1)
{
    const busy_ctx *c = (const busy_ctx *)vc;
    uint32_t        r, i;

    for (r = 0; r < c->iters; r++)
        for (i = i0; i < i1; i++)
            c->a[i] += c->b[i] * 1.000001f;
}

/* The copy engines this chip has, in the order the driver would pick them.
 * esp_async_memcpy_install() chooses AHB-GDMA here, which is the low-performance
 * bus, so each backend gets named and measured on its own. */
static const char *const DMA_BACKEND_NAMES[] = { "ahb_gdma", "axi_gdma", "default" };
#define DMA_BACKENDS ((int)(sizeof(DMA_BACKEND_NAMES) / sizeof(DMA_BACKEND_NAMES[0])))

static esp_err_t dma_install(const char *which, const async_memcpy_config_t *cfg,
                            async_memcpy_handle_t *h)
{
#if SOC_HAS(AHB_GDMA)
    if (!strcmp(which, "ahb_gdma"))
        return esp_async_memcpy_install_gdma_ahb(cfg, h);
#endif
#if SOC_HAS(AXI_GDMA)
    if (!strcmp(which, "axi_gdma"))
        return esp_async_memcpy_install_gdma_axi(cfg, h);
#endif
    (void)which;
    return esp_async_memcpy_install(cfg, h);
}

static void dma_probe(void)
{
    static const size_t CHUNKS[] = { 16384, 65536 };
    const size_t SRCB = 512u * 1024u, DSTB = 131072u;
    uint8_t     *src = (uint8_t *)heap_caps_malloc(SRCB, MALLOC_CAP_SPIRAM);
    uint8_t     *src2 = (uint8_t *)heap_caps_malloc(SRCB, MALLOC_CAP_SPIRAM);
    uint8_t     *dst = (uint8_t *)heap_caps_malloc(DSTB, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    float       *ba  = (float *)heap_caps_malloc(DMA_BUSY_N * sizeof(float), MALLOC_CAP_INTERNAL);
    float       *bb  = (float *)heap_caps_malloc(DMA_BUSY_N * sizeof(float), MALLOC_CAP_INTERNAL);
    size_t       ci;
    int          k, n;

    if (!src || !src2 || !dst || !ba || !bb) {
        printf("ERR dma probe: allocation failed (src=%p dst=%p)\n",
               (void *)src, (void *)dst);
        goto out;
    }
    memset(src, 0x5a, SRCB);
    memset(src2, 0xa5, SRCB);
    for (n = 0; n < (int)DMA_BUSY_N; n++) {
        ba[n] = 0.0f;
        bb[n] = 1.0f;
    }

    printf("EVT dma caps ahb_gdma=%d axi_gdma=%d dma2d=%d etm=%d\n",
           SOC_AHB_GDMA_SUPPORTED, SOC_AXI_GDMA_SUPPORTED, SOC_DMA2D_SUPPORTED,
           SOC_ETM_SUPPORTED);

    /* Each backend the driver can use on this chip, measured separately: the
     * default install picks AHB-GDMA, which is on the low-performance bus. */
    for (int b = 0; b < DMA_BACKENDS; b++) {
        async_memcpy_handle_t h = NULL;
        async_memcpy_config_t cfg = ASYNC_MEMCPY_DEFAULT_CONFIG();
        esp_err_t err;

        cfg.backlog = 8;
        cfg.dma_burst_size = 64;
        err = dma_install(DMA_BACKEND_NAMES[b], &cfg, &h);
        if (err != ESP_OK) {
            printf("EVT dma backend %-9s install failed %d\n", DMA_BACKEND_NAMES[b], (int)err);
            continue;
        }
        printf("EVT dma backend %s ok\n", DMA_BACKEND_NAMES[b]);

        for (ci = 0; ci < sizeof(CHUNKS) / sizeof(CHUNKS[0]); ci++) {
            size_t  chunk  = CHUNKS[ci];
            int     copies = (int)(SRCB / chunk);
            int64_t t0;
            double  ms;

            s_dma_n = 0;
            t0 = esp_timer_get_time();
            for (k = 0; k < copies; k++)
                if (!dma_submit(h, dst, src + (size_t)k * chunk, chunk))
                    goto next_backend;
            if (!dma_wait(copies))
                goto next_backend;
            ms = (esp_timer_get_time() - t0) / 1000.0;
            printf("EVT dma alone      chunk=%7u copies=%4d bytes=%7u ms=%8.1f MB/s=%6.1f\n",
                   (unsigned)chunk, copies, (unsigned)SRCB, ms, SRCB / 1e6 / (ms / 1000.0));
        }

        /* The question the staged design actually asks: with everything already
         * queued, how many bytes does the copy engine move while the cores are
         * computing at full rate, and does the computing slow down? The model
         * consumes 8.85 MB of weights per 37 ms of matvec, i.e. ~240 MB/s; a
         * background copier that cannot reach that rate cannot feed the math. */
        {
            busy_ctx bc = { ba, bb, DMA_BUSY_ITERS };
            int       copies = 64;
            size_t    chunk  = 65536;
            double    solo, both, wait_ms, rate_load;
            int       done_at_compute;
            int64_t   t0, t1, t2;

            cfg.backlog = (uint32_t)copies;
            esp_async_memcpy_uninstall(h);
            h = NULL;
            if (dma_install(DMA_BACKEND_NAMES[b], &cfg, &h) != ESP_OK)
                goto next_backend;

            t0 = esp_timer_get_time();
            rows_dual_core(busy_rows, &bc, DMA_BUSY_N);
            solo = (esp_timer_get_time() - t0) / 1000.0;

            s_dma_n = 0;
            t0 = esp_timer_get_time();
            for (k = 0; k < copies; k++)
                if (!dma_submit(h, dst, src + (size_t)(k % 8) * chunk, chunk))
                    goto next_backend;
            t1 = esp_timer_get_time();
            rows_dual_core(busy_rows, &bc, DMA_BUSY_N);
            t2 = esp_timer_get_time();
            done_at_compute = s_dma_n;
            if (!dma_wait(copies))
                goto next_backend;
            wait_ms = (esp_timer_get_time() - t2) / 1000.0;
            both      = (t2 - t1) / 1000.0;
            rate_load = (double)(done_at_compute * chunk) / 1e6 / (both / 1000.0);
            printf("EVT dma compute_solo ms=%8.1f  compute_with_dma ms=%8.1f penalty=%5.1f%%\n",
                   solo, both, 100.0 * (both - solo) / solo);
            printf("EVT dma under_load   copied=%7u in ms=%8.1f -> MB/s=%6.1f  "
                   "still_pending_after_compute ms=%8.1f  total_ms=%8.1f\n",
                   (unsigned)(done_at_compute * chunk), both, rate_load, wait_ms,
                   (double)(esp_timer_get_time() - t0) / 1000.0);
        }

next_backend:
        if (h)
            esp_async_memcpy_uninstall(h);
    }

    /* What the CPU would spend doing the same copy itself. */
    {
        int64_t t0 = esp_timer_get_time();

        for (k = 0; k < (int)(SRCB / 65536); k++)
            memcpy(dst, src + (size_t)k * 65536, 65536);
        double ms = (esp_timer_get_time() - t0) / 1000.0;
        printf("EVT dma cpu_memcpy      chunk=  65536 bytes=%7u ms=%8.1f MB/s=%6.1f\n",
               (unsigned)SRCB, ms, SRCB / 1e6 / (ms / 1000.0));
    }

    /* Several copy engines at once. The AXI GDMA has four transmit channels, and
     * a single core's cache-fill stream is already faster than one DMA channel,
     * so a staged design only wins if parallel channels add up. Each channel gets
     * its own 128 KiB slice of the source and its own 32 KiB destination. */
    {
        async_memcpy_handle_t multi[4];
        int                   nch = 0;

        for (k = 0; k < 4; k++) {
            async_memcpy_config_t cfg = ASYNC_MEMCPY_DEFAULT_CONFIG();

            multi[k] = NULL;
            cfg.backlog = 16;
            cfg.dma_burst_size = 64;
            if (dma_install("axi_gdma", &cfg, &multi[k]) == ESP_OK)
                nch++;
            else
                break;
        }
        for (int trial = 1; trial <= nch; trial++) {
            int       copies = 8;                 /* per channel: 8 x 32 KiB = 256 KiB */
            size_t    chunk  = 32768;
            int64_t   t0;
            double    ms;

            s_dma_n = 0;
            t0 = esp_timer_get_time();
            for (k = 0; k < copies * trial; k++) {
                int ch = k % trial;

                if (!dma_submit(multi[ch], dst + (size_t)ch * chunk,
                                src + (size_t)ch * 131072u
                                    + (size_t)((k / trial) & 3) * chunk,
                                chunk))
                    break;
            }
            if (!dma_wait(copies * trial))
                break;
            ms = (esp_timer_get_time() - t0) / 1000.0;
            printf("EVT dma channels=%d bytes=%7u ms=%8.1f aggregate_MBps=%6.1f\n",
                   trial, (unsigned)(copies * trial * chunk), ms,
                   (double)(copies * trial * chunk) / 1e6 / (ms / 1000.0));
        }
        for (k = 0; k < nch; k++)
            if (multi[k])
                esp_async_memcpy_uninstall(multi[k]);

        /* Bus headroom, which is the number the whole staged design turns on:
         * one core streaming weights straight out of PSRAM while two copy engines
         * run next to it. If the two together deliver more than either alone, the
         * copy engines have traffic they can take off the cores; if not, the bus
         * is the wall and changing who asks for the bytes changes nothing. */
        {
            async_memcpy_handle_t h1 = NULL, h2 = NULL;
            async_memcpy_config_t cfg = ASYNC_MEMCPY_DEFAULT_CONFIG();
            int       copies = 8;                        /* 2 x 8 x 64 KiB = 1 MiB,
                                   out of a 256 KiB window the cores are not using */
            size_t    chunk  = 65536;
            const uint32_t *p32 = (const uint32_t *)(void *)src2;   /* a different
                                   region, so the cores and the copy engines are not
                                   chasing the same cache lines */
            uint32_t  acc = 0;
            int64_t   t0, t1;
            double    cpu_ms, total_ms;

            cfg.backlog = 16;
            cfg.dma_burst_size = 64;
            if (dma_install("axi_gdma", &cfg, &h1) != ESP_OK)
                h1 = NULL;
            if (dma_install("axi_gdma", &cfg, &h2) != ESP_OK)
                h2 = NULL;
            if (h1 && h2) {
                s_dma_n = 0;
                t0 = esp_timer_get_time();
                for (k = 0; k < copies; k++) {
                    async_memcpy_handle_t h = (k & 1) ? h2 : h1;

                    if (!dma_submit(h, dst + (size_t)(k & 1) * chunk,
                                    src + (size_t)((k >> 1) & 3) * chunk, chunk))
                        break;
                }
                for (k = 0; k < 8; k++)
                    for (n = 0; n < (int)(SRCB / 4); n++)
                        acc += p32[n];
                t1 = esp_timer_get_time();
                cpu_ms = (t1 - t0) / 1000.0;
                if (dma_wait(copies)) {
                    total_ms = (esp_timer_get_time() - t0) / 1000.0;
                    printf("EVT dma mixed cpu_read   bytes=%7u ms=%8.1f MB/s=%6.1f crc=%08x\n",
                           (unsigned)(8 * SRCB), cpu_ms, (double)(8 * SRCB) / 1e6 / (cpu_ms / 1000.0),
                           (unsigned)acc);
                    printf("EVT dma mixed dma_copy   bytes=%7u ms=%8.1f MB/s=%6.1f  "
                           "aggregate_MBps=%6.1f\n",
                           (unsigned)(copies * chunk), total_ms,
                           (double)(copies * chunk) / 1e6 / (total_ms / 1000.0),
                           ((double)(8 * SRCB) / 1e6 / (cpu_ms / 1000.0)) +
                           ((double)(copies * chunk) / 1e6 / (total_ms / 1000.0)));
                }
            }
            if (h1)
                esp_async_memcpy_uninstall(h1);
            if (h2)
                esp_async_memcpy_uninstall(h2);
        }
    }

    /* What a core pays to read the staged copy out of internal RAM. */
    {
        const uint32_t *p = (const uint32_t *)(void *)dst;
        size_t words = DSTB / 4;
        uint32_t acc = 0;
        int64_t  t0 = esp_timer_get_time();

        for (k = 0; k < 64; k++)
            for (n = 0; n < (int)words; n++)
                acc += p[n];
        double ms = (esp_timer_get_time() - t0) / 1000.0;
        printf("EVT dma sram_read       bytes=%7u ms=%8.1f MB/s=%6.1f crc=%08x\n",
               (unsigned)(DSTB * 64), ms, (double)(DSTB * 64) / 1e6 / (ms / 1000.0),
               (unsigned)acc);
    }

out:
    heap_caps_free(src);
    heap_caps_free(src2);
    heap_caps_free(dst);
    heap_caps_free(ba);
    heap_caps_free(bb);
    fflush(stdout);
}

/* The primed tool prefix as token ids. Every conversation a lane holds starts
 * with these, and a request that is not continuing an existing one is replayed
 * from the end of them (which is what the snapshot restores). */
static uint32_t s_prefix_ids[PREFIX_MAX];
static uint32_t s_prefix_n;

/* Prime the tool-schema prefix once per boot and freeze it as a snapshot, so a
 * request only pays for its own tokens. The state this produces is exportable -
 * nd_model_state_save()/load() in the engine, exercised by `needle_host --state`
 * - but storing it off-RAM is not available on this board: the TF card sits on
 * the same SDMMC controller that ESP-Hosted drives the ESP32-C6 radio over, and
 * a second slot is refused (see docs/benchmarks.md, "one controller, two
 * consumers"). Priming therefore stays a boot cost: 105 tokens at the prefill
 * rate, ~10.2 s, measured in every capture. */
static int prime_prefix(void)
{
    uint32_t       *ids = s_prefix_ids;
    static char     pre[2048];
    int64_t         t0 = esp_timer_get_time();
    int             n;

    snprintf(pre, sizeof(pre), "<|im_start|>user\n<tools>%s</tools>", TOOLS_JSON);

    nd_model_reset(&s_model);
    ids[0] = ND_BOS_ID;
    n = nd_tok_encode(&s_model.tok, pre, strlen(pre), ids + 1, PREFIX_MAX - 1);
    if (n < 0) {
        printf("ERR prefix_too_long\n");
        return -1;
    }
    n += 1;
    s_prefix_n = (uint32_t)n;
    for (int i = 0; i < n; i++) {
        nd_model_step_hidden(&s_model, ids[i]);
        if ((i + 1) % 16 == 0 || i + 1 == n) {
            double el = (esp_timer_get_time() - t0) / 1e6;
            printf("EVT priming %d/%d eta=%.0fs\n", i + 1, n,
                   el / (i + 1) * (n - i - 1));
            fflush(stdout);
        }
    }
    if (nd_model_snapshot(&s_model) != 0) {
        printf("ERR snapshot\n");
        return -1;
    }
    printf("EVT prefix tokens=%d ms=%.0f sink=%u cached=on\n", n,
           (esp_timer_get_time() - t0) / 1000.0, (unsigned)s_model.n_sink);
    fflush(stdout);
    return n;
}

/* The ids of an answer belong to the conversation the next request may continue
 * from, so they are kept in the same array. If it fills up, nothing is
 * remembered: a short record must never be mistaken for the whole sequence. */
static void conv_add(nd_session *sx, uint32_t id)
{
    if (!sx->n_conv)
        return;
    if (sx->n_conv >= CONV_MAX) {
        sx->n_conv = 0;
        return;
    }
    sx->conv[sx->n_conv++] = id;
}

/* Why a request was answered from the tool prefix instead of from what the lane
 * already decoded. The first four are about the conversation; the last one means
 * something else has been using this model since the last request. */
static const char *const s_conv_why[] = {
    "used", "first_request", "ids_changed", "nothing_new", "state_moved",
    "forced_cold"
};

/* Whether the serial log explains a conversation it did not reuse (how far the
 * tokens stopped matching, and what a quoted answer differs in). On by default:
 * it is the only way to tell "reuse missed" from "reuse was wrong", and it is
 * one line per request. `!conv 0` turns it off. */
static int s_conv_debug = 1;

/* Render one turn into the chat text the model was primed to read, and encode
 * it. The first turn continues the primed `<|im_start|>user\n<tools>…</tools>`
 * block; every later turn closes the block the model is standing in and opens a
 * new one. Encoding a turn on its own is what lets the same text give the same
 * ids in the next request. */
static int turn_text(nd_session *sx, int first, const nd_turn *tv,
                     uint32_t *out, uint32_t cap)
{
    char *suf = sx->suf;
    int need;

    /* The chat text around a turn is fixed; only the turn's own words are
     * unknown in advance. A turn whose text does not fit is an error, not a
     * prompt with its tail cut off: the caller can see which one it sent. */
    if (strlen(tv->text) > SESS_TEXT_MAX)
        return -1;

    if (first)
        need = snprintf(suf, SESS_SUF_MAX, "\n%s<|im_end|>\n<|im_start|>assistant\n", tv->text);
    else
        need = snprintf(suf, SESS_SUF_MAX,
                        "<|im_end|>\n<|im_start|>%s\n%s<|im_end|>\n<|im_start|>assistant\n",
                        (tv->role && strcmp(tv->role, "assistant") == 0) ? "assistant" : "user",
                        tv->text);
    if (need < 0 || need >= SESS_SUF_MAX)
        return -1;
    return nd_tok_encode_ex(&sx->m->tok, suf, strlen(suf), out, cap, 0);
}

/* One request end to end in one session.
 *
 * A request with one user turn rewinds to that session's copy of the primed tool
 * prefix and pays for its own tokens. A request that carries the turns before it
 * is a conversation: a session keeps the ids it has already fed, so each new turn
 * pays only for what is new. Continuing from them is allowed when those ids are a
 * prefix of what this request asks for and the model is still standing where they
 * end - a benchmark, another conversation, or a rewritten assistant turn moves one
 * of those, and the request then replays from the tool prefix instead.
 *
 * `verbose` is what the console shows; the HTTP server calls the same function
 * with it off and reads the counters back instead. */
static bool              s_model_ready;

static bool generate_reply(nd_session *sx, const nd_turn *tv, int ntv,
                           char *out, size_t out_cap,
                           int max_new, int verbose, uint32_t *prefill_out,
                           uint32_t *decode_out, double *pre_ms_out, double *dec_ms_out,
                           float *conf_out, uint32_t *cached_out,
                           engine_token_cb on_token, void *on_token_ud)
{
    nd_model   *m     = sx->m;
    uint32_t   *cand  = sx->cand;
    uint32_t   *conv  = sx->conv;
    nd_sampler  smp;
    const float *lg = NULL;
    uint32_t    produced = 0, w = 0, n = 0, start, fed;
    int64_t     t0;
    double      pre_ms = 0.0, dec_ms = 0.0;
    int         t, spliced = 0, stopped = 0;

    out[0] = '\0';
    if (max_new < 1)
        max_new = 1;
    if (max_new > MAX_NEW)
        max_new = MAX_NEW;
    if (cached_out)
        *cached_out = 0;
    if (!s_prefix_n || ntv < 1) {
        if (verbose)
            printf("ERR no_prefix\n");
        return false;
    }

    /* Room for the answer in the same array, since the ids of an answer are part
     * of the conversation the next request may continue from. */
    n = s_prefix_n;
    memcpy(cand, s_prefix_ids, sizeof(uint32_t) * n);
    for (t = 0; t < ntv; t++) {
        uint32_t room;
        int is_asst = tv[t].role && strcmp(tv[t].role, "assistant") == 0;
        int got;

        if (n + (uint32_t)MAX_NEW + 8 >= CONV_MAX) {
            if (verbose)
                printf("ERR prompt_too_long\n");
            return false;
        }
        room = CONV_MAX - n - (uint32_t)MAX_NEW - 8;

        if (is_asst && sx->ans_end > sx->ans_start) {
            const char *a = sx->ans_text, *b = tv[t].text;
            int d = 0;

            while (a[d] && b[d] && a[d] == b[d])
                d++;
            if ((a[d] || b[d]) && s_conv_debug)
                printf("EVT conv_answer session=%d kept=%u sent=%u differ_at=%d "
                       "kept=%02x sent=%02x\n", (int)(sx - s_sess),
                       (unsigned)strlen(a), (unsigned)strlen(b), d,
                       (unsigned)(unsigned char)a[d], (unsigned)(unsigned char)b[d]);
        }
        /* An assistant turn this lane wrote: ask for the ids that wrote it.
         * Re-encoding the answer as text is not guaranteed to split it the same
         * way, and the ids the model actually saw are the thing a continuation
         * has to line up with. The text has to match exactly for this, which is
         * what makes a rewritten answer fall back to decoding it instead. */
        if (is_asst && sx->ans_end > sx->ans_start &&
            sx->ans_end - sx->ans_start <= room &&
            strcmp(tv[t].text, sx->ans_text) == 0) {
            memcpy(cand + n, conv + sx->ans_start,
                   sizeof(uint32_t) * (sx->ans_end - sx->ans_start));
            n += sx->ans_end - sx->ans_start;
            spliced = 1;
            continue;
        }
        got = turn_text(sx, t == 0, &tv[t], cand + n, room);
        if (got < 0) {
            if (verbose)
                printf("ERR prompt_too_long\n");
            return false;
        }
        n += (uint32_t)got;
    }

    nd_sampler_init(&smp, &m->tok, &s_grammar);

    /* Three things have to line up to continue from the tokens this lane already
     * fed: what it fed has to be the start of what is being asked now, the model
     * has to still be standing where those tokens end, and there has to be
     * something new to add. The middle one is what a benchmark or another
     * conversation moves, so it is checked rather than assumed. */
    {
        uint32_t had = sx->n_conv, lcp = 0;
        int      why;

        while (lcp < had && lcp < n && conv[lcp] == cand[lcp])
            lcp++;
        if (!had)                    why = 1;
        else if (lcp < had)          why = 2;
        else if (had >= n)           why = 3;
        else if (sx->conv_force_cold) why = 5;
        else if (m->pos != sx->conv_pos || m->eg_pos != sx->conv_egpos ||
                 memcmp(m->hist, sx->conv_hist, sizeof(m->hist)) != 0) why = 4;
        else                         why = 0;

        if (why == 0) {
            /* The pool that scores an answer belongs to one answer, so it goes
             * back to the snapshot. The tokens decoded so far do not. */
            start = had;
            nd_model_rewind_conf(m);
        } else {
            nd_model_rewind(m);
            start = s_prefix_n;
        }
        memcpy(conv, cand, sizeof(uint32_t) * n);
        sx->n_conv = n;
        fed = n - start;
        sx->conv_reason = why;
        sx->conv_matched = lcp;
        sx->conv_had = had;
    }

    t0 = esp_timer_get_time();
    for (uint32_t i = start; i < n; i++)
        lg = nd_model_step_hidden(m, conv[i]);
    pre_ms = (esp_timer_get_time() - t0) / 1000.0;
    if (verbose) {
        printf("EVT prefill tokens=%u ms=%.0f tps=%.2f\n", (unsigned)fed, pre_ms,
               (double)fed / (pre_ms / 1000.0));
        fflush(stdout);
    }
    if (!sx->conv_reason)
        printf("EVT conv session=%d prompt=%u cached=%u prefill=%u ms=%.0f spliced=%d\n",
               (int)(sx - s_sess), (unsigned)(n - s_prefix_n),
               (unsigned)(start - s_prefix_n), (unsigned)fed, pre_ms, spliced);
    else
        printf("EVT conv session=%d prompt=%u cached=0 prefill=%u ms=%.0f "
               "reason=%s matched=%u/%u spliced=%d\n",
               (int)(sx - s_sess), (unsigned)(n - s_prefix_n), (unsigned)fed, pre_ms,
               s_conv_why[sx->conv_reason], (unsigned)sx->conv_matched,
               (unsigned)sx->conv_had, spliced);
    fflush(stdout);
    if (!lg) {
        if (verbose)
            printf("ERR empty_prompt\n");
        return false;
    }
    if (prefill_out)
        *prefill_out = n - s_prefix_n;
    if (cached_out)
        *cached_out = start - s_prefix_n;
    if (pre_ms_out)
        *pre_ms_out = pre_ms;

    if (!s_show_think) {
        uint32_t forced[8], nf = 0, fi, tmp[4];
        forced[nf++] = ND_THINK_START_ID;
        forced[nf++] = ND_THINK_END_ID;
        int tn = nd_tok_encode_ex(&m->tok, "\n", 1, tmp, 4, 0);
        for (fi = 0; fi < (uint32_t)tn; fi++)
            forced[nf++] = tmp[fi];
        forced[nf++] = ND_TOOL_CALL_START_ID;
        for (fi = 0; fi < nf; fi++) {
            char pc[128];
            nd_sample_accept(&smp, forced[fi]);
            nd_tok_decode_ex(&m->tok, &forced[fi], 1, pc, sizeof(pc), 0);
            if (w + strlen(pc) < out_cap - 1) {
                strcpy(out + w, pc);
                w += strlen(pc);
            }
            lg = nd_model_step_hidden(m, forced[fi]);
            conv_add(sx, forced[fi]);
            if (on_token && !on_token(on_token_ud, pc)) { stopped = 1; break; }
        }
    }

    t0 = esp_timer_get_time();
    for (int i = 0; i < max_new; i++) {
        uint32_t id = nd_sample_hidden(m, &smp, lg);
        char     piece[256];

        if (id == (uint32_t)-1) {
            if (verbose)
                printf("ERR no_legal_token\n");
            break;
        }
        if (id == ND_EOS_ID || id == ND_IM_END_ID)
            break;
        nd_sample_accept(&smp, id);

        nd_tok_decode_ex(&m->tok, &id, 1, piece, sizeof(piece), 0);
        if (verbose) {
            printf("TOK ");
            for (const char *c = piece; *c; c++) {
                if (*c == '\n')
                    printf("\\n");
                else if (*c != '\r')
                    putchar(*c);
            }
            printf("\n");
            fflush(stdout);
        }

        if (w + strlen(piece) < out_cap - 1) {
            strcpy(out + w, piece);
            w += strlen(piece);
        }
        produced++;
        lg = nd_model_step_hidden(m, id);
        conv_add(sx, id);
        if (on_token && !on_token(on_token_ud, piece)) { stopped = 1; break; }
    }
    out[w] = '\0';
    dec_ms = (esp_timer_get_time() - t0) / 1000.0;
    if (stopped) {
        printf("EVT stream stopped session=%d after=%u ms=%.0f\n",
               (int)(sx - s_sess), (unsigned)produced, dec_ms);
        fflush(stdout);
    }

    /* What the next request on this lane has to find unchanged to continue from
     * here rather than decode these turns again. */
    sx->conv_pos   = m->pos;
    sx->conv_egpos = m->eg_pos;
    memcpy(sx->conv_hist, m->hist, sizeof(sx->conv_hist));

    /* This answer, as text and as the ids that wrote it, so that a client
     * sending it back as the assistant turn of the next request is recognised
     * rather than re-tokenised. */
    if (sx->ans_text && produced) {
        strncpy(sx->ans_text, out, SESS_ANS_MAX - 1);
        sx->ans_text[SESS_ANS_MAX - 1] = 0;
        sx->ans_start = n;
        sx->ans_end   = sx->n_conv;
    } else {
        sx->ans_start = sx->ans_end = 0;
    }

    float conf = nd_model_confidence(m);
    if (verbose) {
        if (conf >= 0.0f)
            printf("CONF %.4f\n", conf);
        printf("EVT done session=%d tokens=%u ms=%.0f tps=%.2f\n", (int)(sx - s_sess),
               (unsigned)produced, dec_ms,
               produced ? produced / (dec_ms / 1000.0) : 0.0);
        fflush(stdout);
    }
    if (decode_out)
        *decode_out = produced;
    if (dec_ms_out)
        *dec_ms_out = dec_ms;
    if (conf_out)
        *conf_out = conf;
    return true;
}

/* Conversation reuse is only worth having if continuing from remembered tokens
 * answers the same as decoding those same tokens in one piece. This asks both
 * lanes the same first turn and the same follow-up: one continues from what it
 * remembers, the other is told to decode the whole conversation again from the
 * tool prefix. The ids the two are handed have to be equal, and so does the
 * answer.
 *
 * The two lanes are the pair because they share one primed prefix and one set of
 * weights - the second instance is opened over a copy of the first one's prefix
 * - so a difference between them here is the reuse, not the model. */
static void cmd_convcheck(void)
{
    const nd_turn q1 = { "user", SELFTEST_QUERY };
    const nd_turn q2 = { "user", CONV_FOLLOWUP };
    char *buf, *first, *again, *kept, *cold;
    uint32_t pk = 0, pc = 0, gk = 0, gc = 0, ck = 0, cc = 0;
    double mk = 0.0, mc = 0.0;
    float fk = -1.0f, fc = -1.0f;
    nd_session *s0, *s1;
    bool ok = false;

    if (s_sessions < 2) {
        printf("ERR convcheck - needs two model sessions (!sessions 2)\n");
        return;
    }
    /* Four answer texts: from PSRAM rather than the console task's stack and
     * rather than static storage, because internal RAM is what the second model
     * instance is short of. */
    buf = heap_caps_malloc(4 * SESS_ANS_MAX, MALLOC_CAP_SPIRAM);
    if (!buf) {
        printf("ERR convcheck - no memory for the comparison\n");
        return;
    }
    first = buf;
    again = buf + SESS_ANS_MAX;
    kept  = again + SESS_ANS_MAX;
    cold  = kept + SESS_ANS_MAX;

    s0 = session_acquire(0);
    s1 = session_acquire(1);
    if (!s0 || !s1) {
        if (s0) session_release(s0);
        if (s1) session_release(s1);
        heap_caps_free(buf);
        printf("ERR convcheck - no model session available\n");
        return;
    }

    if (generate_reply(s0, &q1, 1, first, SESS_ANS_MAX, MAX_NEW, 0,
                       NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL) &&
        generate_reply(s1, &q1, 1, again, SESS_ANS_MAX, MAX_NEW, 0,
                       NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)) {
        const nd_turn asst = { "assistant", first };
        const nd_turn two[3] = { q1, asst, q2 };
        int was = s1->conv_force_cold;

        s1->conv_force_cold = 1;
        ok = generate_reply(s0, two, 3, kept, SESS_ANS_MAX, MAX_NEW, 0,
                            &pk, &gk, &mk, NULL, &fk, &ck, NULL, NULL) &&
             generate_reply(s1, two, 3, cold, SESS_ANS_MAX, MAX_NEW, 0,
                            &pc, &gc, &mc, NULL, &fc, &cc, NULL, NULL);
        s1->conv_force_cold = was;
    }

    if (ok) {
        uint32_t n0 = s0->n_conv, n1 = s1->n_conv;
        int same_ids = (n0 == n1) &&
                       memcmp(s0->conv, s1->conv, sizeof(uint32_t) * n0) == 0;

        printf("EVT convcheck continued prompt=%u cached=%u prefill_ms=%.0f "
               "answer=%u conf=%.4f\n", (unsigned)pk, (unsigned)ck, mk,
               (unsigned)gk, fk);
        printf("EVT convcheck decoded   prompt=%u cached=%u prefill_ms=%.0f "
               "answer=%u conf=%.4f\n", (unsigned)pc, (unsigned)cc, mc,
               (unsigned)gc, fc);
        printf("EVT convcheck ids=%u/%u same_ids=%d same_first_turn=%d "
               "same_answer=%d conf_delta=%.4f\n",
               (unsigned)n0, (unsigned)n1, same_ids, strcmp(first, again) == 0,
               strcmp(kept, cold) == 0, fabsf(fk - fc));
        fflush(stdout);
    } else {
        printf("ERR convcheck - a request failed\n");
    }
    session_release(s0);
    session_release(s1);
    heap_caps_free(buf);
}

static void run_inference(const char *query)
{
    static char out[1024];
    const nd_turn tv = { "user", query };

    nd_session *sx = session_acquire(0);
    if (!sx)
        return;
    bool ok = generate_reply(sx, &tv, 1, out, sizeof(out), MAX_NEW, 1,
                             NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
    session_release(sx);
    if (!ok)
        return;
    dispatch_call(out);
}

/* ------------------------------------------------- inference-server facade
 * The HTTP server runs on its own task per port, one port per session, and a
 * session is the thing that owns a model: `lane` says which port the request
 * came in on and the pool hands it the session it is aimed at, or the free one
 * if that session is busy. Two requests in flight is therefore two sessions on
 * two cores, and one request in flight is one session using both cores. */

bool engine_generate_turns(const nd_turn *tv, int ntv, engine_reply *rep, int lane)
{
    if (!s_model_ready)
        return false;

    nd_session *sx = session_acquire(lane);
    if (!sx)
        return false;
    bool ok = generate_reply(sx, tv, ntv, rep->text, rep->text_cap,
                             rep->max_new_tokens > 0 ? rep->max_new_tokens : MAX_NEW, 0,
                             rep->prefill_tokens, rep->decode_tokens,
                             rep->prefill_ms, rep->decode_ms, rep->confidence,
                             rep->cached_tokens, rep->on_token, rep->on_token_ud);
    session_release(sx);
    return ok;
}

bool engine_generate(const char *query, engine_reply *rep, int lane)
{
    const nd_turn tv = { "user", query };

    return engine_generate_turns(&tv, 1, rep, lane);
}

bool        engine_ready(void) { return s_model_ready; }
const char *engine_model_name(void) { return "needle2"; }
const char *engine_tools_json(void) { return TOOLS_JSON; }
int         engine_max_new_tokens(void) { return MAX_NEW; }
int         engine_context_positions(void) { return (int)s_model.window; }
int         engine_prefix_positions(void)  { return (int)s_prefix_n; }
const char *engine_app_version(void) { return esp_app_get_description()->version; }
int         engine_max_text_bytes(void) { return SESS_TEXT_MAX; }
int         engine_sessions(void) { return s_sessions; }
int         engine_session_core(int lane)
{
    return (lane >= 0 && lane < MAX_SESSIONS && s_sess[lane].live) ? s_sess[lane].core : -1;
}
long long   engine_uptime_s(void) { return (long long)(esp_timer_get_time() / 1000000); }

void engine_heap(size_t *internal_free, size_t *psram_free)
{
    *internal_free = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    *psram_free    = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
}

/* ------------------------------------------------------------------- TF card
 * Two access paths, never mixed in one session: a FAT32 filesystem (needs the
 * card to be formatable) or raw sectors (works whatever the card holds). */

enum { SD_NONE = 0, SD_FAT, SD_RAW, SD_DEAD };
static sd_pwr_ctrl_handle_t s_sd_power;
static sdmmc_host_t         s_host;
static sdmmc_slot_config_t  s_slot;
static sdmmc_card_t         s_card;
static int                  s_sd_mode;

static bool sd_prepare(void)
{
    if (s_sd_power)
        return true;
    sd_pwr_ctrl_ldo_config_t ldo_config = { .ldo_chan_id = SD_LDO_CHANNEL };
    if (sd_pwr_ctrl_new_on_chip_ldo(&ldo_config, &s_sd_power) != ESP_OK) {
        printf("ERR sd_ldo — this board feeds the card slot from LDO_VO4, so the card "
               "stays unpowered without this\n");
        return false;
    }

    /* SDMMC_HOST_DEFAULT() / SDMMC_SLOT_CONFIG_DEFAULT() expand to bare braced
     * initializers, so they only work in a declaration, not an assignment. */
    sdmmc_host_t h = SDMMC_HOST_DEFAULT();
    h.max_freq_khz = SDMMC_FREQ_HIGHSPEED;
    h.pwr_ctrl_handle = s_sd_power;

    sdmmc_slot_config_t s = SDMMC_SLOT_CONFIG_DEFAULT();
    s.width = 4;
    s.flags |= SDMMC_SLOT_FLAG_INTERNAL_PULLUP;
    s.clk = 43;
    s.cmd = 44;
    s.d0 = 39;
    s.d1 = 40;
    s.d2 = 41;
    s.d3 = 42;

    s_host = h;
    s_slot = s;
    return true;
}

static void sd_report_card(void)
{
    printf("SD  name=%s capacity=%u MiB sector=%d bus=%d lines freq=%d kHz card_max=%d kHz\n",
           s_card.cid.name,
           (unsigned)((uint64_t)s_card.csd.capacity * s_card.csd.sector_size / 1048576),
           s_card.csd.sector_size, 1 << s_card.log_bus_width, s_card.real_freq_khz,
           (int)s_card.max_freq_khz);
    fflush(stdout);
}

static bool sd_raw_open(void)
{
    if (s_sd_mode == SD_RAW)
        return true;
    if (!sd_prepare())
        return false;
    if (sdmmc_host_init() != ESP_OK || sdmmc_host_init_slot(s_host.slot, &s_slot) != ESP_OK) {
        printf("ERR sdmmc_host_init\n");
        return false;
    }
    if (sdmmc_card_init(&s_host, &s_card) != ESP_OK) {
        printf("ERR sdmmc_card_init — card missing?\n");
        s_sd_mode = SD_DEAD;
        return false;
    }
    s_sd_mode = SD_RAW;
    return true;
}

static bool sd_fat_open(bool allow_format)
{
    if (s_sd_mode == SD_FAT)
        return true;
    if (s_sd_mode == SD_RAW) {
        /* The host is already up; format through the card handle. */
        if (!allow_format)
            return false;
        if (esp_vfs_fat_sdcard_format(SD_BASE, &s_card) != ESP_OK)
            return false;
        s_sd_mode = SD_FAT;
        goto info;
    }
    if (!sd_prepare())
        return false;
    esp_vfs_fat_mount_config_t mount_cfg = {
        .format_if_mount_failed = allow_format,
        .max_files = 4,
        .allocation_unit_size = 16 * 1024,
    };
    sdmmc_card_t *card = NULL;
    if (esp_vfs_fat_sdmmc_mount(SD_BASE, &s_host, &s_slot, &mount_cfg, &card) != ESP_OK)
        return false;
    s_card = *card;
    s_sd_mode = SD_FAT;
info:
    printf("EVT card mounted through FAT32\n");
    sd_report_card();
    return true;
}

static void cmd_sd_info(void)
{
    if (sd_fat_open(false)) {
        uint64_t total = 0, freeb = 0;
        esp_vfs_fat_info(SD_BASE, &total, &freeb);
        printf("SD  filesystem FAT32 mounted, total=%" PRIu64 " MiB free=%" PRIu64 " MiB\n",
               total / 1048576, freeb / 1048576);
        struct stat st;
        if (stat(SD_MODEL_FILE, &st) == 0)
            printf("SD  %s present, %lld bytes\n", SD_MODEL_FILE, (long long)st.st_size);
        return;
    }
    if (!sd_raw_open()) {
        printf("SD  unusable\n");
        return;
    }
    sd_report_card();
    uint8_t *sec = heap_caps_malloc(512, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    uint8_t *raw = heap_caps_malloc(512, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (sec && sdmmc_read_sectors(&s_card, sec, 0, 1) == ESP_OK) {
        bool mbr = sec[510] == 0x55 && sec[511] == 0xAA;
        printf("SD  sector0: %s\n", mbr ? "MBR" : "no MBR signature");
        if (mbr) {
            for (int i = 0; i < 4; i++) {
                const uint8_t *e = sec + 446 + 16 * i;
                uint32_t lba = 0, sectors = 0;
                memcpy(&lba, e + 8, 4);
                memcpy(&sectors, e + 12, 4);
                if (e[4] && sectors)
                    printf("SD    partition %d type=0x%02x start=%" PRIu32 " sectors=%" PRIu32
                           " (%" PRIu64 " MiB)\n", i, e[4], lba, sectors,
                           (uint64_t)sectors * 512 / 1048576);
            }
        }
    }
    if (raw && sdmmc_read_sectors(&s_card, raw, SD_RAW_SECTOR, 1) == ESP_OK) {
        uint32_t magic;
        memcpy(&magic, raw, 4);
        printf("SD  raw slot at 0x%x: magic=0x%08x %s\n", (unsigned)SD_RAW_SECTOR,
               (unsigned)magic, magic == RAW_MAGIC ? "(model present)" : "(empty)");
    }
    printf("SD  access path: raw sectors. This IDF's FatFs has FF_FS_EXFAT=0 and no GPT "
           "support; !sd format would turn the card into FAT32 (erases it)\n");
    free(sec);
    free(raw);
    fflush(stdout);
}

static void cmd_sd_format(void)
{
    if (sd_fat_open(true)) {
        uint64_t total = 0, freeb = 0;
        esp_vfs_fat_info(SD_BASE, &total, &freeb);
        printf("EVT card is now FAT32: total=%" PRIu64 " MiB free=%" PRIu64 " MiB\n",
               total / 1048576, freeb / 1048576);
    } else {
        printf("ERR could not create a FAT32 filesystem on this card — a PC-side FAT32 "
               "format, or !sd write / !sd load (raw sectors), are the alternatives\n");
    }
    fflush(stdout);
}

static void cmd_sd_file_write(void)
{
    if (!s_blob) {
        printf("ERR model_not_loaded\n");
        return;
    }
    if (!sd_fat_open(true)) {
        printf("ERR no filesystem — use !sd write (raw sectors) instead\n");
        return;
    }
    FILE *f = fopen(SD_MODEL_FILE, "wb");
    if (!f) {
        printf("ERR cannot create %s\n", SD_MODEL_FILE);
        return;
    }
    int64_t t0 = esp_timer_get_time();
    size_t done = 0;
    while (done < s_blob_size) {
        size_t n = (s_blob_size - done) < READ_CHUNK ? (s_blob_size - done) : READ_CHUNK;
        if (fwrite(s_blob + done, 1, n, f) != n) {
            printf("ERR sd_file_write at %zu\n", done);
            break;
        }
        done += n;
    }
    fflush(f);
    fclose(f);
    double secs = (esp_timer_get_time() - t0) / 1e6;
    printf("EVT psram->card(file) %zu bytes in %.3f s = %.2f MB/s\n", done, secs,
           done / 1e6 / secs);

    /* read the whole file back and compare CRCs */
    uint8_t *tmp = heap_caps_malloc(READ_CHUNK, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    FILE *chk = tmp ? fopen(SD_MODEL_FILE, "rb") : NULL;
    if (chk) {
        uint32_t crc = 0;
        size_t   got = 0, n;
        while ((n = fread(tmp, 1, READ_CHUNK, chk)) > 0) {
            crc = esp_rom_crc32_le(crc, tmp, n);
            got += n;
        }
        fclose(chk);
        printf("EVT verify %zu bytes crc32=0x%08x expected=0x%08x %s\n", got,
               (unsigned)crc, (unsigned)model_crc(),
               (got == s_blob_size && crc == model_crc()) ? "MATCH" : "MISMATCH");
    }
    free(tmp);
    fflush(stdout);
}

static void cmd_sd_file_load(void)
{
    if (!sd_fat_open(false)) {
        printf("ERR no filesystem — use !sd load (raw sectors) instead\n");
        return;
    }
    struct stat st;
    if (stat(SD_MODEL_FILE, &st) != 0 || st.st_size <= 0) {
        printf("ERR %s not found — run !sd file write first\n", SD_MODEL_FILE);
        return;
    }
    size_t   size = (size_t)st.st_size;
    uint8_t *buf = heap_caps_malloc(size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!buf) {
        printf("ERR no_psram_for %zu bytes\n", size);
        return;
    }
    FILE *f = fopen(SD_MODEL_FILE, "rb");
    if (!f) {
        printf("ERR open %s\n", SD_MODEL_FILE);
        free(buf);
        return;
    }
    int64_t t0 = esp_timer_get_time();
    size_t done = 0;
    while (done < size) {
        size_t n = fread(buf + done, 1, size - done, f);
        if (n == 0)
            break;
        done += n;
    }
    fclose(f);
    double secs = (esp_timer_get_time() - t0) / 1e6;
    uint32_t crc = esp_rom_crc32_le(0, buf, done);
    printf("EVT card(file)->psram %zu bytes in %.3f s = %.2f MB/s crc32=0x%08x\n",
           done, secs, done / 1e6 / secs, (unsigned)crc);

    if (done == s_blob_size && crc == model_crc()) {
        /* Parse the container only: holding a second full model in the
         * remaining PSRAM is not what this check is for. To run from the card
         * copy instead of the flash copy, use !model card. */
        nd_cact c;
        int ok = nd_cact_open(&c, buf, done) == 0 ? 1 : 0;
        printf("EVT card copy parses as a .cact: %s%s\n", ok ? "OK" : "FAILED",
               ok ? " — !model card would run from it" : "");
    } else {
        printf("EVT card copy differs from the flash copy\n");
    }
    free(buf);
    fflush(stdout);
}

/* Raw path: a 512-byte header sector then the blob, whatever the card is
 * formatted as. Offset is 128 MB in, away from the MBR/GPT area. */
static void cmd_sd_write(void)
{
    if (!s_blob) {
        printf("ERR model_not_loaded\n");
        return;
    }
    if (!sd_raw_open())
        return;

    uint8_t *sec = heap_caps_malloc(512, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!sec) {
        printf("ERR sd_buffer\n");
        return;
    }
    memset(sec, 0, 512);
    uint32_t hdr[4] = { RAW_MAGIC, (uint32_t)s_blob_size, model_crc(), 0 };
    memcpy(sec, hdr, sizeof(hdr));
    if (sdmmc_write_sectors(&s_card, sec, SD_RAW_SECTOR, 1) != ESP_OK) {
        printf("ERR sd_write_header\n");
        free(sec);
        return;
    }

    int64_t t0 = esp_timer_get_time();
    size_t  done = 0, next_mark = 2 * 1024 * 1024;
    bool    bad = false;
    while (done < s_blob_size) {
        size_t n = (s_blob_size - done) < READ_CHUNK ? (s_blob_size - done) : READ_CHUNK;
        if (sdmmc_write_sectors(&s_card, s_blob + done, SD_RAW_SECTOR + 1 + done / 512,
                                n / 512) != ESP_OK) {
            printf("ERR sd_write at %zu\n", done);
            bad = true;
            break;
        }
        done += n;
        if (done >= next_mark) {
            double el = (esp_timer_get_time() - t0) / 1e6;
            printf("EVT sd write %zu/%zu eta=%.0fs\n", done, s_blob_size,
                   el / done * (s_blob_size - done));
            fflush(stdout);
            next_mark += 2 * 1024 * 1024;
        }
    }
    double secs = (esp_timer_get_time() - t0) / 1e6;
    printf("EVT psram->card(raw) %zu bytes in %.3f s = %.2f MB/s crc32=0x%08x at sector 0x%x %s\n",
           done, secs, done / 1e6 / secs, (unsigned)hdr[2], (unsigned)SD_RAW_SECTOR,
           bad ? "INCOMPLETE" : "ok");
    free(sec);
    fflush(stdout);
}

static void cmd_sd_load(void)
{
    if (!sd_raw_open())
        return;

    uint8_t *sec = heap_caps_malloc(512, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!sec) {
        printf("ERR sd_buffer\n");
        return;
    }
    if (sdmmc_read_sectors(&s_card, sec, SD_RAW_SECTOR, 1) != ESP_OK) {
        printf("ERR sd_read_header\n");
        free(sec);
        return;
    }
    uint32_t magic, size, crc;
    memcpy(&magic, sec, 4);
    memcpy(&size, sec + 4, 4);
    memcpy(&crc, sec + 8, 4);
    free(sec);
    if (magic != RAW_MAGIC || size == 0 || size > (uint32_t)(s_card.csd.capacity * 512)) {
        printf("ERR sd_header magic=0x%08x size=%u — run !sd write first\n",
               (unsigned)magic, (unsigned)size);
        return;
    }

    uint8_t *buf = heap_caps_malloc(size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!buf) {
        printf("ERR no_psram_for %u bytes\n", (unsigned)size);
        return;
    }
    int64_t t0 = esp_timer_get_time();
    bool    bad = false;
    for (size_t done = 0; done < size; done += READ_CHUNK) {
        size_t n = (size - done) < READ_CHUNK ? (size - done) : READ_CHUNK;
        if (sdmmc_read_sectors(&s_card, buf + done, SD_RAW_SECTOR + 1 + done / 512,
                               n / 512) != ESP_OK) {
            printf("ERR sd_read at %zu\n", done);
            bad = true;
            break;
        }
    }
    double   secs = (esp_timer_get_time() - t0) / 1e6;
    uint32_t got = bad ? 0 : esp_rom_crc32_le(0, buf, size);
    printf("EVT card(raw)->psram %u bytes in %.3f s = %.2f MB/s crc32=0x%08x expected=0x%08x %s\n",
           (unsigned)size, secs, size / 1e6 / secs, (unsigned)got, (unsigned)crc,
           (!bad && got == crc) ? "MATCH" : "MISMATCH");

    if (!bad && got == crc) {
        nd_model m2;
        int64_t  t1 = esp_timer_get_time();
        int      ok = nd_model_open(&m2, buf, size) == 0 ? 1 : 0;
        double   open_ms = (esp_timer_get_time() - t1) / 1000.0;
        if (ok) {
            nd_model_step_hidden(&m2, ND_BOS_ID);
            nd_model_close(&m2);
        }
        printf("EVT model opened from the card copy: %s, open+1 token %.0f ms\n",
               ok ? "OK" : "FAILED", open_ms);
    }
    free(buf);
    fflush(stdout);
}

/* ----------------------------------------------------------------------- main */

/* Decode "E998BF..." into bytes. The console reads a line of text, and a serial
 * terminal that re-encodes a non-ASCII SSID gives back the wrong bytes; hex gets
 * an SSID through untouched. */
static bool creds_from_hex(const char *hex, char *out, size_t cap)
{
    size_t o = 0;

    while (hex[0] && hex[1]) {
        int hi, lo;
        char pair[3] = { hex[0], hex[1], 0 };
        char *end = NULL;

        hi = strtol(pair, &end, 16);
        if (!end || end == pair)
            return false;
        if (o + 1 >= cap)
            return false;
        out[o++] = (char)hi;
        hex += 2;
        (void)lo;
    }
    out[o] = 0;
    return o > 0;
}

static void strip_control_chars(char *line)
{
    /* The monitor's own startup noise can arrive as one junk byte in front of
     * the first command; without this it silently turns "!free" into a prompt
     * the model then answers. Only real control characters go: bytes >= 0x80 are
     * UTF-8, and an SSID or a question written in Chinese has to survive the trip
     * to the parser. */
    char *src = line, *dst = line;
    while (*src) {
        unsigned char u = (unsigned char)*src;
        if (u >= 32 && u != 127)
            *dst++ = *src;
        src++;
    }
    *dst = '\0';
}

void app_main(void)
{
    const char *gerr = NULL;

    printf("\n==== needle2 on ESP32-P4 ====\n");
    printf("app %s  idf %s  psram %zu bytes\n", esp_app_get_description()->version,
           esp_get_idf_version(), esp_psram_get_size());
    heap_report("start");

    /* Ask for the network first. The radio associates while the weights are read
     * and the prefix is decoded, so the board is addressable by the time the
     * model can answer instead of minutes later. */
    net_network_start();

    worker_start();

    /* Cold start, in the same units as everything else here: the flash-to-PSRAM
     * copy, the container walk and table build in nd_model_open, and the trim.
     * This is the one cost the model pays once rather than per token. */
    {
        int64_t t0 = esp_timer_get_time(), t1, t2;

        if (!load_model_from_partition())
            return;
        t1 = esp_timer_get_time();
        heap_report("after_model_copy");

        if (nd_model_open(&s_model, s_blob, s_blob_size) != 0) {
            printf("ERR model_open — bad tag or truncated blob\n");
            return;
        }
        t2 = esp_timer_get_time();
        trim_model();
        printf("EVT coldstart copy=%.1f ms open=%.1f ms trim=%.1f ms total=%.1f ms\n",
               (double)(t1 - t0) / 1000.0, (double)(t2 - t1) / 1000.0,
               (double)(esp_timer_get_time() - t2) / 1000.0,
               (double)(esp_timer_get_time() - t0) / 1000.0);
    }
    printf("EVT ready layers=%u d_model=%u heads=%u/%u window=%u vocab=%u lanes=%u sites=%u\n",
           (unsigned)s_model.n_layers, (unsigned)s_model.d_model,
           (unsigned)s_model.n_heads, (unsigned)s_model.n_kv_heads,
           (unsigned)s_model.window, (unsigned)s_model.vocab, (unsigned)s_model.lanes,
           (unsigned)s_model.n_sites);
    heap_report("after_model_open");

    if (nd_grammar_compile(&s_grammar, TOOLS_JSON, strlen(TOOLS_JSON), &gerr) != 0) {
        printf("ERR grammar %s\n", gerr ? gerr : "?");
        return;
    }
    printf("EVT tools=%d\n", (int)s_grammar.n_tools);

    printf("\n---- decode benchmark, both cores then one ----\n");
    nd_model_reset(&s_model);
    bench_decode(8);
    nd_model_reset(&s_model);
    nd_parallel_rows = rows_one_core;
    s_dual = 0;
    bench_decode(8);
    nd_model_reset(&s_model);
    nd_parallel_rows = rows_dual_core;
    s_dual = 1;

    printf("\n---- prefix priming (one time) ----\n");
    if (prime_prefix() < 0)
        return;
    heap_report("after_prime");
    if (!session_open(0))
        return;
    s_model_ready = true;

    printf("\n---- self test: %s ----\n", SELFTEST_QUERY);
    run_inference(SELFTEST_QUERY);
    printf("\n---- same request again (prefix cache warm) ----\n");
    run_inference(SELFTEST_QUERY);

    if (CONFIG_NEEDLE_SESSIONS > 1) {
        /* What opening a second session costs, which is the prefix copy and not
         * the priming: the number the "two sessions" section of
         * docs/benchmarks.md quotes. */
        int64_t ts = esp_timer_get_time();
        bool opened = session_open(1);
        printf("EVT second_session=%d ms=%.0f\n", opened,
               (double)(esp_timer_get_time() - ts) / 1000.0);
    }
    net_server_start();

    printf("\nEVT READY - type a request, or !help\n\n");
    fflush(stdout);

    for (;;) {
        char line[ND_LINE_MAX];
        int  len = 0;

        for (;;) {
            int c = getchar();
            if (c == EOF) {
                vTaskDelay(pdMS_TO_TICKS(20));
                continue;
            }
            if (c == '\r')
                continue;
            if (c == '\n')
                break;
            if (len < ND_LINE_MAX - 1)
                line[len++] = (char)c;
        }
        line[len] = '\0';
        strip_control_chars(line);
        if (line[0] == '\0')
            continue;
        /* A stray high byte in front of a command - monitor noise, or a terminal
         * that re-encoded the line - must not turn "!net" into a prompt the model
         * answers. Only a run of non-ASCII bytes directly before a ! is dropped. */
        {
            char *p = line;
            while (*p && (unsigned char)*p >= 128)
                p++;
            if (*p == '!')
                memmove(line, p, strlen(p) + 1);
        }

        /* echo what actually arrived, so a mangled command is visible instead of
         * looking like a wrong answer from the model */
        printf("EVT line=\"%s\" (%d bytes)\n", line, (int)strlen(line));
        fflush(stdout);

        if (!strcmp(line, "!help")) {
            printf("EVT commands: !bench [n] !two [n] !sessions 1|2 !convcheck !cores 1|2 !sink [n] !model card|flash !free !think 0|1 "
                   "!cq int|lut|pie0|pie1|fl|pf|w8on|w8off|w8p1|w8p2|w8p4 "
                   "!micro !fwht !quant !log !arith !stages !libm !dma !net !wifi !sd info !sd format !sd file write !sd file load !sd write !sd load\n");
        } else if (!strncmp(line, "!sessions", 9)) {
            int want = (len > 10) ? atoi(line + 10) : (s_sessions > 1 ? 1 : 2);

            if (want != 1 && want != 2)
                printf("EVT usage: !sessions 1|2\n");
            else if (want == 2) {
                if (!session_open(1))
                    printf("ERR sessions=2 — no room for a second model state\n");
                else if (!net_lane_open(1))
                    printf("ERR sessions=2 — the second listener would not start\n");
            } else if (want == 1) {
                net_lane_close(1);
                session_close(1);
            }
            printf("EVT sessions=%d split=%s\n", s_sessions,
                   (s_dual && s_sessions < 2) ? "both cores per request"
                                              : "one core per request while two run");
            fflush(stdout);
        } else if (!strncmp(line, "!conv ", 6)) {
            s_conv_debug = atoi(line + 6) ? 1 : 0;
            printf("EVT conv_debug=%d\n", s_conv_debug);
        } else if (!strcmp(line, "!convcheck")) {
            cmd_convcheck();
        } else if (!strncmp(line, "!two", 4)) {
            int n = 12;
            if (len > 5)
                n = (!strncmp(line + 5, "cpu", 3)) ? -1 : atoi(line + 5);
            cmd_two_streams(n);
        } else if (!strncmp(line, "!bench", 6)) {
            int n = 8;
            if (len > 7)
                n = atoi(line + 7);
            if (n < 1)
                n = 1;
            if (n > 64)
                n = 64;
            /* Hold the session a benchmark runs in: a client request arriving
             * mid-benchmark would write the same KV cache this is measuring. */
            nd_session *sx = session_acquire(0);
            if (!sx) {
                printf("ERR bench — no model session available\n");
            } else {
                nd_model_rewind(sx->m);
                bench_decode(n);
                nd_model_rewind(sx->m);
                session_release(sx);
            }
        } else if (!strcmp(line, "!micro")) {
            micro_run();
        } else if (!strcmp(line, "!fwht")) {
            fwht_probe();
        } else if (!strcmp(line, "!quant")) {
            quant_probe();
        } else if (!strcmp(line, "!log")) {
            log_probe();
        } else if (!strcmp(line, "!arith")) {
            arith_probe();
        } else if (!strcmp(line, "!stages")) {
            stages_probe();
        } else if (!strcmp(line, "!libm")) {
            libm_probe();
        } else if (!strcmp(line, "!dma")) {
            dma_probe();
        } else if (!strncmp(line, "!sink", 5)) {
            int n = (len > 6) ? atoi(line + 6) : 0;

            if (n >= 1 && n <= 100)
                nd_sinkhorn_rounds = n;
            printf("EVT sinkhorn_rounds=%d (the reference model runs 20)\n",
                   nd_sinkhorn_rounds);
            fflush(stdout);
        } else if (!strncmp(line, "!cq", 3)) {
            const char *arg = (len > 3) ? line + 4 : "";
            if (!strcmp(arg, "int"))
                nd_cq_int_mode = ND_CQ_INT_ON;
            else if (!strcmp(arg, "lut"))
                nd_cq_int_mode = ND_CQ_INT_OFF;
            else if (!strcmp(arg, "pie0"))
                nd_cq_int_pie = 0;
            else if (!strcmp(arg, "pie1"))
                nd_cq_int_pie = 1;
            else if (!strcmp(arg, "fl")) {
                nd_cq_int_mode = ND_CQ_INT_ON;
                nd_cq_int_pie  = 2;
            } else if (!strcmp(arg, "pf")) {
                nd_cq_int_mode = ND_CQ_INT_ON;
                nd_cq_int_pie  = 3;
            } else if (!strcmp(arg, "w8on")) {
                nd_cq_w8_mode = 1;
            } else if (!strcmp(arg, "w8off")) {
                nd_cq_w8_mode = 0;
            } else if (!strcmp(arg, "w8p1")) {
                nd_cq_w8_pie = 0;
            } else if (!strcmp(arg, "w8p2")) {
                nd_cq_w8_pie = 1;
            } else if (!strcmp(arg, "w8p4")) {
                nd_cq_w8_pie = 2;
            }
            printf("EVT cq=%s pie=%d w8=%d/%d depth=%d norms_plain=%d group=%u pad=%u\n",
                   nd_cq_int_mode == ND_CQ_INT_OFF ? "lut" : "int",
                   nd_cq_int_pie, nd_cq_w8_mode, s_model.w8_pad != 0,
                   1 << nd_cq_w8_pie,
                   s_model.norms_plain, (unsigned)s_model.cq_group,
                   (unsigned)s_model.cq_pad);
            fflush(stdout);
        } else if (!strncmp(line, "!cores", 6)) {
            int want = (len > 7) ? atoi(line + 7) : (s_dual ? 1 : 2);
            s_dual = (want == 2);
            split_mode_update();
            printf("EVT cores=%d\n", s_dual ? 2 : 1);
        } else if (!strncmp(line, "!model card", 11)) {
            if (!model_swap(true))
                printf("ERR model swap to the card copy failed\n");
        } else if (!strncmp(line, "!model flash", 12)) {
            if (!model_swap(false))
                printf("ERR model swap to the flash partition failed\n");
        } else if (!strcmp(line, "!free")) {
            heap_report("now");
        } else if (!strcmp(line, "!net")) {
            char ssid[64];
            net_credentials_get(ssid, sizeof(ssid), NULL);
            if (!ssid[0])
                strcpy(ssid, "-");
            printf("EVT net http=%d lanes=%d wifi=%d ip=%s ssid=%s creds=%s sessions=%d\n",
                   net_is_up(), net_lanes(), net_wifi_up(), net_ip(), ssid,
                   net_creds_source(), s_sessions);
            fflush(stdout);
        } else if (!strncmp(line, "!wifi", 5)) {
            char arg[96] = {0}, pass[96] = {0};

            sscanf(line + 6, "%95s %95s", arg, pass);
            if (!arg[0]) {
                printf("EVT usage: !wifi <SSID|hex:HEX|clear> [PASSWORD]\n"
                       "EVT   hex: is for a non-ASCII SSID, which a serial terminal "
                       "tends to re-encode\n");
            } else if (!strcmp(arg, "clear")) {
                net_clear_credentials();
                printf("EVT wifi credentials cleared\n");
            } else {
                char ssid[96];

                if (!strncmp(arg, "hex:", 4)) {
                    if (!creds_from_hex(arg + 4, ssid, sizeof(ssid))) {
                        printf("ERR bad hex SSID\n");
                    } else if (net_set_credentials(ssid, pass)) {
                        printf("EVT wifi connecting bytes=%u password_saved=%d\n",
                               (unsigned)strlen(ssid), pass[0] ? 1 : 0);
                    } else {
                        printf("ERR wifi credentials not stored\n");
                    }
                } else if (net_set_credentials(arg, pass)) {
                    printf("EVT wifi connecting ssid=%s password_saved=%d\n",
                           arg, pass[0] ? 1 : 0);
                } else {
                    printf("ERR wifi credentials not stored\n");
                }
            }
        } else if (!strncmp(line, "!think", 6)) {
            s_show_think = (len > 6) ? (line[7] != '0') : !s_show_think;
            printf("EVT think=%d\n", s_show_think);
        } else if (!strncmp(line, "!sd info", 8)) {
            cmd_sd_info();
        } else if (!strncmp(line, "!sd format", 10)) {
            cmd_sd_format();
        } else if (!strncmp(line, "!sd file write", 14)) {
            cmd_sd_file_write();
        } else if (!strncmp(line, "!sd file load", 13)) {
            cmd_sd_file_load();
        } else if (!strncmp(line, "!sd write", 9)) {
            cmd_sd_write();
        } else if (!strncmp(line, "!sd load", 8)) {
            cmd_sd_load();
        } else {
            run_inference(line);
        }
        fflush(stdout);
    }
}
