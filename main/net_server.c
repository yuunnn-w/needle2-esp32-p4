/* SPDX-License-Identifier: GPL-3.0-only */
/* OpenAI-shaped inference server for the needle2 app.

 * Endpoints mirror what the Cactus Python package serves, so an existing
 * OpenAI-compatible client can be pointed at the board:
 *
 *   GET  /health              liveness, heap, model and network state
 *   GET  /v1/models           the model this board is running
 *   POST /v1/chat/completions messages -> text and/or tool_calls
 *
 * Wi-Fi on this board is not local: the P4 has no radio, so esp_wifi here is the
 * wifi-remote shim and ESP-Hosted drives the module's ESP32-C6 over SDIO.
 * Credentials live in NVS (namespace "needle") so they stay out of the repository;
 * set them from the console with `!wifi <SSID> [PASSWORD]`.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if CONFIG_NEEDLE_SNTP
#include <sys/time.h>
#endif

#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "esp_event.h"
#include "esp_http_server.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_netif.h"
#if CONFIG_NEEDLE_SNTP
#include "esp_netif_sntp.h"
#endif
#include "esp_system.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "nvs.h"
#include "nvs_flash.h"

#include "net_iface.h"

#define NET_BODY_MAX    6144
#define NET_TEXT_MAX    2048
#define NET_MARK_MAX    1536
#define NET_RESP_MAX    6144
#define NET_CREDS_MAX   64
#define NET_IP_MAX      40
#define NET_NVS_NS      "needle"
#define WIFI_UP_BIT     BIT0
#define WIFI_FAIL_BIT   BIT1

static const char *TAG = "needle_net";

static EventGroupHandle_t s_wifi_events;
static httpd_handle_t     s_http[2];         /* one listener per model instance */
static int                s_lanes;
static char               s_ssid[NET_CREDS_MAX];
static char               s_pass[NET_CREDS_MAX];
static char               s_ip[NET_IP_MAX];
static int                s_retry;
static bool               s_want_conn;
static bool               s_creds_from_nvs;  /* versus compiled into this image */
static bool               s_net_started;     /* net_network_start is once-per-boot */
static esp_timer_handle_t s_retry_timer;   /* paced reconnects, once the quick ones stop */
static bool               s_retry_armed;
#if CONFIG_NEEDLE_SNTP
static bool               s_sntp_started;               /* the client is running  */
static volatile bool      s_time_synced;              /* and it has answered once */

/* Runs in the lwIP task; it only sets a flag. */
static void sntp_time_cb(struct timeval *tv)
{
    (void)tv;
    s_time_synced = true;
    ESP_LOGI(TAG, "clock set from %s: %lld", CONFIG_NEEDLE_SNTP_SERVER,
             (long long)tv->tv_sec);
}
#endif

/* newlib does not declare strlcpy for every configuration this builds in. */
static void copy_str(char *dst, size_t cap, const char *src)
{
    size_t n = 0;

    if (!src)
        src = "";
    while (n + 1 < cap && src[n]) {
        dst[n] = src[n];
        n++;
    }
    dst[n] = 0;
}

/* ------------------------------------------------------------ credentials */

/* A machine that keeps its network out of the repository puts it in
 * main/wifi_local.cmake, which is not tracked by git: the credentials are then
 * compiled into the firmware, so the board connects by itself with nothing typed
 * and nothing secret pushed. The build generates this header from it, with empty
 * values when there is nothing to build in. `!wifi` still wins over the built-in
 * pair, because NVS is read first. */
#include "wifi_local.h"

#define NET_BUILT_IN_SSID     NEEDLE_LOCAL_WIFI_SSID
#define NET_BUILT_IN_PASSWORD NEEDLE_LOCAL_WIFI_PASSWORD

static void creds_load(void)
{
    nvs_handle_t h;
    size_t       sz;

    s_ssid[0] = s_pass[0] = 0;
    if (nvs_open(NET_NVS_NS, NVS_READONLY, &h) == ESP_OK) {
        sz = sizeof(s_ssid);
        if (nvs_get_str(h, "ssid", s_ssid, &sz) != ESP_OK)
            s_ssid[0] = 0;
        sz = sizeof(s_pass);
        if (nvs_get_str(h, "pass", s_pass, &sz) != ESP_OK)
            s_pass[0] = 0;
        nvs_close(h);
    }
    s_creds_from_nvs = s_ssid[0] != 0;
    if (!s_ssid[0])
        copy_str(s_ssid, sizeof(s_ssid), NET_BUILT_IN_SSID);
    if (!s_pass[0])
        copy_str(s_pass, sizeof(s_pass), NET_BUILT_IN_PASSWORD);
}

bool net_credentials_save(const char *ssid, const char *pass)
{
    nvs_handle_t h;

    if (!ssid || !*ssid)
        return false;
    if (nvs_open(NET_NVS_NS, NVS_READWRITE, &h) != ESP_OK)
        return false;
    bool ok = (nvs_set_str(h, "ssid", ssid) == ESP_OK) &&
              (nvs_set_str(h, "pass", pass ? pass : "") == ESP_OK);
    if (ok)
        ok = (nvs_commit(h) == ESP_OK);
    nvs_close(h);
    if (ok) {
        copy_str(s_ssid, sizeof(s_ssid), ssid);
        copy_str(s_pass, sizeof(s_pass), pass);
    }
    return ok;
}

void net_clear_credentials(void)
{
    nvs_handle_t h;

    if (nvs_open(NET_NVS_NS, NVS_READWRITE, &h) == ESP_OK) {
        nvs_erase_key(h, "ssid");
        nvs_erase_key(h, "pass");
        nvs_commit(h);
        nvs_close(h);
    }
    /* Clearing is falling back, not only forgetting: reload what this image was
     * built with, which is exactly what the next boot would use. */
    creds_load();
    if (s_want_conn) {
        s_want_conn = false;
        esp_wifi_stop();
    }
}

void net_credentials_get(char *ssid, size_t cap, bool *configured)
{
    copy_str(ssid, cap, s_ssid);
    if (configured)                       /* `!net` only wants the name */
        *configured = s_ssid[0] != 0;
}

/* Where the network this board is trying for came from: typed in over the
 * console and kept in NVS, compiled into the image from main/wifi_local.h, or
 * not set at all. */
const char *net_creds_source(void)
{
    if (!s_ssid[0])
        return "none";
    return s_creds_from_nvs ? "nvs" : "compiled";
}

/* ------------------------------------------------------------------ wifi */

/* A device that gives up on its network needs someone to press a button, and
 * this board is meant to be plugged in and left. After the quick retries the
 * attempt comes back on a timer instead; the failure of that attempt arrives as
 * another disconnected event, which arms the timer again. */
static void wifi_retry_timer_cb(void *arg)
{
    (void)arg;
    s_retry_armed = false;
    if (s_want_conn && s_ip[0] == 0)
        esp_wifi_connect();
}

static void wifi_retry_arm(void)
{
    if (s_retry_armed)
        return;
    if (!s_retry_timer) {
        const esp_timer_create_args_t ta = { .callback = wifi_retry_timer_cb,
                                             .name = "netretry" };
        if (esp_timer_create(&ta, &s_retry_timer) != ESP_OK)
            return;
    }
    if (esp_timer_start_once(s_retry_timer,
                             (uint64_t)CONFIG_NEEDLE_WIFI_RETRY_S * 1000000ULL) == ESP_OK) {
        s_retry_armed = true;
        ESP_LOGW(TAG, "network still down: retrying every %d s", CONFIG_NEEDLE_WIFI_RETRY_S);
    }
}

static void wifi_retry_stop(void)
{
    if (s_retry_timer && s_retry_armed)
        esp_timer_stop(s_retry_timer);
    s_retry_armed = false;
    s_retry = 0;
}

static void wifi_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    (void)arg;

    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        s_ip[0] = 0;
        if (s_want_conn) {
            s_retry++;
            if (s_retry <= CONFIG_NEEDLE_WIFI_MAX_RETRY) {
                esp_wifi_connect();
                ESP_LOGW(TAG, "disconnected, reconnecting (attempt %d)", s_retry);
            } else {
                wifi_retry_arm();
            }
        }
        xEventGroupSetBits(s_wifi_events, WIFI_FAIL_BIT);
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *ev = (ip_event_got_ip_t *)data;

        wifi_retry_stop();
        xEventGroupClearBits(s_wifi_events, WIFI_FAIL_BIT);
        xEventGroupSetBits(s_wifi_events, WIFI_UP_BIT);
        snprintf(s_ip, sizeof(s_ip), IPSTR, IP2STR(&ev->ip_info.ip));
        ESP_LOGI(TAG, "got ip %s", s_ip);
#if CONFIG_NEEDLE_SNTP
        /* A wall clock is what makes the "created" field of a completion mean
         * something, and it costs one UDP exchange. The clock is only reported
         * as set when the client's own callback fires, not when it starts. */
        if (!s_sntp_started) {
            esp_sntp_config_t sntp = ESP_NETIF_SNTP_DEFAULT_CONFIG(CONFIG_NEEDLE_SNTP_SERVER);

            sntp.sync_cb = sntp_time_cb;
            s_sntp_started = true;
            if (esp_netif_sntp_init(&sntp) != ESP_OK)
                s_sntp_started = false;
        }
#endif
    }
}

/* A completion's "created" is a wall-clock time, and this board only has one once
 * SNTP answers. Until then it is 0, which is a missing clock, rather than a small
 * number a client will subtract from another one and call a latency. */
static long long wall_clock_s(void)
{
#if CONFIG_NEEDLE_SNTP
    if (s_time_synced)
        return (long long)time(NULL);
#endif
    return 0;
}

static bool s_wifi_inited;

static bool wifi_up(void)
{
    return s_wifi_events && (xEventGroupGetBits(s_wifi_events) & WIFI_UP_BIT) != 0;
}

static void wifi_apply_config(void)
{
    wifi_config_t wc;

    memset(&wc, 0, sizeof(wc));
    copy_str((char *)wc.sta.ssid, sizeof(wc.sta.ssid), s_ssid);
    copy_str((char *)wc.sta.password, sizeof(wc.sta.password), s_pass);
    wc.sta.threshold.authmode = s_pass[0] ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;
    wc.sta.pmf_cfg.capable = true;
    wc.sta.pmf_cfg.required = false;

    esp_wifi_set_config(WIFI_IF_STA, &wc);
}

static void wifi_start(void)
{
    if (!s_ssid[0]) {
        ESP_LOGW(TAG, "no SSID set - use the console: !wifi <SSID> [PASSWORD]");
        return;
    }

    /* The station object and the driver are created once: `!wifi` may be used to
     * change credentials, and after a clear the same instance is reused. */
    if (!s_wifi_inited) {
        if (esp_netif_create_default_wifi_sta() == NULL) {
            ESP_LOGE(TAG, "no netif for the station");
            return;
        }

        wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
        if (esp_wifi_init(&cfg) != ESP_OK) {
            ESP_LOGE(TAG, "esp_wifi_init failed - is the ESP32-C6 coprocessor reachable?");
            return;
        }

        ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID,
                                                            &wifi_event, NULL, NULL));
        ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT, ESP_EVENT_ANY_ID,
                                                            &wifi_event, NULL, NULL));
        s_wifi_inited = true;
    }

    wifi_apply_config();
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());
    s_want_conn = true;
    s_retry = 0;
    esp_wifi_connect();
}

/* Used by `!wifi` after new credentials. */
bool net_reconnect(const char *ssid, const char *pass)
{
    if (!net_credentials_save(ssid, pass))
        return false;
    if (!s_wifi_events)
        return false;
    xEventGroupClearBits(s_wifi_events, WIFI_UP_BIT | WIFI_FAIL_BIT);
    if (!s_want_conn) {
        wifi_start();
        return true;
    }
    esp_wifi_stop();
    wifi_apply_config();
    ESP_ERROR_CHECK(esp_wifi_start());
    wifi_retry_stop();
    s_want_conn = true;
    esp_wifi_connect();
    return true;
}

/* ------------------------------------------------------------ tiny JSON in
 *
 * Requests are small and machine-generated, and this reads only the fields the
 * OpenAI chat shape puts in known positions: the messages of the conversation,
 * in order, and max_tokens. A JSON library would be another 30 kB on a board
 * whose remaining RAM is the inference engine's working set. */

static const char *skip_ws(const char *p)
{
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')
        p++;
    return p;
}

/* Pointer to the text of the value of "key", searching from `from`. */
static const char *json_value(const char *from, const char *key)
{
    char pat[64];
    size_t k = strlen(key);

    if (k + 2 >= sizeof(pat))
        return NULL;
    pat[0] = '"';
    memcpy(pat + 1, key, k);
    pat[k + 1] = '"';
    pat[k + 2] = 0;

    const char *p = strstr(from, pat);
    if (!p)
        return NULL;
    p = skip_ws(p + k + 2);
    if (*p != ':')
        return NULL;
    return skip_ws(p + 1);
}

/* Read a JSON string starting at `p` (which must point at the opening quote)
 * into out. Returns the position after the closing quote, or NULL. */
static const char *json_string(const char *p, char *out, size_t cap)
{
    size_t o = 0;

    if (*p != '"')
        return NULL;
    p++;
    while (*p && *p != '"') {
        if (*p == '\\') {
            p++;
            switch (*p) {
            case 'u': {
                unsigned cp = 0;
                int i;
                for (i = 0; i < 4 && isxdigit((unsigned char)p[1 + i]); i++) {
                    char c = p[1 + i];
                    cp = cp * 16 + (unsigned)((c <= '9') ? c - '0'
                                          : ((c | 0x20) - 'a' + 10));
                }
                if (i == 4) {
                    p += 5;
                    /* encode the code point as UTF-8 rather than dropping it */
                    if (cp < 0x80) {
                        if (o + 1 < cap) out[o++] = (char)cp;
                    } else if (cp < 0x800) {
                        if (o + 2 < cap) { out[o++] = (char)(0xC0 | (cp >> 6));
                                            out[o++] = (char)(0x80 | (cp & 0x3F)); }
                    } else {
                        if (o + 3 < cap) { out[o++] = (char)(0xE0 | (cp >> 12));
                                            out[o++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                                            out[o++] = (char)(0x80 | (cp & 0x3F)); }
                    }
                    continue;
                }
                if (o + 1 < cap) out[o++] = *p;
                p++;
                continue;
            }
            case 'n': if (o + 1 < cap) out[o++] = '\n'; p++; continue;
            case 'r': if (o + 1 < cap) out[o++] = '\r'; p++; continue;
            case 't': if (o + 1 < cap) out[o++] = '\t'; p++; continue;
            case 'b': case 'f': p++; continue;
            case 0:   goto done;
            default:  if (o + 1 < cap) out[o++] = *p; p++; continue;
            }
        }
        if (o + 1 < cap)
            out[o++] = *p;
        p++;
    }
done:
    out[o] = 0;
    if (*p == '"')
        p++;
    return p;
}

static bool json_int(const char *from, const char *key, long *out)
{
    const char *p = json_value(from, key);

    if (!p)
        return false;
    char *end = NULL;
    long v = strtol(p, &end, 10);
    if (end == p)
        return false;
    *out = v;
    return true;
}

/* --------------------------------------------------------- tiny JSON out */

typedef struct {
    char  *p;
    size_t cap;
    size_t n;
    bool   over;
} sb_t;

static void sb_add(sb_t *s, const char *text)
{
    size_t l = strlen(text);

    if (s->n + l >= s->cap) {
        s->over = true;
        return;
    }
    memcpy(s->p + s->n, text, l);
    s->n += l;
    s->p[s->n] = 0;
}

static void sb_add_json_string(sb_t *s, const char *text)
{
    sb_add(s, "\"");
    for (const char *c = text; *c; c++) {
        char esc[8];
        unsigned char u = (unsigned char)*c;

        if (u == '"' || u == '\\') {
            esc[0] = '\\'; esc[1] = (char)u; esc[2] = 0;
            sb_add(s, esc);
        } else if (u == '\n') {
            sb_add(s, "\\n");
        } else if (u == '\r') {
            sb_add(s, "\\r");
        } else if (u == '\t') {
            sb_add(s, "\\t");
        } else if (u < 0x20) {
            snprintf(esc, sizeof(esc), "\\u%04x", u);
            sb_add(s, esc);
        } else {
            char one[2] = { (char)u, 0 };
            sb_add(s, one);
        }
    }
    sb_add(s, "\"");
}

/* ---------------------------------------------------------------- output
 *
 * What the model emits is one text stream with marked regions:
 *   <think>...</think> then <tool_call>[...json...]</tool_call>
 * The OpenAI shape wants those separated: message.content,
 * message.reasoning_content and message.tool_calls. */

#define THINK_OPEN  "<think>"
#define THINK_CLOSE "</think>"
#define CALL_OPEN   "<tool_call>"
#define CALL_CLOSE "</tool_call>"

static const char *tag_region(const char *text, const char *open, const char *close,
                              char *out, size_t cap)
{
    const char *a = strstr(text, open);
    const char *b;

    if (!a)
        return NULL;
    b = strstr(a + strlen(open), close);
    if (!b)
        return NULL;
    if (b - a > (ptrdiff_t)cap - 1)
        return NULL;
    memcpy(out, a + strlen(open), (size_t)(b - a) - strlen(open));
    out[b - a - strlen(open)] = 0;
    return b + strlen(close);
}

/* Nothing a reader would see: the model puts a newline between its blocks, so an
 * answer that is only a call carries whitespace where its text would be. */
static bool blank_text(const char *s)
{
    for (; *s; s++)
        if (*s != ' ' && *s != '\t' && *s != '\n' && *s != '\r')
            return false;
    return true;
}

/* Strip the marked regions out of the text: what is left is the answer a user
 * would read. */
static void plain_text(const char *text, char *out, size_t cap)
{
    size_t o = 0;

    for (const char *c = text; *c;) {
        const char *t = strstr(c, THINK_OPEN);
        const char *k = strstr(c, CALL_OPEN);
        const char *stop;

        if (!t) stop = k; else if (!k) stop = t; else stop = (t < k) ? t : k;
        if (!stop) {
            while (*c && o + 1 < cap)
                out[o++] = *c++;
            break;
        }
        while (c < stop && o + 1 < cap)
            out[o++] = *c++;
        {
            const char *close = strstr(stop, (stop == t) ? THINK_CLOSE : CALL_CLOSE);
            if (!close)
                break;
            c = close + ((stop == t) ? strlen(THINK_CLOSE) : strlen(CALL_CLOSE));
        }
    }
    out[o] = 0;
}

/* [{"name":"set_brightness","arguments":{"room":"kitchen","percent":30}}]
 * -> OpenAI's tool_calls, where arguments is a JSON string. */
static const char *brace_end(const char *p)
{
    int depth = 0;
    bool in_str = false;

    for (; *p; p++) {
        if (in_str) {
            if (*p == '\\')
                p++;
            else if (*p == '"')
                in_str = false;
            continue;
        }
        if (*p == '"') {
            in_str = true;
        } else if (*p == '{') {
            depth++;
        } else if (*p == '}') {
            if (--depth == 0)
                return p + 1;
        }
    }
    return NULL;
}

/* The conversation a request asks about: every user and assistant message in the
 * order given, each text unescaped into a slice of `buf`.
 *
 * An assistant turn reaches the board in whichever shape the client kept it: the
 * text this server generated, or the reasoning_content and tool_calls that reply
 * was split into. Both are put back as the text the model wrote, because matching
 * that text against what the lane already decoded is what lets a follow-up turn
 * keep its tokens instead of running them again. A turn that does not match is
 * not wrong - the request is then decoded from the tool prefix, as it was before.
 *
 * Returns the number of turns, 0 when no user message could be read, -1 when the
 * request has more messages than this engine takes, and -2 when it carries a role
 * this prompt has no place for. */
#define NET_TURNS 4

/* A field of one message, and not of the one after it: `limit` is where the next
 * "role" starts. */
static const char *field_in(const char *from, const char *limit, const char *key)
{
    const char *v = json_value(from, key);

    return (v && (!limit || v < limit)) ? v : NULL;
}

static char *str_put(char *d, const char *end, const char *s)
{
    size_t n;

    if (!s || d >= end)
        return d;
    n = strlen(s);
    if (d + n >= end)
        n = (size_t)(end - d - 1);
    memcpy(d, s, n);
    d[n] = 0;
    return d + n;
}

/* One `{"name":…,"arguments":…}` object of the model's own tool-call text,
 * rebuilt from the OpenAI fields. The arguments come back as a JSON string,
 * which unescapes to exactly the object text the model produced. `scratch` is
 * 1024 bytes of the caller's block: this runs on the HTTP task, whose stack
 * also carries the whole inference call. */
static char *put_call(char *d, const char *end, const char *elem, char *scratch)
{
    char *name = scratch;
    char *args = scratch + 64;
    const char *nv = field_in(elem, NULL, "name");
    const char *av = field_in(elem, NULL, "arguments");

    if (!nv || !json_string(nv, name, 64))
        return d;
    args[0] = 0;
    if (av) {
        if (*av == '{') {
            const char *ae = brace_end(av);
            size_t n;

            if (!ae)
                return d;
            n = (size_t)(ae - av);
            if (n > 959)
                n = 959;
            memcpy(args, av, n);
            args[n] = 0;
        } else if (*av == '"') {
            if (!json_string(av, args, 960))
                args[0] = 0;
        }
    }
    d = str_put(d, end, "{\"name\":\"");
    d = str_put(d, end, name);
    d = str_put(d, end, "\",\"arguments\":");
    d = str_put(d, end, args);
    return str_put(d, end, "}");
}

/* One `[ … ]` array: the position of the bracket that closes it, or NULL. Text
 * inside a quoted value is skipped, so a bracket there does not close it early. */
static const char *array_end(const char *p)
{
    int  depth = 0;
    bool in_str = false;

    for (; *p; p++) {
        if (in_str) {
            if (*p == '\\')
                p++;
            else if (*p == '"')
                in_str = false;
            continue;
        }
        if (*p == '"')
            in_str = true;
        else if (*p == '[')
            depth++;
        else if (*p == ']' && --depth == 0)
            return p;
    }
    return NULL;
}

/* The text of an assistant message, back in the form the model wrote it: either
 * the text this server returned, or the reasoning_content and tool_calls that
 * reply was split into. */
static bool assistant_text(const char *after, const char *limit,
                           char *out, size_t cap, char *scratch)
{
    char *elem = scratch + 1024;               /* 512 bytes for one call object */
    char *d  = out, *end = out + cap - 1;
    const char *content = field_in(after, limit, "content");
    const char *reason  = field_in(after, limit, "reasoning_content");
    const char *calls   = field_in(after, limit, "tool_calls");

    out[0] = 0;
    if (content && json_string(content, out, cap) &&
        (strstr(out, CALL_OPEN) || strstr(out, THINK_OPEN)))
        return true;

    d = str_put(d, end, THINK_OPEN);
    if (reason) {
        d[0] = 0;
        if (json_string(reason, d, (size_t)(end - d)))
            d += strlen(d);
    }
    d = str_put(d, end, THINK_CLOSE "\n" CALL_OPEN "[");
    if (calls && *calls == '[') {
        const char *last = array_end(calls);
        const char *p = calls;
        int n = 0;

        while (last && (p = strchr(p, '{')) != NULL && p < last) {
            const char *close = brace_end(p);
            size_t len;

            if (!close || close > last + 1)
                break;
            len = (size_t)(close - p);
            if (len > 511)
                len = 511;
            memcpy(elem, p, len);
            elem[len] = 0;
            if (n++)
                d = str_put(d, end, ",");
            d = put_call(d, end, elem, scratch);
            p = close;
        }
    }
    return str_put(d, end, "]" CALL_CLOSE) != out;
}

static int conversation_from_body(const char *body, char *buf, size_t buf_cap,
                                  nd_turn *tv, int max_turns, char *scratch)
{
    const char *p = body;
    size_t slice = buf_cap / (size_t)max_turns;
    int n = 0, unsupported = 0, saw_user = 0;

    while (p && (p = json_value(p, "role")) != NULL) {
        char role[16];
        const char *after = json_string(p, role, sizeof(role));
        const char *limit;
        char *text;

        if (!after)
            break;
        limit = strstr(after, "\"role\"");
        if (strcmp(role, "user") != 0 && strcmp(role, "assistant") != 0) {
            if (!strcmp(role, "system") || !strcmp(role, "tool") ||
                !strcmp(role, "function") || !strcmp(role, "developer"))
                unsupported = 1;
            p = after;
            continue;
        }
        if (n >= max_turns)
            return -1;
        text = buf + (size_t)n * slice;
        if (role[0] == 'u') {
            const char *c = field_in(after, limit, "content");

            text[0] = 0;
            if (!c || !json_string(c, text, slice))
                { p = after; continue; }
            saw_user = 1;
        } else if (!assistant_text(after, limit, text, slice, scratch)) {
            p = after;
            continue;
        }
        tv[n].role   = (role[0] == 'u') ? "user" : "assistant";
        tv[n].text   = text;
        n++;
        p = after;
    }
    if (!saw_user || n == 0)
        return 0;
    if (unsupported)
        return -2;
    return n;
}

/* `scratch` is 1024 bytes the caller owns: this runs on the HTTP task, whose
 * stack also carries the whole inference call. */
/* Returns how many calls were written; the caller drops the key when that is
 * zero, so a malformed array never shows up as an empty tool_calls. */
static int emit_tool_calls(sb_t *s, const char *array, char *scratch, bool lead_comma)
{
    char *elem = scratch;
    char *raw  = scratch + 512;
    int index = 0;
    const char *p = array;

    sb_add(s, lead_comma ? ",\"tool_calls\":[" : "\"tool_calls\":[");
    while ((p = strchr(p, '{')) != NULL) {
        const char *end = brace_end(p);
        char name[64];
        const char *args;

        if (!end)
            break;
        {
            size_t len = (size_t)(end - p);

            if (len > 511)
                len = 511;
            memcpy(elem, p, len);
            elem[len] = 0;

            args = json_value(elem, "name");
            if (!args || !json_string(args, name, sizeof(name))) {
                p = end;
                continue;
            }
            if (index++)
                sb_add(s, ",");
            {
                char head[80];
                snprintf(head, sizeof(head), "{\"id\":\"call_%d\",\"type\":\"function\",\"function\":{\"name\":",
                         index - 1);
                sb_add(s, head);
            }
            sb_add_json_string(s, name);
            sb_add(s, ",\"arguments\":");
            {
                const char *av = json_value(elem, "arguments");
                bool emitted = false;

                if (av) {
                    if (*av == '{') {
                        const char *ae = brace_end(av);
                        if (ae && (size_t)(ae - av) < 460) {
                            size_t n = (size_t)(ae - av);
                            memcpy(raw, av, n);
                            raw[n] = 0;
                            sb_add_json_string(s, raw);
                            emitted = true;
                        }
                    } else if (*av == '"') {
                        char val[256];
                        if (json_string(av, val, sizeof(val))) {
                            sb_add_json_string(s, val);
                            emitted = true;
                        }
                    }
                }
                if (!emitted)
                    sb_add(s, "\"{}\"");
            }
            sb_add(s, "}}");
        }
        p = end;
    }
    sb_add(s, "]");
    return index;
}

/* --------------------------------------------------------------- handlers */

static void send_json(httpd_req_t *req, sb_t *s)
{
    httpd_resp_set_type(req, "application/json");
    if (s->over) {
        httpd_resp_set_status(req, "500 Internal Server Error");
        httpd_resp_sendstr(req, "{\"error\":{\"message\":\"response did not fit\"}}");
    } else {
        httpd_resp_send(req, s->p, (int)s->n);
    }
}

static void fail_json(httpd_req_t *req, const char *status, const char *msg)
{
    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_status(req, status);
    httpd_resp_sendstr(req, msg);
}

static esp_err_t h_health(httpd_req_t *req)
{
    char *buf = heap_caps_malloc(1024, MALLOC_CAP_SPIRAM);
    size_t ifree = 0, pfree = 0;

    if (!buf)
        return fail_json(req, "503 Unavailable", "{\"error\":{\"message\":\"no memory\"}}"), 0;
    sb_t s = { buf, 1024, 0, false };
    char heap[256];

    engine_heap(&ifree, &pfree);
    sb_add(&s, "{\"status\":\"");
    sb_add(&s, (engine_ready() && wifi_up()) ? "ready" : (engine_ready() ? "no_wifi" : "no_model"));
    sb_add(&s, "\",\"model\":\"");
    sb_add(&s, engine_model_name());
    sb_add(&s, "\",\"app_version\":\"");
    sb_add(&s, engine_app_version());
    sb_add(&s, "\",\"ip\":");
    sb_add_json_string(&s, s_ip);
    snprintf(heap, sizeof(heap),
             ",\"internal_free\":%u,\"largest_internal_block\":%u,"
             "\"psram_free\":%u,\"uptime_s\":%lld,\"clock\":\"%s\",\"max_new_tokens\":%d,"
             "\"model_instances\":%d,\"http_lanes\":%d}",
             (unsigned)ifree, (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
             (unsigned)pfree, (long long)engine_uptime_s(),
             wall_clock_s() ? "sntp" : "unsynced", engine_max_new_tokens(),
             engine_sessions(), s_lanes);
    sb_add(&s, heap);
    send_json(req, &s);
    heap_caps_free(buf);
    return 0;
}

static esp_err_t h_models(httpd_req_t *req)
{
    char *buf = heap_caps_malloc(3072, MALLOC_CAP_SPIRAM);

    if (!buf)
        return fail_json(req, "503 Unavailable", "{\"error\":{\"message\":\"no memory\"}}"), 0;
    sb_t s = { buf, 3072, 0, false };
    char head[192];

    /* The tool set is fixed at boot (the schema is part of the primed prefix),
     * so it is reported here rather than taken from the request. */
    snprintf(head, sizeof(head),
             "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
             "\"created\":0,\"owned_by\":\"cactus\",\"version\":\"%s\","
             "\"max_new_tokens\":%d,"
             "\"context\":{\"positions\":%d,\"prefix_positions\":%d},\"tools\":",
             engine_model_name(), engine_app_version(), engine_max_new_tokens(),
             engine_context_positions(), engine_prefix_positions());
    sb_add(&s, head);
    sb_add(&s, engine_tools_json());
    sb_add(&s, "}]}");
    if (s.over)
        fail_json(req, "503 Unavailable", "{\"error\":{\"message\":\"response too large\"}}");
    else
        send_json(req, &s);
    heap_caps_free(buf);
    return 0;
}

/* Which lane a request came in on, from the URI it matched. Lane 0 is the first
 * port; a handler with no lane attached is treated as the first one. */
static int request_lane(const httpd_req_t *req)
{
    intptr_t ctx = (intptr_t)req->user_ctx;

    return (ctx > 0) ? (int)ctx - 1 : 0;
}

/* ------------------------------------------------------------ streaming out
 *
 * The OpenAI streaming shape: a run of `chat.completion.chunk` events, each with
 * a small delta, then finish_reason, then an event with usage, then [DONE].
 *
 * The engine hands the answer over piece by piece with the model's own markers
 * in it, so the stream is split into the fields OpenAI defines - `content` and
 * `reasoning_content` - and the call block is carried as its text in
 * `tool_call_text`. The parsed `tool_calls` array arrives in the last event,
 * which is where a non-streaming reply puts it: a client that only understands
 * the standard fields still sees the reasoning and the answer live, and the
 * calls as text, and neither path changes what the model produced. */
/* One delta event at a time. sse_scan() never hands out more than 255 bytes, and
 * the worst case for the escaper is 6 bytes per byte, so this covers a delta with
 * the event's own JSON around it and nothing dynamic about it. */
#define SSE_ESC_MAX 2048

typedef struct {
    httpd_req_t *req;
    char   *raw;              /* everything produced so far, for the last event */
    size_t  raw_cap;
    size_t  raw_n;
    size_t  sent;             /* bytes of raw already classified and sent */
    int     region;           /* 0 answer, 1 think, 2 tool_call */
    char   *esc;              /* scratch for one escaped delta */
    const char *id;
    long long created;
    int64_t t_start;
    long   first_ms;          /* time to the first visible piece, -1 = none yet */
    bool   bad;               /* the socket is gone */
} sse_t;

/* JSON-escape src into dst, which has room for cap bytes including the NUL. The
 * return value is what the escaped text would have needed, so a caller can tell
 * a complete delta from one that was cut off - a silent cut here would be a
 * different answer than the same request without `"stream"`. */
static size_t json_escape_into(char *dst, size_t cap, const char *src)
{
    size_t o = 0, want = 0;
    /* keep the last byte for the NUL */
#define PUT(c) do { want++; if (o + 1 < cap) dst[o++] = (char)(c); } while (0)
    for (const unsigned char *p = (const unsigned char *)src; *p; p++) {
        switch (*p) {
        case '"':  PUT('\\'); PUT('"');  break;
        case '\\': PUT('\\'); PUT('\\'); break;
        case '\n': PUT('\\'); PUT('n');  break;
        case '\r': PUT('\\'); PUT('r');  break;
        case '\t': PUT('\\'); PUT('t');  break;
        default:
            if (*p < 0x20) {
                char u[7];
                snprintf(u, sizeof(u), "\\u%04x", *p);
                for (int i = 0; i < 6; i++) PUT(u[i]);
            } else {
                PUT(*p);
            }
        }
    }
    dst[o] = 0;
    return want;
#undef PUT
}

static bool sse_event(httpd_req_t *req, const char *json)
{
    if (httpd_resp_send_chunk(req, "data: ", 6) != ESP_OK) return false;
    if (httpd_resp_send_chunk(req, json, strlen(json)) != ESP_OK) return false;
    if (httpd_resp_send_chunk(req, "\n\n", 2) != ESP_OK) return false;
    return true;
}

/* The last frame of a stream. `[DONE]` is the marker a client reads as the end of
 * the answer; the zero-length chunk is what ends the HTTP body, and without it a
 * client that waits for that - `curl` with no timeout - sits there after the
 * answer has already arrived in full. */
static bool sse_done(httpd_req_t *req)
{
    if (!sse_event(req, "[DONE]"))
        return false;
    return httpd_resp_send_chunk(req, NULL, 0) == ESP_OK;
}

/* One delta event, assembled whole before it is sent: an SSE frame is one
 * `data:` line, so the JSON of an event must not be split across frames. */
static void sse_delta(sse_t *s, const char *field, const char *text)
{
    char   head[320];
    size_t hn, tn, room;

    hn = (size_t)snprintf(head, sizeof(head),
                          "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                          "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"",
                          s->id, s->created, engine_model_name(), field);
    room = SSE_ESC_MAX - hn - 8;              /* the closing 6 bytes + NUL */
    if (hn >= sizeof(head) || room < 64) {
        s->bad = true;                        /* the event would be malformed */
        return;
    }
    tn = json_escape_into(s->esc + hn, room, text);
    if (tn > room - 1) {
        s->bad = true;                        /* ...or cut short */
        return;
    }
    memcpy(s->esc, head, (size_t)hn);
    strcpy(s->esc + hn + tn, "\"}}]}");
    if (!sse_event(s->req, s->esc))
        s->bad = true;
}

/* A tag can arrive split across two pieces, so classify only up to the last
 * byte that cannot be the beginning of one. */
static size_t sse_safe_boundary(const sse_t *s, bool final)
{
    if (final)
        return s->raw_n;
    for (size_t i = s->raw_n; i-- > 0;) {
        if (s->raw[i] != '<')
            continue;
        if (s->raw_n - i < 12)          /* longest tag: <tool_call> */
            return i;
    }
    return s->raw_n;
}

/* The field a piece of text belongs to, by the marker the model put around it. */
static const char *sse_field(int region)
{
    return region == 1 ? "reasoning_content" : region == 2 ? "tool_call_text" : "content";
}

static void sse_scan(sse_t *s, size_t upto)
{
    char run[256];
    size_t rn = 0, i = s->sent;

    while (i < upto && !s->bad) {
        const char *p = s->raw + i;
        int tag = 0, next = s->region;

        if (*p == '<') {
            if (!memcmp(p, THINK_OPEN, sizeof(THINK_OPEN) - 1))        tag = sizeof(THINK_OPEN) - 1,   next = 1;
            else if (!memcmp(p, THINK_CLOSE, sizeof(THINK_CLOSE) - 1)) tag = sizeof(THINK_CLOSE) - 1,  next = 0;
            else if (!memcmp(p, CALL_OPEN, sizeof(CALL_OPEN) - 1))     tag = sizeof(CALL_OPEN) - 1,    next = 2;
            else if (!memcmp(p, CALL_CLOSE, sizeof(CALL_CLOSE) - 1))   tag = sizeof(CALL_CLOSE) - 1,   next = 0;
        }
        if (tag) {
            if (rn) { run[rn] = 0; sse_delta(s, sse_field(s->region), run); rn = 0; }
            s->region = next;
            i += (size_t)tag;
            continue;
        }
        if (rn + 1 >= sizeof(run)) {
            run[rn] = 0;
            sse_delta(s, sse_field(s->region), run);
            rn = 0;
        }
        run[rn++] = *p;
        i++;
    }
    if (rn && !s->bad) {
        run[rn] = 0;
        sse_delta(s, sse_field(s->region), run);
    }
    s->sent = i;
}

static int sse_token_cb(void *ud, const char *piece)
{
    sse_t *s = ud;
    size_t len = strlen(piece);

    if (s->bad)
        return 0;
    if (s->raw_n + len >= s->raw_cap)
        return 0;                       /* the text is capped: end the answer */
    memcpy(s->raw + s->raw_n, piece, len + 1);
    s->raw_n += len;
    sse_scan(s, sse_safe_boundary(s, false));
    if (s->first_ms < 0 && s->sent)
        s->first_ms = (long)((esp_timer_get_time() - s->t_start) / 1000);
    return s->bad ? 0 : 1;
}

static bool json_bool(const char *from, const char *key, bool *out)
{
    const char *p = json_value(from, key);

    if (!p)
        return false;
    if (!strncmp(p, "true", 4)) { *out = true;  return true; }
    if (!strncmp(p, "false", 5)) { *out = false; return true; }
    return false;
}

static esp_err_t h_chat(httpd_req_t *req)
{    char *body  = heap_caps_malloc(NET_BODY_MAX, MALLOC_CAP_SPIRAM);
    char *query = heap_caps_malloc(NET_TURNS * NET_TEXT_MAX, MALLOC_CAP_SPIRAM);
    char *text  = heap_caps_malloc(NET_TEXT_MAX, MALLOC_CAP_SPIRAM);
    char *resp  = heap_caps_malloc(NET_RESP_MAX, MALLOC_CAP_SPIRAM);
    /* think + calls + plain + tool-call scratch, in one block: on the HTTP task
     * these would otherwise sit on an 8 KiB stack that the inference call also
     * needs, and the first version of this handler overflowed it and reset the
     * board mid-request. */
    char *scratch = heap_caps_malloc(2 * NET_MARK_MAX + 2 * NET_TEXT_MAX + 1536,
                                     MALLOC_CAP_SPIRAM);
    nd_turn tv[NET_TURNS];
    esp_err_t rv = 0;
    char chat_id[48];
    char *sse_esc = NULL;
    sse_t sse;

    memset(&sse, 0, sizeof(sse));
    snprintf(chat_id, sizeof(chat_id), "chatcmpl-%lld",
             (long long)(esp_timer_get_time() / 1000000LL));

    if (!body || !query || !text || !resp || !scratch) {
        fail_json(req, "503 Unavailable", "{\"error\":{\"message\":\"no memory for a request\"}}");
        rv = 0;
        goto out;
    }

    int got = httpd_req_recv(req, body, NET_BODY_MAX - 1);
    if (got <= 0) {
        fail_json(req, "400 Bad Request",
                  "{\"error\":{\"message\":\"no request body\",\"type\":\"invalid_request\"}}");
        goto out;
    }
    body[got] = 0;
    if (got == NET_BODY_MAX - 1) {
        fail_json(req, "413 Too Large",
                  "{\"error\":{\"message\":\"request body too large\",\"type\":\"invalid_request\"}}");
        goto out;
    }

    query[0] = 0;
    int turns = conversation_from_body(body, query, NET_TURNS * NET_TEXT_MAX,
                                       tv, NET_TURNS,
                                       scratch + 2 * NET_MARK_MAX + NET_TEXT_MAX + 1024);
    if (turns == 0) {
        fail_json(req, "400 Bad Request",
                  "{\"error\":{\"message\":\"no user message content\",\"type\":\"invalid_request\"}}");
        goto out;
    }
    if (turns == -1) {
        fail_json(req, "400 Bad Request",
                  "{\"error\":{\"message\":\"too many messages\",\"type\":\"invalid_request\"}}");
        goto out;
    }
    if (turns == -2) {
        fail_json(req, "400 Bad Request",
                  "{\"error\":{\"message\":\"this model's prompt has no system or tool turn\","
                  "\"type\":\"invalid_request\"}}");
        goto out;
    }
    if (strcmp(tv[turns - 1].role, "user") != 0) {
        fail_json(req, "400 Bad Request",
                  "{\"error\":{\"message\":\"the last message must be from the user\","
                  "\"type\":\"invalid_request\"}}");
        goto out;
    }
    for (int t = 0; t < turns; t++) {
        if ((int)strlen(tv[t].text) > engine_max_text_bytes()) {
            fail_json(req, "400 Bad Request",
                      "{\"error\":{\"message\":\"one message is longer than this prompt can hold\","
                      "\"type\":\"invalid_request\"}}");
            goto out;
        }
    }

    long max_tokens = engine_max_new_tokens();
    if (json_int(body, "max_tokens", &max_tokens)) {
        if (max_tokens < 1)
            max_tokens = 1;
        if (max_tokens > engine_max_new_tokens())
            max_tokens = engine_max_new_tokens();
    }

    bool want_stream = false;
    json_bool(body, "stream", &want_stream);

    float  conf = -1.0f;
    uint32_t prefill = 0, decoded = 0, cached = 0;
    double pre_ms = 0.0, dec_ms = 0.0;
    engine_reply rep = { text, NET_TEXT_MAX, &conf, &prefill, &decoded,
                         &pre_ms, &dec_ms, &cached, (int)max_tokens, NULL, NULL };

    if (want_stream) {
        sse_esc = malloc(SSE_ESC_MAX);
        if (!sse_esc) {
            fail_json(req, "503 Unavailable",
                      "{\"error\":{\"message\":\"no memory for a stream\",\"type\":\"server_error\"}}");
            goto out;
        }
        httpd_resp_set_type(req, "text/event-stream");
        httpd_resp_set_hdr(req, "Cache-Control", "no-cache");
        sse.req = req;
        sse.raw = text;              /* the engine writes this buffer as it goes;
                                      * the stream reads what is there */
        sse.raw_cap = NET_TEXT_MAX;
        sse.esc = sse_esc;
        sse.id = chat_id;
        sse.created = wall_clock_s();
        sse.t_start = esp_timer_get_time();
        sse.first_ms = -1;
        {
            char open[256];
            snprintf(open, sizeof(open),
                     "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                     "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},"
                     "\"finish_reason\":null}]}",
                     chat_id, sse.created, engine_model_name());
            if (!sse_event(req, open))
                goto out;
        }
        rep.on_token = sse_token_cb;
        rep.on_token_ud = &sse;
    }

    if (!engine_generate_turns(tv, turns, &rep, request_lane(req))) {
        if (want_stream)
            sse_done(req);
        else
            fail_json(req, "503 Unavailable",
                      "{\"error\":{\"message\":\"engine busy or model not ready\",\"type\":\"server_error\"}}");
        goto out;
    }

    if (want_stream) {
        /* Flush what is left, then the two closing events: the parsed calls with
         * the reason it stopped, and the numbers a client would have got from a
         * non-streaming reply. */
        sse_scan(&sse, strlen(text));

        char *calls = scratch + NET_MARK_MAX;
        bool sb_ok = tag_region(text, CALL_OPEN, CALL_CLOSE, calls, NET_MARK_MAX) != NULL &&
                     strchr(calls, '{') != NULL;
        const char *s_finish = sb_ok ? "tool_calls"
                         : ((long)decoded >= max_tokens) ? "length" : "stop";
        sb_t fs = { resp, NET_RESP_MAX, 0, false };
        char part[256];

        snprintf(part, sizeof(part),
                 "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                 "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{",
                 chat_id, sse.created, engine_model_name());
        sb_add(&fs, part);
        if (sb_ok) {
            emit_tool_calls(&fs, calls,
                            scratch + 2 * NET_MARK_MAX + NET_TEXT_MAX + 1024, false);
        }
        snprintf(part, sizeof(part), "},\"finish_reason\":\"%s\"}]}", s_finish);
        sb_add(&fs, part);
        if (fs.over) {
            /* The parsed calls did not fit in the same room a non-streaming
             * reply would have used. Their text was already sent as it was
             * produced, so what a client still needs is why it stopped. */
            snprintf(resp, NET_RESP_MAX,
                     "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                     "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{},"
                     "\"finish_reason\":\"%s\"}]}",
                     chat_id, sse.created, engine_model_name(), s_finish);
        }
        sse_event(req, resp);
        snprintf(resp, NET_RESP_MAX,
                 "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                 "\"model\":\"%s\",\"choices\":[],\"usage\":{\"prompt_tokens\":%u,"
                 "\"completion_tokens\":%u,\"total_tokens\":%u,"
                 "\"prompt_tokens_details\":{\"cached_tokens\":%u}},"
                 "\"confidence\":%.4f,\"timings\":{\"first_token_ms\":%ld,"
                 "\"prefill_ms\":%.0f,\"decode_ms\":%.0f,"
                 "\"decode_tokens_per_second\":%.2f}}",
                 chat_id, sse.created, engine_model_name(),
                 (unsigned)prefill, (unsigned)decoded, (unsigned)(prefill + decoded),
                 (unsigned)cached, conf,
                 sse.first_ms < 0 ? (long)0 : sse.first_ms,
                 pre_ms, dec_ms,
                 dec_ms > 0.0 ? (double)decoded / (dec_ms / 1000.0) : 0.0);
        sse_event(req, resp);
        sse_done(req);
        goto out;
    }

    /* Build the reply. */
    sb_t s = { resp, NET_RESP_MAX, 0, false };
    char head[256];
    const char *s_finish = "stop";
    char *think = scratch;
    char *calls = scratch + NET_MARK_MAX;
    char *plain = scratch + 2 * NET_MARK_MAX;
    size_t think_cap = NET_MARK_MAX, calls_cap = NET_MARK_MAX, plain_cap = NET_TEXT_MAX;
    bool has_block = tag_region(text, CALL_OPEN, CALL_CLOSE, calls, calls_cap) != NULL;
    /* The grammar makes the model close every answer with a <tool_call> tag, and
     * when no tool fits the question that tag holds an empty array. "tool_calls"
     * is therefore only a finish reason when something parseable came out of it;
     * an empty one is an answer with reasoning and no calls, which ends
     * normally. */
    bool has_calls = has_block && strchr(calls, '{') != NULL;
    bool has_think = tag_region(text, THINK_OPEN, THINK_CLOSE, think, think_cap) != NULL;

    plain_text(text, plain, plain_cap);

    snprintf(head, sizeof(head),
             "{\"id\":\"chatcmpl-%lld\",\"object\":\"chat.completion\",\"created\":%lld,"
             "\"model\":\"%s\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":",
             (long long)(esp_timer_get_time() / 1000000LL), wall_clock_s(),
             engine_model_name());
    sb_add(&s, head);

    /* OpenAI's finish reasons, as far as this engine can tell them apart: a tool
     * call, a stop token, or the caller's max_tokens running out mid-answer. */
    if (has_calls)
        s_finish = "tool_calls";
    else if ((long)decoded >= max_tokens)
        s_finish = "length";

    if (blank_text(plain))          /* no user-visible answer: content is null, */
        sb_add(&s, "null");         /* which is what OpenAI does for a call-only reply */
    else
        sb_add_json_string(&s, plain);

    if (has_think) {
        sb_add(&s, ",\"reasoning_content\":");
        sb_add_json_string(&s, think);
    }
    if (has_calls) {
        size_t mark = s.n;
        if (emit_tool_calls(&s, calls,
                            scratch + 2 * NET_MARK_MAX + NET_TEXT_MAX, true) == 0) {
            s.n = mark;           /* roll an incomplete key back */
            s.p[s.n] = 0;
            s.over = false;
        }
    }

    {
        char tail[512];
        snprintf(tail, sizeof(tail),
                 "},\"logprobs\":null,\"finish_reason\":\"%s\"}],"
                 "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
                 "\"prompt_tokens_details\":{\"cached_tokens\":%u}},"
                 "\"confidence\":%.4f,\"timings\":{\"prefill_ms\":%.0f,\"decode_ms\":%.0f,"
                 "\"decode_tokens_per_second\":%.2f}}",
                 s_finish,
                 (unsigned)prefill, (unsigned)decoded, (unsigned)(prefill + decoded),
                 (unsigned)cached,
                 conf, pre_ms, dec_ms,
                 dec_ms > 0.0 ? (double)decoded / (dec_ms / 1000.0) : 0.0);
        sb_add(&s, tail);
    }

    send_json(req, &s);

out:
    free(sse_esc);
    heap_caps_free(scratch);
    heap_caps_free(body);
    heap_caps_free(query);
    heap_caps_free(text);
    heap_caps_free(resp);
    return rv;
}

/* The demo page, held in flash by target_add_binary_data in main/CMakeLists.txt:
 * no internet, no CDN, nothing to install - the browser gets the same bytes the
 * repository has. */
extern const char _binary_index_html_start[];
extern const char _binary_index_html_end[];

static esp_err_t h_index(httpd_req_t *req)
{
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    return httpd_resp_send(req, _binary_index_html_start,
                           (size_t)(_binary_index_html_end - _binary_index_html_start));
}

/* The same information in text, for someone at a terminal rather than a browser. */
static esp_err_t h_endpoints(httpd_req_t *req)
{
    char text[1024];
    char ports[32];
    int  lanes = net_lanes();
    int  base  = CONFIG_NEEDLE_HTTP_PORT;

    if (lanes > 1)
        snprintf(ports, sizeof(ports), "%d and %d", base, base + 1);
    else
        snprintf(ports, sizeof(ports), "%d", base);

    snprintf(text, sizeof(text),
             "needle2 on ESP32-P4. Endpoints:\n"
             "  GET  /                     the demo page (also a live metrics panel)\n"
             "  GET  /endpoints            this list\n"
             "  GET  /health               status, version, free memory\n"
             "  GET  /v1/models            the model and the tools it can call\n"
             "  POST /v1/chat/completions  "
             "{\"messages\":[{\"role\":\"user\",\"content\":\"...\"}],\"max_tokens\":64,\"stream\":false}\n"
             "Earlier user and assistant turns are read as well: a port keeps the "
             "conversation decoded on it, so a follow-up turn pays only for its "
             "new tokens. With \"stream\": true the answer arrives as "
             "chat.completion.chunk events.\n"
             "Answering on port %s. A request uses both cores when it is the only "
             "one in flight; two requests, one per port, are served at the same time.\n",
             ports);
    httpd_resp_set_type(req, "text/plain");
    httpd_resp_sendstr(req, text);
    return 0;
}

/* ------------------------------------------------------------------ start */

/* One listener per lane, on consecutive ports.
 *
 * esp_http_server runs one task per server instance, so a single port cannot
 * answer two requests at the same time no matter how the model is arranged: the
 * handler blocks the loop that would accept the next one. Two instances is the
 * smallest thing that makes "two clients at once" real, and it is also the
 * honest way to show what two cores can and cannot do - see the sessions note
 * in the header of main.c and docs/benchmarks.md.
 *
 * A second port is opened for a second model instance and closed with it, so a
 * board running one session does not pay a task stack and a socket pool for a
 * lane it cannot serve.
 *
 * The lane index travels with the URI registration, so a handler knows which
 * session its request came in for and asks the pool for exactly that one. */
static bool start_lane(int lane)
{
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    httpd_uri_t uris[] = {
        { .uri = "/",                 .method = HTTP_GET,  .handler = h_index,   .user_ctx = NULL },
        { .uri = "/endpoints",       .method = HTTP_GET,  .handler = h_endpoints, .user_ctx = NULL },
        { .uri = "/health",          .method = HTTP_GET,  .handler = h_health,   .user_ctx = NULL },
        { .uri = "/v1/models",      .method = HTTP_GET,  .handler = h_models,   .user_ctx = NULL },
        { .uri = "/v1/chat/completions", .method = HTTP_POST, .handler = h_chat,
          .user_ctx = (void *)(intptr_t)(lane + 1) },     /* +1 so NULL still means "no ctx" */
    };

    cfg.server_port = (uint16_t)(CONFIG_NEEDLE_HTTP_PORT + lane);
    cfg.ctrl_port = (uint16_t)(ESP_HTTPD_DEF_CTRL_PORT + lane);
    cfg.task_priority = 5;              /* below the inference worker */
    cfg.stack_size = 12288;
    cfg.max_uri_handlers = 6;
    cfg.max_open_sockets = 3;
    cfg.lru_purge_enable = true;
    /* A lane's task runs on the core its model instance is assigned to, so two
     * clients are two tasks on two cores. esp_http_server has no way to spread
     * one instance over two cores: its handler blocks the loop that would accept
     * the next request. */
    {
        int core = engine_session_core(lane);
        cfg.core_id = (core >= 0) ? (BaseType_t)core : tskNO_AFFINITY;
    }

    if (lane > 0 && engine_sessions() < 2) {
        ESP_LOGI(TAG, "no second model instance: port %d is not opened",
                 (int)(CONFIG_NEEDLE_HTTP_PORT + lane));
        return false;
    }
    if (httpd_start(&s_http[lane], &cfg) != ESP_OK) {
        ESP_LOGE(TAG, "could not start the HTTP server on port %d",
                 (int)(CONFIG_NEEDLE_HTTP_PORT + lane));
        s_http[lane] = NULL;
        return false;
    }
    for (unsigned i = 0; i < sizeof(uris) / sizeof(uris[0]); i++)
        if (httpd_register_uri_handler(s_http[lane], &uris[i]) != ESP_OK)
            ESP_LOGE(TAG, "could not register %s", uris[i].uri);

    s_lanes = lane + 1;
    printf("EVT net server=on lane=%d port=%d wifi=%s ssid=%s\n", lane,
           (int)(CONFIG_NEEDLE_HTTP_PORT + lane), s_ssid[0] ? "connecting" : "off",
           s_ssid[0] ? s_ssid : "-");
    fflush(stdout);
    return true;
}

/* Bring the network up. This is separate from starting the HTTP server because
 * the board has a lot of other work to do first - reading the weights, opening
 * the model, decoding the tool prefix - and association takes longer than a
 * token does. Starting it here means the radio is connecting while all of that
 * happens, and the first answer is ready minutes earlier. */
void net_network_start(void)
{
    if (s_net_started)
        return;
    s_net_started = true;

    s_wifi_events = xEventGroupCreate();
    if (!s_wifi_events) {
        ESP_LOGE(TAG, "no memory for the event group");
        return;
    }

    esp_err_t nvs_err = nvs_flash_init();
    if (nvs_err == ESP_ERR_NVS_NO_FREE_PAGES || nvs_err == ESP_ERR_NVS_NEW_VERSION_FOUND)
        nvs_flash_erase();

    /* The TCP/IP stack has to be up before anything touches it, including the
     * HTTP server on a board that has no Wi-Fi credentials yet. Without this the
     * first socket call asserts in lwIP (tcpip_send_msg_wait_sem, Invalid mbox)
     * and the app resets. Both calls are idempotent enough to tolerate a stack
     * that ESP-Hosted already brought up. */
    esp_err_t err = esp_event_loop_create_default();
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE)
        ESP_LOGE(TAG, "event loop: %s", esp_err_to_name(err));
    err = esp_netif_init();
    if (err != ESP_OK && err != ESP_FAIL)
        ESP_LOGE(TAG, "esp_netif_init: %s", esp_err_to_name(err));

    creds_load();
    wifi_start();
}

void net_server_start(void)
{
    net_network_start();
    if (!s_wifi_events)
        return;

    if (!start_lane(0))
        return;
    start_lane(1);            /* only opens when a second session is resident */

    ESP_LOGI(TAG, "serving on %d lane%s (health, /v1/models, /v1/chat/completions)",
             CONFIG_NEEDLE_HTTP_PORT, s_lanes > 1 ? "s" : "");
}

/* `!sessions 2` from the console: a second model instance appears at runtime, so
 * its lane has to start answering too. */
bool net_lane_open(int lane)
{
    if (lane < 0 || lane >= (int)(sizeof(s_http) / sizeof(s_http[0])))
        return false;
    if (s_http[lane])
        return true;
    return start_lane(lane);
}

/* Closed before the session it serves is given back, so no listener is left
 * holding a request against a model that is about to be freed. */
void net_lane_close(int lane)
{
    if (lane <= 0 || lane >= (int)(sizeof(s_http) / sizeof(s_http[0])))
        return;
    if (!s_http[lane])
        return;
    httpd_stop(s_http[lane]);
    s_http[lane] = NULL;
    if (lane + 1 >= s_lanes)
        s_lanes = lane;
    printf("EVT net server=off lane=%d port=%d\n", lane,
           (int)(CONFIG_NEEDLE_HTTP_PORT + lane));
    fflush(stdout);
}

/* Console side helpers, so `!net` and `!wifi` can report and reconfigure. */
bool net_is_up(void)
{
    return s_http[0] != NULL;
}

int net_lanes(void)
{
    return s_lanes;
}

bool net_wifi_up(void)
{
    return wifi_up();
}

const char *net_ip(void)
{
    return s_ip;
}

bool net_set_credentials(const char *ssid, const char *pass)
{
    return net_reconnect(ssid, pass);
}
