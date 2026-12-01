/* SPDX-License-Identifier: GPL-3.0-only */
/* Interface between the application (main.c) and the inference server
 * (net_server.c). Plain types only, so the server side does not need the engine
 * headers and cannot reach into model internals. */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* One turn of a conversation, as the caller of the engine writes it. `role` is
 * "user" or "assistant"; `text` is the content of that turn in plain text, with
 * this model's own <think> and <tool_call> markers kept in it for an assistant
 * turn. Both point at the caller's memory and are used only during the call. */
typedef struct {
    const char *role;
    const char *text;
} nd_turn;

/* A piece of generated text, in the order the model produced it - the marked
 * regions (<think>, <tool_call>) are still in it, exactly as they arrive. Set on
 * a request to have the answer streamed out of the engine while it is being
 * written; the engine's own semantics are unchanged either way. Return 0 from
 * the callback to stop generating (what a browser tab closing turns into),
 * non-zero to continue. */
typedef int (*engine_token_cb)(void *ud, const char *piece);

typedef struct {
    char    *text;             /* full generated text, NUL-terminated */
    size_t   text_cap;
    float   *confidence;       /* optional out: <0 when the model has no head */
    uint32_t *prefill_tokens;  /* optional outs */
    uint32_t *decode_tokens;
    double   *prefill_ms;
    double   *decode_ms;
    uint32_t *cached_tokens;   /* prompt tokens this lane did not decode again */
    int      max_new_tokens;   /* in: cap on generated tokens */
    engine_token_cb on_token;  /* in: stream as it goes, or NULL */
    void     *on_token_ud;
} engine_reply;

/* Safe to call from another task. `lane` is the listener the request arrived on
 * (0 for the first port); the engine answers it with the model instance that
 * lane serves, or with a free one if that instance is busy, or waits. Returns
 * false if no model is loaded or the request was rejected before generation.
 *
 * The turns are one conversation: the last turn is the question, and the turns
 * before it are the answer already given and the questions before that. A lane
 * remembers what it decoded for the turns before this request, so a follow-up
 * turn pays only for its own tokens. One user turn is what a single question
 * looks like; engine_generate() is that case written out. */
bool engine_generate_turns(const nd_turn *turns, int n_turns, engine_reply *rep, int lane);
bool engine_generate(const char *query, engine_reply *rep, int lane);

bool        engine_ready(void);
const char *engine_model_name(void);
const char *engine_tools_json(void);
int         engine_max_new_tokens(void);
/* How many positions the model attends to at once, and how many of those the tool
 * prefix takes before any request arrives. A client needs both to know how much of
 * a conversation still fits. Both are 0 until the model is loaded and primed. */
int         engine_context_positions(void);
int         engine_prefix_positions(void);
/* The version this image was built with, from the VERSION file. */
const char *engine_app_version(void);
/* The longest turn text the engine will take rather than quietly cut. */
int         engine_max_text_bytes(void);
int         engine_sessions(void);          /* model instances resident */
int         engine_session_core(int lane);  /* core that lane's instance runs on, -1 */
long long   engine_uptime_s(void);
void        engine_heap(size_t *internal_free, size_t *psram_free);

/* Started from app_main once the model is loaded and primed. The network half is
 * separate and starts at the top of boot, so association overlaps loading. */
void net_network_start(void);
void net_server_start(void);

/* "nvs" when the credentials were typed at the console, "compiled" when they are
 * built into this image (main/wifi_local.h), "none" when there is nothing to
 * connect with. */
const char *net_creds_source(void);

/* A listener exists for a model instance and not for its own sake: opening the
 * second session opens its port, closing the session closes the port. */
bool net_lane_open(int lane);
void net_lane_close(int lane);

/* Back out to the console: `!net` reports, `!wifi` sets credentials and retries. */
void        net_credentials_get(char *ssid, size_t cap, bool *configured);
void        net_clear_credentials(void);
bool        net_is_up(void);
int         net_lanes(void);
bool        net_wifi_up(void);
const char *net_ip(void);
bool        net_set_credentials(const char *ssid, const char *pass);
