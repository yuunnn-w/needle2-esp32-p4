/* SPDX-License-Identifier: GPL-3.0-only */
/* Single source of truth for what the model may call. The same file is kept
 * at ../tools/lights.json for the host harness; this copy is already compacted
 * because Needle was trained on whitespace-free schemas. */
#ifndef TOOLS_SCHEMA_H
#define TOOLS_SCHEMA_H

#define TOOLS_JSON \
"[{\"name\":\"set_brightness\",\"description\":\"Set a room's light brightness as a percentage\"," \
"\"parameters\":{\"type\":\"object\",\"properties\":{" \
"\"room\":{\"type\":\"string\",\"enum\":[\"kitchen\",\"living_room\",\"bedroom\",\"bathroom\"],\"description\":\"which room\"}," \
"\"percent\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":100,\"description\":\"brightness percentage, 0 turns the lights off\"}" \
"},\"required\":[\"room\",\"percent\"]}}]"

/* The request the automated self-test sends, and what a correct call looks like. */
#define SELFTEST_QUERY "dim the kitchen lights to 30 percent"

/* A second request that only makes sense after the first one: `!convcheck` asks
 * for the same tool again in a follow-up turn, to compare answering it from
 * remembered tokens against answering it by decoding those tokens again. */
#define CONV_FOLLOWUP "and the bathroom lights to 0 percent"

#endif
