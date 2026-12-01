/* SPDX-License-Identifier: GPL-3.0-only */
/* Attention output accumulation: one group of 16 output lanes, all attended
 * positions, no per-position extraction.
 *
 *   out[0..16) = sum over positions p of wq[p] * v[p][0..16)
 *
 * The V side is walked as a contiguous run of 16-byte blocks, one block per
 * position. That is the order that makes the accumulation fit the vector unit:
 * QACC is 16 x 32-bit segments and VMULAS.S8.QACC adds 16 products into them,
 * so a whole position of 16 outputs is one instruction, the running sum never
 * leaves the vector unit, and no float accumulator is touched per position. A
 * head's 64 outputs are four runs of this, which is why the caller's cache
 * layout keeps each group's blocks together: four runs then read each byte
 * once.
 *
 * Range: |wq| <= 127 and |v| <= 127, so 256 positions accumulate at most
 * 4.1e6 per segment, which is four orders of magnitude inside int32. Results
 * are saturated, so out-of-range is impossible rather than silently clipped.
 *
 * Two kernels, same sums:
 *
 *   nd_pie_vacc16     load weight, load block, accumulate - 3 per position.
 *   nd_pie_vacc16_f   the block load folded into the previous position's
 *                     accumulate, one-deep pipeline like pie_gemv.S - 2 per
 *                     position, and it reads 16 bytes past the last block.
 *
 * void nd_pie_vacc16*(const int8_t *v, const int8_t *wq, uint32_t nkeys,
 *                    int32_t *out)
 *   a0 v      nkeys*16 bytes, 16-byte aligned
 *   a1 wq     one signed byte per position
 *   a2 nkeys  positions to accumulate
 *   a3 out    16 int32, 4-byte aligned
 */

    .text
    .align 4

    .global nd_pie_vacc16
    .type   nd_pie_vacc16, @function
nd_pie_vacc16:
    esp.zero.qacc
    beqz              a2, .Lv_store

.Lv_loop:
    esp.vldbc.8.ip         q0, a1, 1        /* this position's quantised weight */
    esp.vld.128.ip         q1, a0, 16       /* its 16 cached v bytes           */
    esp.vmulas.s8.qacc     q1, q0
    addi                   a2, a2, -1
    bgtz                   a2, .Lv_loop

.Lv_store:
    esp.st.qacc.l.l.128.ip a3, 16           /* the four 128-bit pieces of QACC, */
    esp.st.qacc.l.h.128.ip a3, 16           /* lowest first: 16 int32 in total, */
    esp.st.qacc.h.l.128.ip a3, 16           /* which piece holds which group of  */
    esp.st.qacc.h.h.128.ip a3, 16           /* lanes is fixed by the `!micro` run */
    ret
    .size nd_pie_vacc16, .-nd_pie_vacc16

    .global nd_pie_vacc16_f
    .type   nd_pie_vacc16_f, @function
nd_pie_vacc16_f:
    esp.zero.qacc
    beqz              a2, .Lv_store_f
    esp.vld.128.ip      q1, a0, 16          /* fill: the first block */

.Lv_loop_f:
    esp.vldbc.8.ip         q0, a1, 1
    esp.vmulas.s8.qacc.ld.ip q1, a0, 16, q1, q0
    addi                   a2, a2, -1
    bgtz                   a2, .Lv_loop_f

.Lv_store_f:
    esp.st.qacc.l.l.128.ip a3, 16
    esp.st.qacc.l.h.128.ip a3, 16
    esp.st.qacc.h.l.128.ip a3, 16
    esp.st.qacc.h.h.128.ip a3, 16
    ret
    .size nd_pie_vacc16_f, .-nd_pie_vacc16_f
