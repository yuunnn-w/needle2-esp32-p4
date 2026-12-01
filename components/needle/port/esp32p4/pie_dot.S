/* SPDX-License-Identifier: GPL-3.0-only */
/* PIE (xespv) int8 . int16 dot product for the ESP32-P4.
 *
 * PIE is a private 128-bit fixed-point SIMD unit: 8 Q registers and an
 * accumulation register (xacc). There are no intrinsics and GCC does not
 * auto-vectorise to it, so this is written by hand. It exists for one shape -
 * the attention score, which is a 64-element dot product of an int8 K cache
 * entry against an int16 copy of the query head - and for the micro-benchmark
 * that proves it before it is put in front of the model.
 *
 * int32_t nd_pie_dot_i8_i16(const int8_t *k, const int16_t *q, uint32_t n)
 *   a0 = k, a1 = q, a2 = n (n must be a multiple of 16)
 *   returns the sum in a0
 *
 * Two rules that bite, both measured by others and both easy to miss:
 *   - esp.vld.* needs 16-byte aligned addresses. Unaligned data does not fault,
 *     it just reads the wrong bytes, which only shows up as wrong answers on
 *     real data.
 *   - PIE instructions take scalar operands only from a0-a7 or t3+; t0-t2 are
 *     not encodable.
 */
    .text
    .align 4
    .global nd_pie_dot_i8_i16
    .type   nd_pie_dot_i8_i16, @function
nd_pie_dot_i8_i16:
    esp.zero.xacc
1:  esp.vldext.s8.ip q0, q1, a0, 16       /* 16 int8 -> 16 int16 in q0,q1 */
    esp.vld.128.ip   q2, a1, 16           /* 8 int16 */
    esp.vld.128.ip   q3, a1, 16           /* 8 int16 */
    esp.vmulas.s16.xacc q0, q2            /* xacc += q0 * q2 */
    esp.vmulas.s16.xacc q1, q3            /* xacc += q1 * q3 */
    addi  a2, a2, -16
    bgt   a2, zero, 1b                    /* not bge: with bge the tail runs one
                                            extra 16 elements past the end */
    li    a3, 0
    esp.srs.s.xacc a0, a3                 /* horizontal sum of xacc -> a0 */
    ret
    .size nd_pie_dot_i8_i16, .-nd_pie_dot_i8_i16
