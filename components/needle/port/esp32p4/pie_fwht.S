/* SPDX-License-Identifier: GPL-3.0-only */
/* One Hadamard stage on 8-lane int16 values, for the ESP32-P4 PIE unit.
 *
 * void nd_pie_fwht_stage(int16_t *x, uint32_t n, uint32_t len)
 *
 *   a0 x    the group, 16-byte aligned, n int16 values
 *   a1 n    values in the group (a power of two, >= 16)
 *   a2 len  the stage's stride, in elements (a power of two, >= 8)
 *
 * Applies one radix-2 stage to the whole group: for every block of 2*len values
 * and every j in [0, len), a = x[i+j] and b = x[i+j+len] become (a+b)/2 and
 * (a-b)/2. Eight butterflies per pair of registers, two loads, two stores, four
 * vector operations, and no branch on data.
 *
 * The divide by two is what keeps a 16-bit lane from overflowing: a stage's
 * largest magnitude is the previous stage's largest magnitude, so after log2(n)
 * stages the result is H x / n rather than H x. nd_quant.c carries that factor
 * into the per-group coefficient the quantiser computes anyway. Every product
 * goes through SAR, so the division rounds the way CFG says; this kernel sets
 * CFG to round-half-away-from-zero and puts both SAR and CFG back at their
 * reset value before returning, which is what the other kernels in this
 * component assume.
 *
 * len >= 8 is what makes the pairing 16-byte aligned on both sides; the three
 * narrower stages of a group are too narrow to pair whole registers and stay
 * in C (see nd_fwht_s16).
 */
    .text
    .align 4

    .global nd_pie_fwht_stage
    .type   nd_pie_fwht_stage, @function
nd_pie_fwht_stage:
    la                  t3, .Lnd_half
    esp.vldbc.16.ip     q4, t3, 16            /* 0x4000 in every 16-bit lane   */
    li                  t4, 15
    esp.movx.w.sar      t4
    li                  t5, 0x40              /* CFG.vxrm = HALF_UP             */
    esp.movx.w.cfg      t5

    slli                a6, a2, 1             /* stride in bytes                */
    slli                a1, a1, 1             /* value count to byte count      */
    add                 a1, a0, a1            /* one past the group             */

    /* The loads and the stores walk the same eight values but cannot share a
       register: a load has already moved on by the time its result is stored,
       so a3/a5 keep the write side of each pair. */
.Lfw_stage_block:
    add                 a4, a0, a6            /* b side                         */
    add                 a7, a0, a6            /* where this block's a side ends */
    mv                  a3, a0
    mv                  a5, a4
.Lfw_stage_pair:
    esp.vld.128.ip      q0, a0, 16
    esp.vld.128.ip      q1, a4, 16
    esp.vadd.s16        q2, q0, q1
    esp.vsub.s16        q3, q0, q1
    esp.vmul.s16        q2, q2, q4            /* (a+b) >> SAR, rounded         */
    esp.vmul.s16        q3, q3, q4            /* (a-b) >> SAR, rounded         */
    esp.vst.128.ip      q2, a3, 16
    esp.vst.128.ip      q3, a5, 16
    blt                 a0, a7, .Lfw_stage_pair

    mv                  a0, a4                /* next block starts at the b side */
    blt                 a0, a1, .Lfw_stage_block

    li                  t4, 0
    esp.movx.w.sar      t4
    esp.movx.w.cfg      t4
    ret
    .size nd_pie_fwht_stage, .-nd_pie_fwht_stage

    .section .rodata
    .align 16
.Lnd_half:
    .half   0x4000                            /* 0.5 in Q15                     */
    .fill   14, 1, 0
