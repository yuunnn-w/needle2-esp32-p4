/* SPDX-License-Identifier: GPL-3.0-only */
/* 2-bit code-mask matvec for the ESP32-P4 PIE unit.
 *
 * The algebra and the buffer layout are specified in nd_quant.h. This is the
 * fast form of the same arithmetic; nd_quant.c keeps a one-weight-at-a-time C
 * version of it, which is what `!micro` holds this to.
 *
 * What one group of codes costs: read its 32 packed bytes as two 16-byte
 * lanes, then four times - mask the low code bit of every byte and
 * multiply-add it against the matching block of the quantised activation, mask
 * the high code bit against the second copy, then shift every byte by two so
 * the next code plane arrives in bits 0-1. 16 weights per multiply, one
 * accumulator for both code planes, no table, no gather, no branch on data.
 *
 * Three kernels are here, all producing the same sums; `!micro` measures them
 * against each other and nd_cq_int_pie picks one:
 *
 *   nd_pie_gemv2_rows     vld + vmulas per block. Kept as the reference.
 *   nd_pie_gemv2_rows_fl  each vmulas carries the load of the block the *next*
 *                         one uses (VMULAS.S8.XACC.LD.IP multiplies with what is
 *                         in the register and only then fills it), so q6/q7
 *                         alternate as a one-deep pipeline. Needs one 16-byte
 *                         block of xq past the end of the row, which
 *                         nd_cq_int_act_bytes reserves.
 *   nd_pie_gemv2_rows_pf  the same walk with one dead scalar load per group,
 *                         64 bytes ahead of the codes: it starts the cache fill
 *                         for the next line of weights instead of waiting for the
 *                         line being read now.
 *
 * void nd_pie_gemv2_rows*(const uint8_t *packed, const uint16_t *norms,
 *                         const int8_t *xq, const float *coef, float *y,
 *                         uint32_t ngroup, uint32_t r0, uint32_t r1)
 *
 *   a0 packed  weights, ngroup*32 bytes per row, walked continuously
 *   a1 norms   fp16 group norms, ngroup per row, walked continuously
 *   a2 xq      per group, per code plane: 32 bytes of xa, then 32 of xb
 *   a3 coef    per group: pre (float), k (float)
 *   a4 y       row outputs, walked continuously
 *   a5 ngroup  groups per row      a6 r0 first row   a7 r1 one past the last
 *
 * The caller guarantees group == ND_CQ_INT_GROUP (128 weights, 32 bytes) and
 * bits == 2, and that every group norm is a positive normal fp16 number -
 * nd_model_open checks that before any of these kernels run. `packed` including
 * every 32-byte group inside it, and `xq`, must be 16-byte aligned:
 * esp.vld.* does not fault on a misaligned address, it reads the wrong bytes.
 *
 * PIE has no intrinsics and GCC never touches it, so the vector registers are
 * free here. PIE encodes scalar operands only from a0-a7 and t3 upward, which
 * is why the temporaries below start at t3; t6 stays 0 for SRS, and the fp16
 * exponent rebias constant lives in s2 because nothing else needs a register
 * across the whole call.
 */

/* One code plane of one group: both code bits of 32 weights, plain loads. */
    .macro  PIE_PLANE
    esp.andq                  q5, q3, q0
    esp.vld.128.ip            q6, a2, 16
    esp.vmulas.s8.xacc        q5, q6
    esp.andq                  q5, q4, q0
    esp.vld.128.ip            q7, a2, 16
    esp.vmulas.s8.xacc        q5, q7
    esp.andq                  q5, q3, q1
    esp.vld.128.ip            q6, a2, 16
    esp.vmulas.s8.xacc        q5, q6
    esp.andq                  q5, q4, q1
    esp.vld.128.ip            q7, a2, 16
    esp.vmulas.s8.xacc        q5, q7
    esp.vsld.8                q3, q3, q2
    esp.vsld.8                q4, q4, q2
    .endm

/* The same four blocks, each multiply loading the block the next one needs.
 * q6 holds the first block when this is entered and q7 is filled by it. */
    .macro  PIE_PLANE_FL
    esp.andq                        q5, q3, q0
    esp.vmulas.s8.xacc.ld.ip  q7, a2, 16, q5, q6
    esp.andq                        q5, q4, q0
    esp.vmulas.s8.xacc.ld.ip  q6, a2, 16, q5, q7
    esp.andq                        q5, q3, q1
    esp.vmulas.s8.xacc.ld.ip  q7, a2, 16, q5, q6
    esp.andq                        q5, q4, q1
    esp.vmulas.s8.xacc.ld.ip  q6, a2, 16, q5, q7
    esp.vsld.8                      q3, q3, q2
    esp.vsld.8                      q4, q4, q2
    .endm

/* The last plane of a group: the codes are reloaded for the next row group, so
 * the two shifts would be thrown away. */
    .macro  PIE_PLANE_LAST
    esp.andq                        q5, q3, q0
    esp.vmulas.s8.xacc.ld.ip  q7, a2, 16, q5, q6
    esp.andq                        q5, q4, q0
    esp.vmulas.s8.xacc.ld.ip  q6, a2, 16, q5, q7
    esp.andq                        q5, q3, q1
    esp.vmulas.s8.xacc.ld.ip  q7, a2, 16, q5, q6
    esp.andq                        q5, q4, q1
    esp.vmulas.s8.xacc.ld.ip  q6, a2, 16, q5, q7
    .endm

    .macro  PIE_PLANE_LAST_V0
    esp.andq                  q5, q3, q0
    esp.vld.128.ip            q6, a2, 16
    esp.vmulas.s8.xacc        q5, q6
    esp.andq                  q5, q4, q0
    esp.vld.128.ip            q7, a2, 16
    esp.vmulas.s8.xacc        q5, q7
    esp.andq                  q5, q3, q1
    esp.vld.128.ip            q6, a2, 16
    esp.vmulas.s8.xacc        q5, q6
    esp.andq                  q5, q4, q1
    esp.vld.128.ip            q7, a2, 16
    esp.vmulas.s8.xacc        q5, q7
    .endm

/* Load the three vector constants. */
    .macro  PIE_CONST
    la                  t3, .Lnd_planes
    esp.vldbc.8.ip      q0, t3, 16            /* 0x01: low code bit of each byte */
    esp.vldbc.8.ip      q1, t3, 16            /* 0x02: high code bit             */
    esp.vldbc.8.ip      q2, t3, 16            /* -2: next code plane to bits 0-1 */
    .endm

/* Move the three continuous walks to row r0. */
    .macro  PIE_ROW_OFFSET
    slli                t4, a5, 5             /* ngroup*32 = weight bytes per row */
    mul                 t5, a6, t4
    add                 a0, a0, t5
    mul                 t5, a6, a5
    slli                t5, t5, 1             /* norms are two bytes each         */
    add               a1, a1, t5
    slli                t5, a6, 2
    add                 a4, a4, t5
    .endm

/* Finish one group: take the integer sum out of XACC, turn it into
 * norm * (pre + k * sum), and add that into the row accumulator f7.
 *
 * The fp16 -> fp32 step is three instructions because every norm here is a
 * positive normal number: shifting the bits left by 13 puts the mantissa where
 * fp32 wants it and leaves the raw fp16 exponent in bits 27..23, and adding
 * 112 << 23 turns that into the fp32 biased exponent with no carry into the
 * mantissa. */
    .macro  PIE_TAIL loop
    esp.srs.s.xacc            t4, t6
    fcvt.s.w                  f0, t4
    flw                       f1, 4(a3)       /* k  */
    flw                       f2, 0(a3)       /* pre */
    fmadd.s                   f0, f0, f1, f2
    addi                      a3, a3, 8
    lhu                       t5, 0(a1)
    addi                      a1, a1, 2
    slli                      t4, t5, 13
    add                       t4, t4, s2
    fmv.w.x                   f1, t4
    fmadd.s                   f7, f0, f1, f7
    esp.zero.xacc
    addi                      t3, t3, -1
    bgt                       t3, zero, .L\loop
    .endm

/* Finish one group keeping only the integer sum: everything the float tail does
 * (read the group's norm and coefficients, convert, scale, accumulate into the
 * row) is left out. Measurement only - `!micro mask_is` prices how much of this
 * walk is the read/mask/multiply stream and how much is that tail. */
    .macro  PIE_TAIL_IS loop
    esp.srs.s.xacc            t4, t6
    sw                        t4, 0(a4)
    addi                      a4, a4, 4
    esp.zero.xacc
    addi                      t3, t3, -1
    bgt                       t3, zero, .L\loop
    .endm

    .text
    .align 4

/* --------------------------------------------------------------------------
 * v0: load, then multiply. Reference kernel.
 * -------------------------------------------------------------------------- */
    .global nd_pie_gemv2_rows
    .type   nd_pie_gemv2_rows, @function
nd_pie_gemv2_rows:
    addi              sp, sp, -24
    sw                s0, 0(sp)
    sw                s1, 8(sp)
    sw                s2, 16(sp)

    mv                s0, a2                /* xq base, restarted for every row */
    mv                s1, a3                /* coef base, same                  */
    lui               s2, 0x38000           /* 112 << 23, the fp16 -> fp32 exponent rebias */

    PIE_CONST
    PIE_ROW_OFFSET

    li                t6, 0
    esp.zero.xacc

.Lrow:
    bge               a6, a7, .Ldone
    mv                a2, s0
    mv                a3, s1
    mv                t3, a5                /* groups left in this row */
    fmv.w.x           f7, t6                /* the row accumulator */

.Lgroup:
    esp.vld.128.ip    q3, a0, 16            /* this group's packed codes */
    esp.vld.128.ip    q4, a0, 16

    PIE_PLANE
    PIE_PLANE
    PIE_PLANE
    PIE_PLANE_LAST_V0

    PIE_TAIL        group

    fsw               f7, 0(a4)
    addi              a4, a4, 4
    addi              a6, a6, 1
    j                 .Lrow

.Ldone:
    lw                s0, 0(sp)
    lw                s1, 8(sp)
    lw                s2, 16(sp)
    addi              sp, sp, 24
    ret
    .size nd_pie_gemv2_rows, .-nd_pie_gemv2_rows

/* --------------------------------------------------------------------------
 * fl: same walk, one-deep load pipeline folded into the multiplies.
 * -------------------------------------------------------------------------- */
    .global nd_pie_gemv2_rows_fl
    .type   nd_pie_gemv2_rows_fl, @function
nd_pie_gemv2_rows_fl:
    addi              sp, sp, -24
    sw                s0, 0(sp)
    sw                s1, 8(sp)
    sw                s2, 16(sp)

    mv                s0, a2
    mv                s1, a3
    lui               s2, 0x38000

    PIE_CONST
    PIE_ROW_OFFSET

    li                t6, 0
    esp.zero.xacc

.Lrow_fl:
    bge               a6, a7, .Ldone_fl
    mv                a2, s0
    mv                a3, s1
    mv                t3, a5
    fmv.w.x           f7, t6
    esp.vld.128.ip    q6, a2, 16            /* fill the pipeline: first block */

.Lgroup_fl:
    esp.vld.128.ip    q3, a0, 16
    esp.vld.128.ip    q4, a0, 16

    PIE_PLANE_FL
    PIE_PLANE_FL
    PIE_PLANE_FL
    PIE_PLANE_LAST

    PIE_TAIL        group_fl

    fsw               f7, 0(a4)
    addi              a4, a4, 4
    addi              a6, a6, 1
    j                 .Lrow_fl

.Ldone_fl:
    lw                s0, 0(sp)
    lw                s1, 8(sp)
    lw                s2, 16(sp)
    addi              sp, sp, 24
    ret
    .size nd_pie_gemv2_rows_fl, .-nd_pie_gemv2_rows_fl

/* --------------------------------------------------------------------------
 * pf: fl plus a dead scalar load 64 bytes ahead of the codes, so the cache
 * fill for the next line of weights starts while this group is being worked.
 * With 64-byte lines and 32 bytes of codes per group that line is the one two
 * groups away, which is a full group of arithmetic of cover.
 * -------------------------------------------------------------------------- */
    .global nd_pie_gemv2_rows_pf
    .type   nd_pie_gemv2_rows_pf, @function
nd_pie_gemv2_rows_pf:
    addi              sp, sp, -24
    sw                s0, 0(sp)
    sw                s1, 8(sp)
    sw                s2, 16(sp)

    mv                s0, a2
    mv                s1, a3
    lui               s2, 0x38000

    PIE_CONST
    PIE_ROW_OFFSET

    li                t6, 0
    esp.zero.xacc

.Lrow_pf:
    bge               a6, a7, .Ldone_pf
    mv                a2, s0
    mv                a3, s1
    mv                t3, a5
    fmv.w.x           f7, t6
    esp.vld.128.ip    q6, a2, 16

.Lgroup_pf:
    lw                t4, 64(a0)            /* start the fill of the next line */
    esp.vld.128.ip    q3, a0, 16
    esp.vld.128.ip    q4, a0, 16

    PIE_PLANE_FL
    PIE_PLANE_FL
    PIE_PLANE_FL
    PIE_PLANE_LAST

    PIE_TAIL        group_pf

    fsw               f7, 0(a4)
    addi              a4, a4, 4
    addi              a6, a6, 1
    j                 .Lrow_pf

.Ldone_pf:
    lw                s0, 0(sp)
    lw                s1, 8(sp)
    lw                s2, 16(sp)
    addi              sp, sp, 24
    ret
    .size nd_pie_gemv2_rows_pf, .-nd_pie_gemv2_rows_pf

/* --------------------------------------------------------------------------
 * is: the fl walk, stopped at each group's integer sum.
 *
 * Measurement only. The float tail of a group - read its norm and two
 * coefficients, convert, scale, add into the row accumulator - is a dozen of the
 * ~52 instructions a group costs, and none of it touches the bus. This kernel is
 * the same stream without that tail, so the difference prices what hiding the
 * tail on another core could ever buy: if this still takes what the full walk
 * takes, the walk is bound by the reads and there is nothing to hide.
 *
 * void nd_pie_gemv2_rows_is(const uint8_t *packed, const uint16_t *norms,
 *                           const int8_t *xq, const float *coef, float *sums,
 *                           uint32_t ngroup, uint32_t r0, uint32_t r1)
 *
 * `sums` holds ngroup int32 per row. The norms and coefficients are passed to
 * keep the call shape of the kernels being compared; they are not read here.
 * -------------------------------------------------------------------------- */
    .global nd_pie_gemv2_rows_is
    .type   nd_pie_gemv2_rows_is, @function
nd_pie_gemv2_rows_is:
    addi              sp, sp, -8
    sw                s0, 0(sp)

    mv                s0, a2                /* xq base, restarted for every row */
    PIE_CONST

    /* Move the two weight walks to row r0. The output is NOT offset: the caller
     * hands a buffer that starts at row r0, which is how a block at a time fits
     * in internal RAM. */
    slli                t4, a5, 5
    mul                 t5, a6, t4
    add                 a0, a0, t5
    mul                 t5, a6, a5
    slli                t5, t5, 1
    add                 a1, a1, t5

    li                t6, 0
    esp.zero.xacc

.Lrow_is:
    bge               a6, a7, .Ldone_is
    mv                a2, s0
    mv                t3, a5                /* groups left in this row */
    esp.vld.128.ip    q6, a2, 16            /* fill the pipeline */

.Lgroup_is:
    esp.vld.128.ip    q3, a0, 16
    esp.vld.128.ip    q4, a0, 16

    PIE_PLANE_FL
    PIE_PLANE_FL
    PIE_PLANE_FL
    PIE_PLANE_LAST

    PIE_TAIL_IS       group_is

    addi              a6, a6, 1
    j                 .Lrow_is

.Ldone_is:
    lw                s0, 0(sp)
    addi              sp, sp, 8
    ret
    .size nd_pie_gemv2_rows_is, .-nd_pie_gemv2_rows_is

/* --------------------------------------------------------------------------
 * w8: a matvec over int8 weights (the 4-bit codebooks applied once, at open).
 *
 * With the codebook already in the bytes there is nothing to mask and nothing
 * to shift: 16 weights per multiply, two streams, and both operands of a
 * multiply are loaded one block ahead of the multiply that uses them - one
 * folded load and one plain load per block. 16 instructions per 128 weights
 * against the 40 a 2-bit group costs, which is what makes the weight stream,
 * not the arithmetic, the limit.
 *
 * Same tail as the 2-bit kernels (group norm, then pre + k * sum), same
 * guarantees about alignment and norm values; here coef[g][0] is always 0 and
 * coef[g][1] carries the codebook and activation scales.
 *
 * void nd_pie_w8_rows(const int8_t *w, const uint16_t *norms,
 *                     const int8_t *xq, const float *coef, float *y,
 *                     uint32_t ngroup, uint32_t r0, uint32_t r1)
 *
 *   r0/r1 are rows of the tensor, so `w` and `norms` are moved to row r0 - but
 *   `y` is written from its first element: a tensor stored as int8 is also used
 *   as row slices (one layer's mHC rows), and the caller already points `y` at
 *   where its slice belongs.
 *
 * The caller guarantees group == ND_CQ_INT_GROUP, and both `w` (including 16
 * bytes past the last row) and `xq` have that much room: the pipeline reads one
 * block past the end of every row.
 * -------------------------------------------------------------------------- */
    .macro  PIE_W8_BLOCK
    esp.vmulas.s8.xacc.ld.ip  q6, a2, 16, q7, q6
    esp.vld.128.ip            q7, a0, 16
    .endm

    .global nd_pie_w8_rows
    .type   nd_pie_w8_rows, @function
nd_pie_w8_rows:
    addi              sp, sp, -24
    sw                s0, 0(sp)
    sw                s1, 8(sp)
    sw                s2, 16(sp)

    mv                s0, a2                /* xq base, restarted for every row */
    mv                s1, a3                /* coef base, same                  */
    lui               s2, 0x38000           /* 112 << 23, the fp16 -> fp32 rebias */

    /* Move the two packed walks to row r0: a row is ngroup*128 weight bytes.
     * `y` stays where the caller put it (see the contract above). */
    slli              t4, a5, 7
    mul               t5, a6, t4
    add               a0, a0, t5
    mul               t5, a6, a5
    slli              t5, t5, 1
    add               a1, a1, t5

    li                t6, 0
    esp.zero.xacc

.Lrow_w8:
    bge               a6, a7, .Ldone_w8
    mv                a2, s0
    mv                a3, s1
    mv                t3, a5
    fmv.w.x           f7, t6
    esp.vld.128.ip    q6, a2, 16            /* fill both pipelines: block 0 */
    esp.vld.128.ip    q7, a0, 16

.Lgroup_w8:
    lw                t4, 128(a0)           /* dead loads: pull the line the next
                                             * group of weights will read. The
                                             * scalar side of this core streams
                                             * at several times the rate a 16-byte
                                             * vector load does, and a group here
                                             * has too little arithmetic to hide
                                             * the wait any other way. */
    lw                t5, 136(a0)
    PIE_W8_BLOCK
    PIE_W8_BLOCK
    PIE_W8_BLOCK
    PIE_W8_BLOCK
    PIE_W8_BLOCK
    PIE_W8_BLOCK
    PIE_W8_BLOCK
    PIE_W8_BLOCK

    PIE_TAIL        group_w8

    fsw               f7, 0(a4)
    addi              a4, a4, 4
    addi              a6, a6, 1
    addi              a0, a0, -16           /* the pipeline read one block past
                                             * this row: put the next row back on
                                             * its own first byte */
    j                 .Lrow_w8

.Ldone_w8:
    lw                s0, 0(sp)
    lw                s1, 8(sp)
    lw                s2, 16(sp)
    addi              sp, sp, 24
    ret
    .size nd_pie_w8_rows, .-nd_pie_w8_rows

/* --------------------------------------------------------------------------
 * p2 / p4: the same walk with the streams held in several slots.
 *
 * `nd_pie_w8_rows` keeps one register per stream and refills the register the
 * multiply has just read, so the next multiply cannot start until that load has
 * finished: a group is eight blocks of load-wait-load-wait, and the only
 * arithmetic in between is the group tail. That is what costs 3.9 cycles per
 * weight here while the 2-bit kernels reach 2.0 with a quarter of the bytes.
 *
 * The pipelined versions put the streams in two (`p2`) or four (`p4`) registers
 * each and refill the slot that was consumed four (two) blocks earlier, so a
 * load has the intervening blocks - and the group tail - to complete in. A group
 * is eight blocks, so the slot pattern repeats exactly at the group boundary and
 * the weight walk needs no per-row re-alignment or re-priming at all: it simply
 * runs across the tensor. The activation walk does restart per row, so only the
 * activation slots are re-primed.
 *
 * Callers must give 64 bytes of slack past both the end of a row's weights and
 * the end of the activation: the last blocks of a group read four ahead, which
 * is the price of the depth.
 * -------------------------------------------------------------------------- */
    .macro  PIE_W8_D2 wslot, aslot
    esp.vmulas.s8.xacc.ld.ip  \aslot, a2, 16, \wslot, \aslot
    esp.vld.128.ip            \wslot, a0, 16
    .endm

    .global nd_pie_w8_rows_p2
    .type   nd_pie_w8_rows_p2, @function
nd_pie_w8_rows_p2:
    addi              sp, sp, -24
    sw                s0, 0(sp)
    sw                s1, 8(sp)
    sw                s2, 16(sp)

    mv                s0, a2
    mv                s1, a3
    lui               s2, 0x38000

    slli              t4, a5, 7
    mul               t5, a6, t4
    add               a0, a0, t5
    mul               t5, a6, a5
    slli              t5, t5, 1
    add               a1, a1, t5

    li                t6, 0
    esp.zero.xacc
    esp.vld.128.ip            q0, a0, 16    /* prime the weight slots once     */
    esp.vld.128.ip            q1, a0, 16

.Lrow_w8_p2:
    bge               a6, a7, .Ldone_w8_p2
    mv                a2, s0
    mv                a3, s1
    mv                t3, a5
    fmv.w.x           f7, t6
    esp.vld.128.ip            q2, a2, 16    /* the activation walk restarts     */
    esp.vld.128.ip            q3, a2, 16

.Lgroup_w8_p2:
    PIE_W8_D2       q0, q2
    PIE_W8_D2       q1, q3
    PIE_W8_D2       q0, q2
    PIE_W8_D2       q1, q3
    PIE_W8_D2       q0, q2
    PIE_W8_D2       q1, q3
    PIE_W8_D2       q0, q2
    PIE_W8_D2       q1, q3

    PIE_TAIL        group_w8_p2

    fsw               f7, 0(a4)
    addi              a4, a4, 4
    addi              a6, a6, 1
    j                 .Lrow_w8_p2

.Ldone_w8_p2:
    lw                s0, 0(sp)
    lw                s1, 8(sp)
    lw                s2, 16(sp)
    addi              sp, sp, 24
    ret
    .size nd_pie_w8_rows_p2, .-nd_pie_w8_rows_p2

    .macro  PIE_W8_D4 wslot, aslot
    esp.vmulas.s8.xacc.ld.ip  \aslot, a2, 16, \wslot, \aslot
    esp.vld.128.ip            \wslot, a0, 16
    .endm

    .global nd_pie_w8_rows_p4
    .type   nd_pie_w8_rows_p4, @function
nd_pie_w8_rows_p4:
    addi              sp, sp, -24
    sw                s0, 0(sp)
    sw                s1, 8(sp)
    sw                s2, 16(sp)

    mv                s0, a2
    mv                s1, a3
    lui               s2, 0x38000

    slli              t4, a5, 7
    mul               t5, a6, t4
    add               a0, a0, t5
    mul               t5, a6, a5
    slli              t5, t5, 1
    add               a1, a1, t5

    li                t6, 0
    esp.zero.xacc
    esp.vld.128.ip            q0, a0, 16
    esp.vld.128.ip            q1, a0, 16
    esp.vld.128.ip            q2, a0, 16
    esp.vld.128.ip            q3, a0, 16

.Lrow_w8_p4:
    bge               a6, a7, .Ldone_w8_p4
    mv                a2, s0
    mv                a3, s1
    mv                t3, a5
    fmv.w.x           f7, t6
    esp.vld.128.ip            q4, a2, 16
    esp.vld.128.ip            q5, a2, 16
    esp.vld.128.ip            q6, a2, 16
    esp.vld.128.ip            q7, a2, 16

.Lgroup_w8_p4:
    PIE_W8_D4       q0, q4
    PIE_W8_D4       q1, q5
    PIE_W8_D4       q2, q6
    PIE_W8_D4       q3, q7
    PIE_W8_D4       q0, q4
    PIE_W8_D4       q1, q5
    PIE_W8_D4       q2, q6
    PIE_W8_D4       q3, q7

    PIE_TAIL        group_w8_p4

    fsw               f7, 0(a4)
    addi              a4, a4, 4
    addi              a6, a6, 1
    j                 .Lrow_w8_p4

.Ldone_w8_p4:
    lw                s0, 0(sp)
    lw                s1, 8(sp)
    lw                s2, 16(sp)
    addi              sp, sp, 24
    ret
    .size nd_pie_w8_rows_p4, .-nd_pie_w8_rows_p4

/* Four 16-byte blocks: the broadcast loads above advance by 16 each time. */
    .section .rodata
    .align 16
.Lnd_planes:
    .byte   0x01
    .fill   15, 1, 0
    .byte   0x02
    .fill   15, 1, 0
    .byte   0xFE                      /* VSLD.8 reads a signed 4-bit shift */
    .fill   15, 1, 0
    .fill   16, 1, 0
