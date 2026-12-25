// Apple arm64. Two local frames share no memory locations.
// OUTER_SAVE, OUTER_REG and INNER_DEST are supplied by the build.
.text
.p2align 2
#ifdef SHIFT
.rept 11
    nop
.endr
#endif
.globl _pairs
_pairs:
    stp x25, x26, [sp, #-32]!
    stp x29, x30, [sp, #16]
    add x29, sp, #16
    mov x2, #0
Lloop:
    mov x25, x1
    mov x13, x1
    bl Louter
    subs x0, x0, #1
    b.ne Lloop
    // Check the trip count and both visible final values outside the loop.
    add x0, x2, x13, lsl #32
    add x0, x0, x25, lsl #40
    ldp x29, x30, [sp, #16]
    ldp x25, x26, [sp], #32
    ret
Louter:
    stp x26, OUTER_SAVE, [sp, #-80]!
    stp x24, x23, [sp, #16]
    stp x22, x21, [sp, #32]
    stp x20, x19, [sp, #48]
    stp x29, x30, [sp, #64]
    add x29, sp, #64
    mov x25, #3
    bl Linner
    ldp x29, x30, [sp, #64]
    ldp x20, x19, [sp, #48]
    ldp x22, x21, [sp, #32]
    ldp x24, x23, [sp, #16]
    ldp x26, OUTER_REG, [sp], #80
    ret
Linner:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    sub sp, sp, #64
    stp x26, x25, [sp]
    stp x24, x23, [sp, #16]
    stp x22, x21, [sp, #32]
    stp x20, x19, [sp, #48]
    bl Lleaf
    ldp x20, x19, [sp, #48]
    ldp x22, x21, [sp, #32]
    ldp x24, x23, [sp, #16]
    ldp x26, INNER_DEST, [sp]
    add sp, sp, #64
    ldp x29, x30, [sp], #16
    ret
Lleaf:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    add x2, x2, #1
    ldp x29, x30, [sp], #16
    ret
#ifndef SHIFT
.rept 11
    nop
.endr
#endif
