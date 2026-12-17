# Frozen Windows epilogue calibration controls. Tail targets are external
# COFF symbols, so link-time redirection is visible to the reader.
.text
.macro proc name
.globl \name
.def \name; .scl 2; .type 32; .endef
.seh_proc \name
\name:
.endm

.macro tail name, late
proc \name
pushq %rsi
.seh_pushreg %rsi
.seh_endprologue
xorl %esi,%esi
.if !\late
vzeroupper
.endif
popq %rsi
.if \late
vzeroupper
.endif
jmp w1c_leaf
.seh_endproc
.endm
tail w4_tail_clean, 0
tail w4_tail_late, 1

.macro vector name, late
proc \name
subq $56,%rsp
.seh_stackalloc 56
movaps %xmm6,32(%rsp)
.seh_savexmm %xmm6,32
.seh_endprologue
xorps %xmm6,%xmm6
movaps 32(%rsp),%xmm6
.if !\late
vzeroupper
.endif
addq $56,%rsp
.if \late
vzeroupper
.endif
retq
.seh_endproc
.endm
vector w4_xmm_clean, 0
vector w4_xmm_late, 1

.macro fork name, late
proc \name
pushq %rsi
.seh_pushreg %rsi
.seh_endprologue
testl %ecx,%ecx
je 1f
.if !\late
vzeroupper
.endif
popq %rsi
.if \late
vzeroupper
.endif
jmp w1c_leaf
1:
vzeroupper
popq %rsi
jmp w1c_simple
.seh_endproc
.endm
fork w4_two_late, 1
fork w4_two_clean, 0
