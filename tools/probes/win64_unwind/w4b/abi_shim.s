# Win64: RCX points at 16 (or one) 56-byte descriptors, RDX at aligned pairs of
# 592-byte snapshots, R8 at a seed (8 qwords, 10 vectors, MXCSR).
# 0..31 home, 32..47 outgoing args, 48,56,64 descriptor/sink/counter,
# 80..239 xmm saves, 240..751 host FX, 768 is DF scratch.
.text
.macro entry name
.globl \name
.def \name; .scl 2; .type 32; .endef
\name:
.endm
.macro save_vector n
    movaps %xmm\n,80+16*(\n-6)(%rsp)
    .seh_savexmm %xmm\n,80+16*(\n-6)
.endm
.macro snap off
    fxsave64 \off(%r10)
    movq %rbx,\off+512(%r10)
    movq %rbp,\off+520(%r10)
    movq %rsi,\off+528(%r10)
    movq %rdi,\off+536(%r10)
    movq %r12,\off+544(%r10)
    movq %r13,\off+552(%r10)
    movq %r14,\off+560(%r10)
    movq %r15,\off+568(%r10)
    movq %rsp,\off+576(%r10)
    # Read exactly one initialized byte. DF changes only the resulting RSI.
    movq %rsi,%r11
    leaq 768(%rsp),%rsi
    lodsb
    subq %rsp,%rsi
    subq $768,%rsi
    movq %rsi,\off+584(%r10)
    movq %r11,%rsi
    cld
.endm

.macro observe name,count
.seh_proc \name
entry \name
.irp reg,rbx,rbp,rsi,rdi,r12,r13,r14,r15
    pushq %\reg
    .seh_pushreg %\reg
.endr
    subq $792,%rsp
    .seh_stackalloc 792
.irp n,6,7,8,9,10,11,12,13,14,15
    save_vector \n
.endr
    .seh_endprologue
    movq %rcx,48(%rsp)
    movq %rdx,56(%rsp)
    movq $\count,64(%rsp)
    movb $0,768(%rsp)
    fxsave64 240(%rsp)
    fninit
    ldmxcsr 224(%r8)
    cld
    movq 0(%r8),%rbx
    movq 8(%r8),%rbp
    movq 16(%r8),%rsi
    movq 24(%r8),%rdi
    movq 32(%r8),%r12
    movq 40(%r8),%r13
    movq 48(%r8),%r14
    movq 56(%r8),%r15
.irp n,6,7,8,9,10,11,12,13,14,15
    movdqu 64+16*(\n-6)(%r8),%xmm\n
.endr
.Lagain\@:
    movq 48(%rsp),%rax
    movq 8(%rax),%rcx
    movq 16(%rax),%rdx
    movq 24(%rax),%r8
    movq 32(%rax),%r9
    movq %rcx,0(%rsp)
    movq %rdx,8(%rsp)
    movq %r8,16(%rsp)
    movq %r9,24(%rsp)
    movq 40(%rax),%r10
    movq %r10,32(%rsp)
    movq 48(%rax),%r10
    movq %r10,40(%rsp)
    movq 56(%rsp),%r10
    snap 0
    movq 48(%rsp),%rax
    call *(%rax)
    movq 56(%rsp),%r10
    snap 592
    addq $56,48(%rsp)
    addq $1184,56(%rsp)
    decq 64(%rsp)
    jnz .Lagain\@
    fxrstor64 240(%rsp)
.irp n,6,7,8,9,10,11,12,13,14,15
    movaps 80+16*(\n-6)(%rsp),%xmm\n
.endr
    addq $792,%rsp
.irp reg,r15,r14,r13,r12,rdi,rsi,rbp,rbx
    popq %\reg
.endr
    ret
.seh_endproc
.endm

observe w4_sequence,16
observe w4_status,1

# Capture arguments in a caller-owned record, then consume all outgoing
# slots. Echo controls use the record itself as argument one.
entry w4_echo
    movq %rcx,0(%rcx)
    movq %rdx,8(%rcx)
    movq %r8,16(%rcx)
    movq %r9,24(%rcx)
    movq 40(%rsp),%rax
    movq %rax,32(%rcx)
    movq 48(%rsp),%rax
    movq %rax,40(%rcx)
    movq %rsp,%rax
    andq $15,%rax
    movq %rax,48(%rcx)
    .irp n,8,16,24,32,40,48
    movq $0,\n(%rsp)
    .endr
    ret
entry w4_invalid
    movl $0xbf800000,%eax
    movd %eax,%xmm0
    sqrtss %xmm0,%xmm0
    ret
entry w4_div_fixture
    movw $0x4000,(%rcx)
    ret
entry w4_skip
    ret
entry w4_one
    movl $0x3f800000,%eax
    movd %eax,%xmm0
    ret
entry w4_df
    std
    ret
entry w4_reset
    movl $0x1f80,8(%rsp)
    ldmxcsr 8(%rsp)
    ret
entry w4_leak
    fldz
    ret
entry w4_underflow
    fstp %st(0)
    ret
entry w4_fcw
    movw $0x077f,8(%rsp)
    fldcw 8(%rsp)
    ret
.irp reg,rbx,rbp,rsi,rdi,r12,r13,r14,r15
    entry w4_bad_\reg
    incq %\reg
    ret
.endr
.irp n,6,7,8,9,10,11,12,13,14,15
    entry w4_bad_xmm\n
    pxor %xmm\n,%xmm\n
    ret
.endr
.seh_proc w4_masked
entry w4_masked
    pushq %r12
    .seh_pushreg %r12
    subq $32,%rsp
    .seh_stackalloc 32
    .seh_endprologue
    call .Ldamage
    addq $32,%rsp
    popq %r12
    ret
.seh_endproc
entry w4_exposed
.Ldamage:
    incq %r12
    ret
