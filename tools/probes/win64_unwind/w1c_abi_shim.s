# Windows x64. RCX = call descriptors, RDX = count, R8 = 16-byte aligned
# pairs of 608-byte snapshots. All test state stays local to one sequence.
.text
.macro snap at
    fxsave64 \at(%r10)
    movq %rbx,\at+512(%r10)
    movq %rbp,\at+520(%r10)
    movq %rsi,\at+528(%r10)
    movq %rdi,\at+536(%r10)
    movq %r12,\at+544(%r10)
    movq %r13,\at+552(%r10)
    movq %r14,\at+560(%r10)
    movq %r15,\at+568(%r10)
    movq %rsp,\at+576(%r10)
    pushfq
    popq \at+584(%r10)
    movq %rax,\at+592(%r10)
.endm
.macro save_vector n
    movaps %xmm\n,64+16*(\n-6)(%rsp)
    .seh_savexmm %xmm\n,64+16*(\n-6)
.endm
.macro vector n
    movabsq $0x0123456789abc000+\n,%rax
    movq %rax,%xmm\n
    notq %rax
    movq %rax,%xmm0
    punpcklqdq %xmm0,%xmm\n
.endm
.globl w1c_sequence
.def w1c_sequence; .scl 2; .type 32; .endef
.seh_proc w1c_sequence
w1c_sequence:
.irp reg,rbx,rbp,rsi,rdi,r12,r13,r14,r15
    pushq %\reg
    .seh_pushreg %\reg
.endr
    subq $760,%rsp
    .seh_stackalloc 760
.irp n,6,7,8,9,10,11,12,13,14,15
    save_vector \n
.endr
    .seh_endprologue
    movq %rcx,32(%rsp)
    movq %rdx,40(%rsp)
    movq %r8,48(%rsp)
    fxsave64 224(%rsp)
    fninit
    movl $0x1f80,736(%rsp)
    ldmxcsr 736(%rsp)
    cld
.Lnext:
    movabsq $0x30517293b4d5f600,%rbx
    movabsq $0x30517293b4d5f601,%rbp
    movabsq $0x30517293b4d5f602,%rsi
    movabsq $0x30517293b4d5f603,%rdi
    movabsq $0x30517293b4d5f604,%r12
    movabsq $0x30517293b4d5f605,%r13
    movabsq $0x30517293b4d5f606,%r14
    movabsq $0x30517293b4d5f607,%r15
.irp n,6,7,8,9,10,11,12,13,14,15
    vector \n
.endr
    movq 32(%rsp),%r11
    movq 8(%r11),%rcx
    movq 16(%r11),%rdx
    movq 24(%r11),%r8
    movq 48(%rsp),%r10
    snap 0
    call *(%r11)
    movq 48(%rsp),%r10
    snap 608
    cld
    addq $32,32(%rsp)
    addq $1216,48(%rsp)
    decq 40(%rsp)
    jnz .Lnext
    fxrstor64 224(%rsp)
.irp n,6,7,8,9,10,11,12,13,14,15
    movaps 64+16*(\n-6)(%rsp),%xmm\n
.endr
    addq $760,%rsp
.irp reg,r15,r14,r13,r12,rdi,rsi,rbp,rbx
    popq %\reg
.endr
    ret
.seh_endproc

.macro entry name
    .globl \name
    .def \name; .scl 2; .type 32; .endef
\name:
.endm
.irp reg,rbx,rbp,rsi,rdi,r12,r13,r14,r15
    entry fault_\reg
    incq %\reg
    ret
.endr
.irp n,6,7,8,9,10,11,12,13,14,15
    entry fault_xmm\n
    pxor %xmm\n,%xmm\n
    ret
.endr
entry fault_df
    std
    ret
entry fault_mxcsr
    movl $0x3f80,8(%rsp)
    ldmxcsr 8(%rsp)
    ret
entry fault_fcw
    movw $0x077f,8(%rsp)
    fldcw 8(%rsp)
    ret
entry fault_stack
    fstp %st(0)
    ret
entry fault_leak
    fldz
    ret
entry fault_wrapped
.rept 8
    fldz
.endr
    ret
entry balanced
    fldz
    fstp %st(0)
    ret
entry intact
    ret
entry transparent
    jmp fault_r12
.seh_proc saving
entry saving
    pushq %r12
    .seh_pushreg %r12
    subq $32,%rsp
    .seh_stackalloc 32
    .seh_endprologue
    call fault_r12
    addq $32,%rsp
    popq %r12
    ret
.seh_endproc
entry w1c_store
    movl $1,(%rcx)
    ret
.seh_proc setter
entry setter
    subq $40,%rsp
    .seh_stackalloc 40
    .seh_endprologue
    call intact
    leaq 32(%rsp),%rcx
    call w1c_store
    addq $40,%rsp
    ret
.seh_endproc
