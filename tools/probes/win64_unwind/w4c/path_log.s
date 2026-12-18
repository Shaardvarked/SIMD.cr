# A process runs one public call on one thread. No runtime allocation,
# calls, flags, stack or SIMD state in the marker. Overflow stays latched.
.bss
.p2align 3
.Lw4_left: .quad 0
.Lw4_next: .quad 0
.Lw4_rcx: .quad 0
.Lw4_over: .long 0
.text
.globl w4_path_begin
w4_path_begin:
    movq %rcx,.Lw4_next(%rip)
    movq $4096,.Lw4_left(%rip)
    movl $0,.Lw4_over(%rip)
    retq
.globl w4_path_end
w4_path_end:
    movl $4096,%eax
    subl .Lw4_left(%rip),%eax
    orl .Lw4_over(%rip),%eax
    movq $0,.Lw4_left(%rip)
    retq

.macro W4_HIT site
    movq %rcx,.Lw4_rcx(%rip)
    movq .Lw4_left(%rip),%rcx
    jrcxz .Lw4_over_\site
    leaq -1(%rcx),%rcx
    movq %rcx,.Lw4_left(%rip)
    movq .Lw4_next(%rip),%rcx
    movl $\site,(%rcx)
    leaq 4(%rcx),%rcx
    movq %rcx,.Lw4_next(%rip)
    jmp .Lw4_done_\site
.Lw4_over_\site:
    movl $-1,.Lw4_over(%rip)
.Lw4_done_\site:
    movq .Lw4_rcx(%rip),%rcx
.endm
