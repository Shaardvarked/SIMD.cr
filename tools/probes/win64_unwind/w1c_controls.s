# Win64 ABI fixtures. Only the unwinder reads this section.
.text
.macro begin_frame name
  .globl \name
  .def \name; .scl 2; .type 32; .endef
  .seh_proc \name
\name:
.endm

.globl w1c_leaf
.def w1c_leaf; .scl 2; .type 32; .endef
w1c_leaf:
  nop
  retq

.macro small name,ending
  begin_frame \name
  pushq %rsi
  .seh_pushreg %rsi
  .seh_endprologue
  nop
  popq %rsi
  .ifc \ending,tail
    jmp w1c_leaf
  .else
    .ifc \ending,late
      vzeroupper
    .endif
    retq
  .endif
  .seh_endproc
.endm
small w1c_simple,ok
small w1c_tail,tail
small w1c_late,late

.macro home name,pos
  begin_frame \name
  subq $56,%rsp
  .seh_stackalloc 56
  movq %rbx,\pos(%rsp)
  .seh_savereg %rbx,\pos
  .seh_endprologue
  callq w1c_leaf
  nop
  movq \pos(%rsp),%rbx
  addq $56,%rsp
  retq
  .seh_endproc
.endm
home w1c_home,16
home w1c_fifth,32
home w1c_outside,40

begin_frame w1c_all
.irp reg,rbx,rbp,rsi,rdi,r12,r13,r14,r15
  pushq %\reg
  .seh_pushreg %\reg
.endr
subq $168,%rsp
.seh_stackalloc 168
.irp n,6,7,8,9,10,11,12,13,14,15
  movaps %xmm\n,16*(\n-6)(%rsp)
  .seh_savexmm %xmm\n,16*(\n-6)
.endr
.seh_endprologue
nop
.irp n,6,7,8,9,10,11,12,13,14,15
  movaps 16*(\n-6)(%rsp),%xmm\n
.endr
addq $168,%rsp
.irp reg,r15,r14,r13,r12,rdi,rsi,rbp,rbx
  popq %\reg
.endr
retq
.seh_endproc
