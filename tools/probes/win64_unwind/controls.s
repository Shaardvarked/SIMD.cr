        .text
        .globl framed_control
        .seh_proc framed_control
framed_control:
        pushq %rsi
        .seh_pushreg %rsi
        .seh_endprologue
        popq %rsi
        retq
        .seh_endproc

        .globl leaf_control
leaf_control:
        retq
