/* Baseline Windows x64 inventory. No feature-specific kernel is executed. */
#if !defined(_M_X64) || defined(_M_ARM64EC)
#error W4 inventory requires an x64 target
#endif

#include "w4_cpu.h"
#include <stdio.h>

int main(void) {
    W4Cpu c;
    if (!w4_read_cpu(&c)) return 1;
    printf("[[%u,%u,%u],%u,[%u,%u,%u,%u,%u,%u,%u,%llu]]\n",
           c.vendor[0], c.vendor[1], c.vendor[2], c.signature,
           c.max_leaf, c.c1, c.max_subleaf, c.b7, c.c7, c.d7, c.a71, c.xcr0);
    return 0;
}
