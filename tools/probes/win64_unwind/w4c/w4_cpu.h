#pragma once
#include <intrin.h>
#include <immintrin.h>

/* Shared wire order for the inventory and the independent direct child.
   Exclude leaf 1 EBX (APIC ID), which can change on a thread migration. */
typedef struct {
    unsigned vendor[3], signature;
    unsigned max_leaf, c1, max_subleaf, b7, c7, d7, a71, reserved;
    unsigned long long xcr0;
} W4Cpu;

static int w4_read_cpu(W4Cpu *cpu) {
    int base[4], one[4], seven[4] = {0}, sub[4] = {0};
    __cpuidex(base, 0, 0);
    if ((unsigned)base[0] < 1) return 0;
    __cpuidex(one, 1, 0);
    if ((unsigned)base[0] >= 7) {
        __cpuidex(seven, 7, 0);
        if ((unsigned)seven[0] >= 1) __cpuidex(sub, 7, 1);
    }
    cpu->vendor[0] = (unsigned)base[1];
    cpu->vendor[1] = (unsigned)base[3];
    cpu->vendor[2] = (unsigned)base[2];
    cpu->signature = (unsigned)one[0];
    cpu->max_leaf = (unsigned)base[0];
    cpu->c1 = (unsigned)one[2];
    cpu->max_subleaf = (unsigned)seven[0];
    cpu->b7 = (unsigned)seven[1];
    cpu->c7 = (unsigned)seven[2];
    cpu->d7 = (unsigned)seven[3];
    cpu->a71 = (unsigned)sub[0];
    cpu->reserved = 0;
    cpu->xcr0 = 0;
    if (cpu->c1 & (1u << 27)) {
#ifdef __clang__
        unsigned lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        cpu->xcr0 = ((unsigned long long)hi << 32) | lo;
#else
        cpu->xcr0 = _xgetbv(0);
#endif
    }
    return 1;
}
