/* Baseline Windows x64 inventory. No feature-specific kernel is executed. */
#if !defined(_M_X64) || defined(_M_ARM64EC)
#error W4 inventory requires an x64 target
#endif

#include <intrin.h>
#include <immintrin.h>
#include <stdio.h>

int main(void) {
    int base[4], one[4], seven[4] = {0}, sub[4] = {0};
    unsigned long long xcr0 = 0;
    __cpuidex(base, 0, 0);
    if ((unsigned)base[0] < 1)
        return 1;
    __cpuidex(one, 1, 0);
    if ((unsigned)base[0] >= 7) {
        __cpuidex(seven, 7, 0);
        if ((unsigned)seven[0] >= 1)
            __cpuidex(sub, 7, 1);
    }
    if ((unsigned)one[2] & (1u << 27))  /* OSXSAVE enables XGETBV */
        xcr0 = _xgetbv(0);

    /* Vendor (EBX, EDX, ECX), family/model signature, public_validation.cr
       tuple. Omit leaf 1 EBX (APIC ID) and all serial-number leaves. */
    printf("[[%u,%u,%u],%u,[%u,%u,%u,%u,%u,%u,%u,%llu]]\n",
           (unsigned)base[1], (unsigned)base[3], (unsigned)base[2],
           (unsigned)one[0], (unsigned)base[0], (unsigned)one[2],
           (unsigned)seven[0], (unsigned)seven[1], (unsigned)seven[2],
           (unsigned)seven[3], (unsigned)sub[0], xcr0);
    return 0;
}
