#include "abi_driver.h"

/* Recheck loaded bytes immediately around the batch. The containing range,
 * executable permission, identity, storage bounds and typed signature are
 * established by the loader before any address is passed to this routine. */
static int same_code(const W4Batch *b, const unsigned char *entry) {
    const volatile unsigned char *live = entry;
    for (size_t i = 0; i < b->code_size; i++)
        if (live[i] != b->expected[i]) return 0;
    return 1;
}

static int prepare(W4Batch *b, const unsigned char *base, size_t size, uint64_t permitted,
                   unsigned count, unsigned public_root) {
    if (!b || !base || !b->expected || !b->rva || b->rva >= size ||
        !b->code_size || b->code_size > size - b->rva) return 1;
    if ((b->required & permitted) != b->required) return 2;
    if (b->arity < 3 || b->arity > 5 + public_root || !b->length || b->length > 0x7fffffff) return 3;
    _Alignas(16) unsigned char fx[512];
    __asm__ volatile("fxsave64 %0" : "=m"(fx));
    uint32_t mask = fx[28] | ((uint32_t)fx[29] << 8) |
                    ((uint32_t)fx[30] << 16) | ((uint32_t)fx[31] << 24);
    if (!mask) mask = 0xffbf;
    if ((b->seed.mxcsr != 0x1f80 && b->seed.mxcsr != 0x5f80) ||
        (b->seed.mxcsr & ~mask)) return 4;
    const unsigned char *entry = base + b->rva;
    for (unsigned i = 0; i < count; ++i) {
        W4Call *call = &b->calls[i];
        call->entry = entry;
        unsigned n = b->arity - 1 - public_root;
        for (unsigned j = 0; j < 4; ++j) {
            unsigned width = b->widths[j];
            if (j >= n) {
                if (width) return 5;
            } else if ((width != 2 && width != 4) ||
                       !call->arg[j] || (call->arg[j] & (width - 1))) return 5;
        }
        /* Only public roots have a backend after the 32-bit length. */
        for (unsigned j = n; j < 6; ++j) {
            unsigned poison = 0xd0a00000u | i << 8 | j;
            unsigned low = j == n ? b->length : j < b->arity ? (unsigned)call->arg[j] : 0x5a5a5a5au;
            call->arg[j] = (uint64_t)poison << 32 | low;
        }
    }
    return same_code(b, entry) ? 0 : 6;
}

int w4_sample(W4Batch *b, const unsigned char *base, size_t size, uint64_t permitted, int public_root) {
    if (!b || b->seed.mxcsr != 0x1f80 || (public_root != 0 && public_root != 1) ||
        (public_root && b->arity < 4)) return 8;
    int rc = prepare(b, base, size, permitted, 1, public_root);
    if (rc) return rc;
    w4_status(b->calls, b->snapshots, &b->seed);
    return same_code(b, base + b->rva) ? 0 : 7;
}

int w4_observe(W4Batch *b, const unsigned char *base, size_t size, uint64_t permitted) {
    int rc = prepare(b, base, size, permitted, W4_CALLS, 0);
    if (rc) return rc;
    w4_sequence(b->calls, b->snapshots, &b->seed);
    return same_code(b, base + b->rva) ? 0 : 7;
}
