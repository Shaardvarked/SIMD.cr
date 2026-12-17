/* Gate B2, one approved Win64 internal entry per independent sequence.
 * The owner of the verified PE and entry manifest supplies expected bytes
 * and the active permissions. No public or Crystal adapter addresses. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#define W4_CALLS 16
#define W4_FRAME 592
typedef struct {
    const unsigned char *entry;
    uint64_t arg[6];
} W4Call;
typedef struct {
    uint64_t gpr[8], xmm[10][2];
    uint32_t mxcsr;
} W4Seed;
typedef struct {
    size_t rva, code_size;
    const unsigned char *expected;
    uint64_t required;
    unsigned arity, length;
    /* From the sealed entry signature. Zero means no pointer at this index. */
    uint8_t widths[4];
    W4Call calls[W4_CALLS];
    W4Seed seed;
    _Alignas(16) unsigned char snapshots[W4_CALLS][2][W4_FRAME];
} W4Batch;
_Static_assert(sizeof(void *) == 8 && sizeof(W4Call) == 56, "x64 descriptors");
_Static_assert(offsetof(W4Seed, xmm) == 64 && offsetof(W4Seed, mxcsr) == 224, "seed layout");

void __attribute__((ms_abi)) w4_sequence(const W4Call *, void *, const W4Seed *);
void __attribute__((ms_abi)) w4_status(const W4Call *, void *, const W4Seed *);
int w4_sample(W4Batch *, const unsigned char *, size_t, uint64_t, int);
int w4_observe(W4Batch *, const unsigned char *, size_t, uint64_t);
