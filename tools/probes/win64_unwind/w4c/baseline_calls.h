/* One internal entry and seed per process. Nothing here chooses a kernel. */
#pragma once
#include "../w4b/abi_driver.h"
typedef struct {
    uint32_t magic, raw, effective, rva, bytes, required, arity, rows, index, csr;
    uint8_t widths[4];
} W4Group;
typedef struct {
    uint32_t ordinal, length;
    uint8_t owner[4];
} W4Operands;
_Static_assert(sizeof(W4Group) == 44 && sizeof(W4Operands) == 12, "direct packet");

static int w4_direct_batch(const W4Live *live, uint32_t host_mask) {
    W4Group g;
    /* Fixed upper bounds from the signed-off inventory. Each descriptor owns
       a distinct red zone on each side of its data, including exact aliases. */
    unsigned char expected[65536];
    _Alignas(64) unsigned char cells[W4_CALLS][4][4608];
    W4Batch b = {0};
    if (live->request.traced || fread(&g, sizeof g, 1, stdin) != 1 ||
        g.magic != 0x32444257 || g.raw != live->raw || g.effective != live->effective ||
        !g.required || (g.required & g.effective) != g.required ||
        g.arity < 3 || g.arity > 5 || !g.rows || g.rows > 256 || g.index > 1 ||
        g.bytes > sizeof expected || !contains(g.rva, g.bytes, 1) ||
        fread(expected, 1, g.bytes, stdin) != g.bytes) return 51;
    b.rva = g.rva;
    b.code_size = g.bytes;
    b.expected = expected;
    b.arity = g.arity;
    b.required = g.required;
    memcpy(b.widths, g.widths, 4);
    for (unsigned j = 0; j < 224; ++j)
        ((unsigned char *)&b.seed)[j] = (unsigned char)(17 + 41*j + 91*g.index);
    b.seed.mxcsr = g.csr;
    if (fwrite(&host_mask, sizeof host_mask, 1, stdout) != 1) return 58;
    for (unsigned n = 0; n < g.rows; ++n) {
        W4Operands row;
        if (fread(&row, sizeof row, 1, stdin) != 1 || !row.length || row.length > 1119) return 52;
        b.length = row.length;
        unsigned sizes[4] = {0};
        for (unsigned j = 0; j < g.arity-1; ++j) {
            unsigned owner = row.owner[j], width = g.widths[j];
            if ((width != 2 && width != 4) || (owner != j && owner != 0) ||
                width != g.widths[owner]) return 53;
            if (owner == j) sizes[j] = width*row.length + 32;
            for (unsigned i = 0; i < W4_CALLS; ++i) {
                unsigned char *p = cells[i][owner]+64+(i%2)*width;
                b.calls[i].arg[j] = (uintptr_t)p;
                if (!sizes[j]) continue;
                if (i) memcpy(p-16, cells[0][j]+48, sizes[j]);
                else if (fread(p-16, 1, sizes[j], stdin) != sizes[j]) return 54;
            }
        }
        int rc = w4_observe(&b, base, live->request.size, live->effective);
        if (rc) return 60+rc;
        if (fwrite(&row.ordinal, 4, 1, stdout) != 1 ||
            fwrite(b.snapshots, sizeof b.snapshots, 1, stdout) != 1) return 55;
        for (unsigned i = 0; i < W4_CALLS; ++i) {
            uint64_t args[4] = {0};
            memcpy(args,b.calls[i].arg,8*(g.arity-1));
            if (fwrite(args, sizeof args, 1, stdout) != 1) return 56;
            for (unsigned j = 0; j < g.arity-1; ++j)
                if (sizes[j] && fwrite((const void *)(uintptr_t)(args[j]-16),1,sizes[j],stdout) != sizes[j])
                    return 57;
        }
    }
    return 0;
}
