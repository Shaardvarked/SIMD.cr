#pragma once
/* Include after w1_image.h. Only the initialized endpoint uses these hooks.
 * Read addresses are RVAs of the bound image. A supplied address is never called.
 * The enclosing launcher checks the image digest, nonce, process and stream EOF. */
typedef struct {
    uint32_t magic, size, bf16, fp16, sink, width, callback, length, traced;
    unsigned char token[32], tables[224], code[1024];
} W4LiveRequest;
typedef struct {
    W4LiveRequest request;
    uint32_t raw, effective;
} W4Live;
typedef struct {
    uint32_t magic, phase, raw, effective, size, bf16, fp16, sink, width, callback;
    uint64_t origin, target, context;
    unsigned char token[32], tables[224];
} W4LiveReply;
_Static_assert(sizeof(W4LiveRequest) == 1316 && sizeof(W4LiveReply) == 320, "live layout");

static int w4_live_writable(uint32_t rva, uint32_t len) {
    if (rva >= nt->OptionalHeader.SizeOfImage || len > nt->OptionalHeader.SizeOfImage - rva) return 0;
    const IMAGE_SECTION_HEADER *s = IMAGE_FIRST_SECTION(nt);
    for (unsigned j = 0; j < nt->FileHeader.NumberOfSections; ++j, ++s) {
        if (rva < s->VirtualAddress) continue;
        unsigned off = rva - s->VirtualAddress;
        if (off >= s->Misc.VirtualSize || len > s->Misc.VirtualSize - off) continue;
        unsigned perms = IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE |
                         IMAGE_SCN_MEM_DISCARDABLE;
        return (s->Characteristics & perms) == (IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE);
    }
    return 0;
}

static int w4_live_sample(const W4Live *live, unsigned phase) {
    const W4LiveRequest *q = &live->request;
    W4LiveReply r = { q->magic, phase, live->raw, live->effective, q->size,
        q->bf16, q->fp16, q->sink, q->width, q->callback, (uintptr_t)base, 0, 0, {0}, {0} };
    memcpy(r.token, q->token, sizeof r.token);
    memcpy(r.tables, base + q->bf16, 160);
    memcpy(r.tables + 160, base + q->fp16, 64);
    memcpy(&r.target, base + q->sink, 8);
    if (q->width == 16) memcpy(&r.context, base + q->sink + 8, 8);
    if (fwrite(&r, sizeof r, 1, stdout) != 1 || fflush(stdout)) return 74;
    if (memcmp(r.tables, q->tables, sizeof r.tables)) return 75;
    if (r.context || r.target != (q->traced ? (uintptr_t)(base + q->callback) : 0) ||
        memcmp(base + q->callback, q->code, q->length)) return 76;
    return 0;
}

static int w4_live_start(W4Live *live, uint32_t raw, uint32_t effective) {
    W4LiveRequest *q = &live->request;
    const char *trace = getenv("SIMD_TRACE_DISPATCH");
    if (fread(q, sizeof *q, 1, stdin) != 1 || q->magic != 0x314c3457 ||
        q->size != nt->OptionalHeader.SizeOfImage || (q->width != 8 && q->width != 16) ||
        q->traced > 1 || (q->traced ? (!trace || strcmp(trace, "1")) : trace != NULL))
        return 71;
    if (!w4_live_writable(q->bf16, 160) || !w4_live_writable(q->fp16, 64) ||
        !w4_live_writable(q->sink, q->width) || q->length > sizeof q->code ||
        !contains(q->callback, q->length, 1)) return 72;
    if (!(q->bf16 + 160 <= q->fp16 || q->fp16 + 64 <= q->bf16) ||
        !(q->bf16 + 160 <= q->sink || q->sink + q->width <= q->bf16) ||
        !(q->fp16 + 64 <= q->sink || q->sink + q->width <= q->fp16)) return 73;
    live->raw = raw;
    live->effective = effective;
    return w4_live_sample(live, 1);
}

static int w4_live_end(const W4Live *live) {
    return w4_live_sample(live, 2);
}
