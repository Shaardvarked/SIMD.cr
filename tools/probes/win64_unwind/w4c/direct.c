/* Win64 fixture calibration. This image contains no Crystal or SIMD kernels. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#include <bcrypt.h>
int w4_identify(BCRYPT_ALG_HANDLE *provider, BCRYPT_HASH_HANDLE *stream);
static BCRYPT_HASH_HANDLE stream;
#endif
#include "abi_driver.h"
#include "shim.h"

static W4Batch batch;
static uint64_t echo[W4_CALLS][7];
static const unsigned char *code;

static void require(int truth) {
    if (!truth) exit(42);
}

static void put(const void *data, size_t count) {
#ifdef _WIN32
    require(count <= UINT32_MAX && BCryptHashData(stream, (PUCHAR)data, (ULONG)count, 0) == 0);
#endif
    require(fwrite(data, count, 1, stdout) == 1);
}

static void check_code(void) {
    const volatile unsigned char *live = code;
    for (size_t i = 0; i < sizeof expected; ++i)
        require(live[i] == expected[i]);
}

static uint32_t host_mask(void) {
    /* Independent of the driver's eligibility check and the shim snapshots. */
    _Alignas(16) unsigned char state[512];
    __asm__ volatile("fxsave64 %0" : "=m"(state));
    uint32_t mask;
    memcpy(&mask, state + 28, sizeof mask);
    uint32_t supported = mask ? mask : 0xffbf;
    require(((0x5f80u | 0x1fa0u | 0x1f81u) & ~supported) == 0);
    return mask;
}

static void prepare(unsigned index, unsigned csr, unsigned offset, unsigned size) {
    memset(&batch, 0, sizeof batch);
    unsigned char *p = (unsigned char *)&batch.seed;
    for (unsigned i = 0; i < 224; ++i)
        p[i] = (unsigned char)(17u + 41u*i + 91u*index);
    batch.seed.mxcsr = csr;
    batch.arity = 3;
    batch.length = 1;
    batch.widths[0] = batch.widths[1] = 2;
    batch.rva = offset;
    batch.expected = expected + offset;
    batch.code_size = size;
    batch.required = 1;
    for (unsigned i = 0; i < W4_CALLS; ++i) {
        batch.calls[i].arg[0] = (uintptr_t)&echo[i][0];
        batch.calls[i].arg[1] = (uintptr_t)&echo[i][1];
    }
}

/* Keep raw RSP. Remove unassigned volatile fields and stale FX stack data. */
static void emit(unsigned count, int result) {
    for (unsigned i = 0; i < count; ++i) {
        for (unsigned j = 0; j < 2; ++j) {
            unsigned char *p = batch.snapshots[i][j];
            memset(p+5, 0, 19);
            memset(p+32, 0, 128);
            if (!result || !j) memset(p+160, 0, 4);
            memset(p+164, 0, 92);
            memset(p+416, 0, 96);
        }
    }
    put(batch.snapshots, count * sizeof batch.snapshots[0]);
}

static void sequence(unsigned k, unsigned index, unsigned csr) {
    unsigned offset = fixtures[k].offset;
    prepare(index, csr, offset, fixtures[k].size);
    unsigned words[] = {offset, index, csr, 0, 0, 0, 0, 0, 0};
    words[3] = w4_observe(&batch, code, sizeof expected, 0);
    words[4] = w4_observe(&batch, code, offset, 1);
    unsigned char bad[sizeof expected] = {0};
    bad[0] = expected[offset] ^ 1;
    batch.expected = bad;
    words[5] = w4_observe(&batch, code, sizeof expected, 1);
    batch.expected = expected + offset;
    __asm__ volatile("stmxcsr %0" : "=m"(words[6]));
    words[7] = w4_observe(&batch, code, sizeof expected, 1);
    __asm__ volatile("stmxcsr %0" : "=m"(words[8]));
    put(words, sizeof words);
    emit(W4_CALLS, offset == ONE_OFFSET);
}

static void status(void) {
    prepare(1, 0x1f80, INVALID_OFFSET, INVALID_SIZE);
    batch.length = 17;
    batch.widths[0] = 4;
    unsigned dirty = 0x1fa0, words[5];
    __asm__ volatile("ldmxcsr %0" :: "m"(dirty));
    batch.calls[0].arg[0] += 2;
    words[0] = w4_sample(&batch, code, sizeof expected, 1, 0);
    batch.calls[0].arg[0] -= 2;
    batch.widths[1] = 0;
    words[1] = w4_sample(&batch, code, sizeof expected, 1, 0);
    batch.widths[1] = 2;
    batch.calls[0].arg[1] += 2;
    words[2] = w4_sample(&batch, code, sizeof expected, 1, 0);
    __asm__ volatile("stmxcsr %0" : "=m"(words[3]));
    batch.seed.mxcsr = 0x1f81;
    words[4] = w4_sample(&batch, code, sizeof expected, 1, 0);
    unsigned clean = 0x1f80;
    __asm__ volatile("ldmxcsr %0" :: "m"(clean));
    put(words, sizeof words);
    emit(1, 0);

    prepare(0, 0x1f80, ECHO_OFFSET, ECHO_SIZE);
    batch.length = 17;
    batch.arity = 6;
    memset(batch.widths, 2, sizeof batch.widths);
    for (unsigned j = 0; j < 4; ++j)
        batch.calls[0].arg[j] = (uintptr_t)&echo[0][j];
    batch.calls[0].arg[5] = 6;
    require(w4_sample(&batch, code, sizeof expected, 1, 1) == 0);
    require(!memcmp(echo[0], batch.calls[0].arg, sizeof batch.calls[0].arg));
    put(&echo[0][4], 3 * sizeof(uint64_t));
}

static void alias_fixture(void) {
    uint16_t input[W4_CALLS][4];
    for (unsigned skip = 0; skip < 2; ++skip) {
        for (unsigned i = 0; i < W4_CALLS; ++i) {
            W4Call *call = &batch.calls[i];
            input[i][0] = input[i][2] = 0xa55a;
            input[i][1] = 0x3c00;
            input[i][3] = 0x4000;
            call->entry = code + ((!i && skip) ? SKIP_OFFSET : DIV_FIXTURE_OFFSET);
            call->arg[0] = call->arg[2] = (uintptr_t)&input[i][1];
            call->arg[1] = (uintptr_t)&input[i][3];
            call->arg[3] = 0x2345000000000001ULL;
        }
        w4_sequence(batch.calls, batch.snapshots, &batch.seed);
        put(input, sizeof input);
    }
}

static void echo_fixture(void) {
    for (unsigned arity = 3; arity <= 6; ++arity) {
        memset(echo, 0, sizeof echo);
        for (unsigned i = 0; i < W4_CALLS; ++i) {
            W4Call *call = &batch.calls[i];
            call->entry = code + ECHO_OFFSET;
            call->arg[0] = (uintptr_t)&echo[i];
            for (unsigned j = 1; j < 6; ++j)
                call->arg[j] = ((uint64_t)(0xd0a00000u | i << 8 | j) << 32) |
                               (j == arity - 1 ? 77u : 0xdead0000u + i*16 + j);
        }
        w4_sequence(batch.calls, batch.snapshots, &batch.seed);
        for (unsigned i = 0; i < W4_CALLS; ++i) {
            require(echo[i][0] == (uintptr_t)&echo[i]);
            put(&echo[i][1], 6 * sizeof(uint64_t));
        }
    }
}

int main(void) {
#ifdef _WIN32
    BCRYPT_ALG_HANDLE provider;
    require(_setmode(_fileno(stdout), _O_BINARY) >= 0);
    require(w4_identify(&provider, &stream));
#endif
    code = (const unsigned char *)(uintptr_t)w4_sequence;
    require((uintptr_t)w4_status == (uintptr_t)code + STATUS_OFFSET);
    check_code();
    uint32_t mask = host_mask();
    status();
    alias_fixture();
    echo_fixture();
    for (unsigned k = 0; k < sizeof fixtures / sizeof fixtures[0]; ++k)
        for (unsigned i = 0; i < 2; ++i)
            for (unsigned csr = 0x1f80; csr <= 0x5f80; csr += 0x4000)
                sequence(k, i, csr);
    check_code();
    put(&mask, sizeof mask);
#ifdef _WIN32
    unsigned char checksum[32];
    require(BCryptFinishHash(stream, checksum, sizeof checksum, 0) == 0);
    require(BCryptDestroyHash(stream) == 0 && BCryptCloseAlgorithmProvider(provider, 0) == 0);
    require(fwrite(checksum, sizeof checksum, 1, stdout) == 1);
#endif
    return fflush(stdout) != 0;
}
