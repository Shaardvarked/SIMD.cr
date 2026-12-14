// One process per register fault or repeated kernel sequence. A table of
// Crystal fun addresses avoids calling internal Crystal symbols as C.
#include <windows.h>
#include <bcrypt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cpuid.h>
#include "w1_image.h"

typedef void (*Entry)(void);
typedef struct { Entry fn; const void *a, *b; uint64_t n; } Call;
typedef struct { Entry fn; unsigned features, type, whole; } Item;
#include "w1c_abi_entries.h"
extern void w1c_sequence(Call *, size_t, unsigned char *);
extern double probe_jaccard_bits(unsigned char *, unsigned char *, int, int);
extern double probe_cosine_similarity_f32(float *, float *, int, int);
extern double probe_cosine_similarity_f64(double *, double *, int, int);

enum { LENGTH = 576, MAXIMUM = 20 };
static unsigned char x[LENGTH], y[LENGTH];
static float a[LENGTH], b[LENGTH];
static double u[LENGTH], v[LENGTH];
static _Alignas(16) unsigned char pairs[MAXIMUM][1216];

static unsigned capabilities(const char *nonce) {
    unsigned eax, ebx, edx, c1, b7, c7, state = 0;
    __cpuid(1, eax, ebx, c1, edx);
    __cpuid_count(7, 0, eax, b7, c7, edx);
    if ((c1 & (3u << 27)) == (3u << 27))
        __asm__ volatile("xgetbv" : "=a"(state), "=d"(edx) : "c"(0));
    printf("HOST %s %x %x %x %x\n", nonce, c1, b7, c7, state);
    unsigned features = (c1 & (1u << 23)) ? 4 : 0;
    if ((state & 6) == 6 && (b7 & 32)) {
        features |= 1;
        if (c1 & 4096) features |= 2;
        if ((state & 0xe6) == 0xe6 && (b7 & 0xc0030000) == 0xc0030000) {
            features |= 8;
            if ((c7 & 0x5000) == 0x5000) features |= 16;
        }
    }
    return features;
}

// Only the audited fields leave the process. Ignore volatile register data,
// the x87 instruction/data pointers and the reserved FXSAVE bytes.
static void emit(const unsigned char *src, unsigned result_type) {
    static const char digits[] = "0123456789abcdef";
    char hex[1217];
    for (int j = 0; j < 608; ++j) {
        unsigned value = (j < 5 || (24 <= j && j < 28) ||
                          (result_type >= 2 && 160 <= j && j < 168) ||
                          (256 <= j && j < 416) || (512 <= j && j < 584) ||
                          (result_type == 1 && 592 <= j && j < 600)) ? src[j] : 0;
        if (j == 585) value = src[j] & 4; // DF alone
        hex[2*j] = digits[value >> 4];
        hex[2*j+1] = digits[value & 15];
    }
    hex[1216] = 0;
    printf(" %s", hex);
}

int w1c_drive(int argc, char **argv) {
    if (argc < 3 || argc > 3 + MAXIMUM || !image_matches(argv[1]) ||
        getenv("SIMD_TRACE_DISPATCH") || getenv("SIMD_DISABLE_FEATURES")) return 21;
    base = (const unsigned char *)GetModuleHandleW(NULL);
    if (!base) return 22;
    nt = (const IMAGE_NT_HEADERS64 *)(base + ((IMAGE_DOS_HEADER *)base)->e_lfanew);
    unsigned features = capabilities(argv[2]);
    if (argc == 3) return 0;
    for (int i = 0; i < LENGTH; ++i) {
        x[i] = 15; y[i] = 51;
        a[i] = u[i] = 1;
        b[i] = v[i] = 2;
    }
    const void *left[] = {x,x,a,u}, *right[] = {y,y,b,v};
    unsigned ids[MAXIMUM], rvas[MAXIMUM], count = argc - 3;
    Call calls[MAXIMUM];
    for (unsigned i = 0; i < count; ++i) {
        char extra;
        if (sscanf(argv[3+i], "%u:%u%c", &ids[i], &rvas[i], &extra) != 2 ||
            ids[i] >= sizeof(items)/sizeof(items[0]) || !contains(rvas[i], 1, 1)) return 23;
        Item entry = items[ids[i]];
        if ((entry.features & features) != entry.features || (const unsigned char *)entry.fn != base + rvas[i])
            return 24;
        calls[i] = (Call){entry.fn, left[entry.type], right[entry.type], LENGTH};
    }
    w1c_sequence(calls, count, pairs[0]);
    for (unsigned i = 0; i < count; ++i) {
        // Validate alignment here. Keep only the change relative to entry.
        uint64_t before, after;
        memcpy(&before, pairs[i]+576, sizeof before);
        memcpy(&after, pairs[i]+608+576, sizeof after);
        if (!before || before%16) return 25;
        after -= before;
        memset(pairs[i]+576, 0, sizeof before);
        memcpy(pairs[i]+608+576, &after, sizeof after);
        printf("CALL %u %u %u", i, ids[i], rvas[i]);
        emit(pairs[i], 0);
        emit(pairs[i]+608, items[ids[i]].type);
        printf("\n");
    }
    Item head = items[ids[0]];
    if (head.whole) {
        int tier = (head.features & 8) ? 6 : 3; // SIMD::Backend AVX512 or AVX2
        double value = head.type == 1 ? probe_jaccard_bits(x, y, LENGTH, tier) :
                       head.type == 2 ? probe_cosine_similarity_f32(a, b, LENGTH, tier) :
                                        probe_cosine_similarity_f64(u, v, LENGTH, tier);
        uint64_t bits;
        memcpy(&bits, &value, 8);
        printf("PUBLIC %llx\n", (unsigned long long)bits);
    }
    return 0;
}
