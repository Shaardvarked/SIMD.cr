// Row comparison in x86-64 C, for tools/benchmark-versus-C.sh. A row is a
// whole number of 16-byte blocks. The benchmark picks the SSE2, AVX2 or
// AVX-512 version once, to match what SIMD.cr may use.
//
// IDEAS selects how the bytes after the last four-vector step are compared:
//   0  one vector at a time, then one 16-byte block at a time
//   1  one vector at a time, the last overlapping the one before it. AVX-512
//      masks the last vector instead.
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#ifndef IDEAS
#define IDEAS 0
#endif

#define AVX2 __attribute__((target("avx2,bmi")))
#define AVX512 __attribute__((target("avx512f,avx512bw,bmi")))

static inline __m128i differ16(const uint8_t *a, const uint8_t *b, size_t at) {
    return _mm_xor_si128(_mm_loadu_si128((const __m128i *)(a + at)), _mm_loadu_si128((const __m128i *)(b + at)));
}

// One bit for each byte of `v` that is not zero.
static inline uint32_t nonzero16(__m128i v) {
    return (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128())) ^ 0xffff;
}

// The first differing byte from `at` on, one block at a time, or -1.
static inline long blocks_left(const uint8_t *a, const uint8_t *b, size_t at, size_t size) {
    for (; at < size; at += 16) {
        uint32_t bits = nonzero16(differ16(a, b, at));
        if (bits) return at + __builtin_ctz(bits);
    }
    return -1;
}

static inline long first_sse2(const uint8_t *a, const uint8_t *b, size_t size) {
    size_t at = 0;
    for (; at + 64 <= size; at += 64) {
        __m128i d0 = differ16(a, b, at), d1 = differ16(a, b, at + 16);
        __m128i d2 = differ16(a, b, at + 32), d3 = differ16(a, b, at + 48);
        if (nonzero16(_mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3)))) break;
    }
    return blocks_left(a, b, at, size);
}

AVX2 static inline __m256i differ32(const uint8_t *a, const uint8_t *b, size_t at) {
    return _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a + at)), _mm256_loadu_si256((const __m256i *)(b + at)));
}

AVX2 static inline int any32(__m256i v) { return !_mm256_testz_si256(v, v); }

// The index of the first nonzero byte of `v`, which has one.
AVX2 static inline long lane32(__m256i v) {
    return __builtin_ctz(~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256())));
}

AVX2 static inline long first_avx2(const uint8_t *a, const uint8_t *b, size_t size) {
    size_t at = 0;
    for (; at + 128 <= size; at += 128) {
        __m256i d0 = differ32(a, b, at), d1 = differ32(a, b, at + 32);
        __m256i d2 = differ32(a, b, at + 64), d3 = differ32(a, b, at + 96);
        if (any32(_mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3)))) {
            if (any32(d0)) return at + lane32(d0);
            if (any32(d1)) return at + 32 + lane32(d1);
            if (any32(d2)) return at + 64 + lane32(d2);
            return at + 96 + lane32(d3);
        }
    }
    for (; at + 32 <= size; at += 32) {
        __m256i d = differ32(a, b, at);
        if (any32(d)) return at + lane32(d);
    }
#if IDEAS >= 1
    if (at == size) return -1;
    if (size >= 32) {
        __m256i d = differ32(a, b, size - 32);
        return any32(d) ? (long)size - 32 + lane32(d) : -1;
    }
#endif
    return blocks_left(a, b, at, size);
}

AVX512 static inline __m512i load64(const uint8_t *p) { return _mm512_loadu_si512((const void *)p); }

AVX512 static inline uint64_t differ64(const uint8_t *a, const uint8_t *b, size_t at) {
    return _mm512_cmpneq_epi8_mask(load64(a + at), load64(b + at));
}

AVX512 static inline long first_avx512(const uint8_t *a, const uint8_t *b, size_t size) {
    size_t at = 0;
    for (; at + 256 <= size; at += 256) {
        __m512i d0 = _mm512_xor_si512(load64(a + at), load64(b + at));
        __m512i d1 = _mm512_xor_si512(load64(a + at + 64), load64(b + at + 64));
        __m512i d2 = _mm512_xor_si512(load64(a + at + 128), load64(b + at + 128));
        __m512i d3 = _mm512_xor_si512(load64(a + at + 192), load64(b + at + 192));
        __m512i all = _mm512_or_si512(_mm512_or_si512(d0, d1), _mm512_or_si512(d2, d3));
        if (_mm512_test_epi8_mask(all, all)) break;
    }
    for (; at + 64 <= size; at += 64) {
        uint64_t bits = differ64(a, b, at);
        if (bits) return at + __builtin_ctzll(bits);
    }
#if IDEAS >= 1
    if (at == size) return -1;
    __mmask64 left = ~0ull >> (64 - (size - at));
    uint64_t bits = _mm512_cmpneq_epi8_mask(_mm512_maskz_loadu_epi8(left, a + at), _mm512_maskz_loadu_epi8(left, b + at));
    return bits ? (long)at + (long)__builtin_ctzll(bits) : -1;
#else
    return blocks_left(a, b, at, size);
#endif
}

static void fill_sse2(uint8_t *buffer, const uint8_t *block, size_t size) {
    __m128i v = _mm_loadu_si128((const __m128i *)block);
    for (size_t at = 0; at < size; at += 16) _mm_storeu_si128((__m128i *)(buffer + at), v);
}

AVX2 static void fill_avx2(uint8_t *buffer, const uint8_t *block, size_t size) {
    __m128i half = _mm_loadu_si128((const __m128i *)block);
    __m256i v = _mm256_broadcastsi128_si256(half);
    size_t at = 0;
    for (; at + 32 <= size; at += 32) _mm256_storeu_si256((__m256i *)(buffer + at), v);
    if (at < size) _mm_storeu_si128((__m128i *)(buffer + at), half);
}

AVX512 static void fill_avx512(uint8_t *buffer, const uint8_t *block, size_t size) {
    __m128i quarter = _mm_loadu_si128((const __m128i *)block);
    __m512i v = _mm512_broadcast_i32x4(quarter);
    size_t at = 0;
    for (; at + 64 <= size; at += 64) _mm512_storeu_si512((void *)(buffer + at), v);
    for (; at < size; at += 16) _mm_storeu_si128((__m128i *)(buffer + at), quarter);
}

// Each version of a function is one that the tier can point at.
#define VERSIONS(tier, attribute)                                                          \
    attribute static int block_##tier(const uint8_t *a, const uint8_t *b, int blocks) {    \
        long at = first_##tier(a, b, (size_t)blocks * 16);                                 \
        return at < 0 ? blocks : (int)(at >> 4);                                           \
    }                                                                                      \
    attribute static int change_##tier(const uint8_t *a, const uint8_t *b, int blocks) {   \
        return first_##tier(a, b, (size_t)blocks * 16) >= 0;                               \
    }

VERSIONS(sse2, )
VERSIONS(avx2, AVX2)
VERSIONS(avx512, AVX512)

static int (*first_block)(const uint8_t *, const uint8_t *, int) = block_sse2;
static int (*any_change)(const uint8_t *, const uint8_t *, int) = change_sse2;
static void (*fill)(uint8_t *, const uint8_t *, size_t) = fill_sse2;

// 1 is SSE2, 2 is AVX2 and 3 or more is AVX-512.
void c_rows_tier(int tier) {
    first_block = tier >= 3 ? block_avx512 : tier == 2 ? block_avx2 : block_sse2;
    any_change = tier >= 3 ? change_avx512 : tier == 2 ? change_avx2 : change_sse2;
    fill = tier >= 3 ? fill_avx512 : tier == 2 ? fill_avx2 : fill_sse2;
}

// The first differing block, or `blocks` if the rows are equal.
int c_first_block(const uint8_t *a, const uint8_t *b, int blocks) {
    return blocks <= 0 ? 0 : first_block(a, b, blocks);
}

int c_any_change(const uint8_t *a, const uint8_t *b, int blocks) {
    return blocks > 0 && any_change(a, b, blocks);
}

void c_fill_blocks(uint8_t *buffer, const uint8_t *block, int blocks) {
    if (blocks > 0) fill(buffer, block, (size_t)blocks * 16);
}
