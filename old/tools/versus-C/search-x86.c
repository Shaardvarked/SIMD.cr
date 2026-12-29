// Byte and byte-set search in x86-64 C, for tools/benchmark-versus-C.sh.
// The benchmark sets the widest vectors to use, to match what SIMD.cr may use.
//
// IDEAS selects how much of SIMD.cr's method the searches use, each number
// adding to the one before:
//   0  a byte loop for what is left after the last whole vector. A set of up
//      to 8 bytes has two nibble tables, a larger one its 32-byte bitmap.
//   1  the last vector overlaps the one before it, and 4 to 15 bytes are one
//      vector loaded from both ends. AVX-512 masks the last vector instead.
//   2  nibble tables for every set they can hold, and a plain comparison for
//      a set of one
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#ifndef IDEAS
#define IDEAS 0
#endif

#define INLINE static inline __attribute__((always_inline))
#define SSSE3 __attribute__((target("ssse3")))
#define AVX2 __attribute__((target("avx2,bmi")))
#define AVX512 __attribute__((target("avx512f,avx512bw,bmi")))
#define VBMI __attribute__((target("avx512f,avx512bw,avx512vbmi,bmi")))

// 1 is SSSE3, 2 is AVX2, 3 is AVX-512 and 4 is AVX-512 with VBMI.
static int tier = 1;
void c_search_tier(int widest) { tier = widest; }

static inline __m128i load16(const uint8_t *p) { return _mm_loadu_si128((const __m128i *)p); }
AVX2 static inline __m256i load32(const uint8_t *p) { return _mm256_loadu_si256((const __m256i *)p); }
AVX512 static inline __m512i load64(const uint8_t *p) { return _mm512_loadu_si512((const void *)p); }

static int64_t byte_sse2(const uint8_t *input, int64_t size, uint8_t needle) {
    const __m128i n = _mm_set1_epi8((char)needle);
    int64_t at = 0;
    for (; at + 16 <= size; at += 16) {
        uint32_t bits = _mm_movemask_epi8(_mm_cmpeq_epi8(load16(input + at), n));
        if (bits) return at + __builtin_ctz(bits);
    }
#if IDEAS >= 1
    if (at == size) return -1;
    if (size >= 16) {
        uint32_t bits = _mm_movemask_epi8(_mm_cmpeq_epi8(load16(input + size - 16), n));
        return bits ? size - 16 + __builtin_ctz(bits) : -1;
    }
#endif
    for (; at < size; at++)
        if (input[at] == needle) return at;
    return -1;
}

AVX2 static int64_t byte_avx2(const uint8_t *input, int64_t size, uint8_t needle) {
    const __m256i n = _mm256_set1_epi8((char)needle);
    int64_t at = 0;
    for (; at + 128 <= size; at += 128) {
        __m256i a = _mm256_cmpeq_epi8(load32(input + at), n), b = _mm256_cmpeq_epi8(load32(input + at + 32), n);
        __m256i c = _mm256_cmpeq_epi8(load32(input + at + 64), n), d = _mm256_cmpeq_epi8(load32(input + at + 96), n);
        if (_mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d)))) break;
    }
    for (; at + 32 <= size; at += 32) {
        uint32_t bits = _mm256_movemask_epi8(_mm256_cmpeq_epi8(load32(input + at), n));
        if (bits) return at + __builtin_ctz(bits);
    }
#if IDEAS >= 1
    if (at == size) return -1;
    uint32_t bits = _mm256_movemask_epi8(_mm256_cmpeq_epi8(load32(input + size - 32), n));
    return bits ? size - 32 + __builtin_ctz(bits) : -1;
#else
    for (; at < size; at++)
        if (input[at] == needle) return at;
    return -1;
#endif
}

AVX512 static int64_t byte_avx512(const uint8_t *input, int64_t size, uint8_t needle) {
    const __m512i n = _mm512_set1_epi8((char)needle);
    int64_t at = 0;
    for (; at + 64 <= size; at += 64) {
        uint64_t bits = _mm512_cmpeq_epi8_mask(load64(input + at), n);
        if (bits) return at + __builtin_ctzll(bits);
    }
#if IDEAS >= 1
    if (at == size) return -1;
    __mmask64 left = ~0ull >> (64 - (size - at));
    uint64_t bits = _mm512_mask_cmpeq_epi8_mask(left, _mm512_maskz_loadu_epi8(left, input + at), n);
    return bits ? at + (int64_t)__builtin_ctzll(bits) : -1;
#else
    for (; at < size; at++)
        if (input[at] == needle) return at;
    return -1;
#endif
}

int64_t c_find_byte(const uint8_t *input, int64_t size, uint8_t needle) {
    if (tier >= 3 && size >= (IDEAS >= 1 ? 1 : 64)) return byte_avx512(input, size, needle);
    if (tier >= 2 && size >= 32) return byte_avx2(input, size, needle);
    return byte_sse2(input, size, needle);
}

// What the searches need to know about the set searched last. Each bit of
// the nibble tables stands for one group: high nibbles that go with the same
// low nibbles. They hold a set of up to eight groups exactly.
static const uint8_t *prepared;
static uint8_t low_table[16], high_table[16];
static int nibble_tables, members;
static uint8_t member;

static __attribute__((noinline)) void prepare(const uint8_t *set) {
    uint16_t rows[16] = {0}, groups[16];
    int count = 0;
    members = 0;
    memset(low_table, 0, 16);
    memset(high_table, 0, 16);
    for (int byte = 0; byte < 256; byte++)
        if (set[byte >> 3] >> (byte & 7) & 1) {
            rows[byte >> 4] |= 1u << (byte & 15);
            member = byte;
            members++;
        }
    for (int high = 0; high < 16; high++) {
        if (!rows[high]) continue;
        int group = 0;
        while (group < count && groups[group] != rows[high]) group++;
        if (group == count) groups[count++] = rows[high];
        high_table[high] |= 1u << (group & 7);
        for (int low = 0; low < 16; low++)
            if (rows[high] >> low & 1) low_table[low] |= 1u << (group & 7);
    }
    nibble_tables = count <= 8 && (IDEAS >= 2 || members <= 8);
    prepared = set;
}

static inline int64_t bytes_left(const uint8_t *input, int64_t at, int64_t size, const uint8_t *set) {
    for (; at < size; at++)
        if (set[input[at] >> 3] >> (input[at] & 7) & 1) return at;
    return -1;
}

// The nibble tables, low first, or the two halves of the bitmap. Searches take
// `nibbles` as a constant, so that no loop tests which of them it has.
typedef struct { __m128i first, second; } Tables16;
typedef struct { __m256i first, second; } Tables32;

SSSE3 INLINE Tables16 tables16(const uint8_t *set, int nibbles) {
    Tables16 t = {load16(nibbles ? low_table : set), load16(nibbles ? high_table : set + 16)};
    return t;
}

// One bit for each byte of `v` in the set.
SSSE3 INLINE uint32_t hits16(__m128i v, Tables16 t, int nibbles) {
    __m128i hits;
    if (nibbles) {
        const __m128i nibble = _mm_set1_epi8(15);
        hits = _mm_and_si128(_mm_shuffle_epi8(t.first, _mm_and_si128(v, nibble)),
                             _mm_shuffle_epi8(t.second, _mm_and_si128(_mm_srli_epi16(v, 4), nibble)));
    } else {
        // An index with its top bit set looks up zero, so each half of the
        // bitmap answers only for its own sixteen bytes.
        const __m128i bits = _mm_set1_epi64x((long long)0x8040201008040201ull);
        __m128i index = _mm_and_si128(_mm_srli_epi16(v, 3), _mm_set1_epi8(31));
        __m128i row = _mm_or_si128(_mm_shuffle_epi8(t.first, _mm_add_epi8(index, _mm_set1_epi8(0x70))),
                                   _mm_shuffle_epi8(t.second, _mm_sub_epi8(index, _mm_set1_epi8(16))));
        hits = _mm_and_si128(row, _mm_shuffle_epi8(bits, _mm_and_si128(v, _mm_set1_epi8(7))));
    }
    return (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(hits, _mm_setzero_si128())) ^ 0xffff;
}

SSSE3 INLINE int64_t scan_ssse3(const uint8_t *input, int64_t size, const uint8_t *set, int nibbles) {
    const Tables16 t = tables16(set, nibbles);
    int64_t at = 0;
    for (; at + 16 <= size; at += 16) {
        uint32_t bits = hits16(load16(input + at), t, nibbles);
        if (bits) return at + __builtin_ctz(bits);
    }
#if IDEAS >= 1
    if (at == size) return -1;
    uint32_t bits = hits16(load16(input + size - 16), t, nibbles);
    return bits ? size - 16 + __builtin_ctz(bits) : -1;
#endif
    return bytes_left(input, at, size, set);
}

SSSE3 static int64_t set_ssse3(const uint8_t *input, int64_t size, const uint8_t *set) {
    return nibble_tables ? scan_ssse3(input, size, set, 1) : scan_ssse3(input, size, set, 0);
}

#if IDEAS >= 1
// 4 to 15 bytes: 8 or 4 from each end in one vector. Where they overlap, the
// lower lane of a byte comes first.
SSSE3 static int64_t set_short(const uint8_t *input, int64_t size, const uint8_t *set) {
    int64_t half = size >= 8 ? 8 : 4;
    __m128i v;
    if (half == 8) {
        v = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)input), _mm_loadl_epi64((const __m128i *)(input + size - 8)));
    } else {
        int32_t low, high;
        memcpy(&low, input, 4);
        memcpy(&high, input + size - 4, 4);
        v = _mm_unpacklo_epi32(_mm_cvtsi32_si128(low), _mm_cvtsi32_si128(high));
    }
    uint32_t bits = nibble_tables ? hits16(v, tables16(set, 1), 1) : hits16(v, tables16(set, 0), 0);
    if (half == 4) bits &= 0xff;
    if (!bits) return -1;
    int64_t lane = __builtin_ctz(bits);
    return lane < half ? lane : lane + size - 2 * half;
}
#endif

AVX2 INLINE __m256i hits32(__m256i v, Tables32 t, int nibbles) {
    if (nibbles) {
        const __m256i nibble = _mm256_set1_epi8(15);
        return _mm256_and_si256(_mm256_shuffle_epi8(t.first, _mm256_and_si256(v, nibble)),
                                _mm256_shuffle_epi8(t.second, _mm256_and_si256(_mm256_srli_epi16(v, 4), nibble)));
    }
    const __m256i bits = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    __m256i index = _mm256_and_si256(_mm256_srli_epi16(v, 3), _mm256_set1_epi8(31));
    __m256i row = _mm256_or_si256(_mm256_shuffle_epi8(t.first, _mm256_add_epi8(index, _mm256_set1_epi8(0x70))),
                                  _mm256_shuffle_epi8(t.second, _mm256_sub_epi8(index, _mm256_set1_epi8(16))));
    return _mm256_and_si256(row, _mm256_shuffle_epi8(bits, _mm256_and_si256(v, _mm256_set1_epi8(7))));
}

AVX2 static inline uint32_t mask32(__m256i hits) {
    return ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(hits, _mm256_setzero_si256()));
}

AVX2 INLINE int64_t scan_avx2(const uint8_t *input, int64_t size, const uint8_t *set, int nibbles) {
    const Tables16 half = tables16(set, nibbles);
    const Tables32 t = {_mm256_broadcastsi128_si256(half.first), _mm256_broadcastsi128_si256(half.second)};
    int64_t at = 0;
    for (; at + 128 <= size; at += 128) {
        __m256i a = hits32(load32(input + at), t, nibbles), b = hits32(load32(input + at + 32), t, nibbles);
        __m256i c = hits32(load32(input + at + 64), t, nibbles), d = hits32(load32(input + at + 96), t, nibbles);
        __m256i all = _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d));
        if (!_mm256_testz_si256(all, all)) {
            uint32_t bits;
            if ((bits = mask32(a))) return at + __builtin_ctz(bits);
            if ((bits = mask32(b))) return at + 32 + __builtin_ctz(bits);
            if ((bits = mask32(c))) return at + 64 + __builtin_ctz(bits);
            return at + 96 + __builtin_ctz(mask32(d));
        }
    }
    for (; at + 32 <= size; at += 32) {
        uint32_t bits = mask32(hits32(load32(input + at), t, nibbles));
        if (bits) return at + __builtin_ctz(bits);
    }
#if IDEAS >= 1
    if (at == size) return -1;
    uint32_t bits = mask32(hits32(load32(input + size - 32), t, nibbles));
    return bits ? size - 32 + __builtin_ctz(bits) : -1;
#endif
    return bytes_left(input, at, size, set);
}

AVX2 static int64_t set_avx2(const uint8_t *input, int64_t size, const uint8_t *set) {
    return nibble_tables ? scan_avx2(input, size, set, 1) : scan_avx2(input, size, set, 0);
}

// `vpermb` looks up a table of 64 bytes, so it reads the whole bitmap at once.
VBMI static inline uint64_t hits64(__m512i v, __m512i bitmap) {
    const __m512i bits = _mm512_set1_epi64((long long)0x8040201008040201ull);
    __m512i row = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16(v, 3), _mm512_set1_epi8(31)), bitmap);
    return _mm512_test_epi8_mask(row, _mm512_shuffle_epi8(bits, _mm512_and_si512(v, _mm512_set1_epi8(7))));
}

VBMI static int64_t set_vbmi(const uint8_t *input, int64_t size, const uint8_t *set) {
    const __m512i bitmap = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)set));
    int64_t at = 0;
    for (; at + 64 <= size; at += 64) {
        uint64_t bits = hits64(load64(input + at), bitmap);
        if (bits) return at + __builtin_ctzll(bits);
    }
#if IDEAS >= 1
    if (at == size) return -1;
    __mmask64 left = ~0ull >> (64 - (size - at));
    uint64_t bits = hits64(_mm512_maskz_loadu_epi8(left, input + at), bitmap) & left;
    return bits ? at + (int64_t)__builtin_ctzll(bits) : -1;
#endif
    return bytes_left(input, at, size, set);
}

int64_t c_find_in_set(const uint8_t *input, int64_t size, const uint8_t *set) {
    if (prepared != set) prepare(set);
#if IDEAS >= 2
    if (members == 1) return c_find_byte(input, size, member);
#endif
    if (tier >= 4 && size >= (IDEAS >= 1 ? 1 : 64)) return set_vbmi(input, size, set);
    if (tier >= 2 && size >= 32) return set_avx2(input, size, set);
    if (size >= 16) return set_ssse3(input, size, set);
#if IDEAS >= 1
    if (size >= 4) return set_short(input, size, set);
#endif
    return bytes_left(input, 0, size, set);
}
