// Comparison of inputs under 16 bytes in C, for tools/benchmark-versus-C.sh.
// Two words that can overlap cover the input. A plain byte loop and memcmp
// were both slower when lengths vary (docs/history/BENCHMARKS.md).
#include <stdint.h>
#include <string.h>

static inline uint64_t differ8(const uint8_t *a, const uint8_t *b, int64_t at) {
    uint64_t x, y;
    memcpy(&x, a + at, 8);
    memcpy(&y, b + at, 8);
    return x ^ y;
}

static inline uint64_t differ4(const uint8_t *a, const uint8_t *b, int64_t at) {
    uint32_t x, y;
    memcpy(&x, a + at, 4);
    memcpy(&y, b + at, 4);
    return x ^ y;
}

// The first differing byte, or -1 if the inputs are equal.
int64_t c_short_first(const uint8_t *a, const uint8_t *b, int64_t size) {
    if (size >= 8) {
        uint64_t bits = differ8(a, b, 0);
        if (bits) return __builtin_ctzll(bits) >> 3;
        bits = differ8(a, b, size - 8);
        return bits ? size - 8 + (__builtin_ctzll(bits) >> 3) : -1;
    }
    if (size >= 4) {
        uint64_t bits = differ4(a, b, 0) | differ4(a, b, size - 4) << 32;
        if (!bits) return -1;
        int64_t at = __builtin_ctzll(bits) >> 3;
        return at < 4 ? at : at + size - 8;
    }
    for (int64_t i = 0; i < size; i++)
        if (a[i] != b[i]) return i;
    return -1;
}

int c_short_equal(const uint8_t *a, const uint8_t *b, int64_t size) {
    if (size >= 8) return (differ8(a, b, 0) | differ8(a, b, size - 8)) == 0;
    if (size >= 4) return (differ4(a, b, 0) | differ4(a, b, size - 4)) == 0;
    for (int64_t i = 0; i < size; i++)
        if (a[i] != b[i]) return 0;
    return 1;
}

// For longer inputs of mixed lengths, all equal: the C library's comparison.
int64_t c_library_first(const uint8_t *a, const uint8_t *b, int64_t size) {
    return memcmp(a, b, size) ? 0 : -1;
}

// The first differing byte of 8 bytes or more, word by word, or -1.
int64_t c_words_first(const uint8_t *a, const uint8_t *b, int64_t size) {
    for (int64_t at = 0; at + 8 <= size; at += 8) {
        uint64_t bits = differ8(a, b, at);
        if (bits) return at + (__builtin_ctzll(bits) >> 3);
    }
    uint64_t bits = differ8(a, b, size - 8);
    return bits ? size - 8 + (__builtin_ctzll(bits) >> 3) : -1;
}
