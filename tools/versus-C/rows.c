// Row comparison in NEON C, for tools/benchmark-versus-C.sh. A row is a whole
// number of 16-byte blocks. docs/WHY-IT-MATCHES-C.md has the results.
//
// IDEAS selects how much of SIMD.cr's method the C uses:
//   0  128 bytes per step, then the rest one block and one branch at a time
//   1  the rest in pairs of vectors, the last pair overlapping
//   2  also 64 bytes per step, each with its own test
// LD1 loads each 64-byte step with four-register ld1 instead of ldp.
#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

#ifndef IDEAS
#define IDEAS 0
#endif

static inline uint8x16_t differ(const uint8_t *a, const uint8_t *b, size_t at) {
    return veorq_u8(vld1q_u8(a + at), vld1q_u8(b + at));
}

static inline uint64_t any(uint8x16_t v) {
    return vgetq_lane_u64(vreinterpretq_u64_u8(vpmaxq_u8(v, v)), 0);
}

#if IDEAS >= 1
// The index of the first nonzero byte of `v`, which has one.
static inline long lane(uint8x16_t v) {
    uint8x8_t nibbles = vshrn_n_u16(vreinterpretq_u16_u8(vtstq_u8(v, v)), 4);
    return __builtin_ctzll(vget_lane_u64(vreinterpret_u64_u8(nibbles), 0)) >> 2;
}

// Compares one vector at `x` and one at `y`, where x <= y.
static inline long pair(const uint8_t *a, const uint8_t *b, size_t x, size_t y) {
    uint8x16_t first = differ(a, b, x), second = differ(a, b, y);
    if (!any(vorrq_u8(first, second))) return -1;
    return any(first) ? (long)x + lane(first) : (long)y + lane(second);
}
#endif

static inline long first_difference(const uint8_t *a, const uint8_t *b, size_t size) {
    size_t at = 0;
#if IDEAS < 2
    for (; at + 128 <= size; at += 128) {
        uint8x16_t d[8];
        for (int k = 0; k < 8; k++) d[k] = differ(a, b, at + 16 * k);
        uint8x16_t low = vorrq_u8(vorrq_u8(d[0], d[1]), vorrq_u8(d[2], d[3]));
        uint8x16_t high = vorrq_u8(vorrq_u8(d[4], d[5]), vorrq_u8(d[6], d[7]));
        if (vmaxvq_u8(vorrq_u8(low, high)) != 0)
            for (int k = 0; k < 8; k++)
                if (vmaxvq_u8(d[k]) != 0) return at + 16 * k;
    }
#else
    for (; at + 64 <= size; at += 64) {
#ifdef LD1
        uint8x16x4_t p = vld1q_u8_x4(a + at), q = vld1q_u8_x4(b + at);
        uint8x16_t d0 = veorq_u8(p.val[0], q.val[0]), d1 = veorq_u8(p.val[1], q.val[1]);
        uint8x16_t d2 = veorq_u8(p.val[2], q.val[2]), d3 = veorq_u8(p.val[3], q.val[3]);
#else
        uint8x16_t d0 = differ(a, b, at), d1 = differ(a, b, at + 16);
        uint8x16_t d2 = differ(a, b, at + 32), d3 = differ(a, b, at + 48);
#endif
        if (any(vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3)))) {
            if (any(d0)) return at + lane(d0);
            if (any(d1)) return at + 16 + lane(d1);
            if (any(d2)) return at + 32 + lane(d2);
            return at + 48 + lane(d3);
        }
    }
#endif
#if IDEAS == 0
    for (; at < size; at += 16)
        if (vmaxvq_u8(differ(a, b, at)) != 0) return at;
    return -1;
#else
    // `size` is at least 16, so the last vector can start before `at`.
    for (; size - at > 32; at += 32) {
        long hit = pair(a, b, at, at + 16);
        if (hit >= 0) return hit;
    }
    if (at == size) return -1;
    return pair(a, b, at < size - 16 ? at : size - 16, size - 16);
#endif
}

// The first differing block, or `blocks` if the rows are equal.
int c_first_block(const uint8_t *a, const uint8_t *b, int blocks) {
    if (blocks <= 0) return 0;
    long at = first_difference(a, b, (size_t)blocks * 16);
    return at < 0 ? blocks : (int)(at >> 4);
}

int c_any_change(const uint8_t *a, const uint8_t *b, int blocks) {
    return blocks > 0 && first_difference(a, b, (size_t)blocks * 16) >= 0;
}

void c_fill_blocks(uint8_t *buffer, const uint8_t *block, int blocks) {
    uint8x16_t v = vld1q_u8(block);
    for (int i = 0; i < blocks; i++) vst1q_u8(buffer + 16 * (size_t)i, v);
}
