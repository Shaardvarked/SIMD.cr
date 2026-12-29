// Byte and byte-set search in NEON C, for tools/benchmark-versus-C.sh.
// docs/WHY-IT-MATCHES-C.md has the results.
//
// IDEAS selects how much of SIMD.cr's method the set search uses, each
// number adding to the ones before:
//   0  the set's 32-byte bitmap, 16 bytes per step, a byte loop for the rest
//   1  under 16 bytes, one vector loaded from both ends
//   2  the last 16 bytes as one overlapping vector, so no byte loop
//   3  two 16-byte nibble tables in place of the bitmap from 16 bytes
//   4  64 bytes per step, with one test
//   5  a plain comparison for a set of one above 128 bytes
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>

#ifndef IDEAS
#define IDEAS 0
#endif

static inline uint64_t nibbles(uint8x16_t hits) {
    uint8x8_t packed = vshrn_n_u16(vreinterpretq_u16_u8(hits), 4);
    return vget_lane_u64(vreinterpret_u64_u8(packed), 0);
}

static inline uint64_t any(uint8x16_t v) {
    return vgetq_lane_u64(vreinterpretq_u64_u8(vpmaxq_u8(v, v)), 0);
}

static inline int64_t lane(uint64_t bits) { return __builtin_ctzll(bits) >> 2; }

static inline int64_t first_of_four(uint8x16_t a, uint8x16_t b, uint8x16_t c, uint8x16_t d) {
    uint64_t bits;
    if ((bits = nibbles(a))) return lane(bits);
    if ((bits = nibbles(b))) return 16 + lane(bits);
    if ((bits = nibbles(c))) return 32 + lane(bits);
    return 48 + lane(nibbles(d));
}

int64_t c_find_byte(const uint8_t *input, int64_t size, uint8_t needle) {
    const uint8x16_t n = vdupq_n_u8(needle);
    int64_t at = 0;
    for (; at + 64 <= size; at += 64) {
        uint8x16_t a = vceqq_u8(vld1q_u8(input + at), n), b = vceqq_u8(vld1q_u8(input + at + 16), n);
        uint8x16_t c = vceqq_u8(vld1q_u8(input + at + 32), n), d = vceqq_u8(vld1q_u8(input + at + 48), n);
        if (any(vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d)))) return at + first_of_four(a, b, c, d);
    }
    for (; at + 16 <= size; at += 16) {
        uint64_t bits = nibbles(vceqq_u8(vld1q_u8(input + at), n));
        if (bits) return at + lane(bits);
    }
    for (; at < size; at++)
        if (input[at] == needle) return at;
    return -1;
}

// Byte c is in the set when bit c & 7 of the bitmap's byte c >> 3 is set.
static inline uint8x16_t in_bitmap(uint8x16_t v, uint8x16x2_t bitmap) {
    uint8x16_t bit = vshlq_u8(vdupq_n_u8(1), vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(7))));
    return vtstq_u8(vqtbl2q_u8(bitmap, vshrq_n_u8(v, 3)), bit);
}

static inline uint8x16x2_t load_bitmap(const uint8_t *set) {
    uint8x16x2_t bitmap = {{vld1q_u8(set), vld1q_u8(set + 16)}};
    return bitmap;
}

#if IDEAS >= 1
// 4 to 15 bytes: 8 or 4 from each end in one vector. Where they overlap, the
// lower lane of a byte comes first.
static inline int64_t find_short(const uint8_t *input, int64_t size, const uint8_t *set) {
    uint64_t head = 0, tail = 0;
    int64_t half = size >= 8 ? 8 : 4;
    if (half == 8) {
        memcpy(&head, input, 8);
        memcpy(&tail, input + size - 8, 8);
    } else {
        uint32_t low, high;
        memcpy(&low, input, 4);
        memcpy(&high, input + size - 4, 4);
        head = low | (uint64_t)high << 32;
    }
    uint64_t bits = nibbles(in_bitmap(vcombine_u8(vcreate_u8(head), vcreate_u8(tail)), load_bitmap(set)));
    if (half == 4) bits = (uint32_t)bits;
    if (!bits) return -1;
    return lane(bits) < half ? lane(bits) : lane(bits) + size - 2 * half;
}
#endif

#if IDEAS >= 3
// The nibble tables of the set searched last. High nibbles that go with the
// same low nibbles share a table bit, so the tables are exact for up to eight
// different groups. prepare() traps on a set that has more.
static const uint8_t *prepared;
static uint8_t low_table[16], high_table[16];
static int members;
static uint8_t member;

static __attribute__((noinline)) void prepare(const uint8_t *set) {
    uint16_t rows[16] = {0}, groups[8];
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
        if (group == 8) __builtin_trap();
        if (group == count) groups[count++] = rows[high];
        high_table[high] = 1u << group;
        for (int low = 0; low < 16; low++)
            if (rows[high] >> low & 1) low_table[low] |= 1u << group;
    }
    prepared = set;
}

#define HITS(v) \
    vtstq_u8(vqtbl1q_u8(low, vandq_u8(v, vdupq_n_u8(15))), vqtbl1q_u8(high, vshrq_n_u8(v, 4)))
#else
#define HITS(v) in_bitmap(v, bitmap)
#endif

int64_t c_find_in_set(const uint8_t *input, int64_t size, const uint8_t *set) {
#if IDEAS >= 1
    if (size >= 4 && size < 16) return find_short(input, size, set);
#endif
    int64_t at = 0;
    if (size >= 16) {
#if IDEAS >= 3
        if (prepared != set) prepare(set);
        const uint8x16_t low = vld1q_u8(low_table), high = vld1q_u8(high_table);
#else
        const uint8x16x2_t bitmap = load_bitmap(set);
#endif
#if IDEAS >= 5
        if (members == 1 && size > 128) return c_find_byte(input, size, member);
#endif
#if IDEAS >= 4
        for (; at + 64 <= size; at += 64) {
            uint8x16_t a = vld1q_u8(input + at), b = vld1q_u8(input + at + 16);
            uint8x16_t c = vld1q_u8(input + at + 32), d = vld1q_u8(input + at + 48);
            a = HITS(a), b = HITS(b), c = HITS(c), d = HITS(d);
            if (any(vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d)))) return at + first_of_four(a, b, c, d);
        }
#endif
        for (; at + 16 <= size; at += 16) {
            uint64_t bits = nibbles(HITS(vld1q_u8(input + at)));
            if (bits) return at + lane(bits);
        }
#if IDEAS >= 2
        if (at == size) return -1;
        uint64_t bits = nibbles(HITS(vld1q_u8(input + size - 16)));
        return bits ? size - 16 + lane(bits) : -1;
#endif
    }
    for (; at < size; at++)
        if (set[input[at] >> 3] >> (input[at] & 7) & 1) return at;
    return -1;
}
