// The masked calls in C, with the promises SIMD.cr makes: check every active
// index before the first write, never touch an inactive `dst` element, and
// write in index order. `_any` versions read inactive `src` elements inside the
// slice, the others do not. Data and indices may start at any address.
//
// `_flags` versions put four mask bits in the condition flags with one `msr`
// and pick four addresses with `csel`. C has no intrinsic for that, and clang
// turns a ternary around a load or store into a branch. The best of the
// others is `_if`, the loop anyone would write.
#include <stdint.h>
#define ARGS uint8_t *restrict d, const uint8_t *restrict s, uint32_t limit, const uint8_t *restrict x, const uint8_t *restrict m, int64_t n, uint32_t fill
#define ON(i) ((m[(i) >> 3] >> ((i) & 7)) & 1)

static inline uint32_t get(const void *p) { uint32_t v; __builtin_memcpy(&v, p, 4); return v; }
static inline void put(void *p, uint32_t v) { __builtin_memcpy(p, &v, 4); }

static inline int any(const uint8_t *m, int64_t n) {
  uint32_t all = 0;
  for (int64_t i = 0; i < (n + 7) >> 3; i++) all |= m[i];
  return all != 0;
}

#ifdef __ARM_NEON
#include <arm_neon.h>
static inline uint32x4_t get4(const void *p) { uint32x4_t v; __builtin_memcpy(&v, p, 16); return v; }
static inline void put4(void *p, uint32x4_t v) { __builtin_memcpy(p, &v, 16); }
static const uint32x4_t POWERS = {1, 2, 4, 8};

// Whether every active index is below `limit`.
static inline int check(const uint8_t *x, const uint8_t *m, int64_t n, uint32_t limit) {
  if (limit == 0) return !any(m, n);
  const uint32x4_t p = POWERS;
  uint32x4_t a = vdupq_n_u32(0), b = a, c = a, e = a;
  int64_t i = 0;
#define STEP(max, k) max = vmaxq_u32(max, vandq_u32(get4(x + 4 * (i + k)), vtstq_u32(on, vshlq_n_u32(p, k))))
  for (; i + 16 <= n; i += 16) {
    uint16_t bits; __builtin_memcpy(&bits, m + i / 8, 2);
    uint32x4_t on = vdupq_n_u32(bits);
    STEP(a, 0); STEP(b, 4); STEP(c, 8); STEP(e, 12);
  }
  if (i + 8 <= n) {
    uint32x4_t on = vdupq_n_u32(m[i / 8]);
    STEP(a, 0); STEP(b, 4);
    i += 8;
  }
#undef STEP
  if (vmaxvq_u32(vmaxq_u32(vmaxq_u32(a, b), vmaxq_u32(c, e))) >= limit) return 0;
  for (; i < n; i++) if (ON(i) && get(x + 4 * i) >= limit) return 0;
  return 1;
}

// j0 to j3 are `on##k` where bits k to k + 3 of `bits` are on, else `off`.
#define PICK4(k, on0, on1, on2, on3, off) \
  uintptr_t j0, j1, j2, j3; \
  __asm__("msr nzcv, %4\n\tcsel %0, %5, %9, vs\n\tcsel %1, %6, %9, cs\n\tcsel %2, %7, %9, eq\n\tcsel %3, %8, %9, mi" \
          : "=&r"(j0), "=&r"(j1), "=&r"(j2), "=&r"(j3) \
          : "r"((uint64_t)(uint32_t)((uint32_t)bits << (28 - (k)))), "r"((uintptr_t)(on0)), "r"((uintptr_t)(on1)), \
            "r"((uintptr_t)(on2)), "r"((uintptr_t)(on3)), "r"((uintptr_t)(off)) : "cc")

// Sixteen lanes a step, then eight, then one at a time.
#define BLOCKS(FOUR) \
  int64_t i = 0; \
  for (; i + 16 <= n; i += 16) { uint16_t bits; __builtin_memcpy(&bits, m + i / 8, 2); FOUR(0) FOUR(4) FOUR(8) FOUR(12) } \
  if (i + 8 <= n) { uint16_t bits = m[i / 8]; FOUR(0) FOUR(4) i += 8; }

int c_load_flags(ARGS) {
  uint32_t aside[16];
  for (int k = 0; k < 16; k++) aside[k] = fill;
#define LANE(k, t) put(d + 4 * (i + k + t), get((const void *)(j##t + 4 * (k + t))));
#define FOUR(k) { const uint8_t *on = s + 4 * i; PICK4(k, on, on, on, on, aside); LANE(k, 0) LANE(k, 1) LANE(k, 2) LANE(k, 3) }
  BLOCKS(FOUR)
#undef LANE
#undef FOUR
  for (; i < n; i++) put(d + 4 * i, ON(i) ? get(s + 4 * i) : fill);
  return 1;
}

int c_store_flags(ARGS) {
  uint32_t aside[16];
#define LANE(k, t) put((void *)(j##t + 4 * (k + t)), get(s + 4 * (i + k + t)));
#define FOUR(k) { uint8_t *on = d + 4 * i; PICK4(k, on, on, on, on, aside); LANE(k, 0) LANE(k, 1) LANE(k, 2) LANE(k, 3) }
  BLOCKS(FOUR)
#undef LANE
#undef FOUR
  for (; i < n; i++) if (ON(i)) put(d + 4 * i, get(s + 4 * i));
  return 1;
}

// A local variable a whole number of elements from `base`, and that number.
#define ASIDE(base) \
  uint8_t room[8]; \
  uint8_t *aside = room + (((uintptr_t)(base) - (uintptr_t)room) & 3); \
  uintptr_t away = (uintptr_t)((intptr_t)((uintptr_t)aside - (uintptr_t)(base)) >> 2)
#define PICK_INDEX(k) const uint8_t *at = x + 4 * (i + k); PICK4(k, get(at), get(at + 4), get(at + 8), get(at + 12), away)

int c_gather_flags(ARGS) {
  if (!check(x, m, n, limit)) return 0;
  ASIDE(s);
  put(aside, fill);
#define LANE(k, t) put(d + 4 * (i + k + t), get((const void *)((uintptr_t)s + 4 * j##t)));
#define FOUR(k) { PICK_INDEX(k); LANE(k, 0) LANE(k, 1) LANE(k, 2) LANE(k, 3) }
  BLOCKS(FOUR)
#undef LANE
#undef FOUR
  for (; i < n; i++) put(d + 4 * i, ON(i) ? get(s + 4ull * get(x + 4 * i)) : fill);
  return 1;
}

int c_scatter_flags(ARGS) {
  if (!check(x, m, n, limit)) return 0;
  ASIDE(d);
#define LANE(k, t) put((void *)((uintptr_t)d + 4 * j##t), get(s + 4 * (i + k + t)));
#define FOUR(k) { PICK_INDEX(k); LANE(k, 0) LANE(k, 1) LANE(k, 2) LANE(k, 3) }
  BLOCKS(FOUR)
#undef LANE
#undef FOUR
  for (; i < n; i++) if (ON(i)) put(d + 4ull * get(x + 4 * i), get(s + 4 * i));
  return 1;
}

int c_load_hand_any(ARGS) {
  const uint32x4_t p = POWERS, f = vdupq_n_u32(fill);
  int64_t i = 0;
#define FOUR(k) put4(d + 4 * (i + k), vbslq_u32(vtstq_u32(on, vshlq_n_u32(p, k)), get4(s + 4 * (i + k)), f));
  for (; i + 16 <= n; i += 16) { uint16_t bits; __builtin_memcpy(&bits, m + i / 8, 2); uint32x4_t on = vdupq_n_u32(bits); FOUR(0) FOUR(4) FOUR(8) FOUR(12) }
  if (i + 8 <= n) { uint32x4_t on = vdupq_n_u32(m[i / 8]); FOUR(0) FOUR(4) i += 8; }
#undef FOUR
  for (; i < n; i++) put(d + 4 * i, ON(i) ? get(s + 4 * i) : fill);
  return 1;
}

int c_gather_hand_any(ARGS) {
  if (!check(x, m, n, limit)) return 0;
  const uint32x4_t p = POWERS, f = vdupq_n_u32(fill);
  int64_t i = 0;
#define FOUR(k) { \
    uint32x4_t on = vtstq_u32(all, vshlq_n_u32(p, k)); \
    uint64x2_t at = vreinterpretq_u64_u32(vandq_u32(on, get4(x + 4 * (i + k)))); \
    uint64_t a = vgetq_lane_u64(at, 0), b = vgetq_lane_u64(at, 1); \
    uint32x4_t v = vdupq_n_u32(get(s + 4ull * (uint32_t)a)); \
    v = vsetq_lane_u32(get(s + 4 * (a >> 32)), v, 1); \
    v = vsetq_lane_u32(get(s + 4ull * (uint32_t)b), v, 2); \
    v = vsetq_lane_u32(get(s + 4 * (b >> 32)), v, 3); \
    put4(d + 4 * (i + k), vbslq_u32(on, v, f)); }
  if (limit > 0) for (; i + 8 <= n; i += 8) { uint32x4_t all = vdupq_n_u32(m[i / 8]); FOUR(0) FOUR(4) }
#undef FOUR
  for (; i < n; i++) put(d + 4 * i, ON(i) ? get(s + 4ull * get(x + 4 * i)) : fill);
  return 1;
}
#else
// Whether every active index is below `limit`.
static inline int check(const uint8_t *x, const uint8_t *m, int64_t n, uint32_t limit) {
  if (limit == 0) return !any(m, n);
  uint32_t max = 0;
  for (int64_t i = 0; i < n; i++) { uint32_t at = ON(i) ? get(x + 4 * i) : 0; if (at > max) max = at; }
  return max < limit;
}
#endif

int c_load_if(ARGS) { for (int64_t i = 0; i < n; i++) put(d + 4 * i, ON(i) ? get(s + 4 * i) : fill); return 1; }
int c_store_if(ARGS) { for (int64_t i = 0; i < n; i++) if (ON(i)) put(d + 4 * i, get(s + 4 * i)); return 1; }
int c_gather_if(ARGS) {
  if (!check(x, m, n, limit)) return 0;
  for (int64_t i = 0; i < n; i++) put(d + 4 * i, ON(i) ? get(s + 4ull * get(x + 4 * i)) : fill);
  return 1;
}
int c_scatter_if(ARGS) {
  if (!check(x, m, n, limit)) return 0;
  for (int64_t i = 0; i < n; i++) if (ON(i)) put(d + 4ull * get(x + 4 * i), get(s + 4 * i));
  return 1;
}
