// The masked calls in C, with the promises SIMD.cr makes: check every active
// index before the first write, never touch an inactive `dst` element, and
// write in index order. `_any` versions read inactive `src` elements inside the
// slice, the others do not. Data and indices may start at any address.
//
// Built once for each CPU level, with the start of the names in LEVEL: `c` for
// the base level, `c512` for AVX-512 and `csve` for SVE.
//
// `_if` is the loop anyone would write. `_flags` picks addresses with `csel`,
// four from one `msr`, or with `cmov`. C has no way to ask for that, and clang
// turns a ternary around a load or store into a branch. `_hand` uses the masked
// instructions of the level through intrinsics.
#include <stdint.h>
#ifndef LEVEL
#define LEVEL c
#endif
#define JOIN(a, b) a##_##b
#define NAMED(level, name) JOIN(level, name)
#define FN(name) NAMED(LEVEL, name)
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

#ifndef __ARM_FEATURE_SVE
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
#endif
#endif

#ifdef __ARM_FEATURE_SVE
#include <arm_sve.h>
// Four vectors a step, so that a predicate is exactly the mask bytes of one.
// The last step has a copy of the bytes that are left. `p` is on for active
// lanes, and `W(k)` for lanes below `n`.
#define SVE_STEP(from, BODY) { \
    svbool_t all = *(const svbool_t *)(from), lo = svunpklo_b(all), hi = svunpkhi_b(all); \
    BODY(0, svunpklo_b(lo)) BODY(1, svunpkhi_b(lo)) BODY(2, svunpklo_b(hi)) BODY(3, svunpkhi_b(hi)) \
  }
#define SVE_STEPS(BODY) \
  const int64_t step = svcntb(), w4 = svcntw(); \
  const svbool_t whole = svptrue_b32(); \
  int64_t i = 0; \
  for (; i + step <= n; i += step) { const int last = 0; (void)last; SVE_STEP(m + i / 8, BODY) } \
  if (i < n) { \
    const int last = 1; (void)last; \
    uint8_t rest[32] = {0}; \
    for (int64_t k = 0; k < (n - i + 7) / 8; k++) rest[k] = m[i / 8 + k]; \
    SVE_STEP(rest, BODY) \
  } \
  (void)whole
#define AT(base, k) ((base) + 4 * (i + (k) * w4))
#define W(k) (last ? svwhilelt_b32_s64(i + (k) * w4, n) : whole)

static inline int check(const uint8_t *x, const uint8_t *m, int64_t n, uint32_t limit) {
  if (limit == 0) return !any(m, n);
  svuint32_t a = svdup_u32(0), b = a, c = a, e = a;
#define a0 a
#define a1 b
#define a2 c
#define a3 e
#define BODY(k, on) { svbool_t p = on; a##k = svmax_u32_m(p, a##k, svld1_u32(p, (const uint32_t *)AT(x, k))); }
  SVE_STEPS(BODY);
#undef BODY
#undef a0
#undef a1
#undef a2
#undef a3
  svbool_t t = svptrue_b32();
  return svmaxv_u32(t, svmax_u32_x(t, svmax_u32_x(t, a, b), svmax_u32_x(t, c, e))) < limit;
}

int FN(load_hand)(ARGS) {
#define BODY(k, on) { svbool_t p = on; svst1_u32(W(k), (uint32_t *)AT(d, k), svsel_u32(p, svld1_u32(p, (const uint32_t *)AT(s, k)), svdup_u32(fill))); }
  SVE_STEPS(BODY);
#undef BODY
  return 1;
}

int FN(store_hand)(ARGS) {
#define BODY(k, on) { svbool_t p = on; svst1_u32(p, (uint32_t *)AT(d, k), svld1_u32(p, (const uint32_t *)AT(s, k))); }
  SVE_STEPS(BODY);
#undef BODY
  return 1;
}

int FN(gather_hand)(ARGS) {
  if (!check(x, m, n, limit)) return 0;
#define BODY(k, on) { svbool_t p = on; svst1_u32(W(k), (uint32_t *)AT(d, k), svsel_u32(p, svld1_gather_u32index_u32(p, (const uint32_t *)s, svld1_u32(p, (const uint32_t *)AT(x, k))), svdup_u32(fill))); }
  SVE_STEPS(BODY);
#undef BODY
  return 1;
}

int FN(scatter_hand)(ARGS) {
  if (!check(x, m, n, limit)) return 0;
#define BODY(k, on) { svbool_t p = on; svst1_scatter_u32index_u32(p, (uint32_t *)d, svld1_u32(p, (const uint32_t *)AT(x, k)), svld1_u32(p, (const uint32_t *)AT(s, k))); }
  SVE_STEPS(BODY);
#undef BODY
  return 1;
}
#endif

#ifdef __AVX2__
#include <immintrin.h>
#ifndef __AVX512F__
// Mask bit `i` goes to the sign bit of lane `i`, for 32 lanes.
#define COUNTS(k) _mm256_setr_epi32(31 - (k), 30 - (k), 29 - (k), 28 - (k), 27 - (k), 26 - (k), 25 - (k), 24 - (k))
#define SIGNS(k) _mm256_sllv_epi32(all, COUNTS(k))
#define AVX2_BLOCKS(EIGHT) \
  int64_t i = 0; \
  for (; i + 32 <= n; i += 32) { int bits; __builtin_memcpy(&bits, m + i / 8, 4); __m256i all = _mm256_set1_epi32(bits); EIGHT(0) EIGHT(8) EIGHT(16) EIGHT(24) } \
  for (; i + 8 <= n; i += 8) { __m256i all = _mm256_set1_epi32(m[i / 8]); EIGHT(0) }

static inline int check(const uint8_t *x, const uint8_t *m, int64_t n, uint32_t limit) {
  if (limit == 0) return !any(m, n);
  __m256i t0 = _mm256_setzero_si256(), t8 = t0, t16 = t0, t24 = t0;
#define EIGHT(k) t##k = _mm256_max_epu32(t##k, _mm256_maskload_epi32((const int *)(x + 4 * (i + k)), SIGNS(k)));
  AVX2_BLOCKS(EIGHT)
#undef EIGHT
  uint32_t top[8], max = 0;
  _mm256_storeu_si256((__m256i *)top, _mm256_max_epu32(_mm256_max_epu32(t0, t8), _mm256_max_epu32(t16, t24)));
  for (int k = 0; k < 8; k++) if (top[k] > max) max = top[k];
  for (; i < n; i++) if (ON(i) && get(x + 4 * i) > max) max = get(x + 4 * i);
  return max < limit;
}

int FN(load_hand)(ARGS) {
  const __m256 f = _mm256_castsi256_ps(_mm256_set1_epi32((int)fill));
#define EIGHT(k) { __m256i on = SIGNS(k); _mm256_storeu_ps((float *)(d + 4 * (i + k)), _mm256_blendv_ps(f, _mm256_castsi256_ps(_mm256_maskload_epi32((const int *)(s + 4 * (i + k)), on)), _mm256_castsi256_ps(on))); }
  AVX2_BLOCKS(EIGHT)
#undef EIGHT
  for (; i < n; i++) put(d + 4 * i, ON(i) ? get(s + 4 * i) : fill);
  return 1;
}

int FN(store_hand)(ARGS) {
#define EIGHT(k) _mm256_maskstore_epi32((int *)(d + 4 * (i + k)), SIGNS(k), _mm256_loadu_si256((const __m256i *)(s + 4 * (i + k))));
  AVX2_BLOCKS(EIGHT)
#undef EIGHT
  for (; i < n; i++) if (ON(i)) put(d + 4 * i, get(s + 4 * i));
  return 1;
}

int FN(gather_hand)(ARGS) {
  if (!check(x, m, n, limit)) return 0;
  const __m256i f = _mm256_set1_epi32((int)fill);
#define EIGHT(k) _mm256_storeu_si256((__m256i *)(d + 4 * (i + k)), _mm256_mask_i32gather_epi32(f, (const int *)s, _mm256_loadu_si256((const __m256i *)(x + 4 * (i + k))), SIGNS(k), 4));
  AVX2_BLOCKS(EIGHT)
#undef EIGHT
  for (; i < n; i++) put(d + 4 * i, ON(i) ? get(s + 4ull * get(x + 4 * i)) : fill);
  return 1;
}
#else
// Sixteen lanes a step. `w` is on for lanes below `n`, and `p` for active ones.
#define WIDE_BLOCKS(BODY) \
  int64_t i = 0; \
  _Pragma("clang loop unroll_count(4)") \
  for (; i + 16 <= n; i += 16) { const __mmask16 w = 0xffff, p = (__mmask16)(m[i / 8] | m[i / 8 + 1] << 8); BODY } \
  if (i < n) { const __mmask16 w = (__mmask16)((1u << (n - i)) - 1), p = (__mmask16)(m[i / 8] | (n - i > 8 ? m[i / 8 + 1] << 8 : 0)); BODY }

static inline int check(const uint8_t *x, const uint8_t *m, int64_t n, uint32_t limit) {
  if (limit == 0) return !any(m, n);
  __m512i top = _mm512_setzero_si512();
  WIDE_BLOCKS({ (void)w; top = _mm512_mask_max_epu32(top, p, top, _mm512_maskz_loadu_epi32(p, x + 4 * i)); })
  return _mm512_reduce_max_epu32(top) < limit;
}

int FN(load_hand)(ARGS) {
  const __m512i f = _mm512_set1_epi32((int)fill);
  WIDE_BLOCKS({ _mm512_mask_storeu_epi32(d + 4 * i, w, _mm512_mask_loadu_epi32(f, p, s + 4 * i)); })
  return 1;
}

int FN(store_hand)(ARGS) {
  WIDE_BLOCKS({ _mm512_mask_storeu_epi32(d + 4 * i, p, _mm512_maskz_loadu_epi32(w, s + 4 * i)); })
  return 1;
}

int FN(gather_hand)(ARGS) {
  if (!check(x, m, n, limit)) return 0;
  const __m512i f = _mm512_set1_epi32((int)fill);
  WIDE_BLOCKS({ _mm512_mask_storeu_epi32(d + 4 * i, w, _mm512_mask_i32gather_epi32(f, p, _mm512_maskz_loadu_epi32(w, x + 4 * i), s, 4)); })
  return 1;
}

int FN(scatter_hand)(ARGS) {
  if (!check(x, m, n, limit)) return 0;
  WIDE_BLOCKS({ _mm512_mask_i32scatter_epi32(d, p, _mm512_maskz_loadu_epi32(w, x + 4 * i), _mm512_maskz_loadu_epi32(w, s + 4 * i), 4); })
  return 1;
}
#endif
#endif

#if defined(__ARM_NEON) || defined(__AVX2__)
// j0 to j3 are `on##k` where bits k to k + 3 of `bits` are on, else `off`.
#ifdef __ARM_NEON
#define PICK4(k, on0, on1, on2, on3, off) \
  uintptr_t j0, j1, j2, j3; \
  __asm__("msr nzcv, %4\n\tcsel %0, %5, %9, vs\n\tcsel %1, %6, %9, cs\n\tcsel %2, %7, %9, eq\n\tcsel %3, %8, %9, mi" \
          : "=&r"(j0), "=&r"(j1), "=&r"(j2), "=&r"(j3) \
          : "r"((uint64_t)((uint32_t)bits >> (k) << 28)), "r"((uintptr_t)(on0)), "r"((uintptr_t)(on1)), \
            "r"((uintptr_t)(on2)), "r"((uintptr_t)(on3)), "r"((uintptr_t)(off)) : "cc")
#else
#define PICK1(j, k, on, off) \
  uintptr_t j = (uintptr_t)(on); \
  __asm__("btl %2, %1\n\tcmovncq %3, %0" : "+r"(j) : "r"((uint32_t)bits), "i"(k), "r"((uintptr_t)(off)) : "cc")
#define PICK4(k, on0, on1, on2, on3, off) \
  PICK1(j0, k, on0, off); PICK1(j1, k + 1, on1, off); PICK1(j2, k + 2, on2, off); PICK1(j3, k + 3, on3, off)
#endif

// Sixteen lanes a step, then eight, then one at a time.
#define BLOCKS(FOUR) \
  int64_t i = 0; \
  for (; i + 16 <= n; i += 16) { uint16_t bits; __builtin_memcpy(&bits, m + i / 8, 2); FOUR(0) FOUR(4) FOUR(8) FOUR(12) } \
  if (i + 8 <= n) { uint16_t bits = m[i / 8]; FOUR(0) FOUR(4) i += 8; }

int FN(load_flags)(ARGS) {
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

int FN(store_flags)(ARGS) {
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

int FN(gather_flags)(ARGS) {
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

int FN(scatter_flags)(ARGS) {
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

#ifdef __ARM_NEON
int FN(load_hand_any)(ARGS) {
  const uint32x4_t p = POWERS, f = vdupq_n_u32(fill);
  int64_t i = 0;
#define FOUR(k) put4(d + 4 * (i + k), vbslq_u32(vtstq_u32(on, vshlq_n_u32(p, k)), get4(s + 4 * (i + k)), f));
  for (; i + 16 <= n; i += 16) { uint16_t bits; __builtin_memcpy(&bits, m + i / 8, 2); uint32x4_t on = vdupq_n_u32(bits); FOUR(0) FOUR(4) FOUR(8) FOUR(12) }
  if (i + 8 <= n) { uint32x4_t on = vdupq_n_u32(m[i / 8]); FOUR(0) FOUR(4) i += 8; }
#undef FOUR
  for (; i < n; i++) put(d + 4 * i, ON(i) ? get(s + 4 * i) : fill);
  return 1;
}

int FN(gather_hand_any)(ARGS) {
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
#endif
#else
// Whether every active index is below `limit`.
static inline int check(const uint8_t *x, const uint8_t *m, int64_t n, uint32_t limit) {
  if (limit == 0) return !any(m, n);
  uint32_t max = 0;
  for (int64_t i = 0; i < n; i++) { uint32_t at = ON(i) ? get(x + 4 * i) : 0; if (at > max) max = at; }
  return max < limit;
}
#endif

int FN(load_if)(ARGS) { for (int64_t i = 0; i < n; i++) put(d + 4 * i, ON(i) ? get(s + 4 * i) : fill); return 1; }
int FN(store_if)(ARGS) { for (int64_t i = 0; i < n; i++) if (ON(i)) put(d + 4 * i, get(s + 4 * i)); return 1; }
int FN(gather_if)(ARGS) {
  if (!check(x, m, n, limit)) return 0;
  for (int64_t i = 0; i < n; i++) put(d + 4 * i, ON(i) ? get(s + 4ull * get(x + 4 * i)) : fill);
  return 1;
}
int FN(scatter_if)(ARGS) {
  if (!check(x, m, n, limit)) return 0;
  for (int64_t i = 0; i < n; i++) if (ON(i)) put(d + 4ull * get(x + 4 * i), get(s + 4 * i));
  return 1;
}
