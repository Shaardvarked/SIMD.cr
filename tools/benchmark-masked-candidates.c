// The masked calls in C, with the promises SIMD.cr makes: check every active
// index before the first write, never touch an inactive `dst` element, and
// write in index order. The names say what may be read: `_any` versions read
// inactive `src` elements inside the slice, the others do not.
//
// The index check always reads all indices, which is allowed.
#include <stdint.h>
#define ARGS uint32_t *restrict d, const uint32_t *restrict s, uint32_t limit, const int32_t *restrict x, const uint8_t *restrict m, int64_t n, uint32_t fill
#define ON(i) ((m[(i) >> 3] >> ((i) & 7)) & 1)
#define EIGHT(DO) DO(0) DO(1) DO(2) DO(3) DO(4) DO(5) DO(6) DO(7)

// `on` or `off` by bit k of b, without a branch. Clang turns a plain ternary
// into one, even with `__builtin_unpredictable`, so this names the instruction.
#if defined(__aarch64__)
#define PICK(p, k, on, off) __asm__("tst %w3, %4\n\tcsel %0, %1, %2, ne" : "=r"(p) : "r"(on), "r"(off), "r"(b), "i"(1u << k) : "cc")
#elif defined(__x86_64__)
#define PICK(p, k, on, off) { p = off; __asm__("testb %2, %b1\n\tcmovne %3, %0" : "+r"(p) : "q"(b), "i"(1u << k), "r"(on) : "cc"); }
#endif

// Eight mask bits from lane `i`, without reading a byte that holds none of them.
static inline uint32_t bits(const uint8_t *m, int64_t i) {
  return ((uint32_t)(m[i >> 3] | m[(i + 7) >> 3] << 8) >> (i & 7)) & 255;
}

// Runs BLOCK for lanes 0 to n - 1, eight at a time. The last block overlaps.
#define BLOCKS(BLOCK) \
  for (int64_t i = 0; i + 8 <= n; i += 8) { uint32_t b = m[i >> 3]; BLOCK } \
  if (n & 7) { int64_t i = n - 8; uint32_t b = bits(m, i); BLOCK }

static inline uint32_t max_scalar(const int32_t *restrict x, const uint8_t *restrict m, int64_t n) {
  uint32_t max = 0;
  for (int64_t i = 0; i < n; i++) {
    uint32_t at = (uint32_t)x[i] & -(uint32_t)ON(i);
    max = at > max ? at : max;
  }
  return max;
}

static inline int any(const uint8_t *m, int64_t n) {
  uint32_t all = 0;
  for (int64_t i = 0; i < (n + 7) >> 3; i++) all |= m[i];
  return all != 0;
}

#define CHECK(MAX) { uint32_t max = MAX(x, m, n); if (max >= limit && (max > 0 || any(m, n))) return 0; }

int c_load_if(ARGS) { for (int64_t i = 0; i < n; i++) d[i] = ON(i) ? s[i] : fill; return 1; }
int c_store_if(ARGS) { for (int64_t i = 0; i < n; i++) if (ON(i)) d[i] = s[i]; return 1; }
int c_gather_if(ARGS) { CHECK(max_scalar) for (int64_t i = 0; i < n; i++) d[i] = ON(i) ? s[(uint32_t)x[i]] : fill; return 1; }
int c_scatter_if(ARGS) { CHECK(max_scalar) for (int64_t i = 0; i < n; i++) if (ON(i)) d[(uint32_t)x[i]] = s[i]; return 1; }

#ifdef __ARM_NEON
#include <arm_neon.h>
static const uint32_t LOW[4] = {1, 2, 4, 8}, HIGH[4] = {16, 32, 64, 128};
static inline uint32_t max_neon(const int32_t *restrict x, const uint8_t *restrict m, int64_t n) {
  if (n < 8) return max_scalar(x, m, n);
  const uint32x4_t lo = vld1q_u32(LOW), hi = vld1q_u32(HIGH);
  uint32x4_t a = vdupq_n_u32(0), c = a;
#define BLOCK { uint32x4_t v = vdupq_n_u32(b); \
    a = vmaxq_u32(a, vandq_u32(vtstq_u32(v, lo), vld1q_u32((const uint32_t *)x + i))); \
    c = vmaxq_u32(c, vandq_u32(vtstq_u32(v, hi), vld1q_u32((const uint32_t *)x + i + 4))); }
  BLOCKS(BLOCK)
#undef BLOCK
  return vmaxvq_u32(vmaxq_u32(a, c));
}

// A pointer to the element, or to a local if the lane is off.
int c_load_addr(ARGS) {
  if (n < 8) return c_load_if(d, s, limit, x, m, n, fill);
  volatile uint32_t kept = fill;
  const uint32_t aside = kept;
#define LANE(k) const uint32_t *p##k; PICK(p##k, k, s + i + k, &aside);
#define PUT(k) d[i + k] = *p##k;
#define BLOCK { EIGHT(LANE) EIGHT(PUT) }
  BLOCKS(BLOCK)
#undef LANE
#undef PUT
#undef BLOCK
  return 1;
}
int c_store_addr(ARGS) {
  if (n < 8) return c_store_if(d, s, limit, x, m, n, fill);
  uint32_t aside;
#define LANE(k) { uint32_t *p; PICK(p, k, d + i + k, &aside); *p = s[i + k]; }
#define BLOCK { EIGHT(LANE) }
  BLOCKS(BLOCK)
#undef LANE
#undef BLOCK
  return 1;
}
int c_gather_addr(ARGS) {
  if (n < 8) return c_gather_if(d, s, limit, x, m, n, fill);
  CHECK(max_neon)
  volatile uint32_t kept = fill;
  const uint32_t aside = kept;
#define LANE(k) const uint32_t *p##k; PICK(p##k, k, s + (uint32_t)x[i + k], &aside);
#define PUT(k) d[i + k] = *p##k;
#define BLOCK { EIGHT(LANE) EIGHT(PUT) }
  BLOCKS(BLOCK)
#undef LANE
#undef PUT
#undef BLOCK
  return 1;
}
int c_scatter_addr(ARGS) {
  if (n < 8) return c_scatter_if(d, s, limit, x, m, n, fill);
  CHECK(max_neon)
  uint32_t aside;
#define LANE(k) { uint32_t *p; PICK(p, k, d + (uint32_t)x[i + k], &aside); *p = s[i + k]; }
#define BLOCK { EIGHT(LANE) }
  BLOCKS(BLOCK)
#undef LANE
#undef BLOCK
  return 1;
}

int c_load_hand_any(ARGS) {
  if (n < 8) return c_load_if(d, s, limit, x, m, n, fill);
  const uint32x4_t lo = vld1q_u32(LOW), hi = vld1q_u32(HIGH), f = vdupq_n_u32(fill);
#define BLOCK { uint32x4_t v = vdupq_n_u32(b); \
    vst1q_u32(d + i, vbslq_u32(vtstq_u32(v, lo), vld1q_u32(s + i), f)); \
    vst1q_u32(d + i + 4, vbslq_u32(vtstq_u32(v, hi), vld1q_u32(s + i + 4), f)); }
  BLOCKS(BLOCK)
#undef BLOCK
  return 1;
}
int c_gather_hand_any(ARGS) {
  if (n < 8) return c_gather_if(d, s, limit, x, m, n, fill);
  CHECK(max_neon)
  if (limit == 0) { for (int64_t i = 0; i < n; i++) d[i] = fill; return 1; }
  const uint32x4_t lo = vld1q_u32(LOW), hi = vld1q_u32(HIGH), f = vdupq_n_u32(fill);
#define HALF(at, on) { \
    uint64x2_t a = vreinterpretq_u64_u32(vandq_u32(on, vld1q_u32((const uint32_t *)x + at))); \
    uint64_t p = vgetq_lane_u64(a, 0), q = vgetq_lane_u64(a, 1); \
    uint32x4_t v = vdupq_n_u32(0); \
    v = vld1q_lane_u32(s + (uint32_t)p, v, 0); v = vld1q_lane_u32(s + (p >> 32), v, 1); \
    v = vld1q_lane_u32(s + (uint32_t)q, v, 2); v = vld1q_lane_u32(s + (q >> 32), v, 3); \
    vst1q_u32(d + at, vbslq_u32(on, v, f)); }
#define BLOCK { uint32x4_t v = vdupq_n_u32(b), one = vtstq_u32(v, lo), two = vtstq_u32(v, hi); HALF(i, one) HALF(i + 4, two) }
  BLOCKS(BLOCK)
#undef BLOCK
#undef HALF
  return 1;
}
#endif
