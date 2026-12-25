#include <stdint.h>
// The contract of SIMD.scatter: check every index, then write in index order.
// 0 if one is bad. With HAND the copy is unrolled, eight elements a step.
int NAME(uint32_t *restrict dst, const uint32_t *restrict src, uint32_t limit, const int32_t *restrict idx, int64_t n) {
  uint32_t max = 0;
  for (int64_t i = 0; i < n; i++) max = (uint32_t)idx[i] > max ? (uint32_t)idx[i] : max;
  if (n > 0 && max >= limit) return 0;
  int64_t i = 0;
#ifdef HAND
  for (; i + 8 <= n; i += 8) {
#define PUT(k) dst[(uint32_t)idx[i + k]] = src[i + k];
    PUT(0) PUT(1) PUT(2) PUT(3) PUT(4) PUT(5) PUT(6) PUT(7)
  }
#endif
  for (; i < n; i++) dst[(uint32_t)idx[i]] = src[i];
  return 1;
}
