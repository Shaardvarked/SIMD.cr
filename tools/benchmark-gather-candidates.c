#include <stdint.h>
// The contract of SIMD.gather: check every index, then copy. 0 if one is bad.
int NAME(uint32_t *restrict dst, const uint32_t *restrict src, uint32_t limit, const int32_t *restrict idx, int64_t n) {
  uint32_t max = 0;
  for (int64_t i = 0; i < n; i++) max = (uint32_t)idx[i] > max ? (uint32_t)idx[i] : max;
  if (n > 0 && max >= limit) return 0;
  for (int64_t i = 0; i < n; i++) dst[i] = src[(uint32_t)idx[i]];
  return 1;
}
