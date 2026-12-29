# x86-64 SIMD normalization kernels (`rmsnorm_f32/f64`, `layernorm_f32/f64`).
#
# AVX-512(+FMA), AVX2(+FMA) and SSE2 kernels
# - Float64-widened reductions (`sum_f32`, `sum_sq_f32`, `sum_centered_sq_f32`)
# - Float64 reductions (`sum_f64`, `sum_sq_f64`, `sum_centered_sq_f64`)
# - RMSNorm scale passes (`rmsnorm_scale_f32`, `rmsnorm_scale_w_f32`, `rmsnorm_scale_f64`, `rmsnorm_scale_w_f64`)
# - LayerNorm affine passes (`layernorm_affine_{,w_,b_,wb_}{f32,f64}`)
#
# All AVX-512 / AVX2 kernels emit `vzeroupper` and clobber full `zmm0..zmm15` / `ymm0..ymm15`
# plus `"cc", "memory"` and `"volatile"` for Win64/SysV ABI safety.

# :nodoc:
module SIMD::X86::Normalization
  # From these lengths each reduction also runs a loop over four vectors a
  # step (Float32, widened to Float64) or eight (Float64) into as many
  # accumulators, added into its own before its one-vector loop finishes the
  # rest; each kept one, so each add or FMA waited for the one before it.
  # Against the old kernels on CI's Zen 3, Zen 4, Zen 5 and Granite Rapids
  # runners the kernels alone read 0.98-7.06x from these floors, and from
  # 1,024 elements at least 1.23x, except the Float32 centered sums of squares
  # without FMA on Granite Rapids (1.01-1.06x). The AVX2 Float32 sums of
  # squares without FMA start at 128: at 64 the plain one read 0.98-0.99x
  # on Zen 3 and the centered one 0.97-0.98x on Zen 4 (`docs/history/BENCHMARKS.md`).
  private NORM_AVX512_WIDE_MIN           = 128
  private NORM_AVX2_WIDE_MIN             =  64
  private NORM_AVX2_F32_MUL_ADD_WIDE_MIN = 128
  private NORM_SSE2_WIDE_MIN             =  64
end
