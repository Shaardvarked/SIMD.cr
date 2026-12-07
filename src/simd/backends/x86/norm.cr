# Track 4: x86-64 SIMD Normalization Kernels (`rmsnorm_f32/f64`, `layernorm_f32/f64`).
#
# Provides AVX-512F(+FMA), AVX2(+FMA), and SSE2 kernels for:
# - Float64-widened reductions (`sum_f32`, `sum_sq_f32`, `sum_centered_sq_f32`)
# - Float64 reductions (`sum_f64`, `sum_sq_f64`, `sum_centered_sq_f64`)
# - RMSNorm scale passes (`rmsnorm_scale_f32`, `rmsnorm_scale_w_f32`, `rmsnorm_scale_f64`, `rmsnorm_scale_w_f64`)
# - LayerNorm affine passes (`layernorm_affine_{nil,w,b,wb}_{f32,f64}`)
#
# All AVX-512 / AVX2 kernels emit `vzeroupper` and clobber full `zmm0..zmm15` / `ymm0..ymm15`
# plus `"cc", "memory"` and `"volatile"` for Win64/SysV ABI safety.

# :nodoc:
module SIMD::X86::Norm
end
