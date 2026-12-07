# Track 4: x86-64 SIMD Linear Algebra Kernels (`axpy_f32/f64`, `gemv_f32/f64`, `gemm_f32/f64`).
#
# Provides AVX-512F+FMA, AVX2+FMA, AVX2, and SSE2 kernels for:
# - AXPY: `y[i] = alpha * x[i] + y[i]`
# - GEMV: 4-row-at-a-time micro-kernels (reusing loaded `x` vectors across 4 rows of `A`)
#         and 1-row dot micro-kernels for tail rows
# - GEMM: register-tiled `4xNR` micro-kernels (`4x32` f32 / `4x16` f64 on AVX-512,
#         `4x16` f32 / `4x8` f64 on AVX2, `4x4` f32 / `4x4` f64 on SSE2) plus `1xW` edge kernels
#
# All AVX-512 / AVX2 kernels emit `vzeroupper` and clobber full `zmm0..zmm15` / `ymm0..ymm15`
# plus `"cc", "memory"` and `"volatile"` for Win64/SysV ABI safety.

# :nodoc:
module SIMD::X86::LinAlg
end
