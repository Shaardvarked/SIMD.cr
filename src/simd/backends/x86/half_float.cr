# x86-64 IEEE 754 binary16 (FP16) and BFloat16 (BF16) SIMD kernels.
#
# AVX-512FP16, AVX-512F/BW/DQ/VL/BF16, AVX2+F16C+FMA, AVX2+FMA, AVX2, F16C-128 and SSE2 versions.

# :nodoc:
module SIMD::HalfFloatDetail
  # Module-level constant tables (no runtime heap allocation).
  # Layout for 8xUInt32 (32-byte AVX2) / 4xUInt32 (16-byte SSE2) blocks:
  #   offset 0:   0x7F80_0000_u32 (F32 exponent mask)
  #   offset 32:  0x8000_0000_u32 (F32 sign mask)
  #   offset 64:  0x0000_7FFF_u32 (BF16 RNE rounding bias base)
  #   offset 96:  0x0000_0001_u32 (BF16 LSB mask)
  #   offset 128: 0x0000_0040_u32 (BF16 quiet NaN bit after >> 16)
  private BF16_CONSTS_AVX2 = StaticArray[
    0x7F80_0000_u32, 0x7F80_0000_u32, 0x7F80_0000_u32, 0x7F80_0000_u32,
    0x7F80_0000_u32, 0x7F80_0000_u32, 0x7F80_0000_u32, 0x7F80_0000_u32,
    0x8000_0000_u32, 0x8000_0000_u32, 0x8000_0000_u32, 0x8000_0000_u32,
    0x8000_0000_u32, 0x8000_0000_u32, 0x8000_0000_u32, 0x8000_0000_u32,
    0x0000_7FFF_u32, 0x0000_7FFF_u32, 0x0000_7FFF_u32, 0x0000_7FFF_u32,
    0x0000_7FFF_u32, 0x0000_7FFF_u32, 0x0000_7FFF_u32, 0x0000_7FFF_u32,
    0x0000_0001_u32, 0x0000_0001_u32, 0x0000_0001_u32, 0x0000_0001_u32,
    0x0000_0001_u32, 0x0000_0001_u32, 0x0000_0001_u32, 0x0000_0001_u32,
    0x0000_0040_u32, 0x0000_0040_u32, 0x0000_0040_u32, 0x0000_0040_u32,
    0x0000_0040_u32, 0x0000_0040_u32, 0x0000_0040_u32, 0x0000_0040_u32,
  ]

  # Module-level constant table for Boldo-Melquiond Round-to-Odd (F64 -> F32 -> FP16).
  # Layout for 4xUInt64 (32-byte AVX2) / 2xUInt64 (16-byte F16C-128) blocks:
  #   offset 0:  0x0000_0000_1FFF_FFFF_u64 (low 29 dropped F64 mantissa bits)
  #   offset 32: 0x0000_0000_2000_0000_u64 (bit 29 = LSB of F32 significand)
  private FP16_RTO_CONSTS_AVX2 = StaticArray[
    0x0000_0000_1FFF_FFFF_u64, 0x0000_0000_1FFF_FFFF_u64,
    0x0000_0000_1FFF_FFFF_u64, 0x0000_0000_1FFF_FFFF_u64,
    0x0000_0000_2000_0000_u64, 0x0000_0000_2000_0000_u64,
    0x0000_0000_2000_0000_u64, 0x0000_0000_2000_0000_u64,
  ]

  # One binary16 to Float32 with F16C's `vcvtph2ps`, for the last elements of
  # the FP16 kernels in `avx2/` and `avx512/`, which run only where the CPU
  # has F16C: the value `SIMD::FP16.to_f32_scalar` gives (checked on all
  # 65,536 inputs) without its branches on the exponent.
  @[AlwaysInline]
  def self.fp16_to_f32_f16c_one(h : UInt16) : Float32
    f = 0.0_f32
    asm("vmovd ${1:k}, $0
         vcvtph2ps $0, $0"
            : "=&x"(f)
            : "r"(h.to_u32))
    f
  end

  # One Float32 to binary16 with `vcvtps2ph`, rounding to nearest even as the
  # vector kernels do (immediate 0, whatever MXCSR holds), as
  # `SIMD::FP16.from_f32_scalar` rounds.
  @[AlwaysInline]
  def self.fp16_from_f32_f16c_one(v : Float32) : UInt16
    bits = 0_u32
    tmp = 0.0_f32
    asm("vcvtps2ph $$0, $2, $1
         vmovd $1, ${0:k}"
            : "=r"(bits), "=&x"(tmp)
            : "x"(v))
    bits.to_u16!
  end

  # From these lengths the dot and squared-L2 kernels also run a loop over
  # four blocks a step into four accumulators, added into the kernel's own
  # before its loop finishes the rest; each kernel kept one, so each FMA or
  # add waited for the one before it. Against the old kernels on CI's Zen 3,
  # Zen 4, Zen 5, Granite Rapids and Coffee Lake runners the loop ran
  # 0.98-3.97x as fast from these floors: up to 2.4-4.0x for the FP16 dot
  # with F16C and FMA and 2.0-3.2x for `vdpbf16ps`, but 0.99-1.02x for
  # AVX-512's squared L2s on Zen 4. The AVX2 BF16 kernels without FMA and the
  # SSE2 BF16 dot keep one: four read 0.81-1.50x there (`docs/BENCHMARKS.md`).
  private HALF_WIDE_MIN         = 512
  private FP16_FMA_WIDE_MIN     =  64
  private BF16_L2_FMA_WIDE_MIN  = 128
  private BF16_L2_SSE2_WIDE_MIN = 256
end
