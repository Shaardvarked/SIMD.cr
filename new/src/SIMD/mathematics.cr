# `SIMD::Mathematics`: vectorized transcendentals, GELU and softmax for Float32 and Float64.
#
# Float32 accuracy targets under the default floating-point environment.
# The specs compare sampled inputs against Float64 `::Math` references rounded
# to Float32. For `tanh` and `sigmoid` they allow 3 ULP on non-FMA x86 SIMD paths
# and 2 ULP elsewhere. Each function also has an `_f64` form.
# - `SIMD::Mathematics.exp_f32`     (<= 1 ULP on FMA/NEON, <= 3 ULP on non-FMA)
# - `SIMD::Mathematics.log_f32`     (<= 1 ULP on FMA/NEON, <= 3 ULP on non-FMA)
# - `SIMD::Mathematics.sin_f32`     (<= 2 ULP, 4-part Cody-Waite up to |x| <= 16384.0)
# - `SIMD::Mathematics.cos_f32`     (<= 2 ULP, 4-part Cody-Waite up to |x| <= 16384.0)
# - `SIMD::Mathematics.sincos_f32`  (<= 2 ULP, fused sin/cos with disjoint output check)
# - `SIMD::Mathematics.tanh_f32`    (<= 2 ULP, uniform copysign preserving -0.0)
# - `SIMD::Mathematics.sigmoid_f32` (<= 2 ULP, overflow-safe across [-110, +110], +/-Inf, NaN)
#
# - All stdlib math calls are qualified as `::Math.*` (not `LibM.*f` or unqualified `Math.*`).
# - Cody-Waite pi/2 reduction on |x| uses four parts for Float32 and three for Float64.
#   The kernels XOR x_sign into sin and use copysign on tanh.
# - No read or write past the logical slice length.
# - @[TargetFeature] per tier, full Win64 xmm6-xmm15/ymm6-ymm15/zmm6-zmm15 clobbers,
#   vzeroupper on every exit path, AAPCS64 v0-v7/v16-v31 only, earlyclobber "=&r".
# - Constants need no runtime heap allocation (`LUT_* = StaticArray[...]`, `# :nodoc:` in
#   `SIMD::Mathematics::Detail`).
# - Unary operations allow exact in-place use and reject partial overlap.
#   All validation precedes writes and empty returns. Empty inputs skip dispatch and tracing.

require "./core"
require "./normalization"

{% if flag?(:x86_64) %}
  require "./backends/x86/mathematics"
  require "./backends/x86/SSE2/mathematics"
  require "./backends/x86/AVX2/mathematics"
  require "./backends/x86/AVX-512/mathematics"
{% elsif flag?(:aarch64) %}
  require "./backends/ARM/NEON/mathematics"
  require "./backends/ARM/SVE/mathematics"
{% end %}

# :nodoc:
module SIMD::Mathematics::Detail
  # ---------------------------------------------------------------------------
  # Constant tables (no allocation)
  # ---------------------------------------------------------------------------

  # Shared constants for exp_f32, sigmoid_f32, and tanh_f32 (byte offset = index * 4).
  # :nodoc:
  LUT_EXP = StaticArray[
    0x3fb8aa3b_u32, # [0]  off 0:   INV_LN2       = 1.4426950216293335_f32
    0x3f317200_u32, # [1]  off 4:   LN2_HI        = 0.693145751953125_f32
    0x35bfbe8e_u32, # [2]  off 8:   LN2_LO        = 1.428606765330187e-06_f32
    0x39500d01_u32, # [3]  off 12:  EXP_C7        = 1/5040
    0x3ab60b61_u32, # [4]  off 16:  EXP_C6        = 1/720
    0x3c088889_u32, # [5]  off 20:  EXP_C5        = 1/120
    0x3d2aaaab_u32, # [6]  off 24:  EXP_C4        = 1/24
    0x3e2aaaab_u32, # [7]  off 28:  EXP_C3        = 1/6
    0x3f000000_u32, # [8]  off 32:  EXP_C2 / 0.5  = 0.5_f32
    0x3f800000_u32, # [9]  off 36:  ONE           = 1.0_f32
    0xc2d00000_u32, # [10] off 40:  CLAMP_LO      = -104.0_f32
    0x42b20000_u32, # [11] off 44:  CLAMP_HI      = +89.0_f32
    0x42b17218_u32, # [12] off 48:  EXP_OVERFLOW  = 88.722839_f32 (>= -> +Inf)
    0xc2cff1b5_u32, # [13] off 52:  EXP_UNDERFLOW = -103.97208_f32 (<= -> +0.0)
    0x7f800000_u32, # [14] off 56:  POS_INF       = +Inf
    0x0000007f_u32, # [15] off 60:  BIAS_127      = 127_i32
    0x7fffffff_u32, # [16] off 64:  ABS_MASK
    0x80000000_u32, # [17] off 68:  SIGN_MASK
    0x00000000_u32, # [18] off 72:  ZERO          = +0.0_f32
    0xc0000000_u32, # [19] off 76:  NEG_TWO       = -2.0_f32
    0x41102cb4_u32, # [20] off 80:  TANH_SAT      = 9.010914_f32
    0xbeaaaaab_u32, # [21] off 84:  TANH_C1
    0x3e088889_u32, # [22] off 88:  TANH_C2
    0xbd5d0dd1_u32, # [23] off 92:  TANH_C3
    0x3cb327a4_u32, # [24] off 96:  TANH_C4
    0xbc11371b_u32, # [25] off 100: TANH_C5
    0x3b6b69e8_u32, # [26] off 104: TANH_C6
    0xbabed1b2_u32, # [27] off 108: TANH_C7
    0xbfcc422a_u32, # [28] off 112: GELU_NEG_2_SQRT_2_OVER_PI = -2 * sqrt(2 / pi)
    0x3d372713_u32, # [29] off 116: GELU_C                    = 0.044715_f32
    0x41400000_u32, # [30] off 120: GELU_HI                   = 12.0_f32
    0xc1400000_u32, # [31] off 124: GELU_LO                   = -12.0_f32
  ]

  # Constants for log_f32 (byte offset = index * 4).
  # :nodoc:
  LUT_LOG = StaticArray[
    0x00800000_u32, # [0]  off 0:  MIN_NORMAL  = 2^-126
    0x4b000000_u32, # [1]  off 4:  TWO_POW_23  = 2^23
    0xffffffe9_u32, # [2]  off 8:  NEG_23      = -23_i32
    0x3f3504f3_u32, # [3]  off 12: SQRT_HALF   = sqrt(0.5)
    0x007fffff_u32, # [4]  off 16: MANT_MASK
    0x3f800000_u32, # [5]  off 20: ONE         = 1.0_f32
    0xbf000000_u32, # [6]  off 24: NEG_HALF    = -0.5_f32
    0x3d9021bb_u32, # [7]  off 28: LOG_P0 (f^8)
    0xbdebd1b8_u32, # [8]  off 32: LOG_P1 (f^7)
    0x3def251a_u32, # [9]  off 36: LOG_P2 (f^6)
    0xbdfe5d4f_u32, # [10] off 40: LOG_P3 (f^5)
    0x3e11e9bf_u32, # [11] off 44: LOG_P4 (f^4)
    0xbe2aae50_u32, # [12] off 48: LOG_P5 (f^3)
    0x3e4cceac_u32, # [13] off 52: LOG_P6 (f^2)
    0xbe7ffffc_u32, # [14] off 56: LOG_P7 (f^1)
    0x3eaaaaaa_u32, # [15] off 60: LOG_P8 (f^0)
    0x3f318000_u32, # [16] off 64: LOG_LN2_HI  = 0.693359375_f32
    0xb95e8083_u32, # [17] off 68: LOG_LN2_LO  = -2.12194440e-4_f32
    0xff800000_u32, # [18] off 72: NEG_INF     = -Inf
    0x7f800000_u32, # [19] off 76: POS_INF     = +Inf
    0x7fc00000_u32, # [20] off 80: QNAN        = qNaN
    0x00000000_u32, # [21] off 84: ZERO        = +0.0_f32
  ]

  # Constants for sin_f32, cos_f32, sincos_f32 (4-part Cody-Waite).
  # :nodoc:
  LUT_TRIG = StaticArray[
    0x7fffffff_u32, # [0]  off 0:  ABS_MASK
    0x80000000_u32, # [1]  off 4:  SIGN_MASK
    0x46800000_u32, # [2]  off 8:  TRIG_MAX    = 16384.0_f32
    0x3f22f983_u32, # [3]  off 12: INV_PIO2    = 2/pi
    0x3fc90000_u32, # [4]  off 16: PIO2_1
    0x39fd8000_u32, # [5]  off 20: PIO2_2
    0x34a88000_u32, # [6]  off 24: PIO2_3
    0x2e85a309_u32, # [7]  off 28: PIO2_4
    0xbe2aaaab_u32, # [8]  off 32: SIN_C1      = -1/6
    0x3c088889_u32, # [9]  off 36: SIN_C2      = 1/120
    0xb9500d01_u32, # [10] off 40: SIN_C3      = -1/5040
    0x3638ef1d_u32, # [11] off 44: SIN_C4      = 1/362880
    0x3d2aaaab_u32, # [12] off 48: COS_C1      = 1/24
    0xbab60b61_u32, # [13] off 52: COS_C2      = -1/720
    0x37d00d01_u32, # [14] off 56: COS_C3      = 1/40320
    0xb493f27e_u32, # [15] off 60: COS_C4      = -1/3628800
    0xbf000000_u32, # [16] off 64: NEG_HALF    = -0.5_f32
    0x3f800000_u32, # [17] off 68: ONE         = 1.0_f32
    0x00000001_u32, # [18] off 72: INT_1       = 1_i32
    0x00000002_u32, # [19] off 76: INT_2       = 2_i32
  ]
  # Shared Float64 constants for exp_f64, sigmoid_f64, and tanh_f64 (byte offset = index * 8).
  # :nodoc:
  LUT_EXP_F64 = StaticArray[
    0x3ff71547652b82fe_u64, # [0]  off 0:   INV_LN2            = 1 / ln(2)
    0x3fe62e42fefa3000_u64, # [1]  off 8:   LN2_HI             (41 mantissa bits)
    0x3d53de6af278ece6_u64, # [2]  off 16:  LN2_LO
    0x4338000000000000_u64, # [3]  off 24:  SHIFTER            = 1.5 * 2^52
    0x4337fffffffff802_u64, # [4]  off 32:  SHIFTER_MINUS_2046 = SHIFTER_bits - 2046
    0x3de6124613a86d09_u64, # [5]  off 40:  EXP_C13            = 1/13!
    0x3e21eed8eff8d898_u64, # [6]  off 48:  EXP_C12            = 1/12!
    0x3e5ae64567f544e4_u64, # [7]  off 56:  EXP_C11            = 1/11!
    0x3e927e4fb7789f5c_u64, # [8]  off 64:  EXP_C10            = 1/10!
    0x3ec71de3a556c734_u64, # [9]  off 72:  EXP_C9             = 1/9!
    0x3efa01a01a01a01a_u64, # [10] off 80:  EXP_C8             = 1/8!
    0x3f2a01a01a01a01a_u64, # [11] off 88:  EXP_C7             = 1/7!
    0x3f56c16c16c16c17_u64, # [12] off 96:  EXP_C6             = 1/6!
    0x3f81111111111111_u64, # [13] off 104: EXP_C5             = 1/5!
    0x3fa5555555555555_u64, # [14] off 112: EXP_C4             = 1/4!
    0x3fc5555555555555_u64, # [15] off 120: EXP_C3             = 1/3!
    0x3fe0000000000000_u64, # [16] off 128: EXP_C2 / HALF      = 0.5
    0x3ff0000000000000_u64, # [17] off 136: ONE                = 1.0
    0xc087500000000000_u64, # [18] off 144: CLAMP_LO           = -746.0
    0x4086300000000000_u64, # [19] off 152: CLAMP_HI           = +710.0
    0x40862e42fefa39f0_u64, # [20] off 160: EXP_OVERFLOW       = 709.7827128933841 (>= -> +Inf)
    0xc0874910d52d3052_u64, # [21] off 168: EXP_UNDERFLOW      = -745.1332191019412 (<= -> +0.0)
    0x7ff0000000000000_u64, # [22] off 176: POS_INF            = +Inf
    0x7fffffffffffffff_u64, # [23] off 184: ABS_MASK
    0x8000000000000000_u64, # [24] off 192: SIGN_MASK
    0xc000000000000000_u64, # [25] off 200: NEG_TWO            = -2.0
    0x4034000000000000_u64, # [26] off 208: TANH_SAT           = 20.0
    0xbff0000000000000_u64, # [27] off 216: TANH_P3            = -1.0
    0xc082900000000000_u64, # [28] off 224: TANH_P2            = -594.0
    0xc0e5fea000000000_u64, # [29] off 232: TANH_P1            = -45045.0
    0xc1249eb600000000_u64, # [30] off 240: TANH_P0            = -675675.0
    0x4083b00000000000_u64, # [31] off 248: TANH_Q3            = 630.0
    0x40e960e000000000_u64, # [32] off 256: TANH_Q2            = 51975.0
    0x412cde3200000000_u64, # [33] off 264: TANH_Q1            = 945945.0
    0x413eee1100000000_u64, # [34] off 272: TANH_Q0            = 2027025.0
    0xbff9884533d43651_u64, # [35] off 280: GELU_NEG_2_SQRT_2_OVER_PI = -2 * sqrt(2 / pi)
    0x3fa6e4e26d4801f7_u64, # [36] off 288: GELU_C             = 0.044715_f64
    0x4034000000000000_u64, # [37] off 296: GELU_HI            = 20.0_f64
    0xc034000000000000_u64, # [38] off 304: GELU_LO            = -20.0_f64
  ]

  # Float64 constants for log_f64 (byte offset = index * 8).
  # :nodoc:
  LUT_LOG_F64 = StaticArray[
    0x0010000000000000_u64, # [0]  off 0:   MIN_NORMAL           = 2^-1022
    0x4350000000000000_u64, # [1]  off 8:   TWO_POW_54           = 2^54
    0x404b000000000000_u64, # [2]  off 16:  FIFTY_FOUR           = 54.0
    0x00095f619980c433_u64, # [3]  off 24:  LOG_OFFSET           = 0x3ff0000000000000 - SQRT_HALF_BITS
    0x3fe6a09e667f3bcd_u64, # [4]  off 32:  SQRT_HALF_BITS       = sqrt(0.5)
    0x000fffffffffffff_u64, # [5]  off 40:  MANT_MASK
    0x4330000000000000_u64, # [6]  off 48:  TWO_POW_52_BITS      = 2^52
    0x43300000000003ff_u64, # [7]  off 56:  TWO_POW_52_PLUS_1023
    0x3ff0000000000000_u64, # [8]  off 64:  ONE                  = 1.0
    0x4000000000000000_u64, # [9]  off 72:  TWO                  = 2.0
    0x3fe0000000000000_u64, # [10] off 80:  HALF                 = 0.5
    0x3fbaf286bca1af28_u64, # [11] off 88:  LOG_L9               = 2/19
    0x3fbe1e1e1e1e1e1e_u64, # [12] off 96:  LOG_L8               = 2/17
    0x3fc1111111111111_u64, # [13] off 104: LOG_L7               = 2/15
    0x3fc3b13b13b13b14_u64, # [14] off 112: LOG_L6               = 2/13
    0x3fc745d1745d1746_u64, # [15] off 120: LOG_L5               = 2/11
    0x3fcc71c71c71c71c_u64, # [16] off 128: LOG_L4               = 2/9
    0x3fd2492492492492_u64, # [17] off 136: LOG_L3               = 2/7
    0x3fd999999999999a_u64, # [18] off 144: LOG_L2               = 2/5
    0x3fe5555555555555_u64, # [19] off 152: LOG_L1               = 2/3
    0x3fe62e42fefa3000_u64, # [20] off 160: LN2_HI
    0x3d53de6af278ece6_u64, # [21] off 168: LN2_LO
    0xfff0000000000000_u64, # [22] off 176: NEG_INF              = -Inf
    0x7ff0000000000000_u64, # [23] off 184: POS_INF              = +Inf
    0x7ff8000000000000_u64, # [24] off 192: QNAN                 = qNaN
  ]

  # Float64 constants for sin_f64, cos_f64, sincos_f64 (3-part Cody-Waite, byte offset = index * 8).
  # :nodoc:
  LUT_TRIG_F64 = StaticArray[
    0x7fffffffffffffff_u64, # [0]  off 0:   ABS_MASK
    0x8000000000000000_u64, # [1]  off 8:   SIGN_MASK
    0x40d0000000000000_u64, # [2]  off 16:  TRIG_MAX = 16384.0
    0x3fe45f306dc9c883_u64, # [3]  off 24:  INV_PIO2 = 2 / pi
    0x4338000000000000_u64, # [4]  off 32:  SHIFTER  = 1.5 * 2^52
    0x3ff921fb54440000_u64, # [5]  off 40:  PIO2_1   (35 significant bits)
    0x3d868c234c4c0000_u64, # [6]  off 48:  PIO2_2   (35 significant bits)
    0x3b298a2e03707345_u64, # [7]  off 56:  PIO2_3   (53 significant bits)
    0xbfc5555555555555_u64, # [8]  off 64:  SIN_C1   = -1/3!
    0x3f81111111111111_u64, # [9]  off 72:  SIN_C2   = 1/5!
    0xbf2a01a01a01a01a_u64, # [10] off 80:  SIN_C3   = -1/7!
    0x3ec71de3a556c734_u64, # [11] off 88:  SIN_C4   = 1/9!
    0xbe5ae64567f544e4_u64, # [12] off 96:  SIN_C5   = -1/11!
    0x3de6124613a86d09_u64, # [13] off 104: SIN_C6   = 1/13!
    0xbd6ae7f3e733b81f_u64, # [14] off 112: SIN_C7   = -1/15!
    0x3ce952c77030ad4a_u64, # [15] off 120: SIN_C8   = 1/17!
    0x3fa5555555555555_u64, # [16] off 128: COS_C1   = 1/4!
    0xbf56c16c16c16c17_u64, # [17] off 136: COS_C2   = -1/6!
    0x3efa01a01a01a01a_u64, # [18] off 144: COS_C3   = 1/8!
    0xbe927e4fb7789f5c_u64, # [19] off 152: COS_C4   = -1/10!
    0x3e21eed8eff8d898_u64, # [20] off 160: COS_C5   = 1/12!
    0xbda93974a8c07c9d_u64, # [21] off 168: COS_C6   = -1/14!
    0x3d2ae7f3e733b81f_u64, # [22] off 176: COS_C7   = 1/16!
    0xbca6827863b97d97_u64, # [23] off 184: COS_C8   = -1/18!
    0xbfe0000000000000_u64, # [24] off 192: NEG_HALF = -0.5
    0x3ff0000000000000_u64, # [25] off 200: ONE      = 1.0
    0x0000000000000001_u64, # [26] off 208: INT_1    = 1_i64
    0x0000000000000002_u64, # [27] off 216: INT_2    = 2_i64
  ]
end

module SIMD::Mathematics
  # ---------------------------------------------------------------------------
  # Validation helpers: every check runs before any write
  # ---------------------------------------------------------------------------

  private def self.validate_unary!(dst : Slice(Float32), src : Slice(Float32), backend : SIMD::Backend) : Nil
    SIMD::CPU.validate!(backend)
    raise ArgumentError.new("slice length must be non-negative") if dst.size < 0 || src.size < 0
    raise ArgumentError.new("length mismatch") if dst.size != src.size
    SIMD::Validation.validate_writable!(dst)
    if dst.to_unsafe != src.to_unsafe && SIMD::Validation.regions_overlap?(dst, src)
      raise ArgumentError.new("overlapping destination and source are not supported")
    end
  end

  private def self.validate_sincos!(sin_dst : Slice(Float32), cos_dst : Slice(Float32), src : Slice(Float32), backend : SIMD::Backend) : Nil
    SIMD::CPU.validate!(backend)
    raise ArgumentError.new("slice length must be non-negative") if sin_dst.size < 0 || cos_dst.size < 0 || src.size < 0
    raise ArgumentError.new("length mismatch") if sin_dst.size != src.size || cos_dst.size != src.size
    SIMD::Validation.validate_writable!(sin_dst)
    SIMD::Validation.validate_writable!(cos_dst)
    if SIMD::Validation.regions_overlap?(sin_dst, cos_dst)
      raise ArgumentError.new("overlapping sin and cos destinations are not supported")
    end
    if sin_dst.to_unsafe != src.to_unsafe && SIMD::Validation.regions_overlap?(sin_dst, src)
      raise ArgumentError.new("overlapping destination and source are not supported")
    end
    if cos_dst.to_unsafe != src.to_unsafe && SIMD::Validation.regions_overlap?(cos_dst, src)
      raise ArgumentError.new("overlapping destination and source are not supported")
    end
  end

  # ---------------------------------------------------------------------------
  # Scalar oracles (::Math.* only)
  # ---------------------------------------------------------------------------

  private def self.exp_f32_scalar(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Nil
    i = 0
    while i < len
      dst[i] = ::Math.exp(src[i])
      i += 1
    end
  end

  private def self.log_f32_scalar(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Nil
    i = 0
    while i < len
      dst[i] = ::Math.log(src[i])
      i += 1
    end
  end

  private def self.sin_f32_scalar(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Nil
    i = 0
    while i < len
      dst[i] = ::Math.sin(src[i])
      i += 1
    end
  end

  private def self.cos_f32_scalar(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Nil
    i = 0
    while i < len
      dst[i] = ::Math.cos(src[i])
      i += 1
    end
  end

  # LLVM folds an adjacent `sin(x)` / `cos(x)` pair on the same argument into a
  # single libm `sincos` call under `--release` (`__sincosf_stret` /
  # `__sincos_stret` on macOS, `sincosf` / `sincos` on glibc). That combined
  # routine is not bit-identical to separate `sin` / `cos`: for `x = 1e10_f32`,
  # `__sincosf_stret` returns cos `0x3f5f84c5` while `cosf` returns `0x3f5f84c4`.
  # The fused `sincos_*` scalar paths would then drift 1 ULP from `sin_*` /
  # `cos_*`, whose scalar paths call `::Math.sin` / `::Math.cos` alone and are
  # never folded. Routing each libm call through these `@[NoInline]` wrappers
  # keeps the pair opaque to the folder, so `sincos_*` stays bit-for-bit equal to
  # `sin_*` / `cos_*` at every optimization level and on every platform, without
  # writing any process-global floating-point state.
  @[NoInline]
  private def self.libm_sin_f32(x : Float32) : Float32
    ::Math.sin(x)
  end

  @[NoInline]
  private def self.libm_cos_f32(x : Float32) : Float32
    ::Math.cos(x)
  end

  @[NoInline]
  private def self.libm_sin_f64(x : Float64) : Float64
    ::Math.sin(x)
  end

  @[NoInline]
  private def self.libm_cos_f64(x : Float64) : Float64
    ::Math.cos(x)
  end

  private def self.sincos_f32_scalar(sin_dst : Pointer(Float32), cos_dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Nil
    i = 0
    while i < len
      x = src[i]
      s = libm_sin_f32(x)
      c = libm_cos_f32(x)
      sin_dst[i] = s
      cos_dst[i] = c
      i += 1
    end
  end

  private def self.tanh_f32_scalar(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Nil
    i = 0
    while i < len
      dst[i] = ::Math.tanh(src[i])
      i += 1
    end
  end

  private def self.sigmoid_f32_scalar(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Nil
    i = 0
    while i < len
      x = src[i]
      dst[i] = if x.nan?
                 (x.unsafe_as(UInt32) | 0x0040_0000_u32).unsafe_as(Float32)
               elsif x >= 0.0_f32
                 1.0_f32 / (1.0_f32 + ::Math.exp(-x))
               else
                 e = ::Math.exp(x)
                 e / (1.0_f32 + e)
               end
      i += 1
    end
  end

  private def self.gelu_f32_scalar(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Nil
    i = 0
    while i < len
      x = src[i]
      dst[i] = if x.nan?
                 x + x
               elsif x >= 12.0_f32
                 x
               elsif x <= -12.0_f32
                 0.0_f32
               else
                 ax = x.abs
                 neg2u = -1.5957691216_f32 * (ax + 0.044715_f32 * ax * ax * ax)
                 e = ::Math.exp(neg2u)
                 num = x >= 0.0_f32 ? x : (x * e)
                 num / (1.0_f32 + e)
               end
      i += 1
    end
  end

  # ---------------------------------------------------------------------------
  # Trig chunk driver (handles |x| > 16384 or non-finite lanes via ::Math.*)
  # ---------------------------------------------------------------------------

  private def self.run_trig_loop(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, width : Int32, is_cos : Bool, &chunk : Int32, Int32 -> Int32) : Int32
    vec_limit = len & ~(width - 1)
    i = 0
    while i < vec_limit
      reached = yield i, vec_limit
      break if reached >= vec_limit
      j = reached
      stop = reached + width
      while j < stop
        dst[j] = is_cos ? ::Math.cos(src[j]) : ::Math.sin(src[j])
        j += 1
      end
      i = stop
    end
    vec_limit
  end

  private def self.run_sincos_loop(sin_dst : Pointer(Float32), cos_dst : Pointer(Float32), src : Pointer(Float32), len : Int32, width : Int32, &chunk : Int32, Int32 -> Int32) : Int32
    vec_limit = len & ~(width - 1)
    i = 0
    while i < vec_limit
      reached = yield i, vec_limit
      break if reached >= vec_limit
      j = reached
      stop = reached + width
      while j < stop
        x = src[j]
        s = libm_sin_f32(x)
        c = libm_cos_f32(x)
        sin_dst[j] = s
        cos_dst[j] = c
        j += 1
      end
      i = stop
    end
    vec_limit
  end

  # ---------------------------------------------------------------------------
  # Public API and multi-tier dispatch
  # ---------------------------------------------------------------------------

  # :nodoc:
  macro define_unary_public(name)
    # Vectorized Float32 `{{name.id}}` (`dst[i] = {{name.id}}(src[i])`).
    def self.{{name.id}}_f32(dst : Slice(Float32), src : Slice(Float32), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
      validate_unary!(dst, src, backend)
      return if dst.empty?
      d = dst.to_unsafe
      s = src.to_unsafe
      len = dst.size
      done = SIMD::CPU.trace? ? {{name.id}}_f32_traced(d, s, len, backend) : {{name.id}}_f32_by_tier(d, s, len, backend) { }
      if done < len
        {{name.id}}_f32_scalar(d + done, s + done, len - done)
      end
    end

    # `{{name.id}}_f32_by_tier` while a dispatch sink is installed (docs/PLAN.md D8).
    @[NoInline]
    private def self.{{name.id}}_f32_traced(d : Pointer(Float32), s : Pointer(Float32), len : Int32, backend : SIMD::Backend) : Int32
      ran = "scalar"
      result = {{name.id}}_f32_by_tier(d, s, len, backend) { |kernel| ran = kernel }
      SIMD::CPU.trace_dispatch("Mathematics.{{name.id}}_f32", len, backend, ran, result)
      result
    end

    # Yields the selected kernel's suffix first (docs/PLAN.md D4).
    # `Auto` starts at one vector, except for SVE `exp_f32`'s 16-element floor.
    private def self.{{name.id}}_f32_by_tier(d : Pointer(Float32), s : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : Int32
      t = SIMD::CPU.tier(backend)
      exact = !backend.auto?
      {% if flag?(:x86_64) %}
        if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 16)
          yield "avx512"
          {{name.id}}_f32_avx512(d, s, len)
        elsif t >= 3 && SIMD::CPU.fma? && (exact || len >= 8)
          yield "avx2_fma"
          {{name.id}}_f32_avx2_fma(d, s, len)
        elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 8)
          yield "avx2"
          {{name.id}}_f32_avx2(d, s, len)
        elsif t >= 2 && SIMD::CPU.sse41? && (exact || len >= 4)
          yield "sse41"
          {{name.id}}_f32_sse41(d, s, len)
        elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 4)
          yield "sse2"
          {{name.id}}_f32_sse2(d, s, len)
        else
          0
        end
      {% elsif flag?(:aarch64) %}
        {% if name.id == "exp" %}
          # SVE: `Auto` from 16 elements, where it measured faster than
          # NEON on Neoverse N2 and V3 both alone and inside softmax; below
          # that, softmax's mix of NEON and SVE passes ran slower
          # (docs/PLAN.md D12). The length test comes first, so short calls
          # pay one compare.
          if (exact || len >= 16) && t >= 2 && SIMD::CPU.sve?
            yield "sve"
            return {{name.id}}_f32_sve(d, s, len)
          end
        {% end %}
        if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
          yield "neon"
          {{name.id}}_f32_neon(d, s, len)
        else
          0
        end
      {% else %}
        0
      {% end %}
    end
  end

  define_unary_public exp
  define_unary_public log
  define_unary_public tanh
  define_unary_public sigmoid
  define_unary_public gelu

  # :nodoc:
  macro define_trig_public(name, is_cos)
    # Vectorized Float32 `{{name.id}}` (`dst[i] = {{name.id}}(src[i])`).
    def self.{{name.id}}_f32(dst : Slice(Float32), src : Slice(Float32), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
      validate_unary!(dst, src, backend)
      return if dst.empty?
      d = dst.to_unsafe
      s = src.to_unsafe
      len = dst.size
      done = SIMD::CPU.trace? ? {{name.id}}_f32_traced(d, s, len, backend) : {{name.id}}_f32_by_tier(d, s, len, backend) { }
      if done < len
        {{name.id}}_f32_scalar(d + done, s + done, len - done)
      end
    end

    # `{{name.id}}_f32_by_tier` while a dispatch sink is installed (docs/PLAN.md D8).
    @[NoInline]
    private def self.{{name.id}}_f32_traced(d : Pointer(Float32), s : Pointer(Float32), len : Int32, backend : SIMD::Backend) : Int32
      ran = "scalar"
      result = {{name.id}}_f32_by_tier(d, s, len, backend) { |kernel| ran = kernel }
      SIMD::CPU.trace_dispatch("Mathematics.{{name.id}}_f32", len, backend, ran, result)
      result
    end

    # Runs the best kernel at or below `backend`'s tier, `Auto` from one
    # vector of input (docs/PLAN.md D4); yields its suffix first.
    private def self.{{name.id}}_f32_by_tier(d : Pointer(Float32), s : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : Int32
      t = SIMD::CPU.tier(backend)
      exact = !backend.auto?
      {% if flag?(:x86_64) %}
        if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 16)
          yield "avx512"
          run_trig_loop(d, s, len, 16, {{is_cos}}) { |st, lim| {{name.id}}_f32_avx512_chunk(d, s, st, lim) }
        elsif t >= 3 && SIMD::CPU.fma? && (exact || len >= 8)
          yield "avx2_fma"
          run_trig_loop(d, s, len, 8, {{is_cos}}) { |st, lim| {{name.id}}_f32_avx2_fma_chunk(d, s, st, lim) }
        elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 8)
          yield "avx2"
          run_trig_loop(d, s, len, 8, {{is_cos}}) { |st, lim| {{name.id}}_f32_avx2_chunk(d, s, st, lim) }
        elsif t >= 2 && SIMD::CPU.sse41? && (exact || len >= 4)
          yield "sse41"
          run_trig_loop(d, s, len, 4, {{is_cos}}) { |st, lim| {{name.id}}_f32_sse41_chunk(d, s, st, lim) }
        elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 4)
          yield "sse2"
          run_trig_loop(d, s, len, 4, {{is_cos}}) { |st, lim| {{name.id}}_f32_sse2_chunk(d, s, st, lim) }
        else
          0
        end
      {% elsif flag?(:aarch64) %}
        if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
          yield "neon"
          run_trig_loop(d, s, len, 4, {{is_cos}}) { |st, lim| {{name.id}}_f32_neon_chunk(d, s, st, lim) }
        else
          0
        end
      {% else %}
        0
      {% end %}
    end
  end

  define_trig_public sin, false
  define_trig_public cos, true

  # Fused vectorized Float32 sine and cosine (`sin_dst[i] = sin(src[i])`, `cos_dst[i] = cos(src[i])`).
  # The outputs must be disjoint. Either may alias `src` exactly. Partial overlap raises.
  def self.sincos_f32(sin_dst : Slice(Float32), cos_dst : Slice(Float32), src : Slice(Float32), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_sincos!(sin_dst, cos_dst, src, backend)
    return if src.empty?
    sd = sin_dst.to_unsafe
    cd = cos_dst.to_unsafe
    s = src.to_unsafe
    len = src.size
    done = SIMD::CPU.trace? ? sincos_f32_traced(sd, cd, s, len, backend) : sincos_f32_by_tier(sd, cd, s, len, backend) { }
    if done < len
      sincos_f32_scalar(sd + done, cd + done, s + done, len - done)
    end
  end

  # `sincos_f32_by_tier` while a dispatch sink is installed (docs/PLAN.md D8).
  @[NoInline]
  private def self.sincos_f32_traced(sd : Pointer(Float32), cd : Pointer(Float32), s : Pointer(Float32), len : Int32, backend : SIMD::Backend) : Int32
    ran = "scalar"
    result = sincos_f32_by_tier(sd, cd, s, len, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Mathematics.sincos_f32", len, backend, ran, result)
    result
  end

  # Runs the best kernel at or below `backend`'s tier, `Auto` from one
  # vector of input (docs/PLAN.md D4); yields its suffix first.
  private def self.sincos_f32_by_tier(sd : Pointer(Float32), cd : Pointer(Float32), s : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 16)
        yield "avx512"
        run_sincos_loop(sd, cd, s, len, 16) { |st, lim| sincos_f32_avx512_chunk(sd, cd, s, st, lim) }
      elsif t >= 3 && SIMD::CPU.fma? && (exact || len >= 8)
        yield "avx2_fma"
        run_sincos_loop(sd, cd, s, len, 8) { |st, lim| sincos_f32_avx2_fma_chunk(sd, cd, s, st, lim) }
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 8)
        yield "avx2"
        run_sincos_loop(sd, cd, s, len, 8) { |st, lim| sincos_f32_avx2_chunk(sd, cd, s, st, lim) }
      elsif t >= 2 && SIMD::CPU.sse41? && (exact || len >= 4)
        yield "sse41"
        run_sincos_loop(sd, cd, s, len, 4) { |st, lim| sincos_f32_sse41_chunk(sd, cd, s, st, lim) }
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 4)
        yield "sse2"
        run_sincos_loop(sd, cd, s, len, 4) { |st, lim| sincos_f32_sse2_chunk(sd, cd, s, st, lim) }
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
        yield "neon"
        run_sincos_loop(sd, cd, s, len, 4) { |st, lim| sincos_f32_neon_chunk(sd, cd, s, st, lim) }
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  # ---------------------------------------------------------------------------
  # Float64 transcendentals
  # ---------------------------------------------------------------------------

  private def self.validate_unary_f64!(dst : Slice(Float64), src : Slice(Float64), backend : SIMD::Backend) : Nil
    SIMD::CPU.validate!(backend)
    raise ArgumentError.new("slice length must be non-negative") if dst.size < 0 || src.size < 0
    raise ArgumentError.new("length mismatch") if dst.size != src.size
    SIMD::Validation.validate_writable!(dst)
    if dst.to_unsafe != src.to_unsafe && SIMD::Validation.regions_overlap?(dst, src)
      raise ArgumentError.new("overlapping destination and source are not supported")
    end
  end

  private def self.exp_f64_scalar(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Nil
    i = 0
    while i < len
      x = src[i]
      dst[i] = x.nan? ? (x + x) : ::Math.exp(x)
      i += 1
    end
  end

  private def self.log_f64_scalar(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Nil
    i = 0
    while i < len
      x = src[i]
      dst[i] = x.nan? ? (x + x) : ::Math.log(x)
      i += 1
    end
  end

  private def self.tanh_f64_scalar(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Nil
    i = 0
    while i < len
      x = src[i]
      dst[i] = x.nan? ? (x + x) : ::Math.tanh(x)
      i += 1
    end
  end

  private def self.sigmoid_f64_scalar(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Nil
    i = 0
    while i < len
      x = src[i]
      dst[i] = if x.nan?
                 x + x
               elsif x >= 0.0_f64
                 1.0_f64 / (1.0_f64 + ::Math.exp(-x))
               else
                 e = ::Math.exp(x)
                 e / (1.0_f64 + e)
               end
      i += 1
    end
  end

  private def self.gelu_f64_scalar(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Nil
    i = 0
    while i < len
      x = src[i]
      dst[i] = if x.nan?
                 x + x
               elsif x >= 20.0_f64
                 x
               elsif x <= -20.0_f64
                 0.0_f64
               else
                 ax = x.abs
                 neg2u = -1.5957691216057307117597842397375_f64 * (ax + 0.044715_f64 * ax * ax * ax)
                 e = ::Math.exp(neg2u)
                 num = x >= 0.0_f64 ? x : (x * e)
                 num / (1.0_f64 + e)
               end
      i += 1
    end
  end

  # :nodoc:
  macro define_unary_f64_public(name)
    # Vectorized Float64 `{{name.id}}` (`dst[i] = {{name.id}}(src[i])`).
    def self.{{name.id}}_f64(dst : Slice(Float64), src : Slice(Float64), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
      validate_unary_f64!(dst, src, backend)
      return if dst.empty?
      d = dst.to_unsafe
      s = src.to_unsafe
      len = dst.size
      done = SIMD::CPU.trace? ? {{name.id}}_f64_traced(d, s, len, backend) : {{name.id}}_f64_by_tier(d, s, len, backend) { }
      if done < len
        {{name.id}}_f64_scalar(d + done, s + done, len - done)
      end
    end

    # `{{name.id}}_f64_by_tier` while a dispatch sink is installed (docs/PLAN.md D8).
    @[NoInline]
    private def self.{{name.id}}_f64_traced(d : Pointer(Float64), s : Pointer(Float64), len : Int32, backend : SIMD::Backend) : Int32
      ran = "scalar"
      result = {{name.id}}_f64_by_tier(d, s, len, backend) { |kernel| ran = kernel }
      SIMD::CPU.trace_dispatch("Mathematics.{{name.id}}_f64", len, backend, ran, result)
      result
    end

    # Runs the best kernel at or below `backend`'s tier, `Auto` from one
    # vector of input (docs/PLAN.md D4); yields its suffix first.
    private def self.{{name.id}}_f64_by_tier(d : Pointer(Float64), s : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : Int32
      t = SIMD::CPU.tier(backend)
      exact = !backend.auto?
      {% if flag?(:x86_64) %}
        if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
          yield "avx512"
          {{name.id}}_f64_avx512(d, s, len)
        elsif t >= 3 && SIMD::CPU.fma? && (exact || len >= 4)
          yield "avx2_fma"
          {{name.id}}_f64_avx2_fma(d, s, len)
        elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
          yield "avx2"
          {{name.id}}_f64_avx2(d, s, len)
        elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
          yield "sse2"
          {{name.id}}_f64_sse2(d, s, len)
        else
          0
        end
      {% elsif flag?(:aarch64) %}
        if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
          yield "neon"
          {{name.id}}_f64_neon(d, s, len)
        else
          0
        end
      {% else %}
        0
      {% end %}
    end
  end

  define_unary_f64_public exp
  define_unary_f64_public log
  define_unary_f64_public tanh
  define_unary_f64_public sigmoid
  define_unary_f64_public gelu

  private def self.validate_sincos_f64!(sin_dst : Slice(Float64), cos_dst : Slice(Float64), src : Slice(Float64), backend : SIMD::Backend) : Nil
    SIMD::CPU.validate!(backend)
    raise ArgumentError.new("slice length must be non-negative") if sin_dst.size < 0 || cos_dst.size < 0 || src.size < 0
    raise ArgumentError.new("length mismatch") if sin_dst.size != src.size || cos_dst.size != src.size
    SIMD::Validation.validate_writable!(sin_dst)
    SIMD::Validation.validate_writable!(cos_dst)
    if SIMD::Validation.regions_overlap?(sin_dst, cos_dst)
      raise ArgumentError.new("overlapping sin and cos destinations are not supported")
    end
    if sin_dst.to_unsafe != src.to_unsafe && SIMD::Validation.regions_overlap?(sin_dst, src)
      raise ArgumentError.new("overlapping destination and source are not supported")
    end
    if cos_dst.to_unsafe != src.to_unsafe && SIMD::Validation.regions_overlap?(cos_dst, src)
      raise ArgumentError.new("overlapping destination and source are not supported")
    end
  end

  private def self.sin_f64_scalar(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Nil
    i = 0
    while i < len
      x = src[i]
      dst[i] = x.nan? ? (x + x) : ::Math.sin(x)
      i += 1
    end
  end

  private def self.cos_f64_scalar(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Nil
    i = 0
    while i < len
      x = src[i]
      dst[i] = x.nan? ? (x + x) : ::Math.cos(x)
      i += 1
    end
  end

  private def self.sincos_f64_scalar(sin_dst : Pointer(Float64), cos_dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Nil
    i = 0
    while i < len
      x = src[i]
      if x.nan?
        q = x + x
        sin_dst[i] = q
        cos_dst[i] = q
      else
        s = libm_sin_f64(x)
        c = libm_cos_f64(x)
        sin_dst[i] = s
        cos_dst[i] = c
      end
      i += 1
    end
  end

  private def self.run_trig_f64_loop(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, width : Int32, is_cos : Bool, &chunk : Int32, Int32 -> Int32) : Int32
    vec_limit = len & ~(width - 1)
    i = 0
    while i < vec_limit
      reached = yield i, vec_limit
      break if reached >= vec_limit
      j = reached
      stop = reached + width
      while j < stop
        x = src[j]
        dst[j] = if x.nan?
                   x + x
                 else
                   is_cos ? ::Math.cos(x) : ::Math.sin(x)
                 end
        j += 1
      end
      i = stop
    end
    vec_limit
  end

  private def self.run_sincos_f64_loop(sin_dst : Pointer(Float64), cos_dst : Pointer(Float64), src : Pointer(Float64), len : Int32, width : Int32, &chunk : Int32, Int32 -> Int32) : Int32
    vec_limit = len & ~(width - 1)
    i = 0
    while i < vec_limit
      reached = yield i, vec_limit
      break if reached >= vec_limit
      j = reached
      stop = reached + width
      while j < stop
        x = src[j]
        if x.nan?
          q = x + x
          sin_dst[j] = q
          cos_dst[j] = q
        else
          s = libm_sin_f64(x)
          c = libm_cos_f64(x)
          sin_dst[j] = s
          cos_dst[j] = c
        end
        j += 1
      end
      i = stop
    end
    vec_limit
  end

  # :nodoc:
  macro define_trig_f64_public(name, is_cos)
    # Vectorized Float64 `{{name.id}}` (`dst[i] = {{name.id}}(src[i])`).
    def self.{{name.id}}_f64(dst : Slice(Float64), src : Slice(Float64), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
      validate_unary_f64!(dst, src, backend)
      return if dst.empty?
      d = dst.to_unsafe
      s = src.to_unsafe
      len = dst.size
      done = SIMD::CPU.trace? ? {{name.id}}_f64_traced(d, s, len, backend) : {{name.id}}_f64_by_tier(d, s, len, backend) { }
      if done < len
        {{name.id}}_f64_scalar(d + done, s + done, len - done)
      end
    end

    # `{{name.id}}_f64_by_tier` while a dispatch sink is installed (docs/PLAN.md D8).
    @[NoInline]
    private def self.{{name.id}}_f64_traced(d : Pointer(Float64), s : Pointer(Float64), len : Int32, backend : SIMD::Backend) : Int32
      ran = "scalar"
      result = {{name.id}}_f64_by_tier(d, s, len, backend) { |kernel| ran = kernel }
      SIMD::CPU.trace_dispatch("Mathematics.{{name.id}}_f64", len, backend, ran, result)
      result
    end

    # Runs the best kernel at or below `backend`'s tier, `Auto` from one
    # vector of input (docs/PLAN.md D4); yields its suffix first.
    private def self.{{name.id}}_f64_by_tier(d : Pointer(Float64), s : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : Int32
      t = SIMD::CPU.tier(backend)
      exact = !backend.auto?
      {% if flag?(:x86_64) %}
        if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
          yield "avx512"
          run_trig_f64_loop(d, s, len, 8, {{is_cos}}) { |st, lim| {{name.id}}_f64_avx512_chunk(d, s, st, lim) }
        elsif t >= 3 && SIMD::CPU.fma? && (exact || len >= 4)
          yield "avx2_fma"
          run_trig_f64_loop(d, s, len, 4, {{is_cos}}) { |st, lim| {{name.id}}_f64_avx2_fma_chunk(d, s, st, lim) }
        elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
          yield "avx2"
          run_trig_f64_loop(d, s, len, 4, {{is_cos}}) { |st, lim| {{name.id}}_f64_avx2_chunk(d, s, st, lim) }
        elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
          yield "sse2"
          run_trig_f64_loop(d, s, len, 2, {{is_cos}}) { |st, lim| {{name.id}}_f64_sse2_chunk(d, s, st, lim) }
        else
          0
        end
      {% elsif flag?(:aarch64) %}
        if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
          yield "neon"
          run_trig_f64_loop(d, s, len, 2, {{is_cos}}) { |st, lim| {{name.id}}_f64_neon_chunk(d, s, st, lim) }
        else
          0
        end
      {% else %}
        0
      {% end %}
    end
  end

  define_trig_f64_public sin, false
  define_trig_f64_public cos, true

  # Fused vectorized Float64 sine and cosine (`sin_dst[i] = sin(src[i])`, `cos_dst[i] = cos(src[i])`).
  # The outputs must be disjoint. Either may alias `src` exactly. Partial overlap raises.
  def self.sincos_f64(sin_dst : Slice(Float64), cos_dst : Slice(Float64), src : Slice(Float64), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_sincos_f64!(sin_dst, cos_dst, src, backend)
    return if src.empty?
    sd = sin_dst.to_unsafe
    cd = cos_dst.to_unsafe
    s = src.to_unsafe
    len = src.size
    done = SIMD::CPU.trace? ? sincos_f64_traced(sd, cd, s, len, backend) : sincos_f64_by_tier(sd, cd, s, len, backend) { }
    if done < len
      sincos_f64_scalar(sd + done, cd + done, s + done, len - done)
    end
  end

  # `sincos_f64_by_tier` while a dispatch sink is installed (docs/PLAN.md D8).
  @[NoInline]
  private def self.sincos_f64_traced(sd : Pointer(Float64), cd : Pointer(Float64), s : Pointer(Float64), len : Int32, backend : SIMD::Backend) : Int32
    ran = "scalar"
    result = sincos_f64_by_tier(sd, cd, s, len, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Mathematics.sincos_f64", len, backend, ran, result)
    result
  end

  # Runs the best kernel at or below `backend`'s tier, `Auto` from one
  # vector of input (docs/PLAN.md D4); yields its suffix first.
  private def self.sincos_f64_by_tier(sd : Pointer(Float64), cd : Pointer(Float64), s : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        run_sincos_f64_loop(sd, cd, s, len, 8) { |st, lim| sincos_f64_avx512_chunk(sd, cd, s, st, lim) }
      elsif t >= 3 && SIMD::CPU.fma? && (exact || len >= 4)
        yield "avx2_fma"
        run_sincos_f64_loop(sd, cd, s, len, 4) { |st, lim| sincos_f64_avx2_fma_chunk(sd, cd, s, st, lim) }
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        run_sincos_f64_loop(sd, cd, s, len, 4) { |st, lim| sincos_f64_avx2_chunk(sd, cd, s, st, lim) }
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        run_sincos_f64_loop(sd, cd, s, len, 2) { |st, lim| sincos_f64_sse2_chunk(sd, cd, s, st, lim) }
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
        yield "neon"
        run_sincos_f64_loop(sd, cd, s, len, 2) { |st, lim| sincos_f64_neon_chunk(sd, cd, s, st, lim) }
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  # ---------------------------------------------------------------------------
  # Vectorized softmax (5 passes: max, subtract, exp, sum, scale; numerically stable, no allocation)
  # ---------------------------------------------------------------------------

  private def self.softmax_max_f32_dispatch(s : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : Float32
    ran = "scalar"
    max_val, done = softmax_max_f32_by_tier(s, len, backend) { |kernel| ran = kernel }
    yield ran, nil
    return Float32::NAN if max_val.nan?
    i = done
    while i < len
      v = s[i]
      return Float32::NAN if v.nan?
      max_val = v if v > max_val
      i += 1
    end
    max_val
  end

  # Runs the best kernel at or below `backend`'s tier, `Auto` from one
  # vector of input (docs/PLAN.md D4); yields its suffix first.
  private def self.softmax_max_f32_by_tier(s : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : {Float32, Int32}
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 16)
        yield "avx512"
        {softmax_max_f32_avx512(s, len), len & ~15}
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 8)
        yield "avx2"
        {softmax_max_f32_avx2(s, len), len & ~7}
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 4)
        yield "sse2"
        {softmax_max_f32_sse2(s, len), len & ~3}
      else
        {-Float32::INFINITY, 0}
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
        yield "neon"
        {softmax_max_f32_neon(s, len), len & ~3}
      else
        {-Float32::INFINITY, 0}
      end
    {% else %}
      {-Float32::INFINITY, 0}
    {% end %}
  end

  private def self.softmax_sub_f32_dispatch(d : Pointer(Float32), s : Pointer(Float32), len : Int32, max_val : Float32, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = softmax_sub_f32_by_tier(d, s, len, max_val, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      d[i] = s[i] - max_val
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier, `Auto` from one
  # vector of input (docs/PLAN.md D4); yields its suffix first.
  private def self.softmax_sub_f32_by_tier(d : Pointer(Float32), s : Pointer(Float32), len : Int32, max_val : Float32, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 16)
        yield "avx512"
        softmax_sub_f32_avx512(d, s, len, max_val)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 8)
        yield "avx2"
        softmax_sub_f32_avx2(d, s, len, max_val)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 4)
        yield "sse2"
        softmax_sub_f32_sse2(d, s, len, max_val)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
        yield "neon"
        softmax_sub_f32_neon(d, s, len, max_val)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  private def self.softmax_sum_f32_dispatch(d : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : Float64
    ran = "scalar"
    sum, done = softmax_sum_f32_by_tier(d, len, backend) { |kernel| ran = kernel }
    yield ran, nil
    i = done
    while i < len
      sum += d[i].to_f64
      i += 1
    end
    sum
  end

  # Runs the best kernel at or below `backend`'s tier, `Auto` from one
  # vector of input (docs/PLAN.md D4); yields its suffix first.
  private def self.softmax_sum_f32_by_tier(d : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : {Float64, Int32}
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 16)
        yield "avx512"
        {softmax_sum_f32_avx512(d, len), len & ~15}
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 8)
        yield "avx2"
        {softmax_sum_f32_avx2(d, len), len & ~7}
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 4)
        yield "sse2"
        {softmax_sum_f32_sse2(d, len), len & ~3}
      else
        {0.0_f64, 0}
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
        yield "neon"
        {softmax_sum_f32_neon(d, len), len & ~3}
      else
        {0.0_f64, 0}
      end
    {% else %}
      {0.0_f64, 0}
    {% end %}
  end

  private def self.softmax_scale_f32_dispatch(d : Pointer(Float32), len : Int32, inv_sum : Float32, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = softmax_scale_f32_by_tier(d, len, inv_sum, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      d[i] *= inv_sum
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier, `Auto` from one
  # vector of input (docs/PLAN.md D4); yields its suffix first.
  private def self.softmax_scale_f32_by_tier(d : Pointer(Float32), len : Int32, inv_sum : Float32, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 16)
        yield "avx512"
        softmax_scale_f32_avx512(d, len, inv_sum)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 8)
        yield "avx2"
        softmax_scale_f32_avx2(d, len, inv_sum)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 4)
        yield "sse2"
        softmax_scale_f32_sse2(d, len, inv_sum)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
        yield "neon"
        softmax_scale_f32_neon(d, len, inv_sum)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  # Numerically stable five-pass vectorized Float32 softmax without allocation.
  # Tracing reports `/max`, `/sub`, `Mathematics.exp_f32`, `/sum` and `/scale`.
  # A non-finite maximum fills `dst` with NaNs and stops after `/max`.
  def self.softmax_f32(dst : Slice(Float32), src : Slice(Float32), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_unary!(dst, src, backend)
    return if dst.empty?
    if SIMD::CPU.trace?
      softmax_f32_traced(dst.to_unsafe, src.to_unsafe, dst.size, backend)
    else
      softmax_f32_passes(dst.to_unsafe, src.to_unsafe, dst.size, backend) { }
    end
  end

  # `softmax_f32` while a dispatch sink is installed: one event per pass
  # (docs/PLAN.md D8). One `trace?` check per call, not one per pass: five
  # cost 0.95 ns per call at 16 elements on x86-64.
  @[NoInline]
  private def self.softmax_f32_traced(d : Pointer(Float32), s : Pointer(Float32), len : Int32, backend : SIMD::Backend) : Nil
    softmax_f32_passes(d, s, len, backend) { |op, kernel, done| SIMD::CPU.trace_dispatch(op, len, backend, kernel, done) }
  end

  # Softmax's passes in order; after each selection point runs, yields its
  # op, the kernel it ran and `done` (nil for the max and sum reductions).
  private def self.softmax_f32_passes(d : Pointer(Float32), s : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : Nil
    max_val = softmax_max_f32_dispatch(s, len, backend) { |kernel, count| yield "Mathematics.softmax_f32/max", kernel, count }
    unless max_val.finite?
      i = 0
      while i < len
        d[i] = Float32::NAN
        i += 1
      end
      return
    end

    softmax_sub_f32_dispatch(d, s, len, max_val, backend) { |kernel, count| yield "Mathematics.softmax_f32/sub", kernel, count }
    ran = "scalar"
    done = exp_f32_by_tier(d, d, len, backend) { |kernel| ran = kernel }
    yield "Mathematics.exp_f32", ran, done
    exp_f32_scalar(d + done, d + done, len - done) if done < len
    sum = softmax_sum_f32_dispatch(d, len, backend) { |kernel, count| yield "Mathematics.softmax_f32/sum", kernel, count }
    inv_sum = (1.0_f64 / sum).to_f32
    softmax_scale_f32_dispatch(d, len, inv_sum, backend) { |kernel, count| yield "Mathematics.softmax_f32/scale", kernel, count }
  end

  private def self.softmax_max_f64_dispatch(s : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : Float64
    ran = "scalar"
    max_val, done = softmax_max_f64_by_tier(s, len, backend) { |kernel| ran = kernel }
    yield ran, nil
    return Float64::NAN if max_val.nan?
    i = done
    while i < len
      v = s[i]
      return Float64::NAN if v.nan?
      max_val = v if v > max_val
      i += 1
    end
    max_val
  end

  # Runs the best kernel at or below `backend`'s tier, `Auto` from one
  # vector of input (docs/PLAN.md D4); yields its suffix first.
  private def self.softmax_max_f64_by_tier(s : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : {Float64, Int32}
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        {softmax_max_f64_avx512(s, len), len & ~7}
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        {softmax_max_f64_avx2(s, len), len & ~3}
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        {softmax_max_f64_sse2(s, len), len & ~1}
      else
        {-Float64::INFINITY, 0}
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
        yield "neon"
        {softmax_max_f64_neon(s, len), len & ~1}
      else
        {-Float64::INFINITY, 0}
      end
    {% else %}
      {-Float64::INFINITY, 0}
    {% end %}
  end

  private def self.softmax_sub_f64_dispatch(d : Pointer(Float64), s : Pointer(Float64), len : Int32, max_val : Float64, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = softmax_sub_f64_by_tier(d, s, len, max_val, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      d[i] = s[i] - max_val
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier, `Auto` from one
  # vector of input (docs/PLAN.md D4); yields its suffix first.
  private def self.softmax_sub_f64_by_tier(d : Pointer(Float64), s : Pointer(Float64), len : Int32, max_val : Float64, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        softmax_sub_f64_avx512(d, s, len, max_val)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        softmax_sub_f64_avx2(d, s, len, max_val)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        softmax_sub_f64_sse2(d, s, len, max_val)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
        yield "neon"
        softmax_sub_f64_neon(d, s, len, max_val)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  private def self.softmax_sum_f64_dispatch(d : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : Float64
    ran = "scalar"
    sum, done = softmax_sum_f64_by_tier(d, len, backend) { |kernel| ran = kernel }
    yield ran, nil
    i = done
    while i < len
      sum += d[i]
      i += 1
    end
    sum
  end

  # Runs the best kernel at or below `backend`'s tier, `Auto` from one
  # vector of input (docs/PLAN.md D4); yields its suffix first.
  private def self.softmax_sum_f64_by_tier(d : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : {Float64, Int32}
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        {softmax_sum_f64_avx512(d, len), len & ~7}
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        {softmax_sum_f64_avx2(d, len), len & ~3}
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        {softmax_sum_f64_sse2(d, len), len & ~1}
      else
        {0.0_f64, 0}
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
        yield "neon"
        {softmax_sum_f64_neon(d, len), len & ~1}
      else
        {0.0_f64, 0}
      end
    {% else %}
      {0.0_f64, 0}
    {% end %}
  end

  private def self.softmax_scale_f64_dispatch(d : Pointer(Float64), len : Int32, inv_sum : Float64, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = softmax_scale_f64_by_tier(d, len, inv_sum, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      d[i] *= inv_sum
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier, `Auto` from one
  # vector of input (docs/PLAN.md D4); yields its suffix first.
  private def self.softmax_scale_f64_by_tier(d : Pointer(Float64), len : Int32, inv_sum : Float64, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        softmax_scale_f64_avx512(d, len, inv_sum)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        softmax_scale_f64_avx2(d, len, inv_sum)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        softmax_scale_f64_sse2(d, len, inv_sum)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
        yield "neon"
        softmax_scale_f64_neon(d, len, inv_sum)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  # Numerically stable five-pass vectorized Float64 softmax without allocation.
  # Tracing reports `/max`, `/sub`, `Mathematics.exp_f64`, `/sum` and `/scale`.
  # A non-finite maximum fills `dst` with NaNs and stops after `/max`.
  def self.softmax_f64(dst : Slice(Float64), src : Slice(Float64), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_unary_f64!(dst, src, backend)
    return if dst.empty?
    if SIMD::CPU.trace?
      softmax_f64_traced(dst.to_unsafe, src.to_unsafe, dst.size, backend)
    else
      softmax_f64_passes(dst.to_unsafe, src.to_unsafe, dst.size, backend) { }
    end
  end

  # `softmax_f64` while a dispatch sink is installed: one event per pass
  # (docs/PLAN.md D8). One `trace?` check per call, not one per pass: five
  # cost 0.95 ns per call at 16 elements on x86-64.
  @[NoInline]
  private def self.softmax_f64_traced(d : Pointer(Float64), s : Pointer(Float64), len : Int32, backend : SIMD::Backend) : Nil
    softmax_f64_passes(d, s, len, backend) { |op, kernel, done| SIMD::CPU.trace_dispatch(op, len, backend, kernel, done) }
  end

  # Softmax's passes in order; after each selection point runs, yields its
  # op, the kernel it ran and `done` (nil for the max and sum reductions).
  private def self.softmax_f64_passes(d : Pointer(Float64), s : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : Nil
    max_val = softmax_max_f64_dispatch(s, len, backend) { |kernel, count| yield "Mathematics.softmax_f64/max", kernel, count }
    unless max_val.finite?
      i = 0
      while i < len
        d[i] = Float64::NAN
        i += 1
      end
      return
    end

    softmax_sub_f64_dispatch(d, s, len, max_val, backend) { |kernel, count| yield "Mathematics.softmax_f64/sub", kernel, count }
    ran = "scalar"
    done = exp_f64_by_tier(d, d, len, backend) { |kernel| ran = kernel }
    yield "Mathematics.exp_f64", ran, done
    exp_f64_scalar(d + done, d + done, len - done) if done < len
    sum = softmax_sum_f64_dispatch(d, len, backend) { |kernel, count| yield "Mathematics.softmax_f64/sum", kernel, count }
    inv_sum = 1.0_f64 / sum
    softmax_scale_f64_dispatch(d, len, inv_sum, backend) { |kernel, count| yield "Mathematics.softmax_f64/scale", kernel, count }
  end
end
