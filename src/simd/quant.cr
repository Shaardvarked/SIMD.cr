# Track 4: Vectorized Quantization (`SIMD::Quant`).
#
# Provides hardware-accelerated quantized INT8/U8xI8 primitives:
# - `dot_u8_i8`: wrapping `Int32` dot product of `UInt8` and `Int8` slices (AVX-512 VNNI / AVX-VNNI / AVX2 / SSE2 / NEON I8MM / NEON)
# - `dot_i8_i8`: wrapping `Int32` dot product of `Int8` and `Int8` slices (AVX-512 VNNI / AVX-VNNI / AVX2 / SSE2 / NEON DotProd / NEON)
# - `quantize_sym_f32_to_i8`: symmetric per-tensor absmax quantization (`Float32 -> Int8`)
# - `dequantize_sym_i8_to_f32`: symmetric dequantization (`Int8 -> Float32`)
# - `gemv_u8_i8_i32`: quantized row-major `y = A * x` with 4-row micro-kernel (NEON I8MM under `Auto`)

require "./core"

{% if flag?(:x86_64) %}
  require "./backends/x86/quant"
  require "./backends/x86/sse2/quant"
  require "./backends/x86/avx2/quant"
  require "./backends/x86/avx512/quant"
{% elsif flag?(:aarch64) %}
  require "./backends/arm/neon/quant"
{% end %}

module SIMD::Quant
  # :nodoc:
  private TIER_SCALAR = 0
  # :nodoc:
  private TIER_SSE2 = 1
  # :nodoc:
  private TIER_AVX2 = 2
  # :nodoc:
  private TIER_AVX_VNNI = 3
  # :nodoc:
  private TIER_AVX512 = 4
  # :nodoc:
  private TIER_AVX512_VNNI = 5
  # :nodoc:
  private TIER_NEON = 6
  # :nodoc:
  private TIER_NEON_DOTPROD = 7
  # :nodoc:
  private TIER_NEON_I8MM = 8

  # Minimum lengths for the DotProd/I8MM kernels. A `@[TargetFeature]` kernel
  # cannot be inlined into this baseline dispatcher, while the widening NEON
  # kernel is, so on short inputs the call costs more than `sdot`/`usdot`
  # saves: measured on the Apple M5 Pro, the dot kernels lose below 48 bytes
  # and win from 64, and the gemv micro-kernel loses at 16 columns and wins
  # from 32 (docs/BENCHMARKS.md). Shorter inputs keep the widening kernel.
  # :nodoc:
  private NEON_DOT_EXT_MIN = 64
  # :nodoc:
  private NEON_GEMV_EXT_MIN = 32

  # `neon_ext` is the AArch64 extension tier the calling op can use under
  # `Auto`: `TIER_NEON_DOTPROD` (`sdot`, `Int8 x Int8`) or `TIER_NEON_I8MM`
  # (`usdot`, `UInt8 x Int8`), or `TIER_NEON` when the input is below the
  # minimum length above, so a short call never reads the extension features.
  # Without that feature, or when it is masked with `SIMD_DISABLE_FEATURES`,
  # `Auto` falls back to the widening NEON kernel. An explicit
  # `Backend::NEON` always runs the widening kernel: explicit family backends
  # never promote to DotProd/I8MM (docs/OPS.md).
  private def self.resolve_dot_tier(backend : SIMD::Backend, neon_ext : Int32) : Int32
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if SIMD::CPU.avx512_vnni?
          TIER_AVX512_VNNI
        elsif SIMD::CPU.avx_vnni?
          TIER_AVX_VNNI
        elsif SIMD::CPU.supported?(SIMD::Backend::AVX2)
          TIER_AVX2
        elsif SIMD::CPU.supported?(SIMD::Backend::SSE2)
          TIER_SSE2
        else
          TIER_SCALAR
        end
      {% elsif flag?(:aarch64) %}
        if !SIMD::CPU.supported?(SIMD::Backend::NEON)
          TIER_SCALAR
        elsif neon_ext == TIER_NEON_DOTPROD && SIMD::CPU.dotprod?
          TIER_NEON_DOTPROD
        elsif neon_ext == TIER_NEON_I8MM && SIMD::CPU.i8mm?
          TIER_NEON_I8MM
        else
          TIER_NEON
        end
      {% else %}
        TIER_SCALAR
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        TIER_AVX2
      {% else %}
        TIER_SCALAR
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        TIER_SSE2
      {% else %}
        TIER_SCALAR
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        TIER_NEON
      {% else %}
        TIER_SCALAR
      {% end %}
    else
      TIER_SCALAR
    end
  end

  private def self.resolve_f32_tier(backend : SIMD::Backend) : Int32
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if SIMD::CPU.avx512?
          TIER_AVX512
        elsif SIMD::CPU.supported?(SIMD::Backend::AVX2)
          TIER_AVX2
        elsif SIMD::CPU.supported?(SIMD::Backend::SSE2)
          TIER_SSE2
        else
          TIER_SCALAR
        end
      {% elsif flag?(:aarch64) %}
        SIMD::CPU.supported?(SIMD::Backend::NEON) ? TIER_NEON : TIER_SCALAR
      {% else %}
        TIER_SCALAR
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        TIER_AVX2
      {% else %}
        TIER_SCALAR
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        TIER_SSE2
      {% else %}
        TIER_SCALAR
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        TIER_NEON
      {% else %}
        TIER_SCALAR
      {% end %}
    else
      TIER_SCALAR
    end
  end

  # ---------------------------------------------------------------------------
  # Validation helpers
  # ---------------------------------------------------------------------------

  private def self.validate_dot!(a : Slice(A), b : Slice(B), backend : SIMD::Backend) : Nil forall A, B
    SIMD::CPU.validate!(backend)
    raise ArgumentError.new("slice length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
  end

  private def self.validate_disjoint_transform!(dst : Slice(D), src : Slice(S), backend : SIMD::Backend) : Nil forall D, S
    SIMD::CPU.validate!(backend)
    SIMD::Validation.validate_writable!(dst)
    raise ArgumentError.new("slice length must be non-negative") if src.size < 0
    raise ArgumentError.new("length mismatch") if dst.size != src.size
    if SIMD::Validation.regions_overlap?(dst, src)
      raise ArgumentError.new("overlapping destination and source are not supported")
    end
  end

  private def self.validate_gemv!(
    y : Slice(Int32),
    a : Slice(UInt8),
    x : Slice(Int8),
    m : Int32,
    k : Int32,
    backend : SIMD::Backend,
  ) : Nil
    SIMD::CPU.validate!(backend)
    SIMD::Validation.validate_writable!(y)
    raise ArgumentError.new("matrix dimensions must be non-negative") if m < 0 || k < 0
    raise ArgumentError.new("slice length must be non-negative") if a.size < 0 || x.size < 0
    expected_a = m.to_i64 * k.to_i64
    if a.size.to_i64 != expected_a || x.size != k || y.size != m
      raise ArgumentError.new("dimension mismatch")
    end
    if SIMD::Validation.regions_overlap?(y, a)
      raise ArgumentError.new("overlapping destination and matrix are not supported")
    end
    if SIMD::Validation.regions_overlap?(y, x)
      raise ArgumentError.new("overlapping destination and vector are not supported")
    end
  end

  # ---------------------------------------------------------------------------
  # Public API: dot_u8_i8
  # ---------------------------------------------------------------------------

  # Computes the wrapping `Int32` dot product `sum(a[i].to_i32 * b[i].to_i32)`.
  # Returns `0_i32` when empty. Raises `ArgumentError` on length mismatch.
  def self.dot_u8_i8(
    a : Slice(UInt8),
    b : Slice(Int8),
    *,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Int32
    validate_dot!(a, b, backend)
    len = a.size
    return 0_i32 if len == 0

    a_ptr = a.to_unsafe
    b_ptr = b.to_unsafe
    tier = resolve_dot_tier(backend, len >= NEON_DOT_EXT_MIN ? TIER_NEON_I8MM : TIER_NEON)
    acc = 0_i32
    done = 0

    {% if flag?(:x86_64) %}
      case tier
      when TIER_AVX512_VNNI
        acc, done = SIMD::X86::Quant.dot_u8_i8_avx512_vnni(a_ptr, b_ptr, len) if len >= 64
      when TIER_AVX_VNNI
        acc, done = SIMD::X86::Quant.dot_u8_i8_avx_vnni(a_ptr, b_ptr, len) if len >= 32
      when TIER_AVX2
        acc, done = SIMD::X86::Quant.dot_u8_i8_avx2(a_ptr, b_ptr, len) if len >= 16
      when TIER_SSE2
        acc, done = SIMD::X86::Quant.dot_u8_i8_sse2(a_ptr, b_ptr, len) if len >= 8
      end
    {% elsif flag?(:aarch64) %}
      case tier
      when TIER_NEON_I8MM
        return dot_u8_i8_neon_i8mm(a_ptr, b_ptr, len)
      when TIER_NEON
        acc, done = SIMD::ARM::NEONQuant.dot_u8_i8_neon(a_ptr, b_ptr, len) if len >= 16
      end
    {% end %}

    i = done
    while i < len
      acc = acc &+ (a_ptr[i].to_i32 &* b_ptr[i].to_i32)
      i += 1
    end
    acc
  end

  # ---------------------------------------------------------------------------
  # Public API: dot_i8_i8
  # ---------------------------------------------------------------------------

  # Computes the wrapping `Int32` dot product `sum(a[i].to_i32 * b[i].to_i32)`.
  # Returns `0_i32` when empty. Raises `ArgumentError` on length mismatch.
  def self.dot_i8_i8(
    a : Slice(Int8),
    b : Slice(Int8),
    *,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Int32
    validate_dot!(a, b, backend)
    len = a.size
    return 0_i32 if len == 0

    a_ptr = a.to_unsafe
    b_ptr = b.to_unsafe
    tier = resolve_dot_tier(backend, len >= NEON_DOT_EXT_MIN ? TIER_NEON_DOTPROD : TIER_NEON)
    acc = 0_i32
    done = 0

    {% if flag?(:x86_64) %}
      case tier
      when TIER_AVX512_VNNI
        acc, done = SIMD::X86::Quant.dot_i8_i8_avx512_vnni(a_ptr, b_ptr, len) if len >= 64
      when TIER_AVX_VNNI
        acc, done = SIMD::X86::Quant.dot_i8_i8_avx_vnni(a_ptr, b_ptr, len) if len >= 32
      when TIER_AVX2
        acc, done = SIMD::X86::Quant.dot_i8_i8_avx2(a_ptr, b_ptr, len) if len >= 16
      when TIER_SSE2
        acc, done = SIMD::X86::Quant.dot_i8_i8_sse2(a_ptr, b_ptr, len) if len >= 8
      end
    {% elsif flag?(:aarch64) %}
      case tier
      when TIER_NEON_DOTPROD
        return dot_i8_i8_neon_dotprod(a_ptr, b_ptr, len)
      when TIER_NEON
        acc, done = SIMD::ARM::NEONQuant.dot_i8_i8_neon(a_ptr, b_ptr, len) if len >= 16
      end
    {% end %}

    i = done
    while i < len
      acc = acc &+ (a_ptr[i].to_i32 &* b_ptr[i].to_i32)
      i += 1
    end
    acc
  end

  # ---------------------------------------------------------------------------
  # Public API: quantize_sym_f32_to_i8
  # ---------------------------------------------------------------------------

  # Symmetric per-tensor absmax quantization (`Float32 -> Int8`).
  # Returns `scale = max(|src|) / 127.0_f32` (or `0.0_f32` when empty or all-zero).
  # Raises `ArgumentError` on non-finite (`NaN`/`Inf`) inputs, length mismatch,
  # read-only destination, or overlapping buffers.
  def self.quantize_sym_f32_to_i8(
    dst : Slice(Int8),
    src : Slice(Float32),
    *,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Float32
    validate_disjoint_transform!(dst, src, backend)
    len = src.size
    return 0.0_f32 if len == 0

    dst_ptr = dst.to_unsafe
    src_ptr = src.to_unsafe
    tier = resolve_f32_tier(backend)

    # Pass 1: vectorized max(|src[i]|) in IEEE-754 unsigned magnitude bits
    max_bits = 0_u32
    done1 = 0

    {% if flag?(:x86_64) %}
      case tier
      when TIER_AVX512
        max_bits, done1 = SIMD::X86::Quant.max_abs_bits_f32_avx512(src_ptr, len) if len >= 16
      when TIER_AVX2
        max_bits, done1 = SIMD::X86::Quant.max_abs_bits_f32_avx2(src_ptr, len) if len >= 8
      when TIER_SSE2
        max_bits, done1 = SIMD::X86::Quant.max_abs_bits_f32_sse2(src_ptr, len) if len >= 4
      end
    {% elsif flag?(:aarch64) %}
      if tier == TIER_NEON && len >= 4
        max_bits, done1 = SIMD::ARM::NEONQuant.max_abs_bits_f32_neon(src_ptr, len)
      end
    {% end %}

    i = done1
    while i < len
      bits = src_ptr[i].unsafe_as(UInt32) & 0x7FFF_FFFF_u32
      max_bits = bits if bits > max_bits
      i += 1
    end

    if max_bits >= 0x7F80_0000_u32
      raise ArgumentError.new("non-finite input in quantize_sym_f32_to_i8")
    end

    if max_bits == 0_u32
      dst.fill(0_i8)
      return 0.0_f32
    end

    max_abs = max_bits.unsafe_as(Float32)
    scale = max_abs / 127.0_f32
    inv_scale = 127.0_f32 / max_abs

    if !inv_scale.finite?
      # Subnormal max_abs where 127.0_f32 / max_abs overflows Float32: use Float64.
      inv_scale_f64 = 127.0_f64 / max_abs.to_f64
      len.times do |idx|
        v = (src_ptr[idx].to_f64 * inv_scale_f64).clamp(-127.0_f64, 127.0_f64).round_even
        dst_ptr[idx] = v.to_i32.to_i8
      end
      return scale
    end

    # Pass 2: vectorized clamp(round_nearest_even(src[i] * inv_scale), -127, 127)
    done2 = 0

    {% if flag?(:x86_64) %}
      case tier
      when TIER_AVX512
        done2 = SIMD::X86::Quant.quantize_sym_f32_to_i8_avx512(dst_ptr, src_ptr, inv_scale, len) if len >= 16
      when TIER_AVX2
        done2 = SIMD::X86::Quant.quantize_sym_f32_to_i8_avx2(dst_ptr, src_ptr, inv_scale, len) if len >= 16
      when TIER_SSE2
        done2 = SIMD::X86::Quant.quantize_sym_f32_to_i8_sse2(dst_ptr, src_ptr, inv_scale, len) if len >= 16
      end
    {% elsif flag?(:aarch64) %}
      if tier == TIER_NEON && len >= 16
        done2 = SIMD::ARM::NEONQuant.quantize_sym_f32_to_i8_neon(dst_ptr, src_ptr, inv_scale, len)
      end
    {% end %}

    j = done2
    while j < len
      v = (src_ptr[j] * inv_scale).clamp(-127.0_f32, 127.0_f32).round_even
      dst_ptr[j] = v.to_i32.to_i8
      j += 1
    end

    scale
  end

  # ---------------------------------------------------------------------------
  # Public API: dequantize_sym_i8_to_f32
  # ---------------------------------------------------------------------------

  # Symmetric dequantization: `dst[i] = src[i].to_f32 * scale`.
  def self.dequantize_sym_i8_to_f32(
    dst : Slice(Float32),
    src : Slice(Int8),
    scale : Float32,
    *,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Nil
    validate_disjoint_transform!(dst, src, backend)
    len = src.size
    return if len == 0

    dst_ptr = dst.to_unsafe
    src_ptr = src.to_unsafe
    tier = resolve_f32_tier(backend)
    done = 0

    {% if flag?(:x86_64) %}
      case tier
      when TIER_AVX512
        done = SIMD::X86::Quant.dequantize_sym_i8_to_f32_avx512(dst_ptr, src_ptr, scale, len) if len >= 16
      when TIER_AVX2
        done = SIMD::X86::Quant.dequantize_sym_i8_to_f32_avx2(dst_ptr, src_ptr, scale, len) if len >= 8
      when TIER_SSE2
        done = SIMD::X86::Quant.dequantize_sym_i8_to_f32_sse2(dst_ptr, src_ptr, scale, len) if len >= 4
      end
    {% elsif flag?(:aarch64) %}
      if tier == TIER_NEON && len >= 16
        done = SIMD::ARM::NEONQuant.dequantize_sym_i8_to_f32_neon(dst_ptr, src_ptr, scale, len)
      end
    {% end %}

    i = done
    while i < len
      dst_ptr[i] = src_ptr[i].to_f32 * scale
      i += 1
    end
  end

  # ---------------------------------------------------------------------------
  # Public API: gemv_u8_i8_i32
  # ---------------------------------------------------------------------------

  # Computes row-major `y[r] = dot_u8_i8(a[r*k, k], x)` (wrapping `Int32`)
  # using a 4-row-at-a-time micro-kernel that reuses loaded `x` vectors across
  # 4 rows of `A`.
  def self.gemv_u8_i8_i32(
    y : Slice(Int32),
    a : Slice(UInt8),
    x : Slice(Int8),
    m : Int32,
    k : Int32,
    *,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Nil
    validate_gemv!(y, a, x, m, k, backend)
    return if m == 0

    y_ptr = y.to_unsafe
    if k == 0
      m.times { |i| y_ptr[i] = 0_i32 }
      return
    end

    a_ptr = a.to_unsafe
    x_ptr = x.to_unsafe
    k64 = k.to_i64
    tier = resolve_dot_tier(backend, k >= NEON_GEMV_EXT_MIN ? TIER_NEON_I8MM : TIER_NEON)
    {% if flag?(:aarch64) %}
      if tier == TIER_NEON_I8MM
        gemv_u8_i8_i32_neon_i8mm(y_ptr, a_ptr, x_ptr, m, k)
        return
      end
    {% end %}
    out4 = StaticArray(Int32, 4).new(0_i32)

    r = 0
    while r + 4 <= m
      a0 = a_ptr + r.to_i64 * k64
      a1 = a0 + k64
      a2 = a1 + k64
      a3 = a2 + k64
      out4[0] = 0_i32
      out4[1] = 0_i32
      out4[2] = 0_i32
      out4[3] = 0_i32
      done = 0

      {% if flag?(:x86_64) %}
        case tier
        when TIER_AVX512_VNNI
          vl = (k & ~63).to_i64
          if vl > 0
            SIMD::X86::Quant.gemv4_u8_i8_avx512_vnni(a0, a1, a2, a3, x_ptr, vl, out4.to_unsafe)
            done = vl.to_i32
          end
        when TIER_AVX_VNNI
          vl = (k & ~31).to_i64
          if vl > 0
            SIMD::X86::Quant.gemv4_u8_i8_avx_vnni(a0, a1, a2, a3, x_ptr, vl, out4.to_unsafe)
            done = vl.to_i32
          end
        when TIER_AVX2
          vl = (k & ~15).to_i64
          if vl > 0
            SIMD::X86::Quant.gemv4_u8_i8_avx2(a0, a1, a2, a3, x_ptr, vl, out4.to_unsafe)
            done = vl.to_i32
          end
        when TIER_SSE2
          vl = (k & ~7).to_i64
          if vl > 0
            SIMD::X86::Quant.gemv4_u8_i8_sse2(a0, a1, a2, a3, x_ptr, vl, out4.to_unsafe)
            done = vl.to_i32
          end
        end
      {% elsif flag?(:aarch64) %}
        if tier == TIER_NEON
          vl = (k & ~15).to_i64
          if vl > 0
            SIMD::ARM::NEONQuant.gemv4_u8_i8_neon(a0, a1, a2, a3, x_ptr, vl, out4.to_unsafe)
            done = vl.to_i32
          end
        end
      {% end %}

      s0 = out4[0]
      s1 = out4[1]
      s2 = out4[2]
      s3 = out4[3]
      j = done
      while j < k
        xv = x_ptr[j].to_i32
        s0 = s0 &+ (a0[j].to_i32 &* xv)
        s1 = s1 &+ (a1[j].to_i32 &* xv)
        s2 = s2 &+ (a2[j].to_i32 &* xv)
        s3 = s3 &+ (a3[j].to_i32 &* xv)
        j += 1
      end
      y_ptr[r] = s0
      y_ptr[r + 1] = s1
      y_ptr[r + 2] = s2
      y_ptr[r + 3] = s3
      r += 4
    end

    while r < m
      ar = a_ptr + r.to_i64 * k64
      acc = 0_i32
      done = 0

      {% if flag?(:x86_64) %}
        case tier
        when TIER_AVX512_VNNI
          acc, done = SIMD::X86::Quant.dot_u8_i8_avx512_vnni(ar, x_ptr, k) if k >= 64
        when TIER_AVX_VNNI
          acc, done = SIMD::X86::Quant.dot_u8_i8_avx_vnni(ar, x_ptr, k) if k >= 32
        when TIER_AVX2
          acc, done = SIMD::X86::Quant.dot_u8_i8_avx2(ar, x_ptr, k) if k >= 16
        when TIER_SSE2
          acc, done = SIMD::X86::Quant.dot_u8_i8_sse2(ar, x_ptr, k) if k >= 8
        end
      {% elsif flag?(:aarch64) %}
        if tier == TIER_NEON && k >= 16
          acc, done = SIMD::ARM::NEONQuant.dot_u8_i8_neon(ar, x_ptr, k)
        end
      {% end %}

      j = done
      while j < k
        acc = acc &+ (ar[j].to_i32 &* x_ptr[j].to_i32)
        j += 1
      end
      y_ptr[r] = acc
      r += 1
    end
  end

  {% if flag?(:aarch64) %}
    # The DotProd/I8MM paths below run out of line, scalar tail included, so
    # the public dispatchers have nothing live across a call into a
    # `@[TargetFeature]` kernel. Otherwise LLVM saves callee-saved registers
    # in their prologue and keeps loop values there, which every call pays,
    # including the short inputs that never take these paths
    # (docs/BENCHMARKS.md). `@[NoInline]` keeps them separate.
    @[NoInline]
    private def self.dot_u8_i8_neon_i8mm(a_ptr : Pointer(UInt8), b_ptr : Pointer(Int8), len : Int32) : Int32
      acc, done = SIMD::ARM::NEONQuant.dot_u8_i8_neon_i8mm(a_ptr, b_ptr, len)
      i = done
      while i < len
        acc = acc &+ (a_ptr[i].to_i32 &* b_ptr[i].to_i32)
        i += 1
      end
      acc
    end

    @[NoInline]
    private def self.dot_i8_i8_neon_dotprod(a_ptr : Pointer(Int8), b_ptr : Pointer(Int8), len : Int32) : Int32
      acc, done = SIMD::ARM::NEONQuant.dot_i8_i8_neon_dotprod(a_ptr, b_ptr, len)
      i = done
      while i < len
        acc = acc &+ (a_ptr[i].to_i32 &* b_ptr[i].to_i32)
        i += 1
      end
      acc
    end

    # `gemv_u8_i8_i32` on the I8MM tier (`k >= NEON_GEMV_EXT_MIN`), with its
    # own row loop: with the `@[TargetFeature]` call inside the baseline
    # loop, LLVM kept that loop's live values in callee-saved registers or on
    # the stack, and the shared scalar column tail slowed by about 20% on
    # every backend, `Scalar` included, even when the call never ran.
    @[NoInline]
    private def self.gemv_u8_i8_i32_neon_i8mm(
      y_ptr : Pointer(Int32),
      a_ptr : Pointer(UInt8),
      x_ptr : Pointer(Int8),
      m : Int32,
      k : Int32,
    ) : Nil
      k64 = k.to_i64
      vl = (k & ~15).to_i64
      out4 = StaticArray(Int32, 4).new(0_i32)

      r = 0
      while r + 4 <= m
        a0 = a_ptr + r.to_i64 * k64
        a1 = a0 + k64
        a2 = a1 + k64
        a3 = a2 + k64
        # Writes all four sums: `vl >= 32` here.
        SIMD::ARM::NEONQuant.gemv4_u8_i8_neon_i8mm(a0, a1, a2, a3, x_ptr, vl, out4.to_unsafe)
        s0 = out4[0]
        s1 = out4[1]
        s2 = out4[2]
        s3 = out4[3]
        j = vl.to_i32
        while j < k
          xv = x_ptr[j].to_i32
          s0 = s0 &+ (a0[j].to_i32 &* xv)
          s1 = s1 &+ (a1[j].to_i32 &* xv)
          s2 = s2 &+ (a2[j].to_i32 &* xv)
          s3 = s3 &+ (a3[j].to_i32 &* xv)
          j += 1
        end
        y_ptr[r] = s0
        y_ptr[r + 1] = s1
        y_ptr[r + 2] = s2
        y_ptr[r + 3] = s3
        r += 4
      end

      while r < m
        ar = a_ptr + r.to_i64 * k64
        # The dot kernel's own minimum is 64 bytes; rows of 32..63 columns
        # keep the widening kernel.
        acc, done = if k >= NEON_DOT_EXT_MIN
                      SIMD::ARM::NEONQuant.dot_u8_i8_neon_i8mm(ar, x_ptr, k)
                    else
                      SIMD::ARM::NEONQuant.dot_u8_i8_neon(ar, x_ptr, k)
                    end
        j = done
        while j < k
          acc = acc &+ (ar[j].to_i32 &* x_ptr[j].to_i32)
          j += 1
        end
        y_ptr[r] = acc
        r += 1
      end
    end
  {% end %}
end
