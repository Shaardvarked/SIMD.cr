# IEEE 754 binary16 (`SIMD::FP16`) and BFloat16 (`SIMD::BF16`)
# conversion, F32-accumulated dot products, and L2 squared distance kernels.
#
# Half-precision buffers are `Slice(UInt16)` holding raw little-endian bit patterns.
#
# - `FP16.to_f32_scalar` normalizes subnormals with `e = 113_u32` (0/65,536 mismatches vs hardware).
# - `BF16.from_f32` applies FTZ to F32 subnormals, RNE and NaN quieting, bit-exact on all backends.
#   `BF16.dot_f32` applies DAZ to BF16 subnormal inputs, bit-exact on all backends. Its result is
#   otherwise specified to a tolerance: summation order differs by backend, and native
#   `vdpbf16ps`/`bfdot` also flush subnormal intermediate results to zero.
# - Baseline AArch64 NEON uses `fcvtl`/`fcvtl2`/`fcvtn`/`fcvtn2`/`shll`/`shll2` (not `ushll #16`)
#   with no `@[TargetFeature]`; ARM BF16 uses `@[TargetFeature("+bf16")]` (`bfcvtn`/`bfcvtn2`/`bfdot`).
# - ABI: x86-64 `@[TargetFeature]` annotations, full Win64 xmm/ymm/zmm clobbers, `vzeroupper`
#   on every AVX/AVX2/AVX-512 exit path, AAPCS64 caller-saved `v0`-`v7`/`v16`-`v31` only, no `"+r"`
#   post-increment on AArch64, and earlyclobber `"=&r"` where outputs are written before inputs are consumed.
# - All constant vectors are module-level `private` `StaticArray` constants (no heap allocation).
# - No read past `src.size` and no write past `dst.size`.
# - `CPU.validate!(backend)`, `size < 0`, length match, `validate_writable!`, and `regions_overlap?`
#   run before any write and before any `empty?` early return.
#
# Each operation selects one kernel per call. Auto takes each kernel from one block of its width;
# an explicit backend runs the best kernel at or below its tier at every length (docs/PLAN.md D4).
# F16C is an AVX2-tier feature, so explicit SSE2 and SSE41 run FP16 in Scalar. Under
# SIMD_TRACE_DISPATCH=1 each call reports its kernel as `FP16.<op>` or `BF16.<op>`.

require "./core"

# :nodoc:
module SIMD::HalfFloatDetail
  # Define this before requiring the backends that expand it.
  private BF16_BINARY_OPS = {add: "+", sub: "-", mul: "*", div: "/"}
end

{% if flag?(:x86_64) %}
  require "./backends/x86/half_float"
  require "./backends/x86/sse2/half_float"
  require "./backends/x86/avx2/half_float"
  require "./backends/x86/avx512/half_float"
{% elsif flag?(:aarch64) %}
  require "./backends/arm/neon/half_float"
{% end %}

module SIMD::FP16
  # IEEE 754 binary16 -> Float32 bit-exact scalar oracle (0/65,536 mismatches vs hardware vcvtph2ps).
  def self.to_f32_scalar(h : UInt16) : Float32
    sign = (h.to_u32 & 0x8000_u32) << 16
    exp = (h.to_u32 >> 10) & 0x1F_u32
    frac = h.to_u32 & 0x03FF_u32
    if exp == 0_u32
      return sign.unsafe_as(Float32) if frac == 0_u32
      e = 113_u32
      while (frac & 0x0400_u32) == 0_u32
        frac <<= 1
        e &-= 1_u32
      end
      (sign | (e << 23) | ((frac & 0x03FF_u32) << 13)).unsafe_as(Float32)
    elsif exp == 31_u32
      return (sign | 0x7F80_0000_u32).unsafe_as(Float32) if frac == 0_u32
      (sign | 0x7FC0_0000_u32 | (frac << 13)).unsafe_as(Float32)
    else
      (sign | ((exp &+ 112_u32) << 23) | (frac << 13)).unsafe_as(Float32)
    end
  end

  # Float32 -> IEEE 754 binary16 bit-exact round-to-nearest-even (RNE) scalar oracle.
  def self.from_f32_scalar(v : Float32) : UInt16
    u = v.unsafe_as(UInt32)
    sign = ((u >> 16) & 0x8000_u32).to_u16
    exp = ((u >> 23) & 0xFF_u32).to_i32
    frac = u & 0x007F_FFFF_u32

    if exp == 255
      return sign | 0x7C00_u16 if frac == 0_u32
      return sign | 0x7E00_u16 | (frac >> 13).to_u16
    end

    unbiased = exp - 127
    return sign | 0x7C00_u16 if unbiased > 15
    return sign if unbiased < -25

    if unbiased < -14
      sig = 0x0080_0000_u32 | frac
      shift = (-14 - unbiased) + 13
      round_bit = 1_u32 << (shift - 1)
      mant = sig >> shift
      rem = sig & ((1_u32 << shift) - 1_u32)
      if rem > round_bit || (rem == round_bit && (mant & 1_u32) != 0_u32)
        mant &+= 1_u32
      end
      return sign | mant.to_u16
    end

    half_exp = (unbiased + 15).to_u32
    mant = frac >> 13
    rem = frac & 0x1FFF_u32
    if rem > 0x1000_u32 || (rem == 0x1000_u32 && (mant & 1_u32) != 0_u32)
      mant &+= 1_u32
      if mant == 0x0400_u32
        mant = 0_u32
        half_exp &+= 1_u32
      end
    end
    return sign | 0x7C00_u16 if half_exp >= 31_u32
    sign | (half_exp << 10).to_u16 | mant.to_u16
  end

  def self.to_f32(dst : Slice(Float32), src : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if dst.size < 0 || src.size < 0
    raise ArgumentError.new("length mismatch") if dst.size != src.size
    SIMD::Validation.validate_writable!(dst)
    raise ArgumentError.new("overlapping destination and source are not supported") if SIMD::Validation.regions_overlap?(dst, src)
    n = dst.size
    return if n == 0

    dptr = dst.to_unsafe
    sptr = src.to_unsafe

    return to_f32_traced(dptr, sptr, n, backend) if CPU.trace?
    to_f32_by_tier(dptr, sptr, n, backend) { }
  end

  # `to_f32` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.to_f32_traced(dptr : Pointer(Float32), sptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    to_f32_by_tier(dptr, sptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("FP16.to_f32", n, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.to_f32_by_tier(dptr : Pointer(Float32), sptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Nil
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512? && (exact || n >= 16)
        yield "avx512"
        SIMD::HalfFloatDetail.fp16_to_f32_avx512(dptr, sptr, n)
      elsif t >= 3 && CPU.f16c_avx2? && (exact || n >= 8)
        yield "avx2_f16c"
        SIMD::HalfFloatDetail.fp16_to_f32_avx2_f16c(dptr, sptr, n)
      elsif t >= 3 && CPU.f16c? && (exact || n >= 4)
        yield "f16c_128"
        SIMD::HalfFloatDetail.fp16_to_f32_f16c_128(dptr, sptr, n)
      else
        to_f32_scalar_loop(dptr, sptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.fp16_to_f32_neon(dptr, sptr, n)
      else
        to_f32_scalar_loop(dptr, sptr, n)
      end
    {% else %}
      to_f32_scalar_loop(dptr, sptr, n)
    {% end %}
  end

  def self.from_f32(dst : Slice(UInt16), src : Slice(Float32), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if dst.size < 0 || src.size < 0
    raise ArgumentError.new("length mismatch") if dst.size != src.size
    SIMD::Validation.validate_writable!(dst)
    raise ArgumentError.new("overlapping destination and source are not supported") if SIMD::Validation.regions_overlap?(dst, src)
    n = dst.size
    return if n == 0

    dptr = dst.to_unsafe
    sptr = src.to_unsafe

    return from_f32_traced(dptr, sptr, n, backend) if CPU.trace?
    from_f32_by_tier(dptr, sptr, n, backend) { }
  end

  # `from_f32` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.from_f32_traced(dptr : Pointer(UInt16), sptr : Pointer(Float32), n : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    from_f32_by_tier(dptr, sptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("FP16.from_f32", n, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.from_f32_by_tier(dptr : Pointer(UInt16), sptr : Pointer(Float32), n : Int32, backend : SIMD::Backend, &) : Nil
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512? && (exact || n >= 16)
        yield "avx512"
        SIMD::HalfFloatDetail.fp16_from_f32_avx512(dptr, sptr, n)
      elsif t >= 3 && CPU.f16c_avx2? && (exact || n >= 8)
        yield "avx2_f16c"
        SIMD::HalfFloatDetail.fp16_from_f32_avx2_f16c(dptr, sptr, n)
      elsif t >= 3 && CPU.f16c? && (exact || n >= 4)
        yield "f16c_128"
        SIMD::HalfFloatDetail.fp16_from_f32_f16c_128(dptr, sptr, n)
      else
        from_f32_scalar_loop(dptr, sptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.fp16_from_f32_neon(dptr, sptr, n)
      else
        from_f32_scalar_loop(dptr, sptr, n)
      end
    {% else %}
      from_f32_scalar_loop(dptr, sptr, n)
    {% end %}
  end

  def self.dot_f32(a : Slice(UInt16), b : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Float32
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    n = a.size
    return 0.0_f32 if n == 0

    aptr = a.to_unsafe
    bptr = b.to_unsafe

    return dot_f32_traced(aptr, bptr, n, backend) if CPU.trace?
    dot_f32_by_tier(aptr, bptr, n, backend) { }
  end

  # `dot_f32` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.dot_f32_traced(aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Float32
    ran = "scalar"
    result = dot_f32_by_tier(aptr, bptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("FP16.dot_f32", n, backend, ran)
    result
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.dot_f32_by_tier(aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Float32
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512? && (exact || n >= 16)
        yield "avx512"
        SIMD::HalfFloatDetail.fp16_dot_f32_avx512(aptr, bptr, n)
      elsif t >= 3 && CPU.f16c_fma? && (exact || n >= 8)
        yield "avx2_f16c_fma"
        SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma(aptr, bptr, n)
      elsif t >= 3 && CPU.f16c_avx2? && (exact || n >= 8)
        yield "avx2_f16c"
        SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c(aptr, bptr, n)
      else
        dot_f32_scalar_loop(aptr, bptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.fp16_dot_f32_neon(aptr, bptr, n)
      else
        dot_f32_scalar_loop(aptr, bptr, n)
      end
    {% else %}
      dot_f32_scalar_loop(aptr, bptr, n)
    {% end %}
  end

  def self.l2_squared_f32(a : Slice(UInt16), b : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Float32
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    n = a.size
    return 0.0_f32 if n == 0

    aptr = a.to_unsafe
    bptr = b.to_unsafe

    return l2_squared_f32_traced(aptr, bptr, n, backend) if CPU.trace?
    l2_squared_f32_by_tier(aptr, bptr, n, backend) { }
  end

  # `l2_squared_f32` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.l2_squared_f32_traced(aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Float32
    ran = "scalar"
    result = l2_squared_f32_by_tier(aptr, bptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("FP16.l2_squared_f32", n, backend, ran)
    result
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.l2_squared_f32_by_tier(aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Float32
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512? && (exact || n >= 16)
        yield "avx512"
        SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx512(aptr, bptr, n)
      elsif t >= 3 && CPU.f16c_fma? && (exact || n >= 8)
        yield "avx2_f16c_fma"
        SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_fma(aptr, bptr, n)
      elsif t >= 3 && CPU.f16c_avx2? && (exact || n >= 8)
        yield "avx2_f16c"
        SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c(aptr, bptr, n)
      else
        l2_squared_f32_scalar_loop(aptr, bptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.fp16_l2_squared_f32_neon(aptr, bptr, n)
      else
        l2_squared_f32_scalar_loop(aptr, bptr, n)
      end
    {% else %}
      l2_squared_f32_scalar_loop(aptr, bptr, n)
    {% end %}
  end

  private def self.to_f32_scalar_loop(dst : Pointer(Float32), src : Pointer(UInt16), n : Int32) : Nil
    i = 0
    while i < n
      dst[i] = to_f32_scalar(src[i])
      i += 1
    end
  end

  private def self.from_f32_scalar_loop(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    i = 0
    while i < n
      dst[i] = from_f32_scalar(src[i])
      i += 1
    end
  end

  private def self.dot_f32_scalar_loop(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    acc = 0.0_f32
    i = 0
    while i < n
      acc += to_f32_scalar(a[i]) * to_f32_scalar(b[i])
      i += 1
    end
    acc
  end

  private def self.l2_squared_f32_scalar_loop(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    acc = 0.0_f32
    i = 0
    while i < n
      diff = to_f32_scalar(a[i]) - to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  private def self.validate_binary!(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), backend : SIMD::Backend) : Nil
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if dst.size < 0 || a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if dst.size != a.size || a.size != b.size
    SIMD::Validation.validate_writable!(dst)
    if dst.to_unsafe != a.to_unsafe && SIMD::Validation.regions_overlap?(dst, a)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
    if dst.to_unsafe != b.to_unsafe && SIMD::Validation.regions_overlap?(dst, b)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
  end

  private def self.validate_ternary!(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), c : Slice(UInt16), backend : SIMD::Backend) : Nil
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if dst.size < 0 || a.size < 0 || b.size < 0 || c.size < 0
    raise ArgumentError.new("length mismatch") if dst.size != a.size || a.size != b.size || b.size != c.size
    SIMD::Validation.validate_writable!(dst)
    if dst.to_unsafe != a.to_unsafe && SIMD::Validation.regions_overlap?(dst, a)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
    if dst.to_unsafe != b.to_unsafe && SIMD::Validation.regions_overlap?(dst, b)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
    if dst.to_unsafe != c.to_unsafe && SIMD::Validation.regions_overlap?(dst, c)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
  end

  def self.add(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_binary!(dst, a, b, backend)
    n = dst.size
    return if n == 0

    dptr = dst.to_unsafe
    aptr = a.to_unsafe
    bptr = b.to_unsafe

    return add_traced(dptr, aptr, bptr, n, backend) if CPU.trace?
    add_by_tier(dptr, aptr, bptr, n, backend) { }
  end

  # `add` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.add_traced(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    add_by_tier(dptr, aptr, bptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("FP16.add", n, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.add_by_tier(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Nil
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_fp16? && (exact || n >= 32)
        yield "avx512fp16"
        SIMD::HalfFloatDetail.fp16_add_avx512fp16(dptr, aptr, bptr, n)
      elsif t >= 3 && CPU.f16c_avx2? && (exact || n >= 8)
        yield "avx2_f16c"
        SIMD::HalfFloatDetail.fp16_add_avx2_f16c(dptr, aptr, bptr, n)
      elsif t >= 3 && CPU.f16c? && (exact || n >= 4)
        yield "f16c_128"
        SIMD::HalfFloatDetail.fp16_add_f16c_128(dptr, aptr, bptr, n)
      else
        add_scalar_loop(dptr, aptr, bptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.fp16_add_neon(dptr, aptr, bptr, n)
      else
        add_scalar_loop(dptr, aptr, bptr, n)
      end
    {% else %}
      add_scalar_loop(dptr, aptr, bptr, n)
    {% end %}
  end

  def self.sub(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_binary!(dst, a, b, backend)
    n = dst.size
    return if n == 0

    dptr = dst.to_unsafe
    aptr = a.to_unsafe
    bptr = b.to_unsafe

    return sub_traced(dptr, aptr, bptr, n, backend) if CPU.trace?
    sub_by_tier(dptr, aptr, bptr, n, backend) { }
  end

  # `sub` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.sub_traced(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    sub_by_tier(dptr, aptr, bptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("FP16.sub", n, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.sub_by_tier(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Nil
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_fp16? && (exact || n >= 32)
        yield "avx512fp16"
        SIMD::HalfFloatDetail.fp16_sub_avx512fp16(dptr, aptr, bptr, n)
      elsif t >= 3 && CPU.f16c_avx2? && (exact || n >= 8)
        yield "avx2_f16c"
        SIMD::HalfFloatDetail.fp16_sub_avx2_f16c(dptr, aptr, bptr, n)
      elsif t >= 3 && CPU.f16c? && (exact || n >= 4)
        yield "f16c_128"
        SIMD::HalfFloatDetail.fp16_sub_f16c_128(dptr, aptr, bptr, n)
      else
        sub_scalar_loop(dptr, aptr, bptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.fp16_sub_neon(dptr, aptr, bptr, n)
      else
        sub_scalar_loop(dptr, aptr, bptr, n)
      end
    {% else %}
      sub_scalar_loop(dptr, aptr, bptr, n)
    {% end %}
  end

  def self.mul(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_binary!(dst, a, b, backend)
    n = dst.size
    return if n == 0

    dptr = dst.to_unsafe
    aptr = a.to_unsafe
    bptr = b.to_unsafe

    return mul_traced(dptr, aptr, bptr, n, backend) if CPU.trace?
    mul_by_tier(dptr, aptr, bptr, n, backend) { }
  end

  # `mul` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.mul_traced(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    mul_by_tier(dptr, aptr, bptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("FP16.mul", n, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.mul_by_tier(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Nil
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_fp16? && (exact || n >= 32)
        yield "avx512fp16"
        SIMD::HalfFloatDetail.fp16_mul_avx512fp16(dptr, aptr, bptr, n)
      elsif t >= 3 && CPU.f16c_avx2? && (exact || n >= 8)
        yield "avx2_f16c"
        SIMD::HalfFloatDetail.fp16_mul_avx2_f16c(dptr, aptr, bptr, n)
      elsif t >= 3 && CPU.f16c? && (exact || n >= 4)
        yield "f16c_128"
        SIMD::HalfFloatDetail.fp16_mul_f16c_128(dptr, aptr, bptr, n)
      else
        mul_scalar_loop(dptr, aptr, bptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.fp16_mul_neon(dptr, aptr, bptr, n)
      else
        mul_scalar_loop(dptr, aptr, bptr, n)
      end
    {% else %}
      mul_scalar_loop(dptr, aptr, bptr, n)
    {% end %}
  end

  def self.div(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_binary!(dst, a, b, backend)
    n = dst.size
    return if n == 0

    dptr = dst.to_unsafe
    aptr = a.to_unsafe
    bptr = b.to_unsafe

    return div_traced(dptr, aptr, bptr, n, backend) if CPU.trace?
    div_by_tier(dptr, aptr, bptr, n, backend) { }
  end

  # `div` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.div_traced(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    div_by_tier(dptr, aptr, bptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("FP16.div", n, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.div_by_tier(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Nil
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_fp16? && (exact || n >= 32)
        yield "avx512fp16"
        SIMD::HalfFloatDetail.fp16_div_avx512fp16(dptr, aptr, bptr, n)
      elsif t >= 3 && CPU.f16c_avx2? && (exact || n >= 8)
        yield "avx2_f16c"
        SIMD::HalfFloatDetail.fp16_div_avx2_f16c(dptr, aptr, bptr, n)
      elsif t >= 3 && CPU.f16c? && (exact || n >= 4)
        yield "f16c_128"
        SIMD::HalfFloatDetail.fp16_div_f16c_128(dptr, aptr, bptr, n)
      else
        div_scalar_loop(dptr, aptr, bptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.fp16_div_neon(dptr, aptr, bptr, n)
      else
        div_scalar_loop(dptr, aptr, bptr, n)
      end
    {% else %}
      div_scalar_loop(dptr, aptr, bptr, n)
    {% end %}
  end

  def self.fma(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), c : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_ternary!(dst, a, b, c, backend)
    n = dst.size
    return if n == 0

    dptr = dst.to_unsafe
    aptr = a.to_unsafe
    bptr = b.to_unsafe
    cptr = c.to_unsafe

    return fma_traced(dptr, aptr, bptr, cptr, n, backend) if CPU.trace?
    fma_by_tier(dptr, aptr, bptr, cptr, n, backend) { }
  end

  # `fma` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.fma_traced(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), cptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    fma_by_tier(dptr, aptr, bptr, cptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("FP16.fma", n, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.fma_by_tier(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), cptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Nil
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_fp16? && (exact || n >= 32)
        yield "avx512fp16"
        SIMD::HalfFloatDetail.fp16_fma_avx512fp16(dptr, aptr, bptr, cptr, n)
      elsif t >= 3 && CPU.f16c_fma? && (exact || n >= 8)
        yield "avx2_f16c_fma"
        SIMD::HalfFloatDetail.fp16_fma_avx2_f16c_fma(dptr, aptr, bptr, cptr, n)
      elsif t >= 3 && CPU.f16c_avx2? && (exact || n >= 8)
        yield "avx2_f16c"
        SIMD::HalfFloatDetail.fp16_fma_avx2_f16c(dptr, aptr, bptr, cptr, n)
      elsif t >= 3 && CPU.f16c? && (exact || n >= 4)
        yield "f16c_128"
        SIMD::HalfFloatDetail.fp16_fma_f16c_128(dptr, aptr, bptr, cptr, n)
      else
        fma_scalar_loop(dptr, aptr, bptr, cptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.fp16_fma_neon(dptr, aptr, bptr, cptr, n)
      else
        fma_scalar_loop(dptr, aptr, bptr, cptr, n)
      end
    {% else %}
      fma_scalar_loop(dptr, aptr, bptr, cptr, n)
    {% end %}
  end

  private def self.add_scalar_loop(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    i = 0
    while i < n
      dst[i] = from_f32_scalar(to_f32_scalar(a[i]) + to_f32_scalar(b[i]))
      i += 1
    end
  end

  private def self.sub_scalar_loop(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    i = 0
    while i < n
      dst[i] = from_f32_scalar(to_f32_scalar(a[i]) - to_f32_scalar(b[i]))
      i += 1
    end
  end

  private def self.mul_scalar_loop(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    i = 0
    while i < n
      dst[i] = from_f32_scalar(to_f32_scalar(a[i]) * to_f32_scalar(b[i]))
      i += 1
    end
  end

  private def self.div_scalar_loop(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    i = 0
    while i < n
      dst[i] = from_f32_scalar(to_f32_scalar(a[i]) / to_f32_scalar(b[i]))
      i += 1
    end
  end

  private def self.fma_scalar_loop(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), c : Pointer(UInt16), n : Int32) : Nil
    i = 0
    while i < n
      dst[i] = SIMD::HalfFloatDetail.fp16_fma_scalar(a[i], b[i], c[i])
      i += 1
    end
  end
end

# :nodoc:
module SIMD::HalfFloatDetail
  # Float64 -> IEEE 754 binary16 RNE conversion (avoids F64->F32 double rounding in scalar FMA).
  def self.fp16_from_f64_scalar(v : Float64) : UInt16
    u = v.unsafe_as(UInt64)
    sign = ((u >> 48) & 0x8000_u64).to_u16
    exp = ((u >> 52) & 0x7FF_u64).to_i32
    frac = u & 0x000F_FFFF_FFFF_FFFF_u64

    if exp == 2047
      return sign | 0x7C00_u16 if frac == 0_u64
      return sign | 0x7E00_u16 | (frac >> 42).to_u16
    end

    unbiased = exp - 1023
    return sign | 0x7C00_u16 if unbiased > 15
    return sign if unbiased < -25

    if unbiased < -14
      sig = 0x0010_0000_0000_0000_u64 | frac
      shift = (-14 - unbiased) + 42
      round_bit = 1_u64 << (shift - 1)
      mant = sig >> shift
      rem = sig & ((1_u64 << shift) - 1_u64)
      if rem > round_bit || (rem == round_bit && (mant & 1_u64) != 0_u64)
        mant &+= 1_u64
      end
      return sign | mant.to_u16
    end

    half_exp = (unbiased + 15).to_u64
    mant = frac >> 42
    rem = frac & 0x03FF_FFFF_FFFF_u64
    if rem > 0x0200_0000_0000_u64 || (rem == 0x0200_0000_0000_u64 && (mant & 1_u64) != 0_u64)
      mant &+= 1_u64
      if mant == 0x0400_u64
        mant = 0_u64
        half_exp &+= 1_u64
      end
    end
    return sign | 0x7C00_u16 if half_exp >= 31_u64
    sign | (half_exp << 10).to_u16 | mant.to_u16
  end

  def self.fp16_fma_scalar(a : UInt16, b : UInt16, c : UInt16) : UInt16
    af = SIMD::FP16.to_f32_scalar(a).to_f64
    bf = SIMD::FP16.to_f32_scalar(b).to_f64
    cf = SIMD::FP16.to_f32_scalar(c).to_f64
    fp16_from_f64_scalar(af * bf + cf)
  end

  def self.bf16_fma_scalar(a : UInt16, b : UInt16, c : UInt16) : UInt16
    af = SIMD::BF16.to_f32_scalar(a).to_f64
    bf = SIMD::BF16.to_f32_scalar(b).to_f64
    cf = SIMD::BF16.to_f32_scalar(c).to_f64
    SIMD::BF16.from_f32_scalar((af * bf + cf).to_f32!)
  end
end

module SIMD::BF16
  # BFloat16 -> Float32 exact bit-shift scalar oracle.
  def self.to_f32_scalar(h : UInt16) : Float32
    (h.to_u32 << 16).unsafe_as(Float32)
  end

  # :nodoc:
  # BFloat16 -> Float32 with DAZ (Denormals Are Zero) for `dot_f32` parity with `vdpbf16ps`/`bfdot`.
  def self.to_f32_daz_scalar(h : UInt16) : Float32
    return 0.0_f32 if (h & 0x7F80_u16) == 0_u16
    (h.to_u32 << 16).unsafe_as(Float32)
  end

  # Float32 -> BFloat16 scalar oracle (FTZ on F32 subnormals, RNE and NaN quieting).
  # Matches Intel `vcvtneps2bf16` bit-for-bit. ARM `bfcvtn` flushes only when FPCR.FZ is set,
  # so the native AArch64 kernel pre-flushes subnormal inputs to match.
  def self.from_f32_scalar(v : Float32) : UInt16
    u = v.unsafe_as(UInt32)
    return ((u >> 16) & 0x8000_u32).to_u16 if (u & 0x7F80_0000_u32) == 0_u32
    return ((u >> 16) | 0x0040_u32).to_u16 if (u & 0x7FFF_FFFF_u32) > 0x7F80_0000_u32
    rounding_bias = 0x7FFF_u32 &+ ((u >> 16) & 1_u32)
    ((u &+ rounding_bias) >> 16).to_u16
  end

  def self.to_f32(dst : Slice(Float32), src : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if dst.size < 0 || src.size < 0
    raise ArgumentError.new("length mismatch") if dst.size != src.size
    SIMD::Validation.validate_writable!(dst)
    raise ArgumentError.new("overlapping destination and source are not supported") if SIMD::Validation.regions_overlap?(dst, src)
    n = dst.size
    return if n == 0

    dptr = dst.to_unsafe
    sptr = src.to_unsafe

    return to_f32_traced(dptr, sptr, n, backend) if CPU.trace?
    to_f32_by_tier(dptr, sptr, n, backend) { }
  end

  # `to_f32` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.to_f32_traced(dptr : Pointer(Float32), sptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    to_f32_by_tier(dptr, sptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("BF16.to_f32", n, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.to_f32_by_tier(dptr : Pointer(Float32), sptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Nil
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512? && (exact || n >= 16)
        yield "avx512"
        SIMD::HalfFloatDetail.bf16_to_f32_avx512(dptr, sptr, n)
      elsif t >= 3 && CPU.supported?(SIMD::Backend::AVX2) && (exact || n >= 8)
        yield "avx2"
        SIMD::HalfFloatDetail.bf16_to_f32_avx2(dptr, sptr, n)
      elsif t >= 1 && CPU.supported?(SIMD::Backend::SSE2) && (exact || n >= 4)
        yield "sse2"
        SIMD::HalfFloatDetail.bf16_to_f32_sse2(dptr, sptr, n)
      else
        to_f32_scalar_loop(dptr, sptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.bf16_to_f32_neon(dptr, sptr, n)
      else
        to_f32_scalar_loop(dptr, sptr, n)
      end
    {% else %}
      to_f32_scalar_loop(dptr, sptr, n)
    {% end %}
  end

  def self.from_f32(dst : Slice(UInt16), src : Slice(Float32), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if dst.size < 0 || src.size < 0
    raise ArgumentError.new("length mismatch") if dst.size != src.size
    SIMD::Validation.validate_writable!(dst)
    raise ArgumentError.new("overlapping destination and source are not supported") if SIMD::Validation.regions_overlap?(dst, src)
    n = dst.size
    return if n == 0

    dptr = dst.to_unsafe
    sptr = src.to_unsafe

    return from_f32_traced(dptr, sptr, n, backend) if CPU.trace?
    from_f32_by_tier(dptr, sptr, n, backend) { }
  end

  # `from_f32` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.from_f32_traced(dptr : Pointer(UInt16), sptr : Pointer(Float32), n : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    from_f32_by_tier(dptr, sptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("BF16.from_f32", n, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.from_f32_by_tier(dptr : Pointer(UInt16), sptr : Pointer(Float32), n : Int32, backend : SIMD::Backend, &) : Nil
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_bf16? && (exact || n >= 16)
        yield "avx512bf16"
        SIMD::HalfFloatDetail.bf16_from_f32_avx512bf16(dptr, sptr, n)
      elsif t >= 3 && CPU.supported?(SIMD::Backend::AVX2) && (exact || n >= 8)
        yield "avx2"
        SIMD::HalfFloatDetail.bf16_from_f32_avx2(dptr, sptr, n)
      elsif t >= 1 && CPU.supported?(SIMD::Backend::SSE2) && (exact || n >= 4)
        yield "sse2"
        SIMD::HalfFloatDetail.bf16_from_f32_sse2(dptr, sptr, n)
      else
        from_f32_scalar_loop(dptr, sptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.arm_bf16? && (exact || n >= 8)
        yield "bf16"
        SIMD::HalfFloatDetail.bf16_from_f32_bf16(dptr, sptr, n)
      elsif t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.bf16_from_f32_neon(dptr, sptr, n)
      else
        from_f32_scalar_loop(dptr, sptr, n)
      end
    {% else %}
      from_f32_scalar_loop(dptr, sptr, n)
    {% end %}
  end

  # Computes F32-accumulated dot product over BFloat16 buffers with hardware-aligned
  # DAZ (Denormals Are Zero) semantics on BF16 subnormal inputs across all backends.
  def self.dot_f32(a : Slice(UInt16), b : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Float32
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    n = a.size
    return 0.0_f32 if n == 0

    aptr = a.to_unsafe
    bptr = b.to_unsafe

    return dot_f32_traced(aptr, bptr, n, backend) if CPU.trace?
    dot_f32_by_tier(aptr, bptr, n, backend) { }
  end

  # `dot_f32` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.dot_f32_traced(aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Float32
    ran = "scalar"
    result = dot_f32_by_tier(aptr, bptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("BF16.dot_f32", n, backend, ran)
    result
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.dot_f32_by_tier(aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Float32
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_bf16? && (exact || n >= 32)
        yield "avx512bf16"
        SIMD::HalfFloatDetail.bf16_dot_f32_avx512bf16(aptr, bptr, n)
      elsif t >= 3 && CPU.fma? && (exact || n >= 8)
        yield "avx2_fma"
        SIMD::HalfFloatDetail.bf16_dot_f32_avx2_fma(aptr, bptr, n)
      elsif t >= 3 && CPU.supported?(SIMD::Backend::AVX2) && (exact || n >= 8)
        yield "avx2"
        SIMD::HalfFloatDetail.bf16_dot_f32_avx2(aptr, bptr, n)
      elsif t >= 1 && CPU.supported?(SIMD::Backend::SSE2) && (exact || n >= 4)
        yield "sse2"
        SIMD::HalfFloatDetail.bf16_dot_f32_sse2(aptr, bptr, n)
      else
        dot_f32_scalar_loop(aptr, bptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.arm_bf16? && (exact || n >= 8)
        yield "bf16"
        SIMD::HalfFloatDetail.bf16_dot_f32_bf16(aptr, bptr, n)
      elsif t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.bf16_dot_f32_neon(aptr, bptr, n)
      else
        dot_f32_scalar_loop(aptr, bptr, n)
      end
    {% else %}
      dot_f32_scalar_loop(aptr, bptr, n)
    {% end %}
  end

  def self.l2_squared_f32(a : Slice(UInt16), b : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Float32
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    n = a.size
    return 0.0_f32 if n == 0

    aptr = a.to_unsafe
    bptr = b.to_unsafe

    return l2_squared_f32_traced(aptr, bptr, n, backend) if CPU.trace?
    l2_squared_f32_by_tier(aptr, bptr, n, backend) { }
  end

  # `l2_squared_f32` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.l2_squared_f32_traced(aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Float32
    ran = "scalar"
    result = l2_squared_f32_by_tier(aptr, bptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("BF16.l2_squared_f32", n, backend, ran)
    result
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.l2_squared_f32_by_tier(aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Float32
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512? && (exact || n >= 16)
        yield "avx512"
        SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx512(aptr, bptr, n)
      elsif t >= 3 && CPU.fma? && (exact || n >= 8)
        yield "avx2_fma"
        SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx2_fma(aptr, bptr, n)
      elsif t >= 3 && CPU.supported?(SIMD::Backend::AVX2) && (exact || n >= 8)
        yield "avx2"
        SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx2(aptr, bptr, n)
      elsif t >= 1 && CPU.supported?(SIMD::Backend::SSE2) && (exact || n >= 4)
        yield "sse2"
        SIMD::HalfFloatDetail.bf16_l2_squared_f32_sse2(aptr, bptr, n)
      else
        l2_squared_f32_scalar_loop(aptr, bptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.bf16_l2_squared_f32_neon(aptr, bptr, n)
      else
        l2_squared_f32_scalar_loop(aptr, bptr, n)
      end
    {% else %}
      l2_squared_f32_scalar_loop(aptr, bptr, n)
    {% end %}
  end

  private def self.to_f32_scalar_loop(dst : Pointer(Float32), src : Pointer(UInt16), n : Int32) : Nil
    i = 0
    while i < n
      dst[i] = to_f32_scalar(src[i])
      i += 1
    end
  end

  private def self.from_f32_scalar_loop(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    i = 0
    while i < n
      dst[i] = from_f32_scalar(src[i])
      i += 1
    end
  end

  private def self.dot_f32_scalar_loop(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    acc = 0.0_f32
    i = 0
    while i < n
      acc += to_f32_daz_scalar(a[i]) * to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  private def self.l2_squared_f32_scalar_loop(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    acc = 0.0_f32
    i = 0
    while i < n
      diff = to_f32_scalar(a[i]) - to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  private def self.validate_binary!(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), backend : SIMD::Backend) : Nil
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if dst.size < 0 || a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if dst.size != a.size || a.size != b.size
    SIMD::Validation.validate_writable!(dst)
    if dst.to_unsafe != a.to_unsafe && SIMD::Validation.regions_overlap?(dst, a)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
    if dst.to_unsafe != b.to_unsafe && SIMD::Validation.regions_overlap?(dst, b)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
  end

  private def self.validate_ternary!(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), c : Slice(UInt16), backend : SIMD::Backend) : Nil
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if dst.size < 0 || a.size < 0 || b.size < 0 || c.size < 0
    raise ArgumentError.new("length mismatch") if dst.size != a.size || a.size != b.size || b.size != c.size
    SIMD::Validation.validate_writable!(dst)
    if dst.to_unsafe != a.to_unsafe && SIMD::Validation.regions_overlap?(dst, a)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
    if dst.to_unsafe != b.to_unsafe && SIMD::Validation.regions_overlap?(dst, b)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
    if dst.to_unsafe != c.to_unsafe && SIMD::Validation.regions_overlap?(dst, c)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
  end

  def self.add(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_binary!(dst, a, b, backend)
    n = dst.size
    return if n == 0

    dptr = dst.to_unsafe
    aptr = a.to_unsafe
    bptr = b.to_unsafe

    return add_traced(dptr, aptr, bptr, n, backend) if CPU.trace?
    add_by_tier(dptr, aptr, bptr, n, backend) { }
  end

  # `add` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.add_traced(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    add_by_tier(dptr, aptr, bptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("BF16.add", n, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.add_by_tier(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Nil
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_bf16? && (exact || n >= 16)
        yield "avx512bf16"
        SIMD::HalfFloatDetail.bf16_add_avx512bf16(dptr, aptr, bptr, n)
      elsif t >= 3 && CPU.supported?(SIMD::Backend::AVX2) && (exact || n >= 8)
        yield "avx2"
        SIMD::HalfFloatDetail.bf16_add_avx2(dptr, aptr, bptr, n)
      elsif t >= 1 && CPU.supported?(SIMD::Backend::SSE2) && (exact || n >= 4)
        yield "sse2"
        SIMD::HalfFloatDetail.bf16_add_sse2(dptr, aptr, bptr, n)
      else
        add_scalar_loop(dptr, aptr, bptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.bf16_add_neon(dptr, aptr, bptr, n)
      else
        add_scalar_loop(dptr, aptr, bptr, n)
      end
    {% else %}
      add_scalar_loop(dptr, aptr, bptr, n)
    {% end %}
  end

  def self.sub(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_binary!(dst, a, b, backend)
    n = dst.size
    return if n == 0

    dptr = dst.to_unsafe
    aptr = a.to_unsafe
    bptr = b.to_unsafe

    return sub_traced(dptr, aptr, bptr, n, backend) if CPU.trace?
    sub_by_tier(dptr, aptr, bptr, n, backend) { }
  end

  # `sub` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.sub_traced(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    sub_by_tier(dptr, aptr, bptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("BF16.sub", n, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.sub_by_tier(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Nil
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_bf16? && (exact || n >= 16)
        yield "avx512bf16"
        SIMD::HalfFloatDetail.bf16_sub_avx512bf16(dptr, aptr, bptr, n)
      elsif t >= 3 && CPU.supported?(SIMD::Backend::AVX2) && (exact || n >= 8)
        yield "avx2"
        SIMD::HalfFloatDetail.bf16_sub_avx2(dptr, aptr, bptr, n)
      elsif t >= 1 && CPU.supported?(SIMD::Backend::SSE2) && (exact || n >= 4)
        yield "sse2"
        SIMD::HalfFloatDetail.bf16_sub_sse2(dptr, aptr, bptr, n)
      else
        sub_scalar_loop(dptr, aptr, bptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.bf16_sub_neon(dptr, aptr, bptr, n)
      else
        sub_scalar_loop(dptr, aptr, bptr, n)
      end
    {% else %}
      sub_scalar_loop(dptr, aptr, bptr, n)
    {% end %}
  end

  def self.mul(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_binary!(dst, a, b, backend)
    n = dst.size
    return if n == 0

    dptr = dst.to_unsafe
    aptr = a.to_unsafe
    bptr = b.to_unsafe

    return mul_traced(dptr, aptr, bptr, n, backend) if CPU.trace?
    mul_by_tier(dptr, aptr, bptr, n, backend) { }
  end

  # `mul` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.mul_traced(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    mul_by_tier(dptr, aptr, bptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("BF16.mul", n, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.mul_by_tier(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Nil
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_bf16? && (exact || n >= 16)
        yield "avx512bf16"
        SIMD::HalfFloatDetail.bf16_mul_avx512bf16(dptr, aptr, bptr, n)
      elsif t >= 3 && CPU.supported?(SIMD::Backend::AVX2) && (exact || n >= 8)
        yield "avx2"
        SIMD::HalfFloatDetail.bf16_mul_avx2(dptr, aptr, bptr, n)
      elsif t >= 1 && CPU.supported?(SIMD::Backend::SSE2) && (exact || n >= 4)
        yield "sse2"
        SIMD::HalfFloatDetail.bf16_mul_sse2(dptr, aptr, bptr, n)
      else
        mul_scalar_loop(dptr, aptr, bptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.bf16_mul_neon(dptr, aptr, bptr, n)
      else
        mul_scalar_loop(dptr, aptr, bptr, n)
      end
    {% else %}
      mul_scalar_loop(dptr, aptr, bptr, n)
    {% end %}
  end

  def self.div(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_binary!(dst, a, b, backend)
    n = dst.size
    return if n == 0

    dptr = dst.to_unsafe
    aptr = a.to_unsafe
    bptr = b.to_unsafe

    return div_traced(dptr, aptr, bptr, n, backend) if CPU.trace?
    div_by_tier(dptr, aptr, bptr, n, backend) { }
  end

  # `div` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.div_traced(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    div_by_tier(dptr, aptr, bptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("BF16.div", n, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.div_by_tier(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Nil
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_bf16? && (exact || n >= 16)
        yield "avx512bf16"
        SIMD::HalfFloatDetail.bf16_div_avx512bf16(dptr, aptr, bptr, n)
      elsif t >= 3 && CPU.supported?(SIMD::Backend::AVX2) && (exact || n >= 8)
        yield "avx2"
        SIMD::HalfFloatDetail.bf16_div_avx2(dptr, aptr, bptr, n)
      elsif t >= 1 && CPU.supported?(SIMD::Backend::SSE2) && (exact || n >= 4)
        yield "sse2"
        SIMD::HalfFloatDetail.bf16_div_sse2(dptr, aptr, bptr, n)
      else
        div_scalar_loop(dptr, aptr, bptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.bf16_div_neon(dptr, aptr, bptr, n)
      else
        div_scalar_loop(dptr, aptr, bptr, n)
      end
    {% else %}
      div_scalar_loop(dptr, aptr, bptr, n)
    {% end %}
  end

  def self.fma(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), c : Slice(UInt16), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_ternary!(dst, a, b, c, backend)
    n = dst.size
    return if n == 0

    dptr = dst.to_unsafe
    aptr = a.to_unsafe
    bptr = b.to_unsafe
    cptr = c.to_unsafe

    return fma_traced(dptr, aptr, bptr, cptr, n, backend) if CPU.trace?
    fma_by_tier(dptr, aptr, bptr, cptr, n, backend) { }
  end

  # `fma` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.fma_traced(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), cptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    fma_by_tier(dptr, aptr, bptr, cptr, n, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("BF16.fma", n, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one block
  # of the kernel's width, explicit backends at every length (docs/PLAN.md
  # D4). Yields the kernel's suffix first.
  private def self.fma_by_tier(dptr : Pointer(UInt16), aptr : Pointer(UInt16), bptr : Pointer(UInt16), cptr : Pointer(UInt16), n : Int32, backend : SIMD::Backend, &) : Nil
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_bf16? && (exact || n >= 16)
        yield "avx512bf16"
        SIMD::HalfFloatDetail.bf16_fma_avx512bf16(dptr, aptr, bptr, cptr, n)
      elsif t >= 3 && CPU.fma? && (exact || n >= 8)
        yield "avx2_fma"
        SIMD::HalfFloatDetail.bf16_fma_avx2_fma(dptr, aptr, bptr, cptr, n)
      elsif t >= 3 && CPU.supported?(SIMD::Backend::AVX2) && (exact || n >= 8)
        yield "avx2"
        SIMD::HalfFloatDetail.bf16_fma_avx2(dptr, aptr, bptr, cptr, n)
      elsif t >= 1 && CPU.supported?(SIMD::Backend::SSE2) && (exact || n >= 4)
        yield "sse2"
        SIMD::HalfFloatDetail.bf16_fma_sse2(dptr, aptr, bptr, cptr, n)
      else
        fma_scalar_loop(dptr, aptr, bptr, cptr, n)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(SIMD::Backend::NEON) && (exact || n >= 8)
        yield "neon"
        SIMD::HalfFloatDetail.bf16_fma_neon(dptr, aptr, bptr, cptr, n)
      else
        fma_scalar_loop(dptr, aptr, bptr, cptr, n)
      end
    {% else %}
      fma_scalar_loop(dptr, aptr, bptr, cptr, n)
    {% end %}
  end

  private def self.add_scalar_loop(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    i = 0
    while i < n
      dst[i] = from_f32_scalar(to_f32_scalar(a[i]) + to_f32_scalar(b[i]))
      i += 1
    end
  end

  private def self.sub_scalar_loop(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    i = 0
    while i < n
      dst[i] = from_f32_scalar(to_f32_scalar(a[i]) - to_f32_scalar(b[i]))
      i += 1
    end
  end

  private def self.mul_scalar_loop(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    i = 0
    while i < n
      dst[i] = from_f32_scalar(to_f32_scalar(a[i]) * to_f32_scalar(b[i]))
      i += 1
    end
  end

  private def self.div_scalar_loop(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    i = 0
    while i < n
      dst[i] = from_f32_scalar(to_f32_scalar(a[i]) / to_f32_scalar(b[i]))
      i += 1
    end
  end

  private def self.fma_scalar_loop(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), c : Pointer(UInt16), n : Int32) : Nil
    i = 0
    while i < n
      dst[i] = SIMD::HalfFloatDetail.bf16_fma_scalar(a[i], b[i], c[i])
      i += 1
    end
  end
end
