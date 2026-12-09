# Interleaved complex arithmetic (`SIMD::Complex`).
# Buffers are interleaved `Slice(Float32)` or `Slice(Float64)` of even length `2 * n`:
# `[re0, im0, re1, im1, ...]`.
#
# - Before any write: `CPU.validate!(backend)`, negative-length checks, `odd?` checks (before
#   the `dst.size` mismatch checks), `SIMD::Validation.validate_writable!(dst)` and aliasing checks.
# - D4 (docs/PLAN.md): every backend runs the best kernel at or below its tier, at every
#   length; there is no length policy, so an explicit backend differs from `Auto` only by its
#   tier. Explicit `AVX512` runs the AVX-512 kernels and `SVE` runs NEON's.
#   `SIMD_TRACE_DISPATCH=1` reports each call's kernel as `Complex.<op>` (docs/PLAN.md D8).
# - Explicit `Backend::SSE2` runs baseline SSE2, with no SSE3 instructions. The
#   `@[TargetFeature("+sse3")]` kernels (`addsubps`/`addsubpd`, gated on `CPU.ssse3?`) are tier
#   2, so `Auto` and explicit `SSE41` run them.
# - AVX2 `magnitude_sq_f32`/`f64` applies a single `vpermq $$0xD8` after `vaddps`/`vaddpd`.
# - Sign and index masks are module-level `StaticArray`s (no heap allocation). The kernels use
#   earlyclobber `"=&r"`, `vzeroupper` on every AVX2/AVX-512 exit path, Win64 `xmm6`–`xmm15`
#   clobbers and AAPCS64 caller-saved `v0`–`v7`.

require "./core"

{% if flag?(:x86_64) %}
  require "./backends/x86/complex"
  require "./backends/x86/sse2/complex"
  require "./backends/x86/avx2/complex"
  require "./backends/x86/avx512/complex"
{% elsif flag?(:aarch64) %}
  require "./backends/arm/neon/complex"
{% end %}

module SIMD::Scalar::Complex
  def self.mul_f32(dst : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Nil
    i = 0
    while i < len
      ar = a[i]
      ai = a[i + 1]
      br = b[i]
      bi = b[i + 1]
      dst[i] = ar * br - ai * bi
      dst[i + 1] = ar * bi + ai * br
      i += 2
    end
  end

  def self.mul_conj_f32(dst : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Nil
    i = 0
    while i < len
      ar = a[i]
      ai = a[i + 1]
      br = b[i]
      bi = b[i + 1]
      dst[i] = ar * br + ai * bi
      dst[i + 1] = ai * br - ar * bi
      i += 2
    end
  end

  def self.magnitude_sq_f32(dst : Pointer(Float32), a : Pointer(Float32), pairs : Int32) : Nil
    k = 0
    while k < pairs
      ar = a[k * 2]
      ai = a[k * 2 + 1]
      dst[k] = ar * ar + ai * ai
      k += 1
    end
  end

  def self.mul_f64(dst : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Nil
    i = 0
    while i < len
      ar = a[i]
      ai = a[i + 1]
      br = b[i]
      bi = b[i + 1]
      dst[i] = ar * br - ai * bi
      dst[i + 1] = ar * bi + ai * br
      i += 2
    end
  end

  def self.mul_conj_f64(dst : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Nil
    i = 0
    while i < len
      ar = a[i]
      ai = a[i + 1]
      br = b[i]
      bi = b[i + 1]
      dst[i] = ar * br + ai * bi
      dst[i + 1] = ai * br - ar * bi
      i += 2
    end
  end

  def self.magnitude_sq_f64(dst : Pointer(Float64), a : Pointer(Float64), pairs : Int32) : Nil
    k = 0
    while k < pairs
      ar = a[k * 2]
      ai = a[k * 2 + 1]
      dst[k] = ar * ar + ai * ai
      k += 1
    end
  end
end

# Interleaved complex arithmetic (`[re_0, im_0, re_1, im_1, ...]`).
#
# FMA tiers (`AVX2+FMA`, `AVX-512`, `NEON`) contract
# multiply-add/sub operations, so overflow-canceling inputs (e.g. `1e20_f32`,
# `1e160_f64`) may return `±Inf` instead of `NaN` and exact subnormal
# cancellation in `mul_conj` may return `-0.0` instead of `+0.0`.
module SIMD::Complex
  # Validation order for binary complex ops (`mul`, `mul_conj`), all before any write:
  # 1. `CPU.validate!(backend)`
  # 2. negative-length checks, then `validate_writable!(dst)`
  # 3. `odd?` checks on all complex slices
  # 4. length-match check
  # 5. aliasing check (exact in-place `dst == a`, `dst == b`, `dst == a == b` and arbitrary `a`/`b`
  #    overlap allowed; partial `dst` overlap raises).
  private def self.validate_binary!(dst : Slice(T), a : Slice(T), b : Slice(T), backend : SIMD::Backend) : Nil forall T
    SIMD::CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if dst.size < 0 || a.size < 0 || b.size < 0
    SIMD::Validation.validate_writable!(dst)
    if dst.size.odd? || a.size.odd? || b.size.odd?
      raise ArgumentError.new("interleaved complex slice must have even length")
    end
    raise ArgumentError.new("length mismatch") if dst.size != a.size || a.size != b.size
    if dst.to_unsafe != a.to_unsafe && SIMD::Validation.regions_overlap?(dst, a)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
    if dst.to_unsafe != b.to_unsafe && SIMD::Validation.regions_overlap?(dst, b)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
  end

  # Validation order for `magnitude_sq`, all before any write:
  # 1. `CPU.validate!(backend)`
  # 2. negative-length checks, then `validate_writable!(dst)`
  # 3. `a.size.odd?` before `dst.size != a.size // 2`
  # 4. `dst.size != a.size // 2`
  # 5. reject any overlap between `dst` and `a`.
  private def self.validate_magnitude_sq!(dst : Slice(T), a : Slice(T), backend : SIMD::Backend) : Nil forall T
    SIMD::CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if dst.size < 0 || a.size < 0
    SIMD::Validation.validate_writable!(dst)
    raise ArgumentError.new("interleaved complex slice must have even length") if a.size.odd?
    raise ArgumentError.new("length mismatch") if dst.size != a.size // 2
    if SIMD::Validation.regions_overlap?(dst, a)
      raise ArgumentError.new("overlapping destination and source are not supported")
    end
  end

  # Interleaved complex multiplication:
  # `(a_r + i a_i) * (b_r + i b_i) = (a_r b_r - a_i b_i) + i(a_r b_i + a_i b_r)`.
  # FMA tiers (`AVX2+FMA`, `AVX-512`, `NEON`) contract multiply-add/sub, so
  # overflow-canceling inputs (e.g. `1e20_f32`) may return `±Inf` instead of `NaN`.
  def self.mul_f32(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_binary!(dst, a, b, backend)
    return if dst.empty?

    dst_ptr = dst.to_unsafe
    a_ptr = a.to_unsafe
    b_ptr = b.to_unsafe
    len = dst.size

    return mul_f32_traced(dst_ptr, a_ptr, b_ptr, len, backend) if SIMD::CPU.trace?
    mul_f32_by_tier(dst_ptr, a_ptr, b_ptr, len, backend) { }
  end

  # `mul_f32` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.mul_f32_traced(dst_ptr : Pointer(Float32), a_ptr : Pointer(Float32), b_ptr : Pointer(Float32), len : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    mul_f32_by_tier(dst_ptr, a_ptr, b_ptr, len, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Complex.mul_f32", len, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier, at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.mul_f32_by_tier(dst_ptr : Pointer(Float32), a_ptr : Pointer(Float32), b_ptr : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : Nil
    t = SIMD::CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512?
        yield "avx512"
        SIMD::X86::Complex.mul_f32_avx512(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 3 && SIMD::CPU.fma?
        yield "avx2_fma"
        SIMD::X86::Complex.mul_f32_avx2_fma(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2)
        yield "avx2"
        SIMD::X86::Complex.mul_f32_avx2(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 2 && SIMD::CPU.ssse3?
        yield "sse3"
        SIMD::X86::Complex.mul_f32_sse3(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2)
        yield "sse2"
        SIMD::X86::Complex.mul_f32_sse2(dst_ptr, a_ptr, b_ptr, len)
      else
        SIMD::Scalar::Complex.mul_f32(dst_ptr, a_ptr, b_ptr, len)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON)
        yield "neon"
        SIMD::ARM::NEONComplex.mul_f32_neon(dst_ptr, a_ptr, b_ptr, len)
      else
        SIMD::Scalar::Complex.mul_f32(dst_ptr, a_ptr, b_ptr, len)
      end
    {% else %}
      SIMD::Scalar::Complex.mul_f32(dst_ptr, a_ptr, b_ptr, len)
    {% end %}
  end

  # Interleaved complex conjugate multiplication:
  # `(a_r + i a_i) * (b_r - i b_i) = (a_r b_r + a_i b_i) + i(a_i b_r - a_r b_i)`.
  # FMA tiers (`AVX2+FMA`, `AVX-512`, `NEON`) contract multiply-add/sub, so
  # overflow-canceling inputs (e.g. `1e20_f32`) may return `±Inf` instead of `NaN`
  # and exact subnormal cancellation in `mul_conj` may return `-0.0` instead of `+0.0`.
  def self.mul_conj_f32(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_binary!(dst, a, b, backend)
    return if dst.empty?

    dst_ptr = dst.to_unsafe
    a_ptr = a.to_unsafe
    b_ptr = b.to_unsafe
    len = dst.size

    return mul_conj_f32_traced(dst_ptr, a_ptr, b_ptr, len, backend) if SIMD::CPU.trace?
    mul_conj_f32_by_tier(dst_ptr, a_ptr, b_ptr, len, backend) { }
  end

  # `mul_conj_f32` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.mul_conj_f32_traced(dst_ptr : Pointer(Float32), a_ptr : Pointer(Float32), b_ptr : Pointer(Float32), len : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    mul_conj_f32_by_tier(dst_ptr, a_ptr, b_ptr, len, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Complex.mul_conj_f32", len, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier, at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.mul_conj_f32_by_tier(dst_ptr : Pointer(Float32), a_ptr : Pointer(Float32), b_ptr : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : Nil
    t = SIMD::CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512?
        yield "avx512"
        SIMD::X86::Complex.mul_conj_f32_avx512(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 3 && SIMD::CPU.fma?
        yield "avx2_fma"
        SIMD::X86::Complex.mul_conj_f32_avx2_fma(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2)
        yield "avx2"
        SIMD::X86::Complex.mul_conj_f32_avx2(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 2 && SIMD::CPU.ssse3?
        yield "sse3"
        SIMD::X86::Complex.mul_conj_f32_sse3(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2)
        yield "sse2"
        SIMD::X86::Complex.mul_conj_f32_sse2(dst_ptr, a_ptr, b_ptr, len)
      else
        SIMD::Scalar::Complex.mul_conj_f32(dst_ptr, a_ptr, b_ptr, len)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON)
        yield "neon"
        SIMD::ARM::NEONComplex.mul_conj_f32_neon(dst_ptr, a_ptr, b_ptr, len)
      else
        SIMD::Scalar::Complex.mul_conj_f32(dst_ptr, a_ptr, b_ptr, len)
      end
    {% else %}
      SIMD::Scalar::Complex.mul_conj_f32(dst_ptr, a_ptr, b_ptr, len)
    {% end %}
  end

  # Computes squared magnitudes `dst[k] = re_k^2 + im_k^2` where `dst.size == a.size // 2`.
  def self.magnitude_sq_f32(dst : Slice(Float32), a : Slice(Float32), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_magnitude_sq!(dst, a, backend)
    return if dst.empty?

    dst_ptr = dst.to_unsafe
    a_ptr = a.to_unsafe
    pairs = dst.size

    return magnitude_sq_f32_traced(dst_ptr, a_ptr, pairs, backend) if SIMD::CPU.trace?
    magnitude_sq_f32_by_tier(dst_ptr, a_ptr, pairs, backend) { }
  end

  # `magnitude_sq_f32` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.magnitude_sq_f32_traced(dst_ptr : Pointer(Float32), a_ptr : Pointer(Float32), pairs : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    magnitude_sq_f32_by_tier(dst_ptr, a_ptr, pairs, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Complex.magnitude_sq_f32", pairs, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier, at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.magnitude_sq_f32_by_tier(dst_ptr : Pointer(Float32), a_ptr : Pointer(Float32), pairs : Int32, backend : SIMD::Backend, &) : Nil
    t = SIMD::CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512?
        yield "avx512"
        SIMD::X86::Complex.magnitude_sq_f32_avx512(dst_ptr, a_ptr, pairs)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2)
        yield "avx2"
        SIMD::X86::Complex.magnitude_sq_f32_avx2(dst_ptr, a_ptr, pairs)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2)
        yield "sse2"
        SIMD::X86::Complex.magnitude_sq_f32_sse2(dst_ptr, a_ptr, pairs)
      else
        SIMD::Scalar::Complex.magnitude_sq_f32(dst_ptr, a_ptr, pairs)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON)
        yield "neon"
        SIMD::ARM::NEONComplex.magnitude_sq_f32_neon(dst_ptr, a_ptr, pairs)
      else
        SIMD::Scalar::Complex.magnitude_sq_f32(dst_ptr, a_ptr, pairs)
      end
    {% else %}
      SIMD::Scalar::Complex.magnitude_sq_f32(dst_ptr, a_ptr, pairs)
    {% end %}
  end

  # Interleaved Float64 complex multiplication.
  # FMA tiers (`AVX2+FMA`, `AVX-512`, `NEON`) contract multiply-add/sub, so
  # overflow-canceling inputs (e.g. `1e160_f64`) may return `±Inf` instead of `NaN`.
  def self.mul_f64(dst : Slice(Float64), a : Slice(Float64), b : Slice(Float64), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_binary!(dst, a, b, backend)
    return if dst.empty?

    dst_ptr = dst.to_unsafe
    a_ptr = a.to_unsafe
    b_ptr = b.to_unsafe
    len = dst.size

    return mul_f64_traced(dst_ptr, a_ptr, b_ptr, len, backend) if SIMD::CPU.trace?
    mul_f64_by_tier(dst_ptr, a_ptr, b_ptr, len, backend) { }
  end

  # `mul_f64` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.mul_f64_traced(dst_ptr : Pointer(Float64), a_ptr : Pointer(Float64), b_ptr : Pointer(Float64), len : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    mul_f64_by_tier(dst_ptr, a_ptr, b_ptr, len, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Complex.mul_f64", len, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier, at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.mul_f64_by_tier(dst_ptr : Pointer(Float64), a_ptr : Pointer(Float64), b_ptr : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : Nil
    t = SIMD::CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512?
        yield "avx512"
        SIMD::X86::Complex.mul_f64_avx512(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 3 && SIMD::CPU.fma?
        yield "avx2_fma"
        SIMD::X86::Complex.mul_f64_avx2_fma(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2)
        yield "avx2"
        SIMD::X86::Complex.mul_f64_avx2(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 2 && SIMD::CPU.ssse3?
        yield "sse3"
        SIMD::X86::Complex.mul_f64_sse3(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2)
        yield "sse2"
        SIMD::X86::Complex.mul_f64_sse2(dst_ptr, a_ptr, b_ptr, len)
      else
        SIMD::Scalar::Complex.mul_f64(dst_ptr, a_ptr, b_ptr, len)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON)
        yield "neon"
        SIMD::ARM::NEONComplex.mul_f64_neon(dst_ptr, a_ptr, b_ptr, len)
      else
        SIMD::Scalar::Complex.mul_f64(dst_ptr, a_ptr, b_ptr, len)
      end
    {% else %}
      SIMD::Scalar::Complex.mul_f64(dst_ptr, a_ptr, b_ptr, len)
    {% end %}
  end

  # Interleaved Float64 complex conjugate multiplication.
  # FMA tiers (`AVX2+FMA`, `AVX-512`, `NEON`) contract multiply-add/sub, so
  # overflow-canceling inputs (e.g. `1e160_f64`) may return `±Inf` instead of `NaN`
  # and exact subnormal cancellation in `mul_conj` may return `-0.0` instead of `+0.0`.
  def self.mul_conj_f64(dst : Slice(Float64), a : Slice(Float64), b : Slice(Float64), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_binary!(dst, a, b, backend)
    return if dst.empty?

    dst_ptr = dst.to_unsafe
    a_ptr = a.to_unsafe
    b_ptr = b.to_unsafe
    len = dst.size

    return mul_conj_f64_traced(dst_ptr, a_ptr, b_ptr, len, backend) if SIMD::CPU.trace?
    mul_conj_f64_by_tier(dst_ptr, a_ptr, b_ptr, len, backend) { }
  end

  # `mul_conj_f64` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.mul_conj_f64_traced(dst_ptr : Pointer(Float64), a_ptr : Pointer(Float64), b_ptr : Pointer(Float64), len : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    mul_conj_f64_by_tier(dst_ptr, a_ptr, b_ptr, len, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Complex.mul_conj_f64", len, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier, at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.mul_conj_f64_by_tier(dst_ptr : Pointer(Float64), a_ptr : Pointer(Float64), b_ptr : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : Nil
    t = SIMD::CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512?
        yield "avx512"
        SIMD::X86::Complex.mul_conj_f64_avx512(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 3 && SIMD::CPU.fma?
        yield "avx2_fma"
        SIMD::X86::Complex.mul_conj_f64_avx2_fma(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2)
        yield "avx2"
        SIMD::X86::Complex.mul_conj_f64_avx2(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 2 && SIMD::CPU.ssse3?
        yield "sse3"
        SIMD::X86::Complex.mul_conj_f64_sse3(dst_ptr, a_ptr, b_ptr, len)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2)
        yield "sse2"
        SIMD::X86::Complex.mul_conj_f64_sse2(dst_ptr, a_ptr, b_ptr, len)
      else
        SIMD::Scalar::Complex.mul_conj_f64(dst_ptr, a_ptr, b_ptr, len)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON)
        yield "neon"
        SIMD::ARM::NEONComplex.mul_conj_f64_neon(dst_ptr, a_ptr, b_ptr, len)
      else
        SIMD::Scalar::Complex.mul_conj_f64(dst_ptr, a_ptr, b_ptr, len)
      end
    {% else %}
      SIMD::Scalar::Complex.mul_conj_f64(dst_ptr, a_ptr, b_ptr, len)
    {% end %}
  end

  # Computes squared magnitudes `dst[k] = re_k^2 + im_k^2` where `dst.size == a.size // 2`.
  def self.magnitude_sq_f64(dst : Slice(Float64), a : Slice(Float64), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    validate_magnitude_sq!(dst, a, backend)
    return if dst.empty?

    dst_ptr = dst.to_unsafe
    a_ptr = a.to_unsafe
    pairs = dst.size

    return magnitude_sq_f64_traced(dst_ptr, a_ptr, pairs, backend) if SIMD::CPU.trace?
    magnitude_sq_f64_by_tier(dst_ptr, a_ptr, pairs, backend) { }
  end

  # `magnitude_sq_f64` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.magnitude_sq_f64_traced(dst_ptr : Pointer(Float64), a_ptr : Pointer(Float64), pairs : Int32, backend : SIMD::Backend) : Nil
    ran = "scalar"
    magnitude_sq_f64_by_tier(dst_ptr, a_ptr, pairs, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Complex.magnitude_sq_f64", pairs, backend, ran)
  end

  # Runs the best kernel at or below `backend`'s tier, at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.magnitude_sq_f64_by_tier(dst_ptr : Pointer(Float64), a_ptr : Pointer(Float64), pairs : Int32, backend : SIMD::Backend, &) : Nil
    t = SIMD::CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512?
        yield "avx512"
        SIMD::X86::Complex.magnitude_sq_f64_avx512(dst_ptr, a_ptr, pairs)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2)
        yield "avx2"
        SIMD::X86::Complex.magnitude_sq_f64_avx2(dst_ptr, a_ptr, pairs)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2)
        yield "sse2"
        SIMD::X86::Complex.magnitude_sq_f64_sse2(dst_ptr, a_ptr, pairs)
      else
        SIMD::Scalar::Complex.magnitude_sq_f64(dst_ptr, a_ptr, pairs)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON)
        yield "neon"
        SIMD::ARM::NEONComplex.magnitude_sq_f64_neon(dst_ptr, a_ptr, pairs)
      else
        SIMD::Scalar::Complex.magnitude_sq_f64(dst_ptr, a_ptr, pairs)
      end
    {% else %}
      SIMD::Scalar::Complex.magnitude_sq_f64(dst_ptr, a_ptr, pairs)
    {% end %}
  end
end
