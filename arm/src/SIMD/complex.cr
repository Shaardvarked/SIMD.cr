# Interleaved complex arithmetic (`SIMD::Complex`).
# Complex buffers interleave real and imaginary components in `Slice(Float32)`
# or `Slice(Float64)` of length `2 * n`. Squared magnitudes use `n` real outputs.
#
# - Before writing, the validators check the backend, nonnegative lengths, destination writability,
#   even complex lengths, matching dimensions and aliasing, in that order.
# - Empty inputs return after validation. Otherwise the best kernel at or below
#   the requested tier runs without a length threshold (docs/PLAN.md D4).
#   Explicit `AVX512` runs the AVX-512 kernels and `SVE` runs NEON's.
#   `SIMD_TRACE_DISPATCH=1` reports each selection as `Complex.<op>` (docs/PLAN.md D8).
#   Trace `n` counts `dst` elements, two per product or one per squared magnitude.
# - Explicit `Backend::SSE2` runs baseline SSE2, with no SSE3 instructions. The product
#   `@[TargetFeature("+sse3")]` kernels (`addsubps`/`addsubpd`, gated on `CPU.ssse3?`) are tier
#   2, so `SSE41` and `Auto` can select them. Squared magnitudes use SSE2 at tier 2.
# - AVX2 `magnitude_sq_f32`/`f64` applies a single `vpermq $$0xD8` after `vaddps`/`vaddpd`.
# - Sign and index masks are module-level `StaticArray`s (no heap allocation). The kernels use
#   earlyclobber `"=&r"`, `vzeroupper` on every AVX2/AVX-512 exit path, Win64 `xmm6`–`xmm15`
#   clobbers and AAPCS64 caller-saved `v0`–`v7`.

require "./core"

{% if flag?(:x86_64) %}
  require "./backends/x86/complex"
  require "./backends/x86/SSE2/complex"
  require "./backends/x86/AVX2/complex"
  require "./backends/x86/AVX-512/complex"
{% elsif flag?(:aarch64) %}
  require "./backends/ARM/NEON/complex"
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
# For `mul` and `mul_conj`, `dst` may alias either or both inputs exactly.
# Partial overlap with `dst` raises. The inputs may overlap each other.
# `magnitude_sq` requires a destination disjoint from its input.
#
# Product kernels use scalar code for incomplete vectors.
# Vector products on `AVX2+FMA`, `AVX-512` and `NEON` contract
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

  private macro define_complex_product(name, type)
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
      validate_binary!(dst, a, b, backend)
      return if dst.empty?

      dst_ptr = dst.to_unsafe
      a_ptr = a.to_unsafe
      b_ptr = b.to_unsafe
      len = dst.size

      return {{name.id}}_traced(dst_ptr, a_ptr, b_ptr, len, backend) if SIMD::CPU.trace?
      {{name.id}}_by_tier(dst_ptr, a_ptr, b_ptr, len, backend) { }
    end

    # Keep tracing off the ordinary path (docs/PLAN.md D8).
    @[NoInline]
    private def self.{{name.id}}_traced(dst_ptr : Pointer({{type}}), a_ptr : Pointer({{type}}), b_ptr : Pointer({{type}}), len : Int32, backend : SIMD::Backend) : Nil
      ran = "scalar"
      {{name.id}}_by_tier(dst_ptr, a_ptr, b_ptr, len, backend) { |kernel| ran = kernel }
      SIMD::CPU.trace_dispatch("Complex.{{name.id}}", len, backend, ran)
    end

    # Multiplication has no size thresholds. Explicit backends cap the tier.
    private def self.{{name.id}}_by_tier(dst_ptr : Pointer({{type}}), a_ptr : Pointer({{type}}), b_ptr : Pointer({{type}}), len : Int32, backend : SIMD::Backend, &) : Nil
      t = SIMD::CPU.tier(backend)
      {% if flag?(:x86_64) %}
        if t >= 4 && SIMD::CPU.avx512?
          yield "avx512"
          SIMD::X86::Complex.{{name.id}}_avx512(dst_ptr, a_ptr, b_ptr, len)
        elsif t >= 3 && SIMD::CPU.fma?
          yield "avx2_fma"
          SIMD::X86::Complex.{{name.id}}_avx2_fma(dst_ptr, a_ptr, b_ptr, len)
        elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2)
          yield "avx2"
          SIMD::X86::Complex.{{name.id}}_avx2(dst_ptr, a_ptr, b_ptr, len)
        elsif t >= 2 && SIMD::CPU.ssse3?
          yield "sse3"
          SIMD::X86::Complex.{{name.id}}_sse3(dst_ptr, a_ptr, b_ptr, len)
        elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2)
          yield "sse2"
          SIMD::X86::Complex.{{name.id}}_sse2(dst_ptr, a_ptr, b_ptr, len)
        else
          SIMD::Scalar::Complex.{{name.id}}(dst_ptr, a_ptr, b_ptr, len)
        end
      {% elsif flag?(:aarch64) %}
        if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON)
          yield "neon"
          SIMD::ARM::NEON::Complex.{{name.id}}_neon(dst_ptr, a_ptr, b_ptr, len)
        else
          SIMD::Scalar::Complex.{{name.id}}(dst_ptr, a_ptr, b_ptr, len)
        end
      {% else %}
        SIMD::Scalar::Complex.{{name.id}}(dst_ptr, a_ptr, b_ptr, len)
      {% end %}
    end
  end

  # Interleaved complex multiplication:
  # `(a_r + i a_i) * (b_r + i b_i) = (a_r b_r - a_i b_i) + i(a_r b_i + a_i b_r)`.
  # `AVX2+FMA`, `AVX-512` and `NEON` fuse multiply-add/sub on full vectors, so
  # overflow-canceling inputs (e.g. `1e20_f32`) may return `±Inf` instead of `NaN`.
  define_complex_product mul_f32, Float32

  # Interleaved complex conjugate multiplication:
  # `(a_r + i a_i) * (b_r - i b_i) = (a_r b_r + a_i b_i) + i(a_i b_r - a_r b_i)`.
  # `AVX2+FMA`, `AVX-512` and `NEON` fuse multiply-add/sub on full vectors, so
  # overflow-canceling inputs (e.g. `1e20_f32`) may return `±Inf` instead of `NaN`
  # and exact subnormal cancellation in `mul_conj` may return `-0.0` instead of `+0.0`.
  define_complex_product mul_conj_f32, Float32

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
        SIMD::ARM::NEON::Complex.magnitude_sq_f32_neon(dst_ptr, a_ptr, pairs)
      else
        SIMD::Scalar::Complex.magnitude_sq_f32(dst_ptr, a_ptr, pairs)
      end
    {% else %}
      SIMD::Scalar::Complex.magnitude_sq_f32(dst_ptr, a_ptr, pairs)
    {% end %}
  end

  # Interleaved Float64 complex multiplication.
  # `AVX2+FMA`, `AVX-512` and `NEON` fuse multiply-add/sub on full vectors, so
  # overflow-canceling inputs (e.g. `1e160_f64`) may return `±Inf` instead of `NaN`.
  define_complex_product mul_f64, Float64

  # Interleaved Float64 complex conjugate multiplication.
  # `AVX2+FMA`, `AVX-512` and `NEON` fuse multiply-add/sub on full vectors, so
  # overflow-canceling inputs (e.g. `1e160_f64`) may return `±Inf` instead of `NaN`
  # and exact subnormal cancellation in `mul_conj` may return `-0.0` instead of `+0.0`.
  define_complex_product mul_conj_f64, Float64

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
        SIMD::ARM::NEON::Complex.magnitude_sq_f64_neon(dst_ptr, a_ptr, pairs)
      else
        SIMD::Scalar::Complex.magnitude_sq_f64(dst_ptr, a_ptr, pairs)
      end
    {% else %}
      SIMD::Scalar::Complex.magnitude_sq_f64(dst_ptr, a_ptr, pairs)
    {% end %}
  end
end
