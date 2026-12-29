# Vectorized normalization (`SIMD::Mathematics.rmsnorm_f32/f64`, `SIMD::Mathematics.layernorm_f32/f64`).
#
# - `rmsnorm_f32` / `rmsnorm_f64`: 2-pass Root Mean Square Layer Normalization with Float64
#   sum-of-squares accumulation (overflow/underflow-safe across 1e-25_f32..1e20_f32).
# - `layernorm_f32` and `layernorm_f64` use three passes with Float64 mean and
#   centered variance. Rounding in the mean can still affect the result.
# - Both operations reject negative or NaN `eps`. The destination may alias any
#   input exactly. Partial overlap with the destination raises. Empty inputs
#   return after validation, before dispatch and tracing.

require "./core"

{% if flag?(:x86_64) %}
  require "./backends/x86/normalization"
  require "./backends/x86/SSE2/normalization"
  require "./backends/x86/AVX2/normalization"
  require "./backends/x86/AVX-512/normalization"
{% elsif flag?(:aarch64) %}
  require "./backends/ARM/NEON/normalization"
{% end %}

module SIMD::Mathematics
  # ---------------------------------------------------------------------------
  # Validation helpers
  # ---------------------------------------------------------------------------

  private def self.validate_norm!(
    dst : Slice(T),
    src : Slice(T),
    weight : Slice(T)?,
    bias : Slice(T)?,
    eps : T,
    backend : SIMD::Backend,
  ) : Nil forall T
    SIMD::CPU.validate!(backend)
    SIMD::Validation.validate_writable!(dst)
    raise ArgumentError.new("eps must be non-negative and not NaN") if eps.nan? || eps < 0
    raise ArgumentError.new("slice length must be non-negative") if src.size < 0
    if w = weight
      raise ArgumentError.new("slice length must be non-negative") if w.size < 0
    end
    if b = bias
      raise ArgumentError.new("slice length must be non-negative") if b.size < 0
    end
    raise ArgumentError.new("length mismatch") if dst.size != src.size
    if w = weight
      raise ArgumentError.new("length mismatch") if w.size != src.size
    end
    if b = bias
      raise ArgumentError.new("length mismatch") if b.size != src.size
    end
    if dst.to_unsafe != src.to_unsafe && SIMD::Validation.regions_overlap?(dst, src)
      raise ArgumentError.new("overlapping destination and source are not supported")
    end
    if w = weight
      if dst.to_unsafe != w.to_unsafe && SIMD::Validation.regions_overlap?(dst, w)
        raise ArgumentError.new("overlapping destination and weight are not supported")
      end
    end
    if b = bias
      if dst.to_unsafe != b.to_unsafe && SIMD::Validation.regions_overlap?(dst, b)
        raise ArgumentError.new("overlapping destination and bias are not supported")
      end
    end
  end

  # ---------------------------------------------------------------------------
  # Reduction passes
  # ---------------------------------------------------------------------------

  # Each `_dispatch` runs one pass: the kernel its `_by_tier` ladder selects,
  # then the scalar tail. It yields the kernel's suffix and `done`, nil for
  # these reductions (docs/PLAN.md D8).

  private def self.norm_sum_f32_dispatch(src : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : Float64
    ran = "scalar"
    sum, done = norm_sum_f32_by_tier(src, len, backend) { |kernel| ran = kernel }
    yield ran, nil
    i = done
    while i < len
      v = src[i].to_f64
      sum += v.nan? ? (v + v) : v
      i += 1
    end
    sum
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.norm_sum_f32_by_tier(src : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : {Float64, Int32}
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        {SIMD::X86::Normalization.sum_f32_avx512(src, len), len & ~7}
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        {SIMD::X86::Normalization.sum_f32_avx2(src, len), len & ~3}
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        {SIMD::X86::Normalization.sum_f32_sse2(src, len), len & ~1}
      else
        {0.0_f64, 0}
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
        yield "neon"
        {SIMD::ARM::NEON::Normalization.sum_f32_neon(src, len), len & ~3}
      else
        {0.0_f64, 0}
      end
    {% else %}
      {0.0_f64, 0}
    {% end %}
  end

  private def self.norm_sum_f64_dispatch(src : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : Float64
    ran = "scalar"
    sum, done = norm_sum_f64_by_tier(src, len, backend) { |kernel| ran = kernel }
    yield ran, nil
    i = done
    while i < len
      v = src[i]
      sum += v.nan? ? (v + v) : v
      i += 1
    end
    sum
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.norm_sum_f64_by_tier(src : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : {Float64, Int32}
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        {SIMD::X86::Normalization.sum_f64_avx512(src, len), len & ~7}
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        {SIMD::X86::Normalization.sum_f64_avx2(src, len), len & ~3}
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        {SIMD::X86::Normalization.sum_f64_sse2(src, len), len & ~1}
      else
        {0.0_f64, 0}
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
        yield "neon"
        {SIMD::ARM::NEON::Normalization.sum_f64_neon(src, len), len & ~1}
      else
        {0.0_f64, 0}
      end
    {% else %}
      {0.0_f64, 0}
    {% end %}
  end

  private def self.norm_sum_sq_f32_dispatch(src : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : Float64
    ran = "scalar"
    sum, done = norm_sum_sq_f32_by_tier(src, len, backend) { |kernel| ran = kernel }
    yield ran, nil
    i = done
    while i < len
      v = src[i].to_f64
      v = v + v if v.nan?
      sum += v * v
      i += 1
    end
    sum
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.norm_sum_sq_f32_by_tier(src : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : {Float64, Int32}
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && SIMD::CPU.fma? && (exact || len >= 8)
        yield "avx512_fma"
        {SIMD::X86::Normalization.sum_sq_f32_avx512_fma(src, len), len & ~7}
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma? && (exact || len >= 4)
        yield "avx2_fma"
        {SIMD::X86::Normalization.sum_sq_f32_avx2_fma(src, len), len & ~3}
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        {SIMD::X86::Normalization.sum_sq_f32_avx2(src, len), len & ~3}
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        {SIMD::X86::Normalization.sum_sq_f32_sse2(src, len), len & ~1}
      else
        {0.0_f64, 0}
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
        yield "neon"
        {SIMD::ARM::NEON::Normalization.sum_sq_f32_neon(src, len), len & ~3}
      else
        {0.0_f64, 0}
      end
    {% else %}
      {0.0_f64, 0}
    {% end %}
  end

  private def self.norm_sum_sq_f64_dispatch(src : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : Float64
    ran = "scalar"
    sum, done = norm_sum_sq_f64_by_tier(src, len, backend) { |kernel| ran = kernel }
    yield ran, nil
    i = done
    while i < len
      v = src[i]
      v = v + v if v.nan?
      sum += v * v
      i += 1
    end
    sum
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.norm_sum_sq_f64_by_tier(src : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : {Float64, Int32}
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && SIMD::CPU.fma? && (exact || len >= 8)
        yield "avx512_fma"
        {SIMD::X86::Normalization.sum_sq_f64_avx512_fma(src, len), len & ~7}
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma? && (exact || len >= 4)
        yield "avx2_fma"
        {SIMD::X86::Normalization.sum_sq_f64_avx2_fma(src, len), len & ~3}
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        {SIMD::X86::Normalization.sum_sq_f64_avx2(src, len), len & ~3}
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        {SIMD::X86::Normalization.sum_sq_f64_sse2(src, len), len & ~1}
      else
        {0.0_f64, 0}
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
        yield "neon"
        {SIMD::ARM::NEON::Normalization.sum_sq_f64_neon(src, len), len & ~1}
      else
        {0.0_f64, 0}
      end
    {% else %}
      {0.0_f64, 0}
    {% end %}
  end

  private def self.norm_sum_centered_sq_f32_dispatch(src : Pointer(Float32), len : Int32, mean : Float64, backend : SIMD::Backend, &) : Float64
    ran = "scalar"
    sum, done = norm_sum_centered_sq_f32_by_tier(src, len, mean, backend) { |kernel| ran = kernel }
    yield ran, nil
    i = done
    while i < len
      d = src[i].to_f64 - mean
      d = d + d if d.nan?
      sum += d * d
      i += 1
    end
    sum
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.norm_sum_centered_sq_f32_by_tier(src : Pointer(Float32), len : Int32, mean : Float64, backend : SIMD::Backend, &) : {Float64, Int32}
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && SIMD::CPU.fma? && (exact || len >= 8)
        yield "avx512_fma"
        {SIMD::X86::Normalization.sum_centered_sq_f32_avx512_fma(src, len, mean), len & ~7}
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma? && (exact || len >= 4)
        yield "avx2_fma"
        {SIMD::X86::Normalization.sum_centered_sq_f32_avx2_fma(src, len, mean), len & ~3}
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        {SIMD::X86::Normalization.sum_centered_sq_f32_avx2(src, len, mean), len & ~3}
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        {SIMD::X86::Normalization.sum_centered_sq_f32_sse2(src, len, mean), len & ~1}
      else
        {0.0_f64, 0}
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
        yield "neon"
        {SIMD::ARM::NEON::Normalization.sum_centered_sq_f32_neon(src, len, mean), len & ~3}
      else
        {0.0_f64, 0}
      end
    {% else %}
      {0.0_f64, 0}
    {% end %}
  end

  private def self.norm_sum_centered_sq_f64_dispatch(src : Pointer(Float64), len : Int32, mean : Float64, backend : SIMD::Backend, &) : Float64
    ran = "scalar"
    sum, done = norm_sum_centered_sq_f64_by_tier(src, len, mean, backend) { |kernel| ran = kernel }
    yield ran, nil
    i = done
    while i < len
      d = src[i] - mean
      d = d + d if d.nan?
      sum += d * d
      i += 1
    end
    sum
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.norm_sum_centered_sq_f64_by_tier(src : Pointer(Float64), len : Int32, mean : Float64, backend : SIMD::Backend, &) : {Float64, Int32}
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && SIMD::CPU.fma? && (exact || len >= 8)
        yield "avx512_fma"
        {SIMD::X86::Normalization.sum_centered_sq_f64_avx512_fma(src, len, mean), len & ~7}
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma? && (exact || len >= 4)
        yield "avx2_fma"
        {SIMD::X86::Normalization.sum_centered_sq_f64_avx2_fma(src, len, mean), len & ~3}
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        {SIMD::X86::Normalization.sum_centered_sq_f64_avx2(src, len, mean), len & ~3}
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        {SIMD::X86::Normalization.sum_centered_sq_f64_sse2(src, len, mean), len & ~1}
      else
        {0.0_f64, 0}
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
        yield "neon"
        {SIMD::ARM::NEON::Normalization.sum_centered_sq_f64_neon(src, len, mean), len & ~1}
      else
        {0.0_f64, 0}
      end
    {% else %}
      {0.0_f64, 0}
    {% end %}
  end

  # ---------------------------------------------------------------------------
  # RMSNorm scale passes
  # ---------------------------------------------------------------------------

  private def self.rmsnorm_scale_w_f32_dispatch(dst : Pointer(Float32), src : Pointer(Float32), w : Pointer(Float32), len : Int32, inv_rms : Float64, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = rmsnorm_scale_w_f32_by_tier(dst, src, w, len, inv_rms, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      val = (src[i].to_f64 * inv_rms).to_f32 * w[i]
      dst[i] = val.nan? ? (val + val) : val
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.rmsnorm_scale_w_f32_by_tier(dst : Pointer(Float32), src : Pointer(Float32), w : Pointer(Float32), len : Int32, inv_rms : Float64, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        SIMD::X86::Normalization.rmsnorm_scale_w_f32_avx512(dst, src, w, len, inv_rms)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        SIMD::X86::Normalization.rmsnorm_scale_w_f32_avx2(dst, src, w, len, inv_rms)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        SIMD::X86::Normalization.rmsnorm_scale_w_f32_sse2(dst, src, w, len, inv_rms)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
        yield "neon"
        SIMD::ARM::NEON::Normalization.rmsnorm_scale_w_f32_neon(dst, src, w, len, inv_rms)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  private def self.rmsnorm_scale_f32_dispatch(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, inv_rms : Float64, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = rmsnorm_scale_f32_by_tier(dst, src, len, inv_rms, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      val = (src[i].to_f64 * inv_rms).to_f32
      dst[i] = val.nan? ? (val + val) : val
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.rmsnorm_scale_f32_by_tier(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, inv_rms : Float64, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        SIMD::X86::Normalization.rmsnorm_scale_f32_avx512(dst, src, len, inv_rms)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        SIMD::X86::Normalization.rmsnorm_scale_f32_avx2(dst, src, len, inv_rms)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        SIMD::X86::Normalization.rmsnorm_scale_f32_sse2(dst, src, len, inv_rms)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
        yield "neon"
        SIMD::ARM::NEON::Normalization.rmsnorm_scale_f32_neon(dst, src, len, inv_rms)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  private def self.rmsnorm_scale_w_f64_dispatch(dst : Pointer(Float64), src : Pointer(Float64), w : Pointer(Float64), len : Int32, inv_rms : Float64, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = rmsnorm_scale_w_f64_by_tier(dst, src, w, len, inv_rms, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      val = (src[i] * inv_rms) * w[i]
      dst[i] = val.nan? ? (val + val) : val
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.rmsnorm_scale_w_f64_by_tier(dst : Pointer(Float64), src : Pointer(Float64), w : Pointer(Float64), len : Int32, inv_rms : Float64, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        SIMD::X86::Normalization.rmsnorm_scale_w_f64_avx512(dst, src, w, len, inv_rms)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        SIMD::X86::Normalization.rmsnorm_scale_w_f64_avx2(dst, src, w, len, inv_rms)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        SIMD::X86::Normalization.rmsnorm_scale_w_f64_sse2(dst, src, w, len, inv_rms)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
        yield "neon"
        SIMD::ARM::NEON::Normalization.rmsnorm_scale_w_f64_neon(dst, src, w, len, inv_rms)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  private def self.rmsnorm_scale_f64_dispatch(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, inv_rms : Float64, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = rmsnorm_scale_f64_by_tier(dst, src, len, inv_rms, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      val = src[i] * inv_rms
      dst[i] = val.nan? ? (val + val) : val
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.rmsnorm_scale_f64_by_tier(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, inv_rms : Float64, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        SIMD::X86::Normalization.rmsnorm_scale_f64_avx512(dst, src, len, inv_rms)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        SIMD::X86::Normalization.rmsnorm_scale_f64_avx2(dst, src, len, inv_rms)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        SIMD::X86::Normalization.rmsnorm_scale_f64_sse2(dst, src, len, inv_rms)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
        yield "neon"
        SIMD::ARM::NEON::Normalization.rmsnorm_scale_f64_neon(dst, src, len, inv_rms)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  # ---------------------------------------------------------------------------
  # LayerNorm affine passes
  # ---------------------------------------------------------------------------

  private def self.layernorm_affine_wb_f32_dispatch(dst : Pointer(Float32), src : Pointer(Float32), w : Pointer(Float32), b : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = layernorm_affine_wb_f32_by_tier(dst, src, w, b, len, mean, inv_std, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      val = ((src[i].to_f64 - mean) * inv_std).to_f32 * w[i] + b[i]
      dst[i] = val.nan? ? (val + val) : val
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.layernorm_affine_wb_f32_by_tier(dst : Pointer(Float32), src : Pointer(Float32), w : Pointer(Float32), b : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && SIMD::CPU.fma? && (exact || len >= 8)
        yield "avx512_fma"
        SIMD::X86::Normalization.layernorm_affine_wb_f32_avx512_fma(dst, src, w, b, len, mean, inv_std)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma? && (exact || len >= 4)
        yield "avx2_fma"
        SIMD::X86::Normalization.layernorm_affine_wb_f32_avx2_fma(dst, src, w, b, len, mean, inv_std)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        SIMD::X86::Normalization.layernorm_affine_wb_f32_avx2(dst, src, w, b, len, mean, inv_std)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        SIMD::X86::Normalization.layernorm_affine_wb_f32_sse2(dst, src, w, b, len, mean, inv_std)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
        yield "neon"
        SIMD::ARM::NEON::Normalization.layernorm_affine_wb_f32_neon(dst, src, w, b, len, mean, inv_std)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  private def self.layernorm_affine_w_f32_dispatch(dst : Pointer(Float32), src : Pointer(Float32), w : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = layernorm_affine_w_f32_by_tier(dst, src, w, len, mean, inv_std, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      val = ((src[i].to_f64 - mean) * inv_std).to_f32 * w[i]
      dst[i] = val.nan? ? (val + val) : val
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.layernorm_affine_w_f32_by_tier(dst : Pointer(Float32), src : Pointer(Float32), w : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        SIMD::X86::Normalization.layernorm_affine_w_f32_avx512(dst, src, w, len, mean, inv_std)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        SIMD::X86::Normalization.layernorm_affine_w_f32_avx2(dst, src, w, len, mean, inv_std)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        SIMD::X86::Normalization.layernorm_affine_w_f32_sse2(dst, src, w, len, mean, inv_std)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
        yield "neon"
        SIMD::ARM::NEON::Normalization.layernorm_affine_w_f32_neon(dst, src, w, len, mean, inv_std)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  private def self.layernorm_affine_b_f32_dispatch(dst : Pointer(Float32), src : Pointer(Float32), b : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = layernorm_affine_b_f32_by_tier(dst, src, b, len, mean, inv_std, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      val = ((src[i].to_f64 - mean) * inv_std).to_f32 + b[i]
      dst[i] = val.nan? ? (val + val) : val
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.layernorm_affine_b_f32_by_tier(dst : Pointer(Float32), src : Pointer(Float32), b : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        SIMD::X86::Normalization.layernorm_affine_b_f32_avx512(dst, src, b, len, mean, inv_std)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        SIMD::X86::Normalization.layernorm_affine_b_f32_avx2(dst, src, b, len, mean, inv_std)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        SIMD::X86::Normalization.layernorm_affine_b_f32_sse2(dst, src, b, len, mean, inv_std)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
        yield "neon"
        SIMD::ARM::NEON::Normalization.layernorm_affine_b_f32_neon(dst, src, b, len, mean, inv_std)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  private def self.layernorm_affine_f32_dispatch(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = layernorm_affine_f32_by_tier(dst, src, len, mean, inv_std, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      val = ((src[i].to_f64 - mean) * inv_std).to_f32
      dst[i] = val.nan? ? (val + val) : val
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.layernorm_affine_f32_by_tier(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        SIMD::X86::Normalization.layernorm_affine_f32_avx512(dst, src, len, mean, inv_std)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        SIMD::X86::Normalization.layernorm_affine_f32_avx2(dst, src, len, mean, inv_std)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        SIMD::X86::Normalization.layernorm_affine_f32_sse2(dst, src, len, mean, inv_std)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 4)
        yield "neon"
        SIMD::ARM::NEON::Normalization.layernorm_affine_f32_neon(dst, src, len, mean, inv_std)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  private def self.layernorm_affine_wb_f64_dispatch(dst : Pointer(Float64), src : Pointer(Float64), w : Pointer(Float64), b : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = layernorm_affine_wb_f64_by_tier(dst, src, w, b, len, mean, inv_std, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      val = ((src[i] - mean) * inv_std) * w[i] + b[i]
      dst[i] = val.nan? ? (val + val) : val
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.layernorm_affine_wb_f64_by_tier(dst : Pointer(Float64), src : Pointer(Float64), w : Pointer(Float64), b : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && SIMD::CPU.fma? && (exact || len >= 8)
        yield "avx512_fma"
        SIMD::X86::Normalization.layernorm_affine_wb_f64_avx512_fma(dst, src, w, b, len, mean, inv_std)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma? && (exact || len >= 4)
        yield "avx2_fma"
        SIMD::X86::Normalization.layernorm_affine_wb_f64_avx2_fma(dst, src, w, b, len, mean, inv_std)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        SIMD::X86::Normalization.layernorm_affine_wb_f64_avx2(dst, src, w, b, len, mean, inv_std)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        SIMD::X86::Normalization.layernorm_affine_wb_f64_sse2(dst, src, w, b, len, mean, inv_std)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
        yield "neon"
        SIMD::ARM::NEON::Normalization.layernorm_affine_wb_f64_neon(dst, src, w, b, len, mean, inv_std)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  private def self.layernorm_affine_w_f64_dispatch(dst : Pointer(Float64), src : Pointer(Float64), w : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = layernorm_affine_w_f64_by_tier(dst, src, w, len, mean, inv_std, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      val = ((src[i] - mean) * inv_std) * w[i]
      dst[i] = val.nan? ? (val + val) : val
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.layernorm_affine_w_f64_by_tier(dst : Pointer(Float64), src : Pointer(Float64), w : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        SIMD::X86::Normalization.layernorm_affine_w_f64_avx512(dst, src, w, len, mean, inv_std)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        SIMD::X86::Normalization.layernorm_affine_w_f64_avx2(dst, src, w, len, mean, inv_std)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        SIMD::X86::Normalization.layernorm_affine_w_f64_sse2(dst, src, w, len, mean, inv_std)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
        yield "neon"
        SIMD::ARM::NEON::Normalization.layernorm_affine_w_f64_neon(dst, src, w, len, mean, inv_std)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  private def self.layernorm_affine_b_f64_dispatch(dst : Pointer(Float64), src : Pointer(Float64), b : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = layernorm_affine_b_f64_by_tier(dst, src, b, len, mean, inv_std, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      val = (src[i] - mean) * inv_std + b[i]
      dst[i] = val.nan? ? (val + val) : val
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.layernorm_affine_b_f64_by_tier(dst : Pointer(Float64), src : Pointer(Float64), b : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && SIMD::CPU.fma? && (exact || len >= 8)
        yield "avx512_fma"
        SIMD::X86::Normalization.layernorm_affine_b_f64_avx512_fma(dst, src, b, len, mean, inv_std)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma? && (exact || len >= 4)
        yield "avx2_fma"
        SIMD::X86::Normalization.layernorm_affine_b_f64_avx2_fma(dst, src, b, len, mean, inv_std)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        SIMD::X86::Normalization.layernorm_affine_b_f64_avx2(dst, src, b, len, mean, inv_std)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        SIMD::X86::Normalization.layernorm_affine_b_f64_sse2(dst, src, b, len, mean, inv_std)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
        yield "neon"
        SIMD::ARM::NEON::Normalization.layernorm_affine_b_f64_neon(dst, src, b, len, mean, inv_std)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  private def self.layernorm_affine_f64_dispatch(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Nil
    ran = "scalar"
    done = layernorm_affine_f64_by_tier(dst, src, len, mean, inv_std, backend) { |kernel| ran = kernel }
    yield ran, done
    i = done
    while i < len
      val = (src[i] - mean) * inv_std
      dst[i] = val.nan? ? (val + val) : val
      i += 1
    end
  end

  # Runs the best kernel at or below `backend`'s tier: `Auto` from one
  # block of the kernel's width, explicit backends at every length
  # (docs/PLAN.md D4). Yields the kernel's suffix first.
  private def self.layernorm_affine_f64_by_tier(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64, backend : SIMD::Backend, &) : Int32
    t = SIMD::CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 8)
        yield "avx512"
        SIMD::X86::Normalization.layernorm_affine_f64_avx512(dst, src, len, mean, inv_std)
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (exact || len >= 4)
        yield "avx2"
        SIMD::X86::Normalization.layernorm_affine_f64_avx2(dst, src, len, mean, inv_std)
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (exact || len >= 2)
        yield "sse2"
        SIMD::X86::Normalization.layernorm_affine_f64_sse2(dst, src, len, mean, inv_std)
      else
        0
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) && (exact || len >= 2)
        yield "neon"
        SIMD::ARM::NEON::Normalization.layernorm_affine_f64_neon(dst, src, len, mean, inv_std)
      else
        0
      end
    {% else %}
      0
    {% end %}
  end

  # ---------------------------------------------------------------------------
  # Public API
  # ---------------------------------------------------------------------------

  # Computes Root Mean Square Layer Normalization (RMSNorm) over `src` into `dst`.
  #
  # Accumulates `sum(src[i].to_f64 ** 2)` in `Float64` so extreme `Float32`
  # magnitudes (such as `1e20_f32` or `1e-25_f32`) never overflow or underflow.
  def self.rmsnorm_f32(
    dst : Slice(Float32),
    src : Slice(Float32),
    weight : Slice(Float32)? = nil,
    *,
    eps : Float32 = 1.0e-5_f32,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Nil
    validate_norm!(dst, src, weight, nil, eps, backend)
    return if src.empty?
    if SIMD::CPU.trace?
      rmsnorm_f32_traced(dst.to_unsafe, src.to_unsafe, weight, src.size, eps, backend)
    else
      rmsnorm_f32_passes(dst.to_unsafe, src.to_unsafe, weight, src.size, eps, backend) { }
    end
  end

  # Computes Root Mean Square Layer Normalization (RMSNorm) over `Float64` slices.
  def self.rmsnorm_f64(
    dst : Slice(Float64),
    src : Slice(Float64),
    weight : Slice(Float64)? = nil,
    *,
    eps : Float64 = 1.0e-5_f64,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Nil
    validate_norm!(dst, src, weight, nil, eps, backend)
    return if src.empty?
    if SIMD::CPU.trace?
      rmsnorm_f64_traced(dst.to_unsafe, src.to_unsafe, weight, src.size, eps, backend)
    else
      rmsnorm_f64_passes(dst.to_unsafe, src.to_unsafe, weight, src.size, eps, backend) { }
    end
  end

  # Computes Layer Normalization over `Float32` slices with optional affine `weight` and `bias`.
  #
  # Accumulating squared deviations from the mean in `Float64` avoids the
  # cancellation in `E[x²] - E[x]²` when the mean is large.
  def self.layernorm_f32(
    dst : Slice(Float32),
    src : Slice(Float32),
    weight : Slice(Float32)? = nil,
    bias : Slice(Float32)? = nil,
    *,
    eps : Float32 = 1.0e-5_f32,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Nil
    validate_norm!(dst, src, weight, bias, eps, backend)
    return if src.empty?
    if SIMD::CPU.trace?
      layernorm_f32_traced(dst.to_unsafe, src.to_unsafe, weight, bias, src.size, eps, backend)
    else
      layernorm_f32_passes(dst.to_unsafe, src.to_unsafe, weight, bias, src.size, eps, backend) { }
    end
  end

  # Computes Layer Normalization over `Float64` slices with optional affine `weight` and `bias`.
  #
  # Accumulating squared deviations from the mean in `Float64` avoids the
  # cancellation in `E[x²] - E[x]²`. The specs check a `1e6 + x` offset.
  def self.layernorm_f64(
    dst : Slice(Float64),
    src : Slice(Float64),
    weight : Slice(Float64)? = nil,
    bias : Slice(Float64)? = nil,
    *,
    eps : Float64 = 1.0e-5_f64,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Nil
    validate_norm!(dst, src, weight, bias, eps, backend)
    return if src.empty?
    if SIMD::CPU.trace?
      layernorm_f64_traced(dst.to_unsafe, src.to_unsafe, weight, bias, src.size, eps, backend)
    else
      layernorm_f64_passes(dst.to_unsafe, src.to_unsafe, weight, bias, src.size, eps, backend) { }
    end
  end

  # `rmsnorm_f32` while a dispatch sink is installed: one event per pass
  # (docs/PLAN.md D8), and one `trace?` check per call, not one per pass.
  @[NoInline]
  private def self.rmsnorm_f32_traced(d : Pointer(Float32), s : Pointer(Float32), weight : Slice(Float32)?, len : Int32, eps : Float32, backend : SIMD::Backend) : Nil
    rmsnorm_f32_passes(d, s, weight, len, eps, backend) { |op, kernel, done| SIMD::CPU.trace_dispatch(op, len, backend, kernel, done) }
  end

  # RMSNorm's passes in order; after each runs, yields its op, the kernel it
  # ran and `done` (nil for the sum of squares).
  private def self.rmsnorm_f32_passes(d : Pointer(Float32), s : Pointer(Float32), weight : Slice(Float32)?, len : Int32, eps : Float32, backend : SIMD::Backend, &) : Nil
    sum_sq = norm_sum_sq_f32_dispatch(s, len, backend) { |kernel, count| yield "Mathematics.rmsnorm_f32/sum_sq", kernel, count }
    inv_rms = 1.0_f64 / ::Math.sqrt(sum_sq / len.to_f64 + eps.to_f64)
    if w = weight
      rmsnorm_scale_w_f32_dispatch(d, s, w.to_unsafe, len, inv_rms, backend) { |kernel, count| yield "Mathematics.rmsnorm_f32/scale_w", kernel, count }
    else
      rmsnorm_scale_f32_dispatch(d, s, len, inv_rms, backend) { |kernel, count| yield "Mathematics.rmsnorm_f32/scale", kernel, count }
    end
  end

  # `rmsnorm_f64` while a dispatch sink is installed: one event per pass
  # (docs/PLAN.md D8), and one `trace?` check per call, not one per pass.
  @[NoInline]
  private def self.rmsnorm_f64_traced(d : Pointer(Float64), s : Pointer(Float64), weight : Slice(Float64)?, len : Int32, eps : Float64, backend : SIMD::Backend) : Nil
    rmsnorm_f64_passes(d, s, weight, len, eps, backend) { |op, kernel, done| SIMD::CPU.trace_dispatch(op, len, backend, kernel, done) }
  end

  # RMSNorm's passes in order; after each runs, yields its op, the kernel it
  # ran and `done` (nil for the sum of squares).
  private def self.rmsnorm_f64_passes(d : Pointer(Float64), s : Pointer(Float64), weight : Slice(Float64)?, len : Int32, eps : Float64, backend : SIMD::Backend, &) : Nil
    sum_sq = norm_sum_sq_f64_dispatch(s, len, backend) { |kernel, count| yield "Mathematics.rmsnorm_f64/sum_sq", kernel, count }
    inv_rms = 1.0_f64 / ::Math.sqrt(sum_sq / len.to_f64 + eps)
    if w = weight
      rmsnorm_scale_w_f64_dispatch(d, s, w.to_unsafe, len, inv_rms, backend) { |kernel, count| yield "Mathematics.rmsnorm_f64/scale_w", kernel, count }
    else
      rmsnorm_scale_f64_dispatch(d, s, len, inv_rms, backend) { |kernel, count| yield "Mathematics.rmsnorm_f64/scale", kernel, count }
    end
  end

  # `layernorm_f32` while a dispatch sink is installed: one event per pass
  # (docs/PLAN.md D8), and one `trace?` check per call, not one per pass.
  @[NoInline]
  private def self.layernorm_f32_traced(d : Pointer(Float32), s : Pointer(Float32), weight : Slice(Float32)?, bias : Slice(Float32)?, len : Int32, eps : Float32, backend : SIMD::Backend) : Nil
    layernorm_f32_passes(d, s, weight, bias, len, eps, backend) { |op, kernel, done| SIMD::CPU.trace_dispatch(op, len, backend, kernel, done) }
  end

  # LayerNorm's passes in order; after each runs, yields its op, the kernel
  # it ran and `done` (nil for the two reductions). The affine pass is the
  # variant for whichever of `weight` and `bias` the call has.
  private def self.layernorm_f32_passes(d : Pointer(Float32), s : Pointer(Float32), weight : Slice(Float32)?, bias : Slice(Float32)?, len : Int32, eps : Float32, backend : SIMD::Backend, &) : Nil
    mean = norm_sum_f32_dispatch(s, len, backend) { |kernel, count| yield "Mathematics.layernorm_f32/sum", kernel, count } / len.to_f64
    var = norm_sum_centered_sq_f32_dispatch(s, len, mean, backend) { |kernel, count| yield "Mathematics.layernorm_f32/centered_sq", kernel, count } / len.to_f64
    inv_std = 1.0_f64 / ::Math.sqrt(var + eps.to_f64)
    if w = weight
      if b = bias
        layernorm_affine_wb_f32_dispatch(d, s, w.to_unsafe, b.to_unsafe, len, mean, inv_std, backend) { |kernel, count| yield "Mathematics.layernorm_f32/affine_wb", kernel, count }
      else
        layernorm_affine_w_f32_dispatch(d, s, w.to_unsafe, len, mean, inv_std, backend) { |kernel, count| yield "Mathematics.layernorm_f32/affine_w", kernel, count }
      end
    elsif b = bias
      layernorm_affine_b_f32_dispatch(d, s, b.to_unsafe, len, mean, inv_std, backend) { |kernel, count| yield "Mathematics.layernorm_f32/affine_b", kernel, count }
    else
      layernorm_affine_f32_dispatch(d, s, len, mean, inv_std, backend) { |kernel, count| yield "Mathematics.layernorm_f32/affine", kernel, count }
    end
  end

  # `layernorm_f64` while a dispatch sink is installed: one event per pass
  # (docs/PLAN.md D8), and one `trace?` check per call, not one per pass.
  @[NoInline]
  private def self.layernorm_f64_traced(d : Pointer(Float64), s : Pointer(Float64), weight : Slice(Float64)?, bias : Slice(Float64)?, len : Int32, eps : Float64, backend : SIMD::Backend) : Nil
    layernorm_f64_passes(d, s, weight, bias, len, eps, backend) { |op, kernel, done| SIMD::CPU.trace_dispatch(op, len, backend, kernel, done) }
  end

  # LayerNorm's passes in order; after each runs, yields its op, the kernel
  # it ran and `done` (nil for the two reductions). The affine pass is the
  # variant for whichever of `weight` and `bias` the call has.
  private def self.layernorm_f64_passes(d : Pointer(Float64), s : Pointer(Float64), weight : Slice(Float64)?, bias : Slice(Float64)?, len : Int32, eps : Float64, backend : SIMD::Backend, &) : Nil
    mean = norm_sum_f64_dispatch(s, len, backend) { |kernel, count| yield "Mathematics.layernorm_f64/sum", kernel, count } / len.to_f64
    var = norm_sum_centered_sq_f64_dispatch(s, len, mean, backend) { |kernel, count| yield "Mathematics.layernorm_f64/centered_sq", kernel, count } / len.to_f64
    inv_std = 1.0_f64 / ::Math.sqrt(var + eps)
    if w = weight
      if b = bias
        layernorm_affine_wb_f64_dispatch(d, s, w.to_unsafe, b.to_unsafe, len, mean, inv_std, backend) { |kernel, count| yield "Mathematics.layernorm_f64/affine_wb", kernel, count }
      else
        layernorm_affine_w_f64_dispatch(d, s, w.to_unsafe, len, mean, inv_std, backend) { |kernel, count| yield "Mathematics.layernorm_f64/affine_w", kernel, count }
      end
    elsif b = bias
      layernorm_affine_b_f64_dispatch(d, s, b.to_unsafe, len, mean, inv_std, backend) { |kernel, count| yield "Mathematics.layernorm_f64/affine_b", kernel, count }
    else
      layernorm_affine_f64_dispatch(d, s, len, mean, inv_std, backend) { |kernel, count| yield "Mathematics.layernorm_f64/affine", kernel, count }
    end
  end
end
