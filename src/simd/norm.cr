# Track 4: Vectorized Normalization (`SIMD::Math.rmsnorm_f32/f64`, `SIMD::Math.layernorm_f32/f64`).
#
# - `rmsnorm_f32` / `rmsnorm_f64`: 2-pass Root Mean Square Layer Normalization with Float64
#   sum-of-squares accumulation (overflow/underflow-safe across 1e-25_f32..1e20_f32).
# - `layernorm_f32` / `layernorm_f64`: 3-pass Layer Normalization with Float64 mean and centered
#   variance accumulation (immune to catastrophic cancellation on large mean offsets like 1e6 + x).

require "./core"

{% if flag?(:x86_64) %}
  require "./backends/x86/norm"
  require "./backends/x86/sse2/norm"
  require "./backends/x86/avx2/norm"
  require "./backends/x86/avx512/norm"
{% elsif flag?(:aarch64) %}
  require "./backends/arm/neon/norm"
{% end %}

module SIMD::Math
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
  # Reduction dispatch helpers
  # ---------------------------------------------------------------------------

  private def self.norm_sum_f32_dispatch(src : Pointer(Float32), len : Int32, backend : SIMD::Backend) : Float64
    done = 0
    sum = 0.0_f64
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if SIMD::CPU.avx512? && len >= 8
          sum = SIMD::X86::Norm.sum_f32_avx512(src, len)
          done = len & ~7
        elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
          sum = SIMD::X86::Norm.sum_f32_avx2(src, len)
          done = len & ~3
        elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
          sum = SIMD::X86::Norm.sum_f32_sse2(src, len)
          done = len & ~1
        end
      {% elsif flag?(:aarch64) %}
        if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 4
          sum = SIMD::ARM::NEONNorm.sum_f32_neon(src, len)
          done = len & ~3
        end
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if len >= 4
          sum = SIMD::X86::Norm.sum_f32_avx2(src, len)
          done = len & ~3
        end
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        if len >= 2
          sum = SIMD::X86::Norm.sum_f32_sse2(src, len)
          done = len & ~1
        end
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        if len >= 4
          sum = SIMD::ARM::NEONNorm.sum_f32_neon(src, len)
          done = len & ~3
        end
      {% end %}
    when .scalar?
      done = 0
    end
    i = done
    while i < len
      v = src[i].to_f64
      sum += v.nan? ? (v + v) : v
      i += 1
    end
    sum
  end

  private def self.norm_sum_f64_dispatch(src : Pointer(Float64), len : Int32, backend : SIMD::Backend) : Float64
    done = 0
    sum = 0.0_f64
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if SIMD::CPU.avx512? && len >= 8
          sum = SIMD::X86::Norm.sum_f64_avx512(src, len)
          done = len & ~7
        elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
          sum = SIMD::X86::Norm.sum_f64_avx2(src, len)
          done = len & ~3
        elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
          sum = SIMD::X86::Norm.sum_f64_sse2(src, len)
          done = len & ~1
        end
      {% elsif flag?(:aarch64) %}
        if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 2
          sum = SIMD::ARM::NEONNorm.sum_f64_neon(src, len)
          done = len & ~1
        end
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if len >= 4
          sum = SIMD::X86::Norm.sum_f64_avx2(src, len)
          done = len & ~3
        end
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        if len >= 2
          sum = SIMD::X86::Norm.sum_f64_sse2(src, len)
          done = len & ~1
        end
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        if len >= 2
          sum = SIMD::ARM::NEONNorm.sum_f64_neon(src, len)
          done = len & ~1
        end
      {% end %}
    when .scalar?
      done = 0
    end
    i = done
    while i < len
      v = src[i]
      sum += v.nan? ? (v + v) : v
      i += 1
    end
    sum
  end

  private def self.norm_sum_sq_f32_dispatch(src : Pointer(Float32), len : Int32, backend : SIMD::Backend) : Float64
    done = 0
    sum = 0.0_f64
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if SIMD::CPU.avx512? && SIMD::CPU.fma? && len >= 8
          sum = SIMD::X86::Norm.sum_sq_f32_avx512_fma(src, len)
          done = len & ~7
        elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma? && len >= 4
          sum = SIMD::X86::Norm.sum_sq_f32_avx2_fma(src, len)
          done = len & ~3
        elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
          sum = SIMD::X86::Norm.sum_sq_f32_avx2(src, len)
          done = len & ~3
        elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
          sum = SIMD::X86::Norm.sum_sq_f32_sse2(src, len)
          done = len & ~1
        end
      {% elsif flag?(:aarch64) %}
        if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 4
          sum = SIMD::ARM::NEONNorm.sum_sq_f32_neon(src, len)
          done = len & ~3
        end
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if len >= 4
          sum = SIMD::CPU.fma? ? SIMD::X86::Norm.sum_sq_f32_avx2_fma(src, len) : SIMD::X86::Norm.sum_sq_f32_avx2(src, len)
          done = len & ~3
        end
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        if len >= 2
          sum = SIMD::X86::Norm.sum_sq_f32_sse2(src, len)
          done = len & ~1
        end
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        if len >= 4
          sum = SIMD::ARM::NEONNorm.sum_sq_f32_neon(src, len)
          done = len & ~3
        end
      {% end %}
    when .scalar?
      done = 0
    end
    i = done
    while i < len
      v = src[i].to_f64
      v = v + v if v.nan?
      sum += v * v
      i += 1
    end
    sum
  end

  private def self.norm_sum_sq_f64_dispatch(src : Pointer(Float64), len : Int32, backend : SIMD::Backend) : Float64
    done = 0
    sum = 0.0_f64
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if SIMD::CPU.avx512? && SIMD::CPU.fma? && len >= 8
          sum = SIMD::X86::Norm.sum_sq_f64_avx512_fma(src, len)
          done = len & ~7
        elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma? && len >= 4
          sum = SIMD::X86::Norm.sum_sq_f64_avx2_fma(src, len)
          done = len & ~3
        elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
          sum = SIMD::X86::Norm.sum_sq_f64_avx2(src, len)
          done = len & ~3
        elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
          sum = SIMD::X86::Norm.sum_sq_f64_sse2(src, len)
          done = len & ~1
        end
      {% elsif flag?(:aarch64) %}
        if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 2
          sum = SIMD::ARM::NEONNorm.sum_sq_f64_neon(src, len)
          done = len & ~1
        end
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if len >= 4
          sum = SIMD::CPU.fma? ? SIMD::X86::Norm.sum_sq_f64_avx2_fma(src, len) : SIMD::X86::Norm.sum_sq_f64_avx2(src, len)
          done = len & ~3
        end
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        if len >= 2
          sum = SIMD::X86::Norm.sum_sq_f64_sse2(src, len)
          done = len & ~1
        end
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        if len >= 2
          sum = SIMD::ARM::NEONNorm.sum_sq_f64_neon(src, len)
          done = len & ~1
        end
      {% end %}
    when .scalar?
      done = 0
    end
    i = done
    while i < len
      v = src[i]
      v = v + v if v.nan?
      sum += v * v
      i += 1
    end
    sum
  end

  private def self.norm_sum_centered_sq_f32_dispatch(src : Pointer(Float32), len : Int32, mean : Float64, backend : SIMD::Backend) : Float64
    done = 0
    sum = 0.0_f64
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if SIMD::CPU.avx512? && SIMD::CPU.fma? && len >= 8
          sum = SIMD::X86::Norm.sum_centered_sq_f32_avx512_fma(src, len, mean)
          done = len & ~7
        elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma? && len >= 4
          sum = SIMD::X86::Norm.sum_centered_sq_f32_avx2_fma(src, len, mean)
          done = len & ~3
        elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
          sum = SIMD::X86::Norm.sum_centered_sq_f32_avx2(src, len, mean)
          done = len & ~3
        elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
          sum = SIMD::X86::Norm.sum_centered_sq_f32_sse2(src, len, mean)
          done = len & ~1
        end
      {% elsif flag?(:aarch64) %}
        if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 4
          sum = SIMD::ARM::NEONNorm.sum_centered_sq_f32_neon(src, len, mean)
          done = len & ~3
        end
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if len >= 4
          sum = SIMD::CPU.fma? ? SIMD::X86::Norm.sum_centered_sq_f32_avx2_fma(src, len, mean) : SIMD::X86::Norm.sum_centered_sq_f32_avx2(src, len, mean)
          done = len & ~3
        end
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        if len >= 2
          sum = SIMD::X86::Norm.sum_centered_sq_f32_sse2(src, len, mean)
          done = len & ~1
        end
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        if len >= 4
          sum = SIMD::ARM::NEONNorm.sum_centered_sq_f32_neon(src, len, mean)
          done = len & ~3
        end
      {% end %}
    when .scalar?
      done = 0
    end
    i = done
    while i < len
      d = src[i].to_f64 - mean
      d = d + d if d.nan?
      sum += d * d
      i += 1
    end
    sum
  end

  private def self.norm_sum_centered_sq_f64_dispatch(src : Pointer(Float64), len : Int32, mean : Float64, backend : SIMD::Backend) : Float64
    done = 0
    sum = 0.0_f64
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if SIMD::CPU.avx512? && SIMD::CPU.fma? && len >= 8
          sum = SIMD::X86::Norm.sum_centered_sq_f64_avx512_fma(src, len, mean)
          done = len & ~7
        elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma? && len >= 4
          sum = SIMD::X86::Norm.sum_centered_sq_f64_avx2_fma(src, len, mean)
          done = len & ~3
        elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
          sum = SIMD::X86::Norm.sum_centered_sq_f64_avx2(src, len, mean)
          done = len & ~3
        elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
          sum = SIMD::X86::Norm.sum_centered_sq_f64_sse2(src, len, mean)
          done = len & ~1
        end
      {% elsif flag?(:aarch64) %}
        if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 2
          sum = SIMD::ARM::NEONNorm.sum_centered_sq_f64_neon(src, len, mean)
          done = len & ~1
        end
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if len >= 4
          sum = SIMD::CPU.fma? ? SIMD::X86::Norm.sum_centered_sq_f64_avx2_fma(src, len, mean) : SIMD::X86::Norm.sum_centered_sq_f64_avx2(src, len, mean)
          done = len & ~3
        end
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        if len >= 2
          sum = SIMD::X86::Norm.sum_centered_sq_f64_sse2(src, len, mean)
          done = len & ~1
        end
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        if len >= 2
          sum = SIMD::ARM::NEONNorm.sum_centered_sq_f64_neon(src, len, mean)
          done = len & ~1
        end
      {% end %}
    when .scalar?
      done = 0
    end
    i = done
    while i < len
      d = src[i] - mean
      d = d + d if d.nan?
      sum += d * d
      i += 1
    end
    sum
  end

  # ---------------------------------------------------------------------------
  # RMSNorm scale pass dispatch helpers
  # ---------------------------------------------------------------------------

  private def self.rmsnorm_scale_f32_dispatch(dst : Pointer(Float32), src : Pointer(Float32), weight : Slice(Float32)?, len : Int32, inv_rms : Float64, backend : SIMD::Backend) : Nil
    done = 0
    if w_slice = weight
      w = w_slice.to_unsafe
      case backend.family
      when .auto?
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512? && len >= 8
            done = SIMD::X86::Norm.rmsnorm_scale_w_f32_avx512(dst, src, w, len, inv_rms)
          elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
            done = SIMD::X86::Norm.rmsnorm_scale_w_f32_avx2(dst, src, w, len, inv_rms)
          elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
            done = SIMD::X86::Norm.rmsnorm_scale_w_f32_sse2(dst, src, w, len, inv_rms)
          end
        {% elsif flag?(:aarch64) %}
          if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 4
            done = SIMD::ARM::NEONNorm.rmsnorm_scale_w_f32_neon(dst, src, w, len, inv_rms)
          end
        {% end %}
      when .avx2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.rmsnorm_scale_w_f32_avx2(dst, src, w, len, inv_rms)
        {% end %}
      when .sse2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.rmsnorm_scale_w_f32_sse2(dst, src, w, len, inv_rms)
        {% end %}
      when .neon?
        {% if flag?(:aarch64) %}
          done = SIMD::ARM::NEONNorm.rmsnorm_scale_w_f32_neon(dst, src, w, len, inv_rms)
        {% end %}
      when .scalar?
        done = 0
      end
      i = done
      while i < len
        val = (src[i].to_f64 * inv_rms).to_f32 * w[i]
        dst[i] = val.nan? ? (val + val) : val
        i += 1
      end
    else
      case backend.family
      when .auto?
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512? && len >= 8
            done = SIMD::X86::Norm.rmsnorm_scale_f32_avx512(dst, src, len, inv_rms)
          elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
            done = SIMD::X86::Norm.rmsnorm_scale_f32_avx2(dst, src, len, inv_rms)
          elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
            done = SIMD::X86::Norm.rmsnorm_scale_f32_sse2(dst, src, len, inv_rms)
          end
        {% elsif flag?(:aarch64) %}
          if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 4
            done = SIMD::ARM::NEONNorm.rmsnorm_scale_f32_neon(dst, src, len, inv_rms)
          end
        {% end %}
      when .avx2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.rmsnorm_scale_f32_avx2(dst, src, len, inv_rms)
        {% end %}
      when .sse2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.rmsnorm_scale_f32_sse2(dst, src, len, inv_rms)
        {% end %}
      when .neon?
        {% if flag?(:aarch64) %}
          done = SIMD::ARM::NEONNorm.rmsnorm_scale_f32_neon(dst, src, len, inv_rms)
        {% end %}
      when .scalar?
        done = 0
      end
      i = done
      while i < len
        val = (src[i].to_f64 * inv_rms).to_f32
        dst[i] = val.nan? ? (val + val) : val
        i += 1
      end
    end
  end

  private def self.rmsnorm_scale_f64_dispatch(dst : Pointer(Float64), src : Pointer(Float64), weight : Slice(Float64)?, len : Int32, inv_rms : Float64, backend : SIMD::Backend) : Nil
    done = 0
    if w_slice = weight
      w = w_slice.to_unsafe
      case backend.family
      when .auto?
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512? && len >= 8
            done = SIMD::X86::Norm.rmsnorm_scale_w_f64_avx512(dst, src, w, len, inv_rms)
          elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
            done = SIMD::X86::Norm.rmsnorm_scale_w_f64_avx2(dst, src, w, len, inv_rms)
          elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
            done = SIMD::X86::Norm.rmsnorm_scale_w_f64_sse2(dst, src, w, len, inv_rms)
          end
        {% elsif flag?(:aarch64) %}
          if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 2
            done = SIMD::ARM::NEONNorm.rmsnorm_scale_w_f64_neon(dst, src, w, len, inv_rms)
          end
        {% end %}
      when .avx2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.rmsnorm_scale_w_f64_avx2(dst, src, w, len, inv_rms)
        {% end %}
      when .sse2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.rmsnorm_scale_w_f64_sse2(dst, src, w, len, inv_rms)
        {% end %}
      when .neon?
        {% if flag?(:aarch64) %}
          done = SIMD::ARM::NEONNorm.rmsnorm_scale_w_f64_neon(dst, src, w, len, inv_rms)
        {% end %}
      when .scalar?
        done = 0
      end
      i = done
      while i < len
        val = (src[i] * inv_rms) * w[i]
        dst[i] = val.nan? ? (val + val) : val
        i += 1
      end
    else
      case backend.family
      when .auto?
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512? && len >= 8
            done = SIMD::X86::Norm.rmsnorm_scale_f64_avx512(dst, src, len, inv_rms)
          elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
            done = SIMD::X86::Norm.rmsnorm_scale_f64_avx2(dst, src, len, inv_rms)
          elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
            done = SIMD::X86::Norm.rmsnorm_scale_f64_sse2(dst, src, len, inv_rms)
          end
        {% elsif flag?(:aarch64) %}
          if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 2
            done = SIMD::ARM::NEONNorm.rmsnorm_scale_f64_neon(dst, src, len, inv_rms)
          end
        {% end %}
      when .avx2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.rmsnorm_scale_f64_avx2(dst, src, len, inv_rms)
        {% end %}
      when .sse2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.rmsnorm_scale_f64_sse2(dst, src, len, inv_rms)
        {% end %}
      when .neon?
        {% if flag?(:aarch64) %}
          done = SIMD::ARM::NEONNorm.rmsnorm_scale_f64_neon(dst, src, len, inv_rms)
        {% end %}
      when .scalar?
        done = 0
      end
      i = done
      while i < len
        val = src[i] * inv_rms
        dst[i] = val.nan? ? (val + val) : val
        i += 1
      end
    end
  end

  # ---------------------------------------------------------------------------
  # LayerNorm affine pass dispatch helpers
  # ---------------------------------------------------------------------------

  private def self.layernorm_affine_f32_dispatch(
    dst : Pointer(Float32),
    src : Pointer(Float32),
    weight : Slice(Float32)?,
    bias : Slice(Float32)?,
    len : Int32,
    mean : Float64,
    inv_std : Float64,
    backend : SIMD::Backend,
  ) : Nil
    done = 0
    if w_slice = weight
      w = w_slice.to_unsafe
      if b_slice = bias
        b = b_slice.to_unsafe
        case backend.family
        when .auto?
          {% if flag?(:x86_64) %}
            if SIMD::CPU.avx512? && SIMD::CPU.fma? && len >= 8
              done = SIMD::X86::Norm.layernorm_affine_wb_f32_avx512_fma(dst, src, w, b, len, mean, inv_std)
            elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma? && len >= 4
              done = SIMD::X86::Norm.layernorm_affine_wb_f32_avx2_fma(dst, src, w, b, len, mean, inv_std)
            elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
              done = SIMD::X86::Norm.layernorm_affine_wb_f32_avx2(dst, src, w, b, len, mean, inv_std)
            elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
              done = SIMD::X86::Norm.layernorm_affine_wb_f32_sse2(dst, src, w, b, len, mean, inv_std)
            end
          {% elsif flag?(:aarch64) %}
            if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 4
              done = SIMD::ARM::NEONNorm.layernorm_affine_wb_f32_neon(dst, src, w, b, len, mean, inv_std)
            end
          {% end %}
        when .avx2?
          {% if flag?(:x86_64) %}
            done = SIMD::CPU.fma? ? SIMD::X86::Norm.layernorm_affine_wb_f32_avx2_fma(dst, src, w, b, len, mean, inv_std) : SIMD::X86::Norm.layernorm_affine_wb_f32_avx2(dst, src, w, b, len, mean, inv_std)
          {% end %}
        when .sse2?
          {% if flag?(:x86_64) %}
            done = SIMD::X86::Norm.layernorm_affine_wb_f32_sse2(dst, src, w, b, len, mean, inv_std)
          {% end %}
        when .neon?
          {% if flag?(:aarch64) %}
            done = SIMD::ARM::NEONNorm.layernorm_affine_wb_f32_neon(dst, src, w, b, len, mean, inv_std)
          {% end %}
        when .scalar?
          done = 0
        end
        i = done
        while i < len
          val = ((src[i].to_f64 - mean) * inv_std).to_f32 * w[i] + b[i]
          dst[i] = val.nan? ? (val + val) : val
          i += 1
        end
      else
        case backend.family
        when .auto?
          {% if flag?(:x86_64) %}
            if SIMD::CPU.avx512? && len >= 8
              done = SIMD::X86::Norm.layernorm_affine_w_f32_avx512(dst, src, w, len, mean, inv_std)
            elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
              done = SIMD::X86::Norm.layernorm_affine_w_f32_avx2(dst, src, w, len, mean, inv_std)
            elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
              done = SIMD::X86::Norm.layernorm_affine_w_f32_sse2(dst, src, w, len, mean, inv_std)
            end
          {% elsif flag?(:aarch64) %}
            if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 4
              done = SIMD::ARM::NEONNorm.layernorm_affine_w_f32_neon(dst, src, w, len, mean, inv_std)
            end
          {% end %}
        when .avx2?
          {% if flag?(:x86_64) %}
            done = SIMD::X86::Norm.layernorm_affine_w_f32_avx2(dst, src, w, len, mean, inv_std)
          {% end %}
        when .sse2?
          {% if flag?(:x86_64) %}
            done = SIMD::X86::Norm.layernorm_affine_w_f32_sse2(dst, src, w, len, mean, inv_std)
          {% end %}
        when .neon?
          {% if flag?(:aarch64) %}
            done = SIMD::ARM::NEONNorm.layernorm_affine_w_f32_neon(dst, src, w, len, mean, inv_std)
          {% end %}
        when .scalar?
          done = 0
        end
        i = done
        while i < len
          val = ((src[i].to_f64 - mean) * inv_std).to_f32 * w[i]
          dst[i] = val.nan? ? (val + val) : val
          i += 1
        end
      end
    elsif b_slice = bias
      b = b_slice.to_unsafe
      case backend.family
      when .auto?
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512? && len >= 8
            done = SIMD::X86::Norm.layernorm_affine_b_f32_avx512(dst, src, b, len, mean, inv_std)
          elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
            done = SIMD::X86::Norm.layernorm_affine_b_f32_avx2(dst, src, b, len, mean, inv_std)
          elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
            done = SIMD::X86::Norm.layernorm_affine_b_f32_sse2(dst, src, b, len, mean, inv_std)
          end
        {% elsif flag?(:aarch64) %}
          if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 4
            done = SIMD::ARM::NEONNorm.layernorm_affine_b_f32_neon(dst, src, b, len, mean, inv_std)
          end
        {% end %}
      when .avx2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.layernorm_affine_b_f32_avx2(dst, src, b, len, mean, inv_std)
        {% end %}
      when .sse2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.layernorm_affine_b_f32_sse2(dst, src, b, len, mean, inv_std)
        {% end %}
      when .neon?
        {% if flag?(:aarch64) %}
          done = SIMD::ARM::NEONNorm.layernorm_affine_b_f32_neon(dst, src, b, len, mean, inv_std)
        {% end %}
      when .scalar?
        done = 0
      end
      i = done
      while i < len
        val = ((src[i].to_f64 - mean) * inv_std).to_f32 + b[i]
        dst[i] = val.nan? ? (val + val) : val
        i += 1
      end
    else
      case backend.family
      when .auto?
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512? && len >= 8
            done = SIMD::X86::Norm.layernorm_affine_f32_avx512(dst, src, len, mean, inv_std)
          elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
            done = SIMD::X86::Norm.layernorm_affine_f32_avx2(dst, src, len, mean, inv_std)
          elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
            done = SIMD::X86::Norm.layernorm_affine_f32_sse2(dst, src, len, mean, inv_std)
          end
        {% elsif flag?(:aarch64) %}
          if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 4
            done = SIMD::ARM::NEONNorm.layernorm_affine_f32_neon(dst, src, len, mean, inv_std)
          end
        {% end %}
      when .avx2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.layernorm_affine_f32_avx2(dst, src, len, mean, inv_std)
        {% end %}
      when .sse2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.layernorm_affine_f32_sse2(dst, src, len, mean, inv_std)
        {% end %}
      when .neon?
        {% if flag?(:aarch64) %}
          done = SIMD::ARM::NEONNorm.layernorm_affine_f32_neon(dst, src, len, mean, inv_std)
        {% end %}
      when .scalar?
        done = 0
      end
      i = done
      while i < len
        val = ((src[i].to_f64 - mean) * inv_std).to_f32
        dst[i] = val.nan? ? (val + val) : val
        i += 1
      end
    end
  end

  private def self.layernorm_affine_f64_dispatch(
    dst : Pointer(Float64),
    src : Pointer(Float64),
    weight : Slice(Float64)?,
    bias : Slice(Float64)?,
    len : Int32,
    mean : Float64,
    inv_std : Float64,
    backend : SIMD::Backend,
  ) : Nil
    done = 0
    if w_slice = weight
      w = w_slice.to_unsafe
      if b_slice = bias
        b = b_slice.to_unsafe
        case backend.family
        when .auto?
          {% if flag?(:x86_64) %}
            if SIMD::CPU.avx512? && SIMD::CPU.fma? && len >= 8
              done = SIMD::X86::Norm.layernorm_affine_wb_f64_avx512_fma(dst, src, w, b, len, mean, inv_std)
            elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma? && len >= 4
              done = SIMD::X86::Norm.layernorm_affine_wb_f64_avx2_fma(dst, src, w, b, len, mean, inv_std)
            elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
              done = SIMD::X86::Norm.layernorm_affine_wb_f64_avx2(dst, src, w, b, len, mean, inv_std)
            elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
              done = SIMD::X86::Norm.layernorm_affine_wb_f64_sse2(dst, src, w, b, len, mean, inv_std)
            end
          {% elsif flag?(:aarch64) %}
            if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 2
              done = SIMD::ARM::NEONNorm.layernorm_affine_wb_f64_neon(dst, src, w, b, len, mean, inv_std)
            end
          {% end %}
        when .avx2?
          {% if flag?(:x86_64) %}
            done = SIMD::CPU.fma? ? SIMD::X86::Norm.layernorm_affine_wb_f64_avx2_fma(dst, src, w, b, len, mean, inv_std) : SIMD::X86::Norm.layernorm_affine_wb_f64_avx2(dst, src, w, b, len, mean, inv_std)
          {% end %}
        when .sse2?
          {% if flag?(:x86_64) %}
            done = SIMD::X86::Norm.layernorm_affine_wb_f64_sse2(dst, src, w, b, len, mean, inv_std)
          {% end %}
        when .neon?
          {% if flag?(:aarch64) %}
            done = SIMD::ARM::NEONNorm.layernorm_affine_wb_f64_neon(dst, src, w, b, len, mean, inv_std)
          {% end %}
        when .scalar?
          done = 0
        end
        i = done
        while i < len
          val = ((src[i] - mean) * inv_std) * w[i] + b[i]
          dst[i] = val.nan? ? (val + val) : val
          i += 1
        end
      else
        case backend.family
        when .auto?
          {% if flag?(:x86_64) %}
            if SIMD::CPU.avx512? && len >= 8
              done = SIMD::X86::Norm.layernorm_affine_w_f64_avx512(dst, src, w, len, mean, inv_std)
            elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
              done = SIMD::X86::Norm.layernorm_affine_w_f64_avx2(dst, src, w, len, mean, inv_std)
            elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
              done = SIMD::X86::Norm.layernorm_affine_w_f64_sse2(dst, src, w, len, mean, inv_std)
            end
          {% elsif flag?(:aarch64) %}
            if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 2
              done = SIMD::ARM::NEONNorm.layernorm_affine_w_f64_neon(dst, src, w, len, mean, inv_std)
            end
          {% end %}
        when .avx2?
          {% if flag?(:x86_64) %}
            done = SIMD::X86::Norm.layernorm_affine_w_f64_avx2(dst, src, w, len, mean, inv_std)
          {% end %}
        when .sse2?
          {% if flag?(:x86_64) %}
            done = SIMD::X86::Norm.layernorm_affine_w_f64_sse2(dst, src, w, len, mean, inv_std)
          {% end %}
        when .neon?
          {% if flag?(:aarch64) %}
            done = SIMD::ARM::NEONNorm.layernorm_affine_w_f64_neon(dst, src, w, len, mean, inv_std)
          {% end %}
        when .scalar?
          done = 0
        end
        i = done
        while i < len
          val = ((src[i] - mean) * inv_std) * w[i]
          dst[i] = val.nan? ? (val + val) : val
          i += 1
        end
      end
    elsif b_slice = bias
      b = b_slice.to_unsafe
      case backend.family
      when .auto?
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512? && SIMD::CPU.fma? && len >= 8
            done = SIMD::X86::Norm.layernorm_affine_b_f64_avx512_fma(dst, src, b, len, mean, inv_std)
          elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma? && len >= 4
            done = SIMD::X86::Norm.layernorm_affine_b_f64_avx2_fma(dst, src, b, len, mean, inv_std)
          elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
            done = SIMD::X86::Norm.layernorm_affine_b_f64_avx2(dst, src, b, len, mean, inv_std)
          elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
            done = SIMD::X86::Norm.layernorm_affine_b_f64_sse2(dst, src, b, len, mean, inv_std)
          end
        {% elsif flag?(:aarch64) %}
          if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 2
            done = SIMD::ARM::NEONNorm.layernorm_affine_b_f64_neon(dst, src, b, len, mean, inv_std)
          end
        {% end %}
      when .avx2?
        {% if flag?(:x86_64) %}
          done = SIMD::CPU.fma? ? SIMD::X86::Norm.layernorm_affine_b_f64_avx2_fma(dst, src, b, len, mean, inv_std) : SIMD::X86::Norm.layernorm_affine_b_f64_avx2(dst, src, b, len, mean, inv_std)
        {% end %}
      when .sse2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.layernorm_affine_b_f64_sse2(dst, src, b, len, mean, inv_std)
        {% end %}
      when .neon?
        {% if flag?(:aarch64) %}
          done = SIMD::ARM::NEONNorm.layernorm_affine_b_f64_neon(dst, src, b, len, mean, inv_std)
        {% end %}
      when .scalar?
        done = 0
      end
      i = done
      while i < len
        val = (src[i] - mean) * inv_std + b[i]
        dst[i] = val.nan? ? (val + val) : val
        i += 1
      end
    else
      case backend.family
      when .auto?
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512? && len >= 8
            done = SIMD::X86::Norm.layernorm_affine_f64_avx512(dst, src, len, mean, inv_std)
          elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && len >= 4
            done = SIMD::X86::Norm.layernorm_affine_f64_avx2(dst, src, len, mean, inv_std)
          elsif SIMD::CPU.supported?(SIMD::Backend::SSE2) && len >= 2
            done = SIMD::X86::Norm.layernorm_affine_f64_sse2(dst, src, len, mean, inv_std)
          end
        {% elsif flag?(:aarch64) %}
          if SIMD::CPU.supported?(SIMD::Backend::NEON) && len >= 2
            done = SIMD::ARM::NEONNorm.layernorm_affine_f64_neon(dst, src, len, mean, inv_std)
          end
        {% end %}
      when .avx2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.layernorm_affine_f64_avx2(dst, src, len, mean, inv_std)
        {% end %}
      when .sse2?
        {% if flag?(:x86_64) %}
          done = SIMD::X86::Norm.layernorm_affine_f64_sse2(dst, src, len, mean, inv_std)
        {% end %}
      when .neon?
        {% if flag?(:aarch64) %}
          done = SIMD::ARM::NEONNorm.layernorm_affine_f64_neon(dst, src, len, mean, inv_std)
        {% end %}
      when .scalar?
        done = 0
      end
      i = done
      while i < len
        val = (src[i] - mean) * inv_std
        dst[i] = val.nan? ? (val + val) : val
        i += 1
      end
    end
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

    d = dst.to_unsafe
    s = src.to_unsafe
    len = src.size

    sum_sq = norm_sum_sq_f32_dispatch(s, len, backend)
    inv_rms = 1.0_f64 / ::Math.sqrt(sum_sq / len.to_f64 + eps.to_f64)
    rmsnorm_scale_f32_dispatch(d, s, weight, len, inv_rms, backend)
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

    d = dst.to_unsafe
    s = src.to_unsafe
    len = src.size

    sum_sq = norm_sum_sq_f64_dispatch(s, len, backend)
    inv_rms = 1.0_f64 / ::Math.sqrt(sum_sq / len.to_f64 + eps)
    rmsnorm_scale_f64_dispatch(d, s, weight, len, inv_rms, backend)
  end

  # Computes Layer Normalization over `Float32` slices with optional affine `weight` and `bias`.
  #
  # Uses a 3-pass algorithm accumulating mean and centered variance in `Float64`,
  # avoiding catastrophic cancellation on large mean offsets (e.g., `1e6 + x`).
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

    d = dst.to_unsafe
    s = src.to_unsafe
    len = src.size

    mean = norm_sum_f32_dispatch(s, len, backend) / len.to_f64
    var = norm_sum_centered_sq_f32_dispatch(s, len, mean, backend) / len.to_f64
    inv_std = 1.0_f64 / ::Math.sqrt(var + eps.to_f64)
    layernorm_affine_f32_dispatch(d, s, weight, bias, len, mean, inv_std, backend)
  end

  # Computes Layer Normalization over `Float64` slices with optional affine `weight` and `bias`.
  #
  # Uses a 3-pass algorithm accumulating mean and centered variance in `Float64`,
  # avoiding catastrophic cancellation on large mean offsets (e.g., `1e6 + x`).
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

    d = dst.to_unsafe
    s = src.to_unsafe
    len = src.size

    mean = norm_sum_f64_dispatch(s, len, backend) / len.to_f64
    var = norm_sum_centered_sq_f64_dispatch(s, len, mean, backend) / len.to_f64
    inv_std = 1.0_f64 / ::Math.sqrt(var + eps)
    layernorm_affine_f64_dispatch(d, s, weight, bias, len, mean, inv_std, backend)
  end
end
