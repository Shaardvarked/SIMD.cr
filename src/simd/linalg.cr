# Track 4: Vectorized Linear Algebra (`SIMD::LinAlg`).
#
# Provides hardware-accelerated BLAS-1/2/3 primitives:
# - `axpy_f32` / `axpy_f64`: `y = alpha * x + y`
# - `gemv_f32` / `gemv_f64`: `y = alpha * A * x + beta * y` (4-row micro-kernel)
# - `gemm_f32` / `gemm_f64`: `C = alpha * A * B + beta * C` (cache-blocked + register-tiled FMA micro-kernels)

require "./core"

{% if flag?(:x86_64) %}
  require "./backends/x86/linalg"
  require "./backends/x86/sse2/linalg"
  require "./backends/x86/avx2/linalg"
  require "./backends/x86/avx512/linalg"
{% elsif flag?(:aarch64) %}
  require "./backends/arm/neon/linalg"
{% end %}

module SIMD::LinAlg
  # :nodoc:
  private TIER_SCALAR = 0
  # :nodoc:
  private TIER_SSE2 = 1
  # :nodoc:
  private TIER_AVX2 = 2
  # :nodoc:
  private TIER_AVX2_FMA = 3
  # :nodoc:
  private TIER_AVX512_FMA = 4
  # :nodoc:
  private TIER_NEON = 5

  private def self.resolve_tier(backend : SIMD::Backend) : Int32
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if SIMD::CPU.avx512? && SIMD::CPU.fma?
          TIER_AVX512_FMA
        elsif SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma?
          TIER_AVX2_FMA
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
        SIMD::CPU.fma? ? TIER_AVX2_FMA : TIER_AVX2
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

  private def self.validate_axpy!(y : Slice(T), x : Slice(T), backend : SIMD::Backend) : Nil forall T
    SIMD::CPU.validate!(backend)
    SIMD::Validation.validate_writable!(y)
    raise ArgumentError.new("slice length must be non-negative") if x.size < 0
    raise ArgumentError.new("length mismatch") if y.size != x.size
    if y.to_unsafe != x.to_unsafe && SIMD::Validation.regions_overlap?(y, x)
      raise ArgumentError.new("overlapping destination and source are not supported")
    end
  end

  private def self.validate_gemv!(
    y : Slice(T),
    a : Slice(T),
    x : Slice(T),
    m : Int32,
    k : Int32,
    backend : SIMD::Backend,
  ) : Nil forall T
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

  private def self.validate_gemm!(
    c : Slice(T),
    a : Slice(T),
    b : Slice(T),
    m : Int32,
    n : Int32,
    k : Int32,
    backend : SIMD::Backend,
  ) : Nil forall T
    SIMD::CPU.validate!(backend)
    SIMD::Validation.validate_writable!(c)
    raise ArgumentError.new("matrix dimensions must be non-negative") if m < 0 || n < 0 || k < 0
    raise ArgumentError.new("slice length must be non-negative") if a.size < 0 || b.size < 0
    expected_a = m.to_i64 * k.to_i64
    expected_b = k.to_i64 * n.to_i64
    expected_c = m.to_i64 * n.to_i64
    if a.size.to_i64 != expected_a || b.size.to_i64 != expected_b || c.size.to_i64 != expected_c
      raise ArgumentError.new("dimension mismatch")
    end
    if SIMD::Validation.regions_overlap?(c, a)
      raise ArgumentError.new("overlapping destination and matrix A are not supported")
    end
    if SIMD::Validation.regions_overlap?(c, b)
      raise ArgumentError.new("overlapping destination and matrix B are not supported")
    end
  end

  # ---------------------------------------------------------------------------
  # Public API: AXPY
  # ---------------------------------------------------------------------------

  # Computes `y[i] = alpha * x[i] + y[i]` in-place for `Float32` slices.
  # Supports exact in-place aliasing (`y == x`) and rejects partial overlap.
  def self.axpy_f32(
    y : Slice(Float32),
    alpha : Float32,
    x : Slice(Float32),
    *,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Nil
    validate_axpy!(y, x, backend)
    len = y.size
    return if len == 0

    y_ptr = y.to_unsafe
    x_ptr = x.to_unsafe
    tier = resolve_tier(backend)
    done = 0

    {% if flag?(:x86_64) %}
      case tier
      when TIER_AVX512_FMA
        done = SIMD::X86::LinAlg.axpy_f32_avx512_fma(y_ptr, alpha, x_ptr, len) if len >= 16
      when TIER_AVX2_FMA
        done = SIMD::X86::LinAlg.axpy_f32_avx2_fma(y_ptr, alpha, x_ptr, len) if len >= 8
      when TIER_AVX2
        done = SIMD::X86::LinAlg.axpy_f32_avx2(y_ptr, alpha, x_ptr, len) if len >= 8
      when TIER_SSE2
        done = SIMD::X86::LinAlg.axpy_f32_sse2(y_ptr, alpha, x_ptr, len) if len >= 4
      end
    {% elsif flag?(:aarch64) %}
      if tier == TIER_NEON && len >= 4
        done = SIMD::ARM::NEONLinAlg.axpy_f32_neon(y_ptr, alpha, x_ptr, len)
      end
    {% end %}

    i = done
    while i < len
      y_ptr[i] = alpha * x_ptr[i] + y_ptr[i]
      i += 1
    end
  end

  # Computes `y[i] = alpha * x[i] + y[i]` in-place for `Float64` slices.
  # Supports exact in-place aliasing (`y == x`) and rejects partial overlap.
  def self.axpy_f64(
    y : Slice(Float64),
    alpha : Float64,
    x : Slice(Float64),
    *,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Nil
    validate_axpy!(y, x, backend)
    len = y.size
    return if len == 0

    y_ptr = y.to_unsafe
    x_ptr = x.to_unsafe
    tier = resolve_tier(backend)
    done = 0

    {% if flag?(:x86_64) %}
      case tier
      when TIER_AVX512_FMA
        done = SIMD::X86::LinAlg.axpy_f64_avx512_fma(y_ptr, alpha, x_ptr, len) if len >= 8
      when TIER_AVX2_FMA
        done = SIMD::X86::LinAlg.axpy_f64_avx2_fma(y_ptr, alpha, x_ptr, len) if len >= 4
      when TIER_AVX2
        done = SIMD::X86::LinAlg.axpy_f64_avx2(y_ptr, alpha, x_ptr, len) if len >= 4
      when TIER_SSE2
        done = SIMD::X86::LinAlg.axpy_f64_sse2(y_ptr, alpha, x_ptr, len) if len >= 2
      end
    {% elsif flag?(:aarch64) %}
      if tier == TIER_NEON && len >= 2
        done = SIMD::ARM::NEONLinAlg.axpy_f64_neon(y_ptr, alpha, x_ptr, len)
      end
    {% end %}

    i = done
    while i < len
      y_ptr[i] = alpha * x_ptr[i] + y_ptr[i]
      i += 1
    end
  end

  # ---------------------------------------------------------------------------
  # Public API: GEMV
  # ---------------------------------------------------------------------------

  # Computes `y = alpha * A * x + beta * y` for row-major `Float32` matrix `A` (`m x k`).
  # When `beta == 0.0_f32`, `y` is overwritten without reading its prior contents (BLAS semantics).
  def self.gemv_f32(
    y : Slice(Float32),
    a : Slice(Float32),
    x : Slice(Float32),
    m : Int32,
    k : Int32,
    *,
    alpha : Float32 = 1.0_f32,
    beta : Float32 = 0.0_f32,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Nil
    validate_gemv!(y, a, x, m, k, backend)
    return if m == 0

    y_ptr = y.to_unsafe
    beta_zero = (beta == 0.0_f32)
    if k == 0
      if beta_zero
        m.times { |i| y_ptr[i] = 0.0_f32 }
      else
        m.times { |i| y_ptr[i] = beta * y_ptr[i] }
      end
      return
    end

    a_ptr = a.to_unsafe
    x_ptr = x.to_unsafe
    k_i64 = k.to_i64
    tier = resolve_tier(backend)

    vec_k = case tier
            when TIER_AVX512_FMA then (k & ~15).to_i64
            when TIER_AVX2_FMA   then (k & ~7).to_i64
            when TIER_AVX2       then (k & ~7).to_i64
            when TIER_SSE2       then (k & ~3).to_i64
            when TIER_NEON       then (k & ~3).to_i64
            else                      0_i64
            end

    out4 = StaticArray(Float32, 4).new(0.0_f32)
    i = 0
    while i + 4 <= m
      a0 = a_ptr + i.to_i64 * k_i64
      a1 = a0 + k_i64
      a2 = a1 + k_i64
      a3 = a2 + k_i64
      s0 = 0.0_f32
      s1 = 0.0_f32
      s2 = 0.0_f32
      s3 = 0.0_f32

      if vec_k > 0
        {% if flag?(:x86_64) %}
          case tier
          when TIER_AVX512_FMA
            SIMD::X86::LinAlg.gemv4_f32_avx512_fma(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          when TIER_AVX2_FMA
            SIMD::X86::LinAlg.gemv4_f32_avx2_fma(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          when TIER_AVX2
            SIMD::X86::LinAlg.gemv4_f32_avx2(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          when TIER_SSE2
            SIMD::X86::LinAlg.gemv4_f32_sse2(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          end
        {% elsif flag?(:aarch64) %}
          if tier == TIER_NEON
            SIMD::ARM::NEONLinAlg.gemv4_f32_neon(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          end
        {% end %}
        s0 = out4[0]
        s1 = out4[1]
        s2 = out4[2]
        s3 = out4[3]
      end

      j = vec_k.to_i32
      while j < k
        xv = x_ptr[j]
        s0 += a0[j] * xv
        s1 += a1[j] * xv
        s2 += a2[j] * xv
        s3 += a3[j] * xv
        j += 1
      end

      if beta_zero
        y_ptr[i] = alpha * s0
        y_ptr[i + 1] = alpha * s1
        y_ptr[i + 2] = alpha * s2
        y_ptr[i + 3] = alpha * s3
      else
        y_ptr[i] = alpha * s0 + beta * y_ptr[i]
        y_ptr[i + 1] = alpha * s1 + beta * y_ptr[i + 1]
        y_ptr[i + 2] = alpha * s2 + beta * y_ptr[i + 2]
        y_ptr[i + 3] = alpha * s3 + beta * y_ptr[i + 3]
      end
      i += 4
    end

    while i < m
      ai = a_ptr + i.to_i64 * k_i64
      sum = 0.0_f32
      if vec_k > 0
        {% if flag?(:x86_64) %}
          sum = case tier
                when TIER_AVX512_FMA then SIMD::X86::LinAlg.dot_f32_avx512_fma(ai, x_ptr, vec_k)
                when TIER_AVX2_FMA   then SIMD::X86::LinAlg.dot_f32_avx2_fma(ai, x_ptr, vec_k)
                when TIER_AVX2       then SIMD::X86::LinAlg.dot_f32_avx2(ai, x_ptr, vec_k)
                when TIER_SSE2       then SIMD::X86::LinAlg.dot_f32_sse2(ai, x_ptr, vec_k)
                else                      0.0_f32
                end
        {% elsif flag?(:aarch64) %}
          sum = SIMD::ARM::NEONLinAlg.dot_f32_neon(ai, x_ptr, vec_k) if tier == TIER_NEON
        {% end %}
      end
      j = vec_k.to_i32
      while j < k
        sum += ai[j] * x_ptr[j]
        j += 1
      end
      y_ptr[i] = beta_zero ? (alpha * sum) : (alpha * sum + beta * y_ptr[i])
      i += 1
    end
  end

  # Computes `y = alpha * A * x + beta * y` for row-major `Float64` matrix `A` (`m x k`).
  # When `beta == 0.0_f64`, `y` is overwritten without reading its prior contents (BLAS semantics).
  def self.gemv_f64(
    y : Slice(Float64),
    a : Slice(Float64),
    x : Slice(Float64),
    m : Int32,
    k : Int32,
    *,
    alpha : Float64 = 1.0_f64,
    beta : Float64 = 0.0_f64,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Nil
    validate_gemv!(y, a, x, m, k, backend)
    return if m == 0

    y_ptr = y.to_unsafe
    beta_zero = (beta == 0.0_f64)
    if k == 0
      if beta_zero
        m.times { |i| y_ptr[i] = 0.0_f64 }
      else
        m.times { |i| y_ptr[i] = beta * y_ptr[i] }
      end
      return
    end

    a_ptr = a.to_unsafe
    x_ptr = x.to_unsafe
    k_i64 = k.to_i64
    tier = resolve_tier(backend)

    vec_k = case tier
            when TIER_AVX512_FMA then (k & ~7).to_i64
            when TIER_AVX2_FMA   then (k & ~3).to_i64
            when TIER_AVX2       then (k & ~3).to_i64
            when TIER_SSE2       then (k & ~1).to_i64
            when TIER_NEON       then (k & ~1).to_i64
            else                      0_i64
            end

    out4 = StaticArray(Float64, 4).new(0.0_f64)
    i = 0
    while i + 4 <= m
      a0 = a_ptr + i.to_i64 * k_i64
      a1 = a0 + k_i64
      a2 = a1 + k_i64
      a3 = a2 + k_i64
      s0 = 0.0_f64
      s1 = 0.0_f64
      s2 = 0.0_f64
      s3 = 0.0_f64

      if vec_k > 0
        {% if flag?(:x86_64) %}
          case tier
          when TIER_AVX512_FMA
            SIMD::X86::LinAlg.gemv4_f64_avx512_fma(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          when TIER_AVX2_FMA
            SIMD::X86::LinAlg.gemv4_f64_avx2_fma(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          when TIER_AVX2
            SIMD::X86::LinAlg.gemv4_f64_avx2(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          when TIER_SSE2
            SIMD::X86::LinAlg.gemv4_f64_sse2(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          end
        {% elsif flag?(:aarch64) %}
          if tier == TIER_NEON
            SIMD::ARM::NEONLinAlg.gemv4_f64_neon(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          end
        {% end %}
        s0 = out4[0]
        s1 = out4[1]
        s2 = out4[2]
        s3 = out4[3]
      end

      j = vec_k.to_i32
      while j < k
        xv = x_ptr[j]
        s0 += a0[j] * xv
        s1 += a1[j] * xv
        s2 += a2[j] * xv
        s3 += a3[j] * xv
        j += 1
      end

      if beta_zero
        y_ptr[i] = alpha * s0
        y_ptr[i + 1] = alpha * s1
        y_ptr[i + 2] = alpha * s2
        y_ptr[i + 3] = alpha * s3
      else
        y_ptr[i] = alpha * s0 + beta * y_ptr[i]
        y_ptr[i + 1] = alpha * s1 + beta * y_ptr[i + 1]
        y_ptr[i + 2] = alpha * s2 + beta * y_ptr[i + 2]
        y_ptr[i + 3] = alpha * s3 + beta * y_ptr[i + 3]
      end
      i += 4
    end

    while i < m
      ai = a_ptr + i.to_i64 * k_i64
      sum = 0.0_f64
      if vec_k > 0
        {% if flag?(:x86_64) %}
          sum = case tier
                when TIER_AVX512_FMA then SIMD::X86::LinAlg.dot_f64_avx512_fma(ai, x_ptr, vec_k)
                when TIER_AVX2_FMA   then SIMD::X86::LinAlg.dot_f64_avx2_fma(ai, x_ptr, vec_k)
                when TIER_AVX2       then SIMD::X86::LinAlg.dot_f64_avx2(ai, x_ptr, vec_k)
                when TIER_SSE2       then SIMD::X86::LinAlg.dot_f64_sse2(ai, x_ptr, vec_k)
                else                      0.0_f64
                end
        {% elsif flag?(:aarch64) %}
          sum = SIMD::ARM::NEONLinAlg.dot_f64_neon(ai, x_ptr, vec_k) if tier == TIER_NEON
        {% end %}
      end
      j = vec_k.to_i32
      while j < k
        sum += ai[j] * x_ptr[j]
        j += 1
      end
      y_ptr[i] = beta_zero ? (alpha * sum) : (alpha * sum + beta * y_ptr[i])
      i += 1
    end
  end

  # ---------------------------------------------------------------------------
  # Private GEMM row-tail helpers
  # ---------------------------------------------------------------------------

  private def self.gemm_row_tail_f32(
    a_ptr : Pointer(Float32),
    b_ptr : Pointer(Float32),
    c_ptr : Pointer(Float32),
    row : Int32,
    j_start : Int32,
    j_end : Int32,
    pc : Int32,
    kc_len : Int32,
    k_i64 : Int64,
    n_i64 : Int64,
    alpha : Float32,
    eff_beta : Float32,
    load_c : UInt64,
    tier : Int32,
    w : Int32,
    params : Pointer(UInt64),
    ab : Pointer(Float32),
  ) : Nil
    a_row = a_ptr + row.to_i64 * k_i64 + pc.to_i64
    c_row = c_ptr + row.to_i64 * n_i64
    j = j_start

    if w > 0
      while j + w <= j_end
        params[0] = a_row.address
        params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
        params[4] = (c_row + j.to_i64).address
        {% if flag?(:x86_64) %}
          case tier
          when TIER_AVX512_FMA then SIMD::X86::LinAlg.gemm_1x16_f32_avx512_fma(params, ab)
          when TIER_AVX2_FMA   then SIMD::X86::LinAlg.gemm_1x8_f32_avx2_fma(params, ab)
          when TIER_AVX2       then SIMD::X86::LinAlg.gemm_1x8_f32_avx2(params, ab)
          when TIER_SSE2       then SIMD::X86::LinAlg.gemm_1x4_f32_sse2(params, ab)
          end
        {% elsif flag?(:aarch64) %}
          SIMD::ARM::NEONLinAlg.gemm_1x4_f32_neon(params, ab) if tier == TIER_NEON
        {% end %}
        j += w
      end
    end

    while j < j_end
      sum = 0.0_f32
      b_col = b_ptr + pc.to_i64 * n_i64 + j.to_i64
      p_idx = 0
      while p_idx < kc_len
        sum += a_row[p_idx] * b_col[p_idx.to_i64 * n_i64]
        p_idx += 1
      end
      if load_c == 0_u64
        c_row[j] = alpha * sum
      else
        c_row[j] = alpha * sum + eff_beta * c_row[j]
      end
      j += 1
    end
  end

  private def self.gemm_row_tail_f64(
    a_ptr : Pointer(Float64),
    b_ptr : Pointer(Float64),
    c_ptr : Pointer(Float64),
    row : Int32,
    j_start : Int32,
    j_end : Int32,
    pc : Int32,
    kc_len : Int32,
    k_i64 : Int64,
    n_i64 : Int64,
    alpha : Float64,
    eff_beta : Float64,
    load_c : UInt64,
    tier : Int32,
    w : Int32,
    params : Pointer(UInt64),
    ab : Pointer(Float64),
  ) : Nil
    a_row = a_ptr + row.to_i64 * k_i64 + pc.to_i64
    c_row = c_ptr + row.to_i64 * n_i64
    j = j_start

    if w > 0
      while j + w <= j_end
        params[0] = a_row.address
        params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
        params[4] = (c_row + j.to_i64).address
        {% if flag?(:x86_64) %}
          case tier
          when TIER_AVX512_FMA then SIMD::X86::LinAlg.gemm_1x8_f64_avx512_fma(params, ab)
          when TIER_AVX2_FMA   then SIMD::X86::LinAlg.gemm_1x4_f64_avx2_fma(params, ab)
          when TIER_AVX2       then SIMD::X86::LinAlg.gemm_1x4_f64_avx2(params, ab)
          when TIER_SSE2       then SIMD::X86::LinAlg.gemm_1x2_f64_sse2(params, ab)
          end
        {% elsif flag?(:aarch64) %}
          SIMD::ARM::NEONLinAlg.gemm_1x2_f64_neon(params, ab) if tier == TIER_NEON
        {% end %}
        j += w
      end
    end

    while j < j_end
      sum = 0.0_f64
      b_col = b_ptr + pc.to_i64 * n_i64 + j.to_i64
      p_idx = 0
      while p_idx < kc_len
        sum += a_row[p_idx] * b_col[p_idx.to_i64 * n_i64]
        p_idx += 1
      end
      if load_c == 0_u64
        c_row[j] = alpha * sum
      else
        c_row[j] = alpha * sum + eff_beta * c_row[j]
      end
      j += 1
    end
  end

  # ---------------------------------------------------------------------------
  # Public API: GEMM
  # ---------------------------------------------------------------------------

  # Computes `C = alpha * A * B + beta * C` for row-major `Float32` matrices
  # `A` (`m x k`), `B` (`k x n`), and `C` (`m x n`).
  # When `beta == 0.0_f32`, `C` is overwritten without reading its prior contents (BLAS semantics).
  def self.gemm_f32(
    c : Slice(Float32),
    a : Slice(Float32),
    b : Slice(Float32),
    m : Int32,
    n : Int32,
    k : Int32,
    *,
    alpha : Float32 = 1.0_f32,
    beta : Float32 = 0.0_f32,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Nil
    validate_gemm!(c, a, b, m, n, k, backend)
    return if m == 0 || n == 0

    c_ptr = c.to_unsafe
    beta_zero = (beta == 0.0_f32)
    if k == 0
      total = m.to_i64 * n.to_i64
      idx = 0_i64
      if beta_zero
        while idx < total
          c_ptr[idx] = 0.0_f32
          idx += 1
        end
      else
        while idx < total
          c_ptr[idx] = beta * c_ptr[idx]
          idx += 1
        end
      end
      return
    end

    a_ptr = a.to_unsafe
    b_ptr = b.to_unsafe
    k_i64 = k.to_i64
    n_i64 = n.to_i64
    tier = resolve_tier(backend)

    nr, w = case tier
            when TIER_AVX512_FMA then {32, 16}
            when TIER_AVX2_FMA   then {16, 8}
            when TIER_AVX2       then {16, 8}
            when TIER_SSE2       then {4, 4}
            when TIER_NEON       then {4, 4}
            else                      {0, 0}
            end

    params = StaticArray(UInt64, 8).new(0_u64)
    params[1] = (k_i64 * 4_i64).to_u64
    params[3] = (n_i64 * 4_i64).to_u64
    params[5] = (n_i64 * 4_i64).to_u64
    ab = StaticArray(Float32, 2).new(0.0_f32)
    ab[0] = alpha

    mc = 64
    nc = 128
    kc = 64

    jc = 0
    while jc < n
      j_end = jc + nc < n ? jc + nc : n
      pc = 0
      while pc < k
        p_end = pc + kc < k ? pc + kc : k
        kc_len = p_end - pc
        first_k = (pc == 0)
        eff_beta = first_k ? beta : 1.0_f32
        load_c = (first_k && beta_zero) ? 0_u64 : 1_u64
        params[6] = kc_len.to_u64
        params[7] = load_c
        ab[1] = eff_beta

        ic = 0
        while ic < m
          i_end = ic + mc < m ? ic + mc : m
          if tier == TIER_SCALAR
            i = ic
            while i < i_end
              gemm_row_tail_f32(
                a_ptr, b_ptr, c_ptr, i, jc, j_end, pc, kc_len,
                k_i64, n_i64, alpha, eff_beta, load_c, tier, 0,
                params.to_unsafe, ab.to_unsafe
              )
              i += 1
            end
          else
            i = ic
            while i + 4 <= i_end
              j = jc
              while j + nr <= j_end
                params[0] = (a_ptr + i.to_i64 * k_i64 + pc.to_i64).address
                params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
                params[4] = (c_ptr + i.to_i64 * n_i64 + j.to_i64).address
                {% if flag?(:x86_64) %}
                  case tier
                  when TIER_AVX512_FMA then SIMD::X86::LinAlg.gemm_4x32_f32_avx512_fma(params.to_unsafe, ab.to_unsafe)
                  when TIER_AVX2_FMA   then SIMD::X86::LinAlg.gemm_4x16_f32_avx2_fma(params.to_unsafe, ab.to_unsafe)
                  when TIER_AVX2       then SIMD::X86::LinAlg.gemm_4x16_f32_avx2(params.to_unsafe, ab.to_unsafe)
                  when TIER_SSE2       then SIMD::X86::LinAlg.gemm_4x4_f32_sse2(params.to_unsafe, ab.to_unsafe)
                  end
                {% elsif flag?(:aarch64) %}
                  SIMD::ARM::NEONLinAlg.gemm_4x4_f32_neon(params.to_unsafe, ab.to_unsafe) if tier == TIER_NEON
                {% end %}
                j += nr
              end
              if j < j_end
                r = 0
                while r < 4
                  gemm_row_tail_f32(
                    a_ptr, b_ptr, c_ptr, i + r, j, j_end, pc, kc_len,
                    k_i64, n_i64, alpha, eff_beta, load_c, tier, w,
                    params.to_unsafe, ab.to_unsafe
                  )
                  r += 1
                end
              end
              i += 4
            end
            while i < i_end
              gemm_row_tail_f32(
                a_ptr, b_ptr, c_ptr, i, jc, j_end, pc, kc_len,
                k_i64, n_i64, alpha, eff_beta, load_c, tier, w,
                params.to_unsafe, ab.to_unsafe
              )
              i += 1
            end
          end
          ic += mc
        end
        pc += kc
      end
      jc += nc
    end
  end

  # Computes `C = alpha * A * B + beta * C` for row-major `Float64` matrices
  # `A` (`m x k`), `B` (`k x n`), and `C` (`m x n`).
  # When `beta == 0.0_f64`, `C` is overwritten without reading its prior contents (BLAS semantics).
  def self.gemm_f64(
    c : Slice(Float64),
    a : Slice(Float64),
    b : Slice(Float64),
    m : Int32,
    n : Int32,
    k : Int32,
    *,
    alpha : Float64 = 1.0_f64,
    beta : Float64 = 0.0_f64,
    backend : SIMD::Backend = SIMD::Backend::Auto,
  ) : Nil
    validate_gemm!(c, a, b, m, n, k, backend)
    return if m == 0 || n == 0

    c_ptr = c.to_unsafe
    beta_zero = (beta == 0.0_f64)
    if k == 0
      total = m.to_i64 * n.to_i64
      idx = 0_i64
      if beta_zero
        while idx < total
          c_ptr[idx] = 0.0_f64
          idx += 1
        end
      else
        while idx < total
          c_ptr[idx] = beta * c_ptr[idx]
          idx += 1
        end
      end
      return
    end

    a_ptr = a.to_unsafe
    b_ptr = b.to_unsafe
    k_i64 = k.to_i64
    n_i64 = n.to_i64
    tier = resolve_tier(backend)

    nr, w = case tier
            when TIER_AVX512_FMA then {16, 8}
            when TIER_AVX2_FMA   then {8, 4}
            when TIER_AVX2       then {8, 4}
            when TIER_SSE2       then {4, 2}
            when TIER_NEON       then {4, 2}
            else                      {0, 0}
            end

    params = StaticArray(UInt64, 8).new(0_u64)
    params[1] = (k_i64 * 8_i64).to_u64
    params[3] = (n_i64 * 8_i64).to_u64
    params[5] = (n_i64 * 8_i64).to_u64
    ab = StaticArray(Float64, 2).new(0.0_f64)
    ab[0] = alpha

    mc = 64
    nc = 64
    kc = 64

    jc = 0
    while jc < n
      j_end = jc + nc < n ? jc + nc : n
      pc = 0
      while pc < k
        p_end = pc + kc < k ? pc + kc : k
        kc_len = p_end - pc
        first_k = (pc == 0)
        eff_beta = first_k ? beta : 1.0_f64
        load_c = (first_k && beta_zero) ? 0_u64 : 1_u64
        params[6] = kc_len.to_u64
        params[7] = load_c
        ab[1] = eff_beta

        ic = 0
        while ic < m
          i_end = ic + mc < m ? ic + mc : m
          if tier == TIER_SCALAR
            i = ic
            while i < i_end
              gemm_row_tail_f64(
                a_ptr, b_ptr, c_ptr, i, jc, j_end, pc, kc_len,
                k_i64, n_i64, alpha, eff_beta, load_c, tier, 0,
                params.to_unsafe, ab.to_unsafe
              )
              i += 1
            end
          else
            i = ic
            while i + 4 <= i_end
              j = jc
              while j + nr <= j_end
                params[0] = (a_ptr + i.to_i64 * k_i64 + pc.to_i64).address
                params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
                params[4] = (c_ptr + i.to_i64 * n_i64 + j.to_i64).address
                {% if flag?(:x86_64) %}
                  case tier
                  when TIER_AVX512_FMA then SIMD::X86::LinAlg.gemm_4x16_f64_avx512_fma(params.to_unsafe, ab.to_unsafe)
                  when TIER_AVX2_FMA   then SIMD::X86::LinAlg.gemm_4x8_f64_avx2_fma(params.to_unsafe, ab.to_unsafe)
                  when TIER_AVX2       then SIMD::X86::LinAlg.gemm_4x8_f64_avx2(params.to_unsafe, ab.to_unsafe)
                  when TIER_SSE2       then SIMD::X86::LinAlg.gemm_4x4_f64_sse2(params.to_unsafe, ab.to_unsafe)
                  end
                {% elsif flag?(:aarch64) %}
                  SIMD::ARM::NEONLinAlg.gemm_4x4_f64_neon(params.to_unsafe, ab.to_unsafe) if tier == TIER_NEON
                {% end %}
                j += nr
              end
              if j < j_end
                r = 0
                while r < 4
                  gemm_row_tail_f64(
                    a_ptr, b_ptr, c_ptr, i + r, j, j_end, pc, kc_len,
                    k_i64, n_i64, alpha, eff_beta, load_c, tier, w,
                    params.to_unsafe, ab.to_unsafe
                  )
                  r += 1
                end
              end
              i += 4
            end
            while i < i_end
              gemm_row_tail_f64(
                a_ptr, b_ptr, c_ptr, i, jc, j_end, pc, kc_len,
                k_i64, n_i64, alpha, eff_beta, load_c, tier, w,
                params.to_unsafe, ab.to_unsafe
              )
              i += 1
            end
          end
          ic += mc
        end
        pc += kc
      end
      jc += nc
    end
  end
end
