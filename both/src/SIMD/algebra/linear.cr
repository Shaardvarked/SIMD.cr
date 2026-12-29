# Vectorized linear algebra (`SIMD::Algebra::Linear`).
#
# SIMD BLAS-1/2/3 primitives:
# - `axpy_f32` / `axpy_f64`: `y = alpha * x + y`
# - `gemv_f32` / `gemv_f64`: `y = alpha * A * x + beta * y` (4-row micro-kernel)
# - `gemm_f32` / `gemm_f64` compute `C = alpha * A * B + beta * C` with cache
#   blocking and register tiles. SSE2 and plain AVX2 use separate multiply
#   and add instructions. AVX2+FMA, AVX-512+FMA and NEON use fused operations.
#
# Empty outputs return after validation. When `k == 0`, GEMV and GEMM apply
# only the beta term. Both cases bypass dispatch and tracing.
# Trace `n` counts AXPY elements, GEMV columns (`k`) or GEMM output columns (`n`).

require "../core"
require "../runtime/matrix-loops"

{% if flag?(:x86_64) %}
  require "../backends/x86/distances"
  require "../backends/x86/SSE2/distances"
  require "../backends/x86/AVX2/distances"
  require "../backends/x86/AVX-512/distances"
  require "../backends/x86/algebra/linear"
  require "../backends/x86/SSE2/algebra/linear"
  require "../backends/x86/AVX2/algebra/linear"
  require "../backends/x86/AVX-512/algebra/linear"
{% elsif flag?(:aarch64) %}
  require "../backends/ARM/NEON/distances"
  require "../backends/ARM/NEON/algebra/linear"
  require "../backends/ARM/SME/algebra/linear"
{% end %}

module SIMD::Algebra::Linear
  # The kernel sets `resolve_tier` selects from. These codes name kernel sets;
  # they are not the tiers of docs/PLAN.md D4 (`SIMD::CPU.tier`).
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
  # NEON's tier with SME for gemm (docs/PLAN.md D4).
  # :nodoc:
  private TIER_NEON_SME = 6

  # On x86, from this many columns gemv runs the distances' dot kernels (four
  # or eight accumulators from 1 KiB) over the rows after the last four,
  # where its own one-row kernels keep one accumulator. On CI's runners they
  # ran 1.00-2.11x as fast at 128 columns, 1.14-4.48x from 256 to 4,096,
  # 1.00-3.29x from 16 Ki to 64 Ki and 0.95-1.87x from 256 Ki; below 64 some
  # read 0.6-0.95 (`docs/history/BENCHMARKS.md`).
  private GEMV_X86_DOT_MIN = 128

  # Selects the initial kernel set by CPU features and tier ceiling (docs/PLAN.md D4).
  # For `Auto`, axpy and gemv then require one vector of input. On AArch64,
  # gemm can promote NEON to SME, subject to a shape check for `Auto`.
  private def self.resolve_tier(backend : SIMD::Backend) : Int32
    t = SIMD::CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512? && SIMD::CPU.fma?
        TIER_AVX512_FMA
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma?
        TIER_AVX2_FMA
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2)
        TIER_AVX2
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2)
        TIER_SSE2
      else
        TIER_SCALAR
      end
    {% elsif flag?(:aarch64) %}
      t >= 1 && SIMD::CPU.supported?(SIMD::Backend::NEON) ? TIER_NEON : TIER_SCALAR
    {% else %}
      TIER_SCALAR
    {% end %}
  end

  # The suffix a kernel set's kernels share, for dispatch events
  # (docs/PLAN.md D8).
  private def self.tier_suffix(tier : Int32) : String
    case tier
    when TIER_AVX512_FMA then "avx512_fma"
    when TIER_AVX2_FMA   then "avx2_fma"
    when TIER_AVX2       then "avx2"
    when TIER_SSE2       then "sse2"
    when TIER_NEON       then "neon"
    when TIER_NEON_SME   then "neon_sme"
    else                      "scalar"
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
    done = SIMD::CPU.trace? ? axpy_f32_traced(y_ptr, alpha, x_ptr, len, backend) : axpy_f32_by_tier(y_ptr, alpha, x_ptr, len, backend) { }

    i = done
    while i < len
      y_ptr[i] = alpha * x_ptr[i] + y_ptr[i]
      i += 1
    end
  end

  # `axpy_f32_by_tier` while a dispatch sink is installed (docs/PLAN.md D8).
  @[NoInline]
  private def self.axpy_f32_traced(y : Pointer(Float32), alpha : Float32, x : Pointer(Float32), len : Int32, backend : SIMD::Backend) : Int32
    ran = "scalar"
    result = axpy_f32_by_tier(y, alpha, x, len, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Algebra::Linear.axpy_f32", len, backend, ran, result)
    result
  end

  # Runs the kernel of the set `resolve_tier` selects, `Auto` from one vector
  # of input and explicit backends at every length (docs/PLAN.md D4); yields
  # its suffix first. Returns how many elements it handled.
  private def self.axpy_f32_by_tier(y : Pointer(Float32), alpha : Float32, x : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : Int32
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      case resolve_tier(backend)
      when TIER_AVX512_FMA
        if exact || len >= 16
          yield "avx512_fma"
          return SIMD::X86::Algebra::Linear.axpy_f32_avx512_fma(y, alpha, x, len)
        end
      when TIER_AVX2_FMA
        if exact || len >= 8
          yield "avx2_fma"
          return SIMD::X86::Algebra::Linear.axpy_f32_avx2_fma(y, alpha, x, len)
        end
      when TIER_AVX2
        if exact || len >= 8
          yield "avx2"
          return SIMD::X86::Algebra::Linear.axpy_f32_avx2(y, alpha, x, len)
        end
      when TIER_SSE2
        if exact || len >= 4
          yield "sse2"
          return SIMD::X86::Algebra::Linear.axpy_f32_sse2(y, alpha, x, len)
        end
      end
    {% elsif flag?(:aarch64) %}
      if resolve_tier(backend) == TIER_NEON && (exact || len >= 4)
        yield "neon"
        return SIMD::ARM::NEON::Algebra::Linear.axpy_f32_neon(y, alpha, x, len)
      end
    {% end %}
    0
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
    done = SIMD::CPU.trace? ? axpy_f64_traced(y_ptr, alpha, x_ptr, len, backend) : axpy_f64_by_tier(y_ptr, alpha, x_ptr, len, backend) { }

    i = done
    while i < len
      y_ptr[i] = alpha * x_ptr[i] + y_ptr[i]
      i += 1
    end
  end

  # `axpy_f64_by_tier` while a dispatch sink is installed (docs/PLAN.md D8).
  @[NoInline]
  private def self.axpy_f64_traced(y : Pointer(Float64), alpha : Float64, x : Pointer(Float64), len : Int32, backend : SIMD::Backend) : Int32
    ran = "scalar"
    result = axpy_f64_by_tier(y, alpha, x, len, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Algebra::Linear.axpy_f64", len, backend, ran, result)
    result
  end

  # Runs the kernel of the set `resolve_tier` selects, `Auto` from one vector
  # of input and explicit backends at every length (docs/PLAN.md D4); yields
  # its suffix first. Returns how many elements it handled.
  private def self.axpy_f64_by_tier(y : Pointer(Float64), alpha : Float64, x : Pointer(Float64), len : Int32, backend : SIMD::Backend, &) : Int32
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      case resolve_tier(backend)
      when TIER_AVX512_FMA
        if exact || len >= 8
          yield "avx512_fma"
          return SIMD::X86::Algebra::Linear.axpy_f64_avx512_fma(y, alpha, x, len)
        end
      when TIER_AVX2_FMA
        if exact || len >= 4
          yield "avx2_fma"
          return SIMD::X86::Algebra::Linear.axpy_f64_avx2_fma(y, alpha, x, len)
        end
      when TIER_AVX2
        if exact || len >= 4
          yield "avx2"
          return SIMD::X86::Algebra::Linear.axpy_f64_avx2(y, alpha, x, len)
        end
      when TIER_SSE2
        if exact || len >= 2
          yield "sse2"
          return SIMD::X86::Algebra::Linear.axpy_f64_sse2(y, alpha, x, len)
        end
      end
    {% elsif flag?(:aarch64) %}
      if resolve_tier(backend) == TIER_NEON && (exact || len >= 2)
        yield "neon"
        return SIMD::ARM::NEON::Algebra::Linear.axpy_f64_neon(y, alpha, x, len)
      end
    {% end %}
    0
  end

  # ---------------------------------------------------------------------------
  # Public API: GEMV
  # ---------------------------------------------------------------------------

  # Computes `y = alpha * A * x + beta * y` for row-major `Float32` matrix `A` (`m x k`).
  # `y` must be disjoint from `a` and `x`.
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
    tier, vec_k = SIMD::CPU.trace? ? gemv_f32_select_traced(k, backend) : gemv_f32_select(k, backend) { }
    {% if flag?(:aarch64) %}
      if tier == TIER_NEON && vec_k * 4 >= SIMD::ARM::NEON::Algebra::Linear::GEMV_WIDE_MIN_BYTES
        return gemv_f32_rows_wide(y_ptr, a_ptr, x_ptr, m, k, alpha, beta, tier, vec_k)
      end
    {% elsif flag?(:x86_64) %}
      if tier != TIER_SCALAR && (m & 3) != 0 && vec_k >= GEMV_X86_DOT_MIN
        return gemv_f32_rows_wide(y_ptr, a_ptr, x_ptr, m, k, alpha, beta, tier, vec_k)
      end
    {% end %}
    gemv_f32_rows(y_ptr, a_ptr, x_ptr, m, k, alpha, beta, tier, vec_k, false)
  end

  # `gemv_f32_select` while a dispatch sink is installed (docs/PLAN.md
  # D8): one event per call, not one per row. gemv reports no `done`, so the
  # event goes out once the set is chosen, and the rows run inline after it.
  @[NoInline]
  private def self.gemv_f32_select_traced(k : Int32, backend : SIMD::Backend) : {Int32, Int64}
    ran = "scalar"
    result = gemv_f32_select(k, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Algebra::Linear.gemv_f32", k, backend, ran)
    result
  end

  # Selects gemv's kernel set once per call: `Auto` from one vector of `x`,
  # explicit backends at every `k` (docs/PLAN.md D4). Yields the set's suffix,
  # then returns the set and how many columns of each row its kernels cover.
  private def self.gemv_f32_select(k : Int32, backend : SIMD::Backend, &) : {Int32, Int64}
    exact = !backend.auto?
    tier = resolve_tier(backend)

    vec_k = case tier
            when TIER_AVX512_FMA then (k & ~15).to_i64
            when TIER_AVX2_FMA   then (k & ~7).to_i64
            when TIER_AVX2       then (k & ~7).to_i64
            when TIER_SSE2       then (k & ~3).to_i64
            when TIER_NEON       then (k & ~3).to_i64
            else                      0_i64
            end
    tier = TIER_SCALAR unless exact || vec_k > 0
    yield tier_suffix(tier)
    {tier, vec_k}
  end

  # gemv's rows: four at a time with the set's 4-row kernel, then one at a
  # time with its dot kernel, each over the first `vec_k` columns; scalar code
  # does the rest. A kernel given `vec_k == 0` (an explicit backend with `k`
  # below one vector) returns at once and leaves `out4` zero. `wide` takes
  # the distances' dot for the rows after the last four, and on NEON (from
  # `GEMV_WIDE_MIN_BYTES` per row) the two-accumulator 4-row kernel. It is
  # positional: called with a named argument, this def compiled to a separate
  # function that LLVM did not inline, so `wide` was no longer a constant in
  # either copy.
  @[AlwaysInline]
  private def self.gemv_f32_rows(y_ptr : Pointer(Float32), a_ptr : Pointer(Float32), x_ptr : Pointer(Float32), m : Int32, k : Int32, alpha : Float32, beta : Float32, tier : Int32, vec_k : Int64, wide : Bool) : Nil
    k_i64 = k.to_i64
    beta_zero = (beta == 0.0_f32)
    out4 = StaticArray(Float32, 4).new(0.0_f32)
    i = SIMD::Loops.each_four_rows(0, m) do |i|
      a0 = a_ptr + i.to_i64 * k_i64
      a1 = a0 + k_i64
      a2 = a1 + k_i64
      a3 = a2 + k_i64
      s0 = 0.0_f32
      s1 = 0.0_f32
      s2 = 0.0_f32
      s3 = 0.0_f32

      if tier != TIER_SCALAR
        {% if flag?(:x86_64) %}
          case tier
          when TIER_AVX512_FMA
            SIMD::X86::Algebra::Linear.gemv4_f32_avx512_fma(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          when TIER_AVX2_FMA
            SIMD::X86::Algebra::Linear.gemv4_f32_avx2_fma(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          when TIER_AVX2
            SIMD::X86::Algebra::Linear.gemv4_f32_avx2(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          when TIER_SSE2
            SIMD::X86::Algebra::Linear.gemv4_f32_sse2(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          end
        {% elsif flag?(:aarch64) %}
          if tier == TIER_NEON
            if wide
              SIMD::ARM::NEON::Algebra::Linear.gemv4_f32_neon_wide(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
            else
              SIMD::ARM::NEON::Algebra::Linear.gemv4_f32_neon(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
            end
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
    end

    while i < m
      ai = a_ptr + i.to_i64 * k_i64
      sum = 0.0_f32
      if tier != TIER_SCALAR
        {% if flag?(:x86_64) %}
          sum = if wide
                  n = vec_k.to_i32
                  case tier
                  when TIER_AVX512_FMA then SIMD::X86::Distances.dot_f32_avx512_fma(ai, x_ptr, n)
                  when TIER_AVX2_FMA   then SIMD::X86::Distances.dot_f32_avx2_fma(ai, x_ptr, n)
                  when TIER_AVX2       then SIMD::X86::Distances.dot_f32_avx2(ai, x_ptr, n)
                  when TIER_SSE2       then SIMD::X86::Distances.dot_f32_sse2(ai, x_ptr, n)
                  else                      0.0_f32
                  end
                else
                  case tier
                  when TIER_AVX512_FMA then SIMD::X86::Algebra::Linear.dot_f32_avx512_fma(ai, x_ptr, vec_k)
                  when TIER_AVX2_FMA   then SIMD::X86::Algebra::Linear.dot_f32_avx2_fma(ai, x_ptr, vec_k)
                  when TIER_AVX2       then SIMD::X86::Algebra::Linear.dot_f32_avx2(ai, x_ptr, vec_k)
                  when TIER_SSE2       then SIMD::X86::Algebra::Linear.dot_f32_sse2(ai, x_ptr, vec_k)
                  else                      0.0_f32
                  end
                end
        {% elsif flag?(:aarch64) %}
          if tier == TIER_NEON
            sum = wide ? SIMD::ARM::NEON::Distances.dot_f32_neon(ai, x_ptr, vec_k.to_i32) : SIMD::ARM::NEON::Algebra::Linear.dot_f32_neon(ai, x_ptr, vec_k)
          end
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

  # gemv's rows with `wide` set, out of line so that the inlined rows of
  # other inputs keep the old kernels' code.
  @[NoInline]
  private def self.gemv_f32_rows_wide(y_ptr : Pointer(Float32), a_ptr : Pointer(Float32), x_ptr : Pointer(Float32), m : Int32, k : Int32, alpha : Float32, beta : Float32, tier : Int32, vec_k : Int64) : Nil
    gemv_f32_rows(y_ptr, a_ptr, x_ptr, m, k, alpha, beta, tier, vec_k, true)
  end

  # Computes `y = alpha * A * x + beta * y` for row-major `Float64` matrix `A` (`m x k`).
  # `y` must be disjoint from `a` and `x`.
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
    tier, vec_k = SIMD::CPU.trace? ? gemv_f64_select_traced(k, backend) : gemv_f64_select(k, backend) { }
    {% if flag?(:aarch64) %}
      if tier == TIER_NEON && vec_k * 8 >= SIMD::ARM::NEON::Algebra::Linear::GEMV_WIDE_MIN_BYTES
        return gemv_f64_rows_wide(y_ptr, a_ptr, x_ptr, m, k, alpha, beta, tier, vec_k)
      end
    {% elsif flag?(:x86_64) %}
      if tier != TIER_SCALAR && (m & 3) != 0 && vec_k >= GEMV_X86_DOT_MIN
        return gemv_f64_rows_wide(y_ptr, a_ptr, x_ptr, m, k, alpha, beta, tier, vec_k)
      end
    {% end %}
    gemv_f64_rows(y_ptr, a_ptr, x_ptr, m, k, alpha, beta, tier, vec_k, false)
  end

  # `gemv_f64_select` while a dispatch sink is installed (docs/PLAN.md
  # D8): one event per call, not one per row. gemv reports no `done`, so the
  # event goes out once the set is chosen, and the rows run inline after it.
  @[NoInline]
  private def self.gemv_f64_select_traced(k : Int32, backend : SIMD::Backend) : {Int32, Int64}
    ran = "scalar"
    result = gemv_f64_select(k, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Algebra::Linear.gemv_f64", k, backend, ran)
    result
  end

  # Selects gemv's kernel set once per call: `Auto` from one vector of `x`,
  # explicit backends at every `k` (docs/PLAN.md D4). Yields the set's suffix,
  # then returns the set and how many columns of each row its kernels cover.
  private def self.gemv_f64_select(k : Int32, backend : SIMD::Backend, &) : {Int32, Int64}
    exact = !backend.auto?
    tier = resolve_tier(backend)

    vec_k = case tier
            when TIER_AVX512_FMA then (k & ~7).to_i64
            when TIER_AVX2_FMA   then (k & ~3).to_i64
            when TIER_AVX2       then (k & ~3).to_i64
            when TIER_SSE2       then (k & ~1).to_i64
            when TIER_NEON       then (k & ~1).to_i64
            else                      0_i64
            end
    tier = TIER_SCALAR unless exact || vec_k > 0
    yield tier_suffix(tier)
    {tier, vec_k}
  end

  # gemv's rows: four at a time with the set's 4-row kernel, then one at a
  # time with its dot kernel, each over the first `vec_k` columns; scalar code
  # does the rest. A kernel given `vec_k == 0` (an explicit backend with `k`
  # below one vector) returns at once and leaves `out4` zero. `wide` takes
  # the distances' dot for the rows after the last four, and on NEON (from
  # `GEMV_WIDE_MIN_BYTES` per row) the two-accumulator 4-row kernel. It is
  # positional: called with a named argument, this def compiled to a separate
  # function that LLVM did not inline, so `wide` was no longer a constant in
  # either copy.
  @[AlwaysInline]
  private def self.gemv_f64_rows(y_ptr : Pointer(Float64), a_ptr : Pointer(Float64), x_ptr : Pointer(Float64), m : Int32, k : Int32, alpha : Float64, beta : Float64, tier : Int32, vec_k : Int64, wide : Bool) : Nil
    k_i64 = k.to_i64
    beta_zero = (beta == 0.0_f64)
    out4 = StaticArray(Float64, 4).new(0.0_f64)
    i = SIMD::Loops.each_four_rows(0, m) do |i|
      a0 = a_ptr + i.to_i64 * k_i64
      a1 = a0 + k_i64
      a2 = a1 + k_i64
      a3 = a2 + k_i64
      s0 = 0.0_f64
      s1 = 0.0_f64
      s2 = 0.0_f64
      s3 = 0.0_f64

      if tier != TIER_SCALAR
        {% if flag?(:x86_64) %}
          case tier
          when TIER_AVX512_FMA
            SIMD::X86::Algebra::Linear.gemv4_f64_avx512_fma(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          when TIER_AVX2_FMA
            SIMD::X86::Algebra::Linear.gemv4_f64_avx2_fma(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          when TIER_AVX2
            SIMD::X86::Algebra::Linear.gemv4_f64_avx2(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          when TIER_SSE2
            SIMD::X86::Algebra::Linear.gemv4_f64_sse2(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
          end
        {% elsif flag?(:aarch64) %}
          if tier == TIER_NEON
            if wide
              SIMD::ARM::NEON::Algebra::Linear.gemv4_f64_neon_wide(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
            else
              SIMD::ARM::NEON::Algebra::Linear.gemv4_f64_neon(a0, a1, a2, a3, x_ptr, vec_k, out4.to_unsafe)
            end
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
    end

    while i < m
      ai = a_ptr + i.to_i64 * k_i64
      sum = 0.0_f64
      if tier != TIER_SCALAR
        {% if flag?(:x86_64) %}
          sum = if wide
                  n = vec_k.to_i32
                  case tier
                  when TIER_AVX512_FMA then SIMD::X86::Distances.dot_f64_avx512_fma(ai, x_ptr, n)
                  when TIER_AVX2_FMA   then SIMD::X86::Distances.dot_f64_avx2_fma(ai, x_ptr, n)
                  when TIER_AVX2       then SIMD::X86::Distances.dot_f64_avx2(ai, x_ptr, n)
                  when TIER_SSE2       then SIMD::X86::Distances.dot_f64_sse2(ai, x_ptr, n)
                  else                      0.0_f64
                  end
                else
                  case tier
                  when TIER_AVX512_FMA then SIMD::X86::Algebra::Linear.dot_f64_avx512_fma(ai, x_ptr, vec_k)
                  when TIER_AVX2_FMA   then SIMD::X86::Algebra::Linear.dot_f64_avx2_fma(ai, x_ptr, vec_k)
                  when TIER_AVX2       then SIMD::X86::Algebra::Linear.dot_f64_avx2(ai, x_ptr, vec_k)
                  when TIER_SSE2       then SIMD::X86::Algebra::Linear.dot_f64_sse2(ai, x_ptr, vec_k)
                  else                      0.0_f64
                  end
                end
        {% elsif flag?(:aarch64) %}
          if tier == TIER_NEON
            sum = wide ? SIMD::ARM::NEON::Distances.dot_f64_neon(ai, x_ptr, vec_k.to_i32) : SIMD::ARM::NEON::Algebra::Linear.dot_f64_neon(ai, x_ptr, vec_k)
          end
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

  # gemv's rows with `wide` set, out of line so that the inlined rows of
  # other inputs keep the old kernels' code.
  @[NoInline]
  private def self.gemv_f64_rows_wide(y_ptr : Pointer(Float64), a_ptr : Pointer(Float64), x_ptr : Pointer(Float64), m : Int32, k : Int32, alpha : Float64, beta : Float64, tier : Int32, vec_k : Int64) : Nil
    gemv_f64_rows(y_ptr, a_ptr, x_ptr, m, k, alpha, beta, tier, vec_k, true)
  end

  # ---------------------------------------------------------------------------
  # Private GEMM row-tail helpers
  # ---------------------------------------------------------------------------

  # The columns a 4-row group leaves to scalar code, for all four rows at
  # once: per column four sums are in flight instead of one row's at a time.
  # Each sum still adds its products in k order, as `gemm_row_tail_f32` and
  # `gemm_row_tail_f64` do, so the results are the same.
  private def self.gemm_cols_tail4(
    a_ptr : Pointer(T),
    b_ptr : Pointer(T),
    c_ptr : Pointer(T),
    row : Int32,
    j_start : Int32,
    j_end : Int32,
    pc : Int32,
    kc_len : Int32,
    k_i64 : Int64,
    n_i64 : Int64,
    alpha : T,
    eff_beta : T,
    load_c : UInt64,
  ) : Nil forall T
    a0 = a_ptr + row.to_i64 * k_i64 + pc.to_i64
    a1 = a0 + k_i64
    a2 = a1 + k_i64
    a3 = a2 + k_i64
    c0 = c_ptr + row.to_i64 * n_i64 + j_start.to_i64
    j = j_start
    while j < j_end
      s0 = T.zero
      s1 = T.zero
      s2 = T.zero
      s3 = T.zero
      b_col = b_ptr + pc.to_i64 * n_i64 + j.to_i64
      p_idx = 0
      while p_idx < kc_len
        bv = b_col[p_idx.to_i64 * n_i64]
        s0 += a0[p_idx] * bv
        s1 += a1[p_idx] * bv
        s2 += a2[p_idx] * bv
        s3 += a3[p_idx] * bv
        p_idx += 1
      end
      c1 = c0 + n_i64
      c2 = c1 + n_i64
      c3 = c2 + n_i64
      if load_c == 0_u64
        c0.value = alpha * s0
        c1.value = alpha * s1
        c2.value = alpha * s2
        c3.value = alpha * s3
      else
        c0.value = alpha * s0 + eff_beta * c0.value
        c1.value = alpha * s1 + eff_beta * c1.value
        c2.value = alpha * s2 + eff_beta * c2.value
        c3.value = alpha * s3 + eff_beta * c3.value
      end
      c0 += 1
      j += 1
    end
  end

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
      {% if flag?(:aarch64) %}
        # NEON's one-row kernels are 32 and 16 wide; the 1 x 4 kernel takes
        # what they leave.
        while tier == TIER_NEON && j_end - j >= 16
          params[0] = a_row.address
          params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
          params[4] = (c_row + j.to_i64).address
          if j_end - j >= 32
            SIMD::ARM::NEON::Algebra::Linear.gemm_1x32_f32_neon(params, ab)
            j += 32
          else
            SIMD::ARM::NEON::Algebra::Linear.gemm_1x16_f32_neon(params, ab)
            j += 16
          end
        end
      {% end %}
      {% if flag?(:x86_64) %}
        # AVX-512, and AVX2 with FMA, run a row 8, 4 or 2 vectors at a time,
        # one accumulator each: a single accumulator waits out the FMA
        # latency at every step of k. The one-vector and masked kernels
        # below take the columns left.
        while tier == TIER_AVX512_FMA && j_end - j >= 32
          params[0] = a_row.address
          params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
          params[4] = (c_row + j.to_i64).address
          if j_end - j >= 128
            SIMD::X86::Algebra::Linear.gemm_1x128_f32_avx512_fma(params, ab)
            j += 128
          elsif j_end - j >= 64
            SIMD::X86::Algebra::Linear.gemm_1x64_f32_avx512_fma(params, ab)
            j += 64
          else
            SIMD::X86::Algebra::Linear.gemm_1x32_f32_avx512_fma(params, ab)
            j += 32
          end
        end
        while tier == TIER_AVX2_FMA && j_end - j >= 16
          params[0] = a_row.address
          params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
          params[4] = (c_row + j.to_i64).address
          if j_end - j >= 64
            SIMD::X86::Algebra::Linear.gemm_1x64_f32_avx2_fma(params, ab)
            j += 64
          elsif j_end - j >= 32
            SIMD::X86::Algebra::Linear.gemm_1x32_f32_avx2_fma(params, ab)
            j += 32
          else
            SIMD::X86::Algebra::Linear.gemm_1x16_f32_avx2_fma(params, ab)
            j += 16
          end
        end
      {% end %}
      while j_end - j >= w
        params[0] = a_row.address
        params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
        params[4] = (c_row + j.to_i64).address
        {% if flag?(:x86_64) %}
          case tier
          when TIER_AVX512_FMA then SIMD::X86::Algebra::Linear.gemm_1x16_f32_avx512_fma(params, ab)
          when TIER_AVX2_FMA   then SIMD::X86::Algebra::Linear.gemm_1x8_f32_avx2_fma(params, ab)
          when TIER_AVX2       then SIMD::X86::Algebra::Linear.gemm_1x8_f32_avx2(params, ab)
          when TIER_SSE2       then SIMD::X86::Algebra::Linear.gemm_1x4_f32_sse2(params, ab)
          end
        {% elsif flag?(:aarch64) %}
          SIMD::ARM::NEON::Algebra::Linear.gemm_1x4_f32_neon(params, ab) if tier == TIER_NEON
        {% end %}
        j += w
      end
      {% if flag?(:x86_64) %}
        # AVX-512, and AVX2 with FMA, take a last block of two or more
        # columns under a mask; a single column is cheaper as the scalar
        # code below.
        if tier == TIER_AVX512_FMA && j_end - j >= 2
          params[0] = a_row.address
          params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
          params[4] = (c_row + j.to_i64).address
          params[8] = (1_u64 << (j_end - j)) &- 1
          SIMD::X86::Algebra::Linear.gemm_1x16_f32_avx512_fma_mask(params, ab)
          j = j_end
        end
        if tier == TIER_AVX2_FMA && j_end - j >= 2
          params[0] = a_row.address
          params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
          params[4] = (c_row + j.to_i64).address
          params[8] = (GEMM_AVX2_MASK.to_unsafe + (8 - 1 * (j_end - j))).address
          SIMD::X86::Algebra::Linear.gemm_1x8_f32_avx2_fma_mask(params, ab)
          j = j_end
        end
      {% end %}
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
      {% if flag?(:aarch64) %}
        # NEON's one-row kernel is 16 wide; the 1 x 2 kernel takes what it leaves.
        while tier == TIER_NEON && j_end - j >= 16
          params[0] = a_row.address
          params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
          params[4] = (c_row + j.to_i64).address
          SIMD::ARM::NEON::Algebra::Linear.gemm_1x16_f64_neon(params, ab)
          j += 16
        end
      {% end %}
      {% if flag?(:x86_64) %}
        # AVX-512, and AVX2 with FMA, run a row 8, 4 or 2 vectors at a time,
        # one accumulator each: a single accumulator waits out the FMA
        # latency at every step of k. The one-vector and masked kernels
        # below take the columns left.
        while tier == TIER_AVX512_FMA && j_end - j >= 16
          params[0] = a_row.address
          params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
          params[4] = (c_row + j.to_i64).address
          if j_end - j >= 64
            SIMD::X86::Algebra::Linear.gemm_1x64_f64_avx512_fma(params, ab)
            j += 64
          elsif j_end - j >= 32
            SIMD::X86::Algebra::Linear.gemm_1x32_f64_avx512_fma(params, ab)
            j += 32
          else
            SIMD::X86::Algebra::Linear.gemm_1x16_f64_avx512_fma(params, ab)
            j += 16
          end
        end
        while tier == TIER_AVX2_FMA && j_end - j >= 8
          params[0] = a_row.address
          params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
          params[4] = (c_row + j.to_i64).address
          if j_end - j >= 32
            SIMD::X86::Algebra::Linear.gemm_1x32_f64_avx2_fma(params, ab)
            j += 32
          elsif j_end - j >= 16
            SIMD::X86::Algebra::Linear.gemm_1x16_f64_avx2_fma(params, ab)
            j += 16
          else
            SIMD::X86::Algebra::Linear.gemm_1x8_f64_avx2_fma(params, ab)
            j += 8
          end
        end
      {% end %}
      while j_end - j >= w
        params[0] = a_row.address
        params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
        params[4] = (c_row + j.to_i64).address
        {% if flag?(:x86_64) %}
          case tier
          when TIER_AVX512_FMA then SIMD::X86::Algebra::Linear.gemm_1x8_f64_avx512_fma(params, ab)
          when TIER_AVX2_FMA   then SIMD::X86::Algebra::Linear.gemm_1x4_f64_avx2_fma(params, ab)
          when TIER_AVX2       then SIMD::X86::Algebra::Linear.gemm_1x4_f64_avx2(params, ab)
          when TIER_SSE2       then SIMD::X86::Algebra::Linear.gemm_1x2_f64_sse2(params, ab)
          end
        {% elsif flag?(:aarch64) %}
          SIMD::ARM::NEON::Algebra::Linear.gemm_1x2_f64_neon(params, ab) if tier == TIER_NEON
        {% end %}
        j += w
      end
      {% if flag?(:x86_64) %}
        # AVX-512, and AVX2 with FMA, take a last block of two or more
        # columns under a mask; a single column is cheaper as the scalar
        # code below.
        if tier == TIER_AVX512_FMA && j_end - j >= 2
          params[0] = a_row.address
          params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
          params[4] = (c_row + j.to_i64).address
          params[8] = (1_u64 << (j_end - j)) &- 1
          SIMD::X86::Algebra::Linear.gemm_1x8_f64_avx512_fma_mask(params, ab)
          j = j_end
        end
        if tier == TIER_AVX2_FMA && j_end - j >= 2
          params[0] = a_row.address
          params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
          params[4] = (c_row + j.to_i64).address
          params[8] = (GEMM_AVX2_MASK.to_unsafe + (8 - 2 * (j_end - j))).address
          SIMD::X86::Algebra::Linear.gemm_1x4_f64_avx2_fma_mask(params, ab)
          j = j_end
        end
      {% end %}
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

  # Whether `Auto` runs gemm on SME, from the shape: measured on the Apple
  # M5 Pro against NEON's kernels, in alternating runs (docs/history/BENCHMARKS.md).
  # An f32 panel is 16 rows by 64 columns, and SME runs it 5-8x as fast as
  # NEON when full: it wins from 8 rows with 32 columns and n * k of 1,024,
  # from 3 rows with 64 columns, 16 steps of k and n * k of 2,048, and with
  # fewer rows from larger n * k, as NEON's one-row kernels are slower than
  # its tiles. An f64 panel is 16 rows by 32 columns at a quarter of the f32
  # rate: SME wins from 8 rows, 32 columns and 16 steps of k, or with 2 or
  # 3 rows and more n * k; NEON's 4 x 8 tiles beat it at 4 rows, so NEON
  # keeps 4 to 7.
  # Explicit `NEON` and `SVE` bypass these shape checks when the CPU
  # supports SME for the element type.
  private def self.gemm_sme_auto_f32?(m : Int32, n : Int32, k : Int32) : Bool
    nk = n.to_i64 * k
    if m >= 8
      n >= 32 && nk >= 1024
    elsif m >= 3
      n >= 64 && k >= 16 && nk >= 2048
    elsif m == 2
      n >= 64 && k >= 16 && nk >= 4096
    else
      n >= 64 && k >= 16 && nk >= 65536
    end
  end

  # The f64 rule; see `gemm_sme_auto_f32?`.
  private def self.gemm_sme_auto_f64?(m : Int32, n : Int32, k : Int32) : Bool
    nk = n.to_i64 * k
    if m >= 8
      n >= 32 && k >= 16
    elsif m == 3
      n >= 64 && nk >= 4096
    elsif m == 2
      n >= 64 && nk >= 16384
    else
      false
    end
  end

  # gemm on SME: one panel of C per call (`SIMD::ARM::SME::Algebra::Linear`), one
  # streaming vector of rows (f32) or two (f64) across all n columns, for
  # each block of k. Blocks of 512 steps of k (256 for f64) ran up to 1.6x
  # as fast as NEON's 64, as C is read and written once per block.
  {% if flag?(:aarch64) %}
    private def self.gemm_f32_sme(c_ptr : Pointer(Float32), a_ptr : Pointer(Float32), b_ptr : Pointer(Float32), m : Int32, n : Int32, k : Int32, alpha : Float32, beta : Float32) : Nil
      buf = uninitialized StaticArray(Float32, 8192)
      rows = SIMD::CPU.sme_vector_bytes // 4
      kc = ::Math.min(512, 8192 // rows)
      gemm_sme_panels(c_ptr, a_ptr, b_ptr, m, n, k, alpha, beta, buf.to_unsafe, rows, kc, 4) do |params, ab|
        SIMD::ARM::SME::Algebra::Linear.gemm_panel_f32_sme(params, ab)
      end
    end

    private def self.gemm_f64_sme(c_ptr : Pointer(Float64), a_ptr : Pointer(Float64), b_ptr : Pointer(Float64), m : Int32, n : Int32, k : Int32, alpha : Float64, beta : Float64) : Nil
      buf = uninitialized StaticArray(Float64, 4096)
      rows = SIMD::CPU.sme_vector_bytes // 4
      kc = ::Math.min(256, 4096 // rows)
      gemm_sme_panels(c_ptr, a_ptr, b_ptr, m, n, k, alpha, beta, buf.to_unsafe, rows, kc, 8) do |params, ab|
        SIMD::ARM::SME::Algebra::Linear.gemm_panel_f64_sme(params, ab)
      end
    end

    # The blocks of k and the panels of rows, shared by both types: beta
    # applies to the first block, and later blocks add to C.
    @[AlwaysInline]
    private def self.gemm_sme_panels(c_ptr : Pointer(T), a_ptr : Pointer(T), b_ptr : Pointer(T), m : Int32, n : Int32, k : Int32, alpha : T, beta : T, buf : Pointer(T), rows : Int32, kc : Int32, esz : Int64, &) : Nil forall T
      k64 = k.to_i64
      n64 = n.to_i64
      params = StaticArray(UInt64, 11).new(0_u64)
      ab = StaticArray(T, 2).new(T.zero)
      ab[0] = alpha
      params[1] = (k64 * esz).to_u64
      params[3] = (n64 * esz).to_u64
      params[5] = (n64 * esz).to_u64
      params[8] = n.to_u64
      params[9] = buf.address
      SIMD::Loops.each_matrix_block(0, k, kc) do |pc, p_end|
        kc_len = p_end &- pc
        ab[1] = pc == 0 ? beta : T.new(1)
        params[10] = (pc == 0 && beta == T.zero) ? 0_u64 : 1_u64
        params[6] = kc_len.to_u64
        params[2] = (b_ptr + pc.to_i64 * n64).address
        SIMD::Loops.each_matrix_block(0, m, rows) do |i, i_end|
          params[0] = (a_ptr + i.to_i64 * k64 + pc).address
          params[4] = (c_ptr + i.to_i64 * n64).address
          params[7] = (i_end &- i).to_u64
          yield params.to_unsafe, ab.to_unsafe
        end
      end
    end
  {% else %}
    private def self.gemm_f32_sme(c_ptr : Pointer(Float32), a_ptr : Pointer(Float32), b_ptr : Pointer(Float32), m : Int32, n : Int32, k : Int32, alpha : Float32, beta : Float32) : Nil
    end

    private def self.gemm_f64_sme(c_ptr : Pointer(Float64), a_ptr : Pointer(Float64), b_ptr : Pointer(Float64), m : Int32, n : Int32, k : Int32, alpha : Float64, beta : Float64) : Nil
    end
  {% end %}

  # Lane masks for the AVX2 gemm `_mask` kernels: at `+ (8 - c)` the first c
  # Int32 lanes are set, and at `+ (8 - 2 * c)` the first c Int64 lanes.
  private GEMM_AVX2_MASK = StaticArray[-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0]

  # gemm packs a panel's full B tiles when B's row stride is a multiple of
  # 4 KiB, where a tile's rows fall in the same few L1 sets, and at least
  # this many rows reuse the packed copy (docs/history/BENCHMARKS.md).
  private GEMM_PACK_MIN_M = 64

  # ---------------------------------------------------------------------------
  # Public API: GEMM
  # ---------------------------------------------------------------------------

  # Computes `C = alpha * A * B + beta * C` for row-major `Float32` matrices
  # `A` (`m x k`), `B` (`k x n`), and `C` (`m x n`).
  # `c` must be disjoint from `a` and `b`.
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
    tier = SIMD::CPU.trace? ? gemm_f32_select_traced(m, n, k, backend) : gemm_f32_select(m, n, k, backend) { }
    if tier == TIER_NEON_SME
      gemm_f32_sme(c_ptr, a_ptr, b_ptr, m, n, k, alpha, beta)
    else
      gemm_f32_tiles(c_ptr, a_ptr, b_ptr, m, n, k, alpha, beta, tier)
    end
  end

  # `gemm_f32_select` while a dispatch sink is installed (docs/PLAN.md
  # D8): one event per call, not one per tile, sent once the set is chosen;
  # the tiles run inline after it.
  @[NoInline]
  private def self.gemm_f32_select_traced(m : Int32, n : Int32, k : Int32, backend : SIMD::Backend) : Int32
    ran = "scalar"
    tier = gemm_f32_select(m, n, k, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Algebra::Linear.gemm_f32", n, backend, ran)
    tier
  end

  # Selects gemm's kernel set once per call (docs/PLAN.md D4) and yields its
  # suffix. gemm has no length floor: the tiles run the set's kernels
  # wherever they fit and scalar code elsewhere. With SME, `Auto` picks SME or
  # NEON by shape (`gemm_sme_auto_f32?`). Explicit `NEON` and `SVE` bypass
  # the shape check. All requests leave a caller's pending ZA save alone.
  private def self.gemm_f32_select(m : Int32, n : Int32, k : Int32, backend : SIMD::Backend, &) : Int32
    tier = resolve_tier(backend)
    if tier == TIER_NEON && (!backend.auto? || gemm_sme_auto_f32?(m, n, k)) && SIMD::CPU.sme_za_available?
      tier = TIER_NEON_SME
    end
    yield tier_suffix(tier)
    tier
  end

  # gemm's cache blocks and register tiles: the set's 4-row kernel on full
  # 4 x NR tiles, its one-row kernel on full widths `w` at the edges, scalar
  # code for the rest.
  @[AlwaysInline]
  private def self.gemm_f32_tiles(c_ptr : Pointer(Float32), a_ptr : Pointer(Float32), b_ptr : Pointer(Float32), m : Int32, n : Int32, k : Int32, alpha : Float32, beta : Float32, tier : Int32) : Nil
    beta_zero = (beta == 0.0_f32)
    k_i64 = k.to_i64
    n_i64 = n.to_i64

    nr, w = case tier
            when TIER_AVX512_FMA then {32, 16}
            when TIER_AVX2_FMA   then {16, 8}
            when TIER_AVX2       then {16, 8}
            when TIER_SSE2       then {4, 4}
            when TIER_NEON       then {16, 4}
            else                      {0, 0}
            end

    params = StaticArray(UInt64, 9).new(0_u64)
    # The panel's full tiles, packed tile by tile (kc x nr each), when B's
    # rows are a multiple of 4 KiB apart: a tile's 64 rows then fall in the
    # same few L1 sets and evict each other.
    packed_buf = uninitialized StaticArray(Float32, 8192)
    packed = packed_buf.to_unsafe
    pack_b = m >= GEMM_PACK_MIN_M && (n_i64 * 4) % 4096 == 0
    params[1] = (k_i64 * 4_i64).to_u64
    params[3] = (n_i64 * 4_i64).to_u64
    params[5] = (n_i64 * 4_i64).to_u64
    ab = StaticArray(Float32, 2).new(0.0_f32)
    ab[0] = alpha

    mc = 64
    nc = 128
    kc = 64

    SIMD::Loops.each_matrix_block(0, n, nc) do |jc, j_end|
      SIMD::Loops.each_matrix_block(0, k, kc) do |pc, p_end|
        kc_len = p_end &- pc
        first_k = (pc == 0)
        eff_beta = first_k ? beta : 1.0_f32
        load_c = (first_k && beta_zero) ? 0_u64 : 1_u64
        params[6] = kc_len.to_u64
        params[7] = load_c
        ab[1] = eff_beta
        j_tiles = nr > 0 ? jc + (j_end - jc) // nr * nr : jc
        pack = pack_b && j_tiles > jc
        if pack
          j = jc
          while j < j_tiles
            dst = packed + (j - jc).to_i64 * kc_len
            src = b_ptr + pc.to_i64 * n_i64 + j.to_i64
            p_idx = 0
            while p_idx < kc_len
              (dst + p_idx.to_i64 * nr).copy_from(src + p_idx.to_i64 * n_i64, nr)
              p_idx += 1
            end
            j += nr
          end
        end
        b_stride = pack ? (nr * 4).to_u64 : (n_i64 * 4_i64).to_u64

        SIMD::Loops.each_matrix_block(0, m, mc) do |ic, i_end|
          if tier == TIER_SCALAR
            i = SIMD::Loops.each_four_rows(ic, i_end) do |i|
              gemm_cols_tail4(a_ptr, b_ptr, c_ptr, i, jc, j_end, pc, kc_len, k_i64, n_i64, alpha, eff_beta, load_c)
            end
            while i < i_end
              gemm_row_tail_f32(
                a_ptr, b_ptr, c_ptr, i, jc, j_end, pc, kc_len,
                k_i64, n_i64, alpha, eff_beta, load_c, tier, 0,
                params.to_unsafe, ab.to_unsafe
              )
              i += 1
            end
          else
            i = SIMD::Loops.each_four_rows(ic, i_end) do |i|
              j = jc
              params[3] = b_stride
              while j_end - j >= nr
                params[0] = (a_ptr + i.to_i64 * k_i64 + pc.to_i64).address
                params[2] = (pack ? packed + (j - jc).to_i64 * kc_len : b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
                params[4] = (c_ptr + i.to_i64 * n_i64 + j.to_i64).address
                {% if flag?(:x86_64) %}
                  case tier
                  when TIER_AVX512_FMA then SIMD::X86::Algebra::Linear.gemm_4x32_f32_avx512_fma(params.to_unsafe, ab.to_unsafe)
                  when TIER_AVX2_FMA   then SIMD::X86::Algebra::Linear.gemm_4x16_f32_avx2_fma(params.to_unsafe, ab.to_unsafe)
                  when TIER_AVX2       then SIMD::X86::Algebra::Linear.gemm_4x16_f32_avx2(params.to_unsafe, ab.to_unsafe)
                  when TIER_SSE2       then SIMD::X86::Algebra::Linear.gemm_4x4_f32_sse2(params.to_unsafe, ab.to_unsafe)
                  end
                {% elsif flag?(:aarch64) %}
                  SIMD::ARM::NEON::Algebra::Linear.gemm_4x16_f32_neon(params.to_unsafe, ab.to_unsafe) if tier == TIER_NEON
                {% end %}
                j += nr
              end
              params[3] = (n_i64 * 4_i64).to_u64
              {% if flag?(:x86_64) %}
                # AVX-512 takes the columns its tiles leave 16 at a time, the
                # last block under a mask. A last single column stays with the
                # scalar code below, which waits on an add per k where the
                # masked kernel waits on a longer FMA.
                while tier == TIER_AVX512_FMA && j_end - j >= 2
                  cols = j_end - j < 16 ? j_end - j : 16
                  params[0] = (a_ptr + i.to_i64 * k_i64 + pc.to_i64).address
                  params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
                  params[4] = (c_ptr + i.to_i64 * n_i64 + j.to_i64).address
                  params[8] = (1_u64 << cols) &- 1
                  SIMD::X86::Algebra::Linear.gemm_4x16_f32_avx512_fma_mask(params.to_unsafe, ab.to_unsafe)
                  j += cols
                end
                # AVX2 with FMA does the same 8 columns at a time, under a lane
                # mask.
                while tier == TIER_AVX2_FMA && j_end - j >= 2
                  cols = j_end - j < 8 ? j_end - j : 8
                  params[0] = (a_ptr + i.to_i64 * k_i64 + pc.to_i64).address
                  params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
                  params[4] = (c_ptr + i.to_i64 * n_i64 + j.to_i64).address
                  params[8] = (GEMM_AVX2_MASK.to_unsafe + (8 - 1 * cols)).address
                  SIMD::X86::Algebra::Linear.gemm_4x8_f32_avx2_fma_mask(params.to_unsafe, ab.to_unsafe)
                  j += cols
                end
              {% end %}
              {% if flag?(:aarch64) %}
                # NEON's 4 x 16 tiles leave up to 15 columns: the 4 x 4
                # kernel takes their multiples of 4 before the row tails.
                while tier == TIER_NEON && j_end - j >= 4
                  params[0] = (a_ptr + i.to_i64 * k_i64 + pc.to_i64).address
                  params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
                  params[4] = (c_ptr + i.to_i64 * n_i64 + j.to_i64).address
                  SIMD::ARM::NEON::Algebra::Linear.gemm_4x4_f32_neon(params.to_unsafe, ab.to_unsafe)
                  j += 4
                end
              {% end %}
              if j < j_end
                # Each row's 1 x w kernel up to `jw`, then the columns left
                # for the four rows together.
                jw = j + (j_end - j) // w * w
                r = 0
                while jw > j && r < 4
                  gemm_row_tail_f32(
                    a_ptr, b_ptr, c_ptr, i + r, j, jw, pc, kc_len,
                    k_i64, n_i64, alpha, eff_beta, load_c, tier, w,
                    params.to_unsafe, ab.to_unsafe
                  )
                  r += 1
                end
                gemm_cols_tail4(a_ptr, b_ptr, c_ptr, i, jw, j_end, pc, kc_len, k_i64, n_i64, alpha, eff_beta, load_c)
              end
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
        end
      end
    end
  end

  # Computes `C = alpha * A * B + beta * C` for row-major `Float64` matrices
  # `A` (`m x k`), `B` (`k x n`), and `C` (`m x n`).
  # `c` must be disjoint from `a` and `b`.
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
    tier = SIMD::CPU.trace? ? gemm_f64_select_traced(m, n, k, backend) : gemm_f64_select(m, n, k, backend) { }
    if tier == TIER_NEON_SME
      gemm_f64_sme(c_ptr, a_ptr, b_ptr, m, n, k, alpha, beta)
    else
      gemm_f64_tiles(c_ptr, a_ptr, b_ptr, m, n, k, alpha, beta, tier)
    end
  end

  # `gemm_f64_select` while a dispatch sink is installed (docs/PLAN.md
  # D8): one event per call, not one per tile, sent once the set is chosen;
  # the tiles run inline after it.
  @[NoInline]
  private def self.gemm_f64_select_traced(m : Int32, n : Int32, k : Int32, backend : SIMD::Backend) : Int32
    ran = "scalar"
    tier = gemm_f64_select(m, n, k, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Algebra::Linear.gemm_f64", n, backend, ran)
    tier
  end

  # Selects gemm's kernel set once per call (docs/PLAN.md D4) and yields its
  # suffix. gemm has no length floor: the tiles run the set's kernels
  # wherever they fit and scalar code elsewhere. With FEAT_SME_F64F64, `Auto`
  # picks SME or NEON by shape (`gemm_sme_auto_f64?`). Explicit `NEON` and
  # `SVE` bypass the shape check but still require available ZA.
  private def self.gemm_f64_select(m : Int32, n : Int32, k : Int32, backend : SIMD::Backend, &) : Int32
    tier = resolve_tier(backend)
    if tier == TIER_NEON && (!backend.auto? || gemm_sme_auto_f64?(m, n, k)) && SIMD::CPU.sme_f64f64? && SIMD::CPU.sme_za_available?
      tier = TIER_NEON_SME
    end
    yield tier_suffix(tier)
    tier
  end

  # gemm's cache blocks and register tiles: the set's 4-row kernel on full
  # 4 x NR tiles, its one-row kernel on full widths `w` at the edges, scalar
  # code for the rest.
  @[AlwaysInline]
  private def self.gemm_f64_tiles(c_ptr : Pointer(Float64), a_ptr : Pointer(Float64), b_ptr : Pointer(Float64), m : Int32, n : Int32, k : Int32, alpha : Float64, beta : Float64, tier : Int32) : Nil
    beta_zero = (beta == 0.0_f64)
    k_i64 = k.to_i64
    n_i64 = n.to_i64

    nr, w = case tier
            when TIER_AVX512_FMA then {16, 8}
            when TIER_AVX2_FMA   then {8, 4}
            when TIER_AVX2       then {8, 4}
            when TIER_SSE2       then {4, 2}
            when TIER_NEON       then {8, 2}
            else                      {0, 0}
            end

    params = StaticArray(UInt64, 9).new(0_u64)
    # The panel's full tiles, packed tile by tile (kc x nr each), when B's
    # rows are a multiple of 4 KiB apart: a tile's 64 rows then fall in the
    # same few L1 sets and evict each other.
    packed_buf = uninitialized StaticArray(Float64, 4096)
    packed = packed_buf.to_unsafe
    pack_b = m >= GEMM_PACK_MIN_M && (n_i64 * 8) % 4096 == 0
    params[1] = (k_i64 * 8_i64).to_u64
    params[3] = (n_i64 * 8_i64).to_u64
    params[5] = (n_i64 * 8_i64).to_u64
    ab = StaticArray(Float64, 2).new(0.0_f64)
    ab[0] = alpha

    mc = 64
    nc = 64
    kc = 64

    SIMD::Loops.each_matrix_block(0, n, nc) do |jc, j_end|
      SIMD::Loops.each_matrix_block(0, k, kc) do |pc, p_end|
        kc_len = p_end &- pc
        first_k = (pc == 0)
        eff_beta = first_k ? beta : 1.0_f64
        load_c = (first_k && beta_zero) ? 0_u64 : 1_u64
        params[6] = kc_len.to_u64
        params[7] = load_c
        ab[1] = eff_beta
        j_tiles = nr > 0 ? jc + (j_end - jc) // nr * nr : jc
        pack = pack_b && j_tiles > jc
        if pack
          j = jc
          while j < j_tiles
            dst = packed + (j - jc).to_i64 * kc_len
            src = b_ptr + pc.to_i64 * n_i64 + j.to_i64
            p_idx = 0
            while p_idx < kc_len
              (dst + p_idx.to_i64 * nr).copy_from(src + p_idx.to_i64 * n_i64, nr)
              p_idx += 1
            end
            j += nr
          end
        end
        b_stride = pack ? (nr * 8).to_u64 : (n_i64 * 8_i64).to_u64

        SIMD::Loops.each_matrix_block(0, m, mc) do |ic, i_end|
          if tier == TIER_SCALAR
            i = SIMD::Loops.each_four_rows(ic, i_end) do |i|
              gemm_cols_tail4(a_ptr, b_ptr, c_ptr, i, jc, j_end, pc, kc_len, k_i64, n_i64, alpha, eff_beta, load_c)
            end
            while i < i_end
              gemm_row_tail_f64(
                a_ptr, b_ptr, c_ptr, i, jc, j_end, pc, kc_len,
                k_i64, n_i64, alpha, eff_beta, load_c, tier, 0,
                params.to_unsafe, ab.to_unsafe
              )
              i += 1
            end
          else
            i = SIMD::Loops.each_four_rows(ic, i_end) do |i|
              j = jc
              params[3] = b_stride
              while j_end - j >= nr
                params[0] = (a_ptr + i.to_i64 * k_i64 + pc.to_i64).address
                params[2] = (pack ? packed + (j - jc).to_i64 * kc_len : b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
                params[4] = (c_ptr + i.to_i64 * n_i64 + j.to_i64).address
                {% if flag?(:x86_64) %}
                  case tier
                  when TIER_AVX512_FMA then SIMD::X86::Algebra::Linear.gemm_4x16_f64_avx512_fma(params.to_unsafe, ab.to_unsafe)
                  when TIER_AVX2_FMA   then SIMD::X86::Algebra::Linear.gemm_4x8_f64_avx2_fma(params.to_unsafe, ab.to_unsafe)
                  when TIER_AVX2       then SIMD::X86::Algebra::Linear.gemm_4x8_f64_avx2(params.to_unsafe, ab.to_unsafe)
                  when TIER_SSE2       then SIMD::X86::Algebra::Linear.gemm_4x4_f64_sse2(params.to_unsafe, ab.to_unsafe)
                  end
                {% elsif flag?(:aarch64) %}
                  SIMD::ARM::NEON::Algebra::Linear.gemm_4x8_f64_neon(params.to_unsafe, ab.to_unsafe) if tier == TIER_NEON
                {% end %}
                j += nr
              end
              params[3] = (n_i64 * 8_i64).to_u64
              {% if flag?(:x86_64) %}
                # AVX-512 takes the columns its tiles leave 8 at a time, the
                # last block under a mask. A last single column stays with the
                # scalar code below, which waits on an add per k where the
                # masked kernel waits on a longer FMA.
                while tier == TIER_AVX512_FMA && j_end - j >= 2
                  cols = j_end - j < 8 ? j_end - j : 8
                  params[0] = (a_ptr + i.to_i64 * k_i64 + pc.to_i64).address
                  params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
                  params[4] = (c_ptr + i.to_i64 * n_i64 + j.to_i64).address
                  params[8] = (1_u64 << cols) &- 1
                  SIMD::X86::Algebra::Linear.gemm_4x8_f64_avx512_fma_mask(params.to_unsafe, ab.to_unsafe)
                  j += cols
                end
                # AVX2 with FMA does the same 4 columns at a time, under a lane
                # mask.
                while tier == TIER_AVX2_FMA && j_end - j >= 2
                  cols = j_end - j < 4 ? j_end - j : 4
                  params[0] = (a_ptr + i.to_i64 * k_i64 + pc.to_i64).address
                  params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
                  params[4] = (c_ptr + i.to_i64 * n_i64 + j.to_i64).address
                  params[8] = (GEMM_AVX2_MASK.to_unsafe + (8 - 2 * cols)).address
                  SIMD::X86::Algebra::Linear.gemm_4x4_f64_avx2_fma_mask(params.to_unsafe, ab.to_unsafe)
                  j += cols
                end
              {% end %}
              {% if flag?(:aarch64) %}
                # NEON's 4 x 8 tiles leave up to 7 columns: the 4 x 4 kernel
                # takes a multiple of 4 before the row tails.
                while tier == TIER_NEON && j_end - j >= 4
                  params[0] = (a_ptr + i.to_i64 * k_i64 + pc.to_i64).address
                  params[2] = (b_ptr + pc.to_i64 * n_i64 + j.to_i64).address
                  params[4] = (c_ptr + i.to_i64 * n_i64 + j.to_i64).address
                  SIMD::ARM::NEON::Algebra::Linear.gemm_4x4_f64_neon(params.to_unsafe, ab.to_unsafe)
                  j += 4
                end
              {% end %}
              if j < j_end
                # Each row's 1 x w kernel up to `jw`, then the columns left
                # for the four rows together.
                jw = j + (j_end - j) // w * w
                r = 0
                while jw > j && r < 4
                  gemm_row_tail_f64(
                    a_ptr, b_ptr, c_ptr, i + r, j, jw, pc, kc_len,
                    k_i64, n_i64, alpha, eff_beta, load_c, tier, w,
                    params.to_unsafe, ab.to_unsafe
                  )
                  r += 1
                end
                gemm_cols_tail4(a_ptr, b_ptr, c_ptr, i, jw, j_end, pc, kc_len, k_i64, n_i64, alpha, eff_beta, load_c)
              end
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
        end
      end
    end
  end
end
