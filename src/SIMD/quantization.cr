# Vectorized quantization (`SIMD::Quantization`).
#
# Quantized INT8/U8xI8 primitives:
# - `dot_u8_i8`: wrapping `Int32` dot product of `UInt8` and `Int8` slices (AVX-512 VNNI / AVX-VNNI / AVX2 / SSE2 / SME2 / NEON I8MM / NEON DotProd / NEON)
# - `dot_i8_i8`: wrapping `Int32` dot product of `Int8` and `Int8` slices (AVX-512 VNNI / AVX-VNNI / AVX2 / SSE2 / SME2 / NEON DotProd / NEON)
# - `quantize_sym_f32_to_i8`: symmetric per-tensor absmax quantization (`Float32 -> Int8`)
# - `dequantize_sym_i8_to_f32`: symmetric dequantization (`Int8 -> Float32`)
# - `gemv_u8_i8_i32`: quantized row-major `y = A * x` with 4-row micro-kernel (AVX-512 VNNI / AVX-VNNI / AVX2 / SSE2 / SME2 / NEON I8MM / NEON DotProd / NEON)
#
# Empty inputs return after validation without dispatch or tracing. GEMV
# with zero columns first clears `y`. For other inputs `Auto` applies the
# operation's length and shape policies (docs/API.md). Explicit backends
# select the best eligible set at or below their tier (docs/PLAN.md D4).

require "./core"
require "./runtime/matrix-loops"

{% if flag?(:x86_64) %}
  require "./backends/x86/quantization"
  require "./backends/x86/SSE2/quantization"
  require "./backends/x86/AVX2/quantization"
  require "./backends/x86/AVX-512/quantization"
{% elsif flag?(:aarch64) %}
  require "./backends/ARM/NEON/quantization"
  require "./backends/ARM/SME/quantization"
{% end %}

module SIMD::Quantization
  # The kernel sets `resolve_dot_tier` and `resolve_f32_tier` select from.
  # These codes name kernel sets; they are not the tiers of docs/PLAN.md D4
  # (`SIMD::CPU.tier`).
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

  # Minimum lengths for the DotProd/I8MM kernels under `Auto`. A
  # `@[TargetFeature]` kernel cannot be inlined into this baseline
  # dispatcher, while the widening NEON kernel is, so on short inputs the
  # call costs more than `sdot`/`usdot` saves. With their masked block for
  # the last `len % 16` bytes, the dot kernels took 0.73-0.87 of the
  # widening kernel's time from 32 to 63 bytes on CI's Neoverse N2 runners,
  # 0.78-0.97 from 36 on V3 (0.99-1.09 at 32) and 0.83-0.99 on the Apple M5
  # Pro. Below 32 N2 still gained, but `usdot` took 1.01-1.27 of the
  # widening kernel's time on V3, and both took 1.24-1.48 at 16 bytes on the
  # M5 Pro (docs/history/BENCHMARKS.md). gemv's rows past the last multiple of four
  # use the same floor. The gemv micro-kernels, with their masked block for
  # the last `k % 16` columns, won from 24 columns on CI's Neoverse N2 and V3
  # runners with 64 rows and with 5; from 20 they lost up to 12% with 5 rows.
  # Shorter inputs keep the widening kernel. These are speed policies, so an
  # explicit backend ignores them (docs/PLAN.md D4).
  # :nodoc:
  private NEON_DOT_EXT_MIN = 32
  # :nodoc:
  private NEON_GEMV_EXT_MIN = 24

  # The fewest bytes the AVX512-VNNI dot products sum as one masked 64-byte
  # block: a whole input below 64 bytes, or what is left after the 64-byte
  # blocks. Fewer bytes run the scalar loop, which on CI's Zen 4, Zen 5 and
  # Granite Rapids runners was as fast or faster below 16 bytes and slower
  # from 16 (docs/history/BENCHMARKS.md). Explicit `AVX512` can select this set
  # for shorter inputs, but the masked block still needs 16 bytes.
  # :nodoc:
  private DOT_MASKED_MIN = 16

  # The fewest columns left after `gemv_u8_i8_i32`'s full column blocks (64
  # for AVX512-VNNI, 16 for the AArch64 DotProd/I8MM kernels) that its 4-row
  # `_tail` kernels sum as one masked block. The scalar column loop costs
  # about as much as the block for one column and more from two, on CI's
  # Zen 4, Zen 5, Neoverse N2 and V3 runners (docs/history/BENCHMARKS.md). Below 64
  # columns AVX512-VNNI starts at `DOT_MASKED_MIN`, and the one-row path
  # follows the dot products.
  # :nodoc:
  private GEMV_MASKED_MIN = 2

  # gemv's two SME2 layouts (`SIMD::ARM::SME::Quantization`), 0 for none.
  # :nodoc:
  private GEMV_SME2_FOUR_ROWS = 1
  # :nodoc:
  private GEMV_SME2_FOUR_VECTORS = 2

  # When `Auto` selects SME2 for gemv, it uses `gemv_four_vectors` from this
  # k (four vectors per row per step, L rows per pass). Below this threshold
  # it uses `gemv_four_rows` (one vector from each of four rows, 4L rows per
  # pass). L counts 32-bit lanes in a streaming vector. On the M5 Pro `gemv_four_rows`
  # ran 1.4-2.4x as fast as NEON at k = 128 and 256 but 0.9-1.5x at k = 512,
  # 1,024 and 2,048 (1.7-3.1x at k = 300, 1,000, 1,500 and 3,000), while
  # `gemv_four_vectors` ran 1.3-1.8x at 512 and 1.4-3.9x from 1,024, apart
  # from runs slowed by other load (docs/history/BENCHMARKS.md).
  # :nodoc:
  private GEMV_SME2_FOUR_VECTORS_K = 512

  # The shortest input `Auto` runs the dot products on SME2 for
  # (`SIMD::ARM::SME::Quantization`). On the M5 Pro they took about NEON's time at
  # 6 KiB and ran 1.2-1.3x as fast at 8 KiB, 1.9-2.0x at 16 KiB and
  # 6.2-7.8x from 256 KiB to 1 MiB (docs/history/BENCHMARKS.md).
  # :nodoc:
  private DOT_SME2_MIN = 8192

  # Selects the 8-bit dot-product kernel set using CPU features, the
  # backend's tier and the operation's length policy (docs/PLAN.md D4).
  # AVX-VNNI belongs to `AVX2`'s tier, DotProd and I8MM to `NEON`'s.
  # `neon_ext` is the AArch64 extension the calling op may use:
  # `TIER_NEON_DOTPROD` (`sdot`, `Int8 x Int8`) or `TIER_NEON_I8MM` (`usdot`,
  # `UInt8 x Int8`), or `TIER_NEON` when an `Auto` call is below the minimum
  # length above, so a short call never reads the extension features. A
  # `UInt8 x Int8` op without I8MM takes DotProd where the CPU has it (Apple
  # M1, Neoverse N1): `sdot` with each `UInt8` biased by `^ 0x80` and
  # `128 * sum` of the signed operand added back. Without either feature, or
  # when they are masked with `SIMD_DISABLE_FEATURES`, the widening NEON
  # kernel runs. When AVX-VNNI wins selection, `Auto` dot products below
  # 32 bytes run the scalar loop. Only gemv sets `vnni_step_down`, so it
  # can use AVX2 for 16 to 31 columns. Other CPUs skip this check.
  private def self.resolve_dot_tier(backend : SIMD::Backend, neon_ext : Int32, len : Int32, vnni_step_down : Bool) : Int32
    t = SIMD::CPU.tier(backend)
    {% if flag?(:x86_64) %}
      # The AVX512-VNNI set's masked tails build their masks with BMI2 `bzhi`.
      if t >= 4 && SIMD::CPU.avx512_vnni? && SIMD::CPU.bmi2?
        TIER_AVX512_VNNI
      elsif t >= 3 && SIMD::CPU.avx_vnni?
        vnni_step_down && backend.auto? && len < 32 ? TIER_AVX2 : TIER_AVX_VNNI
      elsif t >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2)
        TIER_AVX2
      elsif t >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2)
        TIER_SSE2
      else
        TIER_SCALAR
      end
    {% elsif flag?(:aarch64) %}
      if t < 1 || !SIMD::CPU.supported?(SIMD::Backend::NEON)
        TIER_SCALAR
      elsif neon_ext == TIER_NEON_DOTPROD && SIMD::CPU.dotprod?
        TIER_NEON_DOTPROD
      elsif neon_ext == TIER_NEON_I8MM && SIMD::CPU.i8mm?
        TIER_NEON_I8MM
      elsif neon_ext == TIER_NEON_I8MM && SIMD::CPU.dotprod?
        TIER_NEON_DOTPROD
      else
        TIER_NEON
      end
    {% else %}
      TIER_SCALAR
    {% end %}
  end

  # Selects the `Float32` kernel set by CPU alone, the best at or below
  # `backend`'s tier (docs/PLAN.md D4); each pass then guards its own call.
  private def self.resolve_f32_tier(backend : SIMD::Backend) : Int32
    t = SIMD::CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && SIMD::CPU.avx512?
        TIER_AVX512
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

  # The length from which a dot-product kernel set does any work: one block
  # of its main loop (gemv: of columns). The dot products pass
  # `DOT_MASKED_MIN` as `avx512_min`, because they start AVX512-VNNI with a
  # masked block. The DotProd/I8MM sets need none, because `Auto` selects
  # them only from `NEON_DOT_EXT_MIN` or `NEON_GEMV_EXT_MIN`.
  private def self.dot_min(tier : Int32, avx512_min : Int32) : Int32
    case tier
    when TIER_AVX512_VNNI     then avx512_min
    when TIER_AVX_VNNI        then 32
    when TIER_AVX2, TIER_NEON then 16
    when TIER_SSE2            then 8
    else                           0
    end
  end

  # The suffix a kernel set's kernels share, for dispatch events
  # (docs/PLAN.md D8).
  private def self.tier_suffix(tier : Int32) : String
    case tier
    when TIER_AVX512_VNNI  then "avx512_vnni"
    when TIER_AVX_VNNI     then "avx_vnni"
    when TIER_AVX512       then "avx512"
    when TIER_AVX2         then "avx2"
    when TIER_SSE2         then "sse2"
    when TIER_NEON_I8MM    then "neon_i8mm"
    when TIER_NEON_DOTPROD then "neon_dotprod"
    when TIER_NEON         then "neon"
    else                        "scalar"
    end
  end

  # Selects a dot product's or gemv's kernel set once per call: `Auto` takes
  # `neon_ext` from `ext_min` and runs the set from one block (`dot_min`),
  # Scalar below it, not a narrower set, except for gemv's step-down from
  # AVX-VNNI to AVX2 (`resolve_dot_tier`); explicit backends run it at every
  # length (docs/PLAN.md D4). Yields the set's suffix, then returns the set.
  private def self.dot_select(len : Int32, backend : SIMD::Backend, neon_ext : Int32, ext_min : Int32, avx512_min : Int32, vnni_step_down : Bool, &) : Int32
    exact = !backend.auto?
    tier = resolve_dot_tier(backend, (exact || len >= ext_min) ? neon_ext : TIER_NEON, len, vnni_step_down)
    tier = TIER_SCALAR unless exact || len >= dot_min(tier, avx512_min)
    yield tier_suffix(tier)
    tier
  end

  # `dot_select` while a dispatch sink is installed (docs/PLAN.md D8): one
  # event per call, reported once the set is chosen, under `op`, a literal
  # name. The dot kernels return a sum and gemv rows of them, so the event
  # has no `done`, and the work runs inline after it. Its parameters have no
  # defaults: a call that leaves one out goes through a generated wrapper,
  # and LLVM inlined that wrapper, traced body and all, into gemv's
  # untraced path, which grew its stack frame and slowed short calls.
  @[NoInline]
  private def self.dot_select_traced(op : String, len : Int32, backend : SIMD::Backend, neon_ext : Int32, ext_min : Int32, avx512_min : Int32, vnni_step_down : Bool) : Int32
    ran = "scalar"
    tier = dot_select(len, backend, neon_ext, ext_min, avx512_min, vnni_step_down) { |kernel| ran = kernel }
    {% if flag?(:aarch64) %}
      ran = "neon_sme2" if tier >= TIER_NEON && dot_sme2?(len, backend)
    {% end %}
    SIMD::CPU.trace_dispatch(op, len, backend, ran)
    tier
  end

  # gemv's `dot_select_traced`: the event names `neon_sme2` where SME2 takes
  # rows, though the rows past its last pass run the NEON set returned.
  @[NoInline]
  private def self.gemv_select_traced(m : Int32, k : Int32, backend : SIMD::Backend) : Int32
    ran = "scalar"
    tier = dot_select(k, backend, TIER_NEON_I8MM, NEON_GEMV_EXT_MIN, DOT_MASKED_MIN, true) { |kernel| ran = kernel }
    {% if flag?(:aarch64) %}
      ran = "neon_sme2" if tier >= TIER_NEON && gemv_sme2_layout(m, k, backend) != 0
    {% end %}
    SIMD::CPU.trace_dispatch("Quantization.gemv_u8_i8_i32", k, backend, ran)
    tier
  end

  {% if flag?(:aarch64) %}
    # With ZA available, `Auto` runs SME2 from `DOT_SME2_MIN` bytes,
    # explicit `NEON` and `SVE` at every length.
    @[AlwaysInline]
    private def self.dot_sme2?(len : Int32, backend : SIMD::Backend) : Bool
      (!backend.auto? || len >= DOT_SME2_MIN) && SIMD::CPU.sme2? && SIMD::CPU.sme_za_available?
    end

    # SME2 requires a full pass of rows. `Auto` also checks the shape
    # against thresholds measured on the M5 Pro (docs/history/BENCHMARKS.md).
    # For `L <= m < 4L`, explicit `NEON` and `SVE` use `gemv_four_vectors`
    # even below `GEMV_SME2_FOUR_VECTORS_K` so a full pass fits.
    private def self.gemv_sme2_layout(m : Int32, k : Int32, backend : SIMD::Backend) : Int32
      return 0 unless SIMD::CPU.sme2?
      return 0 if backend.auto? && !gemv_sme2_auto?(m, k)
      vl = SIMD::CPU.sme_vector_bytes
      four_vectors = k >= GEMV_SME2_FOUR_VECTORS_K || (!backend.auto? && m < vl)
      return 0 if m < (four_vectors ? vl // 4 : vl)
      return 0 unless SIMD::CPU.sme_za_available?
      four_vectors ? GEMV_SME2_FOUR_VECTORS : GEMV_SME2_FOUR_ROWS
    end

    # `Auto`'s rule for SME2, from the M5 Pro (docs/history/BENCHMARKS.md): from
    # k = 1,024 at any m with a pass (16 rows there; 2.1-2.7x as fast as
    # NEON at 16 rows from k = 2,048); otherwise from 64 rows, 64 columns
    # and 16 KiB of A. Below that the kernels gained little or lost: 64 x 128
    # ran 0.8-1.3x, 128 x 64 0.9-1.2x.
    private def self.gemv_sme2_auto?(m : Int32, k : Int32) : Bool
      return true if k >= 1024
      m >= 64 && k >= 64 && m.to_i64 * k >= 16384
    end

    # Runs the whole passes of `layout` and returns the rows they cover.
    private def self.gemv_u8_i8_i32_sme2(y_ptr : Pointer(Int32), a_ptr : Pointer(UInt8), x_ptr : Pointer(Int8), m : Int32, k : Int32, layout : Int32) : Int32
      vl = SIMD::CPU.sme_vector_bytes
      four_vectors = layout == GEMV_SME2_FOUR_VECTORS
      rows = four_vectors ? vl // 4 : vl
      step = four_vectors ? vl * 4 : vl
      passes = m // rows
      params = uninitialized StaticArray(UInt64, 6)
      params[0] = y_ptr.address
      params[1] = a_ptr.address
      params[2] = x_ptr.address
      params[3] = passes.to_u64
      params[4] = k.to_u64
      params[5] = ((k.to_i64 + step - 1) // step).to_u64
      if four_vectors
        SIMD::ARM::SME::Quantization.gemv_four_vectors(params.to_unsafe)
      else
        SIMD::ARM::SME::Quantization.gemv_four_rows(params.to_unsafe)
      end
      passes * rows
    end
  {% end %}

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
    # The untraced path resolves the set and keeps each kernel's floor in its
    # branch, as before the conversion; only the traced copy goes through
    # `dot_select`. Routing every call through it cost up to 1.5 times
    # `main`'s time at 16 to 64 bytes on CI's runners (docs/PLAN.md D8).
    exact = !backend.auto?
    tier = SIMD::CPU.trace? ? dot_select_traced("Quantization.dot_u8_i8", len, backend, TIER_NEON_I8MM, NEON_DOT_EXT_MIN, DOT_MASKED_MIN, false) : resolve_dot_tier(backend, (exact || len >= NEON_DOT_EXT_MIN) ? TIER_NEON_I8MM : TIER_NEON, len, false)
    acc = 0_i32
    done = 0

    {% if flag?(:x86_64) %}
      case tier
      when TIER_AVX512_VNNI
        if exact || len >= 64
          acc, done = SIMD::X86::Quantization.dot_u8_i8_avx512_vnni(a_ptr, b_ptr, len)
          return acc if done == len
          return acc &+ SIMD::X86::Quantization.dot_u8_i8_tail_avx512_vnni(a_ptr + done, b_ptr + done, len &- done) if len &- done >= DOT_MASKED_MIN
        elsif len >= DOT_MASKED_MIN
          return SIMD::X86::Quantization.dot_u8_i8_tail_avx512_vnni(a_ptr, b_ptr, len)
        end
      when TIER_AVX_VNNI
        acc, done = SIMD::X86::Quantization.dot_u8_i8_avx_vnni(a_ptr, b_ptr, len) if exact || len >= 32
      when TIER_AVX2
        acc, done = SIMD::X86::Quantization.dot_u8_i8_avx2(a_ptr, b_ptr, len) if exact || len >= 16
      when TIER_SSE2
        acc, done = SIMD::X86::Quantization.dot_u8_i8_sse2(a_ptr, b_ptr, len) if exact || len >= 8
      end
    {% elsif flag?(:aarch64) %}
      return SIMD::ARM::SME::Quantization.dot_u8_i8(a_ptr, b_ptr, len.to_i64) if tier >= TIER_NEON && dot_sme2?(len, backend)
      case tier
      when TIER_NEON_I8MM
        return dot_u8_i8_neon_i8mm(a_ptr, b_ptr, len)
      when TIER_NEON_DOTPROD
        return dot_u8_i8_neon_dotprod(a_ptr, b_ptr, len)
      when TIER_NEON
        if exact || len >= 16
          acc, done = SIMD::ARM::NEON::Quantization.dot_u8_i8_neon(a_ptr, b_ptr, len)
          return acc if done == len
          return acc &+ SIMD::ARM::NEON::Quantization.dot_u8_i8_tail_neon(a_ptr + (len &- 16), b_ptr + (len &- 16), len & 15) if done > 0
        end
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
    # Resolved inline as in `dot_u8_i8`, with each kernel's floor in its branch.
    exact = !backend.auto?
    tier = SIMD::CPU.trace? ? dot_select_traced("Quantization.dot_i8_i8", len, backend, TIER_NEON_DOTPROD, NEON_DOT_EXT_MIN, DOT_MASKED_MIN, false) : resolve_dot_tier(backend, (exact || len >= NEON_DOT_EXT_MIN) ? TIER_NEON_DOTPROD : TIER_NEON, len, false)
    acc = 0_i32
    done = 0

    {% if flag?(:x86_64) %}
      case tier
      when TIER_AVX512_VNNI
        if exact || len >= 64
          acc, done = SIMD::X86::Quantization.dot_i8_i8_avx512_vnni(a_ptr, b_ptr, len)
          return acc if done == len
          return acc &+ SIMD::X86::Quantization.dot_i8_i8_tail_avx512_vnni(a_ptr + done, b_ptr + done, len &- done) if len &- done >= DOT_MASKED_MIN
        elsif len >= DOT_MASKED_MIN
          return SIMD::X86::Quantization.dot_i8_i8_tail_avx512_vnni(a_ptr, b_ptr, len)
        end
      when TIER_AVX_VNNI
        acc, done = SIMD::X86::Quantization.dot_i8_i8_avx_vnni(a_ptr, b_ptr, len) if exact || len >= 32
      when TIER_AVX2
        acc, done = SIMD::X86::Quantization.dot_i8_i8_avx2(a_ptr, b_ptr, len) if exact || len >= 16
      when TIER_SSE2
        acc, done = SIMD::X86::Quantization.dot_i8_i8_sse2(a_ptr, b_ptr, len) if exact || len >= 8
      end
    {% elsif flag?(:aarch64) %}
      return SIMD::ARM::SME::Quantization.dot_i8_i8(a_ptr, b_ptr, len.to_i64) if tier >= TIER_NEON && dot_sme2?(len, backend)
      case tier
      when TIER_NEON_DOTPROD
        return dot_i8_i8_neon_dotprod(a_ptr, b_ptr, len)
      when TIER_NEON
        if exact || len >= 16
          acc, done = SIMD::ARM::NEON::Quantization.dot_i8_i8_neon(a_ptr, b_ptr, len)
          return acc if done == len
          return acc &+ SIMD::ARM::NEON::Quantization.dot_i8_i8_tail_neon(a_ptr + (len &- 16), b_ptr + (len &- 16), len & 15) if done > 0
        end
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
  # Returns `scale = max(|src|) / 127.0_f32` or zero for empty input.
  # All-zero input clears `dst`. If `127.0_f32 / max_abs` is non-finite,
  # even for a tiny normal maximum, quantization runs in scalar Float64.
  # The returned Float32 scale can underflow to zero for subnormal maxima
  # even when `dst` contains nonzero values.
  # Rounding to nearest with ties to even assumes the default floating-point environment.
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

    if SIMD::CPU.trace?
      quantize_sym_f32_to_i8_traced(dst, src.to_unsafe, len, backend)
    else
      quantize_sym_f32_to_i8_passes(dst, src.to_unsafe, len, backend) { }
    end
  end

  # One `trace?` check per nonempty call (docs/PLAN.md D8). Only the
  # Float32 quantization path reports `/quantize` after `/max_abs`.
  @[NoInline]
  private def self.quantize_sym_f32_to_i8_traced(dst : Slice(Int8), src_ptr : Pointer(Float32), len : Int32, backend : SIMD::Backend) : Float32
    quantize_sym_f32_to_i8_passes(dst, src_ptr, len, backend) { |op, kernel, done| SIMD::CPU.trace_dispatch(op, len, backend, kernel, done) }
  end

  # `quantize_sym_f32_to_i8`'s two passes. Each runs the kernel of the set
  # `resolve_f32_tier` selects, `Auto` from one block of that kernel and
  # explicit backends at every length (docs/PLAN.md D4), then the scalar
  # tail. After each pass's kernel, yields its op, the kernel it ran and
  # `done` (nil for the max-abs reduction). Zero fill and scalar Float64
  # quantization both finish without a second dispatch.
  private def self.quantize_sym_f32_to_i8_passes(dst : Slice(Int8), src_ptr : Pointer(Float32), len : Int32, backend : SIMD::Backend, &) : Float32
    dst_ptr = dst.to_unsafe
    tier = resolve_f32_tier(backend)
    exact = !backend.auto?

    # Pass 1: vectorized max(|src[i]|) in IEEE-754 unsigned magnitude bits
    max_bits = 0_u32
    done1 = 0
    ran = "scalar"

    {% if flag?(:x86_64) %}
      case tier
      when TIER_AVX512
        if exact || len >= 16
          ran = "avx512"
          max_bits, done1 = SIMD::X86::Quantization.max_abs_bits_f32_avx512(src_ptr, len)
        end
      when TIER_AVX2
        if exact || len >= 8
          ran = "avx2"
          max_bits, done1 = SIMD::X86::Quantization.max_abs_bits_f32_avx2(src_ptr, len)
        end
      when TIER_SSE2
        if exact || len >= 4
          ran = "sse2"
          max_bits, done1 = SIMD::X86::Quantization.max_abs_bits_f32_sse2(src_ptr, len)
        end
      end
    {% elsif flag?(:aarch64) %}
      if tier == TIER_NEON && (exact || len >= 4)
        ran = "neon"
        max_bits, done1 = SIMD::ARM::NEON::Quantization.max_abs_bits_f32_neon(src_ptr, len)
      end
    {% end %}
    yield "Quantization.quantize_sym_f32_to_i8/max_abs", ran, nil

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
      # The Float32 inverse can overflow even for small normal maxima.
      # Quantize in Float64 and return the original Float32 scale.
      inv_scale_f64 = 127.0_f64 / max_abs.to_f64
      len.times do |idx|
        v = (src_ptr[idx].to_f64 * inv_scale_f64).clamp(-127.0_f64, 127.0_f64).round_even
        dst_ptr[idx] = v.to_i32.to_i8
      end
      return scale
    end

    # Pass 2 scales, clamps to [-127, 127] and rounds. The x86 vector
    # conversions follow MXCSR, which defaults to nearest with ties to even.
    done2 = 0
    ran = "scalar"

    {% if flag?(:x86_64) %}
      case tier
      when TIER_AVX512
        if exact || len >= 16
          ran = "avx512"
          done2 = SIMD::X86::Quantization.quantize_sym_f32_to_i8_avx512(dst_ptr, src_ptr, inv_scale, len)
        end
      when TIER_AVX2
        if exact || len >= 16
          ran = "avx2"
          done2 = SIMD::X86::Quantization.quantize_sym_f32_to_i8_avx2(dst_ptr, src_ptr, inv_scale, len)
        end
      when TIER_SSE2
        if exact || len >= 16
          ran = "sse2"
          done2 = SIMD::X86::Quantization.quantize_sym_f32_to_i8_sse2(dst_ptr, src_ptr, inv_scale, len)
        end
      end
    {% elsif flag?(:aarch64) %}
      if tier == TIER_NEON && (exact || len >= 16)
        ran = "neon"
        done2 = SIMD::ARM::NEON::Quantization.quantize_sym_f32_to_i8_neon(dst_ptr, src_ptr, inv_scale, len)
      end
    {% end %}
    yield "Quantization.quantize_sym_f32_to_i8/quantize", ran, done2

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
    done = SIMD::CPU.trace? ? dequantize_sym_i8_to_f32_traced(dst_ptr, src_ptr, scale, len, backend) : dequantize_sym_i8_to_f32_by_tier(dst_ptr, src_ptr, scale, len, backend) { }

    i = done
    while i < len
      dst_ptr[i] = src_ptr[i].to_f32 * scale
      i += 1
    end
  end

  # `dequantize_sym_i8_to_f32_by_tier` while a dispatch sink is installed
  # (docs/PLAN.md D8).
  @[NoInline]
  private def self.dequantize_sym_i8_to_f32_traced(dst : Pointer(Float32), src : Pointer(Int8), scale : Float32, len : Int32, backend : SIMD::Backend) : Int32
    ran = "scalar"
    result = dequantize_sym_i8_to_f32_by_tier(dst, src, scale, len, backend) { |kernel| ran = kernel }
    SIMD::CPU.trace_dispatch("Quantization.dequantize_sym_i8_to_f32", len, backend, ran, result)
    result
  end

  # Runs the kernel of the set `resolve_f32_tier` selects, `Auto` from one
  # block of that kernel and explicit backends at every length (docs/PLAN.md
  # D4); yields its suffix first. Returns how many elements it handled.
  private def self.dequantize_sym_i8_to_f32_by_tier(dst : Pointer(Float32), src : Pointer(Int8), scale : Float32, len : Int32, backend : SIMD::Backend, &) : Int32
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      case resolve_f32_tier(backend)
      when TIER_AVX512
        if exact || len >= 16
          yield "avx512"
          return SIMD::X86::Quantization.dequantize_sym_i8_to_f32_avx512(dst, src, scale, len)
        end
      when TIER_AVX2
        if exact || len >= 8
          yield "avx2"
          return SIMD::X86::Quantization.dequantize_sym_i8_to_f32_avx2(dst, src, scale, len)
        end
      when TIER_SSE2
        if exact || len >= 4
          yield "sse2"
          return SIMD::X86::Quantization.dequantize_sym_i8_to_f32_sse2(dst, src, scale, len)
        end
      end
    {% elsif flag?(:aarch64) %}
      if resolve_f32_tier(backend) == TIER_NEON && (exact || len >= 16)
        yield "neon"
        return SIMD::ARM::NEON::Quantization.dequantize_sym_i8_to_f32_neon(dst, src, scale, len)
      end
    {% end %}
    0
  end

  # ---------------------------------------------------------------------------
  # Public API: gemv_u8_i8_i32
  # ---------------------------------------------------------------------------

  # Computes row-major `y[r] = dot_u8_i8(a[r*k, k], x)` with wrapping `Int32`
  # sums. `y` must be disjoint from `a` and `x`. Four-row kernels reuse each
  # loaded `x` vector across four rows. SME2 processes whole passes of rows.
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
    # One event per call, with `n = k`, not one per row (docs/PLAN.md D8).
    tier = SIMD::CPU.trace? ? gemv_select_traced(m, k, backend) : dot_select(k, backend, TIER_NEON_I8MM, NEON_GEMV_EXT_MIN, DOT_MASKED_MIN, true) { }
    {% if flag?(:aarch64) %}
      # SME2 takes the rows its whole passes cover; the NEON set chosen
      # above runs the rest.
      if tier >= TIER_NEON && (layout = gemv_sme2_layout(m, k, backend)) != 0
        rows = gemv_u8_i8_i32_sme2(y_ptr, a_ptr, x_ptr, m, k, layout)
        return if rows == m
        y_ptr += rows
        a_ptr += rows.to_i64 * k64
        m -= rows
      end
      # A masked block finishes the last `k % 16` columns from
      # `GEMV_MASKED_MIN` of them, in separate functions picked here.
      masked = k >= 16 && (k & 15) >= GEMV_MASKED_MIN
      if tier == TIER_NEON_I8MM
        masked ? gemv_u8_i8_i32_neon_i8mm_masked(y_ptr, a_ptr, x_ptr, m, k) : gemv_u8_i8_i32_neon_i8mm(y_ptr, a_ptr, x_ptr, m, k)
        return
      elsif tier == TIER_NEON_DOTPROD
        masked ? gemv_u8_i8_i32_neon_dotprod_masked(y_ptr, a_ptr, x_ptr, m, k) : gemv_u8_i8_i32_neon_dotprod(y_ptr, a_ptr, x_ptr, m, k)
        return
      end
    {% end %}
    # Rows four at a time with the set's 4-row kernel, then one at a time
    # with its dot kernel, each over the columns its blocks cover; scalar code
    # does the rest. `dot_select` gives `Auto` a set only where `k` covers one
    # block, or `DOT_MASKED_MIN` columns for AVX512-VNNI. For 16 to 31
    # columns it steps down from AVX-VNNI to AVX2. An explicit backend can
    # select a kernel below its minimum, leaving `out4` zero.
    # AVX512-VNNI sums the last `k % 64` columns as one masked block with the
    # `_tail_` kernels, chosen here once per call: in the 4-row path from
    # `GEMV_MASKED_MIN` columns after a 64-column block, or from
    # `DOT_MASKED_MIN` below 64; in the one-row path from `DOT_MASKED_MIN`.
    # The AVX-VNNI and AVX2 4-row kernels' `_tail` forms add one block that
    # ends at column `k`, from `GEMV_MASKED_MIN` columns past a full block.
    # Their one-row dot kernels leave the remaining columns to the scalar loop.
    out4 = StaticArray(Int32, 4).new(0_i32)
    rest = k & 63
    masked4 = rest >= (k >= 64 ? GEMV_MASKED_MIN : DOT_MASKED_MIN)
    masked1 = rest >= DOT_MASKED_MIN
    masked_vnni = k >= 32 && (k & 31) >= GEMV_MASKED_MIN
    masked_avx2 = k >= 16 && (k & 15) >= GEMV_MASKED_MIN

    r = SIMD::Loops.each_four_rows(0, m) do |r|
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
          if masked4
            SIMD::X86::Quantization.gemv4_u8_i8_tail_avx512_vnni(a0, a1, a2, a3, x_ptr, vl, rest, out4.to_unsafe)
            done = k
          else
            SIMD::X86::Quantization.gemv4_u8_i8_avx512_vnni(a0, a1, a2, a3, x_ptr, vl, out4.to_unsafe)
            done = vl.to_i32
          end
        when TIER_AVX_VNNI
          vl = (k & ~31).to_i64
          if masked_vnni
            SIMD::X86::Quantization.gemv4_u8_i8_avx_vnni_tail(a0, a1, a2, a3, x_ptr, vl, k & 31, out4.to_unsafe)
            done = k
          else
            SIMD::X86::Quantization.gemv4_u8_i8_avx_vnni(a0, a1, a2, a3, x_ptr, vl, out4.to_unsafe)
            done = vl.to_i32
          end
        when TIER_AVX2
          vl = (k & ~15).to_i64
          if masked_avx2
            SIMD::X86::Quantization.gemv4_u8_i8_avx2_tail(a0, a1, a2, a3, x_ptr, vl, k & 15, out4.to_unsafe)
            done = k
          else
            SIMD::X86::Quantization.gemv4_u8_i8_avx2(a0, a1, a2, a3, x_ptr, vl, out4.to_unsafe)
            done = vl.to_i32
          end
        when TIER_SSE2
          vl = (k & ~7).to_i64
          SIMD::X86::Quantization.gemv4_u8_i8_sse2(a0, a1, a2, a3, x_ptr, vl, out4.to_unsafe)
          done = vl.to_i32
        end
      {% elsif flag?(:aarch64) %}
        if tier == TIER_NEON
          vl = (k & ~15).to_i64
          SIMD::ARM::NEON::Quantization.gemv4_u8_i8_neon(a0, a1, a2, a3, x_ptr, vl, out4.to_unsafe)
          done = vl.to_i32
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
    end

    while r < m
      ar = a_ptr + r.to_i64 * k64
      acc = 0_i32
      done = 0

      {% if flag?(:x86_64) %}
        case tier
        when TIER_AVX512_VNNI
          acc, done = SIMD::X86::Quantization.dot_u8_i8_avx512_vnni(ar, x_ptr, k)
          if masked1
            acc = acc &+ SIMD::X86::Quantization.dot_u8_i8_tail_avx512_vnni(ar + done, x_ptr + done, rest)
            done = k
          end
        when TIER_AVX_VNNI
          acc, done = SIMD::X86::Quantization.dot_u8_i8_avx_vnni(ar, x_ptr, k)
        when TIER_AVX2
          acc, done = SIMD::X86::Quantization.dot_u8_i8_avx2(ar, x_ptr, k)
        when TIER_SSE2
          acc, done = SIMD::X86::Quantization.dot_u8_i8_sse2(ar, x_ptr, k)
        end
      {% elsif flag?(:aarch64) %}
        if tier == TIER_NEON
          acc, done = SIMD::ARM::NEON::Quantization.dot_u8_i8_neon(ar, x_ptr, k)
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
    # The DotProd/I8MM paths below run out of line, tail included, so the
    # public dispatchers have nothing live across a call into a
    # `@[TargetFeature]` kernel. A length the kernel finishes returns first;
    # otherwise one masked `_tail_` block finishes the last `len % 16`
    # bytes once a 16-byte block has run, and the scalar loop only shorter
    # inputs (src/SIMD/backends/ARM/NEON/quantization.cr). The widening kernels'
    # callers above do the same. Otherwise LLVM saves callee-saved registers
    # in their prologue and keeps loop values there, which every call pays,
    # including the short inputs that never take these paths
    # (docs/history/BENCHMARKS.md). `@[NoInline]` keeps them separate.
    @[NoInline]
    private def self.dot_u8_i8_neon_i8mm(a_ptr : Pointer(UInt8), b_ptr : Pointer(Int8), len : Int32) : Int32
      acc, done = SIMD::ARM::NEON::Quantization.dot_u8_i8_neon_i8mm(a_ptr, b_ptr, len)
      return acc if done == len
      return acc &+ SIMD::ARM::NEON::Quantization.dot_u8_i8_tail_i8mm(a_ptr + (len &- 16), b_ptr + (len &- 16), len & 15) if done > 0
      i = done
      while i < len
        acc = acc &+ (a_ptr[i].to_i32 &* b_ptr[i].to_i32)
        i += 1
      end
      acc
    end

    @[NoInline]
    private def self.dot_u8_i8_neon_dotprod(a_ptr : Pointer(UInt8), b_ptr : Pointer(Int8), len : Int32) : Int32
      acc, done = SIMD::ARM::NEON::Quantization.dot_u8_i8_neon_dotprod(a_ptr, b_ptr, len)
      return acc if done == len
      return acc &+ SIMD::ARM::NEON::Quantization.dot_u8_i8_tail_dotprod(a_ptr + (len &- 16), b_ptr + (len &- 16), len & 15) if done > 0
      i = done
      while i < len
        acc = acc &+ (a_ptr[i].to_i32 &* b_ptr[i].to_i32)
        i += 1
      end
      acc
    end

    @[NoInline]
    private def self.dot_i8_i8_neon_dotprod(a_ptr : Pointer(Int8), b_ptr : Pointer(Int8), len : Int32) : Int32
      acc, done = SIMD::ARM::NEON::Quantization.dot_i8_i8_neon_dotprod(a_ptr, b_ptr, len)
      return acc if done == len
      return acc &+ SIMD::ARM::NEON::Quantization.dot_i8_i8_tail_dotprod(a_ptr + (len &- 16), b_ptr + (len &- 16), len & 15) if done > 0
      i = done
      while i < len
        acc = acc &+ (a_ptr[i].to_i32 &* b_ptr[i].to_i32)
        i += 1
      end
      acc
    end

    # `gemv_u8_i8_i32` on the I8MM tier (`Auto` from `NEON_GEMV_EXT_MIN`
    # columns, explicit backends at every `k`), with its own row loop: with
    # the `@[TargetFeature]` call inside the baseline loop, LLVM kept that
    # loop's live values in callee-saved registers or on the stack, and the
    # shared scalar column tail slowed by about 20% on every backend,
    # `Scalar` included, even when the call never ran.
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

      r = SIMD::Loops.each_four_rows(0, m) do |r|
        a0 = a_ptr + r.to_i64 * k64
        a1 = a0 + k64
        a2 = a1 + k64
        a3 = a2 + k64
        # Writes all four sums when `vl > 0`; given 0 (an explicit backend
        # below 16 columns) it writes nothing, and `out4` stays zero.
        SIMD::ARM::NEON::Quantization.gemv4_u8_i8_neon_i8mm(a0, a1, a2, a3, x_ptr, vl, out4.to_unsafe)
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
      end

      while r < m
        ar = a_ptr + r.to_i64 * k64
        # The dot kernels' `Auto` floor (`NEON_DOT_EXT_MIN`); shorter rows keep
        # the widening kernel. Both are NEON's tier, so this speed choice inside
        # the I8MM path stays for explicit backends too (docs/PLAN.md D4:
        # a selection inside a kernel that reaches no tier above its own).
        acc, done = if k >= NEON_DOT_EXT_MIN
                      SIMD::ARM::NEON::Quantization.dot_u8_i8_neon_i8mm(ar, x_ptr, k)
                    else
                      SIMD::ARM::NEON::Quantization.dot_u8_i8_neon(ar, x_ptr, k)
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

    # `gemv_u8_i8_i32` on DotProd without I8MM (`Auto` from
    # `NEON_GEMV_EXT_MIN` columns, explicit backends at every `k`), out of
    # line for the reason above. The 4-row kernel returns biased sums
    # (`sum((a - 128) * x)` over its columns), so `128 * sum(x)` over the
    # same columns is added to each, computed once per call.
    @[NoInline]
    private def self.gemv_u8_i8_i32_neon_dotprod(
      y_ptr : Pointer(Int32),
      a_ptr : Pointer(UInt8),
      x_ptr : Pointer(Int8),
      m : Int32,
      k : Int32,
    ) : Nil
      k64 = k.to_i64
      vl = (k & ~15).to_i64
      bias = 0_i32
      j = 0
      while j < vl
        bias = bias &+ x_ptr[j].to_i32
        j += 1
      end
      bias = bias &* 128
      out4 = StaticArray(Int32, 4).new(0_i32)

      r = SIMD::Loops.each_four_rows(0, m) do |r|
        a0 = a_ptr + r.to_i64 * k64
        a1 = a0 + k64
        a2 = a1 + k64
        a3 = a2 + k64
        # Writes all four sums when `vl > 0`; given 0 (an explicit backend
        # below 16 columns) it writes nothing, `out4` stays zero, and so does
        # `bias`.
        SIMD::ARM::NEON::Quantization.gemv4_u8_i8_neon_dotprod(a0, a1, a2, a3, x_ptr, vl, out4.to_unsafe)
        s0 = out4[0] &+ bias
        s1 = out4[1] &+ bias
        s2 = out4[2] &+ bias
        s3 = out4[3] &+ bias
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
      end

      while r < m
        ar = a_ptr + r.to_i64 * k64
        # As in the I8MM path: rows shorter than `NEON_DOT_EXT_MIN` keep the
        # widening kernel, for explicit backends too (docs/PLAN.md D4).
        acc, done = if k >= NEON_DOT_EXT_MIN
                      SIMD::ARM::NEON::Quantization.dot_u8_i8_neon_dotprod(ar, x_ptr, k)
                    else
                      SIMD::ARM::NEON::Quantization.dot_u8_i8_neon(ar, x_ptr, k)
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

    # `gemv_u8_i8_i32_neon_i8mm` when `k` has 2 or more columns past its
    # last 16-column block (`GEMV_MASKED_MIN`), and at least one block: the
    # 4-row `_tail` form sums those columns as one masked block, and each
    # remaining row adds the dot products' tail. A separate function, picked
    # once per call, so the plain path above keeps its code.
    @[NoInline]
    private def self.gemv_u8_i8_i32_neon_i8mm_masked(
      y_ptr : Pointer(Int32),
      a_ptr : Pointer(UInt8),
      x_ptr : Pointer(Int8),
      m : Int32,
      k : Int32,
    ) : Nil
      k64 = k.to_i64
      vl = (k & ~15).to_i64
      rest = k & 15
      out4 = StaticArray(Int32, 4).new(0_i32)

      r = SIMD::Loops.each_four_rows(0, m) do |r|
        a0 = a_ptr + r.to_i64 * k64
        a1 = a0 + k64
        a2 = a1 + k64
        a3 = a2 + k64
        SIMD::ARM::NEON::Quantization.gemv4_u8_i8_neon_i8mm_tail(a0, a1, a2, a3, x_ptr, vl, rest, out4.to_unsafe)
        y_ptr[r] = out4[0]
        y_ptr[r + 1] = out4[1]
        y_ptr[r + 2] = out4[2]
        y_ptr[r + 3] = out4[3]
      end

      tail_x = x_ptr + (k &- 16)
      while r < m
        ar = a_ptr + r.to_i64 * k64
        tail_a = ar + (k &- 16)
        # As in `gemv_u8_i8_i32_neon_i8mm`, rows below `NEON_DOT_EXT_MIN`
        # keep the widening kernel, with its own tail.
        y_ptr[r] = if k >= NEON_DOT_EXT_MIN
                     acc, _ = SIMD::ARM::NEON::Quantization.dot_u8_i8_neon_i8mm(ar, x_ptr, k)
                     acc &+ SIMD::ARM::NEON::Quantization.dot_u8_i8_tail_i8mm(tail_a, tail_x, rest)
                   else
                     acc, _ = SIMD::ARM::NEON::Quantization.dot_u8_i8_neon(ar, x_ptr, k)
                     acc &+ SIMD::ARM::NEON::Quantization.dot_u8_i8_tail_neon(tail_a, tail_x, rest)
                   end
        r += 1
      end
    end

    # `gemv_u8_i8_i32_neon_dotprod` under the condition of
    # `gemv_u8_i8_i32_neon_i8mm_masked`, with the DotProd `_tail` form. Its
    # sums are biased over all `k` columns, so `128 * sum(x)` covers them all.
    @[NoInline]
    private def self.gemv_u8_i8_i32_neon_dotprod_masked(
      y_ptr : Pointer(Int32),
      a_ptr : Pointer(UInt8),
      x_ptr : Pointer(Int8),
      m : Int32,
      k : Int32,
    ) : Nil
      k64 = k.to_i64
      vl = (k & ~15).to_i64
      rest = k & 15
      bias = 0_i32
      j = 0
      while j < k
        bias = bias &+ x_ptr[j].to_i32
        j += 1
      end
      bias = bias &* 128
      out4 = StaticArray(Int32, 4).new(0_i32)

      r = SIMD::Loops.each_four_rows(0, m) do |r|
        a0 = a_ptr + r.to_i64 * k64
        a1 = a0 + k64
        a2 = a1 + k64
        a3 = a2 + k64
        SIMD::ARM::NEON::Quantization.gemv4_u8_i8_neon_dotprod_tail(a0, a1, a2, a3, x_ptr, vl, rest, out4.to_unsafe)
        y_ptr[r] = out4[0] &+ bias
        y_ptr[r + 1] = out4[1] &+ bias
        y_ptr[r + 2] = out4[2] &+ bias
        y_ptr[r + 3] = out4[3] &+ bias
      end

      tail_x = x_ptr + (k &- 16)
      while r < m
        ar = a_ptr + r.to_i64 * k64
        tail_a = ar + (k &- 16)
        y_ptr[r] = if k >= NEON_DOT_EXT_MIN
                     acc, _ = SIMD::ARM::NEON::Quantization.dot_u8_i8_neon_dotprod(ar, x_ptr, k)
                     acc &+ SIMD::ARM::NEON::Quantization.dot_u8_i8_tail_dotprod(tail_a, tail_x, rest)
                   else
                     acc, _ = SIMD::ARM::NEON::Quantization.dot_u8_i8_neon(ar, x_ptr, k)
                     acc &+ SIMD::ARM::NEON::Quantization.dot_u8_i8_tail_neon(tail_a, tail_x, rest)
                   end
        r += 1
      end
    end
  {% end %}
end
