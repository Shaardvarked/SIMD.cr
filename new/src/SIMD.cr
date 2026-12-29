# Pure Crystal SIMD kernels. SIMDe is used only as documentation/reference for
# instruction semantics, not linked or required by this shard.
require "./SIMD/core"
require "./SIMD/runtime/loops"

require "./SIMD/backends/scalar"
require "./SIMD/backends/scalar/numeric"
require "./SIMD/backends/scalar/byte-search"

{% if flag?(:x86_64) %}
  require "./SIMD/backends/x86/SSE2"
  require "./SIMD/backends/x86/SSE2/numeric"
  require "./SIMD/backends/x86/SSE2/byte-search"
  require "./SIMD/backends/x86/AVX2"
  require "./SIMD/backends/x86/AVX2/numeric"
  require "./SIMD/backends/x86/AVX2/byte-search"
  require "./SIMD/backends/x86/AVX2/short-byte-search"
  require "./SIMD/backends/x86/AVX2/indexed-access"
  require "./SIMD/backends/x86/AVX2/masked-access"
  require "./SIMD/backends/x86/AVX-512/byte-search"
  require "./SIMD/backends/x86/AVX-512/numeric"
  require "./SIMD/backends/x86/AVX-512/masked-access"
  require "./SIMD/backends/x86/shift-reduce"
  require "./SIMD/backends/x86/extended-integer"
{% elsif flag?(:aarch64) %}
  require "./SIMD/backends/ARM/NEON"
  require "./SIMD/backends/ARM/NEON/byte-search"
  require "./SIMD/backends/ARM/NEON/numeric"
  require "./SIMD/backends/ARM/NEON/packed-masks"
  require "./SIMD/backends/ARM/NEON/indexed-access"
  require "./SIMD/backends/ARM/NEON/masked-access"
  require "./SIMD/backends/ARM/SVE/byte-search"
  require "./SIMD/backends/ARM/SVE/masked-access"
{% end %}

module SIMD
  # :nodoc: Reports one `CPU.resolve` selection while a dispatch sink is installed
  # (docs/PLAN.md D8). Elementwise callers pass their actual selection to
  # trace_resolved. Other operations can call this helper as
  # `trace_resolve(op, n, backend, minimum) if CPU.trace?` after its argument
  # checks and early delegations, just before its own
  # `selected = CPU.resolve(backend, n, minimum)`: this resolves the same
  # selection again and reports it through `trace_resolved`. So the event
  # goes out before the kernel runs, a call that raises or delegates reports
  # nothing of its own, and nothing the operation computes crosses the call:
  # the untraced path gains only the `trace?` check, LLVM still folds
  # `CPU.resolve` into the dispatch, and the body, with each kernel's one call
  # site, exists once. Where an operation's argument checks used to follow
  # its `CPU.resolve`, a discarded `CPU.resolve` stays in the old place, so a
  # negative length or an unsupported backend raises first, as before. An
  # operation whose kernel names depend on more than the family has its own
  # tracer, which calls the predicates its dispatch calls. Positional only:
  # Crystal drops `@[NoInline]` from a method called with named arguments or
  # with defaults filled in.
  @[NoInline]
  private def self.trace_resolve(op : String, n : Int32, backend : Backend, minimum : Int32) : Nil
    trace_resolved(op, n, backend, CPU.resolve(backend, n, minimum))
  end

  # :nodoc: As above, with the kernel names `trace_resolved` takes.
  @[NoInline]
  private def self.trace_resolve(op : String, n : Int32, backend : Backend, minimum : Int32, sse2 : String, avx2 : String, neon : String) : Nil
    trace_resolved(op, n, backend, CPU.resolve(backend, n, minimum), sse2, avx2, neon)
  end

  # :nodoc: Whether an SSE2-family selection runs the operation's SSSE3
  # kernel, SSE41's tier (docs/PLAN.md D4). abs_wrapping, lookup16_zero and
  # find_any_of dispatch on it and `trace_resolve_ssse3` reports it.
  @[AlwaysInline]
  private def self.ssse3_rung?(selected : Backend, backend : Backend) : Bool
    selected.sse2? && CPU.tier(backend) >= 2 && CPU.ssse3?
  end

  # :nodoc: As `ssse3_rung?`, for the SSE4.1 kernels of Int32 and UInt32
  # min, max and mul.
  @[AlwaysInline]
  private def self.sse41_rung?(selected : Backend, backend : Backend) : Bool
    selected.sse2? && CPU.tier(backend) >= 2 && CPU.sse41?
  end

  # :nodoc: The input length from which `Auto` runs the AVX-512 byte scans
  # (`X86::AVX512`) with AVX-512, AVX2, BMI2 and POPCNT enabled, except
  # `find_byte` and `first_mismatch`, which use `CPU::AVX512_SEARCH_MIN` and
  # `CPU::AVX512_COMPARE_MIN`.
  # last_mismatch follows the same policy. The forward scans and count
  # measured faster from 512 bytes than the AVX2 kernels, or within
  # 7%, on every CI runner with AVX-512 (Xeon
  # 6975P-C and 8370C, Zen 4, Zen 5); from 256 to 511 one Zen 4 run measured
  # up to 1.20 (docs/history/BENCHMARKS.md).
  AVX512_SCAN_MIN = 512

  # :nodoc: The input length in bytes from which `Auto` runs the AVX-512
  # elementwise kernels (`X86::AVX512`, src/SIMD/backends/x86/AVX-512/numeric.cr)
  # with the same feature mask as the byte scans plus AVX-VNNI or AVX512-FP16.
  # CI measurements compare these kernels with AVX2 from 256 bytes.
  # - Zen 5, Emerald Rapids and Granite Rapids, which have AVX-VNNI (the
  #   Intel ones also AVX512-FP16), ran them a median 1.36x as fast
  #   (0.93-2.08, 1.05-2.08 at 1-16 KiB).
  # - Zen 4 read 0.96-1.16.
  # - Ice Lake (Xeon 8370C) read a median 0.84 from 384 elements (0.62-1.26).
  # Neither of the last two has either feature. Some Emerald Rapids runners
  # report no AVX-VNNI; AVX512-FP16 covers them (docs/history/BENCHMARKS.md). Explicit
  # `AVX512` needs only the shared mask and skips the length threshold.
  ELEMENTWISE_AVX512_MIN = 256

  # :nodoc: `trace_resolve` for an operation that selects with
  # `CPU.resolve_wide`, which can return `AVX512`.
  @[NoInline]
  private def self.trace_resolve_wide(op : String, n : Int32, backend : Backend, minimum : Int32, wide_min : Int32) : Nil
    trace_resolved(op, n, backend, CPU.resolve_wide(backend, n, minimum, wide_min))
  end

  # :nodoc: Whether a call whose selection is the NEON family runs the
  # operation's SVE2 kernel instead, on a CPU with SVE2 (docs/PLAN.md D12):
  # explicit `SVE` at every length, `Auto` from `high`, where it measured
  # faster than NEON. Tested inside the NEON branch, so `Auto` below `high`
  # pays one compare.
  @[AlwaysInline]
  private def self.sve2_over_neon?(backend : Backend, n : Int32, high : Int32) : Bool
    {% if flag?(:aarch64) %}
      (backend.auto? ? n >= high : CPU.tier(backend) >= 2) && CPU.sve2?
    {% else %}
      false
    {% end %}
  end

  # :nodoc: Whether `Auto`'s Scalar selection (below 16 bytes) runs the SVE2
  # kernel instead, on a CPU with SVE2: from `low`, where it measured faster
  # than the scalar code (the NEON kernels' own below 16 bytes).
  @[AlwaysInline]
  private def self.sve2_over_scalar?(backend : Backend, n : Int32, low : Int32) : Bool
    {% if flag?(:aarch64) %}
      backend.auto? && n >= low && CPU.sve2?
    {% else %}
      false
    {% end %}
  end

  # :nodoc: Both tests, by the selection `CPU.resolve` returned.
  @[AlwaysInline]
  private def self.sve2_rung?(selected : Backend, backend : Backend, n : Int32, low : Int32, high : Int32) : Bool
    selected.neon? ? sve2_over_neon?(backend, n, high) : sve2_over_scalar?(backend, n, low)
  end

  # :nodoc: `trace_resolve` for find_any2, find_any3 and find_any_of up to 16
  # distinct needles. The four-needle path uses this helper for all families.
  # With five to 16 distinct needles only the SVE2 path uses it.
  @[NoInline]
  private def self.trace_resolve_sve2(op : String, n : Int32, backend : Backend, minimum : Int32, low : Int32, high : Int32) : Nil
    selected = CPU.resolve(backend, n, minimum)
    if sve2_rung?(selected, backend, n, low, high)
      CPU.trace_dispatch(op, n, backend, "sve2")
    else
      trace_resolved(op, n, backend, selected)
    end
  end

  # :nodoc: `trace_resolve` for an operation whose SSE2 family runs its
  # SSSE3 kernel where `ssse3_rung?` holds. Otherwise `sse2` names the
  # fallback, which can be `"scalar"`.
  @[NoInline]
  private def self.trace_resolve_ssse3(op : String, n : Int32, backend : Backend, minimum : Int32, sse2 : String) : Nil
    selected = CPU.resolve(backend, n, minimum)
    trace_resolved(op, n, backend, selected, ssse3_rung?(selected, backend) ? "ssse3" : sse2, "avx2", "neon")
  end

  # :nodoc: `trace_resolve` for an operation whose SSE2 family runs its
  # SSE4.1 kernel where `sse41_rung?` holds and SSE2's otherwise.
  @[NoInline]
  private def self.trace_resolve_sse41(op : String, n : Int32, backend : Backend, minimum : Int32, neon : String) : Nil
    selected = CPU.resolve(backend, n, minimum)
    trace_resolved(op, n, backend, selected, sse41_rung?(selected, backend) ? "sse41" : "sse2", "avx2", neon)
  end

  # :nodoc: Report a resolved family or the AVX-512 kernel selected by
  # a wide resolver. None returns a processed count, so the event has no `done`.
  @[NoInline]
  private def self.trace_resolved(op : String, n : Int32, backend : Backend, selected : Backend) : Nil
    trace_resolved(op, n, backend, selected, "sse2", "avx2", "neon")
  end

  # :nodoc: As above, naming the kernel the operation runs for each family:
  # `sse2`, `avx2` and `neon`, `"scalar"` where it has none.
  @[NoInline]
  private def self.trace_resolved(op : String, n : Int32, backend : Backend, selected : Backend, sse2 : String, avx2 : String, neon : String) : Nil
    ran = case selected
          when .avx512? then "avx512"
          when .sse2?   then sse2
          when .avx2?   then avx2
          when .neon?   then neon
          else               "scalar"
          end
    CPU.trace_dispatch(op, n, backend, ran)
  end

  # NEON's `find_byte` reads 4 to 15 bytes as one vector.
  private FIND_BYTE_MIN = {{ flag?(:aarch64) ? 1 : 16 }}

  @[AlwaysInline]
  def self.find_byte(input : Bytes, needle : UInt8) : Int32?
    position_or_nil(byte_position(input, needle, Backend::Auto))
  end

  def self.find_byte(input : Bytes, needle : UInt8, *, backend : Backend) : Int32?
    position_or_nil(byte_position(input, needle, backend))
  end

  # :nodoc: The search of `find_byte`, which returns a position as `position_or_nil` takes it.
  # LLVM otherwise calls it in a program with several searches.
  @[AlwaysInline]
  def self.byte_position(input : Bytes, needle : UInt8, backend : Backend) : Int64
    # `Auto`'s usual choices, tested first with one load each.
    {% if flag?(:aarch64) %}
      return ARM::NEON.byte_position(input, needle) if backend.auto? && input.size >= FIND_BYTE_MIN && CPU.untraced_neon?
    {% elsif flag?(:x86_64) %}
      if backend.auto? && input.size > 0
        # The hint saves the usual path a taken branch around the other calls.
        if LLVM.expect_i1(input.size <= CPU.direct_avx2_max, true)
          # The AVX2 kernel would hand these over to SSE2.
          return X86::SSE2.byte_position(input, needle) if input.size < 32
          # On Windows an AVX search needs `SIMD::X86.finish_win64_avx`, which does not
          # compile in a caller built without AVX, so all lengths go to the kernel.
          {% if flag?(:win32) %}
            return X86::AVX2.byte_position(input, needle)
          {% else %}
            if input.size <= 64
              X86::AVX2.return_position_to_64(input, needle)
            end
            return X86::AVX2.byte_position_over_64(input, needle)
          {% end %}
        end
        if input.size > CPU.direct_avx512_over
          # The hint gives the kernel the straight way. Without it 300 bytes took up to 13% longer.
          return X86::AVX512.byte_position(input, needle) if LLVM.expect_i1(input.size > 128, true)
          return X86::AVX512.two_block_byte_position(input, needle)
        end
      end
    {% end %}
    dispatch_byte_position(input, needle, backend)
  end

  # Out of line, so that callers hold only the usual search. With this in it the search
  # was too large for LLVM to copy into a program that calls it in several places, and
  # the shared copy saved and restored five registers in every search.
  @[NoInline]
  private def self.dispatch_byte_position(input : Bytes, needle : UInt8, backend : Backend) : Int64
    {% if flag?(:x86_64) %}
      # SSE2 also reads 4 to 15 bytes as one vector.
      if backend.auto? && 0 < input.size < 16 && CPU::FEATURES.sse2?
        trace_resolved("SIMD.find_byte", input.size, backend, Backend::SSE2) if CPU.trace?
        return X86::SSE2.byte_position(input, needle)
      end
    {% end %}
    trace_resolve_wide("SIMD.find_byte", input.size, backend, FIND_BYTE_MIN, CPU::AVX512_SEARCH_MIN) if CPU.trace?
    selected = CPU.resolve_wide(backend, input.size, FIND_BYTE_MIN, CPU::AVX512_SEARCH_MIN)
    case selected
    when .scalar? then position_or_minus(Scalar.find_byte(input, needle))
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.byte_position(input, needle)
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.byte_position(input, needle)
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .avx512?
      {% if flag?(:x86_64) %}
        X86::AVX512.byte_position(input, needle)
      {% else %}
        raise ArgumentError.new("AVX512 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEON.byte_position(input, needle)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end

  # Finds the earliest occurrence of `needle` in `input`'s raw UTF-8 bytes
  # (`String#to_slice`). Returns a 0-based byte offset (not a Unicode codepoint
  # index), or `nil` if not found.
  def self.find_byte(input : String, needle : UInt8, *, backend : Backend = Backend::Auto) : Int32?
    position_or_nil(byte_position(input.to_slice, needle, backend))
  end

  def self.count_byte(input : Bytes, needle : UInt8, *, backend : Backend = Backend::Auto) : Int32
    trace_resolve_wide("SIMD.count_byte", input.size, backend, 16, AVX512_SCAN_MIN) if CPU.trace?
    return Scalar.count_byte_in_words(input, needle) if backend.auto? && input.size.to_u32! < 16
    selected = CPU.resolve_wide(backend, input.size, 16, AVX512_SCAN_MIN)
    case selected
    when .scalar? then Scalar.count_byte(input, needle)
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.count_byte(input, needle)
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.count_byte(input, needle)
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .avx512?
      {% if flag?(:x86_64) %}
        X86::AVX512.count_byte(input, needle)
      {% else %}
        raise ArgumentError.new("AVX512 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEON.count_byte(input, needle)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end

  # Counts occurrences of `needle` in `input`'s raw UTF-8 bytes
  # (`String#to_slice`). Returns a byte count, not a Unicode codepoint count.
  def self.count_byte(input : String, needle : UInt8, *, backend : Backend = Backend::Auto) : Int32
    count_byte(input.to_slice, needle, backend: backend)
  end

  def self.first_non_ascii(input : Bytes, *, backend : Backend = Backend::Auto) : Int32?
    trace_resolve_wide("SIMD.first_non_ascii", input.size, backend, 16, AVX512_SCAN_MIN) if CPU.trace?
    selected = CPU.resolve_wide(backend, input.size, 16, AVX512_SCAN_MIN)
    case selected
    when .scalar? then Scalar.first_non_ascii(input)
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.first_non_ascii(input)
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.first_non_ascii(input)
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .avx512?
      {% if flag?(:x86_64) %}
        X86::AVX512.first_non_ascii(input)
      {% else %}
        raise ArgumentError.new("AVX512 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEON.first_non_ascii(input)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end

  # Finds the first non-ASCII byte (`>= 0x80`) in `input`'s raw UTF-8 bytes
  # (`String#to_slice`). Returns a 0-based byte offset (not a Unicode codepoint
  # index), or `nil` if all bytes are ASCII.
  def self.first_non_ascii(input : String, *, backend : Backend = Backend::Auto) : Int32?
    first_non_ascii(input.to_slice, backend: backend)
  end

  # In-place operation. No overlapping destination/source ambiguity exists.
  def self.xor!(input : Bytes, mask : UInt8, *, backend : Backend = Backend::Auto) : Nil
    selected = CPU.resolve(backend, input.size, 16)
    validate_writable!(input)
    trace_resolved("SIMD.xor!", input.size, backend, selected) if CPU.trace?
    case selected
    when .scalar? then Scalar.xor!(input, mask)
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.xor!(input, mask)
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.xor!(input, mask)
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEON.xor!(input, mask)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end

  @[AlwaysInline]
  private def self.validate_floats!(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    raise ArgumentError.new("length mismatch") unless dst.size == a.size && a.size == b.size
    validate_writable!(dst)
    # Exact in-place aliasing with a or b is valid. Partial overlap with dst is
    # deliberately rejected instead of silently corrupting unread input.
    if (dst.to_unsafe != a.to_unsafe && regions_overlap?(dst, a)) ||
       (dst.to_unsafe != b.to_unsafe && regions_overlap?(dst, b))
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
  end

  def self.add(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32), *, backend : Backend = Backend::Auto) : Nil
    selected = CPU.resolve_wide_inline(backend, dst.size, 4, ELEMENTWISE_AVX512_MIN // 4)
    validate_floats!(dst, a, b)
    trace_resolved("SIMD.add", dst.size, backend, selected) if CPU.trace?
    case selected
    when .scalar? then Scalar.add(dst, a, b)
    when .avx512?
      {% if flag?(:x86_64) %}
        X86::AVX512.add(dst, a, b)
      {% else %}
        raise ArgumentError.new("AVX512 is not available on this architecture")
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.add(dst, a, b)
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.add(dst, a, b)
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEON.add(dst, a, b)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end

  def self.mul(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32), *, backend : Backend = Backend::Auto) : Nil
    selected = CPU.resolve_wide_inline(backend, dst.size, 4, ELEMENTWISE_AVX512_MIN // 4)
    validate_floats!(dst, a, b)
    trace_resolved("SIMD.mul", dst.size, backend, selected) if CPU.trace?
    case selected
    when .scalar? then Scalar.mul(dst, a, b)
    when .avx512?
      {% if flag?(:x86_64) %}
        X86::AVX512.mul(dst, a, b)
      {% else %}
        raise ArgumentError.new("AVX512 is not available on this architecture")
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.mul(dst, a, b)
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.mul(dst, a, b)
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEON.mul(dst, a, b)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end
end

require "./SIMD/operations/numeric"
require "./SIMD/byte/set"
require "./SIMD/operations/byte-search"

require "./SIMD/operations/shift-reduce"

require "./SIMD/operations/lookup"
require "./SIMD/operations/indexed-access"
require "./SIMD/operations/masked-access"
require "./SIMD/operations/packed-integer"
require "./SIMD/operations/logical"
require "./SIMD/operations/predicates"
require "./SIMD/operations/variable-shift"
{% if flag?(:x86_64) %}
  require "./SIMD/backends/x86/lookup"
  require "./SIMD/backends/x86/packed-integer"
  require "./SIMD/backends/x86/logical"
  require "./SIMD/backends/x86/predicates"
  require "./SIMD/backends/x86/variable-shift"
{% end %}

# Portable integer building blocks (scalar/SSE2/AVX2).
require "./SIMD/operations/integer-helpers"
{% if flag?(:x86_64) %}
  require "./SIMD/backends/x86/integer-helpers"
{% end %}

# Floating sign-bit operations and square root.
require "./SIMD/operations/floating-point-extensions"
{% if flag?(:x86_64) %}
  require "./SIMD/backends/x86/floating-point-extensions"
{% end %}

# Deterministic floating-point sums (`SIMD.sum`).
require "./SIMD/operations/floating-point-sum"

# Number-preferential floating extrema with signed-zero/NaN contracts.
require "./SIMD/operations/ordered-extrema"
{% if flag?(:x86_64) %}
  require "./SIMD/backends/x86/ordered-extrema"
{% end %}

# Integer range clamp and 32-bit saturating add/sub.
require "./SIMD/operations/range-arithmetic"
{% if flag?(:x86_64) %}
  require "./SIMD/backends/x86/range-arithmetic"
{% end %}

# Buffer-composable fused search/classification/select primitive (`SIMD.select_byte_range`).
{% if flag?(:x86_64) %}
  require "./SIMD/backends/x86/composition"
{% end %}
require "./SIMD/operations/composition"

# Packed Boolean mask ABI and operations.
require "./SIMD/operations/packed-masks"
{% if flag?(:x86_64) %}
  require "./SIMD/backends/x86/packed-masks"
  require "./SIMD/backends/x86/packed-selection"
  require "./SIMD/backends/x86/packed-codec"
{% end %}

# Branchless stream compaction and expansion (SIMD.compress / SIMD.expand).
require "./SIMD/compress"

# CLMUL/GFNI, UTF-8 validation, Base64 codec, and JSON Stage-1 structural indexer.
require "./SIMD/CLMUL"
require "./SIMD/UTF-8"
require "./SIMD/Base64"
require "./SIMD/JSON"

# FP16/BF16 half-precision, SIMD::Mathematics transcendentals, bit/byte distances, SIMD::Complex,
# norms, linear algebra and quantization.
require "./SIMD/half-precision"
require "./SIMD/mathematics"
require "./SIMD/distances"
require "./SIMD/complex"
require "./SIMD/algebra/linear"
require "./SIMD/quantization"
