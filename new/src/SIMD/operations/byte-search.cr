# Byte-set search and slice comparison. Read-only operations
# never extend a load beyond the supplied slices; all indices are relative.
module SIMD
  # `Auto`'s SVE2 windows (`sve2_over_neon?`, `sve2_over_scalar?`), where the SVE2 kernel measured
  # faster than what `Auto` ran before on Neoverse N2 and V3 (docs/PLAN.md
  # D12). Two to four needles: from `SVE2_FEW_LOW` to 15 bytes, where NEON
  # runs scalar code, and from the operation's `HIGH`; between them NEON's
  # inlined loop over one to a few 16-byte vectors beat the out-of-line SVE2
  # call. Five to 16 needles: from `SVE2_MANY_LOW`.
  private SVE2_FEW_LOW   =  6
  private SVE2_ANY2_HIGH = 96
  private SVE2_ANY3_HIGH = 80
  private SVE2_ANY4_HIGH = 56
  private SVE2_MANY_LOW  =  4

  # Finds the earliest byte equal to either needle, including duplicate needles.
  @[AlwaysInline]
  def self.find_any2(input : Bytes, first : UInt8, second : UInt8) : Int32?
    position_or_nil(any2_position(input, first, second, Backend::Auto))
  end

  def self.find_any2(input : Bytes, first : UInt8, second : UInt8, *, backend : Backend) : Int32?
    position_or_nil(any2_position(input, first, second, backend))
  end

  # :nodoc: The search of `find_any2`, which returns a position as `position_or_nil` takes it.
  # It holds `Auto`'s usual searches. LLVM otherwise makes it a function as soon as a program
  # has two calls, and that took up to 20% longer under 65 bytes on Zen 3.
  @[AlwaysInline]
  def self.any2_position(input : Bytes, first : UInt8, second : UInt8, backend : Backend) : Int64
    {% if flag?(:x86_64) %}
      # In the order of `find_byte`.
      if backend.auto? && input.size > 0
        if LLVM.expect_i1(input.size <= CPU.direct_avx2_max, true)
          return X86::AVX512.half_block_any2_position(input, first, second) if CPU.direct_comparison > 1
          return X86::AVX2.any2_position(input, first, second) if LLVM.expect_i1(input.size > {{flag?(:win32) ? 31 : 64}}, true)
          return X86::SSE2.any2_position(input, first, second) if input.size < 32
          {% unless flag?(:win32) %}
            X86::AVX2.return_any2_position_to_64(input, first, second)
          {% end %}
        end
        if input.size > CPU.direct_avx512_over
          return X86::AVX512.any2_position(input, first, second) if LLVM.expect_i1(input.size > 128, true)
          return X86::AVX512.two_block_any2_position(input, first, second)
        end
      end
    {% elsif flag?(:aarch64) %}
      # The dispatcher rejects a negative length.
      if backend.auto? && input.size > 0 && CPU.untraced_neon?
        if CPU.sve2? && (input.size >= 16 ? input.size >= SVE2_ANY2_HIGH : input.size >= SVE2_FEW_LOW)
          word = first.to_u64 | second.to_u64 &* 0x0101_0101_0101_0100_u64
          return ARM::SVE.any_match_position(input, word, word)
        end
        return ARM::NEON.any2_position(input, first, second)
      end
    {% end %}
    dispatch_any2_position(input, first, second, backend)
  end

  # Finds the earliest byte equal to `first` or `second` in `input`'s raw UTF-8
  # bytes (`String#to_slice`). Returns a 0-based byte offset (not a Unicode
  # codepoint index), or `nil` if not found.
  def self.find_any2(input : String, first : UInt8, second : UInt8, *, backend : Backend = Backend::Auto) : Int32?
    position_or_nil(any2_position(input.to_slice, first, second, backend))
  end

  # :nodoc: The searches above while tracing, and every other case. It is out of line, so that
  # callers hold only the usual searches.
  @[NoInline]
  private def self.dispatch_any2_position(input : Bytes, first : UInt8, second : UInt8, backend : Backend) : Int64
    {% if flag?(:x86_64) %}
      if backend.auto? && input.size > 0
        if CPU.avx512_scans?
          CPU.trace_dispatch("SIMD.find_any2", input.size, backend, "avx512") if CPU.trace?
          return X86::AVX512.short_any2_position(input, first, second) if input.size <= 128
          return X86::AVX512.any2_position(input, first, second)
        elsif input.size < 16 && CPU::FEATURES.sse2?
          CPU.trace_dispatch("SIMD.find_any2", input.size, backend, "sse2") if CPU.trace?
          return X86::SSE2.any2_position(input, first, second)
        end
      end
      trace_resolve_wide("SIMD.find_any2", input.size, backend, 16, 1) if CPU.trace?
      case CPU.resolve_wide(backend, input.size, 16, 1)
      when .avx512?
        return -1_i64 if input.empty?
        return X86::AVX512.short_any2_position(input, first, second) if input.size <= 128
        X86::AVX512.any2_position(input, first, second)
      when .avx2? then X86::AVX2.any2_position(input, first, second)
      when .sse2? then X86::SSE2.any2_position(input, first, second)
      else             position_or_minus(Scalar.find_any2(input, first, second))
      end
    {% else %}
      trace_resolve_sve2("SIMD.find_any2", input.size, backend, 16, SVE2_FEW_LOW, SVE2_ANY2_HIGH) if CPU.trace?
      selected = CPU.resolve(backend, input.size, 16)
      {% if flag?(:aarch64) %}
        if sve2_rung?(selected, backend, input.size, SVE2_FEW_LOW, SVE2_ANY2_HIGH)
          word = first.to_u64 | second.to_u64 &* 0x0101_0101_0101_0100_u64
          return ARM::SVE.any_match_position(input, word, word)
        end
        return ARM::NEON.any2_position(input, first, second) if selected.neon?
      {% end %}
      position_or_minus(Scalar.find_any2(input, first, second))
    {% end %}
  end

  # Finds the earliest byte equal to any of three needles.
  def self.find_any3(input : Bytes, first : UInt8, second : UInt8, third : UInt8, *, backend : Backend = Backend::Auto) : Int32?
    trace_resolve_sve2("SIMD.find_any3", input.size, backend, 16, SVE2_FEW_LOW, SVE2_ANY3_HIGH) if CPU.trace?
    selected = CPU.resolve(backend, input.size, 16)
    case selected
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.find_any3(input, first, second, third)
      {% else %}
        Scalar.find_any3(input, first, second, third)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.find_any3(input, first, second, third)
      {% else %}
        Scalar.find_any3(input, first, second, third)
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        if sve2_over_neon?(backend, input.size, SVE2_ANY3_HIGH)
          word = first.to_u64 | second.to_u64 << 8 | third.to_u64 &* 0x0101_0101_0101_0000_u64
          return position_or_nil(ARM::SVE.any_match_position(input, word, word))
        end
        ARM::NEON.find_any3(input, first, second, third)
      {% else %}
        Scalar.find_any3(input, first, second, third)
      {% end %}
    else
      {% if flag?(:aarch64) %}
        if sve2_over_scalar?(backend, input.size, SVE2_FEW_LOW)
          word = first.to_u64 | second.to_u64 << 8 | third.to_u64 &* 0x0101_0101_0101_0000_u64
          return position_or_nil(ARM::SVE.any_match_position(input, word, word))
        end
      {% end %}
      Scalar.find_any3(input, first, second, third)
    end
  end

  # Finds the earliest byte equal to `first`, `second`, or `third` in `input`'s
  # raw UTF-8 bytes (`String#to_slice`). Returns a 0-based byte offset (not a
  # Unicode codepoint index), or `nil` if not found.
  def self.find_any3(input : String, first : UInt8, second : UInt8, third : UInt8, *, backend : Backend = Backend::Auto) : Int32?
    find_any3(input.to_slice, first, second, third, backend: backend)
  end

  # Requires equal-length slices. Does not mutate either input.
  @[AlwaysInline]
  def self.first_mismatch(left : Bytes, right : Bytes) : Int32?
    # Without this, a caller's loop loads both slices' read-only flags for the calls below.
    left, right = Slice.new(left.to_unsafe, left.size), Slice.new(right.to_unsafe, right.size)
    # `Auto`'s usual choices, tested first. A negative size goes on to be rejected.
    # The hints keep the dispatcher's call out of the usual path, where it cost short
    # inputs two more taken branches on x86-64. LLVM loses a hint inside an `&&`, so
    # each one has an `if` of its own.
    if LLVM.expect_i1(left.size == right.size, true)
      {% if flag?(:aarch64) && flag?(:linux) %}
        return ARM::SVE.short_first_mismatch(left, right) if left.size.to_u32! < CPU.direct_sve_under
      {% end %}
      {% if flag?(:aarch64) %}
        return ARM::NEON.first_mismatch(left, right) if left.size >= 16 && CPU.untraced_neon?
      {% end %}
      # The limit is a constant, so that LLVM can move this test out of a loop over
      # inputs of one length. One test with a variable that also stood for tracing
      # stayed in the loop, and 16 bytes took up to 1 ns more.
      if left.size.to_u32! < 16
        {% if flag?(:x86_64) %}
          how = CPU.direct_comparison
          return X86::AVX512.short_first_mismatch(left, right) if how > 1
          return Scalar.short_first_mismatch(left, right) if LLVM.expect_i1(how == 1, true)
        {% else %}
          return Scalar.short_first_mismatch(left, right) unless LLVM.expect_i1(CPU.trace?, false)
        {% end %}
      end
      {% if flag?(:x86_64) %}
        if LLVM.expect_i1(left.size >= 16, true)
          if left.size <= 32
            return X86::SSE2.short_first_mismatch(left, right) if LLVM.expect_i1(CPU.direct_comparison > 0, true)
          end
          if left.size <= 128
            how = CPU.direct_comparison
            return X86::AVX512.direct_first_mismatch(left, right, how) if how > 1
            return X86::AVX2.medium_first_mismatch(left, right) if LLVM.expect_i1(left.size <= CPU.direct_avx2_comparison_max, true)
          else
            return X86::AVX2.long_first_mismatch(left, right) if LLVM.expect_i1(left.size <= CPU.direct_avx2_comparison_max, true)
          end
          return first_mismatch_over_avx2(left, right)
        end
      {% end %}
    end
    dispatch_first_mismatch(left, right, Backend::Auto)
  end

  # Finds the first differing byte on the chosen `backend`. Requires equal-length slices.
  def self.first_mismatch(left : Bytes, right : Bytes, *, backend : Backend) : Int32?
    backend.auto? ? first_mismatch(left, right) : dispatch_first_mismatch(left, right, backend)
  end

  {% if flag?(:x86_64) %}
    # `Auto` for two inputs of one length that the callers do not compare or give to
    # AVX2 themselves: over 128 bytes with AVX-512. Out of line, as LLVM no longer
    # inlined `first_mismatch` with all of these calls in it, which cost shorter
    # inputs a call. It must stay three jumps (see `four_block_first_mismatch`).
    @[NoInline]
    private def self.first_mismatch_over_avx2(left : Bytes, right : Bytes) : Int32?
      return X86::AVX512.wide_first_mismatch(left, right) if left.size > CPU.direct_avx512_comparison_over
      return X86::AVX512.four_block_first_mismatch(left, right) if CPU.direct_comparison > 1
      dispatch_first_mismatch(left, right, Backend::Auto)
    end
  {% end %}

  # Out of line, so that LLVM still inlines `first_mismatch` into its callers.
  @[NoInline]
  private def self.dispatch_first_mismatch(left : Bytes, right : Bytes, backend : Backend) : Int32?
    # Length and backend checks here, as before; the selection follows the trace.
    CPU.resolve(backend, left.size, 16)
    raise ArgumentError.new("length mismatch") unless left.size == right.size
    {% if flag?(:aarch64) && flag?(:linux) %}
      if left.size.to_u32! < CPU::SVE_COMPARE_UNDER && CPU.tier(backend) >= 2 && CPU.sve?
        CPU.trace_dispatch("SIMD.first_mismatch", left.size, backend, "sve") if CPU.trace?
        return ARM::SVE.short_first_mismatch(left, right)
      end
    {% end %}
    {% if flag?(:x86_64) %}
      if backend.auto? && left.size <= 32 && CPU.features.sse2?
        if left.size >= 16
          CPU.trace_dispatch("SIMD.first_mismatch", left.size, backend, "sse2") if CPU.trace?
          return X86::SSE2.short_first_mismatch(left, right)
        elsif CPU.avx512_scans?
          CPU.trace_dispatch("SIMD.first_mismatch", left.size, backend, "avx512") if CPU.trace?
          return X86::AVX512.short_first_mismatch(left, right)
        end
      end
    {% end %}
    trace_resolve_wide("SIMD.first_mismatch", left.size, backend, 16, CPU::AVX512_COMPARE_MIN) if CPU.trace?
    selected = CPU.resolve_wide(backend, left.size, 16, CPU::AVX512_COMPARE_MIN)
    case selected
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.first_mismatch(left, right)
      {% else %}
        Scalar.first_mismatch(left, right)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.first_mismatch(left, right)
      {% else %}
        Scalar.first_mismatch(left, right)
      {% end %}
    when .avx512?
      {% if flag?(:x86_64) %}
        X86::AVX512.first_mismatch(left, right)
      {% else %}
        Scalar.first_mismatch(left, right)
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEON.first_mismatch(left, right)
      {% else %}
        Scalar.first_mismatch(left, right)
      {% end %}
    else
      Scalar.first_mismatch(left, right)
    end
  end

  # Finds the first differing byte between `left` and `right` over their raw
  # UTF-8 bytes (`String#to_slice`). Requires equal byte sizes and returns a
  # 0-based byte offset (not a Unicode codepoint index), or `nil` if equal.
  @[AlwaysInline]
  def self.first_mismatch(left : String, right : String) : Int32?
    first_mismatch(left.to_slice, right.to_slice)
  end

  # Finds the first differing byte of the raw UTF-8 bytes on the chosen `backend`.
  # Requires equal byte sizes.
  def self.first_mismatch(left : String, right : String, *, backend : Backend) : Int32?
    first_mismatch(left.to_slice, right.to_slice, backend: backend)
  end

  # Returns the greatest zero-based byte offset at which two equal-length
  # slices differ, or nil if they are equal. Raises on unequal lengths.
  def self.last_mismatch(left : Bytes, right : Bytes, *, backend : Backend = Backend::Auto) : Int32?
    selected = CPU.resolve_wide(backend, left.size, 16, AVX512_SCAN_MIN)
    raise ArgumentError.new("length mismatch") unless left.size == right.size
    trace_resolved("SIMD.last_mismatch", left.size, backend, selected) if CPU.trace?
    {% if flag?(:x86_64) %}
      return X86::AVX512.last_mismatch(left, right) if selected.avx512?
      return X86::AVX2.last_mismatch(left, right) if selected.avx2?
      return X86::SSE2.last_mismatch(left, right) if selected.sse2?
    {% elsif flag?(:aarch64) %}
      return ARM::NEON.last_mismatch(left, right) if selected.neon?
    {% end %}
    Scalar.last_mismatch(left, right)
  end

  # Compares equal-length UTF-8 byte sequences. Returns the last differing
  # byte offset from the start of the strings, or nil if they are equal.
  def self.last_mismatch(left : String, right : String, *, backend : Backend = Backend::Auto) : Int32?
    last_mismatch(left.to_slice, right.to_slice, backend: backend)
  end

  # Length mismatch is false, unlike first_mismatch which requires equal sizes.
  # Validate explicit ISA selections even for unequal lengths.
  @[AlwaysInline]
  def self.equal_bytes?(left : Bytes, right : Bytes) : Bool
    # As `first_mismatch`, without working out where the difference is.
    left, right = Slice.new(left.to_unsafe, left.size), Slice.new(right.to_unsafe, right.size)
    if LLVM.expect_i1(left.size == right.size, true)
      {% if flag?(:aarch64) && flag?(:linux) %}
        return ARM::SVE.short_equal_bytes?(left, right) if left.size.to_u32! < CPU.direct_sve_under
      {% end %}
      {% if flag?(:aarch64) %}
        return ARM::NEON.equal_bytes?(left, right) if left.size >= 16 && CPU.untraced_neon?
      {% end %}
      if left.size.to_u32! < 16
        {% if flag?(:x86_64) %}
          how = CPU.direct_comparison
          return X86::AVX512.short_equal_bytes?(left, right) if how > 1
          return Scalar.short_equal_bytes?(left, right) if LLVM.expect_i1(how == 1, true)
        {% else %}
          return Scalar.short_equal_bytes?(left, right) unless LLVM.expect_i1(CPU.trace?, false)
        {% end %}
      end
      {% if flag?(:x86_64) %}
        if LLVM.expect_i1(left.size >= 16, true)
          if left.size <= 32
            return X86::SSE2.short_equal_bytes?(left, right) if LLVM.expect_i1(CPU.direct_comparison > 0, true)
          end
          if left.size <= 128
            return X86::AVX512.half_block_equal_bytes?(left, right) if CPU.direct_comparison > 1
            return X86::AVX2.medium_first_mismatch(left, right).nil? if LLVM.expect_i1(left.size <= CPU.direct_avx2_comparison_max, true)
          else
            return X86::AVX2.long_first_mismatch(left, right).nil? if LLVM.expect_i1(left.size <= CPU.direct_avx2_comparison_max, true)
          end
          return first_mismatch_over_avx2(left, right).nil?
        end
      {% elsif !flag?(:aarch64) %}
        return dispatch_first_mismatch(left, right, Backend::Auto).nil? if left.size >= 16
      {% end %}
    end
    dispatch_equal_bytes?(left, right, Backend::Auto)
  end

  # Compares two slices on the chosen `backend`, which is validated even when their
  # lengths differ.
  def self.equal_bytes?(left : Bytes, right : Bytes, *, backend : Backend) : Bool
    backend.auto? ? equal_bytes?(left, right) : dispatch_equal_bytes?(left, right, backend)
  end

  @[NoInline]
  private def self.dispatch_equal_bytes?(left : Bytes, right : Bytes, backend : Backend) : Bool
    CPU.validate!(backend)
    raise ArgumentError.new("SIMD length must be non-negative (got #{left.size})") if left.size < 0
    raise ArgumentError.new("SIMD length must be non-negative (got #{right.size})") if right.size < 0
    return false unless left.size == right.size
    dispatch_first_mismatch(left, right, backend).nil?
  end

  # Compares `left` and `right` for exact byte-wise equality over their raw
  # UTF-8 bytes (`String#to_slice`).
  @[AlwaysInline]
  def self.equal_bytes?(left : String, right : String) : Bool
    equal_bytes?(left.to_slice, right.to_slice)
  end

  # Compares the raw UTF-8 bytes for byte-wise equality on the chosen `backend`.
  def self.equal_bytes?(left : String, right : String, *, backend : Backend) : Bool
    equal_bytes?(left.to_slice, right.to_slice, backend: backend)
  end

  # Finds the earliest byte inside the inclusive unsigned byte range. Invalid
  # ranges are rejected instead of treated as wrapping classes.
  def self.find_byte_range(input : Bytes, low : UInt8, high : UInt8, *, backend : Backend = Backend::Auto) : Int32?
    CPU.validate!(backend)
    raise ArgumentError.new("invalid byte range") if low > high
    # Length and backend checks here, as before; the selection follows the trace.
    CPU.resolve(backend, input.size, 16)
    return nil if input.empty?
    return 0 if low == 0_u8 && high == UInt8::MAX
    return find_byte(input, low, backend: backend) if low == high
    trace_resolve("SIMD.find_byte_range", input.size, backend, 16) if CPU.trace?
    selected = CPU.resolve(backend, input.size, 16)
    case selected
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.find_byte_range(input, low, high)
      {% else %}
        Scalar.find_byte_range(input, low, high)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.find_byte_range(input, low, high)
      {% else %}
        Scalar.find_byte_range(input, low, high)
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEON.find_byte_range(input, low, high)
      {% else %}
        Scalar.find_byte_range(input, low, high)
      {% end %}
    else
      Scalar.find_byte_range(input, low, high)
    end
  end

  # Finds the earliest byte within the inclusive range `low..high` in `input`'s
  # raw UTF-8 bytes (`String#to_slice`). Returns a 0-based byte offset (not a
  # Unicode codepoint index), or `nil` if not found.
  def self.find_byte_range(input : String, low : UInt8, high : UInt8, *, backend : Backend = Backend::Auto) : Int32?
    find_byte_range(input.to_slice, low, high, backend: backend)
  end

  # Counts bytes inside the inclusive unsigned byte range. The result is an
  # Int32, matching the shard's byte-count APIs and maximum supported slice
  # size.
  def self.count_byte_range(input : Bytes, low : UInt8, high : UInt8, *, backend : Backend = Backend::Auto) : Int32
    CPU.validate!(backend)
    raise ArgumentError.new("invalid byte range") if low > high
    # Length and backend checks here, as before; the selection follows the trace.
    CPU.resolve(backend, input.size, 16)
    return input.size if low == 0_u8 && high == UInt8::MAX
    return count_byte(input, low, backend: backend) if low == high
    trace_resolve("SIMD.count_byte_range", input.size, backend, 16) if CPU.trace?
    return Scalar.count_byte_range_in_words(input, low, high) if backend.auto? && input.size < 16
    selected = CPU.resolve(backend, input.size, 16)
    case selected
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.count_byte_range(input, low, high)
      {% else %}
        Scalar.count_byte_range(input, low, high)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.count_byte_range(input, low, high)
      {% else %}
        Scalar.count_byte_range(input, low, high)
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEON.count_byte_range(input, low, high)
      {% else %}
        Scalar.count_byte_range(input, low, high)
      {% end %}
    else
      Scalar.count_byte_range(input, low, high)
    end
  end

  # Counts bytes within the inclusive range `low..high` in `input`'s raw UTF-8
  # bytes (`String#to_slice`). Returns a byte count, not a Unicode codepoint
  # count.
  def self.count_byte_range(input : String, low : UInt8, high : UInt8, *, backend : Backend = Backend::Auto) : Int32
    count_byte_range(input.to_slice, low, high, backend: backend)
  end
end

module SIMD
  # Finds the earliest byte in a scanner-facing ASCII class. Every class is
  # deliberately ASCII-only: bytes >= 0x80 never match.
  def self.find_byte_class(input : Bytes, byte_class : Byte::Class, *, backend : Backend = Backend::Auto) : Int32?
    CPU.validate!(backend)
    Scalar.validate_byte_class!(byte_class)
    trace_resolve("SIMD.find_byte_class", input.size, backend, 16) if CPU.trace?
    selected = CPU.resolve(backend, input.size, 16)
    case selected
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.find_byte_class(input, byte_class)
      {% else %}
        Scalar.find_byte_class(input, byte_class)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.find_byte_class(input, byte_class)
      {% else %}
        Scalar.find_byte_class(input, byte_class)
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEON.find_byte_class(input, byte_class)
      {% else %}
        Scalar.find_byte_class(input, byte_class)
      {% end %}
    else
      Scalar.find_byte_class(input, byte_class)
    end
  end

  # Finds the earliest ASCII byte matching `byte_class` in `input`'s raw UTF-8
  # bytes (`String#to_slice`). Returns a 0-based byte offset (not a Unicode
  # codepoint index), or `nil` if not found.
  def self.find_byte_class(input : String, byte_class : Byte::Class, *, backend : Backend = Backend::Auto) : Int32?
    find_byte_class(input.to_slice, byte_class, backend: backend)
  end

  # :nodoc: Whether count_byte_class runs AVX2's POPCNT kernel for `selected`.
  # With AVX2 and POPCNT enabled and a class other than ASCII digits, Auto selects
  # this kernel from 4,096 bytes and explicit AVX2 or AVX512 from 64 bytes.
  # Shorter AVX2 calls use the original SAD path to avoid the extra setup
  # (docs/PLAN.md D4).
  @[AlwaysInline]
  private def self.count_byte_class_popcnt?(selected : Backend, backend : Backend, n : Int32, byte_class : Byte::Class) : Bool
    selected.avx2? && n >= (backend.auto? ? 4096 : 64) && !byte_class.ascii_digit? && CPU.popcnt?
  end

  # :nodoc: `trace_resolve` for count_byte_class, naming the POPCNT kernel
  # where `count_byte_class_popcnt?` holds.
  @[NoInline]
  private def self.trace_count_byte_class(n : Int32, backend : Backend, byte_class : Byte::Class) : Nil
    selected = CPU.resolve(backend, n, 16)
    avx2 = count_byte_class_popcnt?(selected, backend, n, byte_class) ? "avx2_popcnt" : "avx2"
    trace_resolved("SIMD.count_byte_class", n, backend, selected, "sse2", avx2, "neon")
  end

  # Counts bytes in a scanner-facing ASCII class.
  def self.count_byte_class(input : Bytes, byte_class : Byte::Class, *, backend : Backend = Backend::Auto) : Int32
    CPU.validate!(backend)
    Scalar.validate_byte_class!(byte_class)
    trace_count_byte_class(input.size, backend, byte_class) if CPU.trace?
    selected = CPU.resolve(backend, input.size, 16)
    {% if flag?(:x86_64) %}
      popcnt = count_byte_class_popcnt?(selected, backend, input.size, byte_class)
    {% end %}
    case selected
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.count_byte_class(input, byte_class)
      {% else %}
        Scalar.count_byte_class(input, byte_class)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if popcnt
          X86::AVX2.count_byte_class_popcnt(input, byte_class)
        else
          X86::AVX2.count_byte_class(input, byte_class)
        end
      {% else %}
        Scalar.count_byte_class(input, byte_class)
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEON.count_byte_class(input, byte_class)
      {% else %}
        Scalar.count_byte_class(input, byte_class)
      {% end %}
    else
      Scalar.count_byte_class(input, byte_class)
    end
  end

  # Counts ASCII bytes matching `byte_class` in `input`'s raw UTF-8 bytes
  # (`String#to_slice`). Returns a byte count, not a Unicode codepoint count.
  def self.count_byte_class(input : String, byte_class : Byte::Class, *, backend : Backend = Backend::Auto) : Int32
    count_byte_class(input.to_slice, byte_class, backend: backend)
  end

  # :nodoc:
  private def self.find_any4_dispatch(haystack : Bytes, n0 : UInt8, n1 : UInt8, n2 : UInt8, n3 : UInt8, backend : Backend) : Int32?
    trace_resolve_sve2("SIMD.find_any_of", haystack.size, backend, 16, SVE2_FEW_LOW, SVE2_ANY4_HIGH) if CPU.trace?
    selected = CPU.resolve(backend, haystack.size, 16)
    case selected
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.find_any4(haystack, n0, n1, n2, n3)
      {% else %}
        Scalar.find_any4(haystack, n0, n1, n2, n3)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.find_any4(haystack, n0, n1, n2, n3)
      {% else %}
        Scalar.find_any4(haystack, n0, n1, n2, n3)
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        if sve2_over_neon?(backend, haystack.size, SVE2_ANY4_HIGH)
          word = n0.to_u64 | n1.to_u64 << 8 | n2.to_u64 << 16 | n3.to_u64 &* 0x0101_0101_0100_0000_u64
          return position_or_nil(ARM::SVE.any_match_position(haystack, word, word))
        end
        ARM::NEON.find_any4(haystack, n0, n1, n2, n3)
      {% else %}
        Scalar.find_any4(haystack, n0, n1, n2, n3)
      {% end %}
    else
      {% if flag?(:aarch64) %}
        if sve2_over_scalar?(backend, haystack.size, SVE2_FEW_LOW)
          word = n0.to_u64 | n1.to_u64 << 8 | n2.to_u64 << 16 | n3.to_u64 &* 0x0101_0101_0100_0000_u64
          return position_or_nil(ARM::SVE.any_match_position(haystack, word, word))
        end
      {% end %}
      Scalar.find_any4(haystack, n0, n1, n2, n3)
    end
  end

  # Returns the first offset in `haystack` matching any byte in `needles`,
  # or `nil` if either slice is empty or no byte matches.
  # For one to four needles, the raw length selects
  # `find_byte`, `find_any2`, `find_any3` or the four-byte `find_any_of` path,
  # even with duplicates. Longer slices build a bitmap and dispatch by
  # distinct count. Use `SIMD::Byte::Set` to reuse the tables across searches.
  def self.find_any_of(haystack : Bytes, needles : Bytes, *, backend : Backend = Backend::Auto) : Int32?
    # Length and backend checks here, as before; the selection follows the trace.
    CPU.resolve(backend, haystack.size, 16)
    raise ArgumentError.new("SIMD length must be non-negative (got #{needles.size})") if needles.size < 0
    return nil if haystack.empty? || needles.empty?
    return find_byte(haystack, needles[0], backend: backend) if needles.size == 1
    return find_any2(haystack, needles[0], needles[1], backend: backend) if needles.size == 2
    return find_any3(haystack, needles[0], needles[1], needles[2], backend: backend) if needles.size == 3
    if needles.size == 4
      return find_any4_dispatch(haystack, needles[0], needles[1], needles[2], needles[3], backend)
    end

    bitmap = StaticArray(UInt64, 4).new(0_u64)
    uniq = StaticArray(UInt8, 16).new(0_u8)
    tables = StaticArray(UInt8, 32).new(0_u8)
    count = Byte::Set.build_bitmap(needles, bitmap.to_unsafe, uniq.to_unsafe)
    find_any_of_built(haystack, count, uniq.to_unsafe, bitmap.to_unsafe, tables.to_unsafe, tables.to_unsafe + 16, count <= 8, backend, needles)
  end

  # Finds the earliest byte in `haystack` that is in `set`. Returns `nil` when
  # `haystack` or `set` is empty or no byte matches. Dispatch uses the
  # distinct count and reuses the prepared tables, so repeated bytes in the
  # set cost nothing. docs/API.md lists the kernel for each count and length.
  @[AlwaysInline]
  def self.find_any_of(haystack : Bytes, set : Byte::Set) : Int32?
    position_or_nil(set_position(haystack, set, Backend::Auto))
  end

  def self.find_any_of(haystack : Bytes, set : Byte::Set, *, backend : Backend) : Int32?
    position_or_nil(set_position(haystack, set, backend))
  end

  # :nodoc: The search of `find_any_of`, which returns a position as `position_or_nil` takes it.
  @[AlwaysInline]
  def self.set_position(haystack : Bytes, set : Byte::Set, backend : Backend) : Int64
    # `Auto`'s usual searches, tested first and small enough to inline. Every
    # other case takes the full dispatcher.
    {% if flag?(:aarch64) %}
      if backend.auto? && CPU.untraced_neon?
        if haystack.size >= 16
          return ARM::NEON.exact_tables_position(haystack, set.lo_ptr) if haystack.size <= set.exact_limit
        elsif haystack.size > 0
          return ARM::NEON.short_bitmap_position(haystack, set.bitmap_ptr)
        end
      end
    {% elsif flag?(:x86_64) %}
      if backend.auto? && haystack.size > 0 && CPU.direct_avx2_max > 0
        if haystack.size <= set.exact_limit
          # Longer inputs take one test here. Another one cost them 4% on Zen 3.
          if haystack.size <= 32
            if haystack.size < 16
              return X86::SSE2.nibble_exact_position_ssse3(haystack, set.lo_ptr, set.hi_ptr, set.bitmap_ptr)
            end
            {% if flag?(:win32) %}
              return X86::AVX2.exact_tables_position_to_32(haystack, set.lo_ptr)
            {% else %}
              X86::AVX2.return_member_position_to_32(haystack, set.lo_ptr)
            {% end %}
          end
          return X86::AVX2.nibble_exact_position(haystack, set.lo_ptr, set.hi_ptr, set.bitmap_ptr)
        elsif haystack.size > set.avx512_over
          # The hint gives the other sets the straight way.
          if LLVM.expect_i1(haystack.size > set.compare_two_over, false)
            return X86::AVX512.any2_position(haystack, set.uniq_ptr[0], set.uniq_ptr[1])
          end
          return X86::AVX512.bitmap_position(haystack, set.bitmap_ptr)
        elsif haystack.size <= set.avx512_short_max
          return X86::AVX512.short_bitmap_position(haystack, set.bitmap_ptr)
        end
      end
    {% end %}
    route_set_position(haystack, set, backend)
  end

  # :nodoc: Sends a long input straight to the search that `find_byte`, `find_any2` or
  # `find_any3` would choose for a set of one to three, or to SVE2's, and everything else to
  # the full dispatcher. A set of three took 7 ns longer on Zen 3 through the dispatcher.
  # It is a function of jumps alone. In the dispatcher these tests came after it had saved
  # its registers.
  @[NoInline]
  private def self.route_set_position(haystack : Bytes, set : Byte::Set, backend : Backend) : Int64
    {% if flag?(:x86_64) %}
      if haystack.size > set.compare_over && backend.auto?
        if set.size == 3
          if haystack.size <= CPU.direct_avx2_max
            return X86::AVX2.any3_position(haystack, set.uniq_ptr[0], set.uniq_ptr[1], set.uniq_ptr[2])
          end
        elsif haystack.size > CPU.direct_avx512_over
          return X86::AVX512.byte_position(haystack, set.uniq_ptr[0]) if set.size == 1
          return X86::AVX512.any2_position(haystack, set.uniq_ptr[0], set.uniq_ptr[1])
        elsif haystack.size <= CPU.direct_avx2_max
          return X86::AVX2.byte_position(haystack, set.uniq_ptr[0]) if set.size == 1
          return X86::AVX2.any2_position(haystack, set.uniq_ptr[0], set.uniq_ptr[1])
        end
      end
    {% elsif flag?(:aarch64) %}
      # Past the limit of its tables a set of three or more has at most 16 members, and SVE2.
      if 0 < set.exact_limit < haystack.size && backend.auto? && CPU.untraced_neon?
        return ARM::NEON.byte_position(haystack, set.uniq_ptr[0]) if set.size == 1
        if CPU.sve2?
          words = set.uniq_ptr.as(UInt64*)
          return ARM::SVE.any_match_position(haystack, words[0], words[1])
        end
        return ARM::NEON.any2_position(haystack, set.uniq_ptr[0], set.uniq_ptr[1])
      end
    {% end %}
    dispatch_set_position(haystack, set, backend)
  end

  # :nodoc: The full dispatcher for a prepared set. Inlined into the method
  # above, it made callers spill registers around the usual search.
  @[NoInline]
  private def self.dispatch_set_position(haystack : Bytes, set : Byte::Set, backend : Backend) : Int64
    {% if flag?(:aarch64) %}
      # `Auto`'s searches above, for a set whose tables are not exact and while
      # tracing. One or two members in over 128 bytes go on to `find_byte` and
      # `find_any2`, and with SVE2 up to 16 members go on to `MATCH` where that is
      # faster.
      if backend.auto? && haystack.size > 0 && 0 < set.size < 256 && CPU::FEATURES.neon? &&
         (haystack.size < 16 || (set.exact? ? haystack.size <= set.exact_limit : set.size > 16 || !CPU.sve2?))
        CPU.trace_dispatch("SIMD.find_any_of", haystack.size, backend, "neon") if CPU.trace?
        return position_or_minus(ARM::NEON.find_any_nibble_verified(haystack, set.lo_ptr, set.hi_ptr, set.bitmap_ptr)) unless set.exact?
        return ARM::NEON.nibble_exact_position(haystack, set.lo_ptr, set.bitmap_ptr)
      end
    {% elsif flag?(:x86_64) %}
      # The searches above with AVX-512, while tracing.
      if backend.auto? && haystack.size > 0 && set.avx512_short_max > 0
        return dispatch_byte_position(haystack, set.uniq_ptr[0], backend) if haystack.size > set.compare_over
        CPU.trace_dispatch("SIMD.find_any_of", haystack.size, backend, "avx512") if CPU.trace?
        return X86::AVX512.short_bitmap_position(haystack, set.bitmap_ptr) if haystack.size <= set.avx512_short_max
        return X86::AVX512.any2_position(haystack, set.uniq_ptr[0], set.uniq_ptr[1]) if haystack.size > set.compare_two_over
        return X86::AVX512.bitmap_position(haystack, set.bitmap_ptr)
      end
      # The searches above with AVX2, while tracing.
      if CPU.trace? && backend.auto? && 0 < haystack.size <= set.exact_limit && CPU::FEATURES.avx2? && CPU.ssse3?
        CPU.trace_dispatch("SIMD.find_any_of", haystack.size, backend, haystack.size < 16 ? "ssse3" : "avx2")
        return X86::AVX2.exact_tables_position_to_32(haystack, set.lo_ptr) if 16 <= haystack.size <= 32
        return X86::AVX2.nibble_exact_position(haystack, set.lo_ptr, set.hi_ptr, set.bitmap_ptr)
      end
    {% end %}
    CPU.resolve(backend, haystack.size, 16)
    return -1_i64 if haystack.empty? || set.empty?
    return dispatch_byte_position(haystack, set.uniq_ptr[0], backend) if set.size == 1
    return dispatch_any2_position(haystack, set.uniq_ptr[0], set.uniq_ptr[1], backend) if set.size == 2
    position_or_minus(find_any_of_built(haystack, set.size, set.uniq_ptr, set.bitmap_ptr, set.lo_ptr, set.hi_ptr, set.exact?, backend))
  end

  # Finds the earliest byte in `haystack`'s raw UTF-8 bytes (`String#to_slice`)
  # that is in `set`. Returns a 0-based byte offset (not a Unicode codepoint
  # index), or `nil` if not found.
  def self.find_any_of(haystack : String, set : Byte::Set, *, backend : Backend = Backend::Auto) : Int32?
    find_any_of(haystack.to_slice, set, backend: backend)
  end

  # :nodoc: Whether `Auto` searches `n` bytes for more than two needles with AVX-512.
  @[AlwaysInline]
  private def self.avx512_set?(n : Int32, backend : Backend) : Bool
    {% if flag?(:x86_64) %}
      backend.auto? && n >= Byte::Set::AVX512_MIN && CPU.avx512_sets?
    {% else %}
      false
    {% end %}
  end

  # :nodoc: find_any_of's selection for `count` distinct needles, with
  # `bitmap` and the first 16 of them (`uniq`) built by
  # `Byte::Set.build_bitmap`. A prepared set also supplies its nibble tables,
  # `lo` with `hi` right after it. Without one, `needles` fills the zeroed
  # tables for 5 to 255 distinct bytes, unless SVE2 handles the search.
  # `exact` is whether the tables are, so that a match needs no check.
  private def self.find_any_of_built(haystack : Bytes, count : Int32, uniq : Pointer(UInt8), bitmap : Pointer(UInt64),
                                     lo : Pointer(UInt8), hi : Pointer(UInt8), exact : Bool, backend : Backend,
                                     needles : Bytes? = nil) : Int32?
    return find_byte(haystack, uniq[0], backend: backend) if count == 1
    return find_any2(haystack, uniq[0], uniq[1], backend: backend) if count == 2
    # Three or four that AVX-512 searches faster by their bitmap go on.
    unless avx512_set?(haystack.size, backend)
      return find_any3(haystack, uniq[0], uniq[1], uniq[2], backend: backend) if count == 3
      return find_any4_dispatch(haystack, uniq[0], uniq[1], uniq[2], uniq[3], backend) if count == 4
    end
    return 0 if count == 256

    {% if flag?(:aarch64) %}
      # SVE2's MATCH table holds up to 16 needles. Larger sets fall through
      # to the NEON or scalar path.
      if count <= 16 && sve2_rung?(CPU.resolve(backend, haystack.size, 16), backend, haystack.size, SVE2_MANY_LOW, SVE2_MANY_LOW)
        trace_resolve_sve2("SIMD.find_any_of", haystack.size, backend, 16, SVE2_MANY_LOW, SVE2_MANY_LOW) if CPU.trace?
        # A prepared set has filled its 16 entries already.
        words_lo, words_hi = needles ? ARM::SVE.needle_words(uniq, count) : {uniq.as(UInt64*)[0], uniq.as(UInt64*)[1]}
        return position_or_nil(ARM::SVE.any_match_position(haystack, words_lo, words_hi))
      end
    {% end %}

    {% if flag?(:x86_64) %}
      # The bitmap is exact for every set, so this needs no nibble tables.
      # Explicit `AVX512` takes it for the counts that a raw list brings here.
      if avx512_set?(haystack.size, backend) || (backend.avx512? && CPU.avx512_sets?)
        CPU.trace_dispatch("SIMD.find_any_of", haystack.size, backend, "avx512") if CPU.trace?
        return position_or_nil(X86::AVX512.bitmap_position(haystack, bitmap))
      end
    {% end %}

    trace_resolve_ssse3("SIMD.find_any_of", haystack.size, backend, 16, "scalar") if CPU.trace?
    selected = CPU.resolve(backend, haystack.size, 16)
    {% if flag?(:x86_64) %}
      # On the SSE2 route, PSHUFB needs SSSE3 (SSE41 tier, docs/PLAN.md D4).
      # Explicit SSE2 runs the scalar bitmap.
      # AVX2 checks SSSE3 at its own short-input handoff because masking
      # SSSE3 leaves AVX2 available.
      ssse3 = ssse3_rung?(selected, backend)
    {% end %}
    Byte::Set.build_nibbles(count, uniq, needles, lo, hi) if needles
    if exact
      case selected
      when .avx2?
        {% if flag?(:x86_64) %}
          position_or_nil(X86::AVX2.nibble_exact_position(haystack, lo, hi, bitmap))
        {% else %}
          Scalar.find_any_of_bitmap(haystack, bitmap)
        {% end %}
      when .sse2?
        {% if flag?(:x86_64) %}
          ssse3 ? position_or_nil(X86::SSE2.nibble_exact_position_ssse3(haystack, lo, hi, bitmap)) : Scalar.find_any_of_bitmap(haystack, bitmap)
        {% else %}
          Scalar.find_any_of_bitmap(haystack, bitmap)
        {% end %}
      when .neon?
        {% if flag?(:aarch64) %}
          position_or_nil(ARM::NEON.nibble_exact_position(haystack, lo, bitmap))
        {% else %}
          Scalar.find_any_of_bitmap(haystack, bitmap)
        {% end %}
      else
        Scalar.find_any_of_bitmap(haystack, bitmap)
      end
    else
      case selected
      when .avx2?
        {% if flag?(:x86_64) %}
          X86::AVX2.find_any_nibble_verified(haystack, lo, hi, bitmap)
        {% else %}
          Scalar.find_any_of_bitmap(haystack, bitmap)
        {% end %}
      when .sse2?
        {% if flag?(:x86_64) %}
          ssse3 ? X86::SSE2.find_any_nibble_verified_ssse3(haystack, lo, hi, bitmap) : Scalar.find_any_of_bitmap(haystack, bitmap)
        {% else %}
          Scalar.find_any_of_bitmap(haystack, bitmap)
        {% end %}
      when .neon?
        {% if flag?(:aarch64) %}
          ARM::NEON.find_any_nibble_verified(haystack, lo, hi, bitmap)
        {% else %}
          Scalar.find_any_of_bitmap(haystack, bitmap)
        {% end %}
      else
        Scalar.find_any_of_bitmap(haystack, bitmap)
      end
    end
  end

  # Finds the earliest byte in `haystack`'s raw UTF-8 bytes (`String#to_slice`)
  # matching any individual UTF-8 byte of `needles` (each byte of `needles` is
  # matched independently, not as multi-byte characters). Returns a 0-based
  # byte offset (not a Unicode codepoint index), or `nil` if not found.
  def self.find_any_of(haystack : String, needles : String, *, backend : Backend = Backend::Auto) : Int32?
    find_any_of(haystack.to_slice, needles.to_slice, backend: backend)
  end

  # Finds the earliest byte in `haystack` matching any individual raw UTF-8 byte
  # of `needles` (`String#to_slice`; each byte of `needles` is matched
  # independently, not as multi-byte characters). Returns a 0-based byte offset,
  # or `nil` if not found.
  def self.find_any_of(haystack : Bytes, needles : String, *, backend : Backend = Backend::Auto) : Int32?
    find_any_of(haystack, needles.to_slice, backend: backend)
  end

  # Finds the earliest byte in `haystack`'s raw UTF-8 bytes (`String#to_slice`)
  # equal to any byte in `needles`. Returns a 0-based byte offset (not a
  # Unicode codepoint index), or `nil` if not found.
  def self.find_any_of(haystack : String, needles : Bytes, *, backend : Backend = Backend::Auto) : Int32?
    find_any_of(haystack.to_slice, needles, backend: backend)
  end
end
