# SIMD JSON Stage-1 structural indexer (`SIMD::JSON`).
#
# Follows simdjson's Stage-1 algorithm over 64-byte blocks.
# - Block classification on AVX-512BW, AVX2, SSSE3, NEON or Scalar.
# - Backslash-escape carry propagation across block boundaries.
# - Quote parity from `SIMD.prefix_xor` (PCLMULQDQ, PMULL or Scalar).
# - Optional whole-input validation via `SIMD::UTF8.valid?` before indexing (on by default).
# - The `< 64`-byte tail goes through a stack buffer padded with `0x20_u8`; only its
#   structurals are masked to the tail length.
# - Capacity checks that cannot overflow (`structurals.popcount.to_i32 <= dst.size - written`).
# - `SIMD::Validation.validate_writable!(dst)` and overlap rejection run before any write.
require "./core"
require "./UTF-8"
require "./CLMUL"

{% if flag?(:x86_64) %}
  require "./backends/x86/JSON"
  require "./backends/x86/SSE2/JSON"
  require "./backends/x86/AVX2/JSON"
  require "./backends/x86/AVX-512/JSON"
{% elsif flag?(:aarch64) %}
  require "./backends/ARM/NEON/JSON"
{% end %}

module SIMD::JSON
  class Error < ArgumentError; end

  private EVEN_BITS = 0x5555_5555_5555_5555_u64

  # Machine-verified JSON nibble-hash LUTs (high_nibble_lut[8..15] == 0_u8).
  private JSON_LO_NIBBLE_LUT = StaticArray[
    0x01_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8,
    0x00_u8, 0x02_u8, 0x0a_u8, 0x10_u8, 0x04_u8, 0x12_u8, 0x00_u8, 0x00_u8,
  ]

  private JSON_HI_NIBBLE_LUT = StaticArray[
    0x02_u8, 0x00_u8, 0x05_u8, 0x08_u8, 0x00_u8, 0x10_u8, 0x00_u8, 0x10_u8,
    0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8,
  ]

  private enum Tier
    Scalar
    SSSE3
    AVX2
    AVX512BW
    NEON

    # The suffix of the kernel `classify_64` runs for this tier, for dispatch
    # events (docs/PLAN.md D8).
    def suffix : String
      case self
      in .scalar?    then "scalar"
      in .ssse3?     then "ssse3"
      in .avx2?      then "avx2"
      in .avx512_bw? then "avx512"
      in .neon?      then "neon"
      end
    end
  end

  # :nodoc:
  # Specs check all 16-bit backslash patterns at either block edge and
  # repeated across the block, with both incoming carry values.
  # Returns `{escaped_mask, next_prev_escaped}` where `prev_escaped` is `0_u64` or `1_u64`.
  def self.find_escaped(bs_bits : UInt64, prev_escaped : UInt64) : {UInt64, UInt64}
    potential_escape = bs_bits & ~prev_escaped
    starts = potential_escape & ~(potential_escape << 1)
    even_starts = starts & EVEN_BITS
    odd_starts = starts & ~EVEN_BITS
    even_runs_plus1 = (potential_escape &+ even_starts) ^ potential_escape
    odd_runs_plus1 = (potential_escape &+ odd_starts) ^ potential_escape
    escaped = (even_runs_plus1 & ~EVEN_BITS) | (odd_runs_plus1 & EVEN_BITS) | prev_escaped
    next_prev_escaped = (bs_bits & ~escaped) >> 63
    {escaped, next_prev_escaped}
  end

  # Stage-1 structural indexer (simdjson algorithm).
  # Writes sorted 0-based byte offsets of JSON structural characters
  # (`{`, `}`, `[`, `]`, `:`, `,`), string opening quotes (`"`), and primitive
  # token starts (numbers, `true`, `false`, `null`) into `dst`, returning the
  # count written.
  #
  # Raises:
  # - `ArgumentError`: read-only `dst`, `dst`/`src` overlap, `dst.size < required`,
  #   or unsupported explicit `backend`.
  # - `SIMD::JSON::Error`: unclosed string at EOF, unescaped control char (`< 0x20`)
  #   inside a string, or invalid UTF-8 (when `validate_utf8: true`).
  #
  # Empty input returns zero after backend and buffer checks, without dispatch.
  # For nonempty input, optional UTF-8 validation runs before any write.
  # Capacity is checked per block. Insufficient space, a control character in
  # a string or an unclosed string can leave partial output in `dst`.
  # Its contents are unspecified on those errors.
  def self.index_structural(
    dst : Slice(UInt32),
    src : Bytes,
    *,
    validate_utf8 : Bool = true,
    backend : Backend = Backend::Auto,
  ) : Int32
    CPU.validate!(backend)
    SIMD::Validation.validate_writable!(dst)
    if SIMD::Validation.regions_overlap?(dst, src)
      raise ArgumentError.new("destination must not overlap source")
    end

    len = src.size
    return 0 if len == 0

    if validate_utf8
      unless SIMD::UTF8.valid?(src, backend: backend)
        raise Error.new("invalid UTF-8 in JSON input")
      end
    end

    # Select both kernels once before the block loop. Each block reuses
    # them without another CPU predicate or trace check.
    tier, pxor = CPU.trace? ? select_kernels_traced(len, backend) : {select_tier(backend), SIMD.prefix_xor_word_kernel(backend)}
    ptr = src.to_unsafe
    dst_ptr = dst.to_unsafe
    dst_size = dst.size

    masks = StaticArray(UInt64, 5).new(0_u64)
    masks_ptr = masks.to_unsafe

    prev_escaped = 0_u64
    prev_in_string = 0_u64
    prev_scalar = 0_u64
    written = 0
    offset = 0

    full_end = len & ~63
    while offset < full_end
      classify_64(tier, ptr + offset, masks_ptr)

      bs_bits = masks[0]
      quote_bits = masks[1]
      op_bits = masks[2]
      ws_bits = masks[3]
      ctrl_bits = masks[4]

      escaped, prev_escaped = find_escaped(bs_bits, prev_escaped)
      unescaped_quotes = quote_bits & ~escaped
      in_string = SIMD.prefix_xor_word(pxor, unescaped_quotes) ^ prev_in_string
      prev_in_string = (in_string.to_i64! >> 63).to_u64!

      if (ctrl_bits & in_string) != 0_u64
        raise Error.new("unescaped control character in JSON string")
      end

      real_structurals = op_bits & ~in_string
      scalar_mask = ~(op_bits | ws_bits | quote_bits) & ~in_string
      pseudo_structurals = scalar_mask & ~((scalar_mask << 1) | prev_scalar)
      prev_scalar = scalar_mask >> 63

      structurals = real_structurals | (unescaped_quotes & in_string) | pseudo_structurals

      count = structurals.popcount.to_i32
      if count > dst_size - written
        raise ArgumentError.new("destination too small for JSON structural index")
      end

      block_base = offset.to_u32
      while structurals != 0_u64
        dst_ptr[written] = block_base &+ structurals.trailing_zeros_count.to_u32
        written += 1
        structurals &= structurals &- 1_u64
      end

      offset += 64
    end

    rem = len - offset
    if rem > 0
      # The < 64-byte tail buffer is filled with spaces (0x20_u8), not 0x00.
      tail = StaticArray(UInt8, 64).new(0x20_u8)
      tail.to_unsafe.copy_from(ptr + offset, rem)

      classify_64(tier, tail.to_unsafe, masks_ptr)

      bs_bits = masks[0]
      quote_bits = masks[1]
      op_bits = masks[2]
      ws_bits = masks[3]
      ctrl_bits = masks[4]

      escaped, prev_escaped = find_escaped(bs_bits, prev_escaped)
      unescaped_quotes = quote_bits & ~escaped
      in_string = SIMD.prefix_xor_word(pxor, unescaped_quotes) ^ prev_in_string
      prev_in_string = (in_string.to_i64! >> 63).to_u64!

      if (ctrl_bits & in_string) != 0_u64
        raise Error.new("unescaped control character in JSON string")
      end

      real_structurals = op_bits & ~in_string
      scalar_mask = ~(op_bits | ws_bits | quote_bits) & ~in_string
      pseudo_structurals = scalar_mask & ~((scalar_mask << 1) | prev_scalar)

      # Only the structurals are masked to the tail; ws_bits, ctrl_bits and in_string are not.
      structurals = (real_structurals | (unescaped_quotes & in_string) | pseudo_structurals) & ((1_u64 << rem) &- 1_u64)

      count = structurals.popcount.to_i32
      if count > dst_size - written
        raise ArgumentError.new("destination too small for JSON structural index")
      end

      block_base = offset.to_u32
      while structurals != 0_u64
        dst_ptr[written] = block_base &+ structurals.trailing_zeros_count.to_u32
        written += 1
        structurals &= structurals &- 1_u64
      end
    end

    if prev_in_string != 0_u64
      raise Error.new("unclosed JSON string")
    end

    written
  end

  # Convenience overload accepting a `String` (indexed by raw UTF-8 byte offsets).
  def self.index_structural(
    dst : Slice(UInt32),
    src : String,
    *,
    validate_utf8 : Bool = true,
    backend : Backend = Backend::Auto,
  ) : Int32
    index_structural(dst, src.to_slice, validate_utf8: validate_utf8, backend: backend)
  end

  # Returns a view of the written offsets. The backing buffer reserves one
  # UInt32 per input byte. Use index_structural to reuse your own buffer.
  def self.index_structural_copy(
    src : Bytes | String,
    *,
    validate_utf8 : Bool = true,
    backend : Backend = Backend::Auto,
  ) : Slice(UInt32)
    bytes = src.is_a?(String) ? src.to_slice : src
    buf = Slice(UInt32).new(bytes.size)
    count = index_structural(buf, bytes, validate_utf8: validate_utf8, backend: backend)
    buf[0, count]
  end

  # With tracing enabled, optional `UTF8.valid?` reports first. If it fails,
  # indexing stops there. Otherwise we report `JSON.index_structural` with
  # `n` in input bytes, then `SIMD.prefix_xor` with `n` in 64-bit masks
  # (one per block including the padded tail). Both selections precede
  # indexing, so neither event carries `done` (docs/PLAN.md D8).
  @[NoInline]
  private def self.select_kernels_traced(len : Int32, backend : Backend) : {Tier, SIMD::XOR::Prefix::Kernel}
    tier = select_tier(backend)
    CPU.trace_dispatch("JSON.index_structural", len, backend, tier.suffix)
    {tier, SIMD.prefix_xor_word_kernel_traced((len - 1) // 64 + 1, backend)} # len > 0
  end

  # Selects the best supported classifier at or below `backend`'s tier
  # (docs/PLAN.md D4). SSSE3 is tier `SSE41`, so explicit `SSE2` runs Scalar.
  # Even a single space-padded tail uses the selected classifier.
  private def self.select_tier(backend : Backend) : Tier
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512?
        Tier::AVX512BW
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        Tier::AVX2
      elsif t >= 2 && CPU.ssse3?
        Tier::SSSE3
      else
        Tier::Scalar
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        Tier::NEON
      else
        Tier::Scalar
      end
    {% else %}
      Tier::Scalar
    {% end %}
  end

  private def self.classify_64(tier : Tier, ptr : Pointer(UInt8), out_masks : Pointer(UInt64)) : Nil
    case tier
    when .avx512_bw?
      {% if flag?(:x86_64) %}
        X86::JSON.classify_64_avx512(ptr, out_masks)
      {% else %}
        classify_64_scalar(ptr, out_masks)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::JSON.classify_64_avx2(ptr, out_masks)
      {% else %}
        classify_64_scalar(ptr, out_masks)
      {% end %}
    when .ssse3?
      {% if flag?(:x86_64) %}
        X86::JSON.classify_64_ssse3(ptr, out_masks)
      {% else %}
        classify_64_scalar(ptr, out_masks)
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEON::JSON.classify_64_neon(ptr, out_masks)
      {% else %}
        classify_64_scalar(ptr, out_masks)
      {% end %}
    else
      classify_64_scalar(ptr, out_masks)
    end
  end

  private def self.classify_64_scalar(ptr : Pointer(UInt8), out_masks : Pointer(UInt64)) : Nil
    bs = 0_u64
    quote = 0_u64
    op = 0_u64
    ws = 0_u64
    ctrl = 0_u64

    64.times do |i|
      b = ptr[i]
      bit = 1_u64 << i
      bs |= bit if b == 0x5c_u8
      quote |= bit if b == 0x22_u8
      ctrl |= bit if b < 0x20_u8
      cls = JSON_LO_NIBBLE_LUT.to_unsafe[b & 0x0f_u8] & JSON_HI_NIBBLE_LUT.to_unsafe[b >> 4]
      op |= bit if (cls & 0x1c_u8) != 0_u8
      ws |= bit if (cls & 0x03_u8) != 0_u8
    end

    out_masks[0] = bs
    out_masks[1] = quote
    out_masks[2] = op
    out_masks[3] = ws
    out_masks[4] = ctrl
  end
end
