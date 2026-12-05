# Pure Crystal SIMD kernels. SIMDe is used only as documentation/reference for
# instruction semantics, not linked or required by this shard.
require "./simd/core"

require "./simd/backends/scalar/scalar"
require "./simd/backends/scalar/numeric"
require "./simd/backends/scalar/byte_search"

{% if flag?(:x86_64) %}
  require "./simd/backends/x86/sse2"
  require "./simd/backends/x86/sse2_numeric"
  require "./simd/backends/x86/sse2_byte_search"
  require "./simd/backends/x86/avx2"
  require "./simd/backends/x86/avx2_numeric"
  require "./simd/backends/x86/avx2_byte_search"
  require "./simd/backends/x86/avx2_short_byte_search"
  require "./simd/backends/x86/shift_reduce"
  require "./simd/backends/x86/extended_integer"
{% elsif flag?(:aarch64) %}
  require "./simd/backends/arm/neon"
  require "./simd/backends/arm/neon_byte_search"
  require "./simd/backends/arm/neon_numeric"
  require "./simd/backends/arm/neon_packed_masks"
{% end %}

module SIMD
  def self.find_byte(input : Bytes, needle : UInt8, *, backend : Backend = Backend::Auto) : Int32?
    selected = CPU.resolve(backend, input.size, 16)
    case selected
    when .scalar? then Scalar.find_byte(input, needle)
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.find_byte(input, needle)
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.find_byte(input, needle)
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEON.find_byte(input, needle)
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
    find_byte(input.to_slice, needle, backend: backend)
  end

  def self.count_byte(input : Bytes, needle : UInt8, *, backend : Backend = Backend::Auto) : Int32
    selected = CPU.resolve(backend, input.size, 16)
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
    selected = CPU.resolve(backend, input.size, 16)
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
    selected = CPU.resolve(backend, dst.size, 4)
    validate_floats!(dst, a, b)
    case selected
    when .scalar? then Scalar.add(dst, a, b)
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
    selected = CPU.resolve(backend, dst.size, 4)
    validate_floats!(dst, a, b)
    case selected
    when .scalar? then Scalar.mul(dst, a, b)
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

require "./simd/ops/numeric"
require "./simd/ops/byte_search"

require "./simd/ops/shift_reduce"

require "./simd/ops/lookup"
require "./simd/ops/packed_integer"
require "./simd/ops/logical"
require "./simd/ops/predicates"
require "./simd/ops/variable_shift"
{% if flag?(:x86_64) %}
  require "./simd/backends/x86/lookup"
  require "./simd/backends/x86/packed_integer"
  require "./simd/backends/x86/logical"
  require "./simd/backends/x86/predicates"
  require "./simd/backends/x86/variable_shift"
{% end %}

# R02/R03 portable integer building blocks (scalar/SSE2/AVX2).
require "./simd/ops/integer_helpers"
{% if flag?(:x86_64) %}
  require "./simd/backends/x86/integer_helpers"
{% end %}

# P07 floating sign-bit operations and square root.
require "./simd/ops/float_extensions"
{% if flag?(:x86_64) %}
  require "./simd/backends/x86/float_extensions"
{% end %}

# P08 deterministic IEEE floating extrema with signed-zero/NaN contracts.
require "./simd/ops/ordered_extrema"
{% if flag?(:x86_64) %}
  require "./simd/backends/x86/ordered_extrema"
{% end %}

# P08 integer range clamp plus scalar-oracle widened 32-bit saturation.
require "./simd/ops/range_arithmetic"
{% if flag?(:x86_64) %}
  require "./simd/backends/x86/range_arithmetic"
{% end %}

# R04 buffer-composable fused search/classification/select primitive.
{% if flag?(:x86_64) %}
  require "./simd/backends/x86/composition"
{% end %}
require "./simd/ops/composition"

# Packed Boolean mask ABI and operations (R05).
require "./simd/ops/packed_masks"
{% if flag?(:x86_64) %}
  require "./simd/backends/x86/packed_masks"
  require "./simd/backends/x86/packed_selection"
  require "./simd/backends/x86/packed_codec"
{% end %}

# Track 2 Wave 4: Branchless stream compaction & expansion (SIMD.compress / SIMD.expand).
require "./simd/compress"

# Track 3: CLMUL/GFNI, UTF-8 validation, Base64 codec, and JSON Stage-1 structural indexer.
require "./simd/clmul"
require "./simd/utf8"
require "./simd/base64"
require "./simd/json"

# Track 4: FP16/BF16 half-precision, SIMD::Math transcendentals, bit/byte distances, and SIMD::Complex.
require "./simd/half_float"
require "./simd/math"
require "./simd/distances"
require "./simd/complex"
require "./simd/linalg"
require "./simd/quant"
