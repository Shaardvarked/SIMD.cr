# Portable integer primitives. All operations preserve the established
# destination-alias rule: exact aliasing is supported, partial aliasing is not.
module SIMD::Scalar
  {% for type in [UInt8, UInt16] %}
    # Ceil((a + b) / 2), computed with a wider scalar intermediate.
    def self.average_ceil(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dst.size.times { |i| dst[i] = {{type}}.new((a[i].to_u32 + b[i].to_u32 + 1_u32) // 2_u32) }
    end

    # Floor((a + b) / 2), without intermediate narrow-lane overflow.
    def self.average_floor(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dst.size.times { |i| dst[i] = {{type}}.new((a[i].to_u32 + b[i].to_u32) // 2_u32) }
    end

    # |a - b| in the unsigned lane domain.
    def self.abs_diff(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dst.size.times do |i|
        x, y = a[i], b[i]
        dst[i] = x >= y ? x - y : y - x
      end
    end
  {% end %}

  {% for type in [Int8, Int16, Int32, Int64] %}
    # Two's-complement negation, preserving MIN rather than overflowing.
    def self.negate_wrapping(dst : Slice({{type}}), src : Slice({{type}})) : Nil
      dst.size.times { |i| dst[i] = {{type}}.zero &- src[i] }
    end
  {% end %}

  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64] %}
    # Per-bit selection. This intentionally supports arbitrary bit masks,
    # not just all-ones/zero comparison masks.
    def self.select_bits(dst : Slice({{type}}), mask : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dst.size.times { |i| dst[i] = (mask[i] & a[i]) | (~mask[i] & b[i]) }
    end
  {% end %}
end

module SIMD
  {% for type in [UInt8, UInt16] %}
    {% for name in [:average_ceil, :average_floor, :abs_diff] %}
      def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
        CPU.validate!(backend)
        validate_numeric!(dst, a, b)
        trace_resolve("SIMD.{{name.id}}", dst.size, backend, 16 // sizeof({{type}})) if CPU.trace?
        selected = CPU.resolve(backend, dst.size, 16 // sizeof({{type}}))
        {% if flag?(:x86_64) %}
          return X86::AVX2.{{name.id}}(dst, a, b) if selected.avx2?
          return X86::SSE2.{{name.id}}(dst, a, b) if selected.sse2?
        {% elsif flag?(:aarch64) %}
          return ARM::NEON.{{name.id}}(dst, a, b) if selected.neon?
        {% end %}
        Scalar.{{name.id}}(dst, a, b)
      end
    {% end %}
  {% end %}

  {% for type in [Int8, Int16, Int32, Int64] %}
    def self.negate_wrapping(dst : Slice({{type}}), src : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      CPU.validate!(backend)
      raise ArgumentError.new("length mismatch") unless dst.size == src.size
      validate_numeric_alias!(dst, src)
      trace_resolve("SIMD.negate_wrapping", dst.size, backend, 16 // sizeof({{type}})) if CPU.trace?
      selected = CPU.resolve(backend, dst.size, 16 // sizeof({{type}}))
      {% if flag?(:x86_64) %}
        return X86::AVX2.negate_wrapping(dst, src) if selected.avx2?
        return X86::SSE2.negate_wrapping(dst, src) if selected.sse2?
      {% elsif flag?(:aarch64) %}
        return ARM::NEON.negate_wrapping(dst, src) if selected.neon?
      {% end %}
      Scalar.negate_wrapping(dst, src)
    end
  {% end %}

  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64] %}
    def self.select_bits(dst : Slice({{type}}), mask : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      CPU.validate!(backend)
      raise ArgumentError.new("length mismatch") unless dst.size == mask.size && dst.size == a.size && dst.size == b.size
      validate_numeric_alias!(dst, mask)
      validate_numeric_alias!(dst, a)
      validate_numeric_alias!(dst, b)
      trace_resolve("SIMD.select_bits", dst.size, backend, 16 // sizeof({{type}})) if CPU.trace?
      selected = CPU.resolve(backend, dst.size, 16 // sizeof({{type}}))
      {% if flag?(:x86_64) %}
        bytes = dst.size.to_i64 * sizeof({{type}})
        d = dst.to_unsafe.as(Pointer(UInt8))
        m = mask.to_unsafe.as(Pointer(UInt8))
        l = a.to_unsafe.as(Pointer(UInt8))
        r = b.to_unsafe.as(Pointer(UInt8))
        return X86::AVX2.select_bits_bytes(d, m, l, r, bytes) if selected.avx2?
        return X86::SSE2.select_bits_bytes(d, m, l, r, bytes) if selected.sse2?
      {% elsif flag?(:aarch64) %}
        if selected.neon?
          bytes = dst.size.to_i64 * sizeof({{type}})
          d = dst.to_unsafe.as(Pointer(UInt8))
          m = mask.to_unsafe.as(Pointer(UInt8))
          l = a.to_unsafe.as(Pointer(UInt8))
          r = b.to_unsafe.as(Pointer(UInt8))
          return ARM::NEON.select_bits_bytes(d, m, l, r, bytes)
        end
      {% end %}
      Scalar.select_bits(dst, mask, a, b)
    end
  {% end %}
end
