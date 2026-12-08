# Bitwise operations use the same representation at every integer lane width.
module SIMD::Scalar
  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64] %}
    def self.bit_not(dst : Slice({{type}}), src : Slice({{type}})) : Nil
      dst.size.times { |i| dst[i] = ~src[i] }
    end
    # Deliberately a AND (NOT b), rather than the x86 operand-order convention.
    def self.bit_andnot(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dst.size.times { |i| dst[i] = a[i] & ~b[i] }
    end
  {% end %}
end

module SIMD
  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64] %}
    def self.bit_not(dst : Slice({{type}}), src : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      CPU.validate!(backend)
      raise ArgumentError.new("length mismatch") unless dst.size == src.size
      validate_numeric_alias!(dst, src)
      trace_resolve("SIMD.bit_not", dst.size, backend, 16 // sizeof({{type}})) if CPU.trace?
      selected = CPU.resolve(backend, dst.size, 16 // sizeof({{type}}))
      {% if flag?(:x86_64) %}
        dest = dst.to_unsafe.as(Pointer(UInt8))
        source = src.to_unsafe.as(Pointer(UInt8))
        bytes = dst.size.to_i64 * sizeof({{type}})
        return X86::AVX2.bit_not_bytes(dest, source, bytes) if selected.avx2?
        return X86::SSE2.bit_not_bytes(dest, source, bytes) if selected.sse2?
      {% elsif flag?(:aarch64) %}
        if selected.neon?
          dest = dst.to_unsafe.as(Pointer(UInt8))
          source = src.to_unsafe.as(Pointer(UInt8))
          bytes = dst.size.to_i64 * sizeof({{type}})
          return ARM::NEON.bit_not_bytes(dest, source, bytes)
        end
      {% end %}
      Scalar.bit_not(dst, src)
    end
    def self.bit_andnot(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      CPU.validate!(backend)
      validate_numeric!(dst, a, b)
      trace_resolve("SIMD.bit_andnot", dst.size, backend, 16 // sizeof({{type}})) if CPU.trace?
      selected = CPU.resolve(backend, dst.size, 16 // sizeof({{type}}))
      {% if flag?(:x86_64) %}
        dest = dst.to_unsafe.as(Pointer(UInt8))
        left = a.to_unsafe.as(Pointer(UInt8))
        right = b.to_unsafe.as(Pointer(UInt8))
        bytes = dst.size.to_i64 * sizeof({{type}})
        return X86::AVX2.bit_andnot_bytes(dest, left, right, bytes) if selected.avx2?
        return X86::SSE2.bit_andnot_bytes(dest, left, right, bytes) if selected.sse2?
      {% elsif flag?(:aarch64) %}
        if selected.neon?
          dest = dst.to_unsafe.as(Pointer(UInt8))
          left = a.to_unsafe.as(Pointer(UInt8))
          right = b.to_unsafe.as(Pointer(UInt8))
          bytes = dst.size.to_i64 * sizeof({{type}})
          return ARM::NEON.bit_andnot_bytes(dest, left, right, bytes)
        end
      {% end %}
      Scalar.bit_andnot(dst, a, b)
    end
  {% end %}
end
