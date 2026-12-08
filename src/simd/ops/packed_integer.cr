module SIMD::Scalar
  {% for type in [Int32, UInt32] %}
    def self.mul(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dst.size.times { |i| dst[i] = a[i] &* b[i] }
    end
  {% end %}
  {% for type, wide in {Int16 => Int32, UInt16 => UInt32} %}
    def self.mul_high(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dst.size.times { |i| dst[i] = {{type}}.new!(({{wide}}.new(a[i]) * {{wide}}.new(b[i])) >> 16) }
    end
    def self.mul_widened(dst : Slice({{wide}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dst.size.times { |i| dst[i] = {{wide}}.new(a[i]) * {{wide}}.new(b[i]) }
    end
  {% end %}
  {% for source, target in {Int16 => Int8, UInt16 => UInt8} %}
    def self.narrow_saturating(dst : Slice({{target}}), src : Slice({{source}})) : Nil
      dst.size.times do |i|
        value = src[i]
        dst[i] = value < {{target}}::MIN ? {{target}}::MIN : value > {{target}}::MAX ? {{target}}::MAX : {{target}}.new(value)
      end
    end
  {% end %}
end

module SIMD
  {% for type in [Int32, UInt32] %}
    def self.mul(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      CPU.validate!(backend)
      validate_numeric!(dst, a, b)
      # No NEON kernel: NEON runs the scalar code.
      trace_resolve_sse41("SIMD.mul", dst.size, backend, 4, "scalar") if CPU.trace?
      selected = CPU.resolve(backend, dst.size, 4)
      {% if flag?(:x86_64) %}
        # PMULLD is SSE4.1, SSE41's tier (docs/PLAN.md D4).
        sse41 = sse41_rung?(selected, backend)
        if selected.avx2?
          return X86::AVX2.mul(dst, a, b)
        elsif selected.sse2?
          return X86::SSE41.mul(dst, a, b) if sse41
          return X86::SSE2.mul(dst, a, b)
        end
      {% end %}
      Scalar.mul(dst, a, b)
    end
  {% end %}

  {% for type, wide in {Int16 => Int32, UInt16 => UInt32} %}
    # High 16 bits of the exact signed/unsigned 32-bit product.
    def self.mul_high(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      CPU.validate!(backend)
      validate_numeric!(dst, a, b)
      trace_resolve("SIMD.mul_high", dst.size, backend, 8, "sse2", "avx2", "scalar") if CPU.trace?
      selected = CPU.resolve(backend, dst.size, 8)
      {% if flag?(:x86_64) %}
        return X86::AVX2.mul_high(dst, a, b) if selected.avx2?
        return X86::SSE2.mul_high(dst, a, b) if selected.sse2?
      {% end %}
      Scalar.mul_high(dst, a, b)
    end

    # Exact products. Different-width output may not overlap either input.
    def self.mul_widened(dst : Slice({{wide}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      CPU.validate!(backend)
      raise ArgumentError.new("length mismatch") unless dst.size == a.size && a.size == b.size
      validate_writable!(dst)
      raise ArgumentError.new("widening destination overlaps input") if regions_overlap?(dst, a) || regions_overlap?(dst, b)
      trace_resolve("SIMD.mul_widened", dst.size, backend, 8, "sse2", "avx2", "scalar") if CPU.trace?
      selected = CPU.resolve(backend, dst.size, 8)
      {% if flag?(:x86_64) %}
        return X86::AVX2.mul_widened(dst, a, b) if selected.avx2?
        return X86::SSE2.mul_widened(dst, a, b) if selected.sse2?
      {% end %}
      Scalar.mul_widened(dst, a, b)
    end
  {% end %}

  {% for source, target in {Int16 => Int8, UInt16 => UInt8} %}
    # Clamp to the destination range in logical input order. No alias is allowed.
    def self.narrow_saturating(dst : Slice({{target}}), src : Slice({{source}}), *, backend : Backend = Backend::Auto) : Nil
      CPU.validate!(backend)
      raise ArgumentError.new("length mismatch") unless dst.size == src.size
      validate_writable!(dst)
      raise ArgumentError.new("narrowing destination overlaps input") if regions_overlap?(dst, src)
      trace_resolve("SIMD.narrow_saturating", dst.size, backend, 16, "sse2", "avx2", "scalar") if CPU.trace?
      selected = CPU.resolve(backend, dst.size, 16)
      {% if flag?(:x86_64) %}
        return X86::AVX2.narrow_saturating(dst, src) if selected.avx2?
        return X86::SSE2.narrow_saturating(dst, src) if selected.sse2?
      {% end %}
      Scalar.narrow_saturating(dst, src)
    end
  {% end %}
end
