# P07: bit-exact floating sign operations and IEEE square root.
# Sign operations do not perform floating arithmetic; NaN payload bits and
# signed zero remain intact. SQRT preserves -0, with NaN payload unspecified.
module SIMD::Scalar
  {% for entry in [{Float32, UInt32, 0x8000_0000_u32}, {Float64, UInt64, 0x8000_0000_0000_0000_u64}] %}
    {% type = entry[0] %}
    {% bits = entry[1] %}
    {% sign = entry[2] %}
    def self.abs_bits(dst : Slice({{type}}), src : Slice({{type}})) : Nil
      dst.size.times { |i| dst[i] = (src[i].unsafe_as({{bits}}) & ~{{sign}}).unsafe_as({{type}}) }
    end

    def self.negate_bits(dst : Slice({{type}}), src : Slice({{type}})) : Nil
      dst.size.times { |i| dst[i] = (src[i].unsafe_as({{bits}}) ^ {{sign}}).unsafe_as({{type}}) }
    end

    def self.copy_sign_bits(dst : Slice({{type}}), magnitude : Slice({{type}}), sign_source : Slice({{type}})) : Nil
      dst.size.times do |i|
        value = (magnitude[i].unsafe_as({{bits}}) & ~{{sign}}) | (sign_source[i].unsafe_as({{bits}}) & {{sign}})
        dst[i] = value.unsafe_as({{type}})
      end
    end

    def self.sqrt(dst : Slice({{type}}), src : Slice({{type}})) : Nil
      dst.size.times { |i| dst[i] = ::Math.sqrt(src[i]) }
    end
  {% end %}
end

module SIMD
  {% for type, lanes in {Float32 => 4, Float64 => 2} %}
    {% for name in [:abs_bits, :negate_bits, :sqrt] %}
      def self.{{name.id}}(dst : Slice({{type}}), src : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
        CPU.validate!(backend)
        raise ArgumentError.new("length mismatch") unless dst.size == src.size
        validate_numeric_alias!(dst, src)
        trace_resolve("SIMD.{{name.id}}", dst.size, backend, {{lanes}}, "sse2", "avx2", "scalar") if CPU.trace?
        selected = CPU.resolve(backend, dst.size, {{lanes}})
        {% if flag?(:x86_64) %}
          return X86::AVX2.{{name.id}}(dst, src) if selected.avx2?
          return X86::SSE2.{{name.id}}(dst, src) if selected.sse2?
        {% end %}
        Scalar.{{name.id}}(dst, src)
      end
    {% end %}

    def self.copy_sign_bits(dst : Slice({{type}}), magnitude : Slice({{type}}), sign_source : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      CPU.validate!(backend)
      validate_numeric!(dst, magnitude, sign_source)
      trace_resolve("SIMD.copy_sign_bits", dst.size, backend, {{lanes}}, "sse2", "avx2", "scalar") if CPU.trace?
      selected = CPU.resolve(backend, dst.size, {{lanes}})
      {% if flag?(:x86_64) %}
        return X86::AVX2.copy_sign_bits(dst, magnitude, sign_source) if selected.avx2?
        return X86::SSE2.copy_sign_bits(dst, magnitude, sign_source) if selected.sse2?
      {% end %}
      Scalar.copy_sign_bits(dst, magnitude, sign_source)
    end
  {% end %}
end
