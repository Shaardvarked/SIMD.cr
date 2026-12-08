# P08: IEEE-defined number-preferential floating extrema.
# One NaN returns the numeric operand. Two NaNs return the LEFT operand's
# exact bits (including its payload); quiet/signaling state is not normalized.
# Equal numeric values retain left bits, except signed-zero ties: minimum
# returns -0 if either input is -0; maximum returns +0 if either is +0.
module SIMD::Scalar
  {% for entry in [{Float32, UInt32}, {Float64, UInt64}] %}
    {% type = entry[0] %}
    {% bits = entry[1] %}
    {% for name in [:min_num, :max_num] %}
      def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        dst.size.times do |i|
          x, y = a[i], b[i]
          dst[i] = if y.nan?
                     x
                   elsif x.nan?
                     y
                   elsif x == y
                     {% if name == :min_num %}
                       (x.unsafe_as({{bits}}) | y.unsafe_as({{bits}})).unsafe_as({{type}})
                     {% else %}
                       (x.unsafe_as({{bits}}) & y.unsafe_as({{bits}})).unsafe_as({{type}})
                     {% end %}
                   {% if name == :min_num %}
                   elsif x < y
                   {% else %}
                   elsif x > y
                   {% end %}
                     x
                   else
                     y
                   end
        end
      end
    {% end %}
  {% end %}
end

module SIMD
  {% for type, lanes in {Float32 => 4, Float64 => 2} %}
    {% for name in [:min_num, :max_num] %}
      def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
        CPU.validate!(backend)
        validate_numeric!(dst, a, b)
        trace_resolve("SIMD.{{name.id}}", dst.size, backend, {{lanes}}) if CPU.trace?
        selected = CPU.resolve(backend, dst.size, {{lanes}})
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
end
