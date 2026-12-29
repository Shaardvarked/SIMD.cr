# Per-lane integer clamp that validates all low/high bounds before
# writing. The output may alias any input exactly, not partially.
# Int32/UInt32 saturating add/sub: the scalar reference below widens to
# Int64; the public functions dispatch to the AVX2, SSE2 and NEON kernels.
module SIMD::Scalar
  def self.first_invalid_clamp_bound(low : Slice(T), high : Slice(T)) : Int32? forall T
    # Check the complete range before the first load. A second bounds
    # check per lane otherwise survives even after public validation.
    raise IndexError.new if high.size < low.size
    low.size.times do |i|
      lo = SIMD::Unaligned.load(low.to_unsafe + i, T)
      hi = SIMD::Unaligned.load(high.to_unsafe + i, T)
      return i if lo > hi
    end
    nil
  end

  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
    def self.clamp(dst : Slice({{type}}), values : Slice({{type}}), low : Slice({{type}}), high : Slice({{type}})) : Nil
      SIMD::Unaligned.transform(dst, values, low, high) do |x, lo, hi|
        # Bounds were validated before the transform. Apply both limits
        # on every lane so LLVM can vectorize the checked Scalar loop.
        lower = x < lo ? lo : x
        lower > hi ? hi : lower
      end
    end
  {% end %}

  {% for type in [Int32, UInt32] %}
    {% for name in [:add_saturating, :sub_saturating] %}
      def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        SIMD::Unaligned.transform(dst, a, b) do |x, y|
          {% if name == :add_saturating %}
            wide = x.to_i64 + y.to_i64
          {% else %}
            wide = x.to_i64 - y.to_i64
          {% end %}
          {% if type == Int32 %}
            wide.clamp(Int32::MIN.to_i64, Int32::MAX.to_i64).to_i32
          {% else %}
            wide.clamp(0_i64, UInt32::MAX.to_i64).to_u32
          {% end %}
        end
      end
    {% end %}
  {% end %}
end

module SIMD
  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
    def self.clamp(dst : Slice({{type}}), values : Slice({{type}}), low : Slice({{type}}), high : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      selected = CPU.resolve(backend, dst.size, 16 // sizeof({{type}}))
      raise ArgumentError.new("length mismatch") unless dst.size == values.size && dst.size == low.size && dst.size == high.size
      validate_numeric_alias!(dst, values)
      validate_numeric_alias!(dst, low)
      validate_numeric_alias!(dst, high)
      # The selected family's kernel checks the bounds first, then clamps.
      trace_resolved("SIMD.clamp", dst.size, backend, selected, {{type == UInt8 || type == Int16 ? "sse2" : "scalar"}}, "avx2", "neon") if CPU.trace?
      invalid = {% if flag?(:x86_64) %}
                  if selected.avx2?
                    X86::AVX2.first_invalid_clamp_bound(low, high)
                  {% if type == UInt8 || type == Int16 %}
                  elsif selected.sse2?
                    X86::SSE2.first_invalid_clamp_bound(low, high)
                  {% end %}
                  else
                    Scalar.first_invalid_clamp_bound(low, high)
                  end
                {% elsif flag?(:aarch64) %}
                  selected.neon? ? ARM::NEON.first_invalid_clamp_bound(low, high) : Scalar.first_invalid_clamp_bound(low, high)
                {% else %}
                  Scalar.first_invalid_clamp_bound(low, high)
                {% end %}
      raise ArgumentError.new("lower bound exceeds upper bound at element #{invalid}") unless invalid.nil?
      {% if flag?(:x86_64) %}
        return X86::AVX2.clamp(dst, values, low, high) if selected.avx2?
        {% if type == UInt8 || type == Int16 %}
          return X86::SSE2.clamp(dst, values, low, high) if selected.sse2?
        {% end %}
      {% elsif flag?(:aarch64) %}
        return ARM::NEON.clamp(dst, values, low, high) if selected.neon?
      {% end %}
      Scalar.clamp(dst, values, low, high)
    end
  {% end %}

  {% for type in [Int32, UInt32] %}
    {% for name in [:add_saturating, :sub_saturating] %}
      def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
        selected = CPU.resolve(backend, dst.size, 4)
        validate_numeric!(dst, a, b)
        trace_resolved("SIMD.{{name.id}}", dst.size, backend, selected) if CPU.trace?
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
