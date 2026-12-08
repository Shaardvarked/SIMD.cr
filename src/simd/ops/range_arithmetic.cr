# P08 per-lane integer clamp with a pre-write validation of ALL low/high
# bounds. The output may alias any input exactly (never partially).
# Int32/UInt32 saturating arithmetic uses a widened scalar intermediate;
# these overloads are portable first, without an unproven x86 shortcut.
module SIMD::Scalar
  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
    def self.clamp(dst : Slice({{type}}), values : Slice({{type}}), low : Slice({{type}}), high : Slice({{type}})) : Nil
      dst.size.times do |i|
        x, lo, hi = values[i], low[i], high[i]
        dst[i] = x < lo ? lo : x > hi ? hi : x
      end
    end
  {% end %}

  {% for type in [Int32, UInt32] %}
    {% for name in [:add_saturating, :sub_saturating] %}
      def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        dst.size.times do |i|
          {% if name == :add_saturating %}
            wide = a[i].to_i64 + b[i].to_i64
          {% else %}
            wide = a[i].to_i64 - b[i].to_i64
          {% end %}
          {% if type == Int32 %}
            dst[i] = wide.clamp(Int32::MIN.to_i64, Int32::MAX.to_i64).to_i32
          {% else %}
            dst[i] = wide.clamp(0_i64, UInt32::MAX.to_i64).to_u32
          {% end %}
        end
      end
    {% end %}
  {% end %}
end

module SIMD
  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
    def self.clamp(dst : Slice({{type}}), values : Slice({{type}}), low : Slice({{type}}), high : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      CPU.validate!(backend)
      raise ArgumentError.new("length mismatch") unless dst.size == values.size && dst.size == low.size && dst.size == high.size
      validate_numeric_alias!(dst, values)
      validate_numeric_alias!(dst, low)
      validate_numeric_alias!(dst, high)
      # The selected family's kernel checks the bounds first, then clamps.
      trace_resolve("SIMD.clamp", dst.size, backend, 16 // sizeof({{type}}), {{type == UInt8 || type == Int16 ? "sse2" : "scalar"}}, "avx2", "neon") if CPU.trace?
      selected = CPU.resolve(backend, dst.size, 16 // sizeof({{type}}))
      {% if flag?(:x86_64) %}
        if selected.avx2?
          invalid = X86::AVX2.first_invalid_clamp_bound(low, high)
          raise ArgumentError.new("lower bound exceeds upper bound at element #{invalid}") unless invalid.nil?
        {% if type == UInt8 || type == Int16 %}
        elsif selected.sse2?
          invalid = X86::SSE2.first_invalid_clamp_bound(low, high)
          raise ArgumentError.new("lower bound exceeds upper bound at element #{invalid}") unless invalid.nil?
        {% end %}
        else
          l, h = low.to_unsafe, high.to_unsafe
          i = 0
          while i < dst.size
            raise ArgumentError.new("lower bound exceeds upper bound at element #{i}") if l[i] > h[i]
            i += 1
          end
        end
      {% elsif flag?(:aarch64) %}
        if selected.neon?
          invalid = ARM::NEON.first_invalid_clamp_bound(low, high)
          raise ArgumentError.new("lower bound exceeds upper bound at element #{invalid}") unless invalid.nil?
        else
          dst.size.times do |i|
            raise ArgumentError.new("lower bound exceeds upper bound at element #{i}") if low[i] > high[i]
          end
        end
      {% else %}
        dst.size.times do |i|
          raise ArgumentError.new("lower bound exceeds upper bound at element #{i}") if low[i] > high[i]
        end
      {% end %}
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
        CPU.validate!(backend)
        validate_numeric!(dst, a, b)
        trace_resolve("SIMD.{{name.id}}", dst.size, backend, 4) if CPU.trace?
        selected = CPU.resolve(backend, dst.size, 4)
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
