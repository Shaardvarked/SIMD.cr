# Typed, allocation-free SIMD arithmetic over contiguous slices. Numeric
# operations share one alias contract; the scalar implementation is the oracle.
module SIMD
  private def self.validate_numeric!(dst : Slice(T), a : Slice(T), b : Slice(T)) : Nil forall T
    raise ArgumentError.new("length mismatch") unless dst.size == a.size && a.size == b.size
    validate_writable!(dst)
    if (dst.to_unsafe != a.to_unsafe && regions_overlap?(dst, a)) ||
       (dst.to_unsafe != b.to_unsafe && regions_overlap?(dst, b))
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
  end

  private def self.validate_numeric_alias!(dst : Slice(T), src : Slice(T)) : Nil forall T
    validate_writable!(dst)
    return if dst.to_unsafe == src.to_unsafe
    raise ArgumentError.new("partial overlap with destination is not supported") if regions_overlap?(dst, src)
  end

  # The minimum count is specified in *elements*. On AArch64, `.neon?`
  # dispatches to `ARM::NEON`.

  # :nodoc:
  macro define_numeric_operation(name, type, lanes)
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      # Length and backend checks here, as before; the selection follows the trace.
      CPU.resolve(backend, dst.size, {{lanes}})
      validate_numeric!(dst, a, b)
      trace_resolve("SIMD.{{name.id}}", dst.size, backend, {{lanes}}) if CPU.trace?
      selected = CPU.resolve(backend, dst.size, {{lanes}})
      case selected
      when .sse2?
        {% if flag?(:x86_64) %}
          X86::SSE2.{{name.id}}(dst, a, b)
        {% else %}
          Scalar.{{name.id}}(dst, a, b)
        {% end %}
      when .avx2?
        {% if flag?(:x86_64) %}
          X86::AVX2.{{name.id}}(dst, a, b)
        {% else %}
          Scalar.{{name.id}}(dst, a, b)
        {% end %}
      when .neon?
        {% if flag?(:aarch64) %}
          ARM::NEON.{{name.id}}(dst, a, b)
        {% else %}
          Scalar.{{name.id}}(dst, a, b)
        {% end %}
      else
        Scalar.{{name.id}}(dst, a, b)
      end
    end
  end

  {% for type, lanes in {Int8 => 16, UInt8 => 16, Int16 => 8, UInt16 => 8, Int32 => 4, UInt32 => 4, Int64 => 2, UInt64 => 2} %}
    define_numeric_operation add, {{type}}, {{lanes}}
    define_numeric_operation sub, {{type}}, {{lanes}}
  {% end %}

  {% for type, lanes in {Int8 => 16, UInt8 => 16, Int16 => 8, UInt16 => 8} %}
    define_numeric_operation add_saturating, {{type}}, {{lanes}}
    define_numeric_operation sub_saturating, {{type}}, {{lanes}}
  {% end %}

  {% for type, lanes in {Int8 => 16, UInt8 => 16, Int16 => 8, UInt16 => 8, Int32 => 4, UInt32 => 4, Int64 => 2, UInt64 => 2} %}
    define_numeric_operation bit_and, {{type}}, {{lanes}}
    define_numeric_operation bit_or, {{type}}, {{lanes}}
    define_numeric_operation bit_xor, {{type}}, {{lanes}}
  {% end %}

  # P03: min/max and full-lane masks. UInt8/Int16 use direct SSE2 min/max;
  # Int8/UInt16 synthesize them at SSE2 and use direct AVX2 operations.
  # A true predicate lane is all bits one, not the numeric value 1.
  {% for type, lanes in {Int8 => 16, UInt8 => 16, Int16 => 8, UInt16 => 8} %}
    define_numeric_operation min, {{type}}, {{lanes}}
    define_numeric_operation max, {{type}}, {{lanes}}
    define_numeric_operation equal_mask, {{type}}, {{lanes}}
  {% end %}
  define_numeric_operation greater_mask, Int8, 16
  define_numeric_operation greater_mask, Int16, 8
  define_numeric_operation greater_mask, UInt16, 8

  # P04-D: SSSE3/SSE4.1 are optional 128-bit x86 features, independent of
  # AVX2 eligibility. They belong to SSE41's tier (docs/PLAN.md D4), so in the
  # SSE2 family Auto and explicit SSE41 run them where the CPU has them, and
  # explicit SSE2 runs the SSE2-only reference path.
  def self.abs_wrapping(dst : Slice(Int16), src : Slice(Int16), *, backend : Backend = Backend::Auto) : Nil
    CPU.validate!(backend)
    raise ArgumentError.new("length mismatch") unless dst.size == src.size
    validate_numeric_alias!(dst, src)
    trace_resolve_ssse3("SIMD.abs_wrapping", dst.size, backend, 8, "sse2") if CPU.trace?
    selected = CPU.resolve(backend, dst.size, 8)
    {% if flag?(:x86_64) %}
      # PABSW is SSSE3.
      ssse3 = ssse3_rung?(selected, backend)
    {% end %}
    case selected
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.abs_wrapping(dst, src)
      {% else %}
        Scalar.abs_wrapping(dst, src)
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        if ssse3
          X86::SSSE3.abs_wrapping(dst, src)
        else
          X86::SSE2.abs_wrapping(dst, src)
        end
      {% else %}
        Scalar.abs_wrapping(dst, src)
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEON.abs_wrapping(dst, src)
      {% else %}
        Scalar.abs_wrapping(dst, src)
      {% end %}
    else
      Scalar.abs_wrapping(dst, src)
    end
  end

  # :nodoc:
  macro extended_minmax_public(type)
    {% for name in [:min, :max] %}
      def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
        CPU.validate!(backend)
        validate_numeric!(dst, a, b)
        trace_resolve_sse41("SIMD.{{name.id}}", dst.size, backend, 4, "neon") if CPU.trace?
        selected = CPU.resolve(backend, dst.size, 4)
        {% if flag?(:x86_64) %}
          # PMINSD, PMAXSD, PMINUD and PMAXUD are SSE4.1, SSE41's tier (docs/PLAN.md D4).
          sse41 = sse41_rung?(selected, backend)
        {% end %}
        case selected
        when .avx2?
          {% if flag?(:x86_64) %}
            X86::AVX2.{{name.id}}(dst, a, b)
          {% else %}
            Scalar.{{name.id}}(dst, a, b)
          {% end %}
        when .sse2?
          {% if flag?(:x86_64) %}
            if sse41
              X86::SSE41.{{name.id}}(dst, a, b)
            else
              X86::SSE2.{{name.id}}(dst, a, b)
            end
          {% else %}
            Scalar.{{name.id}}(dst, a, b)
          {% end %}
        when .neon?
          {% if flag?(:aarch64) %}
            ARM::NEON.{{name.id}}(dst, a, b)
          {% else %}
            Scalar.{{name.id}}(dst, a, b)
          {% end %}
        else
          Scalar.{{name.id}}(dst, a, b)
        end
      end
    {% end %}
  end

  extended_minmax_public Int32
  extended_minmax_public UInt32

  # SSE2 has packed 16-bit multiplication; AVX2 supports the same opcode.
  define_numeric_operation mul, Int16, 8
  define_numeric_operation mul, UInt16, 8

  define_numeric_operation sub, Float32, 4
  define_numeric_operation div, Float32, 4
  define_numeric_operation add, Float64, 2
  define_numeric_operation sub, Float64, 2
  define_numeric_operation mul, Float64, 2
  define_numeric_operation div, Float64, 2
end
