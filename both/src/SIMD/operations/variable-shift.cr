# Per-element UInt32 counts are separate overloads from uniform-count shifts.
module SIMD::Scalar
  def self.shift_left(dst : Slice(UInt32), input : Slice(UInt32), counts : Slice(UInt32)) : Nil
    SIMD::Unaligned.transform(dst, input, counts) { |value, count| count >= 32 ? 0_u32 : value << count }
  end

  def self.shift_right(dst : Slice(UInt32), input : Slice(UInt32), counts : Slice(UInt32)) : Nil
    SIMD::Unaligned.transform(dst, input, counts) { |value, count| count >= 32 ? 0_u32 : value >> count }
  end

  def self.shift_right_arithmetic(dst : Slice(Int32), input : Slice(Int32), counts : Slice(UInt32)) : Nil
    SIMD::Unaligned.transform(dst, input, counts) { |value, count| value >> (count >= 32 ? 31_u32 : count) }
  end
end

module SIMD
  {% for name, type in {shift_left: UInt32, shift_right: UInt32, shift_right_arithmetic: Int32} %}
    # Exact alias with either same-width source is valid, including a counts
    # buffer with a signed view. Partial overlaps are rejected before writes.
    def self.{{name.id}}(dst : Slice({{type}}), input : Slice({{type}}), counts : Slice(UInt32), *, backend : Backend = Backend::Auto) : Nil
      selected = CPU.resolve(backend, dst.size, 4)
      raise ArgumentError.new("length mismatch") unless dst.size == input.size && dst.size == counts.size
      validate_numeric_alias!(dst, input)
      if regions_overlap?(dst, counts) && dst.to_unsafe.address != counts.to_unsafe.address
        raise ArgumentError.new("partial overlap with counts is not supported")
      end
      trace_resolved("SIMD.{{name.id}}", dst.size, backend, selected, "scalar", "avx2", "scalar") if CPU.trace?
      {% if flag?(:x86_64) %}
        return X86::AVX2.{{name.id}}(dst, input, counts) if selected.avx2?
      {% end %}
      # SSE2 has no matching per-lane variable 32-bit shift instruction.
      Scalar.{{name.id}}(dst, input, counts)
    end
  {% end %}
end
