# Per-element UInt32 counts are separate overloads from uniform-count shifts.
module SIMD::Scalar
  def self.shift_left(dst : Slice(UInt32), input : Slice(UInt32), counts : Slice(UInt32)) : Nil
    dst.size.times { |i| dst[i] = counts[i] >= 32 ? 0_u32 : input[i] << counts[i] }
  end

  def self.shift_right(dst : Slice(UInt32), input : Slice(UInt32), counts : Slice(UInt32)) : Nil
    dst.size.times { |i| dst[i] = counts[i] >= 32 ? 0_u32 : input[i] >> counts[i] }
  end

  def self.shift_right_arithmetic(dst : Slice(Int32), input : Slice(Int32), counts : Slice(UInt32)) : Nil
    dst.size.times { |i| dst[i] = input[i] >> (counts[i] >= 32 ? 31_u32 : counts[i]) }
  end
end

module SIMD
  {% for name, type in {shift_left: UInt32, shift_right: UInt32, shift_right_arithmetic: Int32} %}
    # Exact alias with either same-width source is valid, including a counts
    # buffer with a signed view. Partial overlaps are rejected before writes.
    def self.{{name.id}}(dst : Slice({{type}}), input : Slice({{type}}), counts : Slice(UInt32), *, backend : Backend = Backend::Auto) : Nil
      CPU.validate!(backend)
      raise ArgumentError.new("length mismatch") unless dst.size == input.size && dst.size == counts.size
      validate_numeric_alias!(dst, input)
      if regions_overlap?(dst, counts) && dst.to_unsafe.address != counts.to_unsafe.address
        raise ArgumentError.new("partial overlap with counts is not supported")
      end
      trace_resolve("SIMD.{{name.id}}", dst.size, backend, 4, "scalar", "avx2", "scalar") if CPU.trace?
      selected = CPU.resolve(backend, dst.size, 4)
      {% if flag?(:x86_64) %}
        return X86::AVX2.{{name.id}}(dst, input, counts) if selected.avx2?
      {% end %}
      # SSE2 has no matching per-lane variable 32-bit shift instruction.
      Scalar.{{name.id}}(dst, input, counts)
    end
  {% end %}
end
