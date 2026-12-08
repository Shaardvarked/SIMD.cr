# R04 option C: one-pass range classification, first-match search, and
# byte-wise selection, with caller-owned output and no materialized masks.
module SIMD::Scalar
  def self.select_byte_range(dst : Bytes, input : Bytes, low : UInt8, high : UInt8, yes : Bytes, no : Bytes) : Int32?
    first = nil.as(Int32?)
    input.size.times do |i|
      match = input[i] >= low && input[i] <= high
      first ||= i if match
      dst[i] = match ? yes[i] : no[i]
    end
    first
  end
end

module SIMD
  # Select one of two byte inputs per position according to whether input[i]
  # lies in the inclusive unsigned [low, high] range. Return the position of
  # the first matching element, or nil. No mask or intermediate output is
  # allocated. All five slices have equal length; dst may exactly alias any
  # input slice but may not partially overlap any input slice. Input slices
  # may overlap one another. All preconditions are checked before the first
  # write, including the writable destination and feature-gate check.
  def self.select_byte_range(dst : Bytes, input : Bytes, low : UInt8, high : UInt8, yes : Bytes, no : Bytes, *, backend : Backend = Backend::Auto) : Int32?
    CPU.validate!(backend)
    raise ArgumentError.new("invalid byte range") if low > high
    unless dst.size == input.size && dst.size == yes.size && dst.size == no.size
      raise ArgumentError.new("length mismatch")
    end
    validate_writable!(dst)
    {input, yes, no}.each do |src|
      if regions_overlap?(dst, src) && dst.to_unsafe != src.to_unsafe
        raise ArgumentError.new("partial overlap with destination is not supported")
      end
    end
    trace_resolve("SIMD.select_byte_range", dst.size, backend, 16, "sse2", "avx2", "scalar") if CPU.trace?
    selected = CPU.resolve(backend, dst.size, 16)
    {% if flag?(:x86_64) %}
      return X86::AVX2.select_byte_range(dst, input, low, high, yes, no) if selected.avx2?
      return X86::SSE2.select_byte_range(dst, input, low, high, yes, no) if selected.sse2?
    {% end %}
    Scalar.select_byte_range(dst, input, low, high, yes, no)
  end
end
