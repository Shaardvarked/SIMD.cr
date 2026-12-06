module SIMD::Scalar
  # One fixed table, not a group-relative hardware shuffle. Invalid indexes zero.
  def self.lookup16_zero(dst : Bytes, table : Bytes, indices : Bytes) : Nil
    indices.size.times do |i|
      index = indices[i]
      dst[i] = index < 16 ? table[index] : 0_u8
    end
  end
end

module SIMD
  # Maps indexes 0..15 through one 16-byte table; all other indexes produce zero.
  # Exact dst/indices alias is allowed. All dst/table overlap and partial
  # dst/indices overlap are rejected before mutation. Read-only inputs may alias.
  def self.lookup16_zero(dst : Bytes, table : Bytes, indices : Bytes, *, backend : Backend = Backend::Auto) : Nil
    CPU.validate!(backend)
    raise ArgumentError.new("lookup table must contain exactly 16 bytes") unless table.size == 16
    raise ArgumentError.new("length mismatch") unless dst.size == indices.size
    raise ArgumentError.new("lookup destination overlaps table") if regions_overlap?(dst, table)
    validate_numeric_alias!(dst, indices)
    selected = CPU.resolve(backend, dst.size, 16)
    {% if flag?(:x86_64) %}
      if selected.avx2?
        return X86::AVX2.lookup16_zero(dst, table, indices)
      elsif selected.sse2? && backend.auto? && CPU.ssse3?
        return X86::SSSE3.lookup16_zero(dst, table, indices)
      end
    {% elsif flag?(:aarch64) %}
      return ARM::NEON.lookup16_zero(dst, table, indices) if selected.neon?
    {% end %}
    # SSE2 has no byte table lookup; the explicit SSE2 lane stays ISA-pure.
    Scalar.lookup16_zero(dst, table, indices)
  end
end
