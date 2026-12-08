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
    trace_resolve_ssse3("SIMD.lookup16_zero", dst.size, backend, 16, "scalar") if CPU.trace?
    selected = CPU.resolve(backend, dst.size, 16)
    {% if flag?(:x86_64) %}
      # PSHUFB is SSSE3, SSE41's tier (docs/PLAN.md D4).
      ssse3 = ssse3_rung?(selected, backend)
      if selected.avx2?
        return X86::AVX2.lookup16_zero(dst, table, indices)
      elsif ssse3
        return X86::SSSE3.lookup16_zero(dst, table, indices)
      end
    {% elsif flag?(:aarch64) %}
      return ARM::NEON.lookup16_zero(dst, table, indices) if selected.neon?
    {% end %}
    # SSE2 has no byte table lookup; explicit SSE2 runs the scalar table.
    Scalar.lookup16_zero(dst, table, indices)
  end
end
