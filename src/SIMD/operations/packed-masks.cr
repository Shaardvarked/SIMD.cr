# Packed Boolean masks. The storage is caller-owned Bytes, not an
# architecture-specific SIMD vector value or an opaque register ABI.
module SIMD::Scalar
  def self.range_mask_packed(dst : Bytes, input : Bytes, low : UInt8, high : UInt8) : Int32?
    first = nil.as(Int32?)
    byte = 0_u8
    input.size.times do |i|
      if input[i] >= low && input[i] <= high
        byte |= (1_u8 << (i & 7))
        first ||= i
      end
      if (i & 7) == 7
        dst[i >> 3] = byte
        byte = 0_u8
      end
    end
    dst[input.size >> 3] = byte if (input.size & 7) != 0
    first
  end

  def self.pack_mask(dst : Bytes, lanes : Bytes) : Nil
    packed = 0_u8
    lanes.size.times do |i|
      packed |= 1_u8 << (i & 7) if lanes[i] == 0xff_u8
      if (i & 7) == 7
        dst[i >> 3] = packed
        packed = 0_u8
      end
    end
    dst[lanes.size >> 3] = packed if (lanes.size & 7) != 0
  end

  def self.unpack_mask(dst : Bytes, packed : Bytes) : Nil
    dst.size.times do |i|
      dst[i] = (packed[i >> 3] & (1_u8 << (i & 7))) == 0 ? 0_u8 : 0xff_u8
    end
  end

  def self.select_mask_packed(dst : Bytes, packed : Bytes, yes : Bytes, no : Bytes) : Nil
    dst.size.times do |i|
      dst[i] = (packed[i >> 3] & (1_u8 << (i & 7))) == 0 ? no[i] : yes[i]
    end
  end

  def self.pack_mask_u16(dst : Bytes, lanes : Slice(UInt16)) : Nil
    bits = 0_u8
    lanes.size.times do |i|
      bits |= 1_u8 << (i & 7) if SIMD::Unaligned.load(lanes.to_unsafe + i, UInt16) == 0xffff_u16
      if (i & 7) == 7
        dst[i >> 3] = bits
        bits = 0_u8
      end
    end
    dst[lanes.size >> 3] = bits if (lanes.size & 7) != 0
  end

  def self.unpack_mask_u16(dst : Slice(UInt16), packed : Bytes) : Nil
    return if dst.size <= 0
    raise IndexError.new if packed.size <= ((dst.size - 1) >> 3)
    raise "Can't write to read-only Slice" if dst.read_only?
    dst.size.times do |i|
      value = (packed[i >> 3] & (1_u8 << (i & 7))) == 0 ? 0_u16 : 0xffff_u16
      SIMD::Unaligned.store(dst.to_unsafe + i, UInt16, value)
    end
  end

  def self.select_mask_packed_u16(dst : Slice(UInt16), packed : Bytes, yes : Slice(UInt16), no : Slice(UInt16)) : Nil
    return if dst.size <= 0
    raise IndexError.new if packed.size <= ((dst.size - 1) >> 3)
    raise IndexError.new if dst.size > yes.size || dst.size > no.size
    raise "Can't write to read-only Slice" if dst.read_only?
    dst.size.times do |i|
      source = (packed[i >> 3] & (1_u8 << (i & 7))) == 0 ? no : yes
      value = SIMD::Unaligned.load(source.to_unsafe + i, UInt16)
      SIMD::Unaligned.store(dst.to_unsafe + i, UInt16, value)
    end
  end
end

module SIMD
  private def self.validate_packed_destination!(dst : Bytes, sources : Tuple) : Nil
    validate_writable!(dst)
    sources.each do |src|
      if regions_overlap?(dst, src) && dst.to_unsafe != src.to_unsafe
        raise ArgumentError.new("partial overlap with destination is not supported")
      end
    end
  end

  # Create a packed, canonical Boolean mask for an inclusive unsigned byte
  # range, returning its first set index. No intermediate full-lane mask.
  # Even exact dst/input overlap is rejected: the two shapes differ.
  def self.range_mask_packed(dst : Bytes, input : Bytes, low : UInt8, high : UInt8, *, backend : Backend = Backend::Auto) : Int32?
    CPU.validate!(backend)
    raise ArgumentError.new("invalid byte range") if low > high
    raise ArgumentError.new("packed mask length mismatch") unless dst.size == packed_byte_count(input.size)
    validate_writable!(dst)
    raise ArgumentError.new("packed mask must not overlap input") if regions_overlap?(dst, input)
    trace_resolve("SIMD.range_mask_packed", input.size, backend, 16) if CPU.trace?
    selected = CPU.resolve(backend, input.size, 16)
    {% if flag?(:x86_64) %}
      return X86::AVX2.range_mask_packed(dst, input, low, high) if selected.avx2?
      return X86::SSE2.range_mask_packed(dst, input, low, high) if selected.sse2?
    {% elsif flag?(:aarch64) %}
      return ARM::NEON.range_mask_packed(dst, input, low, high) if selected.neon?
    {% end %}
    Scalar.range_mask_packed(dst, input, low, high)
  end

  # Convert canonical byte-lane masks (0x00 or 0xff) into packed bits. The
  # complete lane input is checked before a single destination write.
  def self.pack_mask(dst : Bytes, lanes : Bytes, *, backend : Backend = Backend::Auto) : Nil
    CPU.validate!(backend)
    raise ArgumentError.new("packed mask length mismatch") unless dst.size == packed_byte_count(lanes.size)
    validate_writable!(dst)
    raise ArgumentError.new("packed mask must not overlap lanes") if regions_overlap?(dst, lanes)
    # The selected family's kernel checks the lanes first, then packs them.
    trace_resolve("SIMD.pack_mask", lanes.size, backend, 16) if CPU.trace?
    selected = CPU.resolve(backend, lanes.size, 16)
    {% if flag?(:x86_64) %}
      if selected.avx2?
        X86::AVX2.validate_mask_lanes!(lanes)
        return X86::AVX2.pack_mask(dst, lanes)
      elsif selected.sse2?
        X86::SSE2.validate_mask_lanes!(lanes)
        return X86::SSE2.pack_mask(dst, lanes)
      end
    {% elsif flag?(:aarch64) %}
      if selected.neon?
        ARM::NEON.validate_mask_lanes!(lanes)
        return ARM::NEON.pack_mask(dst, lanes)
      end
    {% end %}
    lanes.each { |value| raise ArgumentError.new("noncanonical lane mask") unless value == 0_u8 || value == 0xff_u8 }
    Scalar.pack_mask(dst, lanes)
  end

  # Expand canonical packed bits to all-ones/all-zeros UInt8 lane masks.
  def self.unpack_mask(dst : Bytes, packed : Bytes, *, backend : Backend = Backend::Auto) : Nil
    CPU.validate!(backend)
    validate_packed_mask!(packed, dst.size)
    validate_writable!(dst)
    raise ArgumentError.new("packed mask must not overlap lanes") if regions_overlap?(dst, packed)
    trace_resolve("SIMD.unpack_mask", dst.size, backend, 16) if CPU.trace?
    selected = CPU.resolve(backend, dst.size, 16)
    {% if flag?(:x86_64) %}
      return X86::AVX2.unpack_mask(dst, packed) if selected.avx2?
      return X86::SSE2.unpack_mask(dst, packed) if selected.sse2?
    {% elsif flag?(:aarch64) %}
      return ARM::NEON.unpack_mask(dst, packed) if selected.neon?
    {% end %}
    Scalar.unpack_mask(dst, packed)
  end

  {% for name, bit_method in {mask_and_packed: :bit_and, mask_or_packed: :bit_or, mask_xor_packed: :bit_xor, mask_andnot_packed: :bit_andnot} %}
    # Boolean mask algebra, with caller-owned output and canonical tail bits.
    # Exact destination aliases with either input are supported.
    def self.{{name.id}}(dst : Bytes, a : Bytes, b : Bytes, length : Int32, *, backend : Backend = Backend::Auto) : Nil
      CPU.validate!(backend)
      validate_packed_mask!(a, length)
      validate_packed_mask!(b, length)
      raise ArgumentError.new("packed mask length mismatch") unless dst.size == packed_byte_count(length)
      validate_packed_destination!(dst, {a, b})
      {{bit_method.id}}(dst, a, b, backend: backend)
    end
  {% end %}

  def self.mask_not_packed(dst : Bytes, src : Bytes, length : Int32, *, backend : Backend = Backend::Auto) : Nil
    CPU.validate!(backend)
    validate_packed_mask!(src, length)
    raise ArgumentError.new("packed mask length mismatch") unless dst.size == packed_byte_count(length)
    validate_packed_destination!(dst, {src})
    bit_not(dst, src, backend: backend)
    remainder = length & 7
    dst[dst.size - 1] &= 0xff_u8 >> (8 - remainder) if remainder != 0
  end

  # Select whole bytes using a *packed* Boolean mask, not arbitrary per-bit
  # select_bits semantics. Inputs may exactly alias dst; packed bits may not.
  # Native packed-to-lane selection operates on whole 16/32-byte vectors.
  # The fused `select_byte_range` producer remains useful when the packed mask need not persist.
  def self.select_mask_packed(dst : Bytes, packed : Bytes, yes : Bytes, no : Bytes, *, backend : Backend = Backend::Auto) : Nil
    CPU.validate!(backend)
    raise ArgumentError.new("length mismatch") unless dst.size == yes.size && dst.size == no.size
    validate_packed_mask!(packed, dst.size)
    validate_writable!(dst)
    raise ArgumentError.new("packed mask must not overlap destination") if regions_overlap?(dst, packed)
    {yes, no}.each do |src|
      if regions_overlap?(dst, src) && dst.to_unsafe != src.to_unsafe
        raise ArgumentError.new("partial overlap with destination is not supported")
      end
    end
    trace_resolve("SIMD.select_mask_packed", dst.size, backend, 16) if CPU.trace?
    selected = CPU.resolve(backend, dst.size, 16)
    {% if flag?(:x86_64) %}
      return X86::AVX2.select_mask_packed(dst, packed, yes, no) if selected.avx2?
      return X86::SSE2.select_mask_packed(dst, packed, yes, no) if selected.sse2?
    {% elsif flag?(:aarch64) %}
      return ARM::NEON.select_mask_packed(dst, packed, yes, no) if selected.neon?
    {% end %}
    Scalar.select_mask_packed(dst, packed, yes, no)
  end

  # Logical UInt16 mask lanes are 0x0000 or 0xffff; packed output is one
  # LSB-first bit per *element*, not one bit per byte of the input slice.
  def self.pack_mask_u16(dst : Bytes, lanes : Slice(UInt16), *, backend : Backend = Backend::Auto) : Nil
    CPU.validate!(backend)
    raise ArgumentError.new("packed mask length mismatch") unless dst.size == packed_byte_count(lanes.size)
    validate_writable!(dst)
    raise ArgumentError.new("packed mask must not overlap lanes") if regions_overlap?(dst, lanes)
    # The selected family's kernel checks the lanes first, then packs them.
    trace_resolve("SIMD.pack_mask_u16", lanes.size, backend, 8) if CPU.trace?
    selected = CPU.resolve(backend, lanes.size, 8)
    {% if flag?(:x86_64) %}
      if selected.avx2?
        X86::AVX2.validate_mask_lanes!(lanes)
        return X86::AVX2.pack_mask_u16(dst, lanes)
      elsif selected.sse2?
        X86::SSE2.validate_mask_lanes!(lanes)
        return X86::SSE2.pack_mask_u16(dst, lanes)
      end
    {% elsif flag?(:aarch64) %}
      if selected.neon?
        ARM::NEON.validate_mask_lanes!(lanes)
        return ARM::NEON.pack_mask_u16(dst, lanes)
      end
    {% end %}
    lanes.size.times do |i|
      value = SIMD::Unaligned.load(lanes.to_unsafe + i, UInt16)
      raise ArgumentError.new("noncanonical lane mask") unless value == 0_u16 || value == 0xffff_u16
    end
    Scalar.pack_mask_u16(dst, lanes)
  end

  # Checked reference consumers. Native UInt16 selection is deliberately not
  # advertised; the packed format is independent of the consumer backend.
  def self.unpack_mask_u16(dst : Slice(UInt16), packed : Bytes, *, backend : Backend = Backend::Auto) : Nil
    CPU.validate!(backend)
    validate_packed_mask!(packed, dst.size)
    validate_writable!(dst)
    raise ArgumentError.new("packed mask must not overlap lanes") if regions_overlap?(dst, packed)
    CPU.resolve(backend, dst.size, 8)
    Scalar.unpack_mask_u16(dst, packed)
  end

  def self.select_mask_packed_u16(dst : Slice(UInt16), packed : Bytes, yes : Slice(UInt16), no : Slice(UInt16), *, backend : Backend = Backend::Auto) : Nil
    CPU.validate!(backend)
    raise ArgumentError.new("length mismatch") unless dst.size == yes.size && dst.size == no.size
    validate_packed_mask!(packed, dst.size)
    validate_writable!(dst)
    raise ArgumentError.new("packed mask must not overlap destination") if regions_overlap?(dst, packed)
    {yes, no}.each do |src|
      if regions_overlap?(dst, src) && dst.to_unsafe != src.to_unsafe
        raise ArgumentError.new("partial overlap with destination is not supported")
      end
    end
    CPU.resolve(backend, dst.size, 8)
    Scalar.select_mask_packed_u16(dst, packed, yes, no)
  end
end
