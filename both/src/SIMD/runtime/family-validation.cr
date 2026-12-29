# Runtime buffer validation helpers for checked SIMD kernel families.
module SIMD::Kernel::Compiler
  private def self.check_non_negative!(slice : Slice) : Int32
    size = slice.size
    raise ArgumentError.new("SIMD family: negative slice length") if size < 0
    size
  end

  # Checks the plain-length validators below use: a destination holds
  # `length` elements and is writable; every source holds `length` elements.
  private def self.check_destination!(dst : Slice, length : Int) : Nil
    raise ArgumentError.new("SIMD family: destination length mismatch") unless dst.size == length
    raise ArgumentError.new("SIMD family: destination is read-only") if dst.read_only?
  end

  private def self.check_source_lengths!(sources : Tuple, length : Int) : Nil
    sources.each do |src|
      raise ArgumentError.new("SIMD family: source length mismatch") unless src.size == length
    end
  end

  # Whether the byte ranges [a, a + a_bytes) and [b, b + b_bytes) share a
  # byte; both start addresses come from to_unsafe.address.
  private def self.overlap?(a : Slice, b : Slice) : Bool
    SIMD::Validation.regions_overlap?(a, b)
  end

  # The same view of the same memory: one start address and one size.
  private def self.same_view?(a : Slice, b : Slice) : Bool
    a.to_unsafe.address == b.to_unsafe.address && SIMD::Validation.bytesize_u64(a) == SIMD::Validation.bytesize_u64(b)
  end

  # Graphs with several destinations or interleaved sources: no two
  # destinations of one graph may share a byte.
  private def self.check_destinations_disjoint!(dests : Tuple) : Nil
    dests.each_with_index do |a, i|
      dests.each_with_index do |b, j|
        next unless j > i
        raise ArgumentError.new("SIMD family: destinations overlap") if overlap?(a, b)
      end
    end
  end

  # A direct-family wrapper passes the destination and all declared readers.
  # Readers may overlap each other freely. Each reader that overlaps the
  # destination must start at the destination's address.

  # :nodoc:
  def self.validate_family_buffers!(dst : Slice(T), input : Slice(T)) : Nil forall T
    length = check_non_negative!(input)
    check_destination!(dst, length)
    return if length == 0
    if input.to_unsafe.address != dst.to_unsafe.address && overlap?(dst, input)
      raise ArgumentError.new("SIMD family: partial overlap with destination")
    end
  end

  # :nodoc:
  def self.validate_family_buffers!(dst : Slice(T), input : Slice(T), *readers : Slice(T)) : Nil forall T
    length = check_non_negative!(input)
    check_destination!(dst, length)
    check_source_lengths!(readers, length)
    return if length == 0
    {input, *readers}.each do |src|
      if src.to_unsafe.address != dst.to_unsafe.address && overlap?(dst, src)
        raise ArgumentError.new("SIMD family: partial overlap with destination")
      end
    end
  end

  # Reduction-only families are reader-only: every source must have the
  # logical iteration length, but overlapping input views are harmless.

  # :nodoc:
  def self.validate_reduction_sources!(input : Slice(T)) : Nil forall T
    check_non_negative!(input)
  end

  # :nodoc:
  def self.validate_reduction_sources!(input : Slice(T), *readers : Slice(T)) : Nil forall T
    check_source_lengths!(readers, check_non_negative!(input))
  end

  # One destination of a graph whose slices hold different storage types:
  # a mixed float graph, a 16- or 32-bit integer graph with a narrower
  # slice, or a UInt8 graph with a Slice(Int8). Lengths must match; a destination may alias a source exactly only when both have
  # the same element size, and may not overlap one of another size at all.

  # :nodoc:
  def self.validate_mixed_family_buffers!(dst : Slice, input : Slice, *readers) : Nil
    length = check_non_negative!(input)
    check_destination!(dst, length)
    check_source_lengths!(readers, length)
    return if length == 0
    {input, *readers}.each do |src|
      next if same_view?(dst, src)
      if overlap?(dst, src)
        if SIMD::Validation.bytesize_u64(src) == SIMD::Validation.bytesize_u64(dst)
          raise ArgumentError.new("SIMD family: partial overlap with destination")
        else
          raise ArgumentError.new("SIMD family: destination overlaps a source of another element size")
        end
      end
    end
  end

  # A graph with several destinations. Each is checked against the
  # sources as a mixed-width destination (exact alias only at the same
  # element size), and no two destinations may overlap at all.

  # :nodoc:
  def self.validate_multi_family_buffers!(dests : Tuple, input : Slice, *readers) : Nil
    length = check_non_negative!(input)
    dests.each { |dest| validate_mixed_family_buffers!(dest, input, *readers) }
    return if length == 0
    check_destinations_disjoint!(dests)
  end

  # A graph with interleaved sources (read with load_lane). `lanes`
  # gives each source's lane count, 1 for a plain source; the input's lane
  # count sets n = input.size // lanes. Every source holds lanes * n
  # elements and every destination n. A destination may alias a plain
  # source of its element size exactly, may not overlap an interleaved
  # source at all, and no two destinations may overlap.

  # :nodoc:
  def self.validate_lanes_family_buffers!(dests : Tuple, sources : Tuple, lanes : Tuple) : Nil
    validate_lanes_family_buffers!(dests, sources, lanes, dests.map { 1 })
  end

  # `dest_lanes` gives each destination's lane count, 1 for a plain
  # destination; an interleaved one (written with store_lanes) holds
  # lanes * n elements. It may alias an interleaved source exactly if both
  # have the same lane count and byte length. This permits in-place pixel
  # transforms because each block is read in full before it is written.
  # All other overlaps with an interleaved destination are rejected.

  # :nodoc:
  def self.validate_lanes_family_buffers!(dests : Tuple, sources : Tuple, lanes : Tuple, dest_lanes : Tuple) : Nil
    input = sources[0]
    input_size = check_non_negative!(input)
    raise ArgumentError.new("SIMD family: interleaved input length is not a multiple of its lane count") unless input_size % lanes[0] == 0
    length = input_size // lanes[0]
    sources.each_with_index do |src, i|
      raise ArgumentError.new("SIMD family: source length mismatch") unless src.size == lanes[i].to_i64 * length.to_i64
    end
    dests.each_with_index { |dst, d| check_destination!(dst, dest_lanes[d].to_i64 * length.to_i64) }
    return if length == 0
    dests.each_with_index do |dst, d|
      sources.each_with_index do |src, i|
        next if lanes[i] == dest_lanes[d] && same_view?(dst, src)
        if overlap?(dst, src)
          if dest_lanes[d] > 1
            raise ArgumentError.new("SIMD family: interleaved destination overlaps a source")
          elsif lanes[i] > 1
            raise ArgumentError.new("SIMD family: destination overlaps an interleaved source")
          elsif SIMD::Validation.bytesize_u64(src) == SIMD::Validation.bytesize_u64(dst)
            raise ArgumentError.new("SIMD family: partial overlap with destination")
          else
            raise ArgumentError.new("SIMD family: destination overlaps a source of another element size")
          end
        end
      end
    end
    check_destinations_disjoint!(dests)
  end

  # :nodoc:
  def self.validate_mixed_reduction_sources!(input : Slice, *readers) : Nil
    check_source_lengths!(readers, check_non_negative!(input))
  end

  # Packed destination is a byte bitset even when the input is UInt16.
  # Packed outputs never alias any source; unlike elementwise stores, even
  # exact source/destination addresses are unsafe for variable-width output.

  # :nodoc:
  def self.validate_packed_family_buffers!(dst : Bytes, input : Slice(T)) : Nil forall T
    input_size = check_non_negative!(input)
    dst_size = check_non_negative!(dst)
    expected = (input_size.to_u64 + 7_u64) // 8_u64
    raise ArgumentError.new("SIMD family: packed destination length mismatch") unless dst_size.to_u64 == expected
    raise ArgumentError.new("SIMD family: destination is read-only") if dst.read_only?
    return if dst.empty?
    raise ArgumentError.new("SIMD family: packed output overlaps source") if overlap?(dst, input)
  end

  # :nodoc:
  def self.validate_packed_family_buffers!(dst : Bytes, input : Slice(T), *readers) : Nil forall T
    input_size = check_non_negative!(input)
    dst_size = check_non_negative!(dst)
    expected = (input_size.to_u64 + 7_u64) // 8_u64
    raise ArgumentError.new("SIMD family: packed destination length mismatch") unless dst_size.to_u64 == expected
    raise ArgumentError.new("SIMD family: destination is read-only") if dst.read_only?
    check_source_lengths!(readers, input_size)
    return if dst.empty?
    {input, *readers}.each do |src|
      raise ArgumentError.new("SIMD family: packed output overlaps source") if overlap?(dst, src)
    end
  end
end
