module SIMD::Scalar
  # The largest index, read as unsigned, so that a negative one is larger than
  # any slice. LLVM vectorizes this loop; one that stops early it cannot.
  def self.max_index(indices : Slice(Int32)) : UInt32
    max = 0_u32
    at = indices.to_unsafe
    left = indices.size
    while left > 0
      index = Unaligned.load(at, Int32).to_u32!
      max = index > max ? index : max
      at += 1_i64
      left &-= 1
    end
    max
  end

  # Copies `width` elements from fixed offsets, all loaded before the first
  # store. Offsets from an index variable cost two more instructions each.
  private macro gather_block(dst, src, at, width)
    {% for i in 0...width %}
      %value{i} = Unaligned.load({{src}} + Unaligned.load({{at}} + {{i}}_i64, Int32).to_u32!.to_i64!, UInt32)
    {% end %}
    {% for i in 0...width %}
      Unaligned.store({{dst}} + {{i}}_i64, UInt32, %value{i})
    {% end %}
  end

  # Every index must be inside `src`, and `dst` apart from both inputs. The
  # last block is written over the end of the one before it.
  def self.gather(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32)) : Nil
    to, from, at = dst.to_unsafe, src.to_unsafe, indices.to_unsafe
    left = indices.size.to_i64
    if left >= 8
      while left > 8
        gather_block(to, from, at, 8)
        to += 8_i64
        at += 8_i64
        left &-= 8
      end
      to += left &- 8
      at += left &- 8
      gather_block(to, from, at, 8)
    elsif left >= 4
      gather_block(to, from, at, 4)
      to += left &- 4
      at += left &- 4
      gather_block(to, from, at, 4)
    else
      while left > 0
        gather_block(to, from, at, 1)
        to += 1_i64
        at += 1_i64
        left &-= 1
      end
    end
  end
end

module SIMD
  # :nodoc: The number of indices from which `Auto` gathers with NEON, which
  # checks four at a time. It copies with NEON from eight. AVX2 runs from
  # twice this number, as `CPU.resolve` selects it.
  GATHER_MIN = 4

  # Copies `src[indices[i]]` to `dst[i]` for every `i`. An index may repeat.
  #
  # Every index is checked before the first write: a negative one or one past
  # the end of `src` raises `ArgumentError` and leaves `dst` as it was. `dst`
  # must not overlap `src` or `indices`.
  def self.gather(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), *, backend : Backend = Backend::Auto) : Nil
    {% if flag?(:aarch64) %}
      # `Auto`'s usual choice, tested first with one load.
      if backend.auto? && dst.size >= GATHER_MIN && CPU.untraced_neon?
        validate_gather!(dst, src, indices)
        reject_index(indices, src.size) if ARM::NEON.max_index(indices) >= src.size.to_u32!
        return ARM::NEON.gather(dst, src, indices)
      end
    {% elsif flag?(:x86_64) %}
      if backend.auto? && dst.size >= GATHER_MIN * 2 && CPU.untraced_avx2?
        validate_gather!(dst, src, indices)
        return X86::AVX2.gather(dst, src, indices)
      end
    {% end %}
    gather_dispatch(dst, src, indices, backend)
  end

  # The full dispatcher. Inlined into the method above, its calls made every
  # gather save and restore ten registers.
  @[NoInline]
  private def self.gather_dispatch(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), backend : Backend) : Nil
    CPU.validate!(backend)
    validate_gather!(dst, src, indices)
    trace_resolve("SIMD.gather", dst.size, backend, GATHER_MIN, "scalar", "avx2", "neon") if CPU.trace?
    selected = CPU.resolve(backend, dst.size, GATHER_MIN)
    return if indices.empty?
    {% if flag?(:aarch64) %}
      if selected.neon?
        reject_index(indices, src.size) if ARM::NEON.max_index(indices) >= src.size.to_u32!
        return ARM::NEON.gather(dst, src, indices)
      end
    {% elsif flag?(:x86_64) %}
      return X86::AVX2.gather(dst, src, indices) if selected.avx2? && dst.size >= 8
    {% end %}
    reject_index(indices, src.size) if Scalar.max_index(indices) >= src.size.to_u32!
    Scalar.gather(dst, src, indices)
  end

  @[AlwaysInline]
  private def self.validate_gather!(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32)) : Nil
    raise ArgumentError.new("length mismatch") unless dst.size == indices.size
    validate_writable!(dst)
    raise ArgumentError.new("gather destination overlaps source") if regions_overlap?(dst, src)
    raise ArgumentError.new("gather destination overlaps indices") if regions_overlap?(dst, indices)
  end

  # :nodoc: Names the first index outside a source of `size` elements.
  @[NoInline]
  def self.reject_index(indices : Slice(Int32), size : Int32) : NoReturn
    at = indices.to_unsafe
    position = 0
    while (index = Unaligned.load(at + position, Int32)).to_u32! < size.to_u32!
      position += 1
    end
    raise ArgumentError.new("index #{index} at position #{position} is outside the source of #{size} elements")
  end
end
