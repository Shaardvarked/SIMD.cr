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

  # Writes `width` elements in index order, so that the last of a repeated
  # index stays. AArch64 loads them all before the first store, two to an
  # instruction. Elsewhere that would run out of registers, so each 8-byte load
  # takes two indices or two values, the first in the low half.
  private macro scatter_block(dst, src, at, width)
    {% if flag?(:aarch64) || width == 1 %}
      {% for i in 0...width %}
        %index{i} = Unaligned.load({{at}} + {{i}}_i64, Int32).to_u32!.to_i64!
      {% end %}
      {% for i in 0...width %}
        %value{i} = Unaligned.load({{src}} + {{i}}_i64, UInt32)
      {% end %}
      {% for i in 0...width %}
        Unaligned.store({{dst}} + %index{i}, UInt32, %value{i})
      {% end %}
    {% else %}
      {% for i in 0...width // 2 %}
        %indices{i} = Unaligned.load({{at}} + {{i * 2}}_i64, UInt64)
        %values{i} = Unaligned.load({{src}} + {{i * 2}}_i64, UInt64)
        Unaligned.store({{dst}} + %indices{i}.to_u32!.to_i64!, UInt32, %values{i}.to_u32!)
        Unaligned.store({{dst}} + (%indices{i} >> 32).to_i64!, UInt32, (%values{i} >> 32).to_u32!)
      {% end %}
    {% end %}
  end

  # Every index must be inside `dst`, and `dst` apart from both inputs. The
  # last block repeats some writes of the one before it. That is safe because
  # it makes them in order again, up to the last element.
  @[AlwaysInline]
  def self.scatter(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32)) : Nil
    to, from, at = dst.to_unsafe, src.to_unsafe, indices.to_unsafe
    count = indices.size.to_i64
    if count >= 8
      # Two forms of one loop, each the faster on its CPUs. One index for both
      # inputs saves x86-64 four of 35 instructions a step. On AArch64 it saves
      # one, and calls of 8 to 32 elements took longer.
      {% if flag?(:aarch64) %}
        while count > 8
          scatter_block(to, from, at, 8)
          from += 8_i64
          at += 8_i64
          count &-= 8
        end
        from += count &- 8
        at += count &- 8
        scatter_block(to, from, at, 8)
      {% else %}
        last = count &- 8
        i = 0_i64
        while i < last
          scatter_block(to, from + i, at + i, 8)
          i &+= 8
        end
        scatter_block(to, from + last, at + last, 8)
      {% end %}
    else
      {% for width in [4, 2, 1] %}
        if count & {{width}} != 0
          scatter_block(to, from, at, {{width}})
          from += {{width}}_i64
          at += {{width}}_i64
        end
      {% end %}
    end
  end
end

module SIMD
  # :nodoc: The number of indices from which `Auto` checks them with NEON, four
  # at a time. `gather` also copies with NEON from eight. AVX2 runs from twice
  # this number, as `CPU.resolve` selects it.
  INDEXED_MIN = 4

  # Copies `src[indices[i]]` to `dst[i]` for every `i`. An index may repeat.
  #
  # Every index is checked before the first write: a negative one or one past
  # the end of `src` raises `ArgumentError` and leaves `dst` as it was. `dst`
  # must not overlap `src` or `indices`.
  def self.gather(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), *, backend : Backend = Backend::Auto) : Nil
    {% if flag?(:aarch64) %}
      # `Auto`'s usual choice, tested first with one load.
      if backend.auto? && dst.size >= INDEXED_MIN && CPU.untraced_neon?
        validate_gather!(dst, src, indices)
        reject_index(indices, src.size, "source") if ARM::NEON.max_index(indices) >= src.size.to_u32!
        return ARM::NEON.gather(dst, src, indices)
      end
    {% elsif flag?(:x86_64) %}
      if backend.auto? && dst.size >= INDEXED_MIN * 2 && CPU.untraced_avx2?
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
    trace_resolve("SIMD.gather", dst.size, backend, INDEXED_MIN, "scalar", "avx2", "neon") if CPU.trace?
    selected = CPU.resolve(backend, dst.size, INDEXED_MIN)
    return if indices.empty?
    {% if flag?(:aarch64) %}
      if selected.neon?
        reject_index(indices, src.size, "source") if ARM::NEON.max_index(indices) >= src.size.to_u32!
        return ARM::NEON.gather(dst, src, indices)
      end
    {% elsif flag?(:x86_64) %}
      return X86::AVX2.gather(dst, src, indices) if selected.avx2? && dst.size >= 8
    {% end %}
    reject_index(indices, src.size, "source") if Scalar.max_index(indices) >= src.size.to_u32!
    Scalar.gather(dst, src, indices)
  end

  @[AlwaysInline]
  private def self.validate_gather!(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32)) : Nil
    raise ArgumentError.new("length mismatch") unless dst.size == indices.size
    validate_writable!(dst)
    raise ArgumentError.new("gather destination overlaps source") if regions_overlap?(dst, src)
    raise ArgumentError.new("gather destination overlaps indices") if regions_overlap?(dst, indices)
  end

  # Copies `src[i]` to `dst[indices[i]]` for every `i`, in order: where an index
  # repeats, the last value stays. Elements of `dst` that no index names keep
  # their value.
  #
  # Every index is checked before the first write: a negative one or one past
  # the end of `dst` raises `ArgumentError` and leaves `dst` as it was. `dst`
  # must not overlap `src` or `indices`.
  def self.scatter(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), *, backend : Backend = Backend::Auto) : Nil
    {% if flag?(:aarch64) %}
      if backend.auto? && src.size >= INDEXED_MIN && CPU.untraced_neon?
        validate_scatter!(dst, src, indices)
        reject_index(indices, dst.size, "destination") if ARM::NEON.max_index(indices) >= dst.size.to_u32!
        return Scalar.scatter(dst, src, indices)
      end
    {% elsif flag?(:x86_64) %}
      if backend.auto? && src.size >= INDEXED_MIN * 2 && CPU.untraced_avx2?
        validate_scatter!(dst, src, indices)
        return X86::AVX2.scatter(dst, src, indices)
      end
    {% end %}
    scatter_dispatch(dst, src, indices, backend)
  end

  # Kept out of line for the reason `gather_dispatch` is.
  @[NoInline]
  private def self.scatter_dispatch(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), backend : Backend) : Nil
    CPU.validate!(backend)
    validate_scatter!(dst, src, indices)
    trace_resolve("SIMD.scatter", src.size, backend, INDEXED_MIN, "scalar", "avx2", "neon") if CPU.trace?
    selected = CPU.resolve(backend, src.size, INDEXED_MIN)
    return if indices.empty?
    {% if flag?(:aarch64) %}
      if selected.neon?
        reject_index(indices, dst.size, "destination") if ARM::NEON.max_index(indices) >= dst.size.to_u32!
        return Scalar.scatter(dst, src, indices)
      end
    {% elsif flag?(:x86_64) %}
      return X86::AVX2.scatter(dst, src, indices) if selected.avx2? && src.size >= 8
    {% end %}
    reject_index(indices, dst.size, "destination") if Scalar.max_index(indices) >= dst.size.to_u32!
    Scalar.scatter(dst, src, indices)
  end

  @[AlwaysInline]
  private def self.validate_scatter!(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32)) : Nil
    raise ArgumentError.new("length mismatch") unless src.size == indices.size
    validate_writable!(dst)
    raise ArgumentError.new("scatter destination overlaps source") if regions_overlap?(dst, src)
    raise ArgumentError.new("scatter destination overlaps indices") if regions_overlap?(dst, indices)
  end

  # :nodoc: Names the first index outside a slice of `size` elements, which is
  # the "source" or the "destination".
  @[NoInline]
  def self.reject_index(indices : Slice(Int32), size : Int32, slice : String) : NoReturn
    at = indices.to_unsafe
    position = 0
    while (index = Unaligned.load(at + position, Int32)).to_u32! < size.to_u32!
      position += 1
    end
    raise ArgumentError.new("index #{index} at position #{position} is outside the #{slice} of #{size} elements")
  end
end
