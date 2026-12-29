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

  # For each half byte, a word for each of its bits: all ones if it is on, else 0.
  private NIBBLE_WORDS = StaticArray(UInt32, 64).new { |k| (k >> 2).bit(k & 3) == 1 ? UInt32::MAX : 0_u32 }

  # The largest index whose bit in `mask` is on, read as unsigned, or 0 if none
  # is. LLVM vectorizes the loop.
  def self.max_active_index(indices : Slice(Int32), mask : Bytes) : UInt32
    at, bits, n = indices.to_unsafe, mask.to_unsafe, indices.size.to_i64
    if n < 8
      max = 0_u32
      each_active(bits, n) do |i|
        index = Unaligned.load(at + i, Int32).to_u32!
        max = index if index > max
      end
      return max
    end
    {% begin %}
      {% for k in 0...16 %}
        max{{k}} = 0_u32
      {% end %}
      words = NIBBLE_WORDS.to_unsafe
      i = 0_i64
      while i <= n &- 16
        max_active_block(i, bits[i >> 3].to_u32!, 0)
        max_active_block(i &+ 8, bits[(i >> 3) &+ 1].to_u32!, 8)
        i &+= 16
      end
      max_active_block(i, bits[i >> 3].to_u32!, 0) if i <= n &- 8
      max_active_block(n &- 8, mask_bits(bits, n &- 8, 8_i64), 0) if n & 7 != 0
      { {% for k in 0...16 %} max{{k}}, {% end %} }.max
    {% end %}
  end

  # Eight lanes from `first`, into the variables from `max<to>`.
  private macro max_active_block(first, lanes, to)
    %lanes = {{lanes}}
    {% for half in [0, 4] %}
      %words{half} = words + (((%lanes >> {{half}}) & 15) << 2)
      {% for j in 0...4 %}
        %index{half + j} = Unaligned.load(at + ({{first}}) + {{half + j}}, Int32).to_u32! & %words{half}[{{j}}]
        max{{to + half + j}} = %index{half + j} if %index{half + j} > max{{to + half + j}}
      {% end %}
    {% end %}
  end

  # As `masked_store_block`, with offsets in elements from `base`. `other` is the
  # offset of a local variable. The address is scaled as an integer, because LLVM
  # may assume that an offset from a pointer stays in its memory.
  private macro masked_indexed_block(to, from, at, bits, base, gathers, width = 16)
    {% for k in (width == 16 ? [0, 4, 8, 12] : [0, 4]) %}
      {% for j in [k, k + 1, k + 2, k + 3] %}
        %index{j} = Unaligned.load({{at}} + {{j}}, Int32).to_u32!.to_i64!
        %at{j} = {{bits}} & (1_u32 << {{j}}) != 0 ? %index{j} : other
        %place{j} = Pointer(UInt32).new({{base}}.address &+ (%at{j}.to_u64! << 2))
        %value{j} = Unaligned.load({% if gathers %} %place{j} {% else %} {{from}} + {{j}} {% end %}, UInt32)
      {% end %}
      {% for j in [k, k + 1, k + 2, k + 3] %}
        Unaligned.store({% if gathers %} {{to}} + {{j}} {% else %} %place{j} {% end %}, UInt32, %value{j})
      {% end %}
    {% end %}
  end

  # The masked `gather` and `scatter`. Every active index must be inside the
  # indexed slice, and `dst` apart from the inputs.
  def self.gather(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), mask : Bytes, fill : UInt32) : Nil
    to, from, at, bits, n = dst.to_unsafe, src.to_unsafe, indices.to_unsafe, mask.to_unsafe, indices.size.to_i64
    if n < 8
      n.times { |i| Unaligned.store(to + i, UInt32, fill) }
      each_active(bits, n) do |i|
        index = Unaligned.load(at + i, Int32).to_u32!.to_i64!
        Unaligned.store(to + i, UInt32, Unaligned.load(from + index, UInt32))
      end
    else
      room = uninitialized UInt8[8]
      aside = beside(room.to_unsafe, from)
      Unaligned.store(aside, UInt32, fill)
      other = (aside.address &- from.address).to_i64! >> 2
      n < 16 ? masked_gather_short(to, from, at, bits, n, other) : masked_gather_blocks(to, from, at, bits, n, other)
    end
  end

  def self.scatter(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), mask : Bytes) : Nil
    to, from, at, bits, n = dst.to_unsafe, src.to_unsafe, indices.to_unsafe, mask.to_unsafe, indices.size.to_i64
    if n < 8
      each_active(bits, n) do |i|
        index = Unaligned.load(at + i, Int32).to_u32!.to_i64!
        Unaligned.store(to + index, UInt32, Unaligned.load(from + i, UInt32))
      end
    else
      room = uninitialized UInt8[8]
      aside = beside(room.to_unsafe, to)
      other = (aside.address &- to.address).to_i64! >> 2
      n < 16 ? masked_scatter_short(to, from, at, bits, n, other) : masked_scatter_blocks(to, from, at, bits, n, other)
    end
  end

  # These need 16 lanes. `other` is an argument for the reason that `spare` is in
  # `masked_load_blocks`.
  @[NoInline]
  def self.masked_gather_blocks(to : UInt32*, from : UInt32*, at : Int32*, mask : UInt8*, n : Int64, other : Int64) : Nil
    left = n &- 16
    tail = mask_bits(mask, left, 16_i64)
    last_to, last_at = to + left, at + left
    while left > 0
      bits = Unaligned.load(mask, UInt16).to_u32!
      masked_indexed_block(to, from, at, bits, from, true)
      to += 16
      at += 16
      mask += 2
      left &-= 16
    end
    masked_indexed_block(last_to, from, last_at, tail, from, true)
  end

  @[NoInline]
  def self.masked_scatter_blocks(to : UInt32*, from : UInt32*, at : Int32*, mask : UInt8*, n : Int64, other : Int64) : Nil
    left = n &- 16
    tail = mask_bits(mask, left, 16_i64)
    last_from, last_at = from + left, at + left
    while left > 0
      bits = Unaligned.load(mask, UInt16).to_u32!
      masked_indexed_block(to, from, at, bits, to, false)
      from += 16
      at += 16
      mask += 2
      left &-= 16
    end
    masked_indexed_block(to, last_from, last_at, tail, to, false)
  end

  # 8 to 15 lanes, as the first 8 and the last 8.
  @[NoInline]
  def self.masked_gather_short(to : UInt32*, from : UInt32*, at : Int32*, mask : UInt8*, n : Int64, other : Int64) : Nil
    left = n &- 8
    tail = mask_bits(mask, left, 8_i64)
    masked_indexed_block(to, from, at, mask[0].to_u32!, from, true, 8) if left > 0
    masked_indexed_block(to + left, from, at + left, tail, from, true, 8)
  end

  @[NoInline]
  def self.masked_scatter_short(to : UInt32*, from : UInt32*, at : Int32*, mask : UInt8*, n : Int64, other : Int64) : Nil
    left = n &- 8
    tail = mask_bits(mask, left, 8_i64)
    masked_indexed_block(to, from, at, mask[0].to_u32!, to, false, 8) if left > 0
    masked_indexed_block(to, from + left, at + left, tail, to, false, 8)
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

  # Copies `src[indices[i]]` to `dst[i]` where bit i of `mask` is on, and writes
  # `fill` to the other elements of `dst`. `mask` is packed, as `pack_mask` writes
  # it.
  #
  # An index whose bit is off is ignored and may hold any value. The others are
  # checked before the first write, as in `gather` without a mask. An element of
  # `src` that none of them names is never read. `dst` must not overlap `src`,
  # `indices` or `mask`.
  def self.gather(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), *, mask : Bytes, fill : UInt32 = 0_u32, backend : Backend = Backend::Auto) : Nil
    return masked_gather_auto(dst, src, indices, mask, fill) if backend.auto? && !CPU.trace?
    masked_gather_dispatch(dst, src, indices, mask, fill, backend)
  end

  # Two copies, for the reason given at `masked_load_auto`.
  @[NoInline]
  private def self.masked_gather_auto(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), mask : Bytes, fill : UInt32) : Nil
    masked_gather_as(Backend::Auto, false, dst, src, indices, mask, fill)
  end

  @[NoInline]
  private def self.masked_gather_dispatch(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), mask : Bytes, fill : UInt32, backend : Backend) : Nil
    masked_gather_as(backend, CPU.trace?, dst, src, indices, mask, fill)
  end

  @[AlwaysInline]
  private def self.masked_gather_as(backend : Backend, trace : Bool, dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), mask : Bytes, fill : UInt32) : Nil
    CPU.validate!(backend) unless backend.auto?
    raise ArgumentError.new("length mismatch") unless dst.size == indices.size
    validate_masked!(dst, src, mask, indices.size)
    reject_overlap("gather", "source") if regions_overlap?(dst, src)
    reject_overlap("gather", "indices") if regions_overlap?(dst, indices)
    reject_overlap("gather", "mask") if regions_overlap?(dst, mask)
    version = masked_version(backend, indices.size, 16, 8, false)
    trace_masked("SIMD.gather/masked", indices.size, backend, version) if trace
    if src.empty?
      reject_active_index(indices, 0, mask, "source") if mask.any? { |byte| byte != 0 }
      return Scalar.gather(dst, src, indices, mask, fill)
    end
    {% if flag?(:x86_64) %}
      return X86::AVX2.gather(dst, src, indices, mask, fill) if version.avx2?
    {% elsif flag?(:aarch64) %}
      if version.neon?
        reject_active_index(indices, src.size, mask, "source") if ARM::NEON.max_active_index(indices, mask) >= src.size.to_u32!
        return Scalar.gather(dst, src, indices, mask, fill)
      end
    {% end %}
    reject_active_index(indices, src.size, mask, "source") if Scalar.max_active_index(indices, mask) >= src.size.to_u32!
    Scalar.gather(dst, src, indices, mask, fill)
  end

  # Copies `src[i]` to `dst[indices[i]]` where bit i of `mask` is on, in order:
  # where an index repeats, the last value stays. `mask` is packed, as `pack_mask`
  # writes it.
  #
  # An index whose bit is off is ignored and may hold any value. The others are
  # checked before the first write, as in `scatter` without a mask. An element of
  # `dst` that none of them names is neither read nor written, so another thread
  # may use it. `dst` must not overlap `src`, `indices` or `mask`.
  def self.scatter(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), *, mask : Bytes, backend : Backend = Backend::Auto) : Nil
    return masked_scatter_auto(dst, src, indices, mask) if backend.auto? && !CPU.trace?
    masked_scatter_dispatch(dst, src, indices, mask, backend)
  end

  @[NoInline]
  private def self.masked_scatter_auto(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), mask : Bytes) : Nil
    masked_scatter_as(Backend::Auto, false, dst, src, indices, mask)
  end

  @[NoInline]
  private def self.masked_scatter_dispatch(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), mask : Bytes, backend : Backend) : Nil
    masked_scatter_as(backend, CPU.trace?, dst, src, indices, mask)
  end

  @[AlwaysInline]
  private def self.masked_scatter_as(backend : Backend, trace : Bool, dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), mask : Bytes) : Nil
    CPU.validate!(backend) unless backend.auto?
    raise ArgumentError.new("length mismatch") unless src.size == indices.size
    validate_masked!(dst, src, mask, indices.size)
    reject_overlap("scatter", "source") if regions_overlap?(dst, src)
    reject_overlap("scatter", "indices") if regions_overlap?(dst, indices)
    reject_overlap("scatter", "mask") if regions_overlap?(dst, mask)
    version = masked_version(backend, indices.size, 16, 8, false)
    trace_masked("SIMD.scatter/masked", indices.size, backend, version) if trace
    if dst.empty?
      reject_active_index(indices, 0, mask, "destination") if mask.any? { |byte| byte != 0 }
      return
    end
    {% if flag?(:x86_64) %}
      return X86::AVX2.scatter(dst, src, indices, mask) if version.avx2?
    {% elsif flag?(:aarch64) %}
      if version.neon?
        reject_active_index(indices, dst.size, mask, "destination") if ARM::NEON.max_active_index(indices, mask) >= dst.size.to_u32!
        return ARM::NEON.scatter(dst, src, indices, mask)
      end
    {% end %}
    reject_active_index(indices, dst.size, mask, "destination") if Scalar.max_active_index(indices, mask) >= dst.size.to_u32!
    Scalar.scatter(dst, src, indices, mask)
  end

  # :nodoc: As `reject_index`, for the first bad index whose bit in `mask` is on.
  @[NoInline]
  def self.reject_active_index(indices : Slice(Int32), size : Int32, mask : Bytes, slice : String) : NoReturn
    at, bits = indices.to_unsafe, mask.to_unsafe
    position = 0
    while (index = Unaligned.load(at + position, Int32)).to_u32! < size.to_u32! || (bits[position >> 3] >> (position & 7)) & 1 == 0
      position += 1
    end
    raise ArgumentError.new("index #{index} at position #{position} is outside the #{slice} of #{size} elements")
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
