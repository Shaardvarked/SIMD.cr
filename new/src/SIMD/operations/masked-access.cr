# Loads and stores that skip the elements a packed mask turns off. The masked
# `gather` and `scatter` are in indexed-access.cr and use the helpers here.
#
# A lane is one position in the mask, and it is active if its bit is on. No
# version touches the element of an inactive lane, even inside the slice: it may
# be on a protected page, or another thread may be writing it.
#
# So the versions without a masked instruction pick an address for each lane: the
# element's, or that of a local variable. Nothing branches on the mask from 8
# lanes. The last block overlaps the one before it.
module SIMD::Scalar
  # The mask bits of 8 or 16 lanes from lane `first`. Reads only bytes that hold
  # one of them.
  @[AlwaysInline]
  def self.mask_bits(mask : UInt8*, first : Int64, width : Int64) : UInt32
    low = mask[first >> 3].to_u32!
    high = mask[(first &+ width &- 1) >> 3].to_u32!
    if width > 8
      middle = mask[(first >> 3) &+ 1].to_u32!
      ((low | middle << 8 | high << 16) >> (first & 7)) & 0xffff_u32
    else
      ((low | high << 8) >> (first & 7)) & 0xff_u32
    end
  end

  # A place in the 8 bytes of `room` that is a whole number of elements from
  # `base`, so that one scaled offset reaches it and every element.
  @[AlwaysInline]
  def self.beside(room : UInt8*, base : UInt32*) : UInt32*
    (room + ((base.address &- room.address) & 3)).as(UInt32*)
  end

  # Yields each active lane.
  @[AlwaysInline]
  def self.each_active(mask : UInt8*, n : Int64, & : Int64 ->) : Nil
    first = 0_i64
    while first < n
      bits = mask[first >> 3]
      while bits != 0
        yield first &+ bits.trailing_zeros_count
        bits &= bits &- 1
      end
      first &+= 8
    end
  end

  # The form of the next two macros decides whether LLVM branches on the mask.
  # These compile to one select a lane with LLVM 15 and 23, for x86-64 and AArch64.
  # After a change, count the branches in the output of `--emit asm`.
  # They pick between whole addresses, because LLVM may assume that a pointer
  # never leaves the memory it came from. `spare` is an argument of a method that
  # is not inlined, because LLVM branches when it knows what the local holds.
  private macro masked_load_block(to, from, bits, shift, width = 16)
    %away = ({{from}}).address &- spare.address
    {% for k in (width == 16 ? [0, 2, 4, 6, 8, 10, 12, 14] : [0, 2, 4, 6]) %}
      {% for j in [k, k + 1] %}
        %on{j} = ({{bits}}.to_i64! << {{63 - j - shift}}) >> 63
        %at{j} = spare.address &+ (%away & %on{j}.to_u64!)
        %value{j} = Unaligned.load(Pointer(UInt32).new(%at{j}) + {{j}}, UInt32)
      {% end %}
      {% for j in [k, k + 1] %}
        Unaligned.store({{to}} + {{j}}, UInt32, %value{j})
      {% end %}
    {% end %}
  end

  private macro masked_store_block(to, from, bits, shift, width = 16)
    %to = ({{to}}).address
    {% for k in (width == 16 ? [0, 4, 8, 12] : [0, 4]) %}
      {% for j in [k, k + 1, k + 2, k + 3] %}
        %at{j} = {{bits}} & (1_u32 << {{j + shift}}) != 0 ? %to : spare.address
        %value{j} = Unaligned.load({{from}} + {{j}}, UInt32)
      {% end %}
      {% for j in [k, k + 1, k + 2, k + 3] %}
        Unaligned.store(Pointer(UInt32).new(%at{j}) + {{j}}, UInt32, %value{j})
      {% end %}
    {% end %}
  end

  # Each lane is read before it is written, so `dst` may be `src`.
  def self.masked_load(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes, fill : UInt32) : Nil
    to, from, bits, n = dst.to_unsafe, src.to_unsafe, mask.to_unsafe, dst.size.to_i64
    if n < 8
      i = 0_i64
      while i < n
        on = (bits[i >> 3] >> (i & 7)) & 1 != 0
        Unaligned.store(to + i, UInt32, on ? Unaligned.load(from + i, UInt32) : fill)
        i &+= 1
      end
    else
      # Pairs, because LLVM can call `memset_pattern16` to fill 16 words on macOS.
      spare = uninitialized UInt64[8]
      8.times { |k| spare[k] = fill.to_u64! << 32 | fill }
      if n < 16
        masked_load_short(to, from, bits, n, spare.to_unsafe.as(UInt32*))
      else
        masked_load_blocks(to, from, bits, n, spare.to_unsafe.as(UInt32*))
      end
    end
  end

  def self.masked_store(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes) : Nil
    to, from, bits, n = dst.to_unsafe, src.to_unsafe, mask.to_unsafe, dst.size.to_i64
    if n < 8
      each_active(bits, n) { |i| Unaligned.store(to + i, UInt32, Unaligned.load(from + i, UInt32)) }
    else
      spare = uninitialized UInt32[16]
      if n < 16
        masked_store_short(to, from, bits, n, spare.to_unsafe)
      else
        masked_store_blocks(to, from, bits, n, spare.to_unsafe)
      end
    end
  end

  {% for op in %w(load store) %}
    # Needs 16 lanes. Lane k of a block uses `spare[k]` where it is off.
    @[NoInline]
    def self.masked_{{op.id}}_blocks(to : UInt32*, from : UInt32*, mask : UInt8*, n : Int64, spare : UInt32*) : Nil
      left = n &- 16
      tail = mask_bits(mask, left, 16_i64)
      last_to, last_from = to + left, from + left
      while left > 16
        bits = Unaligned.load(mask, UInt32)
        masked_{{op.id}}_block(to, from, bits, 0)
        masked_{{op.id}}_block(to + 16, from + 16, bits, 16)
        to += 32
        from += 32
        mask += 4
        left &-= 32
      end
      if left > 0
        bits = Unaligned.load(mask, UInt16).to_u32!
        masked_{{op.id}}_block(to, from, bits, 0)
      end
      masked_{{op.id}}_block(last_to, last_from, tail, 0)
    end

    # 8 to 15 lanes, as the first 8 and the last 8.
    @[NoInline]
    def self.masked_{{op.id}}_short(to : UInt32*, from : UInt32*, mask : UInt8*, n : Int64, spare : UInt32*) : Nil
      left = n &- 8
      tail = mask_bits(mask, left, 8_i64)
      masked_{{op.id}}_block(to, from, mask[0].to_u32!, 0, 8) if left > 0
      masked_{{op.id}}_block(to + left, from + left, tail, 0, 8)
    end
  {% end %}
end

module SIMD
  # :nodoc: The number of elements from which `Auto` loads and stores with SVE. On
  # 128-bit vectors NEON and plain Crystal were as fast or faster below it.
  SVE_MASKED_MIN = 32

  # Copies `src[i]` to `dst[i]` where bit i of `mask` is on, and writes `fill` to
  # the other elements of `dst`. `mask` is packed, as `pack_mask` writes it.
  #
  # An element of `src` whose bit is off is never read. `dst` may be `src` itself,
  # to fill elements in place. It must not overlap `src` in any other way, or
  # `mask` at all.
  def self.masked_load(dst : Slice(UInt32), src : Slice(UInt32), *, mask : Bytes, fill : UInt32 = 0_u32, backend : Backend = Backend::Auto) : Nil
    return masked_load_auto(dst, src, mask, fill) if backend.auto? && !CPU.trace?
    masked_load_dispatch(dst, src, mask, fill, backend)
  end

  # Each masked call has two copies of its dispatcher. The one for untraced `Auto`
  # calls no other method before its kernel. When there was one copy for all, the
  # calls that `Auto` does not need made it save and restore 12 registers.
  #
  # Neither copy has keyword arguments, for which Crystal drops `@[NoInline]`.
  @[NoInline]
  private def self.masked_load_auto(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes, fill : UInt32) : Nil
    masked_load_as(Backend::Auto, false, dst, src, mask, fill)
  end

  @[NoInline]
  private def self.masked_load_dispatch(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes, fill : UInt32, backend : Backend) : Nil
    masked_load_as(backend, CPU.trace?, dst, src, mask, fill)
  end

  @[AlwaysInline]
  private def self.masked_load_as(backend : Backend, trace : Bool, dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes, fill : UInt32) : Nil
    CPU.validate!(backend) unless backend.auto?
    raise ArgumentError.new("length mismatch") unless dst.size == src.size
    validate_masked!(dst, src, mask, dst.size)
    reject_overlap("masked_load", "source") if regions_overlap?(dst, src) && dst.to_unsafe != src.to_unsafe
    reject_overlap("masked_load", "mask") if regions_overlap?(dst, mask)
    version = masked_version(backend, dst.size, CPU.vpmaskmov? ? 8 : Int32::MAX, 8, true)
    trace_masked("SIMD.masked_load", dst.size, backend, version) if trace
    {% if flag?(:x86_64) %}
      return X86::AVX512.masked_load(dst, src, mask, fill) if version.avx512?
      return X86::AVX2.masked_load(dst, src, mask, fill) if version.avx2?
    {% elsif flag?(:aarch64) %}
      return ARM::SVE.masked_load(dst, src, mask, fill) if version.sve?
      return ARM::NEON.masked_load(dst, src, mask, fill) if version.neon?
    {% end %}
    Scalar.masked_load(dst, src, mask, fill)
  end

  # Copies `src[i]` to `dst[i]` where bit i of `mask` is on. `mask` is packed, as
  # `pack_mask` writes it.
  #
  # An element of `dst` whose bit is off is neither read nor written, so another
  # thread may use it. `dst` must not overlap `src` or `mask`.
  def self.masked_store(dst : Slice(UInt32), src : Slice(UInt32), *, mask : Bytes, backend : Backend = Backend::Auto) : Nil
    return masked_store_auto(dst, src, mask) if backend.auto? && !CPU.trace?
    masked_store_dispatch(dst, src, mask, backend)
  end

  @[NoInline]
  private def self.masked_store_auto(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes) : Nil
    masked_store_as(Backend::Auto, false, dst, src, mask)
  end

  @[NoInline]
  private def self.masked_store_dispatch(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes, backend : Backend) : Nil
    masked_store_as(backend, CPU.trace?, dst, src, mask)
  end

  @[AlwaysInline]
  private def self.masked_store_as(backend : Backend, trace : Bool, dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes) : Nil
    CPU.validate!(backend) unless backend.auto?
    raise ArgumentError.new("length mismatch") unless dst.size == src.size
    validate_masked!(dst, src, mask, dst.size)
    reject_overlap("masked_store", "source") if regions_overlap?(dst, src)
    reject_overlap("masked_store", "mask") if regions_overlap?(dst, mask)
    version = masked_version(backend, dst.size, CPU.vpmaskmov_stores? ? 8 : 16, Int32::MAX, true)
    trace_masked("SIMD.masked_store", dst.size, backend, version) if trace
    {% if flag?(:x86_64) %}
      return X86::AVX512.masked_store(dst, src, mask) if version.avx512?
      if version.avx2?
        return CPU.vpmaskmov_stores? ? X86::AVX2.masked_store(dst, src, mask) : X86::AVX2.masked_store_cmov(dst, src, mask)
      end
    {% elsif flag?(:aarch64) %}
      return ARM::SVE.masked_store(dst, src, mask) if version.sve?
    {% end %}
    Scalar.masked_store(dst, src, mask)
  end

  # What every masked call checks after its backend and matching lengths. `n` is
  # the number of lanes.
  @[AlwaysInline]
  private def self.validate_masked!(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes, n : Int32) : Nil
    raise ArgumentError.new("slice length must be non-negative") if (dst.size | src.size | mask.size) < 0
    validate_writable!(dst)
    spare = n & 7
    reject_mask(mask, n) if mask.size != (n.to_i64 &+ 7) >> 3 || (spare != 0 && mask.unsafe_fetch(mask.size &- 1) >> spare != 0)
  end

  # Raises the error of `validate_packed_mask!`. LLVM did not inline that method,
  # so the check itself is in `validate_masked!`.
  @[NoInline]
  private def self.reject_mask(mask : Bytes, n : Int32) : NoReturn
    validate_packed_mask!(mask, n)
    raise ArgumentError.new("invalid packed mask")
  end

  @[NoInline]
  private def self.reject_overlap(call : String, input : String) : NoReturn
    raise ArgumentError.new("#{call} destination overlaps #{input}")
  end

  # The kernel for `n` lanes, or `Scalar`. `avx2` and `neon` are the fewest lanes
  # that the call's kernel of that kind takes, and `widest` is whether it has
  # kernels for AVX-512 and SVE. Those take any number.
  @[AlwaysInline]
  private def self.masked_version(backend : Backend, n : Int32, avx2 : Int32, neon : Int32, widest : Bool) : Backend
    tier = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      return Backend::AVX512 if widest && tier >= 4 && CPU.avx512?
      return Backend::AVX2 if n >= avx2 && tier >= 3 && CPU.features.avx2?
    {% elsif flag?(:aarch64) %}
      return Backend::SVE if widest && tier >= 2 && (n >= SVE_MASKED_MIN || !backend.auto?) && CPU.sve?
      return Backend::NEON if n >= neon && tier >= 1 && CPU.features.neon?
    {% end %}
    Backend::Scalar
  end

  @[NoInline]
  private def self.trace_masked(op : String, n : Int32, backend : Backend, version : Backend) : Nil
    CPU.trace_dispatch(op, n, backend, version.to_s.downcase)
  end
end
