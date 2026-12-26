# Times the masked calls of the library (`library`) and the kernels that were
# candidates for them against the usual loop, plain Crystal and C.
#
#   clang -O3 -c tools/benchmark-masked-candidates.c -o masked.o
#   MASKED_OBJECTS="$PWD/masked.o" crystal build --release tools/benchmark-masked-candidates.cr
#   ./benchmark-masked-candidates check && ./benchmark-masked-candidates > run.1
#
# On x86-64 and Arm Linux it takes two C objects, one for each CPU level:
#
#   x86-64, base   -march=x86-64-v3
#   AVX-512        -march=x86-64-v4 -mprefer-vector-width=512 -DLEVEL=c512
#   Arm, SVE       -march=armv8.2-a+sve -DLEVEL=csve
#
# `machine` prints the CPU features found. ONLY=load times one call, and
# SIDES=avx,c512 keeps only the versions whose names start that way.
#
# Prints ns per call as tab-separated text. On a Mac, CYCLES=fast prints cycles
# instead, and so does CYCLES=slower under `taskpolicy -c background`.
# Sides whose name ends in `*` read inactive `src` elements inside the slice.
require "../src/SIMD"
require "../src/SIMD/compiler"

{% begin %}
@[Link(ldflags: {{ env("MASKED_OBJECTS") }})]
lib C
  {% names = %w(c_load_if c_load_flags c_store_if c_store_flags c_gather_if c_gather_flags c_scatter_if c_scatter_flags) %}
  {% names += %w(c_load_hand_any c_gather_hand_any) if flag?(:aarch64) %}
  {% names += %w(c_load_hand c_store_hand c_gather_hand) if flag?(:x86_64) %}
  {% for op in %w(load store gather scatter) %}
    {% for level in %w(c512 csve) %}
      {% names << "#{level.id}_#{op.id}_if" %}
      {% names << "#{level.id}_#{op.id}_hand" %}
    {% end %}
  {% end %}
  {% for name in names %}
    fun {{name.id}}(dst : UInt32*, src : UInt32*, limit : UInt32, idx : Int32*, mask : UInt8*, n : Int64, fill : UInt32) : Int32
  {% end %}
end
{% end %}

alias Dst = Slice(UInt32)
alias Idx = Slice(Int32)

module Kernels
  # `mask` bits for 8 or 16 lanes from lane `first`. Reads only bytes that hold
  # one of them.
  @[AlwaysInline]
  def self.bits(mask : UInt8*, first : Int64, width : Int64) : UInt32
    low = mask[first >> 3].to_u32!
    high = mask[(first &+ width &- 1) >> 3].to_u32!
    if width > 8
      middle = mask[(first >> 3) &+ 1].to_u32!
      ((low | middle << 8 | high << 16) >> (first & 7)) & 0xffff_u32
    else
      ((low | high << 8) >> (first & 7)) & 0xff_u32
    end
  end

  # A place in `room` that is a whole number of elements from `base`.
  @[AlwaysInline]
  def self.beside(room : UInt8*, base : UInt32*) : UInt32*
    (room + ((base.address &- room.address) & 3)).as(UInt32*)
  end
end

# What a caller can combine today needs these two generated kernels.
module Generated
  SIMD::Kernel::Compiler.compile_family :clear_off, params: {input: Slice(Int32), src_mask: Slice(UInt8), dst: Slice(Int32)}, element_type: Int32 do
    store(:dst, choose(load(:src_mask) == 0, 0, load(:input)))
  end
  SIMD::Kernel::Compiler.compile_family :pick, params: {input: Slice(UInt32), src_mask: Slice(UInt8), dst: Slice(UInt32), fill: UInt32}, element_type: UInt32 do
    store(:dst, choose(load(:src_mask) == 0, :fill, load(:input)))
  end
end

# Loops a caller could write in Crystal, without bounds checks.
module Plain
  macro get(pointer, type = UInt32)
    SIMD::Unaligned.load({{pointer}}, {{type}})
  end

  macro put(pointer, value)
    SIMD::Unaligned.store({{pointer}}, UInt32, {{value}})
  end

  # Yields the first lane and the mask bits of each block of eight. The last
  # block overlaps the one before it. Needs 8 lanes.
  @[AlwaysInline]
  def self.blocks(mask : UInt8*, n : Int64, & : Int64, UInt32 ->) : Nil
    i = 0_i64
    while i <= n &- 8
      yield i, mask[i >> 3].to_u32!
      i &+= 8
    end
    yield n &- 8, Kernels.bits(mask, n &- 8, 8_i64) if i != n
  end

  # Yields each active lane, or each inactive one if `flip` is 0xff.
  @[AlwaysInline]
  def self.active(mask : UInt8*, n : Int64, flip = 0_u8, & : Int64 ->) : Nil
    i = 0_i64
    while i < n
      left = mask[i >> 3] ^ flip
      left &= (1_u8 << (n &- i)) &- 1 if n &- i < 8
      while left != 0
        yield i &+ left.trailing_zeros_count
        left &= left &- 1
      end
      i &+= 8
    end
  end

  # Yields each lane and whether it is active.
  @[AlwaysInline]
  def self.each(mask : UInt8*, n : Int64, & : Int64, Bool ->) : Nil
    i = 0_i64
    while i < n
      yield i, (mask[i >> 3] >> (i & 7)) & 1 != 0
      i &+= 1
    end
  end

  # All ones if bit `k` of `bits` is on, else 0.
  macro ones(bits, k)
    (({{bits}}.to_i64! << (63 - {{k}})) >> 63)
  end

  # For each half byte, four words that are all ones or 0.
  NIBBLES = Slice(UInt32).new(16 * 4) { |j| (j >> 2).bit(j & 3) == 1 ? UInt32::MAX : 0_u32 }

  # Whether LLVM branches on the mask depends on the form of these four. They
  # compile to one conditional select a lane on LLVM 15 and 23, for x86-64 and
  # AArch64. They pick between whole addresses, because LLVM may assume that a
  # pointer never leaves the memory it came from, and `spare` comes in as an
  # argument, because LLVM branches when it knows what the local holds.
  macro load_16(d, s, bits, shift = 0)
    %away = ({{s}}).address &- spare.address
    {% for k in [0, 2, 4, 6, 8, 10, 12, 14] %}
      {% for j in [k, k + 1] %}
        %at{j} = spare.address &+ (%away & Plain.ones({{bits}}, {{j + shift}}).to_u64!)
        %value{j} = Plain.get(Pointer(UInt32).new(%at{j}) + {{j}})
      {% end %}
      {% for j in [k, k + 1] %}
        Plain.put({{d}} + {{j}}, %value{j})
      {% end %}
    {% end %}
  end

  macro store_16(d, s, bits, shift = 0)
    %on = ({{d}}).address
    {% for k in [0, 4, 8, 12] %}
      {% for j in [k, k + 1, k + 2, k + 3] %}
        %at{j} = {{bits}} & (1_u32 << {{j + shift}}) != 0 ? %on : spare.address
        %value{j} = Plain.get({{s}} + {{j}})
      {% end %}
      {% for j in [k, k + 1, k + 2, k + 3] %}
        Plain.put(Pointer(UInt32).new(%at{j}) + {{j}}, %value{j})
      {% end %}
    {% end %}
  end

  # `other` is the place of the local in elements from the slice.
  macro gather_16(d, s, x, bits)
    {% for k in [0, 4, 8, 12] %}
      {% for j in [k, k + 1, k + 2, k + 3] %}
        %index{j} = Plain.get({{x}} + {{j}}, Int32).to_u32!.to_i64!
        %at{j} = {{bits}} & (1_u32 << {{j}}) != 0 ? %index{j} : other
        %value{j} = Plain.get(Pointer(UInt32).new({{s}}.address &+ (%at{j}.to_u64! << 2)))
      {% end %}
      {% for j in [k, k + 1, k + 2, k + 3] %}
        Plain.put({{d}} + {{j}}, %value{j})
      {% end %}
    {% end %}
  end

  macro scatter_16(d, s, x, bits)
    {% for k in [0, 4, 8, 12] %}
      {% for j in [k, k + 1, k + 2, k + 3] %}
        %index{j} = Plain.get({{x}} + {{j}}, Int32).to_u32!.to_i64!
        %at{j} = {{bits}} & (1_u32 << {{j}}) != 0 ? %index{j} : other
        %value{j} = Plain.get({{s}} + {{j}})
      {% end %}
      {% for j in [k, k + 1, k + 2, k + 3] %}
        Plain.put(Pointer(UInt32).new({{d}}.address &+ (%at{j}.to_u64! << 2)), %value{j})
      {% end %}
    {% end %}
  end

  # The largest active index. LLVM turns this into vectors.
  @[AlwaysInline]
  def self.max(idx : Int32*, mask : UInt8*, n : Int64) : UInt32
    if n < 8
      max = 0_u32
      active(mask, n) { |i| max = {max, get(idx + i, Int32).to_u32!}.max }
      return max
    end
    {% begin %}
      {% for k in 0...16 %}
        m{{k}} = 0_u32
      {% end %}
      i = 0_i64
      while i <= n &- 16
        max_8(i, mask[i >> 3].to_u32!, 0)
        max_8(i &+ 8, mask[(i >> 3) &+ 1].to_u32!, 8)
        i &+= 16
      end
      max_8(i, mask[i >> 3].to_u32!, 0) if i <= n &- 8
      max_8(n &- 8, Kernels.bits(mask, n &- 8, 8_i64), 0) if n & 7 != 0
      { {% for k in 0...16 %} m{{k}}, {% end %} }.max
    {% end %}
  end

  private macro max_8(first, bits, to)
    %bits = {{bits}}
    {% for half in [0, 4] %}
      %words{half} = NIBBLES.to_unsafe + (((%bits >> {{half}}) & 15) << 2)
      {% for j in 0...4 %}
        %value{half + j} = get(idx + ({{first}}) + {{half + j}}, Int32).to_u32! & %words{half}[{{j}}]
        m{{to + half + j}} = %value{half + j} if %value{half + j} > m{{to + half + j}}
      {% end %}
    {% end %}
  end
end

# The sides to compare. Each returns false for a bad active index and then
# leaves `dst` unchanged.
module Sides
  record Side, call : String, name : String, run : Proc(Dst, Dst, Idx, Bytes, Bool) do
    # Whether this side promises to leave inactive `src` elements unread.
    def strict? : Bool
      !name.ends_with?('*')
    end
  end

  ALL = [] of Side
  class_property fill : UInt32 = 5_u32

  LANES  = Bytes.new(4096)
  VALUES = Dst.new(4096)
  PLACES = Idx.new(4096)
  COUNT  = Idx.new(4096) { |i| i }

  macro side(call, name, available = true, &block)
    {% id = "#{call.id}_#{name.gsub(/\*/, "any").gsub(/[^a-z0-9]/, "_").id}".id %}
    ALL << Side.new({{call}}, {{name}}, ->{{id}}(Dst, Dst, Idx, Bytes)) if {{available}}

    @[NoInline]
    def self.{{id}}(dst : Dst, src : Dst, idx : Idx, mask : Bytes) : Bool
      n = {{call == "scatter" ? "src.size.to_i64".id : "dst.size.to_i64".id}}
      fill = @@fill
      d, s, x, m = dst.to_unsafe, src.to_unsafe, idx.to_unsafe, mask.to_unsafe
      {{block.body}}
      true
    end
  end

  macro c_side(call, name, function, available = true)
    side({{call}}, {{name}}, {{available}}) do
      return C.{{function.id}}(d, s, {{call == "scatter" ? "dst".id : "src".id}}.size.to_u32!, x, m, n, fill) != 0
    end
  end

  # Leaves the method if an active index is not below `size`.
  macro reject(max, size)
    top = {{max}}
    return false if top >= {{size}}.to_u32! && (top > 0 || mask.any? { |byte| byte != 0 })
  end

  macro eight(&block)
    {% for k in 0...8 %}
      {{ block.body.stringify.gsub(/_K\b/, k.stringify).id }}
    {% end %}
  end

  # Plain Crystal, 16 lanes a block. The last block overlaps the one before it.
  side("load", "plain blocks") do
    return load_plain_short(dst, src, idx, mask) if n < 16
    # Pairs, because LLVM can call `memset_pattern16` to fill 16 words on macOS.
    spare = uninitialized UInt64[8]
    8.times { |i| spare[i] = fill.to_u64! << 32 | fill }
    load_blocks(d, s, m, n, spare.to_unsafe.as(UInt32*))
  end

  side("store", "plain blocks") do
    return store_plain_bits(dst, src, idx, mask) if n < 16
    spare = uninitialized UInt32[16]
    store_blocks(d, s, m, n, spare.to_unsafe)
  end

  {% for op in %w(load store) %}
    @[NoInline]
    def self.{{op.id}}_blocks(d : UInt32*, s : UInt32*, m : UInt8*, n : Int64, spare : UInt32*) : Nil
      tail = Kernels.bits(m, n &- 16, 16_i64)
      left = n &- 16
      last_d, last_s = d + left, s + left
      while left > 16
        bits = SIMD::Unaligned.load(m, UInt32)
        Plain.{{op.id}}_16(d, s, bits)
        Plain.{{op.id}}_16(d + 16, s + 16, bits, 16)
        d += 32
        s += 32
        m += 4
        left &-= 32
      end
      if left > 0
        bits = SIMD::Unaligned.load(m, UInt16).to_u32!
        Plain.{{op.id}}_16(d, s, bits)
      end
      Plain.{{op.id}}_16(last_d, last_s, tail)
    end
  {% end %}

  {% for op in %w(gather scatter) %}
    {% reads = op == "gather" %}
    side({{op}}, "plain blocks") do
      return {{op.id}}_plain_bits(dst, src, idx, mask) if n < 16
      reject(Plain.max(x, m, n), {{(reads ? "src" : "dst").id}}.size)
      {{op.id}}_checked_blocks(d, s, x, m, n, fill)
    end

    # What `plain blocks` does after the index check.
    @[AlwaysInline]
    def self.{{op.id}}_checked_blocks(d : UInt32*, s : UInt32*, x : Int32*, m : UInt8*, n : Int64, fill : UInt32) : Nil
      room = uninitialized UInt8[8]
      aside = Kernels.beside(room.to_unsafe, {{(reads ? "s" : "d").id}})
      {% if reads %}
        Plain.put(aside, fill)
      {% end %}
      {{op.id}}_blocks(d, s, x, m, n, (aside.address &- {{(reads ? "s" : "d").id}}.address).to_i64! >> 2)
    end

    @[NoInline]
    def self.{{op.id}}_blocks(d : UInt32*, s : UInt32*, x : Int32*, m : UInt8*, n : Int64, other : Int64) : Nil
      tail = Kernels.bits(m, n &- 16, 16_i64)
      left = n &- 16
      last, last_x = {{(reads ? "d" : "s").id}} + left, x + left
      while left > 0
        bits = SIMD::Unaligned.load(m, UInt16).to_u32!
        Plain.{{op.id}}_16(d, s, x, bits)
        {{(reads ? "d" : "s").id}} += 16
        x += 16
        m += 2
        left &-= 16
      end
      Plain.{{op.id}}_16({{(reads ? "last, s" : "d, last").id}}, last_x, tail)
    end
  {% end %}

  # --- masked_load
  side("load", "usual") do
    n.to_i32!.times { |i| dst[i] = (mask[i >> 3] >> (i & 7)) & 1 != 0 ? src[i] : fill }
  end
  # One lane at a time, for lengths below a block. It reads a lane before it
  # writes it, so `dst` may be `src`. Filling `dst` first would not allow that.
  side("load", "plain short") do
    Plain.each(m, n) { |i, on| Plain.put(d + i, on ? Plain.get(s + i) : fill) }
  end
  side("load", "plain bits") do
    # Copies before it fills, because `dst` may be `src`.
    Plain.active(m, n) { |i| Plain.put(d + i, Plain.get(s + i)) }
    Plain.active(m, n, 0xff_u8) { |i| Plain.put(d + i, fill) }
  end
  side("load", "plain one*") do
    Plain.each(m, n) do |i, on|
      value = Plain.get(s + i)
      Plain.put(d + i, on ? value : fill)
    end
  end
  side("load", "plain one address") do
    kept = fill
    other = pointerof(kept)
    Plain.each(m, n) { |i, on| Plain.put(d + i, Plain.get(on ? s + i : other)) }
  end
  side("load", "plain eight*") do
    return load_plain_short(dst, src, idx, mask) if n < 8
    Plain.blocks(m, n) do |i, bits|
      eight { v_K = Plain.get(s + i + _K) }
      eight { Plain.put(d + i + _K, bits & (1_u32 << _K) != 0 ? v_K : fill) }
    end
  end
  side("load", "existing*") do
    SIMD.unpack_mask(LANES[0, n], mask)
    Generated.pick(input: src, src_mask: LANES[0, n], dst: dst, fill: fill)
  end
  c_side("load", "c if", c_load_if)
  c_side("load", "c flags", c_load_flags)

  # --- masked_store
  side("store", "usual") do
    n.to_i32!.times { |i| dst[i] = src[i] if (mask[i >> 3] >> (i & 7)) & 1 != 0 }
  end
  side("store", "plain bits") do
    Plain.active(m, n) { |i| Plain.put(d + i, Plain.get(s + i)) }
  end
  side("store", "plain one address") do
    kept = fill
    other = pointerof(kept)
    Plain.each(m, n) { |i, on| Plain.put(on ? d + i : other, Plain.get(s + i)) }
  end
  side("store", "existing") do
    active = SIMD.compress(VALUES[0, n], src, mask)
    SIMD.compress(PLACES[0, n], COUNT[0, n], mask)
    SIMD.scatter(dst, VALUES[0, active], PLACES[0, active])
  end
  c_side("store", "c if", c_store_if)
  c_side("store", "c flags", c_store_flags)

  # --- gather
  side("gather", "usual") do
    n.to_i32!.times { |i| dst[i] = (mask[i >> 3] >> (i & 7)) & 1 != 0 ? src[idx[i]] : fill }
  end
  side("gather", "plain bits") do
    reject(Plain.max(x, m, n), src.size)
    n.times { |i| Plain.put(d + i, fill) }
    Plain.active(m, n) { |i| Plain.put(d + i, Plain.get(s + Plain.get(x + i, Int32).to_u32!)) }
  end
  side("gather", "plain one address") do
    reject(Plain.max(x, m, n), src.size)
    kept = fill
    other = pointerof(kept)
    Plain.each(m, n) do |i, on|
      at = Plain.get(x + i, Int32).to_u32!
      Plain.put(d + i, Plain.get(on ? s + at : other))
    end
  end
  side("gather", "plain eight*") do
    return gather_plain_bits(dst, src, idx, mask) if n < 8 || src.empty?
    reject(Plain.max(x, m, n), src.size)
    Plain.blocks(m, n) do |i, bits|
      eight do
        x_K = Plain.get(x + i + _K, Int32).to_u32! & Plain.ones(bits, _K).to_u32!
        v_K = Plain.get(s + x_K)
      end
      eight { Plain.put(d + i + _K, bits & (1_u32 << _K) != 0 ? v_K : fill) }
    end
  end
  side("gather", "existing*") do
    return gather_plain_bits(dst, src, idx, mask) if src.empty?
    SIMD.unpack_mask(LANES[0, n], mask)
    Generated.clear_off(input: idx, src_mask: LANES[0, n], dst: PLACES[0, n])
    begin
      SIMD.gather(VALUES[0, n], src, PLACES[0, n])
    rescue ArgumentError
      return false
    end
    Generated.pick(input: VALUES[0, n], src_mask: LANES[0, n], dst: dst, fill: fill)
  end
  c_side("gather", "c if", c_gather_if)
  c_side("gather", "c flags", c_gather_flags)

  # --- scatter
  side("scatter", "usual") do
    n.to_i32!.times { |i| dst[idx[i]] = src[i] if (mask[i >> 3] >> (i & 7)) & 1 != 0 }
  end
  side("scatter", "plain bits") do
    reject(Plain.max(x, m, n), dst.size)
    Plain.active(m, n) { |i| Plain.put(d + Plain.get(x + i, Int32).to_u32!, Plain.get(s + i)) }
  end
  side("scatter", "plain one address") do
    reject(Plain.max(x, m, n), dst.size)
    kept = fill
    other = pointerof(kept)
    Plain.each(m, n) do |i, on|
      at = Plain.get(x + i, Int32).to_u32!
      Plain.put(on ? d + at : other, Plain.get(s + i))
    end
  end
  side("scatter", "existing") do
    active = SIMD.compress(VALUES[0, n], src, mask)
    SIMD.compress(PLACES[0, n], idx, mask)
    begin
      SIMD.scatter(dst, VALUES[0, active], PLACES[0, active])
    rescue ArgumentError
      return false
    end
  end
  c_side("scatter", "c if", c_scatter_if)
  c_side("scatter", "c flags", c_scatter_flags)
end

# The public calls. `library` picks the kernel itself, and `library again` is a
# second copy of the caller, to show the noise. The others have a fixed backend.
module Sides
  {% begin %}
  {% fixed = flag?(:x86_64) ? {"library avx2" => "AVX2"} : {"library neon" => "NEON", "library sve" => "SVE"} %}
  {% calls = {"library" => "Auto", "scalar library" => "Scalar"} %}
  {% for name, backend in fixed %}
    {% calls[name] = backend %}
  {% end %}
  {% calls["library again"] = "Auto" %}
  {% for name, backend in calls %}
    {% ready = backend == "SVE" ? "SIMD::CPU.sve?" : "true" %}
    side("load", {{name}}, {{ready.id}}) { SIMD.masked_load(dst, src, mask: mask, fill: fill, backend: SIMD::Backend::{{backend.id}}) }
    side("store", {{name}}, {{ready.id}}) { SIMD.masked_store(dst, src, mask: mask, backend: SIMD::Backend::{{backend.id}}) }
    side("gather", {{name}}, {{ready.id}}) do
      begin
        SIMD.gather(dst, src, idx, mask: mask, fill: fill, backend: SIMD::Backend::{{backend.id}})
      rescue ArgumentError
        return false
      end
    end
    side("scatter", {{name}}, {{ready.id}}) do
      begin
        SIMD.scatter(dst, src, idx, mask: mask, backend: SIMD::Backend::{{backend.id}})
      rescue ArgumentError
        return false
      end
    end
  {% end %}
  {% end %}
end

{% if flag?(:x86_64) %}
  require "./benchmark-masked-x86"
{% else %}
  require "./benchmark-masked-arm"
  {% if flag?(:linux) %}
    require "./benchmark-masked-sve"
  {% end %}
{% end %}

if starts = ENV["SIDES"]?.try(&.split(','))
  Sides::ALL.select! { |side| starts.any? { |start| side.name.starts_with?(start) } }
end

ON = ->(mask : Bytes, i : Int32) { (mask[i >> 3] >> (i & 7)) & 1 != 0 }

# A mask of `n` lanes with the unused bits zero.
def mask_of(n : Int32, & : Int32 -> Bool) : Bytes
  mask = Bytes.new((n + 7) // 8)
  n.times { |i| mask[i >> 3] |= 1_u8 << (i & 7) if yield i }
  mask
end

# The right result, or nil if an active index is bad.
def expected(call : String, dst : Dst, src : Dst, idx : Idx, mask : Bytes) : Dst?
  result = dst.dup
  case call
  when "load"  then dst.size.times { |i| result[i] = ON.call(mask, i) ? src[i] : Sides.fill }
  when "store" then dst.size.times { |i| result[i] = src[i] if ON.call(mask, i) }
  when "gather"
    dst.size.times do |i|
      return nil if ON.call(mask, i) && !(0 <= idx[i] < src.size)
      result[i] = ON.call(mask, i) ? src[idx[i]] : Sides.fill
    end
  else
    src.size.times do |i|
      next unless ON.call(mask, i)
      return nil unless 0 <= idx[i] < dst.size
      result[idx[i]] = src[i]
    end
  end
  result
end

# Four readable pages between two that are not.
class Guarded
  PAGE = LibC.sysconf(LibC::SC_PAGESIZE).to_i32
  ROOM = 4 * PAGE

  getter start : UInt8*

  def initialize
    base = LibC.mmap(nil, ROOM + 2 * PAGE, LibC::PROT_READ | LibC::PROT_WRITE, LibC::MAP_PRIVATE | LibC::MAP_ANON, -1, 0).as(UInt8*)
    abort "mmap failed" if base.address == UInt64::MAX
    abort "mprotect failed" unless LibC.mprotect(base, PAGE, LibC::PROT_NONE) == 0
    abort "mprotect failed" unless LibC.mprotect(base + PAGE + ROOM, PAGE, LibC::PROT_NONE) == 0
    @start = base + PAGE
  end

  # `values` against the page after the room, or against the one before it.
  def place(values : Slice(T), at_end : Bool) : Slice(T) forall T
    bytes = values.size * sizeof(T)
    to = Slice(T).new((at_end ? @start + ROOM - bytes : @start).as(T*), values.size)
    values.to_unsafe.as(UInt8*).copy_to(to.to_unsafe.as(UInt8*), bytes)
    to
  end
end

def label(side : Sides::Side, what : String) : String
  "#{side.call}, #{side.name}: #{what}"
end

BAD = {-1, Int32::MIN, Int32::MAX}

# Results at every short length, with every slice against an unreadable page,
# then at odd addresses.
def check_results(random : Random) : Nil
  rooms = Array.new(4) { Guarded.new }
  places = 97
  ((0..70).to_a + [127, 128, 129, 1000]).each do |n|
    masks = [
      mask_of(n) { false }, mask_of(n) { true }, mask_of(n, &.even?), mask_of(n, &.odd?),
      mask_of(n) { |i| i == n // 2 }, mask_of(n) { |i| i != n // 2 },
      mask_of(n) { random.rand(2) == 0 }, mask_of(n) { random.rand(10) == 0 }, mask_of(n) { random.rand(10) != 0 },
    ]
    masks.each_with_index do |mask, kind|
      Sides::ALL.each do |side|
        indexed = side.call.in?("gather", "scatter")
        dst = Dst.new(side.call == "scatter" ? places : n) { |i| 1_000_000_u32 + i }
        src = Dst.new(side.call == "gather" ? places : n) { |i| i.to_u32 &* 2_654_435_761_u32 }
        # An inactive index is always a bad one.
        idx = Idx.new(indexed ? n : 0) { |i| ON.call(mask, i) ? random.rand(places) : random.rand(4) == 0 ? places : BAD.sample(random) }
        want = expected(side.call, dst, src, idx, mask).not_nil!
        {true, false}.each do |at_end|
          got = rooms[0].place(dst, at_end)
          ok = side.run.call(got, rooms[1].place(src, at_end), rooms[2].place(idx, at_end), rooms[3].place(mask, at_end))
          abort label(side, "WRONG at n=#{n} mask=#{kind}") unless ok && got == want
        end
        {1, 2, 7}.each do |odd|
          memory = {dst, src}.map { |values| Dst.new((Bytes.new(values.size * 4 + 16).to_unsafe + odd).as(UInt32*), values.size) }
          dst.each_with_index { |value, i| Plain.put(memory[0].to_unsafe + i, value) }
          src.each_with_index { |value, i| Plain.put(memory[1].to_unsafe + i, value) }
          at = Idx.new((Bytes.new(n * 4 + 16).to_unsafe + odd).as(Int32*), idx.size)
          idx.each_with_index { |value, i| SIMD::Unaligned.store(at.to_unsafe + i, Int32, value) }
          abort label(side, "WRONG at n=#{n} mask=#{kind} odd=#{odd}") unless side.run.call(memory[0], memory[1], at, mask) && want.each_with_index.all? { |value, i| Plain.get(memory[0].to_unsafe + i) == value }
        end
        # The usual loop raises too, but only when it gets there.
        next unless indexed && n <= 129 && kind.in?(1, 2, 3, 6) && side.name != "usual"
        n.times do |i|
          kept = idx[i]
          idx[i] = i % 4 == 3 ? places : BAD[i % 4]
          got = dst.dup
          ok = side.run.call(got, src, idx, mask)
          if ON.call(mask, i)
            abort label(side, "MISSED a bad index at #{i} of #{n}, mask=#{kind}") if ok || got != dst
          elsif !ok || got != want
            abort label(side, "REJECTED an inactive index at #{i} of #{n}, mask=#{kind}")
          end
          idx[i] = kept
        end
      end
    end
  end
end

# An empty indexed slice with nothing active.
def check_empty : Nil
  {8, 9, 16, 40}.each do |n|
    Sides::ALL.each do |side|
      next if side.call.in?("load", "store") || side.name == "usual"
      dst = Dst.new(side.call == "scatter" ? 0 : n, 7_u32)
      src = Dst.new(side.call == "gather" ? 0 : n, 7_u32)
      idx = Idx.new(n, -1)
      abort label(side, "WRONG on an empty slice") unless side.run.call(dst, src, idx, mask_of(n) { false }) && dst.all?(Sides.fill)
      idx[n // 2] = 0
      abort label(side, "ACCEPTED an index into an empty slice") if side.run.call(dst, src, idx, mask_of(n) { |i| i == n // 2 })
    end
  end
end

# The elements that must not be touched are on an unreadable page inside the
# slice: `dst` in store and scatter for all, `src` in load and gather for the
# sides that promise it.
def check_untouched(random : Random) : Nil
  room = Guarded.new
  after = (room.start + Guarded::ROOM).as(UInt32*)
  before = room.start.as(UInt32*)
  (1..70).each do |n|
    (0..{n, 33}.min).each do |edge|
      {true, false}.each do |readable_first|
        # Lanes on the readable side are on or off at random, the others off.
        mask = mask_of(n) { |i| (readable_first ? i < edge : i >= n - edge) && (random.rand(3) > 0) }
        split = Dst.new(readable_first ? after - edge : before - (n - edge), n)
        idx = Idx.new(n) { |i| ON.call(mask, i) ? i : random.rand(n) }
        readable = readable_first ? 0...edge : (n - edge)...n
        Sides::ALL.each do |side|
          readable.each { |i| split[i] = 1_000_u32 + i }
          values = Dst.new(n) { |i| 5_000_u32 + i }
          case side.call
          when "load", "gather"
            next unless side.strict?
            abort label(side, "failed at the page edge") unless side.run.call(values, split, idx, mask)
            n.times { |i| abort label(side, "WRONG at the page edge") unless values[i] == (ON.call(mask, i) ? 1_000_u32 + i : Sides.fill) }
          else
            abort label(side, "failed at the page edge") unless side.run.call(split, values, idx, mask)
            readable.each { |i| abort label(side, "WRONG at the page edge") unless split[i] == (ON.call(mask, i) ? 5_000_u32 : 1_000_u32) + i }
          end
        end
      end
    end
  end
end

# One active lane at a time, reaching elements past 2 and 4 GiB of a slice of
# 8 GiB that is mostly never touched. An index scaled in 32 bits passes every
# other check here.
def check_far : Nil
  bytes = Int32::MAX.to_u64 * 4 + 8
  flags = LibC::MAP_PRIVATE | LibC::MAP_ANON
  {% if flag?(:linux) %}
    flags |= 0x4000 # MAP_NORESERVE
  {% end %}
  room = LibC.mmap(nil, bytes, LibC::PROT_READ | LibC::PROT_WRITE, flags, -1, 0)
  abort "far indices: no room for 8 GiB of addresses" if room == LibC::MAP_FAILED
  {0, 1, 2, 3}.each do |odd|
    far = Dst.new((room.as(UInt8*) + odd).as(UInt32*), Int32::MAX)
    {8, 9, 16, 17, 33}.each do |n|
      near = Dst.new(n) { |i| 17_u32 + i }
      Sides::ALL.each do |side|
        next if side.call.in?("load", "store") || side.name.starts_with?("usual") || side.name.starts_with?("existing")
        n.times do |lane|
          mask = mask_of(n) { |i| i == lane }
          {1 << 29, (1 << 30) + 1, Int32::MAX - 1}.each do |place|
            idx = Idx.new(n) { |i| i == lane ? place : -1 }
            at = far.to_unsafe + place.to_i64
            if side.call == "gather"
              Plain.put(at, 99_u32)
              got = near.dup
              ok = side.run.call(got, far, idx, mask) && got.each_with_index.all? { |value, i| value == (i == lane ? 99_u32 : Sides.fill) }
            else
              Plain.put(at, 0_u32)
              ok = side.run.call(far, near, idx, mask) && Plain.get(at) == 17_u32 + lane
            end
            abort label(side, "WRONG at index #{place}, lane #{lane} of #{n}, odd=#{odd}") unless ok
          end
        end
      end
    end
  end
  LibC.munmap(room, bytes)
end

# `masked_load` onto its own source, which decision 3 of the plan may allow.
def check_alias(random : Random) : Nil
  (0..70).each do |n|
    {0, 1, 2, 7}.each do |odd|
      both = Dst.new((Bytes.new(n * 4 + 16).to_unsafe + odd).as(UInt32*), n)
      mask = mask_of(n) { random.rand(2) == 0 }
      Sides::ALL.each do |side|
        next if side.call != "load" || side.name.starts_with?("c ")
        n.times { |i| Plain.put(both.to_unsafe + i, 100_u32 + i) }
        side.run.call(both, both, Idx.empty, mask)
        n.times { |i| abort label(side, "WRONG onto itself at n=#{n}") unless Plain.get(both.to_unsafe + i) == (ON.call(mask, i) ? 100_u32 + i : Sides.fill) }
      end
    end
  end
end

def check : Nil
  random = Random.new(3)
  check_results(random)
  check_empty
  check_untouched(random)
  check_far
  check_alias(random)
  Sides::ALL.group_by(&.call).each { |call, sides| puts "check passed: #{call}: #{sides.map(&.name).join(", ")}" }
end

{% if flag?(:darwin) && flag?(:aarch64) %}
  lib Counters
    fun proc_pid_rusage(pid : Int32, flavor : Int32, buffer : UInt64*) : Int32
  end

  # Cycles the block took, or nil if macOS moved it between kinds of core.
  # From tools/benchmark-versus-C.cr.
  def cycles(& : ->) : {Float64, String}?
    before = StaticArray(UInt64, 64).new(0_u64)
    after = before
    Counters.proc_pid_rusage(Process.pid.to_i32, 6, before)
    yield
    Counters.proc_pid_rusage(Process.pid.to_i32, 6, after)
    instructions, cycles, fast = {31, 32, 40}.map { |field| (after[field] - before[field]).to_f }
    return {cycles, "slower"} if fast == 0
    {cycles, "fast"} if fast > 0.98 * instructions
  end
{% end %}

def nanoseconds(& : ->) : Float64
  start = Time.instant
  yield
  (Time.instant - start).total_nanoseconds
end

KINDS = {"10%", "50%", "90%", "runs", "all on", "all off"}
POOL  = 1 << 20

# Masks of `n` lanes, one after the other, 1 MiB of them.
def mask_pool(kind : String, n : Int32, random : Random) : Bytes
  size = (n + 7) // 8
  spare = n % 8 == 0 ? 0xff_u8 : (1_u8 << (n % 8)) &- 1
  on, left = false, 0
  share = kind.ends_with?('%') ? kind.rchop.to_i : 0
  pool = Bytes.new(POOL // size * size) do
    case kind
    when "all on"  then 0xff_u8
    when "all off" then 0_u8
    when "50%"     then random.rand(256).to_u8
    when "runs"
      (0...8).reduce(0_u8) do |byte, bit|
        on, left = !on, random.rand(1..128) if left == 0
        left -= 1
        on ? byte | 1_u8 << bit : byte
      end
    else (0...8).reduce(0_u8) { |byte, bit| random.rand(100) < share ? byte | 1_u8 << bit : byte }
    end
  end
  (size - 1).step(to: pool.size - 1, by: size) { |last| pool[last] &= spare }
  pool
end

def time_all : Nil
  random = Random.new(9)
  # With CYCLES=fast or CYCLES=slower, cycles on that kind of core only.
  wanted = ENV["CYCLES"]?
  src = Dst.new(262_144) { |i| i.to_u32 &* 2_654_435_761_u32 }
  dst = Dst.new(262_144)
  indices = {1024, 262_144}.map { |elements| {elements, Idx.new(1 << 16) { random.rand(elements) }} }.to_h
  shapes = [] of {Int32, String, Int32}
  {64, 1000}.each { |n| KINDS.each { |kind| shapes << {n, kind, 1024} } }
  {1, 4, 8, 12, 16, 24, 31, 32, 48, 256, 4096, -31}.each { |n| shapes << {n, "50%", 1024} }
  {"10%", "50%", "90%"}.each { |kind| shapes << {1000, kind, 262_144} }
  only = ENV["ONLY"]?
  puts "call\telements\tcount\tmask\tside\tcore\tvalue"
  shapes.each do |(n, kind, elements)|
    lanes = n.abs
    # -31 stands for 1 to 31 lanes, in random order.
    pool = n > 0 ? mask_pool(kind, n, random) : Bytes.empty
    masks = n > 0 ? [] of Bytes : (1..31).map { |count| mask_pool(kind, count, random)[0, 32_768 // ((count + 7) // 8) * ((count + 7) // 8)] }
    counts = Array.new(1024) { random.rand(1..31) }
    cursors = Array.new(32, 0)
    size = (lanes + 7) // 8
    idx = indices[elements]
    {"load", "store", "gather", "scatter"}.each do |call|
      next if only && only != call
      next if elements != 1024 && call.in?("load", "store")
      sides = Sides::ALL.select { |side| side.call == call }
      place = turn = at = 0
      time = ->(side : Sides::Side, repeats : Int32) do
        repeats.times do
          count = lanes
          if n > 0
            mask = pool[place, size]
            place += size
            place = 0 if place == pool.size
          else
            count = counts.unsafe_fetch(turn & 1023)
            turn &+= 1
            from = masks.unsafe_fetch(count - 1)
            width = (count + 7) // 8
            place = cursors.unsafe_fetch(count)
            mask = from[place, width]
            cursors.unsafe_put(count, place + width == from.size ? 0 : place + width)
          end
          case call
          when "gather"  then side.run.call(dst[0, count], src[0, elements], idx[at, count], mask)
          when "scatter" then side.run.call(dst[0, elements], src[0, count], idx[at, count], mask)
          else                side.run.call(dst[0, count], src[0, count], idx[0, 0], mask)
          end
          at += count
          at = 0 if at > idx.size - lanes
        end
      end
      repeats = sides.map do |side|
        count = 8
        while nanoseconds { time.call(side, count) } < 100_000
          count *= 2
        end
        count
      end
      samples = sides.map { [] of Float64 }
      # Alternate the sides, so that a slow moment reaches all of them. A sample
      # that macOS ran on the other kind of core is taken again.
      20_000.times do
        break if samples.all? { |values| values.size == 15 }
        sides.each_with_index do |side, i|
          next if samples[i].size == 15
          {% if flag?(:darwin) && flag?(:aarch64) %}
            if wanted
              cycles { time.call(side, repeats[i]) }.try { |(value, core)| samples[i] << value / repeats[i] if core == wanted }
              next
            end
          {% end %}
          samples[i] << nanoseconds { time.call(side, repeats[i]) } / repeats[i]
        end
      end
      sides.each_with_index do |side, i|
        abort label(side, "too few samples on the #{wanted} cores") unless samples[i].size == 15
        puts "#{call}\t#{elements}\t#{n}\t#{kind}\t#{side.name}\t#{wanted || "any"}\t#{samples[i].sort![7].round(2)}"
      end
    end
  end
end

case ARGV[0]?
when "check" then check
when "machine"
  puts "features: #{SIMD::CPU.features}"
  {% if flag?(:aarch64) && flag?(:linux) %}
    puts "SVE vectors: #{Kernels.sve_bits} bits" if SIMD::CPU.sve?
  {% end %}
else time_all
end
