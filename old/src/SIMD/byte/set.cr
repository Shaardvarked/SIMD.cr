module SIMD
  # A set of bytes prepared for repeated `SIMD.find_any_of` searches. It
  # stores a 256-bit membership bitmap and the first 16 distinct bytes.
  # For 1 to 255 distinct bytes it also prepares two 16-byte nibble tables.
  # Searches use the distinct count even for short inputs with duplicates.
  #
  # ```
  # delimiters = SIMD::Byte::Set.new(",;\t\n")
  # SIMD.find_any_of("key=value;next", delimiters) # => 9
  # delimiters.size                                # => 4
  # delimiters.includes?('\t'.ord.to_u8)           # => true
  # ```
  #
  # The bytes of a `String` are its raw UTF-8 bytes (`String#to_slice`), each a
  # member on its own. A set is immutable.
  class Byte::Set
    # The number of distinct bytes in the set, 0 to 256.
    getter size : Int32

    @bitmap = StaticArray(UInt64, 4).new(0_u64)
    @uniq = StaticArray(UInt8, 16).new(0_u8)
    # The nibble tables: 16 entries for a byte's low four bits, then 16 for its
    # high four.
    @tables = StaticArray(UInt8, 32).new(0_u8)

    # :nodoc: The bytes from which `Auto` searches with AVX-512's `vpermb` for a list of
    # needles. A prepared set uses it from one byte.
    AVX512_MIN = 64

    # The bytes from which SVE2's `MATCH`, which holds 16 members, is faster than
    # the tables. From 128 to 159 it takes 0.78 to 0.92 of their time on Neoverse N2
    # and 0.63 to 0.74 on V3. At 127 bytes N2 is 3 to 10% faster with the tables.
    private SVE2_MIN = 128

    # :nodoc: Whether a byte is in the set exactly when its two table entries
    # share a bit, so that a match needs no check against the bitmap.
    getter? exact = false

    # :nodoc: The longest input that `Auto` searches with the tables alone, or 0 if
    # they are not exact or AVX-512 is faster at every length.
    getter exact_limit = 0

    # :nodoc: `Auto` calls the AVX-512 search for an input longer than this.
    getter avx512_over = Int32::MAX

    # :nodoc: On x86-64 `Auto` compares an input longer than this with each member of a set of
    # one to three, except for a set of two where `compare_two_over` says when.
    getter compare_over = Int32::MAX

    # :nodoc: With AVX-512 `Auto` compares an input longer than this with both members of a set of
    # two. From 257 to 1,023 bytes that takes 0.65 to 0.90 of the table's time when the length is
    # new, and up to 1.14 on Zen 5 when 700 or 1,024 bytes keep repeating.
    getter compare_two_over = Int32::MAX

    # :nodoc: The longest input that `Auto` searches with AVX-512 in the caller, or 0.
    getter avx512_short_max = 0

    # A set of the distinct bytes of `bytes`.
    def initialize(bytes : Bytes)
      @size = Byte::Set.build_bitmap(bytes, pointerof(@bitmap).as(UInt64*), pointerof(@uniq).as(UInt8*))
      return if @size == 0 || @size == 256
      # SVE2's `MATCH` reads all 16 entries, so the last member fills the rest.
      (@size...16).each { |i| uniq_ptr[i] = uniq_ptr[@size - 1] }
      if CPU.avx512_sets?
        @avx512_short_max = 128
        @avx512_over = 128 if @size > 1
      end
      case {@size, CPU.avx512_sets?}
      when {1, true}              then @compare_over = 128
      when {1, false}, {2, false} then @compare_over = 256
      when {3, false}             then @compare_over = 512
      when {2, true}              then @compare_two_over = 256
      end
      if Byte::Set.build_exact_nibbles(bitmap_ptr, lo_ptr, hi_ptr)
        @exact = true
        @exact_limit = longest_table_search
      else
        Byte::Set.build_nibbles(@size, uniq_ptr, bytes, lo_ptr, hi_ptr)
      end
    end

    # Which search is fastest depends on the CPU and on the number of members, both
    # known here. A search then compares its length with one value.
    private def longest_table_search : Int32
      {% if flag?(:x86_64) %}
        return 0 if CPU.avx512_sets?
        # `find_byte`, `find_any2` and `find_any3` compare with each member, which
        # takes less per byte and more per call. On Zen 3 three members took 7.4 ns
        # with the tables and 11.8 without at 160 bytes, and 25 either way at 1,024.
        case @size
        when 1, 2 then 256
        when 3    then 512
        else           Int32::MAX
        end
      {% else %}
        return 128 if @size <= 2
        @size <= 16 && CPU.sve2? ? SVE2_MIN - 1 : Int32::MAX
      {% end %}
    end

    # A set of the distinct raw UTF-8 bytes of `string`.
    def self.new(string : String) : self
      new(string.to_slice)
    end

    # Whether the set holds no byte.
    def empty? : Bool
      @size == 0
    end

    # Whether `byte` is in the set.
    def includes?(byte : UInt8) : Bool
      (@bitmap.unsafe_fetch((byte >> 6).to_i32) & (1_u64 << (byte & 63))) != 0_u64
    end

    # :nodoc:
    def bitmap_ptr : Pointer(UInt64)
      pointerof(@bitmap).as(UInt64*)
    end

    # :nodoc:
    def uniq_ptr : Pointer(UInt8)
      pointerof(@uniq).as(UInt8*)
    end

    # :nodoc: The table for a byte's low four bits, with the one for its high
    # four right after it.
    def lo_ptr : Pointer(UInt8)
      pointerof(@tables).as(UInt8*)
    end

    # :nodoc:
    def hi_ptr : Pointer(UInt8)
      lo_ptr + 16
    end

    # :nodoc: Sets a bit in the zeroed 256-bit `bitmap` for each byte of
    # `bytes`, writes the first 16 distinct bytes to `uniq` in the order they
    # first occur, and returns the number of distinct bytes.
    @[AlwaysInline]
    def self.build_bitmap(bytes : Bytes, bitmap : Pointer(UInt64), uniq : Pointer(UInt8)) : Int32
      count = 0
      bytes.each do |b|
        word = (b >> 6).to_i32
        bit = 1_u64 << (b & 63)
        if (bitmap[word] & bit) == 0_u64
          bitmap[word] |= bit
          uniq[count] = b if count < 16
          count += 1
        end
      end
      count
    end

    # :nodoc: Fills the zeroed nibble tables so that a byte is in the set whose
    # membership `bitmap` is given exactly when its two entries share a bit, or
    # returns `false` and leaves them zeroed. High nibbles that occur with the
    # same low nibbles share a bit, so only a set with more than eight different
    # groups fails: `A` to `Z` needs two, and up to eight bytes always fit.
    def self.build_exact_nibbles(bitmap : Pointer(UInt64), lo : Pointer(UInt8), hi : Pointer(UInt8)) : Bool
      groups = StaticArray(UInt16, 8).new(0_u16)
      count = 0
      16.times do |high|
        lows = (bitmap[high >> 2] >> ((high & 3) << 4)).to_u16!
        next if lows == 0
        group = groups.index(lows) || count
        if group == 8
          lo.clear(16)
          hi.clear(16)
          return false
        end
        if group == count
          groups[group] = lows
          count += 1
          16.times { |low| lo[low] |= 1_u8 << group if lows.bit(low) == 1 }
        end
        hi[high] = 1_u8 << group
      end
      true
    end

    # :nodoc: Fills the zeroed nibble tables `lo` (indexed by a byte's low four
    # bits) and `hi` (by its high four) for a set of `count` distinct bytes,
    # 1 to 255; any other count leaves them zero, as no nibble kernel runs.
    # Up to eight bytes, byte k of `uniq` sets bit k of its two entries, and a
    # byte is in the set exactly when its entries share a bit. From nine, each
    # byte of `bytes` (the bytes the set was built from) sets bit
    # `(b >> 4) & 7`, and a byte whose entries share a bit is a candidate the
    # kernels check against the bitmap.
    @[AlwaysInline]
    def self.build_nibbles(count : Int32, uniq : Pointer(UInt8), bytes : Bytes, lo : Pointer(UInt8), hi : Pointer(UInt8)) : Nil
      return if count < 1 || count > 255
      if count <= 8
        count.times do |k|
          b = uniq[k]
          bit = 1_u8 << k
          lo[b & 0x0F] |= bit
          hi[b >> 4] |= bit
        end
        return
      end
      bytes.each do |b|
        bit = 1_u8 << ((b >> 4) & 7)
        lo[b & 0x0F] |= bit
        hi[b >> 4] |= bit
      end
    end
  end
end
