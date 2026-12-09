module SIMD
  # A set of bytes prepared for repeated `SIMD.find_any_of` searches. Building
  # it does the work `find_any_of(haystack, needles)` repeats on every call:
  # the distinct bytes, a 256-bit membership bitmap and, for five or more
  # distinct bytes, the two 16-byte nibble tables its kernels read. A scanner
  # that looks for the same bytes many times builds the set once.
  #
  # ```
  # delimiters = SIMD::ByteSet.new(",;\t\n")
  # SIMD.find_any_of("key=value;next", delimiters) # => 9
  # delimiters.size                                # => 4
  # delimiters.includes?('\t'.ord.to_u8)           # => true
  # ```
  #
  # The bytes of a `String` are its raw UTF-8 bytes (`String#to_slice`), each a
  # member on its own. A set is immutable.
  class ByteSet
    # The number of distinct bytes in the set, 0 to 256.
    getter size : Int32

    @bitmap = StaticArray(UInt64, 4).new(0_u64)
    @uniq = StaticArray(UInt8, 16).new(0_u8)
    @lo = StaticArray(UInt8, 16).new(0_u8)
    @hi = StaticArray(UInt8, 16).new(0_u8)

    # A set of the distinct bytes of `bytes`.
    def initialize(bytes : Bytes)
      @size = ByteSet.build_bitmap(bytes, pointerof(@bitmap).as(UInt64*), pointerof(@uniq).as(UInt8*))
      ByteSet.build_nibbles(@size, pointerof(@uniq).as(UInt8*), bytes, pointerof(@lo).as(UInt8*), pointerof(@hi).as(UInt8*))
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

    # :nodoc:
    def lo_ptr : Pointer(UInt8)
      pointerof(@lo).as(UInt8*)
    end

    # :nodoc:
    def hi_ptr : Pointer(UInt8)
      pointerof(@hi).as(UInt8*)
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

    # :nodoc: Fills the zeroed nibble tables `lo` (indexed by a byte's low four
    # bits) and `hi` (by its high four) for a set of `count` distinct bytes,
    # 5 to 255; any other count leaves them zero, as no nibble kernel runs.
    # Up to eight bytes, byte k of `uniq` sets bit k of its two entries, and a
    # byte is in the set exactly when its entries share a bit. From nine, each
    # byte of `bytes` (the bytes the set was built from) sets bit
    # `(b >> 4) & 7`, and a byte whose entries share a bit is a candidate the
    # kernels check against the bitmap.
    @[AlwaysInline]
    def self.build_nibbles(count : Int32, uniq : Pointer(UInt8), bytes : Bytes, lo : Pointer(UInt8), hi : Pointer(UInt8)) : Nil
      return if count < 5 || count > 255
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
