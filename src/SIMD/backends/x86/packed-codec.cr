# Native production of compact one-bit-per-element masks. Inputs have
# been checked for canonical lanes by the public SIMD entrypoint. No BMI2,
# POPCNT, SSSE3 or SSE4.1 dependency; a word's two movemask bits are folded
# into one logical bit before writing the packed buffer.

# :nodoc:
module SIMD::X86
end

# :nodoc:
module SIMD::X86::Packed::Codec
  def self.compress_word_movemask(bits : UInt32) : UInt16
    value = bits & 0x55555555_u32
    value = (value | (value >> 1)) & 0x33333333_u32
    value = (value | (value >> 2)) & 0x0f0f0f0f_u32
    value = (value | (value >> 4)) & 0x00ff00ff_u32
    ((value | (value >> 8)) & 0x0000ffff_u32).to_u16
  end
end

module SIMD::X86::SSE2
  def self.pack_mask(dst : Bytes, lanes : Bytes) : Nil
    i = 0
    limit = lanes.size & ~15
    source = lanes.to_unsafe
    while i < limit
      bits = 0_u32
      pointer = source + i
      asm("movdqu ($1), %xmm0\npmovmskb %xmm0, ${0:k}"
              : "=&r"(bits) : "r"(pointer) : "xmm0", "memory" : "volatile")
      dst[i >> 3] = bits.to_u8!
      dst[(i >> 3) + 1] = (bits >> 8).to_u8!
      i += 16
    end
    tail = 0_u8
    while i < lanes.size
      tail |= 1_u8 << (i & 7) if lanes[i] == 0xff_u8
      if (i & 7) == 7
        dst[i >> 3] = tail
        tail = 0_u8
      end
      i += 1
    end
    dst[lanes.size >> 3] = tail if (lanes.size & 7) != 0
  end

  def self.pack_mask_u16(dst : Bytes, lanes : Slice(UInt16)) : Nil
    i = 0
    limit = lanes.size & ~7
    source = lanes.to_unsafe
    while i < limit
      bits = 0_u32
      pointer = source + i
      asm("movdqu ($1), %xmm0\npmovmskb %xmm0, ${0:k}"
              : "=&r"(bits) : "r"(pointer) : "xmm0", "memory" : "volatile")
      dst[i >> 3] = Packed::Codec.compress_word_movemask(bits).to_u8
      i += 8
    end
    tail = 0_u8
    while i < lanes.size
      tail |= 1_u8 << (i & 7) if SIMD::Unaligned.load(source + i, UInt16) == 0xffff_u16
      if (i & 7) == 7
        dst[i >> 3] = tail
        tail = 0_u8
      end
      i += 1
    end
    dst[lanes.size >> 3] = tail if (lanes.size & 7) != 0
  end
end

module SIMD::X86::AVX2
  @[TargetFeature("+avx2")]
  def self.pack_mask(dst : Bytes, lanes : Bytes) : Nil
    i = 0
    limit = lanes.size & ~31
    source = lanes.to_unsafe
    while i < limit
      bits = 0_u32
      pointer = source + i
      asm("vmovdqu ($1), %ymm0\nvpmovmskb %ymm0, ${0:k}"
              : "=&r"(bits) : "r"(pointer) : "ymm0", "memory" : "volatile")
      4.times { |k| dst[(i >> 3) + k] = (bits >> (8 * k)).to_u8! }
      i += 32
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile") if limit > 0
    SIMD::X86.finish_win64_avx
    tail = 0_u8
    while i < lanes.size
      tail |= 1_u8 << (i & 7) if lanes[i] == 0xff_u8
      if (i & 7) == 7
        dst[i >> 3] = tail
        tail = 0_u8
      end
      i += 1
    end
    dst[lanes.size >> 3] = tail if (lanes.size & 7) != 0
  end

  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.pack_mask_u16(dst : Bytes, lanes : Slice(UInt16)) : Nil
    i = 0
    limit = lanes.size & ~15
    source = lanes.to_unsafe
    while i < limit
      bits = 0_u32
      pointer = source + i
      asm("vmovdqu ($1), %ymm0\nvpmovmskb %ymm0, ${0:k}"
              : "=&r"(bits) : "r"(pointer) : "ymm0", "memory" : "volatile")
      packed = Packed::Codec.compress_word_movemask(bits)
      dst[i >> 3] = packed.to_u8!
      dst[(i >> 3) &+ 1] = (packed >> 8).to_u8!
      i &+= 16
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile") if limit > 0
    SIMD::X86.finish_win64_avx
    tail = 0_u8
    while i < lanes.size
      tail |= 1_u8 << (i & 7) if SIMD::Unaligned.load(source + i, UInt16) == 0xffff_u16
      if (i & 7) == 7
        dst[i >> 3] = tail
        tail = 0_u8
      end
      i &+= 1
    end
    dst[lanes.size >> 3] = tail if (lanes.size & 7) != 0
  end
end

# Validate the complete canonical lane mask before packing begins.
# Each vector lane must be zero or all ones. Compare both values at the lane
# width (byte/word), OR their equality masks, and require every bit set.
# The trailing elements remain scalar; no load crosses the caller's slice.
module SIMD::X86::SSE2
  def self.validate_mask_lanes!(lanes : Bytes) : Nil
    i = 0
    limit = lanes.size & ~15
    source = lanes.to_unsafe
    while i < limit
      valid = 0_u32
      pointer = source + i
      asm("movdqu ($1), %xmm0\npxor %xmm1, %xmm1\npcmpeqb %xmm0, %xmm1\npcmpeqb %xmm2, %xmm2\npcmpeqb %xmm0, %xmm2\npor %xmm2, %xmm1\npmovmskb %xmm1, ${0:k}"
              : "=&r"(valid) : "r"(pointer) : "xmm0", "xmm1", "xmm2", "memory" : "volatile")
      raise ArgumentError.new("noncanonical lane mask") unless valid == 0xffff_u32
      i += 16
    end
    while i < lanes.size
      value = lanes[i]
      raise ArgumentError.new("noncanonical lane mask") unless value == 0_u8 || value == 0xff_u8
      i += 1
    end
  end

  def self.validate_mask_lanes!(lanes : Slice(UInt16)) : Nil
    i = 0
    limit = lanes.size & ~7
    source = lanes.to_unsafe
    while i < limit
      valid = 0_u32
      pointer = source + i
      asm("movdqu ($1), %xmm0\npxor %xmm1, %xmm1\npcmpeqw %xmm0, %xmm1\npcmpeqw %xmm2, %xmm2\npcmpeqw %xmm0, %xmm2\npor %xmm2, %xmm1\npmovmskb %xmm1, ${0:k}"
              : "=&r"(valid) : "r"(pointer) : "xmm0", "xmm1", "xmm2", "memory" : "volatile")
      raise ArgumentError.new("noncanonical lane mask") unless valid == 0xffff_u32
      i += 8
    end
    while i < lanes.size
      value = SIMD::Unaligned.load(source + i, UInt16)
      raise ArgumentError.new("noncanonical lane mask") unless value == 0_u16 || value == 0xffff_u16
      i += 1
    end
  end
end

module SIMD::X86::AVX2
  @[TargetFeature("+avx2")]
  def self.validate_mask_lanes!(lanes : Bytes) : Nil
    i = 0
    limit = lanes.size & ~31
    source = lanes.to_unsafe
    while i < limit
      valid = 0_u32
      pointer = source + i
      asm("vmovdqu ($1), %ymm0\nvpxor %ymm1, %ymm1, %ymm1\nvpcmpeqb %ymm0, %ymm1, %ymm1\nvpcmpeqb %ymm2, %ymm2, %ymm2\nvpcmpeqb %ymm0, %ymm2, %ymm2\nvpor %ymm2, %ymm1, %ymm1\nvpmovmskb %ymm1, ${0:k}"
              : "=&r"(valid) : "r"(pointer) : "ymm0", "ymm1", "ymm2", "memory" : "volatile")
      if valid != 0xffffffff_u32
        asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
        SIMD::X86.finish_win64_avx
        raise ArgumentError.new("noncanonical lane mask")
      end
      i += 32
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile") if limit > 0
    SIMD::X86.finish_win64_avx
    while i < lanes.size
      value = lanes[i]
      raise ArgumentError.new("noncanonical lane mask") unless value == 0_u8 || value == 0xff_u8
      i += 1
    end
  end

  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.validate_mask_lanes!(lanes : Slice(UInt16)) : Nil
    i = 0
    limit = lanes.size & ~15
    source = lanes.to_unsafe
    while i < limit
      valid = 0_u32
      pointer = source + i
      asm("vmovdqu ($1), %ymm0\nvpxor %ymm1, %ymm1, %ymm1\nvpcmpeqw %ymm0, %ymm1, %ymm1\nvpcmpeqw %ymm2, %ymm2, %ymm2\nvpcmpeqw %ymm0, %ymm2, %ymm2\nvpor %ymm2, %ymm1, %ymm1\nvpmovmskb %ymm1, ${0:k}"
              : "=&r"(valid) : "r"(pointer) : "ymm0", "ymm1", "ymm2", "memory" : "volatile")
      if valid != 0xffffffff_u32
        asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
        SIMD::X86.finish_win64_avx
        raise ArgumentError.new("noncanonical lane mask")
      end
      i += 16
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile") if limit > 0
    SIMD::X86.finish_win64_avx
    while i < lanes.size
      value = SIMD::Unaligned.load(source + i, UInt16)
      raise ArgumentError.new("noncanonical lane mask") unless value == 0_u16 || value == 0xffff_u16
      i += 1
    end
  end
end
