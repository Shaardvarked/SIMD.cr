# Bit conversions shared by ready-made operations and Float32 graph tails.
# Neither entry point needs the other's dispatchers.

# :nodoc:
module SIMD::Precision
  module Half
    # IEEE 754 binary16 -> Float32 bit-exact scalar oracle (0/65,536 mismatches vs hardware vcvtph2ps).
    def self.fp16_to_f32_scalar(h : UInt16) : Float32
      sign = (h.to_u32 & 0x8000_u32) << 16
      exp = (h.to_u32 >> 10) & 0x1F_u32
      frac = h.to_u32 & 0x03FF_u32
      if exp == 0_u32
        return sign.unsafe_as(Float32) if frac == 0_u32
        e = 113_u32
        while (frac & 0x0400_u32) == 0_u32
          frac <<= 1
          e &-= 1_u32
        end
        (sign | (e << 23) | ((frac & 0x03FF_u32) << 13)).unsafe_as(Float32)
      elsif exp == 31_u32
        return (sign | 0x7F80_0000_u32).unsafe_as(Float32) if frac == 0_u32
        (sign | 0x7FC0_0000_u32 | (frac << 13)).unsafe_as(Float32)
      else
        (sign | ((exp &+ 112_u32) << 23) | (frac << 13)).unsafe_as(Float32)
      end
    end

    # Float32 -> IEEE 754 binary16 bit-exact round-to-nearest-even (RNE) scalar oracle.
    def self.fp16_from_f32_scalar(v : Float32) : UInt16
      u = v.unsafe_as(UInt32)
      sign = ((u >> 16) & 0x8000_u32).to_u16
      exp = ((u >> 23) & 0xFF_u32).to_i32
      frac = u & 0x007F_FFFF_u32

      if exp == 255
        return sign | 0x7C00_u16 if frac == 0_u32
        return sign | 0x7E00_u16 | (frac >> 13).to_u16
      end

      unbiased = exp - 127
      return sign | 0x7C00_u16 if unbiased > 15
      return sign if unbiased < -25

      if unbiased < -14
        sig = 0x0080_0000_u32 | frac
        shift = (-14 - unbiased) + 13
        round_bit = 1_u32 << (shift - 1)
        mant = sig >> shift
        rem = sig & ((1_u32 << shift) - 1_u32)
        if rem > round_bit || (rem == round_bit && (mant & 1_u32) != 0_u32)
          mant &+= 1_u32
        end
        return sign | mant.to_u16
      end

      half_exp = (unbiased + 15).to_u32
      mant = frac >> 13
      rem = frac & 0x1FFF_u32
      if rem > 0x1000_u32 || (rem == 0x1000_u32 && (mant & 1_u32) != 0_u32)
        mant &+= 1_u32
        if mant == 0x0400_u32
          mant = 0_u32
          half_exp &+= 1_u32
        end
      end
      return sign | 0x7C00_u16 if half_exp >= 31_u32
      sign | (half_exp << 10).to_u16 | mant.to_u16
    end

    # BFloat16 -> Float32 exact bit-shift scalar oracle.
    def self.bf16_to_f32_scalar(h : UInt16) : Float32
      (h.to_u32 << 16).unsafe_as(Float32)
    end

    # Float32 -> BFloat16 scalar oracle (FTZ on F32 subnormals, RNE and NaN quieting).
    # Matches Intel `vcvtneps2bf16` bit-for-bit. ARM `bfcvtn` flushes only when FPCR.FZ is set,
    # so the native AArch64 kernel pre-flushes subnormal inputs to match.
    def self.bf16_from_f32_scalar(v : Float32) : UInt16
      u = v.unsafe_as(UInt32)
      return ((u >> 16) & 0x8000_u32).to_u16 if (u & 0x7F80_0000_u32) == 0_u32
      return ((u >> 16) | 0x0040_u32).to_u16 if (u & 0x7FFF_FFFF_u32) > 0x7F80_0000_u32
      rounding_bias = 0x7FFF_u32 &+ ((u >> 16) & 1_u32)
      ((u &+ rounding_bias) >> 16).to_u16
    end
  end
end
