module SIMD::X86::AVX2
  macro variable_shift(name, type, opcode)
    @[TargetFeature("+avx2")]
    def self.{{name.id}}(dst : Slice({{type}}), input : Slice({{type}}), counts : Slice(UInt32)) : Nil
      dest = dst.to_unsafe
      source = input.to_unsafe
      shifts = counts.to_unsafe
      # The ASM offset is bytes. Consuming its early-clobber output also ties
      # the scalar remainder to the exact number of blocks actually processed.
      stop = (dst.size.to_i64 & ~7_i64) * 4
      done = 0_i64
      asm("xorq $0, $0
           testq $4, $4
           jz 2f
           1:
           vmovdqu ($2,$0), %ymm0
           vmovdqu ($3,$0), %ymm1
           {{opcode.id}} %ymm1, %ymm0, %ymm0
           vmovdqu %ymm0, ($1,$0)
           addq $$32, $0
           cmpq $4, $0
           jb 1b
           2:
           vzeroupper"
          : "=&r"(done) : "r"(dest), "r"(source), "r"(shifts), "r"(stop)
          : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      i = done // 4
      while i < dst.size
        count = shifts[i]
        {% if name.stringify == "shift_right_arithmetic" %}
          dest[i] = source[i] >> (count >= 32 ? 31_u32 : count)
        {% elsif name.stringify == "shift_left" %}
          dest[i] = count >= 32 ? 0_u32 : source[i] << count
        {% else %}
          dest[i] = count >= 32 ? 0_u32 : source[i] >> count
        {% end %}
        i += 1
      end
    end
  end

  variable_shift shift_left, UInt32, vpsllvd
  variable_shift shift_right, UInt32, vpsrlvd
  variable_shift shift_right_arithmetic, Int32, vpsravd
end
