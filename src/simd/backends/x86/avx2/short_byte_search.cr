# Bounded two-load 32..63 byte AVX2 count: two overlapping full vectors
# cover the slice without crossing its bounds, and the second vector's mask
# drops the bytes the first already counted. (The find kernels cover 32 to 63
# bytes the same way inside their own asm; see AVX2.find_byte.)

{% if flag?(:x86_64) %}
  module SIMD::X86::AVX2
    @[TargetFeature("+avx2,+popcnt", cpu: "x86-64")]
    private def self.short_count_byte_popcnt(input : Bytes, needle : UInt8) : Int32
      raise ArgumentError.new("short AVX2 length") unless input.size >= 32 && input.size <= 63
      base = input.to_unsafe
      tail = (input.size - 32).to_u64
      first_bits = 0_u32
      second_bits = 0_u32
      asm("vmovq $4, %xmm1
           vpbroadcastb %xmm1, %ymm1
           vmovdqu ($2), %ymm0
           vpcmpeqb %ymm1, %ymm0, %ymm0
           vpmovmskb %ymm0, $0
           vmovdqu ($2,$3), %ymm0
           vpcmpeqb %ymm1, %ymm0, %ymm0
           vpmovmskb %ymm0, $1"
              : "=&r"(first_bits), "=&r"(second_bits)
              : "r"(base), "r"(tail), "r"(needle.to_u64)
              : "ymm0", "ymm1", "memory"
              : "volatile")
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      SIMD::X86.finish_win64_avx
      overlap = 64 - input.size
      (first_bits.popcount + (second_bits & (UInt32::MAX << overlap)).popcount).to_i
    end
  end
{% end %}
