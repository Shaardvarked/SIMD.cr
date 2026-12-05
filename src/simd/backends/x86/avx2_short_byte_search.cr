# P04-B bounded two-load 32..63 byte AVX2 kernels. Two overlapping full
# vectors cover the slice without crossing its bounds. The second search
# only contributes after the first has no hit; count masks overlap exactly.

{% if flag?(:x86_64) %}
  module SIMD::X86::AVX2
    @[TargetFeature("+avx2")]
    private def self.short_find_any3(input : Bytes, first : UInt8, second : UInt8, third : UInt8) : Int32?
      raise ArgumentError.new("short AVX2 length") unless input.size >= 32 && input.size <= 63
      base = input.to_unsafe
      tail = (input.size - 32).to_u64
      first_bits = 0_u32
      second_bits = 0_u32
      asm("vmovq $4, %xmm1
           vpbroadcastb %xmm1, %ymm1
           vmovq $5, %xmm2
           vpbroadcastb %xmm2, %ymm2
           vmovq $6, %xmm3
           vpbroadcastb %xmm3, %ymm3
           vmovdqu ($2), %ymm0
           vpcmpeqb %ymm1, %ymm0, %ymm4
           vpcmpeqb %ymm2, %ymm0, %ymm5
           vpcmpeqb %ymm3, %ymm0, %ymm6
           vpor %ymm4, %ymm5, %ymm4
           vpor %ymm4, %ymm6, %ymm4
           vpmovmskb %ymm4, $0
           vmovdqu ($2,$3), %ymm0
           vpcmpeqb %ymm1, %ymm0, %ymm4
           vpcmpeqb %ymm2, %ymm0, %ymm5
           vpcmpeqb %ymm3, %ymm0, %ymm6
           vpor %ymm4, %ymm5, %ymm4
           vpor %ymm4, %ymm6, %ymm4
           vpmovmskb %ymm4, $1"
              : "=&r"(first_bits), "=&r"(second_bits)
              : "r"(base), "r"(tail), "r"(first.to_u64), "r"(second.to_u64), "r"(third.to_u64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "memory"
              : "volatile")
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      return first_bits.trailing_zeros_count if first_bits != 0_u32
      return tail.to_i + second_bits.trailing_zeros_count if second_bits != 0_u32
      nil
    end

    @[TargetFeature("+avx2,+popcnt")]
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
      overlap = 64 - input.size
      (first_bits.popcount + (second_bits & (UInt32::MAX << overlap)).popcount).to_i
    end
  end
{% end %}
