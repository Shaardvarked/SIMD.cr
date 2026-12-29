# x86-64 Base64 kernels in AVX-512/.
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Base64
  # =========================================================================
  # AVX-512VBMI encode (48B -> 64B, exact masked load, single vpermb lookup)
  # =========================================================================

  # Encodes all `n` bytes, at least 1, into `size` characters, which are fewer without padding. 48 bytes make 64
  # characters. The last 1 to 48 bytes go through a masked load and a masked store. Registers 16 and up need no
  # `vzeroupper`.
  @[NoInline]
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  def self.encode_avx512vbmi(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Nil
    tables = urlsafe ? URL_ENCODE_512.to_unsafe : STD_ENCODE_512.to_unsafe
    blocks = (n &- 1).unsafe_div(48_u64)
    last = n &- blocks &* 48
    letters = (last &* 4 &+ 2).unsafe_div(3_u64)
    write = size &- blocks &* 64
    at = 0_u64
    to = 0_u64
    left = 0_u64
    {% begin %}
      {% block = "
           vpermb REG, IDX, REG
           vpmultishiftqb REG, %zmm17, REG
           vpermb %zmm18, REG, REG" %}
      asm({{("
           vmovdqu64 ($7), %zmm16
           vpbroadcastq 128($7), %zmm17
           vmovdqu64 64($7), %zmm18
           subq $$4, $2
           jb 2f
           vmovdqu64 136($7), %zmm19
           1:
           vmovdqu64 ($0), %zmm20
           vmovdqu64 48($0), %zmm21
           vmovdqu64 96($0), %zmm22
           vmovdqu64 128($0), %zmm23" + block.gsub(/REG/, "%zmm20").gsub(/IDX/, "%zmm16") + block.gsub(/REG/, "%zmm21").gsub(/IDX/, "%zmm16") + block.gsub(/REG/, "%zmm22").gsub(/IDX/, "%zmm16") + block.gsub(/REG/, "%zmm23").gsub(/IDX/, "%zmm19") + "
           vmovdqu64 %zmm20, ($1)
           vmovdqu64 %zmm21, 64($1)
           vmovdqu64 %zmm22, 128($1)
           vmovdqu64 %zmm23, 192($1)
           addq $$192, $0
           addq $$256, $1
           subq $$4, $2
           jae 1b
           2:
           addq $$4, $2
           jz 4f
           kmovq $6, %k1
           3:
           vmovdqu8 ($0), %zmm20{%k1}{z}" + block.gsub(/REG/, "%zmm20").gsub(/IDX/, "%zmm16") + "
           vmovdqu64 %zmm20, ($1)
           addq $$48, $0
           addq $$64, $1
           decq $2
           jnz 3b
           4:
           kmovq $3, %k1
           kmovq $4, %k2
           kmovq $5, %k3
           vmovdqu8 ($0), %zmm20{%k1}{z}
           vpbroadcastb 200($7), %zmm21" + block.gsub(/REG/, "%zmm20").gsub(/IDX/, "%zmm16") + "
           vmovdqu8 %zmm20, %zmm21{%k2}
           vmovdqu8 %zmm21, ($1){%k3}").split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(to), "=&r"(left)
              : "r"(UInt64::MAX.unsafe_shr(64_u64 &- last)), "r"(UInt64::MAX.unsafe_shr(64_u64 &- letters)), "r"(UInt64::MAX.unsafe_shr(64_u64 &- write)),
                "r"(0xffff_ffff_ffff_u64), "r"(tables), "0"(src), "1"(dst), "2"(blocks)
              : "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "k1", "k2", "k3", "cc", "memory" : "volatile")
    {% end %}
  end

  # =========================================================================
  # AVX-512VBMI decode (64B -> 48B, vpermi2b + raw bit-7 OR + masked store)
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  def self.decode_avx512vbmi(dst : Pointer(UInt8), src : Pointer(UInt8), full_body_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32, Bool)
    return {0, 0, true} if full_body_len < 64
    limit = (full_body_len - 64).to_i64
    lo_ptr = urlsafe ? DEC_LUT_URL_LO.to_unsafe : DEC_LUT_STD_LO.to_unsafe
    hi_ptr = urlsafe ? DEC_LUT_URL_HI.to_unsafe : DEC_LUT_STD_HI.to_unsafe
    pack_ptr = AVX512_DEC_PACK.to_unsafe
    s_idx = 0_i64
    d_idx = 0_i64
    err = 0_i32
    asm("xorq $0, $0
         xorq $1, $1
         xorl $2, $2
         movabsq $$0x0000FFFFFFFFFFFF, %rax
         kmovq %rax, %k1
         vmovdqu8 ($5), %zmm3
         vmovdqu8 ($6), %zmm4
         vmovdqu8 ($7), %zmm5
         movl $$0x01400140, %eax
         vpbroadcastd %eax, %zmm6
         movl $$0x00011000, %eax
         vpbroadcastd %eax, %zmm7
         1:
         vmovdqu8 ($4, $0), %zmm0
         vmovdqa64 %zmm0, %zmm1
         vpermi2b %zmm4, %zmm3, %zmm1
         vporq %zmm0, %zmm1, %zmm2
         vpmovb2m %zmm2, %k2
         kortestq %k2, %k2
         jnz 2f
         vpmaddubsw %zmm6, %zmm1, %zmm1
         vpmaddwd %zmm7, %zmm1, %zmm1
         vpermb %zmm1, %zmm5, %zmm1
         vmovdqu8 %zmm1, ($3, $1){%k1}
         addq $$64, $0
         addq $$48, $1
         cmpq $8, $0
         jle 1b
         jmp 3f
         2:
         movl $$1, $2
         3:
         vzeroupper"
            : "=&r"(s_idx), "=&r"(d_idx), "=&r"(err)
            : "r"(dst), "r"(src), "r"(lo_ptr), "r"(hi_ptr), "r"(pack_ptr), "r"(limit)
            : "rax", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {s_idx.to_i32, d_idx.to_i32, err == 0}
  end
end
