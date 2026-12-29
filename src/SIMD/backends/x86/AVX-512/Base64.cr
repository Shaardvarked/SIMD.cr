# x86-64 Base64 kernels in AVX-512/.
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Base64
  # Encodes all `n` bytes, at least 1, into `size` characters, which are fewer without padding. The choice by length is
  # part of the caller, so each input costs one call.
  @[AlwaysInline]
  def self.encode_avx512vbmi(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Nil
    tables = urlsafe ? URL_ENCODE_512.to_unsafe : STD_ENCODE_512.to_unsafe
    return encode_to_48_avx512vbmi(dst, src, n, size, tables) if n <= 48
    encode_long_avx512vbmi(dst, src, n, size, tables)
  end

  # Registers 16 and up need no `vzeroupper`.
  @[NoInline]
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  private def self.encode_to_48_avx512vbmi(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, tables : Pointer(UInt8)) : Nil
    letters = (n.to_u32! &* 4 &+ 2).unsafe_div(3_u32).to_u64!
    ones = UInt64::MAX
    {% begin %}
      asm({{"kmovq $2, %k1
           vmovdqu8 ($1), %zmm20{%k1}{z}
           kmovq $3, %k2
           kmovq $4, %k3
           vmovdqu64 ($5), %zmm16
           vpermb %zmm20, %zmm16, %zmm20
           vpbroadcastq 128($5), %zmm17
           vpmultishiftqb %zmm20, %zmm17, %zmm20
           vpbroadcastb 200($5), %zmm21
           vpermb 64($5), %zmm20, %zmm21{%k2}
           vmovdqu8 %zmm21, ($0){%k3}".split("\n").map(&.strip).join("\n")}}
              :: "r"(dst), "r"(src), "r"(ones.unsafe_shr(64_u64 &- n)), "r"(ones.unsafe_shr(64_u64 &- letters)), "r"(ones.unsafe_shr(64_u64 &- size)), "r"(tables)
              : "zmm16", "zmm17", "zmm20", "zmm21", "k1", "k2", "k3", "memory" : "volatile")
    {% end %}
  end

  # 48 bytes make 64 characters. The last 1 to 48 bytes go through a masked load and a masked store.
  @[NoInline]
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  private def self.encode_long_avx512vbmi(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, tables : Pointer(UInt8)) : Nil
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

  # Decodes all `n` characters, at least 2 and without padding, into `size` bytes. False when one is not in the alphabet or
  # the last has bits that no byte takes. What it has written then has no meaning. The choice by length is part of the
  # caller, so each input costs one call.
  @[AlwaysInline]
  def self.decode_avx512vbmi(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Bool
    tables = urlsafe ? URL_DECODE_512.to_unsafe : STD_DECODE_512.to_unsafe
    return decode_to_64_avx512vbmi?(dst, src, n, size, tables) if n <= 64
    decode_long_avx512vbmi?(dst, src, n, size, tables)
  end

  # The masked load leaves "A" after the characters. All bytes past `size` must then be zero.
  @[NoInline]
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  private def self.decode_to_64_avx512vbmi?(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, tables : Pointer(UInt8)) : Bool
    ones = UInt64::MAX
    lack = (0_u64 &- n) & 3
    bad = 0_u64
    over = 0_u64
    {% begin %}
      asm({{"kmovq $4, %k1
           vpbroadcastb 200($7), %zmm22
           vmovdqu8 ($3), %zmm22{%k1}
           vmovdqu64 ($7), %zmm16
           vmovdqa64 %zmm22, %zmm24
           vpermi2b 64($7), %zmm16, %zmm22
           vporq %zmm22, %zmm24, %zmm21
           vpmovb2m %zmm21, %k3
           kmovq %k3, $0
           vpbroadcastd 192($7), %zmm19
           vpbroadcastd 196($7), %zmm20
           vpmaddubsw %zmm19, %zmm22, %zmm22
           vpmaddwd %zmm20, %zmm22, %zmm22
           vmovdqu64 128($7), %zmm18
           vpermb %zmm22, %zmm18, %zmm22
           kmovq $5, %k2
           vmovdqu8 %zmm22, ($2){%k2}
           kmovq $6, %k1
           vptestmb %zmm22, %zmm22, %k2{%k1}
           kmovq %k2, $1".split("\n").map(&.strip).join("\n")}}
              : "=&r"(bad), "=&r"(over)
              : "r"(dst), "r"(src), "r"(ones.unsafe_shr(64_u64 &- n)), "r"(ones.unsafe_shr(64_u64 &- size)), "r"(1_u64.unsafe_shl(lack).&-(1).unsafe_shl(size)), "r"(tables)
              : "zmm16", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm24", "k1", "k2", "k3", "memory" : "volatile")
    {% end %}
    (bad | over) == 0
  end

  # 64 characters make 48 bytes. The last 1 to 64 go through a masked load, which leaves "A" after them, and a masked store.
  @[NoInline]
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  private def self.decode_long_avx512vbmi?(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, tables : Pointer(UInt8)) : Bool
    blocks = (n &- 1).unsafe_shr(6)
    write = size &- blocks &* 48
    lack = (0_u64 &- n) & 3
    at = 0_u64
    to = 0_u64
    left = 0_u64
    bad = 0_u64
    over = 0_u64
    {% begin %}
      {% block = "
           vmovdqa64 REG, %zmm24
           vpermi2b %zmm17, %zmm16, REG
           vpternlogd $$0xfe, REG, %zmm24, %zmm21
           vpmaddubsw %zmm19, REG, REG
           vpmaddwd %zmm20, REG, REG
           vpermb REG, %zmm18, REG" %}
      asm({{("
           vmovdqu64 ($9), %zmm16
           vmovdqu64 64($9), %zmm17
           vmovdqu64 128($9), %zmm18
           vpbroadcastd 192($9), %zmm19
           vpbroadcastd 196($9), %zmm20
           vpxord %xmm21, %xmm21, %xmm21
           kmovq $8, %k3
           subq $$4, $2
           jb 2f
           1:
           vmovdqu64 ($0), %zmm22" + block.gsub(/REG/, "%zmm22") + "
           vmovdqu64 %zmm22, ($1)
           vmovdqu64 64($0), %zmm23" + block.gsub(/REG/, "%zmm23") + "
           vmovdqu64 %zmm23, 48($1)
           vmovdqu64 128($0), %zmm22" + block.gsub(/REG/, "%zmm22") + "
           vmovdqu64 %zmm22, 96($1)
           vmovdqu64 192($0), %zmm23" + block.gsub(/REG/, "%zmm23") + "
           vmovdqu8 %zmm23, 144($1){%k3}
           addq $$256, $0
           addq $$192, $1
           subq $$4, $2
           jae 1b
           2:
           addq $$4, $2
           jz 4f
           3:
           vmovdqu64 ($0), %zmm22" + block.gsub(/REG/, "%zmm22") + "
           vmovdqu8 %zmm22, ($1){%k3}
           addq $$64, $0
           addq $$48, $1
           decq $2
           jnz 3b
           4:
           kmovq $5, %k1
           kmovq $6, %k2
           vpbroadcastb 200($9), %zmm22
           vmovdqu8 ($0), %zmm22{%k1}" + block.gsub(/REG/, "%zmm22") + "
           vmovdqu8 %zmm22, ($1){%k2}
           kmovq $7, %k1
           vptestmb %zmm22, %zmm22, %k2{%k1}
           vpmovb2m %zmm21, %k1
           kmovq %k1, $3
           kmovq %k2, $4").split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(to), "=&r"(left), "=&r"(bad), "=&r"(over)
              : "r"(UInt64::MAX.unsafe_shr(63_u64 &- ((n &- 1) & 63))), "r"(UInt64::MAX.unsafe_shr(64_u64 &- write)),
                "r"(1_u64.unsafe_shl(lack).&-(1).unsafe_shl(write)), "r"(0xffff_ffff_ffff_u64), "r"(tables), "0"(src), "1"(dst), "2"(blocks)
              : "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "k1", "k2", "k3", "cc", "memory" : "volatile")
    {% end %}
    (bad | over) == 0
  end
end
