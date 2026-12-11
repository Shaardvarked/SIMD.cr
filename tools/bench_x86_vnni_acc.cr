require "../src/simd/quant"

# Scratch benchmark (bench/ branch only): the x86 VNNI dot kernels with
# two and four copies of their loop body against the library's, in one
# process. Ratios are the library kernel's time over the copy's.

{% if flag?(:x86_64) %}
module SIMD::X86::Quant
  @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl,+avx512vnni")]
  def self.dot_u8_i8_avx512_vnni_m2(a : Pointer(UInt8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit64 = (len & ~63).to_i64
    return {0_i32, 0} if vec_limit64 == 0
    vec_limit128 = (len & ~127).to_i64
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 256 ? (len & ~255).to_i64 : 0_i64
    asm("xorq $0, $0
         vpxord %zmm0, %zmm0, %zmm0
         vpxord %zmm1, %zmm1, %zmm1
         cmpq $6, $0
         jge 5f
         vpxord %zmm6, %zmm6, %zmm6
         vpxord %zmm7, %zmm7, %zmm7
         6:
         vmovdqu64 ($1, $0, 1), %zmm2
         vmovdqu64 64($1, $0, 1), %zmm3
         vpdpbusd ($2, $0, 1), %zmm2, %zmm0
         vpdpbusd 64($2, $0, 1), %zmm3, %zmm1
         vmovdqu64 128($1, $0, 1), %zmm2
         vmovdqu64 192($1, $0, 1), %zmm3
         vpdpbusd 128($2, $0, 1), %zmm2, %zmm6
         vpdpbusd 192($2, $0, 1), %zmm3, %zmm7
         addq $$256, $0
         cmpq $6, $0
         jl 6b
         vpaddd %zmm6, %zmm0, %zmm0
         vpaddd %zmm7, %zmm1, %zmm1
         5:
         cmpq $3, $0
         jge 2f
         1:
         vmovdqu64 ($1, $0, 1), %zmm2
         vmovdqu64 64($1, $0, 1), %zmm3
         vpdpbusd ($2, $0, 1), %zmm2, %zmm0
         vpdpbusd 64($2, $0, 1), %zmm3, %zmm1
         addq $$128, $0
         cmpq $3, $0
         jl 1b
         2:
         vpaddd %zmm1, %zmm0, %zmm0
         cmpq $4, $0
         jge 3f
         vmovdqu64 ($1, $0, 1), %zmm2
         vpdpbusd ($2, $0, 1), %zmm2, %zmm0
         3:
         vextracti32x8 $$1, %zmm0, %ymm1
         vpaddd %ymm1, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($5)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit128), "r"(vec_limit64), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    {out_val, vec_limit64.to_i32}
  end

  @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl,+avx512vnni")]
  def self.dot_u8_i8_avx512_vnni_m4(a : Pointer(UInt8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit64 = (len & ~63).to_i64
    return {0_i32, 0} if vec_limit64 == 0
    vec_limit128 = (len & ~127).to_i64
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 512 ? (len & ~511).to_i64 : 0_i64
    asm("xorq $0, $0
         vpxord %zmm0, %zmm0, %zmm0
         vpxord %zmm1, %zmm1, %zmm1
         cmpq $6, $0
         jge 5f
         vpxord %zmm6, %zmm6, %zmm6
         vpxord %zmm7, %zmm7, %zmm7
         vpxord %zmm8, %zmm8, %zmm8
         vpxord %zmm9, %zmm9, %zmm9
         vpxord %zmm10, %zmm10, %zmm10
         vpxord %zmm11, %zmm11, %zmm11
         6:
         vmovdqu64 ($1, $0, 1), %zmm2
         vmovdqu64 64($1, $0, 1), %zmm3
         vpdpbusd ($2, $0, 1), %zmm2, %zmm0
         vpdpbusd 64($2, $0, 1), %zmm3, %zmm1
         vmovdqu64 128($1, $0, 1), %zmm2
         vmovdqu64 192($1, $0, 1), %zmm3
         vpdpbusd 128($2, $0, 1), %zmm2, %zmm6
         vpdpbusd 192($2, $0, 1), %zmm3, %zmm7
         vmovdqu64 256($1, $0, 1), %zmm2
         vmovdqu64 320($1, $0, 1), %zmm3
         vpdpbusd 256($2, $0, 1), %zmm2, %zmm8
         vpdpbusd 320($2, $0, 1), %zmm3, %zmm9
         vmovdqu64 384($1, $0, 1), %zmm2
         vmovdqu64 448($1, $0, 1), %zmm3
         vpdpbusd 384($2, $0, 1), %zmm2, %zmm10
         vpdpbusd 448($2, $0, 1), %zmm3, %zmm11
         addq $$512, $0
         cmpq $6, $0
         jl 6b
         vpaddd %zmm6, %zmm0, %zmm0
         vpaddd %zmm7, %zmm1, %zmm1
         vpaddd %zmm8, %zmm0, %zmm0
         vpaddd %zmm9, %zmm1, %zmm1
         vpaddd %zmm10, %zmm0, %zmm0
         vpaddd %zmm11, %zmm1, %zmm1
         5:
         cmpq $3, $0
         jge 2f
         1:
         vmovdqu64 ($1, $0, 1), %zmm2
         vmovdqu64 64($1, $0, 1), %zmm3
         vpdpbusd ($2, $0, 1), %zmm2, %zmm0
         vpdpbusd 64($2, $0, 1), %zmm3, %zmm1
         addq $$128, $0
         cmpq $3, $0
         jl 1b
         2:
         vpaddd %zmm1, %zmm0, %zmm0
         cmpq $4, $0
         jge 3f
         vmovdqu64 ($1, $0, 1), %zmm2
         vpdpbusd ($2, $0, 1), %zmm2, %zmm0
         3:
         vextracti32x8 $$1, %zmm0, %ymm1
         vpaddd %ymm1, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($5)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit128), "r"(vec_limit64), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    {out_val, vec_limit64.to_i32}
  end

  @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl,+avx512vnni")]
  def self.dot_i8_i8_avx512_vnni_m2(a : Pointer(Int8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit64 = (len & ~63).to_i64
    return {0_i32, 0} if vec_limit64 == 0
    vec_limit128 = (len & ~127).to_i64
    bias = 0x8080_8080_u32
    bias_ptr = pointerof(bias)
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 256 ? (len & ~255).to_i64 : 0_i64
    asm("xorq $0, $0
         vpbroadcastd ($6), %zmm7
         vpxord %zmm0, %zmm0, %zmm0
         vpxord %zmm1, %zmm1, %zmm1
         vpxord %zmm2, %zmm2, %zmm2
         vpxord %zmm3, %zmm3, %zmm3
         cmpq $7, $0
         jge 5f
         vpxord %zmm6, %zmm6, %zmm6
         vpxord %zmm8, %zmm8, %zmm8
         vpxord %zmm9, %zmm9, %zmm9
         vpxord %zmm10, %zmm10, %zmm10
         6:
         vmovdqu64 ($1, $0, 1), %zmm4
         vmovdqu64 ($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm0
         vpdpbusd %zmm5, %zmm7, %zmm2
         vmovdqu64 64($1, $0, 1), %zmm4
         vmovdqu64 64($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm1
         vpdpbusd %zmm5, %zmm7, %zmm3
         vmovdqu64 128($1, $0, 1), %zmm4
         vmovdqu64 128($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm6
         vpdpbusd %zmm5, %zmm7, %zmm8
         vmovdqu64 192($1, $0, 1), %zmm4
         vmovdqu64 192($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm9
         vpdpbusd %zmm5, %zmm7, %zmm10
         addq $$256, $0
         cmpq $7, $0
         jl 6b
         vpaddd %zmm6, %zmm0, %zmm0
         vpaddd %zmm8, %zmm2, %zmm2
         vpaddd %zmm9, %zmm1, %zmm1
         vpaddd %zmm10, %zmm3, %zmm3
         5:
         cmpq $3, $0
         jge 2f
         1:
         vmovdqu64 ($1, $0, 1), %zmm4
         vmovdqu64 ($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm0
         vpdpbusd %zmm5, %zmm7, %zmm2
         vmovdqu64 64($1, $0, 1), %zmm4
         vmovdqu64 64($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm1
         vpdpbusd %zmm5, %zmm7, %zmm3
         addq $$128, $0
         cmpq $3, $0
         jl 1b
         2:
         vpaddd %zmm1, %zmm0, %zmm0
         vpaddd %zmm3, %zmm2, %zmm2
         cmpq $4, $0
         jge 3f
         vmovdqu64 ($1, $0, 1), %zmm4
         vmovdqu64 ($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm0
         vpdpbusd %zmm5, %zmm7, %zmm2
         3:
         vpsubd %zmm2, %zmm0, %zmm0
         vextracti32x8 $$1, %zmm0, %ymm1
         vpaddd %ymm1, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($5)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit128), "r"(vec_limit64), "r"(out_ptr), "r"(bias_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    {out_val, vec_limit64.to_i32}
  end

  @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl,+avx512vnni")]
  def self.dot_i8_i8_avx512_vnni_m4(a : Pointer(Int8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit64 = (len & ~63).to_i64
    return {0_i32, 0} if vec_limit64 == 0
    vec_limit128 = (len & ~127).to_i64
    bias = 0x8080_8080_u32
    bias_ptr = pointerof(bias)
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 512 ? (len & ~511).to_i64 : 0_i64
    asm("xorq $0, $0
         vpbroadcastd ($6), %zmm7
         vpxord %zmm0, %zmm0, %zmm0
         vpxord %zmm1, %zmm1, %zmm1
         vpxord %zmm2, %zmm2, %zmm2
         vpxord %zmm3, %zmm3, %zmm3
         cmpq $7, $0
         jge 5f
         vpxord %zmm6, %zmm6, %zmm6
         vpxord %zmm8, %zmm8, %zmm8
         vpxord %zmm9, %zmm9, %zmm9
         vpxord %zmm10, %zmm10, %zmm10
         vpxord %zmm11, %zmm11, %zmm11
         vpxord %zmm12, %zmm12, %zmm12
         vpxord %zmm13, %zmm13, %zmm13
         vpxord %zmm14, %zmm14, %zmm14
         vpxord %zmm15, %zmm15, %zmm15
         vpxord %zmm16, %zmm16, %zmm16
         vpxord %zmm17, %zmm17, %zmm17
         vpxord %zmm18, %zmm18, %zmm18
         6:
         vmovdqu64 ($1, $0, 1), %zmm4
         vmovdqu64 ($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm0
         vpdpbusd %zmm5, %zmm7, %zmm2
         vmovdqu64 64($1, $0, 1), %zmm4
         vmovdqu64 64($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm1
         vpdpbusd %zmm5, %zmm7, %zmm3
         vmovdqu64 128($1, $0, 1), %zmm4
         vmovdqu64 128($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm6
         vpdpbusd %zmm5, %zmm7, %zmm8
         vmovdqu64 192($1, $0, 1), %zmm4
         vmovdqu64 192($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm9
         vpdpbusd %zmm5, %zmm7, %zmm10
         vmovdqu64 256($1, $0, 1), %zmm4
         vmovdqu64 256($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm11
         vpdpbusd %zmm5, %zmm7, %zmm12
         vmovdqu64 320($1, $0, 1), %zmm4
         vmovdqu64 320($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm13
         vpdpbusd %zmm5, %zmm7, %zmm14
         vmovdqu64 384($1, $0, 1), %zmm4
         vmovdqu64 384($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm15
         vpdpbusd %zmm5, %zmm7, %zmm16
         vmovdqu64 448($1, $0, 1), %zmm4
         vmovdqu64 448($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm17
         vpdpbusd %zmm5, %zmm7, %zmm18
         addq $$512, $0
         cmpq $7, $0
         jl 6b
         vpaddd %zmm6, %zmm0, %zmm0
         vpaddd %zmm8, %zmm2, %zmm2
         vpaddd %zmm9, %zmm1, %zmm1
         vpaddd %zmm10, %zmm3, %zmm3
         vpaddd %zmm11, %zmm0, %zmm0
         vpaddd %zmm12, %zmm2, %zmm2
         vpaddd %zmm13, %zmm1, %zmm1
         vpaddd %zmm14, %zmm3, %zmm3
         vpaddd %zmm15, %zmm0, %zmm0
         vpaddd %zmm16, %zmm2, %zmm2
         vpaddd %zmm17, %zmm1, %zmm1
         vpaddd %zmm18, %zmm3, %zmm3
         5:
         cmpq $3, $0
         jge 2f
         1:
         vmovdqu64 ($1, $0, 1), %zmm4
         vmovdqu64 ($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm0
         vpdpbusd %zmm5, %zmm7, %zmm2
         vmovdqu64 64($1, $0, 1), %zmm4
         vmovdqu64 64($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm1
         vpdpbusd %zmm5, %zmm7, %zmm3
         addq $$128, $0
         cmpq $3, $0
         jl 1b
         2:
         vpaddd %zmm1, %zmm0, %zmm0
         vpaddd %zmm3, %zmm2, %zmm2
         cmpq $4, $0
         jge 3f
         vmovdqu64 ($1, $0, 1), %zmm4
         vmovdqu64 ($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm0
         vpdpbusd %zmm5, %zmm7, %zmm2
         3:
         vpsubd %zmm2, %zmm0, %zmm0
         vextracti32x8 $$1, %zmm0, %ymm1
         vpaddd %ymm1, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($5)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit128), "r"(vec_limit64), "r"(out_ptr), "r"(bias_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "cc", "memory" : "volatile")
    {out_val, vec_limit64.to_i32}
  end

  @[TargetFeature("+avx2,+avxvnni")]
  def self.dot_u8_i8_avx_vnni_m2(a : Pointer(UInt8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit32 = (len & ~31).to_i64
    return {0_i32, 0} if vec_limit32 == 0
    vec_limit64 = (len & ~63).to_i64
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 128 ? (len & ~127).to_i64 : 0_i64
    asm("xorq $0, $0
         vpxor %ymm0, %ymm0, %ymm0
         vpxor %ymm1, %ymm1, %ymm1
         cmpq $6, $0
         jge 5f
         vpxor %ymm6, %ymm6, %ymm6
         vpxor %ymm7, %ymm7, %ymm7
         6:
         vmovdqu ($1, $0, 1), %ymm2
         vmovdqu 32($1, $0, 1), %ymm3
         {vex} vpdpbusd ($2, $0, 1), %ymm2, %ymm0
         {vex} vpdpbusd 32($2, $0, 1), %ymm3, %ymm1
         vmovdqu 64($1, $0, 1), %ymm2
         vmovdqu 96($1, $0, 1), %ymm3
         {vex} vpdpbusd 64($2, $0, 1), %ymm2, %ymm6
         {vex} vpdpbusd 96($2, $0, 1), %ymm3, %ymm7
         addq $$128, $0
         cmpq $6, $0
         jl 6b
         vpaddd %ymm6, %ymm0, %ymm0
         vpaddd %ymm7, %ymm1, %ymm1
         5:
         cmpq $3, $0
         jge 2f
         1:
         vmovdqu ($1, $0, 1), %ymm2
         vmovdqu 32($1, $0, 1), %ymm3
         {vex} vpdpbusd ($2, $0, 1), %ymm2, %ymm0
         {vex} vpdpbusd 32($2, $0, 1), %ymm3, %ymm1
         addq $$64, $0
         cmpq $3, $0
         jl 1b
         2:
         vpaddd %ymm1, %ymm0, %ymm0
         cmpq $4, $0
         jge 3f
         vmovdqu ($1, $0, 1), %ymm2
         {vex} vpdpbusd ($2, $0, 1), %ymm2, %ymm0
         3:
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($5)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit64), "r"(vec_limit32), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    {out_val, vec_limit32.to_i32}
  end

  @[TargetFeature("+avx2,+avxvnni")]
  def self.dot_u8_i8_avx_vnni_m4(a : Pointer(UInt8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit32 = (len & ~31).to_i64
    return {0_i32, 0} if vec_limit32 == 0
    vec_limit64 = (len & ~63).to_i64
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 256 ? (len & ~255).to_i64 : 0_i64
    asm("xorq $0, $0
         vpxor %ymm0, %ymm0, %ymm0
         vpxor %ymm1, %ymm1, %ymm1
         cmpq $6, $0
         jge 5f
         vpxor %ymm6, %ymm6, %ymm6
         vpxor %ymm7, %ymm7, %ymm7
         vpxor %ymm8, %ymm8, %ymm8
         vpxor %ymm9, %ymm9, %ymm9
         vpxor %ymm10, %ymm10, %ymm10
         vpxor %ymm11, %ymm11, %ymm11
         6:
         vmovdqu ($1, $0, 1), %ymm2
         vmovdqu 32($1, $0, 1), %ymm3
         {vex} vpdpbusd ($2, $0, 1), %ymm2, %ymm0
         {vex} vpdpbusd 32($2, $0, 1), %ymm3, %ymm1
         vmovdqu 64($1, $0, 1), %ymm2
         vmovdqu 96($1, $0, 1), %ymm3
         {vex} vpdpbusd 64($2, $0, 1), %ymm2, %ymm6
         {vex} vpdpbusd 96($2, $0, 1), %ymm3, %ymm7
         vmovdqu 128($1, $0, 1), %ymm2
         vmovdqu 160($1, $0, 1), %ymm3
         {vex} vpdpbusd 128($2, $0, 1), %ymm2, %ymm8
         {vex} vpdpbusd 160($2, $0, 1), %ymm3, %ymm9
         vmovdqu 192($1, $0, 1), %ymm2
         vmovdqu 224($1, $0, 1), %ymm3
         {vex} vpdpbusd 192($2, $0, 1), %ymm2, %ymm10
         {vex} vpdpbusd 224($2, $0, 1), %ymm3, %ymm11
         addq $$256, $0
         cmpq $6, $0
         jl 6b
         vpaddd %ymm6, %ymm0, %ymm0
         vpaddd %ymm7, %ymm1, %ymm1
         vpaddd %ymm8, %ymm0, %ymm0
         vpaddd %ymm9, %ymm1, %ymm1
         vpaddd %ymm10, %ymm0, %ymm0
         vpaddd %ymm11, %ymm1, %ymm1
         5:
         cmpq $3, $0
         jge 2f
         1:
         vmovdqu ($1, $0, 1), %ymm2
         vmovdqu 32($1, $0, 1), %ymm3
         {vex} vpdpbusd ($2, $0, 1), %ymm2, %ymm0
         {vex} vpdpbusd 32($2, $0, 1), %ymm3, %ymm1
         addq $$64, $0
         cmpq $3, $0
         jl 1b
         2:
         vpaddd %ymm1, %ymm0, %ymm0
         cmpq $4, $0
         jge 3f
         vmovdqu ($1, $0, 1), %ymm2
         {vex} vpdpbusd ($2, $0, 1), %ymm2, %ymm0
         3:
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($5)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit64), "r"(vec_limit32), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    {out_val, vec_limit32.to_i32}
  end

  @[TargetFeature("+avx2,+avxvnni")]
  def self.dot_i8_i8_avx_vnni_m2(a : Pointer(Int8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit32 = (len & ~31).to_i64
    return {0_i32, 0} if vec_limit32 == 0
    vec_limit64 = (len & ~63).to_i64
    bias = 0x8080_8080_u32
    bias_ptr = pointerof(bias)
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 128 ? (len & ~127).to_i64 : 0_i64
    asm("xorq $0, $0
         vpbroadcastd ($6), %ymm7
         vpxor %ymm0, %ymm0, %ymm0
         vpxor %ymm1, %ymm1, %ymm1
         vpxor %ymm2, %ymm2, %ymm2
         vpxor %ymm3, %ymm3, %ymm3
         cmpq $7, $0
         jge 5f
         vpxor %ymm6, %ymm6, %ymm6
         vpxor %ymm8, %ymm8, %ymm8
         vpxor %ymm9, %ymm9, %ymm9
         vpxor %ymm10, %ymm10, %ymm10
         6:
         vmovdqu ($1, $0, 1), %ymm4
         vmovdqu ($2, $0, 1), %ymm5
         vpxor %ymm7, %ymm4, %ymm4
         {vex} vpdpbusd %ymm5, %ymm4, %ymm0
         {vex} vpdpbusd %ymm5, %ymm7, %ymm2
         vmovdqu 32($1, $0, 1), %ymm4
         vmovdqu 32($2, $0, 1), %ymm5
         vpxor %ymm7, %ymm4, %ymm4
         {vex} vpdpbusd %ymm5, %ymm4, %ymm1
         {vex} vpdpbusd %ymm5, %ymm7, %ymm3
         vmovdqu 64($1, $0, 1), %ymm4
         vmovdqu 64($2, $0, 1), %ymm5
         vpxor %ymm7, %ymm4, %ymm4
         {vex} vpdpbusd %ymm5, %ymm4, %ymm6
         {vex} vpdpbusd %ymm5, %ymm7, %ymm8
         vmovdqu 96($1, $0, 1), %ymm4
         vmovdqu 96($2, $0, 1), %ymm5
         vpxor %ymm7, %ymm4, %ymm4
         {vex} vpdpbusd %ymm5, %ymm4, %ymm9
         {vex} vpdpbusd %ymm5, %ymm7, %ymm10
         addq $$128, $0
         cmpq $7, $0
         jl 6b
         vpaddd %ymm6, %ymm0, %ymm0
         vpaddd %ymm8, %ymm2, %ymm2
         vpaddd %ymm9, %ymm1, %ymm1
         vpaddd %ymm10, %ymm3, %ymm3
         5:
         cmpq $3, $0
         jge 2f
         1:
         vmovdqu ($1, $0, 1), %ymm4
         vmovdqu ($2, $0, 1), %ymm5
         vpxor %ymm7, %ymm4, %ymm4
         {vex} vpdpbusd %ymm5, %ymm4, %ymm0
         {vex} vpdpbusd %ymm5, %ymm7, %ymm2
         vmovdqu 32($1, $0, 1), %ymm4
         vmovdqu 32($2, $0, 1), %ymm5
         vpxor %ymm7, %ymm4, %ymm4
         {vex} vpdpbusd %ymm5, %ymm4, %ymm1
         {vex} vpdpbusd %ymm5, %ymm7, %ymm3
         addq $$64, $0
         cmpq $3, $0
         jl 1b
         2:
         vpaddd %ymm1, %ymm0, %ymm0
         vpaddd %ymm3, %ymm2, %ymm2
         cmpq $4, $0
         jge 3f
         vmovdqu ($1, $0, 1), %ymm4
         vmovdqu ($2, $0, 1), %ymm5
         vpxor %ymm7, %ymm4, %ymm4
         {vex} vpdpbusd %ymm5, %ymm4, %ymm0
         {vex} vpdpbusd %ymm5, %ymm7, %ymm2
         3:
         vpsubd %ymm2, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($5)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit64), "r"(vec_limit32), "r"(out_ptr), "r"(bias_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    {out_val, vec_limit32.to_i32}
  end

end

module VnniBench
  LENGTHS = [64, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096, 8192, 16384, 65536]
  SINK = [0_i64]

  def self.time(iters : Int32, & : ->) : Float64
    best = Float64::MAX
    7.times do
      start = Time.instant
      iters.times { yield }
      best = Math.min(best, (Time.instant - start).total_nanoseconds / iters)
    end
    best
  end

  def self.fmt(ns : Float64) : String
    ns < 100 ? "%.2f" % ns : "%.0f" % ns
  end

  def self.run : Nil
    puts "features: #{SIMD::CPU.features}"
    puts "kernel n lib_ns m2 m4 (library time over the copy's)"

    if SIMD::CPU.avx512_vnni?
      LENGTHS.each do |n|
        a = Slice(UInt8).new(n) { |i| ((i * 37 + 11) % 256).to_u8! }
        b = Slice(Int8).new(n) { |i| ((i * 29 + 3) % 256).to_i8! }
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::X86::Quant.dot_u8_i8_avx512_vnni(pa, pb, n)
        iters = ENV["VNNI_QUICK"]? ? 1 : Math.max(3, 50_000_000 // n)
        libt = time(iters) { SINK[0] &+= SIMD::X86::Quant.dot_u8_i8_avx512_vnni(pa, pb, n)[0] }
        got = SIMD::X86::Quant.dot_u8_i8_avx512_vnni_m2(pa, pb, n)
        raise "dot_u8_i8_avx512_vnni_m2 at #{n}: #{got} vs #{want}" unless got == want
        t2 = time(iters) { SINK[0] &+= SIMD::X86::Quant.dot_u8_i8_avx512_vnni_m2(pa, pb, n)[0] }
        got = SIMD::X86::Quant.dot_u8_i8_avx512_vnni_m4(pa, pb, n)
        raise "dot_u8_i8_avx512_vnni_m4 at #{n}: #{got} vs #{want}" unless got == want
        t4 = time(iters) { SINK[0] &+= SIMD::X86::Quant.dot_u8_i8_avx512_vnni_m4(pa, pb, n)[0] }
        puts "dot_u8_i8_avx512_vnni #{n} #{fmt(libt)} #{(libt / t2).round(2)} #{(libt / t4).round(2)}"
      end
    end
    if SIMD::CPU.avx512_vnni?
      LENGTHS.each do |n|
        a = Slice(Int8).new(n) { |i| ((i * 37 + 11) % 256).to_i8! }
        b = Slice(Int8).new(n) { |i| ((i * 29 + 3) % 256).to_i8! }
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::X86::Quant.dot_i8_i8_avx512_vnni(pa, pb, n)
        iters = ENV["VNNI_QUICK"]? ? 1 : Math.max(3, 50_000_000 // n)
        libt = time(iters) { SINK[0] &+= SIMD::X86::Quant.dot_i8_i8_avx512_vnni(pa, pb, n)[0] }
        got = SIMD::X86::Quant.dot_i8_i8_avx512_vnni_m2(pa, pb, n)
        raise "dot_i8_i8_avx512_vnni_m2 at #{n}: #{got} vs #{want}" unless got == want
        t2 = time(iters) { SINK[0] &+= SIMD::X86::Quant.dot_i8_i8_avx512_vnni_m2(pa, pb, n)[0] }
        got = SIMD::X86::Quant.dot_i8_i8_avx512_vnni_m4(pa, pb, n)
        raise "dot_i8_i8_avx512_vnni_m4 at #{n}: #{got} vs #{want}" unless got == want
        t4 = time(iters) { SINK[0] &+= SIMD::X86::Quant.dot_i8_i8_avx512_vnni_m4(pa, pb, n)[0] }
        puts "dot_i8_i8_avx512_vnni #{n} #{fmt(libt)} #{(libt / t2).round(2)} #{(libt / t4).round(2)}"
      end
    end
    if SIMD::CPU.avx_vnni?
      LENGTHS.each do |n|
        a = Slice(UInt8).new(n) { |i| ((i * 37 + 11) % 256).to_u8! }
        b = Slice(Int8).new(n) { |i| ((i * 29 + 3) % 256).to_i8! }
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::X86::Quant.dot_u8_i8_avx_vnni(pa, pb, n)
        iters = ENV["VNNI_QUICK"]? ? 1 : Math.max(3, 50_000_000 // n)
        libt = time(iters) { SINK[0] &+= SIMD::X86::Quant.dot_u8_i8_avx_vnni(pa, pb, n)[0] }
        got = SIMD::X86::Quant.dot_u8_i8_avx_vnni_m2(pa, pb, n)
        raise "dot_u8_i8_avx_vnni_m2 at #{n}: #{got} vs #{want}" unless got == want
        t2 = time(iters) { SINK[0] &+= SIMD::X86::Quant.dot_u8_i8_avx_vnni_m2(pa, pb, n)[0] }
        got = SIMD::X86::Quant.dot_u8_i8_avx_vnni_m4(pa, pb, n)
        raise "dot_u8_i8_avx_vnni_m4 at #{n}: #{got} vs #{want}" unless got == want
        t4 = time(iters) { SINK[0] &+= SIMD::X86::Quant.dot_u8_i8_avx_vnni_m4(pa, pb, n)[0] }
        puts "dot_u8_i8_avx_vnni #{n} #{fmt(libt)} #{(libt / t2).round(2)} #{(libt / t4).round(2)}"
      end
    end
    if SIMD::CPU.avx_vnni?
      LENGTHS.each do |n|
        a = Slice(Int8).new(n) { |i| ((i * 37 + 11) % 256).to_i8! }
        b = Slice(Int8).new(n) { |i| ((i * 29 + 3) % 256).to_i8! }
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::X86::Quant.dot_i8_i8_avx_vnni(pa, pb, n)
        iters = ENV["VNNI_QUICK"]? ? 1 : Math.max(3, 50_000_000 // n)
        libt = time(iters) { SINK[0] &+= SIMD::X86::Quant.dot_i8_i8_avx_vnni(pa, pb, n)[0] }
        got = SIMD::X86::Quant.dot_i8_i8_avx_vnni_m2(pa, pb, n)
        raise "dot_i8_i8_avx_vnni_m2 at #{n}: #{got} vs #{want}" unless got == want
        t2 = time(iters) { SINK[0] &+= SIMD::X86::Quant.dot_i8_i8_avx_vnni_m2(pa, pb, n)[0] }
        puts "dot_i8_i8_avx_vnni #{n} #{fmt(libt)} #{(libt / t2).round(2)} -"
      end
    end
    STDERR.puts SINK[0]
  end
end

VnniBench.run
{% else %}
puts "x86-64 only"
{% end %}
