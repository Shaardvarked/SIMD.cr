# x86-64 json kernels for the avx2 tier, originally split from
# backends/x86/json.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::X86::JSON
  # Classifies 64 bytes at `ptr` (2x32B) using AVX2 and writes the 5 bitmasks into `out_masks`.
  @[TargetFeature("+avx2")]
  def self.classify_64_avx2(ptr : Pointer(UInt8), out_masks : Pointer(UInt64)) : Nil
    lut = LUT_AVX2.to_unsafe
    asm("vmovdqu 0($1), %ymm6
         vmovdqu 32($1), %ymm7
         vmovdqu 64($1), %ymm8
         vmovdqu 96($1), %ymm9
         vmovdqu 128($1), %ymm10
         vmovdqu 160($1), %ymm11
         vmovdqu 192($1), %ymm12
         vmovdqu 224($1), %ymm13
         vpxor %ymm14, %ymm14, %ymm14

         # --- Low 32 bytes ---
         vmovdqu 0($0), %ymm0
         vpcmpeqb %ymm9, %ymm0, %ymm1
         vpmovmskb %ymm1, %eax
         movl %eax, 0($2)

         vpcmpeqb %ymm10, %ymm0, %ymm1
         vpmovmskb %ymm1, %eax
         movl %eax, 8($2)

         vpmaxub %ymm0, %ymm11, %ymm1
         vpcmpeqb %ymm11, %ymm1, %ymm1
         vpmovmskb %ymm1, %eax
         movl %eax, 32($2)

         vpand %ymm8, %ymm0, %ymm1
         vpshufb %ymm1, %ymm6, %ymm1
         vpsrlw $$4, %ymm0, %ymm2
         vpand %ymm8, %ymm2, %ymm2
         vpshufb %ymm2, %ymm7, %ymm2
         vpand %ymm2, %ymm1, %ymm1

         vpand %ymm12, %ymm1, %ymm3
         vpcmpgtb %ymm14, %ymm3, %ymm3
         vpmovmskb %ymm3, %eax
         movl %eax, 16($2)

         vpand %ymm13, %ymm1, %ymm4
         vpcmpgtb %ymm14, %ymm4, %ymm4
         vpmovmskb %ymm4, %eax
         movl %eax, 24($2)

         # --- High 32 bytes ---
         vmovdqu 32($0), %ymm0
         vpcmpeqb %ymm9, %ymm0, %ymm1
         vpmovmskb %ymm1, %eax
         movl %eax, 4($2)

         vpcmpeqb %ymm10, %ymm0, %ymm1
         vpmovmskb %ymm1, %eax
         movl %eax, 12($2)

         vpmaxub %ymm0, %ymm11, %ymm1
         vpcmpeqb %ymm11, %ymm1, %ymm1
         vpmovmskb %ymm1, %eax
         movl %eax, 36($2)

         vpand %ymm8, %ymm0, %ymm1
         vpshufb %ymm1, %ymm6, %ymm1
         vpsrlw $$4, %ymm0, %ymm2
         vpand %ymm8, %ymm2, %ymm2
         vpshufb %ymm2, %ymm7, %ymm2
         vpand %ymm2, %ymm1, %ymm1

         vpand %ymm12, %ymm1, %ymm3
         vpcmpgtb %ymm14, %ymm3, %ymm3
         vpmovmskb %ymm3, %eax
         movl %eax, 20($2)

         vpand %ymm13, %ymm1, %ymm4
         vpcmpgtb %ymm14, %ymm4, %ymm4
         vpmovmskb %ymm4, %eax
         movl %eax, 28($2)

         vzeroupper"
            :
: "r"(ptr), "r"(lut), "r"(out_masks)
            : "rax", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
  end
end
