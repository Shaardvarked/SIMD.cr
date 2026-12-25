# x86-64 JSON kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/JSON.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::JSON
  # Classifies 64 bytes at `ptr` (4x16B) using SSSE3 and writes the 5 bitmasks into `out_masks`.
  @[TargetFeature("+ssse3")]
  def self.classify_64_ssse3(ptr : Pointer(UInt8), out_masks : Pointer(UInt64)) : Nil
    lut = LUT_SSSE3.to_unsafe
    out16 = out_masks.as(Pointer(UInt16))
    asm("movdqu 0($1), %xmm6
         movdqu 16($1), %xmm7
         movdqu 32($1), %xmm8
         movdqu 48($1), %xmm9
         movdqu 64($1), %xmm10
         movdqu 80($1), %xmm11
         movdqu 96($1), %xmm12
         movdqu 112($1), %xmm13
         pxor %xmm14, %xmm14

         xorq %rcx, %rcx
         1:
         movq %rcx, %rdx
         shlq $$4, %rdx
         movdqu ($0, %rdx), %xmm0

         movdqa %xmm0, %xmm1
         pcmpeqb %xmm9, %xmm1
         pmovmskb %xmm1, %eax
         movw %ax, 0($2, %rcx, 2)

         movdqa %xmm0, %xmm1
         pcmpeqb %xmm10, %xmm1
         pmovmskb %xmm1, %eax
         movw %ax, 8($2, %rcx, 2)

         movdqa %xmm11, %xmm1
         pmaxub %xmm0, %xmm1
         pcmpeqb %xmm11, %xmm1
         pmovmskb %xmm1, %eax
         movw %ax, 32($2, %rcx, 2)

         movdqa %xmm0, %xmm1
         pand %xmm8, %xmm1
         movdqa %xmm6, %xmm2
         pshufb %xmm1, %xmm2

         movdqa %xmm0, %xmm3
         psrlw $$4, %xmm3
         pand %xmm8, %xmm3
         movdqa %xmm7, %xmm4
         pshufb %xmm3, %xmm4

         pand %xmm4, %xmm2

         movdqa %xmm2, %xmm3
         pand %xmm12, %xmm3
         pcmpgtb %xmm14, %xmm3
         pmovmskb %xmm3, %eax
         movw %ax, 16($2, %rcx, 2)

         movdqa %xmm2, %xmm4
         pand %xmm13, %xmm4
         pcmpgtb %xmm14, %xmm4
         pmovmskb %xmm4, %eax
         movw %ax, 24($2, %rcx, 2)

         incq %rcx
         cmpq $$4, %rcx
         jl 1b"
            :
: "r"(ptr), "r"(lut), "r"(out16)
            : "rax", "rcx", "rdx",
              "xmm0", "xmm1", "xmm2", "xmm3", "xmm4",
              "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
              "cc", "memory"
            : "volatile")
  end
end
