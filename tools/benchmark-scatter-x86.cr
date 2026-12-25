# x86-64 candidates for benchmark-scatter-candidates.cr.
module Kernels
  # The library's index check by itself: the largest index, from eight indices.
  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.max_avx2(at : Pointer(Int32), n : Int64) : UInt32
    max = 0_u32
    ending = at + n
    left = n
    asm("vmovdqu ($1), %ymm0
         vmovdqu -32($3), %ymm1
         cmpq $$16, $2
         jbe 4f
         cmpq $$32, $2
         ja 1f
         vpmaxud 32($1), %ymm0, %ymm0
         vpmaxud -64($3), %ymm1, %ymm1
         jmp 4f
         1:
         vmovdqu 32($1), %ymm1
         vmovdqu 64($1), %ymm2
         vmovdqu 96($1), %ymm3
         subq $$64, $2
         jbe 3f
         2:
         addq $$128, $1
         vpmaxud ($1), %ymm0, %ymm0
         vpmaxud 32($1), %ymm1, %ymm1
         vpmaxud 64($1), %ymm2, %ymm2
         vpmaxud 96($1), %ymm3, %ymm3
         subq $$32, $2
         ja 2b
         3:
         vpmaxud -128($3), %ymm0, %ymm0
         vpmaxud -96($3), %ymm1, %ymm1
         vpmaxud -64($3), %ymm2, %ymm2
         vpmaxud -32($3), %ymm3, %ymm3
         vpmaxud %ymm2, %ymm0, %ymm0
         vpmaxud %ymm3, %ymm1, %ymm1
         4:
         vpmaxud %ymm1, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm1
         vpmaxud %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpmaxud %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpmaxud %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ${0:k}
         vzeroupper"
            : "=&r"(max), "=&r"(at), "=&r"(left)
            : "r"(ending), "1"(at), "2"(left)
            : "ymm0", "ymm1", "ymm2", "ymm3", "cc", "memory" : "volatile")
    max
  end

  # `step` elements at a time, in order. The last block goes over the end of
  # the others and repeats their last writes in the same order.
  macro copy_kernel(name, features, step, body, finish, *clobbers)
  @[TargetFeature({{features}}, cpu: "x86-64")]
  def self.{{name.id}}(to : Pointer(UInt32), from : Pointer(UInt32), at : Pointer(Int32), n : Int64) : Nil
    left = n &- {{step}}
    asm("testq $2, $2
         je 2f
         1:
         {{body.id}}
         addq $${{step * 4}}, $0
         addq $${{step * 4}}, $1
         subq $${{step}}, $2
         ja 1b
         leaq ($0,$2,4), $0
         leaq ($1,$2,4), $1
         2:
         {{body.id}}
         {{finish.id}}"
            : "=&r"(from), "=&r"(at), "=&r"(left)
            : "r"(to), "0"(from), "1"(at), "2"(left)
            : {{clobbers.splat}}, "cc", "memory" : "volatile")
  end
end

  # Every index and value by itself, as the library first did.
  copy_kernel copy_single, "+sse2", 8, {{ (0..7).map { |k| "movl #{k * 4}($0), %r8d
   movl #{k * 4}($1), %r9d
   movl %r8d, ($3,%r9,4)" }.join("\n") }},
    "", "r8", "r9"

  # One 8-byte load reads two indices.
  copy_kernel copy_pairs, "+sse2", 8, {{ (0..3).map { |k| "movq #{k * 8}($1), %r8
   movl #{k * 8}($0), %r10d
   movl %r8d, %r9d
   shrq $$32, %r8
   movl %r10d, ($3,%r9,4)
   movl #{k * 8 + 4}($0), %r10d
   movl %r10d, ($3,%r8,4)" }.join("\n") }},
    "", "r8", "r9", "r10"

  # And one reads two values.
  copy_kernel copy_both_pairs, "+sse2", 8, {{ (0..3).map { |k| "movq #{k * 8}($1), %r8
   movq #{k * 8}($0), %r10
   movl %r8d, %r9d
   shrq $$32, %r8
   movl %r10d, ($3,%r9,4)
   shrq $$32, %r10
   movl %r10d, ($3,%r8,4)" }.join("\n") }},
    "", "r8", "r9", "r10"

  # Four values from one vector.
  copy_kernel copy_extract, "+avx2", 8, {{ (0..1).map { |k| "vmovdqu #{k * 16}($0), %xmm0
   movl #{k * 16}($1), %r8d
   movl #{k * 16 + 4}($1), %r9d
   movl #{k * 16 + 8}($1), %r10d
   movl #{k * 16 + 12}($1), %r11d
   vmovd %xmm0, ($3,%r8,4)
   vpextrd $$1, %xmm0, ($3,%r9,4)
   vpextrd $$2, %xmm0, ($3,%r10,4)
   vpextrd $$3, %xmm0, ($3,%r11,4)" }.join("\n") }},
    "", "xmm0", "r8", "r9", "r10", "r11"

  # The scatter instruction, which writes overlapping elements in order.
  copy_kernel copy_avx512, "+avx512f,+avx512dq,+avx512bw,+avx512vl", 16,
    "vmovdqu32 ($1), %zmm1
   vmovdqu32 ($0), %zmm0
   kxnorw %k1, %k1, %k1
   vpscatterdd %zmm0, ($3,%zmm1,4) {%k1}",
    "vzeroupper", "xmm0", "xmm1", "k1"

  copy_kernel copy_avx512_half, "+avx512f,+avx512dq,+avx512bw,+avx512vl", 8,
    "vmovdqu ($1), %ymm1
   vmovdqu ($0), %ymm0
   kxnorw %k1, %k1, %k1
   vpscatterdd %ymm0, ($3,%ymm1,4) {%k1}",
    "vzeroupper", "xmm0", "xmm1", "k1"
end
