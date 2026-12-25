# x86-64 candidates for benchmark-gather-candidates.cr.
module Kernels
  # The largest index with `w` of them in a vector: up to two vectors as an
  # overlapped pair, up to four as two pairs, then four vectors a step.
  macro max_kernel(name, features, r, w, load, reduce)
  @[TargetFeature({{features}}, cpu: "x86-64")]
  def self.{{name.id}}(at : Pointer(Int32), n : Int64) : UInt32
    max = 0_u32
    ending = at + n
    left = n
    asm("{{load.id}} ($1), %{{r.id}}0
         {{load.id}} -{{w * 4}}($3), %{{r.id}}1
         cmpq $${{w * 2}}, $2
         jbe 9f
         cmpq $${{w * 4}}, $2
         ja 3f
         vpmaxud {{w * 4}}($1), %{{r.id}}0, %{{r.id}}0
         vpmaxud -{{w * 8}}($3), %{{r.id}}1, %{{r.id}}1
         jmp 9f
         3:
         {{load.id}} {{w * 4}}($1), %{{r.id}}1
         {{load.id}} {{w * 8}}($1), %{{r.id}}2
         {{load.id}} {{w * 12}}($1), %{{r.id}}3
         subq $${{w * 8}}, $2
         jbe 5f
         4:
         addq $${{w * 16}}, $1
         vpmaxud ($1), %{{r.id}}0, %{{r.id}}0
         vpmaxud {{w * 4}}($1), %{{r.id}}1, %{{r.id}}1
         vpmaxud {{w * 8}}($1), %{{r.id}}2, %{{r.id}}2
         vpmaxud {{w * 12}}($1), %{{r.id}}3, %{{r.id}}3
         subq $${{w * 4}}, $2
         ja 4b
         5:
         vpmaxud -{{w * 16}}($3), %{{r.id}}0, %{{r.id}}0
         vpmaxud -{{w * 12}}($3), %{{r.id}}1, %{{r.id}}1
         vpmaxud -{{w * 8}}($3), %{{r.id}}2, %{{r.id}}2
         vpmaxud -{{w * 4}}($3), %{{r.id}}3, %{{r.id}}3
         vpmaxud %{{r.id}}2, %{{r.id}}0, %{{r.id}}0
         vpmaxud %{{r.id}}3, %{{r.id}}1, %{{r.id}}1
         9:
         vpmaxud %{{r.id}}1, %{{r.id}}0, %{{r.id}}0
         {{reduce.id}}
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
            : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory" : "volatile")
    max
  end
end

  max_kernel max_avx2, "+avx2", ymm, 8, vmovdqu, ""
  max_kernel max_avx512, "+avx512f,+avx512dq,+avx512bw,+avx512vl", zmm, 16, vmovdqu32,
    "vextracti64x4 $$1, %zmm0, %ymm1\nvpmaxud %ymm1, %ymm0, %ymm0"

  # One to 16 indices under a mask.
  @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl,+bmi2")]
  def self.max_avx512_short(at : Pointer(Int32), n : Int64) : UInt32
    max = 0_u32
    asm("movl $$-1, ${0:k}
       bzhil ${2:k}, ${0:k}, ${0:k}
       kmovw ${0:k}, %k1
       vmovdqu32 ($1), %zmm0 {%k1} {z}
       vextracti64x4 $$1, %zmm0, %ymm1
       vpmaxud %ymm1, %ymm0, %ymm0
       vextracti128 $$1, %ymm0, %xmm1
       vpmaxud %xmm1, %xmm0, %xmm0
       vpshufd $$0x4E, %xmm0, %xmm1
       vpmaxud %xmm1, %xmm0, %xmm0
       vpshufd $$0xB1, %xmm0, %xmm1
       vpmaxud %xmm1, %xmm0, %xmm0
       vmovd %xmm0, ${0:k}
       vzeroupper"
            : "=&r"(max)
            : "r"(at), "r"(n)
            : "xmm0", "xmm1", "k1", "cc", "memory" : "volatile")
    max
  end

  @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl,+bmi2")]
  def self.copy_avx512_short(to : Pointer(UInt32), from : Pointer(UInt32), at : Pointer(Int32), n : Int64) : Nil
    bits = 0_u32
    asm("movl $$-1, ${0:k}
       bzhil ${4:k}, ${0:k}, ${0:k}
       kmovw ${0:k}, %k1
       kmovw %k1, %k2
       vmovdqu32 ($3), %zmm1 {%k1} {z}
       vpxord %zmm0, %zmm0, %zmm0
       vpgatherdd ($2,%zmm1,4), %zmm0 {%k1}
       vmovdqu32 %zmm0, ($1) {%k2}
       vzeroupper"
            : "=&r"(bits)
            : "r"(to), "r"(from), "r"(at), "r"(n)
            : "xmm0", "xmm1", "k1", "k2", "cc", "memory" : "volatile")
  end

  # `step` elements at a time, the last block over the end of the others.
  macro copy_kernel(name, features, step, setup, body, finish, *clobbers)
  @[TargetFeature({{features}}, cpu: "x86-64")]
  def self.{{name.id}}(to : Pointer(UInt32), from : Pointer(UInt32), at : Pointer(Int32), n : Int64) : Nil
    left = n &- {{step}}
    asm("{{setup.id}}
         testq $2, $2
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
            : "=&r"(to), "=&r"(at), "=&r"(left)
            : "r"(from), "0"(to), "1"(at), "2"(left)
            : {{clobbers.splat}}, "cc", "memory" : "volatile")
  end
end

  copy_kernel copy_avx2_gather, "+avx2", 8, "",
    "vmovdqu ($1), %ymm1
   vpcmpeqd %ymm2, %ymm2, %ymm2
   vpxor %xmm0, %xmm0, %xmm0
   vpgatherdd %ymm2, ($3,%ymm1,4), %ymm0
   vmovdqu %ymm0, ($0)",
    "vzeroupper", "xmm0", "xmm1", "xmm2"

  copy_kernel copy_avx512_gather, "+avx512f,+avx512dq,+avx512bw,+avx512vl", 16, "",
    "vmovdqu32 ($1), %zmm1
   kxnorw %k1, %k1, %k1
   vpxord %zmm0, %zmm0, %zmm0
   vpgatherdd ($3,%zmm1,4), %zmm0 {%k1}
   vmovdqu32 %zmm0, ($0)",
    "vzeroupper", "xmm0", "xmm1", "k1"

  # Eight loads into two vectors.
  copy_kernel copy_insert, "+avx2", 8, "",
    "movl ($1), %r8d
   movl 4($1), %r9d
   movl 8($1), %r10d
   movl 12($1), %r11d
   vmovd ($3,%r8,4), %xmm0
   vpinsrd $$1, ($3,%r9,4), %xmm0, %xmm0
   vpinsrd $$2, ($3,%r10,4), %xmm0, %xmm0
   vpinsrd $$3, ($3,%r11,4), %xmm0, %xmm0
   movl 16($1), %r8d
   movl 20($1), %r9d
   movl 24($1), %r10d
   movl 28($1), %r11d
   vmovd ($3,%r8,4), %xmm1
   vpinsrd $$1, ($3,%r9,4), %xmm1, %xmm1
   vpinsrd $$2, ($3,%r10,4), %xmm1, %xmm1
   vpinsrd $$3, ($3,%r11,4), %xmm1, %xmm1
   vmovdqu %xmm0, ($0)
   vmovdqu %xmm1, 16($0)",
    "", "xmm0", "xmm1", "r8", "r9", "r10", "r11"

  # One 8-byte load reads two indices.
  copy_kernel copy_pairs, "+sse2", 8, "",
    "movq 0($1), %r8
   movl %r8d, %r9d
   shrq $$32, %r8
   movl ($3,%r9,4), %r9d
   movl ($3,%r8,4), %r8d
   movl %r9d, 0($0)
   movl %r8d, 4($0)
   movq 8($1), %r8
   movl %r8d, %r9d
   shrq $$32, %r8
   movl ($3,%r9,4), %r9d
   movl ($3,%r8,4), %r8d
   movl %r9d, 8($0)
   movl %r8d, 12($0)
   movq 16($1), %r8
   movl %r8d, %r9d
   shrq $$32, %r8
   movl ($3,%r9,4), %r9d
   movl ($3,%r8,4), %r8d
   movl %r9d, 16($0)
   movl %r8d, 20($0)
   movq 24($1), %r8
   movl %r8d, %r9d
   shrq $$32, %r8
   movl ($3,%r9,4), %r9d
   movl ($3,%r8,4), %r8d
   movl %r9d, 24($0)
   movl %r8d, 28($0)",
    "", "r8", "r9"
end
