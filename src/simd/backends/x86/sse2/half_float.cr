# x86-64 half_float kernels for the sse2 tier, moved unchanged from
# backends/x86/half_float.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::HalfFloatDetail
  def self.bf16_to_f32_sse2(dst : Pointer(Float32), src : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         pxor %xmm2, %xmm2
         1:
         movq ($1), %xmm0
         movdqa %xmm2, %xmm1
         punpcklwd %xmm0, %xmm1
         movups %xmm1, ($0)
         addq $$8, $1
         addq $$16, $0
         decq $2
         jnz 1b
         2:"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::BF16.to_f32_scalar(src[i])
      i += 1
    end
  end

  def self.bf16_from_f32_sse2(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         movdqu 0($6), %xmm8
         movdqu 32($6), %xmm9
         movdqu 64($6), %xmm10
         movdqu 96($6), %xmm11
         movdqu 128($6), %xmm12
         pxor %xmm13, %xmm13
         1:
         movups ($1), %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm8, %xmm1
         pcmpeqd %xmm13, %xmm1
         movdqa %xmm0, %xmm2
         pand %xmm9, %xmm2
         movdqa %xmm1, %xmm3
         pandn %xmm0, %xmm3
         pand %xmm1, %xmm2
         por %xmm2, %xmm3
         movdqa %xmm3, %xmm4
         psrld $$16, %xmm4
         pand %xmm11, %xmm4
         paddd %xmm10, %xmm4
         paddd %xmm3, %xmm4
         psrld $$16, %xmm4
         movaps %xmm0, %xmm5
         cmpunordps %xmm0, %xmm5
         movdqa %xmm0, %xmm6
         psrld $$16, %xmm6
         por %xmm12, %xmm6
         movdqa %xmm5, %xmm7
         pandn %xmm4, %xmm7
         pand %xmm5, %xmm6
         por %xmm6, %xmm7
         pshuflw $$0xD8, %xmm7, %xmm7
         pshufhw $$0xD8, %xmm7, %xmm7
         pshufd $$0xD8, %xmm7, %xmm7
         movq %xmm7, ($0)
         addq $$16, $1
         addq $$8, $0
         decq $2
         jnz 1b
         2:"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(src[i])
      i += 1
    end
  end

  def self.bf16_dot_f32_sse2(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("xorps %xmm2, %xmm2
         testq $3, $3
         jz 2f
         movdqu 0($7), %xmm6
         pxor %xmm7, %xmm7
         1:
         movq ($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq ($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm2
         addq $$8, $1
         addq $$8, $2
         decq $3
         jnz 1b
         2:
         movhlps %xmm2, %xmm0
         addps %xmm0, %xmm2
         pshufd $$0x55, %xmm2, %xmm0
         addss %xmm0, %xmm2
         movd %xmm2, $0"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 4
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  def self.bf16_l2_squared_f32_sse2(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 4).to_u64
    bits = 0_u32
    wide = n >= BF16_L2_SSE2_WIDE_MIN ? 1_u64 : 0_u64
    pa = a
    pb = b
    c = blocks
    asm("xorps %xmm2, %xmm2
         testq $3, $3
         jz 2f
         pxor %xmm4, %xmm4
         testq $7, $7
         jz 3f
         xorps %xmm8, %xmm8
         xorps %xmm9, %xmm9
         xorps %xmm10, %xmm10
         4:
         movq ($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq ($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm2
         movq 8($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq 8($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm8
         movq 16($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq 16($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm9
         movq 24($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq 24($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm10
         addq $$32, $1
         addq $$32, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         addps %xmm9, %xmm2
         addps %xmm10, %xmm8
         addps %xmm8, %xmm2
         3:
         testq $3, $3
         jz 2f
         1:
         movq ($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq ($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm2
         addq $$8, $1
         addq $$8, $2
         decq $3
         jnz 1b
         2:
         movhlps %xmm2, %xmm0
         addps %xmm0, %xmm2
         pshufd $$0x55, %xmm2, %xmm0
         addss %xmm0, %xmm2
         movd %xmm2, $0"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks), "r"(wide)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm8", "xmm9", "xmm10", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 4
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  {% if KEEP_BF16_SSE2 %}@[TargetFeature("-avx")]{% end %}
  def self.bf16_add_sse2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         movdqu 0($8), %xmm8
         movdqu 32($8), %xmm9
         movdqu 64($8), %xmm10
         movdqu 96($8), %xmm11
         movdqu 128($8), %xmm12
         pxor %xmm13, %xmm13
         1:
         movq ($1), %xmm1
         movdqa %xmm13, %xmm0
         punpcklwd %xmm1, %xmm0
         movq ($2), %xmm2
         movdqa %xmm13, %xmm1
         punpcklwd %xmm2, %xmm1
         addps %xmm1, %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm8, %xmm1
         pcmpeqd %xmm13, %xmm1
         movdqa %xmm0, %xmm2
         pand %xmm9, %xmm2
         movdqa %xmm1, %xmm3
         pandn %xmm0, %xmm3
         pand %xmm1, %xmm2
         por %xmm2, %xmm3
         movdqa %xmm3, %xmm4
         psrld $$16, %xmm4
         pand %xmm11, %xmm4
         paddd %xmm10, %xmm4
         paddd %xmm3, %xmm4
         psrld $$16, %xmm4
         movaps %xmm0, %xmm5
         cmpunordps %xmm0, %xmm5
         movdqa %xmm0, %xmm6
         psrld $$16, %xmm6
         por %xmm12, %xmm6
         movdqa %xmm5, %xmm7
         pandn %xmm4, %xmm7
         pand %xmm5, %xmm6
         por %xmm6, %xmm7
         pshuflw $$0xD8, %xmm7, %xmm7
         pshufhw $$0xD8, %xmm7, %xmm7
         pshufd $$0xD8, %xmm7, %xmm7
         movq %xmm7, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $0
         decq $3
         jnz 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) + SIMD::BF16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  {% if KEEP_BF16_SSE2 %}@[TargetFeature("-avx")]{% end %}
  def self.bf16_sub_sse2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         movdqu 0($8), %xmm8
         movdqu 32($8), %xmm9
         movdqu 64($8), %xmm10
         movdqu 96($8), %xmm11
         movdqu 128($8), %xmm12
         pxor %xmm13, %xmm13
         1:
         movq ($1), %xmm1
         movdqa %xmm13, %xmm0
         punpcklwd %xmm1, %xmm0
         movq ($2), %xmm2
         movdqa %xmm13, %xmm1
         punpcklwd %xmm2, %xmm1
         subps %xmm1, %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm8, %xmm1
         pcmpeqd %xmm13, %xmm1
         movdqa %xmm0, %xmm2
         pand %xmm9, %xmm2
         movdqa %xmm1, %xmm3
         pandn %xmm0, %xmm3
         pand %xmm1, %xmm2
         por %xmm2, %xmm3
         movdqa %xmm3, %xmm4
         psrld $$16, %xmm4
         pand %xmm11, %xmm4
         paddd %xmm10, %xmm4
         paddd %xmm3, %xmm4
         psrld $$16, %xmm4
         movaps %xmm0, %xmm5
         cmpunordps %xmm0, %xmm5
         movdqa %xmm0, %xmm6
         psrld $$16, %xmm6
         por %xmm12, %xmm6
         movdqa %xmm5, %xmm7
         pandn %xmm4, %xmm7
         pand %xmm5, %xmm6
         por %xmm6, %xmm7
         pshuflw $$0xD8, %xmm7, %xmm7
         pshufhw $$0xD8, %xmm7, %xmm7
         pshufd $$0xD8, %xmm7, %xmm7
         movq %xmm7, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $0
         decq $3
         jnz 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  {% if KEEP_BF16_SSE2 %}@[TargetFeature("-avx")]{% end %}
  def self.bf16_mul_sse2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         movdqu 0($8), %xmm8
         movdqu 32($8), %xmm9
         movdqu 64($8), %xmm10
         movdqu 96($8), %xmm11
         movdqu 128($8), %xmm12
         pxor %xmm13, %xmm13
         1:
         movq ($1), %xmm1
         movdqa %xmm13, %xmm0
         punpcklwd %xmm1, %xmm0
         movq ($2), %xmm2
         movdqa %xmm13, %xmm1
         punpcklwd %xmm2, %xmm1
         mulps %xmm1, %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm8, %xmm1
         pcmpeqd %xmm13, %xmm1
         movdqa %xmm0, %xmm2
         pand %xmm9, %xmm2
         movdqa %xmm1, %xmm3
         pandn %xmm0, %xmm3
         pand %xmm1, %xmm2
         por %xmm2, %xmm3
         movdqa %xmm3, %xmm4
         psrld $$16, %xmm4
         pand %xmm11, %xmm4
         paddd %xmm10, %xmm4
         paddd %xmm3, %xmm4
         psrld $$16, %xmm4
         movaps %xmm0, %xmm5
         cmpunordps %xmm0, %xmm5
         movdqa %xmm0, %xmm6
         psrld $$16, %xmm6
         por %xmm12, %xmm6
         movdqa %xmm5, %xmm7
         pandn %xmm4, %xmm7
         pand %xmm5, %xmm6
         por %xmm6, %xmm7
         pshuflw $$0xD8, %xmm7, %xmm7
         pshufhw $$0xD8, %xmm7, %xmm7
         pshufd $$0xD8, %xmm7, %xmm7
         movq %xmm7, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $0
         decq $3
         jnz 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) * SIMD::BF16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  {% if KEEP_BF16_SSE2 %}@[TargetFeature("-avx")]{% end %}
  def self.bf16_div_sse2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         movdqu 0($8), %xmm8
         movdqu 32($8), %xmm9
         movdqu 64($8), %xmm10
         movdqu 96($8), %xmm11
         movdqu 128($8), %xmm12
         pxor %xmm13, %xmm13
         1:
         movq ($1), %xmm1
         movdqa %xmm13, %xmm0
         punpcklwd %xmm1, %xmm0
         movq ($2), %xmm2
         movdqa %xmm13, %xmm1
         punpcklwd %xmm2, %xmm1
         divps %xmm1, %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm8, %xmm1
         pcmpeqd %xmm13, %xmm1
         movdqa %xmm0, %xmm2
         pand %xmm9, %xmm2
         movdqa %xmm1, %xmm3
         pandn %xmm0, %xmm3
         pand %xmm1, %xmm2
         por %xmm2, %xmm3
         movdqa %xmm3, %xmm4
         psrld $$16, %xmm4
         pand %xmm11, %xmm4
         paddd %xmm10, %xmm4
         paddd %xmm3, %xmm4
         psrld $$16, %xmm4
         movaps %xmm0, %xmm5
         cmpunordps %xmm0, %xmm5
         movdqa %xmm0, %xmm6
         psrld $$16, %xmm6
         por %xmm12, %xmm6
         movdqa %xmm5, %xmm7
         pandn %xmm4, %xmm7
         pand %xmm5, %xmm6
         por %xmm6, %xmm7
         pshuflw $$0xD8, %xmm7, %xmm7
         pshufhw $$0xD8, %xmm7, %xmm7
         pshufd $$0xD8, %xmm7, %xmm7
         movq %xmm7, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $0
         decq $3
         jnz 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) / SIMD::BF16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  {% if KEEP_BF16_SSE2 %}@[TargetFeature("-avx")]{% end %}
  def self.bf16_fma_sse2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), c : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    pc = c
    cnt = blocks
    asm("testq $4, $4
         jz 2f
         movdqu 0($10), %xmm8
         movdqu 32($10), %xmm9
         movdqu 64($10), %xmm10
         movdqu 96($10), %xmm11
         movdqu 128($10), %xmm12
         pxor %xmm13, %xmm13
         1:
         movq ($1), %xmm1
         movdqa %xmm13, %xmm0
         punpcklwd %xmm1, %xmm0
         movq ($2), %xmm2
         movdqa %xmm13, %xmm1
         punpcklwd %xmm2, %xmm1
         movq ($3), %xmm3
         movdqa %xmm13, %xmm2
         punpcklwd %xmm3, %xmm2
         cvtps2pd %xmm0, %xmm3
         cvtps2pd %xmm1, %xmm4
         cvtps2pd %xmm2, %xmm5
         mulpd %xmm4, %xmm3
         addpd %xmm5, %xmm3
         cvtpd2ps %xmm3, %xmm3
         movhlps %xmm0, %xmm0
         movhlps %xmm1, %xmm1
         movhlps %xmm2, %xmm2
         cvtps2pd %xmm0, %xmm4
         cvtps2pd %xmm1, %xmm5
         cvtps2pd %xmm2, %xmm6
         mulpd %xmm5, %xmm4
         addpd %xmm6, %xmm4
         cvtpd2ps %xmm4, %xmm4
         movlhps %xmm4, %xmm3
         movaps %xmm3, %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm8, %xmm1
         pcmpeqd %xmm13, %xmm1
         movdqa %xmm0, %xmm2
         pand %xmm9, %xmm2
         movdqa %xmm1, %xmm3
         pandn %xmm0, %xmm3
         pand %xmm1, %xmm2
         por %xmm2, %xmm3
         movdqa %xmm3, %xmm4
         psrld $$16, %xmm4
         pand %xmm11, %xmm4
         paddd %xmm10, %xmm4
         paddd %xmm3, %xmm4
         psrld $$16, %xmm4
         movaps %xmm0, %xmm5
         cmpunordps %xmm0, %xmm5
         movdqa %xmm0, %xmm6
         psrld $$16, %xmm6
         por %xmm12, %xmm6
         movdqa %xmm5, %xmm7
         pandn %xmm4, %xmm7
         pand %xmm5, %xmm6
         por %xmm6, %xmm7
         pshuflw $$0xD8, %xmm7, %xmm7
         pshufhw $$0xD8, %xmm7, %xmm7
         pshufd $$0xD8, %xmm7, %xmm7
         movq %xmm7, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $3
         addq $$8, $0
         decq $4
         jnz 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(pc), "=r"(cnt)
            : "0"(dst), "1"(a), "2"(b), "3"(c), "4"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = bf16_fma_scalar(a[i], b[i], c[i])
      i += 1
    end
  end
end
