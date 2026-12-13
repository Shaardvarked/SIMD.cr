module SIMD::X86::SSE2
  # Hoist a uniform shift count and vector loop into one LLVM-opaque asm region.
  macro vector_shift(name, opcode, element_type = UInt32)
    def self.{{name.id}}(dst : Slice({{element_type}}), input : Slice({{element_type}}), count : UInt32) : Nil
      limit = dst.size.to_i64 & -4_i64
      offset = 0_i64
      if limit > 0
        dest, source = dst.to_unsafe, input.to_unsafe
        {% if name.stringify == "rotate_left" || name.stringify == "rotate_right" %}
          amount = (count & 31_u32).to_u64
          inverse = (32_u32 - (count & 31_u32)).to_u64
          asm("movq $3, %xmm2
               movq $4, %xmm3
               xorq $0, $0
             1:
               movdqu ($2,$0,4), %xmm0
               movdqa %xmm0, %xmm1
               {% if name.stringify == "rotate_right" %}psrld{% else %}pslld{% end %} %xmm2, %xmm0
               {% if name.stringify == "rotate_right" %}pslld{% else %}psrld{% end %} %xmm3, %xmm1
               por %xmm1, %xmm0
               movdqu %xmm0, ($1,$0,4)
               addq $$4, $0
               cmpq $5, $0
               jb 1b"
               : "=&r"(offset)
               : "r"(dest), "r"(source), "r"(amount), "r"(inverse), "r"(limit)
               : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory" : "volatile")
        {% else %}
          asm("movq $3, %xmm2
               xorq $0, $0
             1:
               movdqu ($2,$0,4), %xmm0
               {{opcode.id}} %xmm2, %xmm0
               movdqu %xmm0, ($1,$0,4)
               addq $$4, $0
               cmpq $4, $0
               jb 1b"
               : "=&r"(offset)
               : "r"(dest), "r"(source), "r"(count.to_u64), "r"(limit)
               : "xmm0", "xmm2", "cc", "memory" : "volatile")
        {% end %}
      end
      SIMD::Loops.shift_tail({{name}}, {{element_type}}, dst.to_unsafe, input.to_unsafe, count, offset, dst.size)
    end
  end

  vector_shift shift_left, pslld
  vector_shift shift_right, psrld
  vector_shift rotate_left, pslld
  vector_shift shift_right_arithmetic, psrad, Int32
  vector_shift rotate_right, psrld

  def self.sum_widened(input : Bytes) : UInt64
    return Scalar.sum_widened(input) if input.size < 16
    base = input.to_unsafe
    limit = (input.size & ~15).to_u64
    offset = 0_u64
    total = 0_u64
    asm("xorq $0, $0
           pxor %xmm0, %xmm0
           pxor %xmm1, %xmm1
         1:
           movdqu ($2,$0), %xmm2
           psadbw %xmm0, %xmm2
           paddq %xmm2, %xmm1
           addq $$16, $0
           cmpq $3, $0
           jb 1b
           movdqa %xmm1, %xmm2
           psrldq $$8, %xmm2
           paddq %xmm2, %xmm1
           movq %xmm1, $1"
            : "=&r"(offset), "=r"(total)
            : "r"(base), "r"(limit)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    # Consume processed-byte output across the asm boundary; post-asm tail
    # conditions must not depend on condition codes from the asm loop.
    i = offset.to_i
    while i < input.size
      total += input[i].to_u64
      i += 1
    end
    total
  end

  # Signed pair sums are at most 262,144 in magnitude per 8-element block.
  # Sign-extend that single Int32 block result before adding to Int64.
  def self.sum_widened(input : Slice(Int16)) : Int64
    return Scalar.sum_widened(input) if input.size < 8
    base = input.to_unsafe
    limit = (input.size & ~7).to_u64
    offset = 0_u64
    total = 0_i64
    asm("xorq $0, $0
           xorq $1, $1
           pcmpeqd %xmm7, %xmm7
           psrlw $$15, %xmm7
         1:
           movdqu ($2,$0,2), %xmm0
           pmaddwd %xmm7, %xmm0
           movdqa %xmm0, %xmm1
           psrldq $$8, %xmm1
           paddd %xmm1, %xmm0
           movdqa %xmm0, %xmm1
           psrldq $$4, %xmm1
           paddd %xmm1, %xmm0
           movd %xmm0, %r9d
           movslq %r9d, %r9
           addq %r9, $1
           addq $$8, $0
           cmpq $3, $0
           jb 1b"
            : "=&r"(offset), "=&r"(total)
            : "r"(base), "r"(limit)
            : "r9", "xmm0", "xmm1", "xmm7", "cc", "memory" : "volatile")
    i = offset.to_i
    while i < input.size
      total += SIMD::Unaligned.load(base + i, Int16).to_i64
      i += 1
    end
    total
  end
end

module SIMD::X86::AVX2
  # Each kernel is a slice method, inlined where it is called, around one that
  # takes the pointers, the length and the count (`stream_loops`,
  # avx2/numeric.cr). The count goes into `%xmm15` once, before the loops; a
  # rotation's two counts, `count & 31` and 32 minus that, into `%xmm15` and
  # `%xmm14`, from one 64-bit operand.
  macro vector_shift(name, opcode, element_type = UInt32, inverse = nil)
    @[AlwaysInline]
    def self.{{name.id}}(dst : Slice({{element_type}}), input : Slice({{element_type}}), count : UInt32) : Nil
      {{name.id}}_avx2(dst.to_unsafe, input.to_unsafe, dst.size, count)
    end

    @[TargetFeature("+avx2", cpu: "x86-64")]
    def self.{{name.id}}_avx2(dest : Pointer({{element_type}}), left : Pointer({{element_type}}), n : Int32, count : UInt32) : Nil
      i = 0_i64
      right = left
      {% if inverse %}
        amount = (count & 31_u32).to_u64
        counts = amount | (32_u64 &- amount).unsafe_shl(32)
        stream_loops {{element_type}}, 4, 1, "v{{opcode.id}} %xmm15, %A, %T0
                                             v{{inverse.id}} %xmm14, %A, %A
                                             vpor %T0, %A, %A",
          temps: 1, extra: counts,
          setup: "vmovq %E, %xmm15
                  vpsrlq $$32, %xmm15, %xmm14
                  vpmovzxdq %xmm15, %xmm15"
      {% else %}
        stream_loops {{element_type}}, 4, 1, "v{{opcode.id}} %xmm15, %A, %A",
          extra: count.to_u64, setup: "vmovq %E, %xmm15"
      {% end %}
      SIMD::Loops.shift_tail({{name}}, {{element_type}}, dest, left, count, i, n)
    end
  end

  vector_shift shift_left, pslld
  vector_shift shift_right, psrld
  vector_shift rotate_left, pslld, inverse: psrld
  vector_shift shift_right_arithmetic, psrad, Int32
  vector_shift rotate_right, psrld, inverse: pslld

  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.sum_widened(input : Bytes) : UInt64
    return SSE2.sum_widened(input) if input.size < 32
    base = input.to_unsafe
    limit = (input.size & ~31).to_u64
    offset = 0_u64
    total = 0_u64
    asm("xorq $0, $0
           vpxor %ymm7, %ymm7, %ymm7
           vpxor %ymm6, %ymm6, %ymm6
         1:
           vmovdqu ($2,$0), %ymm0
           vpsadbw %ymm7, %ymm0, %ymm0
           vpaddq %ymm0, %ymm6, %ymm6
           addq $$32, $0
           cmpq $3, $0
           jb 1b
           vextracti128 $$1, %ymm6, %xmm0
           vpaddq %xmm0, %xmm6, %xmm6
           vpsrldq $$8, %xmm6, %xmm0
           vpaddq %xmm0, %xmm6, %xmm6
           vmovq %xmm6, $1
           vzeroupper"
            : "=&r"(offset), "=r"(total)
            : "r"(base), "r"(limit)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    # Consume processed-byte output across the asm boundary; post-asm tail
    # conditions must not depend on condition codes from the asm loop.
    i = offset.to_i
    while i < input.size
      total += input[i].to_u64
      i += 1
    end
    total
  end

  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.sum_widened(input : Slice(Int16)) : Int64
    return SSE2.sum_widened(input) if input.size < 16
    base = input.to_unsafe
    limit16 = (input.size & ~15).to_u64
    limit32 = (input.size & ~31).to_u64
    offset = 0_u64
    total = 0_i64
    asm("xorq $0, $0
           vpxor %ymm6, %ymm6, %ymm6
           vpcmpeqd %ymm7, %ymm7, %ymm7
           vpsrlw $$15, %ymm7, %ymm7
           cmpq $4, $0
           jae 3f
         1:
           leaq 262144($0), %r9
           cmpq $4, %r9
           cmovaq $4, %r9
           vpxor %ymm4, %ymm4, %ymm4
           vpxor %ymm5, %ymm5, %ymm5
         2:
           vmovdqu ($2,$0,2), %ymm0
           vpmaddwd %ymm7, %ymm0, %ymm0
           vpaddd %ymm0, %ymm4, %ymm4
           vmovdqu 32($2,$0,2), %ymm1
           vpmaddwd %ymm7, %ymm1, %ymm1
           vpaddd %ymm1, %ymm5, %ymm5
           addq $$32, $0
           cmpq %r9, $0
           jb 2b
           vpaddd %ymm5, %ymm4, %ymm4
           vpmovsxdq %xmm4, %ymm0
           vextracti128 $$1, %ymm4, %xmm1
           vpmovsxdq %xmm1, %ymm1
           vpaddq %ymm0, %ymm6, %ymm6
           vpaddq %ymm1, %ymm6, %ymm6
           cmpq $4, $0
           jb 1b
         3:
           cmpq $3, $0
           jae 4f
           vmovdqu ($2,$0,2), %ymm0
           vpmaddwd %ymm7, %ymm0, %ymm0
           vpmovsxdq %xmm0, %ymm1
           vextracti128 $$1, %ymm0, %xmm0
           vpmovsxdq %xmm0, %ymm0
           vpaddq %ymm1, %ymm6, %ymm6
           vpaddq %ymm0, %ymm6, %ymm6
           addq $$16, $0
         4:
           vextracti128 $$1, %ymm6, %xmm0
           vpaddq %xmm0, %xmm6, %xmm6
           vpsrldq $$8, %xmm6, %xmm0
           vpaddq %xmm0, %xmm6, %xmm6
           vmovq %xmm6, $1
           vzeroupper"
            : "=&r"(offset), "=&r"(total)
            : "r"(base), "r"(limit16), "r"(limit32)
            : "r9", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    i = offset.to_i
    while i < input.size
      total += SIMD::Unaligned.load(base + i, Int16).to_i64
      i += 1
    end
    total
  end
end
