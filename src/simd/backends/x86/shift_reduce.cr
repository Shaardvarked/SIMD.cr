module SIMD::X86::SSE2
  # Hoist a uniform shift count and vector loop into one LLVM-opaque asm region.
  macro vector_shift(name, opcode, element_type = UInt32)
    def self.{{name.id}}(dst : Slice({{element_type}}), input : Slice({{element_type}}), count : UInt32) : Nil
      limit = (dst.size & ~3).to_u64
      offset = 0_u64
      if limit > 0_u64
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
      i = offset.to_i
      if i < dst.size
        Scalar.{{name.id}}(dst[i, dst.size - i], input[i, dst.size - i], count)
      end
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
      total += input[i].to_i64
      i += 1
    end
    total
  end
end

module SIMD::X86::AVX2
  # Same count-hoisting as SSE2, with eight UInt32 lanes per block.
  macro vector_shift(name, opcode, element_type = UInt32)
    @[TargetFeature("+avx2")]
    def self.{{name.id}}(dst : Slice({{element_type}}), input : Slice({{element_type}}), count : UInt32) : Nil
      limit = (dst.size & ~7).to_u64
      offset = 0_u64
      if limit > 0_u64
        dest, source = dst.to_unsafe, input.to_unsafe
        {% if name.stringify == "rotate_left" || name.stringify == "rotate_right" %}
          amount = (count & 31_u32).to_u64
          inverse = (32_u32 - (count & 31_u32)).to_u64
          asm("vmovq $3, %xmm2
               vmovq $4, %xmm3
               xorq $0, $0
             1:
               vmovdqu ($2,$0,4), %ymm0
               v{% if name.stringify == "rotate_right" %}psrld{% else %}pslld{% end %} %xmm2, %ymm0, %ymm1
               v{% if name.stringify == "rotate_right" %}pslld{% else %}psrld{% end %} %xmm3, %ymm0, %ymm0
               vpor %ymm1, %ymm0, %ymm0
               vmovdqu %ymm0, ($1,$0,4)
               addq $$8, $0
               cmpq $5, $0
               jb 1b"
               : "=&r"(offset)
               : "r"(dest), "r"(source), "r"(amount), "r"(inverse), "r"(limit)
               : "ymm0", "ymm1", "ymm2", "ymm3", "cc", "memory" : "volatile")
        {% else %}
          asm("vmovq $3, %xmm2
               xorq $0, $0
             1:
               vmovdqu ($2,$0,4), %ymm0
               v{{opcode.id}} %xmm2, %ymm0, %ymm0
               vmovdqu %ymm0, ($1,$0,4)
               addq $$8, $0
               cmpq $4, $0
               jb 1b"
               : "=&r"(offset)
               : "r"(dest), "r"(source), "r"(count.to_u64), "r"(limit)
               : "ymm0", "ymm2", "cc", "memory" : "volatile")
        {% end %}
      end
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      i = offset.to_i
      if dst.size - i >= 4
        SSE2.{{name.id}}(dst[i, 4], input[i, 4], count)
        i += 4
      end
      if i < dst.size
        Scalar.{{name.id}}(dst[i, dst.size - i], input[i, dst.size - i], count)
      end
    end
  end

  # A 128-bit VEX tail shares the hoisted shift count with the AVX2 loop,
  # avoiding a second SSE2 call on 4-lane remainders.
  @[TargetFeature("+avx2")]
  def self.shift_right_arithmetic(dst : Slice(Int32), input : Slice(Int32), count : UInt32) : Nil
    vector_limit = (dst.size & ~7).to_u64
    narrow_limit = (dst.size & ~3).to_u64
    offset = 0_u64
    if narrow_limit > 0_u64
      dest, source = dst.to_unsafe, input.to_unsafe
      asm("vmovq $3, %xmm2
           xorq $0, $0
           cmpq $4, $0
           jae 2f
         1:
           vmovdqu ($2,$0,4), %ymm0
           vpsrad %xmm2, %ymm0, %ymm0
           vmovdqu %ymm0, ($1,$0,4)
           addq $$8, $0
           cmpq $4, $0
           jb 1b
         2:
           cmpq $5, $0
           jae 3f
           vmovdqu ($2,$0,4), %xmm0
           vpsrad %xmm2, %xmm0, %xmm0
           vmovdqu %xmm0, ($1,$0,4)
           addq $$4, $0
         3:"
              : "=&r"(offset)
              : "r"(dest), "r"(source), "r"(count.to_u64), "r"(vector_limit), "r"(narrow_limit)
              : "ymm0", "ymm2", "cc", "memory" : "volatile")
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    # At most three elements remain.  Avoid constructing two Slice views
    # and invoking a second scalar function for this tiny tail.
    i = offset.to_i
    if i < dst.size
      dest, source = dst.to_unsafe, input.to_unsafe
      if count >= 32_u32
        while i < dst.size
          dest[i] = source[i] < 0 ? -1_i32 : 0_i32
          i += 1
        end
      else
        while i < dst.size
          dest[i] = source[i] >> count
          i += 1
        end
      end
    end
  end

  @[TargetFeature("+avx2")]
  def self.rotate_right(dst : Slice(UInt32), input : Slice(UInt32), count : UInt32) : Nil
    vector_limit = (dst.size & ~7).to_u64
    narrow_limit = (dst.size & ~3).to_u64
    offset = 0_u64
    if narrow_limit > 0_u64
      dest, source = dst.to_unsafe, input.to_unsafe
      amount = (count & 31_u32).to_u64
      inverse = (32_u32 - (count & 31_u32)).to_u64
      asm("vmovq $3, %xmm2
           vmovq $4, %xmm3
           xorq $0, $0
           cmpq $5, $0
           jae 2f
         1:
           vmovdqu ($2,$0,4), %ymm0
           vpsrld %xmm2, %ymm0, %ymm1
           vpslld %xmm3, %ymm0, %ymm0
           vpor %ymm1, %ymm0, %ymm0
           vmovdqu %ymm0, ($1,$0,4)
           addq $$8, $0
           cmpq $5, $0
           jb 1b
         2:
           cmpq $6, $0
           jae 3f
           vmovdqu ($2,$0,4), %xmm0
           vpsrld %xmm2, %xmm0, %xmm1
           vpslld %xmm3, %xmm0, %xmm0
           vpor %xmm1, %xmm0, %xmm0
           vmovdqu %xmm0, ($1,$0,4)
           addq $$4, $0
         3:"
              : "=&r"(offset)
              : "r"(dest), "r"(source), "r"(amount), "r"(inverse), "r"(vector_limit), "r"(narrow_limit)
              : "ymm0", "ymm1", "ymm2", "ymm3", "cc", "memory" : "volatile")
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    i = offset.to_i
    if i < dst.size
      dest, source = dst.to_unsafe, input.to_unsafe
      amount = count & 31_u32
      if amount == 0_u32
        while i < dst.size
          dest[i] = source[i]
          i += 1
        end
      else
        inverse = 32_u32 - amount
        while i < dst.size
          value = source[i]
          dest[i] = (value >> amount) | (value << inverse)
          i += 1
        end
      end
    end
  end

  vector_shift shift_left, pslld
  vector_shift shift_right, psrld
  vector_shift rotate_left, pslld

  @[TargetFeature("+avx2")]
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
    # Consume processed-byte output across the asm boundary; post-asm tail
    # conditions must not depend on condition codes from the asm loop.
    i = offset.to_i
    while i < input.size
      total += input[i].to_u64
      i += 1
    end
    total
  end

  @[TargetFeature("+avx2")]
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
    i = offset.to_i
    while i < input.size
      total += input[i].to_i64
      i += 1
    end
    total
  end
end
