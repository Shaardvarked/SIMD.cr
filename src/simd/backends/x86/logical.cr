module SIMD::X86::SSE2
  def self.bit_not_bytes(dst : Pointer(UInt8), src : Pointer(UInt8), bytes : Int64) : Nil
    stop = bytes & ~15_i64
    done = 0_i64
    asm("xorq $0, $0
         testq $3, $3
         jz 2f
         pcmpeqd %xmm1, %xmm1
         1:
         movdqu ($2,$0), %xmm0
         pxor %xmm1, %xmm0
         movdqu %xmm0, ($1,$0)
         addq $$16, $0
         cmpq $3, $0
         jb 1b
         2:"
            : "=&r"(done) : "r"(dst), "r"(src), "r"(stop)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
    while done < bytes
      dst[done] = ~src[done]
      done += 1
    end
  end

  def self.bit_andnot_bytes(dst : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), bytes : Int64) : Nil
    stop = bytes & ~15_i64
    done = 0_i64
    asm("xorq $0, $0
         testq $4, $4
         jz 2f
         1:
         movdqu ($2,$0), %xmm0
         movdqu ($3,$0), %xmm1
         pandn %xmm0, %xmm1
         movdqu %xmm1, ($1,$0)
         addq $$16, $0
         cmpq $4, $0
         jb 1b
         2:"
            : "=&r"(done) : "r"(dst), "r"(a), "r"(b), "r"(stop)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
    while done < bytes
      dst[done] = a[done] & ~b[done]
      done += 1
    end
  end
end

module SIMD::X86::AVX2
  # The dispatchers pass bytes, so one kernel serves every lane width. Each
  # is inlined where it is called, around one that runs its loops in one asm
  # statement (`stream_loops`, avx2/numeric.cr).
  @[AlwaysInline]
  def self.bit_not_bytes(dst : Pointer(UInt8), src : Pointer(UInt8), bytes : Int64) : Nil
    bit_not_bytes_avx2(dst, src, bytes)
  end

  # XOR with all ones, built once in `%K0`.
  @[TargetFeature("+avx2")]
  def self.bit_not_bytes_avx2(dest : Pointer(UInt8), left : Pointer(UInt8), n : Int64) : Nil
    i = 0_i64
    right = left
    stream_loops UInt8, 16, 1, "vpxor %K0, %A, %A",
      setup: "vpcmpeqd %K0, %K0, %K0"
    Scalar.bit_not(Slice.new(dest + i, (n - i).to_i32), Slice.new(left + i, (n - i).to_i32)) if i < n
  end

  @[AlwaysInline]
  def self.bit_andnot_bytes(dst : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), bytes : Int64) : Nil
    bit_andnot_bytes_avx2(dst, b, a, bytes)
  end

  # `right & ~left`, so `a & ~b` takes `b` as `left`: VPANDN complements the
  # register it is given, `%A`, and reads `right` from memory (`%M`).
  @[TargetFeature("+avx2")]
  def self.bit_andnot_bytes_avx2(dest : Pointer(UInt8), left : Pointer(UInt8), right : Pointer(UInt8), n : Int64) : Nil
    i = 0_i64
    stream_loops UInt8, 16, 2, "vpandn %M, %A, %A"
    if i < n
      rest = (n - i).to_i32
      Scalar.bit_andnot(Slice.new(dest + i, rest), Slice.new(right + i, rest), Slice.new(left + i, rest))
    end
  end
end
