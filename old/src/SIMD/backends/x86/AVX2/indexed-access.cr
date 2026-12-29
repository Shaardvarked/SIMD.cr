# Indexed reads and writes. AVX2 has gather instructions, but they were slower
# than the loads below on every AMD CPU timed (docs/history/BENCHMARKS.md). It
# has none for writes, so scatter only checks its indices here.
module SIMD::X86::AVX2
  # Checks every index and then gathers. One outside `src` raises before the
  # first write. `dst` must be apart from both inputs, and there must be at
  # least eight indices.
  #
  # It raises here, not in the caller, which would have to save six registers
  # across the call to name the index.
  @[AlwaysInline]
  def self.gather(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32)) : Nil
    gather_avx2(dst.to_unsafe, src.to_unsafe, indices.to_unsafe, indices.size, src.size)
  end

  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.gather_avx2(to : Pointer(UInt32), from : Pointer(UInt32), at : Pointer(Int32), count : Int32, size : Int32) : Nil
    check_indices(at, count, size, "source")
    copy_indexed(to, from, at, count.to_i64)
    SIMD::X86.finish_win64_avx
  end

  # As `gather`, for writes: checks every index against `dst`, then copies.
  @[AlwaysInline]
  def self.scatter(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32)) : Nil
    scatter_avx2(dst.to_unsafe, src.to_unsafe, indices.to_unsafe, indices.size, dst.size)
  end

  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.scatter_avx2(to : Pointer(UInt32), from : Pointer(UInt32), at : Pointer(Int32), count : Int32, size : Int32) : Nil
    check_indices(at, count, size, "destination")
    Scalar.scatter(Slice.new(to, size), Slice.new(from, count), Slice.new(at, count))
    SIMD::X86.finish_win64_avx
  end

  # Raises unless every index is below `size`. There must be at least eight.
  private macro check_indices(at, count, size, slice)
    # The largest index, read as unsigned. Two overlapped vectors cover up to
    # 16 indices and four up to 32. From 33 it takes four a step, and the last
    # four overlap the ones before.
    %max = 0_u32
    %at, %left = {{at}}, {{count}}.to_i64
    %ending = %at + %left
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
            : "=&r"(%max), "=&r"(%at), "=&r"(%left)
            : "r"(%ending), "1"(%at), "2"(%left)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD.reject_index(Slice.new({{at}}, {{count}}), {{size}}, {{slice}}) if %max >= {{size}}.to_u32!
  end

  # Loads eight values into two vectors a step, so that two stores write them.
  # The last eight go over the end of the ones before.
  private macro copy_indexed(to, from, at, n)
    %to, %from, %at, %left = {{to}}, {{from}}, {{at}}, {{n}} &- 8
    asm("testq $2, $2
         je 2f
         1:
         {% for last in [false, true] %}
           {% if last %}
             leaq ($0,$2,4), $0
             leaq ($1,$2,4), $1
             2:
           {% end %}
           {% for half in [0, 1] %}
             movl {{half * 16}}($1), %r8d
             movl {{half * 16 + 4}}($1), %r9d
             movl {{half * 16 + 8}}($1), %r10d
             movl {{half * 16 + 12}}($1), %r11d
             vmovd ($3,%r8,4), %xmm{{half}}
             vpinsrd $$1, ($3,%r9,4), %xmm{{half}}, %xmm{{half}}
             vpinsrd $$2, ($3,%r10,4), %xmm{{half}}, %xmm{{half}}
             vpinsrd $$3, ($3,%r11,4), %xmm{{half}}, %xmm{{half}}
           {% end %}
           vmovdqu %xmm0, ($0)
           vmovdqu %xmm1, 16($0)
           {% unless last %}
             addq $$32, $0
             addq $$32, $1
             subq $$8, $2
             ja 1b
           {% end %}
         {% end %}"
            : "=&r"(%to), "=&r"(%at), "=&r"(%left)
            : "r"(%from), "0"(%to), "1"(%at), "2"(%left)
            : "r8", "r9", "r10", "r11", "xmm0", "xmm1", "cc", "memory" : "volatile")
  end
end
