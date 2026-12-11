# Scratch: mul_high_i16 and bit_andnot_u8 kernels in three loop shapes, at
# destination offsets 0 and 8 elements, under AVX2: stream_loops as committed
# (loads a0 b0 a1 b1 ..., op in registers), stream_loops with the b operand
# folded into the op (elementwise_loops, #131's shape); kernels called
# directly.
require "../src/simd"

module SIMD::X86::AVX2
  @[TargetFeature("+avx2")]
  def self.mul_high_fold_avx2(dest : Pointer(Int16), left : Pointer(Int16), right : Pointer(Int16), n : Int32) : Nil
    i = 0_i64
    elementwise_loops Int16, 8, movdqu, pmulhw, movdqu
    while i < n
      dest[i] = ((left[i].to_i32 * right[i].to_i32) >> 16).to_i16!
      i += 1
    end
  end

  # a & ~b: load b, VPANDN with a from memory (~b & a).
  @[TargetFeature("+avx2")]
  def self.andnot_fold_avx2(dest : Pointer(UInt8), b : Pointer(UInt8), a : Pointer(UInt8), n : Int32) : Nil
    i = 0_i64
    left = b
    right = a
    elementwise_loops UInt8, 16, movdqu, pandn, movdqu
    while i < n
      dest[i] = a[i] & ~b[i]
      i += 1
    end
  end
end

module FoldBench
  BUDGET  = 2_000_000
  BATCHES =         7

  def self.time(n : Int32, & : ->) : Float64
    reps = Math.max(BUDGET // n, 32)
    yield
    samples = Array(Float64).new(BATCHES) do
      start = Time.instant
      reps.times { yield }
      (Time.instant - start).total_nanoseconds / reps
    end
    samples.sort[BATCHES // 2]
  end

  def self.run
    puts "n off mh_stream mh_fold an_stream an_fold"
    [256, 1024, 4096, 16384].each do |n|
      [0, 8].each do |off|
        a = Slice(Int16).new(n) { |i| (i &* 37 &+ 11).to_i16! }
        b = Slice(Int16).new(n) { |i| (i &* 91 &+ 200).to_i16! }
        d = Slice(Int16).new(n + off)[off, n]
        x = Slice(UInt8).new(n) { |i| (i &* 37 &+ 11).to_u8! }
        y = Slice(UInt8).new(n) { |i| (i &* 91 &+ 200).to_u8! }
        z = Slice(UInt8).new(n + off)[off, n]
        z2 = Slice(UInt8).new(n)
        SIMD.mul_high(d, a, b, backend: SIMD::Backend::AVX2)
        d2 = Slice(Int16).new(n)
        SIMD::X86::AVX2.mul_high_fold_avx2(d2.to_unsafe, a.to_unsafe, b.to_unsafe, n)
        abort "mul_high" unless d == d2
        SIMD.bit_andnot(z, x, y, backend: SIMD::Backend::AVX2)
        SIMD::X86::AVX2.andnot_fold_avx2(z2.to_unsafe, y.to_unsafe, x.to_unsafe, n)
        abort "andnot" unless z == z2
        row = [
          time(n) { SIMD::X86::AVX2.mul_high_avx2(d.to_unsafe, a.to_unsafe, b.to_unsafe, n) },
          time(n) { SIMD::X86::AVX2.mul_high_fold_avx2(d.to_unsafe, a.to_unsafe, b.to_unsafe, n) },
          time(n) { SIMD::X86::AVX2.bit_andnot_bytes_avx2(z.to_unsafe, x.to_unsafe, y.to_unsafe, n.to_i64) },
          time(n) { SIMD::X86::AVX2.andnot_fold_avx2(z.to_unsafe, y.to_unsafe, x.to_unsafe, n) },
        ]
        puts "#{n} #{off} #{row.map(&.round(1)).join(' ')}"
      end
    end
  end
end

FoldBench.run
