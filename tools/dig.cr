# Where do SIMD.add's extra ns at 16 elements go on x86? Variants of one call.
require "simd"

module K
  # Ours, as shipped (AVX2 kernel), minus the vzeroupper.
  @[TargetFeature("+avx2")]
  def self.ours_novz(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    dest = dst.to_unsafe; left = a.to_unsafe; right = b.to_unsafe
    i = 0
    while i <= dst.size - 8
      asm("vmovups ($1), %ymm0
           vaddps ($2), %ymm0, %ymm0
           vmovups %ymm0, ($0)" :: "r"(dest + i), "r"(left + i), "r"(right + i) : "ymm0", "memory" : "volatile")
      i += 8
    end
    while i < dst.size
      dst[i] = a[i] + b[i]; i += 1
    end
  end

  # Same, no TargetFeature, with vzeroupper.
  def self.plain_vz(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    dest = dst.to_unsafe; left = a.to_unsafe; right = b.to_unsafe
    i = 0
    while i <= dst.size - 8
      asm("vmovups ($1), %ymm0
           vaddps ($2), %ymm0, %ymm0
           vmovups %ymm0, ($0)" :: "r"(dest + i), "r"(left + i), "r"(right + i) : "ymm0", "memory" : "volatile")
      i += 8
    end
    while i < dst.size
      dst[i] = a[i] + b[i]; i += 1
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
  end

  # Same, no TargetFeature, no vzeroupper (their shape).
  def self.plain_novz(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    dest = dst.to_unsafe; left = a.to_unsafe; right = b.to_unsafe
    i = 0
    while i <= dst.size - 8
      asm("vmovups ($1), %ymm0
           vaddps ($2), %ymm0, %ymm0
           vmovups %ymm0, ($0)" :: "r"(dest + i), "r"(left + i), "r"(right + i) : "ymm0", "memory" : "volatile")
      i += 8
    end
    while i < dst.size
      dst[i] = a[i] + b[i]; i += 1
    end
  end

  # Pointer-and-length kernel: four register arguments.
  @[TargetFeature("+avx2")]
  def self.avx2_ptr(dest : Float32*, left : Float32*, right : Float32*, n : Int32) : Nil
    i = 0
    while i <= n - 8
      asm("vmovups ($1), %ymm0
           vaddps ($2), %ymm0, %ymm0
           vmovups %ymm0, ($0)" :: "r"(dest + i), "r"(left + i), "r"(right + i) : "ymm0", "memory" : "volatile")
      i += 8
    end
    while i < n
      dest[i] = left[i] + right[i]; i += 1
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
  end

  @[AlwaysInline]
  def self.pick(backend : SIMD::Backend, n : Int32) : SIMD::Backend
    if backend.auto?
      return SIMD::Backend::Scalar if n < 4
      return SIMD::Backend::AVX2 if SIMD::CPU::FEATURES.avx2? && n >= 8
      return SIMD::Backend::SSE2
    end
    SIMD::CPU.validate!(backend)
    backend.family
  end

  # SIMD.add's checks, one resolve, inlined, then the pointer kernel.
  def self.lite(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32), backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    n = dst.size
    sel = pick(backend, n)
    raise ArgumentError.new("length mismatch") unless n == a.size && n == b.size
    raise ArgumentError.new("destination slice is read-only") if dst.read_only?
    d = dst.to_unsafe.address; x = a.to_unsafe.address; y = b.to_unsafe.address; bytes = n.to_u64 * 4
    if (d != x && (d < x ? x &- d < bytes : d &- x < bytes)) || (d != y && (d < y ? y &- d < bytes : d &- y < bytes))
      raise ArgumentError.new("partial overlap with destination is not supported") if n > 0
    end
    if sel.avx2?
      avx2_ptr(dst.to_unsafe, a.to_unsafe, b.to_unsafe, n)
    else
      SIMD.add(dst, a, b, backend: sel)
    end
  end
end

BUDGET = 4_000_000
def time_op(n : Int32, &blk : -> _) : Float64
  reps = Math.max(BUDGET // n, 16)
  blk.call
  s = Array(Float64).new(9) do
    t0 = Time.instant
    reps.times { blk.call }
    (Time.instant - t0).total_nanoseconds / reps
  end
  s.sort[4]
end

[8, 16, 32, 64, 256, 1024].each do |n|
  a = Slice(Float32).new(n) { |i| i.to_f32 }
  b = Slice(Float32).new(n) { |i| (2 * i).to_f32 }
  d = Slice(Float32).new(n)
  print n
  print " ", time_op(n) { SIMD.add(d, a, b) }.round(2)
  print " ", time_op(n) { SIMD.add(d, a, b, backend: SIMD::Backend::AVX2) }.round(2)
  print " ", time_op(n) { SIMD.add(d, a, b, backend: SIMD::Backend::SSE2) }.round(2)
  print " ", time_op(n) { SIMD::X86::AVX2.add(d, a, b) }.round(2)
  print " ", time_op(n) { SIMD::X86::SSE2.add(d, a, b) }.round(2)
  print " ", time_op(n) { K.ours_novz(d, a, b) }.round(2)
  print " ", time_op(n) { K.plain_vz(d, a, b) }.round(2)
  print " ", time_op(n) { K.plain_novz(d, a, b) }.round(2)
  print " ", time_op(n) { K.avx2_ptr(d.to_unsafe, a.to_unsafe, b.to_unsafe, n) }.round(2)
  print " ", time_op(n) { K.lite(d, a, b) }.round(2)
  puts
end
