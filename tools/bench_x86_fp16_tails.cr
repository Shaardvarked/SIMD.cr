require "../src/simd/half_float"

# Scratch benchmark (bench/ branch only): x86 FP16 kernels whose last
# elements convert with F16C, against the library's, which use the scalar
# oracles. Ratios are the library kernel's time over the variant's.

{% if flag?(:x86_64) %}
module SIMD::HalfFloatDetail
  @[AlwaysInline]
  def self.f16c_to_scratch(h : UInt16) : Float32
    bits = 0_u32
    asm("vmovd ${1:k}, %xmm15
         vcvtph2ps %xmm15, %xmm15
         vmovd %xmm15, ${0:k}" : "=r"(bits) : "r"(h.to_u32) : "xmm15")
    bits.unsafe_as(Float32)
  end

  @[AlwaysInline]
  def self.f16c_from_scratch(v : Float32) : UInt16
    bits = 0_u32
    asm("vmovd ${1:k}, %xmm15
         vcvtps2ph $$0, %xmm15, %xmm15
         vmovd %xmm15, ${0:k}" : "=r"(bits) : "r"(v.unsafe_as(UInt32)) : "xmm15")
    bits.to_u16!
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_to_f32_avx2_f16c_f16c_tail(dst : Pointer(Float32), src : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         1:
         vmovdqu ($1), %xmm0
         vcvtph2ps %xmm0, %ymm1
         vmovups %ymm1, ($0)
         addq $$16, $1
         addq $$32, $0
         decq $2
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = f16c_to_scratch(src[i])
      i += 1
    end
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_from_f32_avx2_f16c_f16c_tail(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         1:
         vmovups ($1), %ymm0
         vcvtps2ph $$0, %ymm0, %xmm1
         vmovdqu %xmm1, ($0)
         addq $$32, $1
         addq $$16, $0
         decq $2
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = f16c_from_scratch(src[i])
      i += 1
    end
  end

  @[TargetFeature("+f16c,+avx2,+fma")]
  def self.fp16_dot_f32_avx2_f16c_fma_f16c_tail(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += f16c_to_scratch(a[i]) * f16c_to_scratch(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2,+fma")]
  def self.fp16_l2_squared_f32_avx2_f16c_fma_f16c_tail(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      diff = f16c_to_scratch(a[i]) - f16c_to_scratch(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_add_avx2_f16c_f16c_tail(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vaddps %ymm1, %ymm0, %ymm0
         vcvtps2ph $$4, %ymm0, %xmm0
         vmovdqu %xmm0, ($0)
         addq $$16, $1
         addq $$16, $2
         addq $$16, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 8
    rem = n - done
    if rem >= 4 && CPU.f16c?
      fp16_add_f16c_128(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = f16c_from_scratch(f16c_to_scratch(a[i]) + f16c_to_scratch(b[i]))
        i += 1
      end
    end
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  def self.fp16_to_f32_avx512_f16c_tail(dst : Pointer(Float32), src : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 16).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         1:
         vmovdqu ($1), %ymm0
         vcvtph2ps %ymm0, %zmm1
         vmovups %zmm1, ($0)
         addq $$32, $1
         addq $$64, $0
         decq $2
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 16
    rem = n - done
    if rem >= 8 && CPU.f16c_avx2?
      fp16_to_f32_avx2_f16c(dst + done, src + done, rem)
    else
      i = done
      while i < n
        dst[i] = f16c_to_scratch(src[i])
        i += 1
      end
    end
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  def self.fp16_from_f32_avx512_f16c_tail(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    blocks = (n // 16).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         1:
         vmovups ($1), %zmm0
         vcvtps2ph $$0, %zmm0, %ymm1
         vmovdqu %ymm1, ($0)
         addq $$64, $1
         addq $$32, $0
         decq $2
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 16
    rem = n - done
    if rem >= 8 && CPU.f16c_avx2?
      fp16_from_f32_avx2_f16c(dst + done, src + done, rem)
    else
      i = done
      while i < n
        dst[i] = f16c_from_scratch(src[i])
        i += 1
      end
    end
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.fp16_dot_f32_avx512_f16c_tail(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 16).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %zmm0
         vcvtph2ps ($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm2
         addq $$32, $1
         addq $$32, $2
         decq $3
         jnz 1b
         2:
         vextractf32x8 $$1, %zmm2, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 16
    while i < n
      acc += f16c_to_scratch(a[i]) * f16c_to_scratch(b[i])
      i += 1
    end
    acc
  end

end

module X86TailBench
  SINK = [0.0_f32]

  def self.time(iters : Int32, & : ->) : Float64
    best = Float64::MAX
    7.times do
      start = Time.instant
      iters.times { yield }
      best = Math.min(best, (Time.instant - start).total_nanoseconds / iters)
    end
    best
  end

  def self.fmt(ns : Float64) : String
    "%.2f" % ns
  end

  def self.run : Nil
    puts "features: #{SIMD::CPU.features}"
    bad = 0
    65536.times do |i|
      h = i.to_u16
      bad += 1 unless SIMD::HalfFloatDetail.f16c_to_scratch(h).unsafe_as(UInt32) == SIMD::FP16.to_f32_scalar(h).unsafe_as(UInt32)
      image = SIMD::FP16.to_f32_scalar(h).unsafe_as(UInt32).to_i64
      {0, 1, -1, 0xFFF, -0xFFF, 0x1000, -0x1000, 0x1001, -0x1001, 0x2000, -0x2000}.each do |d|
        v = ((image + d) & 0xFFFF_FFFF).to_u32.unsafe_as(Float32)
        bad += 1 unless SIMD::HalfFloatDetail.f16c_from_scratch(v) == SIMD::FP16.from_f32_scalar(v)
      end
    end
    u = 0_u64
    while u < 0x1_0000_0000_u64
      v = u.to_u32.unsafe_as(Float32)
      bad += 1 unless SIMD::HalfFloatDetail.f16c_from_scratch(v) == SIMD::FP16.from_f32_scalar(v)
      u += 4099
    end
    puts "helper mismatches: #{bad}"
    puts "kernel n lib_ns ratio (library time over the variant's)"

    if SIMD::CPU.f16c_avx2?
      [8, 9, 15, 16, 31, 32, 63, 100].each do |n|
        iters = Math.max(3, 5_000_000 // n)
        src = Slice(UInt16).new(n) { |i| SIMD::FP16.from_f32_scalar((((i * 37 + 11) % 211) - 105).to_f32 / 64) }
        d1 = Slice(Float32).new(n)
        d2 = Slice(Float32).new(n)
        SIMD::HalfFloatDetail.fp16_to_f32_avx2_f16c(d1.to_unsafe, src.to_unsafe, n)
        SIMD::HalfFloatDetail.fp16_to_f32_avx2_f16c_f16c_tail(d2.to_unsafe, src.to_unsafe, n)
        raise "fp16_to_f32_avx2_f16c at #{n}" unless d1.to_unsafe_bytes == d2.to_unsafe_bytes
        a = time(iters) { SIMD::HalfFloatDetail.fp16_to_f32_avx2_f16c(d1.to_unsafe, src.to_unsafe, n); SINK[0] += d1[0] }
        b = time(iters) { SIMD::HalfFloatDetail.fp16_to_f32_avx2_f16c_f16c_tail(d2.to_unsafe, src.to_unsafe, n); SINK[0] += d2[0] }
        puts "fp16_to_f32_avx2_f16c #{n} #{fmt(a)} #{(a / b).round(2)}"
      end
    end
    if SIMD::CPU.f16c_avx2?
      [8, 9, 15, 16, 31, 32, 63, 100].each do |n|
        iters = Math.max(3, 5_000_000 // n)
        src = Slice(Float32).new(n) { |i| (((i * 37 + 11) % 211) - 105).to_f32 / 61 }
        d1 = Slice(UInt16).new(n)
        d2 = Slice(UInt16).new(n)
        SIMD::HalfFloatDetail.fp16_from_f32_avx2_f16c(d1.to_unsafe, src.to_unsafe, n)
        SIMD::HalfFloatDetail.fp16_from_f32_avx2_f16c_f16c_tail(d2.to_unsafe, src.to_unsafe, n)
        raise "fp16_from_f32_avx2_f16c at #{n}" unless d1 == d2
        a = time(iters) { SIMD::HalfFloatDetail.fp16_from_f32_avx2_f16c(d1.to_unsafe, src.to_unsafe, n); SINK[0] += d1[0] }
        b = time(iters) { SIMD::HalfFloatDetail.fp16_from_f32_avx2_f16c_f16c_tail(d2.to_unsafe, src.to_unsafe, n); SINK[0] += d2[0] }
        puts "fp16_from_f32_avx2_f16c #{n} #{fmt(a)} #{(a / b).round(2)}"
      end
    end
    if SIMD::CPU.f16c_fma?
      [8, 9, 15, 16, 31, 32, 63, 100].each do |n|
        iters = Math.max(3, 5_000_000 // n)
        x = Slice(UInt16).new(n) { |i| SIMD::FP16.from_f32_scalar((((i * 37 + 11) % 211) - 105).to_f32 / 64) }
        y = Slice(UInt16).new(n) { |i| SIMD::FP16.from_f32_scalar((((i * 53 + 7) % 199) - 99).to_f32 / 64) }
        r1 = SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma(x.to_unsafe, y.to_unsafe, n)
        r2 = SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma_f16c_tail(x.to_unsafe, y.to_unsafe, n)
        raise "fp16_dot_f32_avx2_f16c_fma at #{n}" unless r1 == r2
        a = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma(x.to_unsafe, y.to_unsafe, n) }
        b = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma_f16c_tail(x.to_unsafe, y.to_unsafe, n) }
        puts "fp16_dot_f32_avx2_f16c_fma #{n} #{fmt(a)} #{(a / b).round(2)}"
      end
    end
    if SIMD::CPU.f16c_fma?
      [8, 9, 15, 16, 31, 32, 63, 100].each do |n|
        iters = Math.max(3, 5_000_000 // n)
        x = Slice(UInt16).new(n) { |i| SIMD::FP16.from_f32_scalar((((i * 37 + 11) % 211) - 105).to_f32 / 64) }
        y = Slice(UInt16).new(n) { |i| SIMD::FP16.from_f32_scalar((((i * 53 + 7) % 199) - 99).to_f32 / 64) }
        r1 = SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_fma(x.to_unsafe, y.to_unsafe, n)
        r2 = SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_fma_f16c_tail(x.to_unsafe, y.to_unsafe, n)
        raise "fp16_l2_squared_f32_avx2_f16c_fma at #{n}" unless r1 == r2
        a = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_fma(x.to_unsafe, y.to_unsafe, n) }
        b = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_fma_f16c_tail(x.to_unsafe, y.to_unsafe, n) }
        puts "fp16_l2_squared_f32_avx2_f16c_fma #{n} #{fmt(a)} #{(a / b).round(2)}"
      end
    end
    if SIMD::CPU.f16c_avx2?
      [8, 9, 15, 16, 31, 32, 63, 100].each do |n|
        iters = Math.max(3, 5_000_000 // n)
        x = Slice(UInt16).new(n) { |i| SIMD::FP16.from_f32_scalar((((i * 37 + 11) % 211) - 105).to_f32 / 64) }
        y = Slice(UInt16).new(n) { |i| SIMD::FP16.from_f32_scalar((((i * 53 + 7) % 199) - 99).to_f32 / 64) }
        d1 = Slice(UInt16).new(n)
        d2 = Slice(UInt16).new(n)
        SIMD::HalfFloatDetail.fp16_add_avx2_f16c(d1.to_unsafe, x.to_unsafe, y.to_unsafe, n)
        SIMD::HalfFloatDetail.fp16_add_avx2_f16c_f16c_tail(d2.to_unsafe, x.to_unsafe, y.to_unsafe, n)
        raise "fp16_add_avx2_f16c at #{n}" unless d1 == d2
        a = time(iters) { SIMD::HalfFloatDetail.fp16_add_avx2_f16c(d1.to_unsafe, x.to_unsafe, y.to_unsafe, n); SINK[0] += d1[0] }
        b = time(iters) { SIMD::HalfFloatDetail.fp16_add_avx2_f16c_f16c_tail(d2.to_unsafe, x.to_unsafe, y.to_unsafe, n); SINK[0] += d2[0] }
        puts "fp16_add_avx2_f16c #{n} #{fmt(a)} #{(a / b).round(2)}"
      end
    end
    if SIMD::CPU.avx512?
      [16, 17, 31, 32, 63, 64, 127, 100].each do |n|
        iters = Math.max(3, 5_000_000 // n)
        src = Slice(UInt16).new(n) { |i| SIMD::FP16.from_f32_scalar((((i * 37 + 11) % 211) - 105).to_f32 / 64) }
        d1 = Slice(Float32).new(n)
        d2 = Slice(Float32).new(n)
        SIMD::HalfFloatDetail.fp16_to_f32_avx512(d1.to_unsafe, src.to_unsafe, n)
        SIMD::HalfFloatDetail.fp16_to_f32_avx512_f16c_tail(d2.to_unsafe, src.to_unsafe, n)
        raise "fp16_to_f32_avx512 at #{n}" unless d1.to_unsafe_bytes == d2.to_unsafe_bytes
        a = time(iters) { SIMD::HalfFloatDetail.fp16_to_f32_avx512(d1.to_unsafe, src.to_unsafe, n); SINK[0] += d1[0] }
        b = time(iters) { SIMD::HalfFloatDetail.fp16_to_f32_avx512_f16c_tail(d2.to_unsafe, src.to_unsafe, n); SINK[0] += d2[0] }
        puts "fp16_to_f32_avx512 #{n} #{fmt(a)} #{(a / b).round(2)}"
      end
    end
    if SIMD::CPU.avx512?
      [16, 17, 31, 32, 63, 64, 127, 100].each do |n|
        iters = Math.max(3, 5_000_000 // n)
        src = Slice(Float32).new(n) { |i| (((i * 37 + 11) % 211) - 105).to_f32 / 61 }
        d1 = Slice(UInt16).new(n)
        d2 = Slice(UInt16).new(n)
        SIMD::HalfFloatDetail.fp16_from_f32_avx512(d1.to_unsafe, src.to_unsafe, n)
        SIMD::HalfFloatDetail.fp16_from_f32_avx512_f16c_tail(d2.to_unsafe, src.to_unsafe, n)
        raise "fp16_from_f32_avx512 at #{n}" unless d1 == d2
        a = time(iters) { SIMD::HalfFloatDetail.fp16_from_f32_avx512(d1.to_unsafe, src.to_unsafe, n); SINK[0] += d1[0] }
        b = time(iters) { SIMD::HalfFloatDetail.fp16_from_f32_avx512_f16c_tail(d2.to_unsafe, src.to_unsafe, n); SINK[0] += d2[0] }
        puts "fp16_from_f32_avx512 #{n} #{fmt(a)} #{(a / b).round(2)}"
      end
    end
    if SIMD::CPU.avx512?
      [16, 17, 31, 32, 63, 64, 127, 100].each do |n|
        iters = Math.max(3, 5_000_000 // n)
        x = Slice(UInt16).new(n) { |i| SIMD::FP16.from_f32_scalar((((i * 37 + 11) % 211) - 105).to_f32 / 64) }
        y = Slice(UInt16).new(n) { |i| SIMD::FP16.from_f32_scalar((((i * 53 + 7) % 199) - 99).to_f32 / 64) }
        r1 = SIMD::HalfFloatDetail.fp16_dot_f32_avx512(x.to_unsafe, y.to_unsafe, n)
        r2 = SIMD::HalfFloatDetail.fp16_dot_f32_avx512_f16c_tail(x.to_unsafe, y.to_unsafe, n)
        raise "fp16_dot_f32_avx512 at #{n}" unless r1 == r2
        a = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx512(x.to_unsafe, y.to_unsafe, n) }
        b = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx512_f16c_tail(x.to_unsafe, y.to_unsafe, n) }
        puts "fp16_dot_f32_avx512 #{n} #{fmt(a)} #{(a / b).round(2)}"
      end
    end
    STDERR.puts SINK[0]
  end
end

X86TailBench.run
{% else %}
puts "x86-64 only"
{% end %}
