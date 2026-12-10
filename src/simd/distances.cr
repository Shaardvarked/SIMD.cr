# Bit-vector distances (`SIMD.hamming_bits`, `SIMD.hamming_bytes`,
# `SIMD.jaccard_bits`, `SIMD.tanimoto_distance_bits`) over `Bytes` and `Slice(UInt64)`.
#
# - No `String` overloads, which keeps the count of 17 that
#   `spec/string_byte_search_spec.cr` asserts for `SIMD`'s String overloads.
# - `tanimoto_distance_bits` shares the `{intersection, union}` helper and computes
#   `(union - intersection).to_f64 / union.to_f64` directly, avoiding the cancellation in
#   `1.0 - jaccard_bits`.
# - `CPU.validate!(backend)` and `size < 0` are checked before `a.size != b.size` and `empty?`.
# - `Slice(UInt64)` byte counts come from `SIMD::Validation.bytesize_u64`. The AVX-512 tail uses
#   baseline `shlq %cl` (not `shlxq`) and `\x7b%k1}{z}` zero-masking, so it reads nothing past
#   the input's end.
# - AVX-512BW `hamming_bytes` is gated on `CPU.avx512? && CPU.popcnt?`, with a SWAR fallback when
#   `!CPU.popcnt?`; every helper that uses `popcnt` has an explicit `+popcnt`.
# - The Mula `vpshufb`/`pshufb` nibble-LUT popcount flushes every <= 16 vectors (<= 31 cap).
# - AArch64 NEON (AAPCS64) counts with `cnt` + `uaddlp`/`uadalp` + `addp d, v.2d` + `fmov`, not
#   `addv .2d`, uses only caller-saved `v0`–`v7`/`v16`–`v31`, and has no `"+r"` post-increment.
# - ABI: earlyclobber `"=&r"`, `vzeroupper` on every AVX2/AVX-512 exit path,
#   Win64 `xmm6`–`xmm15` clobbers; the LUTs are `StaticArray`s and allocate nothing.
#
# Every operation here runs per-call tiers (docs/PLAN.md D4): `Auto` takes the
# first kernel of its ladder whose CPU requirement holds, at every length
# except `dot_f32` and `dot_f64` on SME2, and an explicit backend the first
# one at or below its tier.

require "./core"

{% if flag?(:x86_64) %}
  require "./backends/x86/distances"
  require "./backends/x86/sse2/distances"
  require "./backends/x86/avx2/distances"
  require "./backends/x86/avx512/distances"
{% elsif flag?(:aarch64) %}
  require "./backends/arm/neon/distances"
  require "./backends/arm/sme/distances"
{% end %}

module SIMD::Scalar::Distances
  # 64-bit SWAR popcount; uses no hardware `popcnt` instruction.
  @[AlwaysInline]
  def self.swar_popcnt64(x : UInt64) : UInt64
    v = x &- ((x >> 1) & 0x5555_5555_5555_5555_u64)
    v = (v & 0x3333_3333_3333_3333_u64) &+ ((v >> 2) & 0x3333_3333_3333_3333_u64)
    (((v &+ (v >> 4)) & 0x0f0f_0f0f_0f0f_0f0f_u64) &* 0x0101_0101_0101_0101_u64) >> 56
  end

  @[AlwaysInline]
  def self.swar_popcnt8(x : UInt8) : UInt64
    v = x.to_u64
    v = v &- ((v >> 1) & 0x55_u64)
    v = (v & 0x33_u64) &+ ((v >> 2) & 0x33_u64)
    (v &+ (v >> 4)) & 0x0f_u64
  end

  def self.hamming_bits_swar(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : UInt64
    total = 0_u64
    i = 0_u64
    limit = nbytes & ~7_u64
    while i < limit
      va = (a + i).as(Pointer(UInt64)).value
      vb = (b + i).as(Pointer(UInt64)).value
      total &+= swar_popcnt64(va ^ vb)
      i &+= 8_u64
    end
    while i < nbytes
      total &+= swar_popcnt8(a[i] ^ b[i])
      i &+= 1_u64
    end
    total
  end

  def self.bit_set_counts_swar(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : {UInt64, UInt64}
    inter = 0_u64
    uni = 0_u64
    i = 0_u64
    limit = nbytes & ~7_u64
    while i < limit
      va = (a + i).as(Pointer(UInt64)).value
      vb = (b + i).as(Pointer(UInt64)).value
      inter &+= swar_popcnt64(va & vb)
      uni &+= swar_popcnt64(va | vb)
      i &+= 8_u64
    end
    while i < nbytes
      ba = a[i]
      bb = b[i]
      inter &+= swar_popcnt8(ba & bb)
      uni &+= swar_popcnt8(ba | bb)
      i &+= 1_u64
    end
    {inter, uni}
  end

  def self.hamming_bytes_scalar(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : UInt64
    total = 0_u64
    i = 0_u64
    while i < nbytes
      total &+= 1_u64 if a[i] != b[i]
      i &+= 1_u64
    end
    total
  end
end

module SIMD
  # The bit and byte distances run the first kernel of their ladder whose CPU
  # requirement holds, at every length: `Auto` has no length policy here, so
  # an explicit backend differs from it only by its tier ceiling (POPCNT and
  # SSSE3 are tier `SSE41`; docs/PLAN.md D4). Each `_by_tier` ladder yields
  # the suffix of the kernel it is about to call; the public method calls it
  # with an empty block, or through its out-of-line `_traced` copy while a
  # dispatch sink is installed (docs/PLAN.md D8). The kernels return a count, so no event
  # carries `done`.
  #
  # `hamming_bits_avx2`/`_ssse3` and `bit_set_counts_avx2`/`_ssse3` count
  # their tail with `popcntq` where the CPU has POPCNT, or by SWAR: tier 2,
  # at or below their own, so those inner choices emit no event.
  private def self.hamming_bits_by_tier(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64, backend : Backend, &) : UInt64
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_popcnt?
        yield "avx512"
        X86::Distances.hamming_bits_avx512(a, b, nbytes)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        yield "avx2"
        X86::Distances.hamming_bits_avx2(a, b, nbytes)
      elsif t >= 2 && CPU.ssse3?
        yield "ssse3"
        X86::Distances.hamming_bits_ssse3(a, b, nbytes)
      elsif t >= 2 && CPU.popcnt?
        yield "popcnt"
        X86::Distances.hamming_bits_popcnt(a, b, nbytes)
      else
        Scalar::Distances.hamming_bits_swar(a, b, nbytes)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        yield "neon"
        ARM::NEONDistances.hamming_bits_neon(a, b, nbytes)
      else
        Scalar::Distances.hamming_bits_swar(a, b, nbytes)
      end
    {% else %}
      Scalar::Distances.hamming_bits_swar(a, b, nbytes)
    {% end %}
  end

  # `hamming_bits_by_tier` while a dispatch sink is installed: reports the
  # kernel it ran, with the call's element count `n` (bytes, or words for the
  # `Slice(UInt64)` overload).
  @[NoInline]
  private def self.hamming_bits_traced(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64, n : Int32, backend : Backend) : UInt64
    ran = "scalar"
    result = hamming_bits_by_tier(a, b, nbytes, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("SIMD.hamming_bits", n, backend, ran)
    result
  end

  # `{intersection, union}` bit counts, the selection point `jaccard_bits`
  # and `tanimoto_distance_bits` share; each reports it under its own name.
  private def self.bit_set_counts_by_tier(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64, backend : Backend, &) : {UInt64, UInt64}
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_popcnt?
        yield "avx512"
        X86::Distances.bit_set_counts_avx512(a, b, nbytes)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        yield "avx2"
        X86::Distances.bit_set_counts_avx2(a, b, nbytes)
      elsif t >= 2 && CPU.ssse3?
        yield "ssse3"
        X86::Distances.bit_set_counts_ssse3(a, b, nbytes)
      elsif t >= 2 && CPU.popcnt?
        yield "popcnt"
        X86::Distances.bit_set_counts_popcnt(a, b, nbytes)
      else
        Scalar::Distances.bit_set_counts_swar(a, b, nbytes)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        yield "neon"
        ARM::NEONDistances.bit_set_counts_neon(a, b, nbytes)
      else
        Scalar::Distances.bit_set_counts_swar(a, b, nbytes)
      end
    {% else %}
      Scalar::Distances.bit_set_counts_swar(a, b, nbytes)
    {% end %}
  end

  # `bit_set_counts_by_tier` while a dispatch sink is installed; `op` is the
  # calling operation's literal name.
  @[NoInline]
  private def self.bit_set_counts_traced(op : String, a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64, n : Int32, backend : Backend) : {UInt64, UInt64}
    ran = "scalar"
    result = bit_set_counts_by_tier(a, b, nbytes, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch(op, n, backend, ran)
    result
  end

  # Each x86-64 tier compares bytes into a bit mask and counts it with
  # `popcntq` where the CPU has POPCNT, or by SWAR. The SSE2 compare with
  # `popcntq` is a tier-2 kernel, so explicit `SSE2` runs its SWAR variant.
  private def self.hamming_bytes_by_tier(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64, backend : Backend, &) : UInt64
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512? && CPU.popcnt?
        yield "avx512_popcnt"
        X86::Distances.hamming_bytes_avx512_popcnt(a, b, nbytes)
      elsif t >= 4 && CPU.avx512?
        yield "avx512_swar"
        X86::Distances.hamming_bytes_avx512_swar(a, b, nbytes)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        if CPU.popcnt?
          yield "avx2_popcnt"
          X86::Distances.hamming_bytes_avx2_popcnt(a, b, nbytes)
        else
          yield "avx2_swar"
          X86::Distances.hamming_bytes_avx2_swar(a, b, nbytes)
        end
      elsif t >= 1 && CPU.supported?(Backend::SSE2)
        if t >= 2 && CPU.popcnt?
          yield "sse2_popcnt"
          X86::Distances.hamming_bytes_sse2_popcnt(a, b, nbytes)
        else
          yield "sse2_swar"
          X86::Distances.hamming_bytes_sse2_swar(a, b, nbytes)
        end
      else
        Scalar::Distances.hamming_bytes_scalar(a, b, nbytes)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        yield "neon"
        ARM::NEONDistances.hamming_bytes_neon(a, b, nbytes)
      else
        Scalar::Distances.hamming_bytes_scalar(a, b, nbytes)
      end
    {% else %}
      Scalar::Distances.hamming_bytes_scalar(a, b, nbytes)
    {% end %}
  end

  # `hamming_bytes_by_tier` while a dispatch sink is installed.
  @[NoInline]
  private def self.hamming_bytes_traced(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64, n : Int32, backend : Backend) : UInt64
    ran = "scalar"
    result = hamming_bytes_by_tier(a, b, nbytes, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("SIMD.hamming_bytes", n, backend, ran)
    result
  end

  # Returns the bit-level Hamming distance `sum(popcnt(a[i] ^ b[i]))`.
  def self.hamming_bits(a : Bytes, b : Bytes, *, backend : Backend = Backend::Auto) : UInt64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0_u64 if a.empty?
    return hamming_bits_traced(a.to_unsafe, b.to_unsafe, a.size.to_u64, a.size, backend) if CPU.trace?
    hamming_bits_by_tier(a.to_unsafe, b.to_unsafe, a.size.to_u64, backend) { }
  end

  # Returns the bit-level Hamming distance `sum(popcnt(a[i] ^ b[i]))` over 64-bit word slices.
  def self.hamming_bits(a : Slice(UInt64), b : Slice(UInt64), *, backend : Backend = Backend::Auto) : UInt64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0_u64 if a.empty?
    nbytes = Validation.bytesize_u64(a)
    pa = a.to_unsafe.as(Pointer(UInt8))
    pb = b.to_unsafe.as(Pointer(UInt8))
    return hamming_bits_traced(pa, pb, nbytes, a.size, backend) if CPU.trace?
    hamming_bits_by_tier(pa, pb, nbytes, backend) { }
  end

  # Returns the byte-level Hamming distance `|{i : a[i] != b[i]}|`.
  def self.hamming_bytes(a : Bytes, b : Bytes, *, backend : Backend = Backend::Auto) : UInt64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0_u64 if a.empty?
    return hamming_bytes_traced(a.to_unsafe, b.to_unsafe, a.size.to_u64, a.size, backend) if CPU.trace?
    hamming_bytes_by_tier(a.to_unsafe, b.to_unsafe, a.size.to_u64, backend) { }
  end

  # Returns the bitwise Jaccard similarity `popcnt(a & b) / popcnt(a | b)`
  # (`1.0` when `union == 0`, including empty slices).
  def self.jaccard_bits(a : Bytes, b : Bytes, *, backend : Backend = Backend::Auto) : Float64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 1.0_f64 if a.empty?
    pa = a.to_unsafe
    pb = b.to_unsafe
    nbytes = a.size.to_u64
    inter, uni = CPU.trace? ? bit_set_counts_traced("SIMD.jaccard_bits", pa, pb, nbytes, a.size, backend) : bit_set_counts_by_tier(pa, pb, nbytes, backend) { }
    uni == 0_u64 ? 1.0_f64 : inter.to_f64 / uni.to_f64
  end

  # Returns the bitwise Jaccard similarity over 64-bit word slices.
  def self.jaccard_bits(a : Slice(UInt64), b : Slice(UInt64), *, backend : Backend = Backend::Auto) : Float64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 1.0_f64 if a.empty?
    pa = a.to_unsafe.as(Pointer(UInt8))
    pb = b.to_unsafe.as(Pointer(UInt8))
    nbytes = Validation.bytesize_u64(a)
    inter, uni = CPU.trace? ? bit_set_counts_traced("SIMD.jaccard_bits", pa, pb, nbytes, a.size, backend) : bit_set_counts_by_tier(pa, pb, nbytes, backend) { }
    uni == 0_u64 ? 1.0_f64 : inter.to_f64 / uni.to_f64
  end

  # Returns the bitwise Tanimoto distance `(union - intersection) / union`
  # (`0.0` when `union == 0`, avoiding `1.0 - jaccard_bits` catastrophic cancellation).
  def self.tanimoto_distance_bits(a : Bytes, b : Bytes, *, backend : Backend = Backend::Auto) : Float64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0.0_f64 if a.empty?
    pa = a.to_unsafe
    pb = b.to_unsafe
    nbytes = a.size.to_u64
    inter, uni = CPU.trace? ? bit_set_counts_traced("SIMD.tanimoto_distance_bits", pa, pb, nbytes, a.size, backend) : bit_set_counts_by_tier(pa, pb, nbytes, backend) { }
    uni == 0_u64 ? 0.0_f64 : (uni &- inter).to_f64 / uni.to_f64
  end

  # Returns the bitwise Tanimoto distance over 64-bit word slices.
  def self.tanimoto_distance_bits(a : Slice(UInt64), b : Slice(UInt64), *, backend : Backend = Backend::Auto) : Float64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0.0_f64 if a.empty?
    pa = a.to_unsafe.as(Pointer(UInt8))
    pb = b.to_unsafe.as(Pointer(UInt8))
    nbytes = Validation.bytesize_u64(a)
    inter, uni = CPU.trace? ? bit_set_counts_traced("SIMD.tanimoto_distance_bits", pa, pb, nbytes, a.size, backend) : bit_set_counts_by_tier(pa, pb, nbytes, backend) { }
    uni == 0_u64 ? 0.0_f64 : (uni &- inter).to_f64 / uni.to_f64
  end
end

# Vectorized Float32 and Float64 distances
# (`SIMD.dot_f32`, `SIMD.dot_f64`, `SIMD.l2_squared_f32`, `SIMD.l2_squared_f64`,
# `SIMD.l2_f32`, `SIMD.l2_f64`, `SIMD.cosine_similarity_f32`, `SIMD.cosine_similarity_f64`,
# `SIMD.cosine_distance_f32`, `SIMD.cosine_distance_f64`).

module SIMD::Scalar::Distances
  def self.dot_f32_scalar(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    acc = 0.0_f32
    i = 0
    while i < len
      acc += a[i] * b[i]
      i += 1
    end
    acc
  end

  def self.dot_f64_scalar(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    acc = 0.0_f64
    i = 0
    while i < len
      acc += a[i] * b[i]
      i += 1
    end
    acc
  end

  def self.l2_squared_f32_scalar(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    acc = 0.0_f32
    i = 0
    while i < len
      diff = a[i] - b[i]
      acc += diff * diff
      i += 1
    end
    acc
  end

  def self.l2_squared_f64_scalar(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    acc = 0.0_f64
    i = 0
    while i < len
      diff = a[i] - b[i]
      acc += diff * diff
      i += 1
    end
    acc
  end

  def self.cosine_parts_f32_scalar(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : {Float64, Float64, Float64}
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    i = 0
    while i < len
      va = a[i].to_f64
      vb = b[i].to_f64
      dot += va * vb
      na += va * va
      nb += vb * vb
      i += 1
    end
    {dot, na, nb}
  end

  def self.cosine_parts_f64_scalar(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : {Float64, Float64, Float64}
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    i = 0
    while i < len
      va = a[i]
      vb = b[i]
      dot += va * vb
      na += va * va
      nb += vb * vb
      i += 1
    end
    {dot, na, nb}
  end
end

module SIMD
  # The float distances run AVX-512 with FMA, AVX2 with FMA, AVX2 or SSE2 on
  # x86-64 and NEON on AArch64: the first kernel whose CPU requirement holds,
  # at every length. `Auto` has no length policy here but one, so an explicit
  # backend differs from it only by its tier ceiling (docs/PLAN.md D4):
  # explicit `AVX512` runs the AVX-512 kernels, and `SSE41` and `SVE` run
  # `SSE2`'s and `NEON`'s. The one: with FEAT_SME2, `dot_f32` and `dot_f64`
  # run SME2 (and FEAT_SME_F64F64 for `dot_f64`), `Auto` from 14 KiB of each
  # input and explicit `NEON` and `SVE` at every length. Each ladder yields the suffix of the kernel it is about to call
  # (docs/PLAN.md D8); the kernels return a sum, so no event carries `done`. `l2_f32` and
  # `l2_f64` run `l2_squared_*`'s selection point and `cosine_distance_*` runs
  # `cosine_similarity_*`'s, so they report under those names.
  # On the M5 Pro SME2 ran 1.12-1.14x as fast as NEON's eight-accumulator
  # kernels at 12 KiB of each input, 1.24-1.28x at 14 KiB, 1.36-1.42x at
  # 16 KiB and 6.9-7.8x at 1 MiB (`tools/bench_float_dot_sme2.cr`).
  private DOT_F32_SME2_MIN = 3584
  private DOT_F64_SME2_MIN = 1792

  private def self.dot_f32_by_tier(a : Pointer(Float32), b : Pointer(Float32), len : Int32, backend : Backend, &) : Float32
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512? && CPU.fma?
        yield "avx512_fma"
        X86::Distances.dot_f32_avx512_fma(a, b, len)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        if CPU.fma?
          yield "avx2_fma"
          X86::Distances.dot_f32_avx2_fma(a, b, len)
        else
          yield "avx2"
          X86::Distances.dot_f32_avx2(a, b, len)
        end
      elsif t >= 1 && CPU.supported?(Backend::SSE2)
        yield "sse2"
        X86::Distances.dot_f32_sse2(a, b, len)
      else
        Scalar::Distances.dot_f32_scalar(a, b, len)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        if (!backend.auto? || len >= DOT_F32_SME2_MIN) && CPU.sme2?
          yield "neon_sme2"
          ARM::SMEDistances.dot_f32(a, b, len.to_i64)
        else
          yield "neon"
          ARM::NEONDistances.dot_f32_neon(a, b, len)
        end
      else
        Scalar::Distances.dot_f32_scalar(a, b, len)
      end
    {% else %}
      Scalar::Distances.dot_f32_scalar(a, b, len)
    {% end %}
  end

  # `dot_f32_by_tier` while a dispatch sink is installed.
  @[NoInline]
  private def self.dot_f32_traced(a : Pointer(Float32), b : Pointer(Float32), len : Int32, backend : Backend) : Float32
    ran = "scalar"
    result = dot_f32_by_tier(a, b, len, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("SIMD.dot_f32", len, backend, ran)
    result
  end

  private def self.dot_f64_by_tier(a : Pointer(Float64), b : Pointer(Float64), len : Int32, backend : Backend, &) : Float64
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512? && CPU.fma?
        yield "avx512_fma"
        X86::Distances.dot_f64_avx512_fma(a, b, len)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        if CPU.fma?
          yield "avx2_fma"
          X86::Distances.dot_f64_avx2_fma(a, b, len)
        else
          yield "avx2"
          X86::Distances.dot_f64_avx2(a, b, len)
        end
      elsif t >= 1 && CPU.supported?(Backend::SSE2)
        yield "sse2"
        X86::Distances.dot_f64_sse2(a, b, len)
      else
        Scalar::Distances.dot_f64_scalar(a, b, len)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        if (!backend.auto? || len >= DOT_F64_SME2_MIN) && CPU.sme2? && CPU.sme_f64f64?
          yield "neon_sme2"
          ARM::SMEDistances.dot_f64(a, b, len.to_i64)
        else
          yield "neon"
          ARM::NEONDistances.dot_f64_neon(a, b, len)
        end
      else
        Scalar::Distances.dot_f64_scalar(a, b, len)
      end
    {% else %}
      Scalar::Distances.dot_f64_scalar(a, b, len)
    {% end %}
  end

  # `dot_f64_by_tier` while a dispatch sink is installed.
  @[NoInline]
  private def self.dot_f64_traced(a : Pointer(Float64), b : Pointer(Float64), len : Int32, backend : Backend) : Float64
    ran = "scalar"
    result = dot_f64_by_tier(a, b, len, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("SIMD.dot_f64", len, backend, ran)
    result
  end

  private def self.l2_squared_f32_by_tier(a : Pointer(Float32), b : Pointer(Float32), len : Int32, backend : Backend, &) : Float32
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512? && CPU.fma?
        yield "avx512_fma"
        X86::Distances.l2_squared_f32_avx512_fma(a, b, len)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        if CPU.fma?
          yield "avx2_fma"
          X86::Distances.l2_squared_f32_avx2_fma(a, b, len)
        else
          yield "avx2"
          X86::Distances.l2_squared_f32_avx2(a, b, len)
        end
      elsif t >= 1 && CPU.supported?(Backend::SSE2)
        yield "sse2"
        X86::Distances.l2_squared_f32_sse2(a, b, len)
      else
        Scalar::Distances.l2_squared_f32_scalar(a, b, len)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        yield "neon"
        ARM::NEONDistances.l2_squared_f32_neon(a, b, len)
      else
        Scalar::Distances.l2_squared_f32_scalar(a, b, len)
      end
    {% else %}
      Scalar::Distances.l2_squared_f32_scalar(a, b, len)
    {% end %}
  end

  # `l2_squared_f32_by_tier` while a dispatch sink is installed.
  @[NoInline]
  private def self.l2_squared_f32_traced(a : Pointer(Float32), b : Pointer(Float32), len : Int32, backend : Backend) : Float32
    ran = "scalar"
    result = l2_squared_f32_by_tier(a, b, len, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("SIMD.l2_squared_f32", len, backend, ran)
    result
  end

  private def self.l2_squared_f64_by_tier(a : Pointer(Float64), b : Pointer(Float64), len : Int32, backend : Backend, &) : Float64
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512? && CPU.fma?
        yield "avx512_fma"
        X86::Distances.l2_squared_f64_avx512_fma(a, b, len)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        if CPU.fma?
          yield "avx2_fma"
          X86::Distances.l2_squared_f64_avx2_fma(a, b, len)
        else
          yield "avx2"
          X86::Distances.l2_squared_f64_avx2(a, b, len)
        end
      elsif t >= 1 && CPU.supported?(Backend::SSE2)
        yield "sse2"
        X86::Distances.l2_squared_f64_sse2(a, b, len)
      else
        Scalar::Distances.l2_squared_f64_scalar(a, b, len)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        yield "neon"
        ARM::NEONDistances.l2_squared_f64_neon(a, b, len)
      else
        Scalar::Distances.l2_squared_f64_scalar(a, b, len)
      end
    {% else %}
      Scalar::Distances.l2_squared_f64_scalar(a, b, len)
    {% end %}
  end

  # `l2_squared_f64_by_tier` while a dispatch sink is installed.
  @[NoInline]
  private def self.l2_squared_f64_traced(a : Pointer(Float64), b : Pointer(Float64), len : Int32, backend : Backend) : Float64
    ran = "scalar"
    result = l2_squared_f64_by_tier(a, b, len, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("SIMD.l2_squared_f64", len, backend, ran)
    result
  end

  private def self.cosine_parts_f32_by_tier(a : Pointer(Float32), b : Pointer(Float32), len : Int32, backend : Backend, &) : {Float64, Float64, Float64}
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512? && CPU.fma?
        yield "avx512_fma"
        X86::Distances.cosine_parts_f32_avx512_fma(a, b, len)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        if CPU.fma?
          yield "avx2_fma"
          X86::Distances.cosine_parts_f32_avx2_fma(a, b, len)
        else
          yield "avx2"
          X86::Distances.cosine_parts_f32_avx2(a, b, len)
        end
      elsif t >= 1 && CPU.supported?(Backend::SSE2)
        yield "sse2"
        X86::Distances.cosine_parts_f32_sse2(a, b, len)
      else
        Scalar::Distances.cosine_parts_f32_scalar(a, b, len)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        yield "neon"
        ARM::NEONDistances.cosine_parts_f32_neon(a, b, len)
      else
        Scalar::Distances.cosine_parts_f32_scalar(a, b, len)
      end
    {% else %}
      Scalar::Distances.cosine_parts_f32_scalar(a, b, len)
    {% end %}
  end

  # `cosine_parts_f32_by_tier` while a dispatch sink is installed.
  @[NoInline]
  private def self.cosine_parts_f32_traced(a : Pointer(Float32), b : Pointer(Float32), len : Int32, backend : Backend) : {Float64, Float64, Float64}
    ran = "scalar"
    result = cosine_parts_f32_by_tier(a, b, len, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("SIMD.cosine_similarity_f32", len, backend, ran)
    result
  end

  private def self.cosine_parts_f64_by_tier(a : Pointer(Float64), b : Pointer(Float64), len : Int32, backend : Backend, &) : {Float64, Float64, Float64}
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512? && CPU.fma?
        yield "avx512_fma"
        X86::Distances.cosine_parts_f64_avx512_fma(a, b, len)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        if CPU.fma?
          yield "avx2_fma"
          X86::Distances.cosine_parts_f64_avx2_fma(a, b, len)
        else
          yield "avx2"
          X86::Distances.cosine_parts_f64_avx2(a, b, len)
        end
      elsif t >= 1 && CPU.supported?(Backend::SSE2)
        yield "sse2"
        X86::Distances.cosine_parts_f64_sse2(a, b, len)
      else
        Scalar::Distances.cosine_parts_f64_scalar(a, b, len)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        yield "neon"
        ARM::NEONDistances.cosine_parts_f64_neon(a, b, len)
      else
        Scalar::Distances.cosine_parts_f64_scalar(a, b, len)
      end
    {% else %}
      Scalar::Distances.cosine_parts_f64_scalar(a, b, len)
    {% end %}
  end

  # `cosine_parts_f64_by_tier` while a dispatch sink is installed.
  @[NoInline]
  private def self.cosine_parts_f64_traced(a : Pointer(Float64), b : Pointer(Float64), len : Int32, backend : Backend) : {Float64, Float64, Float64}
    ran = "scalar"
    result = cosine_parts_f64_by_tier(a, b, len, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("SIMD.cosine_similarity_f64", len, backend, ran)
    result
  end

  private def self.finalize_cosine_similarity(dot : Float64, norm_a_sq : Float64, norm_b_sq : Float64) : Float64
    return Float64::NAN if dot.nan? || norm_a_sq.nan? || norm_b_sq.nan?
    return 0.0_f64 if norm_a_sq == 0.0_f64 || norm_b_sq == 0.0_f64
    denom = ::Math.sqrt(norm_a_sq) * ::Math.sqrt(norm_b_sq)
    return 0.0_f64 if denom == 0.0_f64
    dot / denom
  end

  # Returns the `Float32` dot product `sum(a[i] * b[i])` (`0.0_f32` for empty slices).
  def self.dot_f32(a : Slice(Float32), b : Slice(Float32), *, backend : Backend = Backend::Auto) : Float32
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0.0_f32 if a.empty?
    return dot_f32_traced(a.to_unsafe, b.to_unsafe, a.size, backend) if CPU.trace?
    dot_f32_by_tier(a.to_unsafe, b.to_unsafe, a.size, backend) { }
  end

  # Returns the `Float64` dot product `sum(a[i] * b[i])` (`0.0_f64` for empty slices).
  def self.dot_f64(a : Slice(Float64), b : Slice(Float64), *, backend : Backend = Backend::Auto) : Float64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0.0_f64 if a.empty?
    return dot_f64_traced(a.to_unsafe, b.to_unsafe, a.size, backend) if CPU.trace?
    dot_f64_by_tier(a.to_unsafe, b.to_unsafe, a.size, backend) { }
  end

  # Returns the squared Euclidean (L2) distance `sum((a[i] - b[i])^2)` (`0.0_f32` for empty slices).
  def self.l2_squared_f32(a : Slice(Float32), b : Slice(Float32), *, backend : Backend = Backend::Auto) : Float32
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0.0_f32 if a.empty?
    return l2_squared_f32_traced(a.to_unsafe, b.to_unsafe, a.size, backend) if CPU.trace?
    l2_squared_f32_by_tier(a.to_unsafe, b.to_unsafe, a.size, backend) { }
  end

  # Returns the squared Euclidean (L2) distance `sum((a[i] - b[i])^2)` (`0.0_f64` for empty slices).
  def self.l2_squared_f64(a : Slice(Float64), b : Slice(Float64), *, backend : Backend = Backend::Auto) : Float64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0.0_f64 if a.empty?
    return l2_squared_f64_traced(a.to_unsafe, b.to_unsafe, a.size, backend) if CPU.trace?
    l2_squared_f64_by_tier(a.to_unsafe, b.to_unsafe, a.size, backend) { }
  end

  # Returns the Euclidean (L2) distance `::Math.sqrt(l2_squared_f32(a, b))`.
  def self.l2_f32(a : Slice(Float32), b : Slice(Float32), *, backend : Backend = Backend::Auto) : Float32
    ::Math.sqrt(l2_squared_f32(a, b, backend: backend))
  end

  # Returns the Euclidean (L2) distance `::Math.sqrt(l2_squared_f64(a, b))`.
  def self.l2_f64(a : Slice(Float64), b : Slice(Float64), *, backend : Backend = Backend::Auto) : Float64
    ::Math.sqrt(l2_squared_f64(a, b, backend: backend))
  end

  # Returns the cosine similarity `dot(a, b) / (||a|| * ||b||)` in `Float64`.
  # Returns `0.0_f64` when either vector has zero norm (including empty slices),
  # and propagates `Float64::NAN` if any element is `NaN`.
  def self.cosine_similarity_f32(a : Slice(Float32), b : Slice(Float32), *, backend : Backend = Backend::Auto) : Float64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0.0_f64 if a.empty?
    dot, norm_a_sq, norm_b_sq = CPU.trace? ? cosine_parts_f32_traced(a.to_unsafe, b.to_unsafe, a.size, backend) : cosine_parts_f32_by_tier(a.to_unsafe, b.to_unsafe, a.size, backend) { }
    finalize_cosine_similarity(dot, norm_a_sq, norm_b_sq)
  end

  # Returns the cosine similarity `dot(a, b) / (||a|| * ||b||)` in `Float64`.
  # Returns `0.0_f64` when either vector has zero norm (including empty slices),
  # and propagates `Float64::NAN` if any element is `NaN`.
  def self.cosine_similarity_f64(a : Slice(Float64), b : Slice(Float64), *, backend : Backend = Backend::Auto) : Float64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0.0_f64 if a.empty?
    dot, norm_a_sq, norm_b_sq = CPU.trace? ? cosine_parts_f64_traced(a.to_unsafe, b.to_unsafe, a.size, backend) : cosine_parts_f64_by_tier(a.to_unsafe, b.to_unsafe, a.size, backend) { }
    finalize_cosine_similarity(dot, norm_a_sq, norm_b_sq)
  end

  # Returns the cosine distance `1.0 - cosine_similarity_f32(a, b)`.
  # Returns `1.0_f64` for zero-norm or empty vectors, and propagates `Float64::NAN`.
  def self.cosine_distance_f32(a : Slice(Float32), b : Slice(Float32), *, backend : Backend = Backend::Auto) : Float64
    1.0_f64 - cosine_similarity_f32(a, b, backend: backend)
  end

  # Returns the cosine distance `1.0 - cosine_similarity_f64(a, b)`.
  # Returns `1.0_f64` for zero-norm or empty vectors, and propagates `Float64::NAN`.
  def self.cosine_distance_f64(a : Slice(Float64), b : Slice(Float64), *, backend : Backend = Backend::Auto) : Float64
    1.0_f64 - cosine_similarity_f64(a, b, backend: backend)
  end
end
