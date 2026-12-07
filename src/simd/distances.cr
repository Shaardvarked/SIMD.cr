# Track 4 Wave 4: Bit-Vector Distances (`SIMD.hamming_bits`, `SIMD.hamming_bytes`,
# `SIMD.jaccard_bits`, `SIMD.tanimoto_distance_bits`) over `Bytes` and `Slice(UInt64)`.
#
# Enforces:
# - Zero `String` overloads (preserves `spec/p04b_byte_search_spec.cr` 16-String-overload invariant).
# - Shared `{intersection, union}` helper so `tanimoto_distance_bits` computes
#   `(union - intersection).to_f64 / union.to_f64` directly (no `1.0 - jaccard_bits` cancellation).
# - R16: `CPU.validate!(backend)` and `size < 0` checked before `a.size != b.size` and `empty?`.
# - A5: Uses `SIMD::Validation.bytesize_u64` for `Slice(UInt64)` byte counts; AVX-512 tail uses
#   baseline `shlq %cl` (never `shlxq`) and `\x7b%k1}{z}` zero-masking (zero over-read, R15).
# - R9: AVX-512BW `hamming_bytes` gated on `CPU.avx512? && CPU.popcnt?` (+ SWAR fallback when
#   `!CPU.popcnt?`); explicit `+popcnt` on every `popcnt`-using helper.
# - A6: Mula `vpshufb`/`pshufb` nibble-LUT flushes every <= 16 vectors (<= 31 cap).
# - R8/AAPCS64: AArch64 NEON uses `cnt` + `uaddlp`/`uadalp` + `addp d, v.2d` + `fmov` (never
#   `addv .2d`), caller-saved `v0`–`v7`/`v16`–`v31` only, no `"+r"` post-increment.
# - R13/R14/ABI: Earlyclobber `"=&r"`, `vzeroupper` on every AVX2/AVX-512 exit path,
#   Win64 `xmm6`–`xmm15` clobbers, zero-alloc `StaticArray` LUTs.

require "./core"

{% if flag?(:x86_64) %}
  require "./backends/x86/distances"
  require "./backends/x86/sse2/distances"
  require "./backends/x86/avx2/distances"
  require "./backends/x86/avx512/distances"
{% elsif flag?(:aarch64) %}
  require "./backends/arm/neon/distances"
{% end %}

module SIMD::Scalar::Distances
  # Pure 64-bit SWAR popcount (zero hardware `popcnt` instructions).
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
  private def self.dispatch_hamming_bits(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64, backend : Backend) : UInt64
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if CPU.avx512_popcnt?
          X86::Distances.hamming_bits_avx512(a, b, nbytes)
        elsif CPU.supported?(Backend::AVX2)
          X86::Distances.hamming_bits_avx2(a, b, nbytes)
        elsif CPU.ssse3?
          X86::Distances.hamming_bits_ssse3(a, b, nbytes)
        elsif CPU.popcnt?
          X86::Distances.hamming_bits_popcnt(a, b, nbytes)
        else
          Scalar::Distances.hamming_bits_swar(a, b, nbytes)
        end
      {% elsif flag?(:aarch64) %}
        if CPU.supported?(Backend::NEON)
          ARM::NEONDistances.hamming_bits_neon(a, b, nbytes)
        else
          Scalar::Distances.hamming_bits_swar(a, b, nbytes)
        end
      {% else %}
        Scalar::Distances.hamming_bits_swar(a, b, nbytes)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::Distances.hamming_bits_avx2(a, b, nbytes)
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        if CPU.ssse3?
          X86::Distances.hamming_bits_ssse3(a, b, nbytes)
        elsif CPU.popcnt?
          X86::Distances.hamming_bits_popcnt(a, b, nbytes)
        else
          Scalar::Distances.hamming_bits_swar(a, b, nbytes)
        end
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEONDistances.hamming_bits_neon(a, b, nbytes)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    when .scalar?
      Scalar::Distances.hamming_bits_swar(a, b, nbytes)
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end

  private def self.dispatch_bit_set_counts(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64, backend : Backend) : {UInt64, UInt64}
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if CPU.avx512_popcnt?
          X86::Distances.bit_set_counts_avx512(a, b, nbytes)
        elsif CPU.supported?(Backend::AVX2)
          X86::Distances.bit_set_counts_avx2(a, b, nbytes)
        elsif CPU.ssse3?
          X86::Distances.bit_set_counts_ssse3(a, b, nbytes)
        elsif CPU.popcnt?
          X86::Distances.bit_set_counts_popcnt(a, b, nbytes)
        else
          Scalar::Distances.bit_set_counts_swar(a, b, nbytes)
        end
      {% elsif flag?(:aarch64) %}
        if CPU.supported?(Backend::NEON)
          ARM::NEONDistances.bit_set_counts_neon(a, b, nbytes)
        else
          Scalar::Distances.bit_set_counts_swar(a, b, nbytes)
        end
      {% else %}
        Scalar::Distances.bit_set_counts_swar(a, b, nbytes)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::Distances.bit_set_counts_avx2(a, b, nbytes)
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        if CPU.ssse3?
          X86::Distances.bit_set_counts_ssse3(a, b, nbytes)
        elsif CPU.popcnt?
          X86::Distances.bit_set_counts_popcnt(a, b, nbytes)
        else
          Scalar::Distances.bit_set_counts_swar(a, b, nbytes)
        end
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEONDistances.bit_set_counts_neon(a, b, nbytes)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    when .scalar?
      Scalar::Distances.bit_set_counts_swar(a, b, nbytes)
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end

  private def self.dispatch_hamming_bytes(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64, backend : Backend) : UInt64
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if CPU.avx512? && CPU.popcnt?
          X86::Distances.hamming_bytes_avx512_popcnt(a, b, nbytes)
        elsif CPU.avx512?
          X86::Distances.hamming_bytes_avx512_swar(a, b, nbytes)
        elsif CPU.supported?(Backend::AVX2)
          if CPU.popcnt?
            X86::Distances.hamming_bytes_avx2_popcnt(a, b, nbytes)
          else
            X86::Distances.hamming_bytes_avx2_swar(a, b, nbytes)
          end
        elsif CPU.supported?(Backend::SSE2)
          if CPU.popcnt?
            X86::Distances.hamming_bytes_sse2_popcnt(a, b, nbytes)
          else
            X86::Distances.hamming_bytes_sse2_swar(a, b, nbytes)
          end
        else
          Scalar::Distances.hamming_bytes_scalar(a, b, nbytes)
        end
      {% elsif flag?(:aarch64) %}
        if CPU.supported?(Backend::NEON)
          ARM::NEONDistances.hamming_bytes_neon(a, b, nbytes)
        else
          Scalar::Distances.hamming_bytes_scalar(a, b, nbytes)
        end
      {% else %}
        Scalar::Distances.hamming_bytes_scalar(a, b, nbytes)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if CPU.popcnt?
          X86::Distances.hamming_bytes_avx2_popcnt(a, b, nbytes)
        else
          X86::Distances.hamming_bytes_avx2_swar(a, b, nbytes)
        end
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        if CPU.popcnt?
          X86::Distances.hamming_bytes_sse2_popcnt(a, b, nbytes)
        else
          X86::Distances.hamming_bytes_sse2_swar(a, b, nbytes)
        end
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEONDistances.hamming_bytes_neon(a, b, nbytes)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    when .scalar?
      Scalar::Distances.hamming_bytes_scalar(a, b, nbytes)
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end

  # Returns the bit-level Hamming distance `sum(popcnt(a[i] ^ b[i]))`.
  def self.hamming_bits(a : Bytes, b : Bytes, *, backend : Backend = Backend::Auto) : UInt64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0_u64 if a.empty?
    dispatch_hamming_bits(a.to_unsafe, b.to_unsafe, a.size.to_u64, backend)
  end

  # Returns the bit-level Hamming distance `sum(popcnt(a[i] ^ b[i]))` over 64-bit word slices.
  def self.hamming_bits(a : Slice(UInt64), b : Slice(UInt64), *, backend : Backend = Backend::Auto) : UInt64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0_u64 if a.empty?
    nbytes = Validation.bytesize_u64(a)
    dispatch_hamming_bits(a.to_unsafe.as(Pointer(UInt8)), b.to_unsafe.as(Pointer(UInt8)), nbytes, backend)
  end

  # Returns the byte-level Hamming distance `|{i : a[i] != b[i]}|`.
  def self.hamming_bytes(a : Bytes, b : Bytes, *, backend : Backend = Backend::Auto) : UInt64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0_u64 if a.empty?
    dispatch_hamming_bytes(a.to_unsafe, b.to_unsafe, a.size.to_u64, backend)
  end

  # Returns the bitwise Jaccard similarity `popcnt(a & b) / popcnt(a | b)`
  # (`1.0` when `union == 0`, including empty slices).
  def self.jaccard_bits(a : Bytes, b : Bytes, *, backend : Backend = Backend::Auto) : Float64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 1.0_f64 if a.empty?
    inter, uni = dispatch_bit_set_counts(a.to_unsafe, b.to_unsafe, a.size.to_u64, backend)
    uni == 0_u64 ? 1.0_f64 : inter.to_f64 / uni.to_f64
  end

  # Returns the bitwise Jaccard similarity over 64-bit word slices.
  def self.jaccard_bits(a : Slice(UInt64), b : Slice(UInt64), *, backend : Backend = Backend::Auto) : Float64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 1.0_f64 if a.empty?
    nbytes = Validation.bytesize_u64(a)
    inter, uni = dispatch_bit_set_counts(a.to_unsafe.as(Pointer(UInt8)), b.to_unsafe.as(Pointer(UInt8)), nbytes, backend)
    uni == 0_u64 ? 1.0_f64 : inter.to_f64 / uni.to_f64
  end

  # Returns the bitwise Tanimoto distance `(union - intersection) / union`
  # (`0.0` when `union == 0`, avoiding `1.0 - jaccard_bits` catastrophic cancellation).
  def self.tanimoto_distance_bits(a : Bytes, b : Bytes, *, backend : Backend = Backend::Auto) : Float64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0.0_f64 if a.empty?
    inter, uni = dispatch_bit_set_counts(a.to_unsafe, b.to_unsafe, a.size.to_u64, backend)
    uni == 0_u64 ? 0.0_f64 : (uni &- inter).to_f64 / uni.to_f64
  end

  # Returns the bitwise Tanimoto distance over 64-bit word slices.
  def self.tanimoto_distance_bits(a : Slice(UInt64), b : Slice(UInt64), *, backend : Backend = Backend::Auto) : Float64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0.0_f64 if a.empty?
    nbytes = Validation.bytesize_u64(a)
    inter, uni = dispatch_bit_set_counts(a.to_unsafe.as(Pointer(UInt8)), b.to_unsafe.as(Pointer(UInt8)), nbytes, backend)
    uni == 0_u64 ? 0.0_f64 : (uni &- inter).to_f64 / uni.to_f64
  end
end

# Track 4 Expansion · Lane 1: Vectorized Float32 & Float64 Distances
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
  private def self.dispatch_dot_f32(a : Pointer(Float32), b : Pointer(Float32), len : Int32, backend : Backend) : Float32
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if CPU.avx512? && CPU.fma?
          X86::Distances.dot_f32_avx512_fma(a, b, len)
        elsif CPU.supported?(Backend::AVX2)
          if CPU.fma?
            X86::Distances.dot_f32_avx2_fma(a, b, len)
          else
            X86::Distances.dot_f32_avx2(a, b, len)
          end
        elsif CPU.supported?(Backend::SSE2)
          X86::Distances.dot_f32_sse2(a, b, len)
        else
          Scalar::Distances.dot_f32_scalar(a, b, len)
        end
      {% elsif flag?(:aarch64) %}
        if CPU.supported?(Backend::NEON)
          ARM::NEONDistances.dot_f32_neon(a, b, len)
        else
          Scalar::Distances.dot_f32_scalar(a, b, len)
        end
      {% else %}
        Scalar::Distances.dot_f32_scalar(a, b, len)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if CPU.fma?
          X86::Distances.dot_f32_avx2_fma(a, b, len)
        else
          X86::Distances.dot_f32_avx2(a, b, len)
        end
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::Distances.dot_f32_sse2(a, b, len)
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEONDistances.dot_f32_neon(a, b, len)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    when .scalar?
      Scalar::Distances.dot_f32_scalar(a, b, len)
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end

  private def self.dispatch_dot_f64(a : Pointer(Float64), b : Pointer(Float64), len : Int32, backend : Backend) : Float64
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if CPU.avx512? && CPU.fma?
          X86::Distances.dot_f64_avx512_fma(a, b, len)
        elsif CPU.supported?(Backend::AVX2)
          if CPU.fma?
            X86::Distances.dot_f64_avx2_fma(a, b, len)
          else
            X86::Distances.dot_f64_avx2(a, b, len)
          end
        elsif CPU.supported?(Backend::SSE2)
          X86::Distances.dot_f64_sse2(a, b, len)
        else
          Scalar::Distances.dot_f64_scalar(a, b, len)
        end
      {% elsif flag?(:aarch64) %}
        if CPU.supported?(Backend::NEON)
          ARM::NEONDistances.dot_f64_neon(a, b, len)
        else
          Scalar::Distances.dot_f64_scalar(a, b, len)
        end
      {% else %}
        Scalar::Distances.dot_f64_scalar(a, b, len)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if CPU.fma?
          X86::Distances.dot_f64_avx2_fma(a, b, len)
        else
          X86::Distances.dot_f64_avx2(a, b, len)
        end
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::Distances.dot_f64_sse2(a, b, len)
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEONDistances.dot_f64_neon(a, b, len)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    when .scalar?
      Scalar::Distances.dot_f64_scalar(a, b, len)
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end

  private def self.dispatch_l2_squared_f32(a : Pointer(Float32), b : Pointer(Float32), len : Int32, backend : Backend) : Float32
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if CPU.avx512? && CPU.fma?
          X86::Distances.l2_squared_f32_avx512_fma(a, b, len)
        elsif CPU.supported?(Backend::AVX2)
          if CPU.fma?
            X86::Distances.l2_squared_f32_avx2_fma(a, b, len)
          else
            X86::Distances.l2_squared_f32_avx2(a, b, len)
          end
        elsif CPU.supported?(Backend::SSE2)
          X86::Distances.l2_squared_f32_sse2(a, b, len)
        else
          Scalar::Distances.l2_squared_f32_scalar(a, b, len)
        end
      {% elsif flag?(:aarch64) %}
        if CPU.supported?(Backend::NEON)
          ARM::NEONDistances.l2_squared_f32_neon(a, b, len)
        else
          Scalar::Distances.l2_squared_f32_scalar(a, b, len)
        end
      {% else %}
        Scalar::Distances.l2_squared_f32_scalar(a, b, len)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if CPU.fma?
          X86::Distances.l2_squared_f32_avx2_fma(a, b, len)
        else
          X86::Distances.l2_squared_f32_avx2(a, b, len)
        end
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::Distances.l2_squared_f32_sse2(a, b, len)
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEONDistances.l2_squared_f32_neon(a, b, len)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    when .scalar?
      Scalar::Distances.l2_squared_f32_scalar(a, b, len)
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end

  private def self.dispatch_l2_squared_f64(a : Pointer(Float64), b : Pointer(Float64), len : Int32, backend : Backend) : Float64
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if CPU.avx512? && CPU.fma?
          X86::Distances.l2_squared_f64_avx512_fma(a, b, len)
        elsif CPU.supported?(Backend::AVX2)
          if CPU.fma?
            X86::Distances.l2_squared_f64_avx2_fma(a, b, len)
          else
            X86::Distances.l2_squared_f64_avx2(a, b, len)
          end
        elsif CPU.supported?(Backend::SSE2)
          X86::Distances.l2_squared_f64_sse2(a, b, len)
        else
          Scalar::Distances.l2_squared_f64_scalar(a, b, len)
        end
      {% elsif flag?(:aarch64) %}
        if CPU.supported?(Backend::NEON)
          ARM::NEONDistances.l2_squared_f64_neon(a, b, len)
        else
          Scalar::Distances.l2_squared_f64_scalar(a, b, len)
        end
      {% else %}
        Scalar::Distances.l2_squared_f64_scalar(a, b, len)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if CPU.fma?
          X86::Distances.l2_squared_f64_avx2_fma(a, b, len)
        else
          X86::Distances.l2_squared_f64_avx2(a, b, len)
        end
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::Distances.l2_squared_f64_sse2(a, b, len)
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEONDistances.l2_squared_f64_neon(a, b, len)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    when .scalar?
      Scalar::Distances.l2_squared_f64_scalar(a, b, len)
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end

  private def self.dispatch_cosine_parts_f32(a : Pointer(Float32), b : Pointer(Float32), len : Int32, backend : Backend) : {Float64, Float64, Float64}
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if CPU.avx512? && CPU.fma?
          X86::Distances.cosine_parts_f32_avx512_fma(a, b, len)
        elsif CPU.supported?(Backend::AVX2)
          if CPU.fma?
            X86::Distances.cosine_parts_f32_avx2_fma(a, b, len)
          else
            X86::Distances.cosine_parts_f32_avx2(a, b, len)
          end
        elsif CPU.supported?(Backend::SSE2)
          X86::Distances.cosine_parts_f32_sse2(a, b, len)
        else
          Scalar::Distances.cosine_parts_f32_scalar(a, b, len)
        end
      {% elsif flag?(:aarch64) %}
        if CPU.supported?(Backend::NEON)
          ARM::NEONDistances.cosine_parts_f32_neon(a, b, len)
        else
          Scalar::Distances.cosine_parts_f32_scalar(a, b, len)
        end
      {% else %}
        Scalar::Distances.cosine_parts_f32_scalar(a, b, len)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if CPU.fma?
          X86::Distances.cosine_parts_f32_avx2_fma(a, b, len)
        else
          X86::Distances.cosine_parts_f32_avx2(a, b, len)
        end
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::Distances.cosine_parts_f32_sse2(a, b, len)
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEONDistances.cosine_parts_f32_neon(a, b, len)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    when .scalar?
      Scalar::Distances.cosine_parts_f32_scalar(a, b, len)
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end

  private def self.dispatch_cosine_parts_f64(a : Pointer(Float64), b : Pointer(Float64), len : Int32, backend : Backend) : {Float64, Float64, Float64}
    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if CPU.avx512? && CPU.fma?
          X86::Distances.cosine_parts_f64_avx512_fma(a, b, len)
        elsif CPU.supported?(Backend::AVX2)
          if CPU.fma?
            X86::Distances.cosine_parts_f64_avx2_fma(a, b, len)
          else
            X86::Distances.cosine_parts_f64_avx2(a, b, len)
          end
        elsif CPU.supported?(Backend::SSE2)
          X86::Distances.cosine_parts_f64_sse2(a, b, len)
        else
          Scalar::Distances.cosine_parts_f64_scalar(a, b, len)
        end
      {% elsif flag?(:aarch64) %}
        if CPU.supported?(Backend::NEON)
          ARM::NEONDistances.cosine_parts_f64_neon(a, b, len)
        else
          Scalar::Distances.cosine_parts_f64_scalar(a, b, len)
        end
      {% else %}
        Scalar::Distances.cosine_parts_f64_scalar(a, b, len)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if CPU.fma?
          X86::Distances.cosine_parts_f64_avx2_fma(a, b, len)
        else
          X86::Distances.cosine_parts_f64_avx2(a, b, len)
        end
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::Distances.cosine_parts_f64_sse2(a, b, len)
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        ARM::NEONDistances.cosine_parts_f64_neon(a, b, len)
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    when .scalar?
      Scalar::Distances.cosine_parts_f64_scalar(a, b, len)
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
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
    dispatch_dot_f32(a.to_unsafe, b.to_unsafe, a.size, backend)
  end

  # Returns the `Float64` dot product `sum(a[i] * b[i])` (`0.0_f64` for empty slices).
  def self.dot_f64(a : Slice(Float64), b : Slice(Float64), *, backend : Backend = Backend::Auto) : Float64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0.0_f64 if a.empty?
    dispatch_dot_f64(a.to_unsafe, b.to_unsafe, a.size, backend)
  end

  # Returns the squared Euclidean (L2) distance `sum((a[i] - b[i])^2)` (`0.0_f32` for empty slices).
  def self.l2_squared_f32(a : Slice(Float32), b : Slice(Float32), *, backend : Backend = Backend::Auto) : Float32
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0.0_f32 if a.empty?
    dispatch_l2_squared_f32(a.to_unsafe, b.to_unsafe, a.size, backend)
  end

  # Returns the squared Euclidean (L2) distance `sum((a[i] - b[i])^2)` (`0.0_f64` for empty slices).
  def self.l2_squared_f64(a : Slice(Float64), b : Slice(Float64), *, backend : Backend = Backend::Auto) : Float64
    CPU.validate!(backend)
    raise ArgumentError.new("length must be non-negative") if a.size < 0 || b.size < 0
    raise ArgumentError.new("length mismatch") if a.size != b.size
    return 0.0_f64 if a.empty?
    dispatch_l2_squared_f64(a.to_unsafe, b.to_unsafe, a.size, backend)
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
    dot, norm_a_sq, norm_b_sq = dispatch_cosine_parts_f32(a.to_unsafe, b.to_unsafe, a.size, backend)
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
    dot, norm_a_sq, norm_b_sq = dispatch_cosine_parts_f64(a.to_unsafe, b.to_unsafe, a.size, backend)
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
