# SIMD UTF-8 validation (`SIMD::UTF8.valid?` / `SIMD.valid_utf8?`).
#
# Dispatches across:
# - x86-64: AVX-512BW (64B/iter) -> AVX2 (32B/iter) -> SSSE3 (16B/iter) -> Scalar RFC 3629
# - AArch64: NEON (16B/iter) -> Scalar RFC 3629
#
# `Auto` requires a full block for each vector kernel. An explicit backend
# selects the best supported kernel at or below its tier at any length.
# SSSE3 is tier `SSE41`, so explicit `SSE2` runs Scalar.
# Even empty inputs go through backend validation and dispatch. With tracing
# enabled, both entry points report `UTF8.valid?` with `n` in bytes.
require "./core"

{% if flag?(:x86_64) %}
  require "./backends/x86/UTF-8"
  require "./backends/x86/SSE2/UTF-8"
  require "./backends/x86/AVX2/UTF-8"
  require "./backends/x86/AVX-512/UTF-8"
{% elsif flag?(:aarch64) %}
  require "./backends/ARM/NEON/UTF-8"
{% end %}

module SIMD::UTF8
  # Strict RFC 3629 UTF-8 validation over raw bytes.
  # Rejects overlong encodings, UTF-16 surrogates (U+D800..U+DFFF),
  # code points above U+10FFFF, unexpected/missing continuation bytes,
  # and truncated sequences at EOF.
  def self.valid?(input : Bytes, *, backend : Backend = Backend::Auto) : Bool
    CPU.validate!(backend)
    len = input.size
    raise ArgumentError.new("slice length must be non-negative") if len < 0
    return valid_traced(input.to_unsafe, len, backend) if CPU.trace?
    valid_by_tier(input.to_unsafe, len, backend) { }
  end

  # `valid?` while a dispatch sink is installed: reports the kernel it ran
  # (docs/PLAN.md D8). Out of line, so the untraced path keeps nothing alive
  # across its kernel call, which stays a tail call.
  @[NoInline]
  private def self.valid_traced(ptr : Pointer(UInt8), len : Int32, backend : Backend) : Bool
    ran = "scalar"
    valid = valid_by_tier(ptr, len, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("UTF8.valid?", len, backend, ran)
    valid
  end

  # Auto takes each kernel from one block of input; an explicit backend runs
  # its best kernel at or below its tier at every length, 0 included
  # (docs/PLAN.md D4). Only vector paths yield a kernel suffix.
  private def self.valid_by_tier(ptr : Pointer(UInt8), len : Int32, backend : Backend, &) : Bool
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512? && (exact || len >= 64)
        yield "avx512"
        X86::UTF8.valid_avx512(ptr, len)
      elsif t >= 3 && CPU.supported?(Backend::AVX2) && (exact || len >= 32)
        yield "avx2"
        X86::UTF8.valid_avx2(ptr, len)
      elsif t >= 2 && CPU.ssse3? && (exact || len >= 16)
        yield "ssse3"
        X86::UTF8.valid_ssse3(ptr, len)
      else
        valid_scalar(ptr, len)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON) && (exact || len >= 16)
        yield "neon"
        ARM::NEON::UTF8.valid_neon(ptr, len)
      else
        valid_scalar(ptr, len)
      end
    {% else %}
      valid_scalar(ptr, len)
    {% end %}
  end

  # Strict RFC 3629 UTF-8 validation over a `String`'s raw byte slice (`input.to_slice`).
  def self.valid?(input : String, *, backend : Backend = Backend::Auto) : Bool
    valid?(input.to_slice, backend: backend)
  end

  # :nodoc:
  # Scalar RFC 3629 UTF-8 validator; allocates nothing.
  def self.valid_scalar(ptr : Pointer(UInt8), len : Int32) : Bool
    i = 0
    while i < len
      b0 = ptr[i]
      if b0 < 0x80_u8
        i += 1
      elsif b0 >= 0xC2_u8 && b0 <= 0xDF_u8
        return false if i + 1 >= len
        b1 = ptr[i + 1]
        return false if (b1 & 0xC0_u8) != 0x80_u8
        i += 2
      elsif b0 == 0xE0_u8
        return false if len - i < 3
        b1 = ptr[i + 1]
        b2 = ptr[i + 2]
        return false if b1 < 0xA0_u8 || b1 > 0xBF_u8 || (b2 & 0xC0_u8) != 0x80_u8
        i += 3
      elsif (b0 >= 0xE1_u8 && b0 <= 0xEC_u8) || (b0 >= 0xEE_u8 && b0 <= 0xEF_u8)
        return false if len - i < 3
        b1 = ptr[i + 1]
        b2 = ptr[i + 2]
        return false if (b1 & 0xC0_u8) != 0x80_u8 || (b2 & 0xC0_u8) != 0x80_u8
        i += 3
      elsif b0 == 0xED_u8
        return false if len - i < 3
        b1 = ptr[i + 1]
        b2 = ptr[i + 2]
        return false if b1 < 0x80_u8 || b1 > 0x9F_u8 || (b2 & 0xC0_u8) != 0x80_u8
        i += 3
      elsif b0 == 0xF0_u8
        return false if len - i < 4
        b1 = ptr[i + 1]
        b2 = ptr[i + 2]
        b3 = ptr[i + 3]
        return false if b1 < 0x90_u8 || b1 > 0xBF_u8 || (b2 & 0xC0_u8) != 0x80_u8 || (b3 & 0xC0_u8) != 0x80_u8
        i += 4
      elsif b0 >= 0xF1_u8 && b0 <= 0xF3_u8
        return false if len - i < 4
        b1 = ptr[i + 1]
        b2 = ptr[i + 2]
        b3 = ptr[i + 3]
        return false if (b1 & 0xC0_u8) != 0x80_u8 || (b2 & 0xC0_u8) != 0x80_u8 || (b3 & 0xC0_u8) != 0x80_u8
        i += 4
      elsif b0 == 0xF4_u8
        return false if len - i < 4
        b1 = ptr[i + 1]
        b2 = ptr[i + 2]
        b3 = ptr[i + 3]
        return false if b1 < 0x80_u8 || b1 > 0x8F_u8 || (b2 & 0xC0_u8) != 0x80_u8 || (b3 & 0xC0_u8) != 0x80_u8
        i += 4
      else
        return false
      end
    end
    true
  end
end

module SIMD
  def self.valid_utf8?(input : Bytes, *, backend : Backend = Backend::Auto) : Bool
    UTF8.valid?(input, backend: backend)
  end

  # Validates `input`'s raw UTF-8 bytes (`String#to_slice`) against RFC 3629.
  def self.valid_utf8?(input : String, *, backend : Backend = Backend::Auto) : Bool
    UTF8.valid?(input, backend: backend)
  end
end
