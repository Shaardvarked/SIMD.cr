# Track 3 Wave 3: SIMD UTF-8 validation (`SIMD::UTF8.valid?` / `SIMD.valid_utf8?`).
#
# Dispatches across:
# - x86-64: AVX-512BW (64B/iter) -> AVX2 (32B/iter) -> SSSE3 (16B/iter) -> Scalar RFC 3629
# - AArch64: NEON (16B/iter) -> Scalar RFC 3629
#
# Enforces R16: `CPU.validate!(backend)` runs unconditionally before empty-input early return.
require "./core"

{% if flag?(:x86_64) %}
  require "./backends/x86/utf8"
  require "./backends/x86/sse2/utf8"
  require "./backends/x86/avx2/utf8"
  require "./backends/x86/avx512/utf8"
{% elsif flag?(:aarch64) %}
  require "./backends/arm/neon/utf8"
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
    return true if len == 0

    ptr = input.to_unsafe

    case backend.family
    when .auto?
      {% if flag?(:x86_64) %}
        if CPU.avx512? && len >= 64
          X86::UTF8.valid_avx512(ptr, len)
        elsif CPU.supported?(Backend::AVX2) && len >= 32
          X86::UTF8.valid_avx2(ptr, len)
        elsif CPU.ssse3? && len >= 16
          X86::UTF8.valid_ssse3(ptr, len)
        else
          valid_scalar(ptr, len)
        end
      {% elsif flag?(:aarch64) %}
        if CPU.supported?(Backend::NEON) && len >= 16
          ARM::NEONUTF8.valid_neon(ptr, len)
        else
          valid_scalar(ptr, len)
        end
      {% else %}
        valid_scalar(ptr, len)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        if len >= 32
          X86::UTF8.valid_avx2(ptr, len)
        elsif CPU.ssse3? && len >= 16
          X86::UTF8.valid_ssse3(ptr, len)
        else
          valid_scalar(ptr, len)
        end
      {% else %}
        raise ArgumentError.new("AVX2 is not available on this architecture")
      {% end %}
    when .sse2?
      {% if flag?(:x86_64) %}
        if CPU.ssse3? && len >= 16
          X86::UTF8.valid_ssse3(ptr, len)
        else
          valid_scalar(ptr, len)
        end
      {% else %}
        raise ArgumentError.new("SSE2 is not available on this architecture")
      {% end %}
    when .neon?
      {% if flag?(:aarch64) %}
        if len >= 16
          ARM::NEONUTF8.valid_neon(ptr, len)
        else
          valid_scalar(ptr, len)
        end
      {% else %}
        raise ArgumentError.new("NEON is not available on this architecture")
      {% end %}
    when .scalar?
      valid_scalar(ptr, len)
    else
      raise ArgumentError.new("invalid SIMD backend")
    end
  end

  # Strict RFC 3629 UTF-8 validation over a `String`'s raw byte slice (`input.to_slice`).
  def self.valid?(input : String, *, backend : Backend = Backend::Auto) : Bool
    valid?(input.to_slice, backend: backend)
  end

  # :nodoc:
  # Pure scalar RFC 3629 UTF-8 validator (zero allocation).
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
