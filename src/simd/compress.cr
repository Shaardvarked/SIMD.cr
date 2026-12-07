# Track 2 Wave 4: Branchless stream compaction (`SIMD.compress`, `SIMD.compress_copy`)
# and expansion (`SIMD.expand`, `SIMD.expand_copy`) over all 10 primitive element types.
#
# Uses packed LSB-first Boolean masks (`mask : Bytes`, `ceil(n / 8)` bytes, canonical
# zero high padding bits), matching `SIMD.pack_mask` and `SIMD.select_mask_packed`.
require "./core"

{% if flag?(:x86_64) %}
  require "./backends/x86/compress"
  require "./backends/x86/sse2/compress"
  require "./backends/x86/avx2/compress"
  require "./backends/x86/avx512/compress"
{% elsif flag?(:aarch64) %}
  require "./backends/arm/neon/compress"
{% end %}

module SIMD::Scalar
  def self.compress_raw(dst : Pointer(T), src : Pointer(T), mask : Pointer(UInt8), src_len : Int32) : Int32 forall T
    d = 0
    i = 0
    while i < src_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[d] = src[i]
        d += 1
      end
      i += 1
    end
    d
  end

  def self.expand_raw(dst : Pointer(T), src : Pointer(T), mask : Pointer(UInt8), dst_len : Int32) : Int32 forall T
    s = 0
    i = 0
    while i < dst_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[i] = src[s]
        s += 1
      else
        dst[i] = T.zero
      end
      i += 1
    end
    s
  end
end

module SIMD
  # R15: Safe popcount of packed mask bytes — never reads past `mask.size`.
  private def self.count_mask_bits(mask : Bytes) : Int32
    {% if flag?(:x86_64) %}
      return X86::Compress.count_mask_bits_popcnt(mask) if CPU.popcnt?
    {% end %}
    total = 0
    i = 0
    len = mask.size
    while i < len
      total += mask.unsafe_fetch(i).popcount.to_i32
      i += 1
    end
    total
  end

  {% for spec in [
                   {UInt8, UInt8, 8},
                   {Int8, UInt8, 8},
                   {UInt16, UInt16, 16},
                   {Int16, UInt16, 16},
                   {UInt32, UInt32, 32},
                   {Int32, UInt32, 32},
                   {Float32, UInt32, 32},
                   {UInt64, UInt64, 64},
                   {Int64, UInt64, 64},
                   {Float64, UInt64, 64},
                 ] %}
    {% elem_type = spec[0] %}
    {% raw_type = spec[1] %}
    {% width = spec[2] %}

    # Compacts elements of `src` where the corresponding packed bit in `mask` is 1
    # into `dst[0...selected]`. Leaves `dst[selected...]` strictly untouched (R8).
    # Exact in-place `dst.to_unsafe == src.to_unsafe` is supported; partial overlap raises.
    def self.compress(dst : Slice({{elem_type}}), src : Slice({{elem_type}}), mask : Bytes, *, backend : Backend = Backend::Auto) : Int32
      CPU.validate!(backend)
      # R16: Atomic pre-write validation unconditionally before any empty? early return.
      validate_writable!(dst)
      validate_packed_mask!(mask, src.size)
      raise ArgumentError.new("destination must not overlap mask") if regions_overlap?(dst, mask)
      if dst.to_unsafe != src.to_unsafe && regions_overlap?(dst, src)
        raise ArgumentError.new("partial overlap with destination is not supported")
      end
      selected = count_mask_bits(mask)
      raise ArgumentError.new("destination too small for compressed output") if dst.size < selected
      return 0 if src.size == 0 || selected == 0

      dst_ptr = dst.to_unsafe.as(Pointer({{raw_type}}))
      src_ptr = src.to_unsafe.as(Pointer({{raw_type}}))
      mask_ptr = mask.to_unsafe

      case backend.family
      when .auto?
        {% if flag?(:x86_64) %}
          {% if width == 8 %}
            if CPU.avx512? && CPU.popcnt? && CPU.avx512_vbmi2?
              X86::Compress.compress_8_avx512(dst_ptr, src_ptr, mask_ptr, src.size, selected)
            elsif CPU.supported?(Backend::AVX2)
              if CPU.bmi2?
                X86::Compress.compress_8_avx2_bmi2(dst_ptr, src_ptr, mask_ptr, src.size, selected)
              else
                X86::Compress.compress_8_avx2_lut(dst_ptr, src_ptr, mask_ptr, src.size, selected)
              end
            elsif CPU.ssse3?
              X86::Compress.compress_8_ssse3(dst_ptr, src_ptr, mask_ptr, src.size, selected)
            else
              Scalar.compress_raw(dst_ptr, src_ptr, mask_ptr, src.size)
            end
          {% elsif width == 16 %}
            if CPU.avx512? && CPU.popcnt? && CPU.avx512_vbmi2?
              X86::Compress.compress_16_avx512(dst_ptr, src_ptr, mask_ptr, src.size, selected)
            elsif CPU.supported?(Backend::AVX2)
              X86::Compress.compress_16_avx2(dst_ptr, src_ptr, mask_ptr, src.size, selected)
            elsif CPU.ssse3?
              X86::Compress.compress_16_ssse3(dst_ptr, src_ptr, mask_ptr, src.size, selected)
            else
              Scalar.compress_raw(dst_ptr, src_ptr, mask_ptr, src.size)
            end
          {% else %}
            if CPU.avx512? && CPU.popcnt?
              X86::Compress.compress_{{width}}_avx512(dst_ptr, src_ptr, mask_ptr, src.size, selected)
            elsif CPU.supported?(Backend::AVX2)
              X86::Compress.compress_{{width}}_avx2(dst_ptr, src_ptr, mask_ptr, src.size, selected)
            elsif CPU.ssse3?
              X86::Compress.compress_{{width}}_ssse3(dst_ptr, src_ptr, mask_ptr, src.size, selected)
            else
              Scalar.compress_raw(dst_ptr, src_ptr, mask_ptr, src.size)
            end
          {% end %}
        {% elsif flag?(:aarch64) %}
          if CPU.supported?(Backend::NEON)
            ARM::NEONCompress.compress_{{width}}(dst_ptr, src_ptr, mask_ptr, src.size, selected)
          else
            Scalar.compress_raw(dst_ptr, src_ptr, mask_ptr, src.size)
          end
        {% else %}
          Scalar.compress_raw(dst_ptr, src_ptr, mask_ptr, src.size)
        {% end %}
      when .avx2?
        {% if flag?(:x86_64) %}
          {% if width == 8 %}
            if CPU.bmi2?
              X86::Compress.compress_8_avx2_bmi2(dst_ptr, src_ptr, mask_ptr, src.size, selected)
            else
              X86::Compress.compress_8_avx2_lut(dst_ptr, src_ptr, mask_ptr, src.size, selected)
            end
          {% else %}
            X86::Compress.compress_{{width}}_avx2(dst_ptr, src_ptr, mask_ptr, src.size, selected)
          {% end %}
        {% else %}
          raise ArgumentError.new("AVX2 is not available on this architecture")
        {% end %}
      when .sse2?
        {% if flag?(:x86_64) %}
          if CPU.ssse3?
            X86::Compress.compress_{{width}}_ssse3(dst_ptr, src_ptr, mask_ptr, src.size, selected)
          else
            Scalar.compress_raw(dst_ptr, src_ptr, mask_ptr, src.size)
          end
        {% else %}
          raise ArgumentError.new("SSE2 is not available on this architecture")
        {% end %}
      when .neon?
        {% if flag?(:aarch64) %}
          ARM::NEONCompress.compress_{{width}}(dst_ptr, src_ptr, mask_ptr, src.size, selected)
        {% else %}
          raise ArgumentError.new("NEON is not available on this architecture")
        {% end %}
      when .scalar?
        Scalar.compress_raw(dst_ptr, src_ptr, mask_ptr, src.size)
      else
        raise ArgumentError.new("invalid SIMD backend")
      end
    end

    # Allocating convenience wrapper for `SIMD.compress`.
    def self.compress_copy(src : Slice({{elem_type}}), mask : Bytes, *, backend : Backend = Backend::Auto) : Slice({{elem_type}})
      CPU.validate!(backend)
      validate_packed_mask!(mask, src.size)
      selected = count_mask_bits(mask)
      dst = Slice({{elem_type}}).new(selected, {{elem_type}}.zero)
      compress(dst, src, mask, backend: backend) if selected > 0
      dst
    end

    # Expands contiguous elements from `src` into `dst` positions where the corresponding
    # packed bit in `mask` is 1, deterministically writing `0` (`0.0`) to masked-off lanes.
    # Rejects any overlap between `dst` and `src` or `mask` (R16).
    def self.expand(dst : Slice({{elem_type}}), src : Slice({{elem_type}}), mask : Bytes, *, backend : Backend = Backend::Auto) : Int32
      CPU.validate!(backend)
      # R16: Atomic pre-write validation unconditionally before any empty? early return.
      validate_writable!(dst)
      validate_packed_mask!(mask, dst.size)
      raise ArgumentError.new("destination must not overlap mask") if regions_overlap?(dst, mask)
      raise ArgumentError.new("destination must not overlap source") if regions_overlap?(dst, src)
      needed = count_mask_bits(mask)
      raise ArgumentError.new("source too small for expanded output") if src.size < needed
      return 0 if dst.size == 0

      dst_ptr = dst.to_unsafe.as(Pointer({{raw_type}}))
      src_ptr = src.to_unsafe.as(Pointer({{raw_type}}))
      mask_ptr = mask.to_unsafe

      case backend.family
      when .auto?
        {% if flag?(:x86_64) %}
          {% if width == 8 || width == 16 %}
            if CPU.avx512? && CPU.popcnt? && CPU.avx512_vbmi2?
              X86::Compress.expand_{{width}}_avx512(dst_ptr, src_ptr, mask_ptr, dst.size, src.size)
            elsif CPU.supported?(Backend::AVX2)
              X86::Compress.expand_{{width}}_avx2(dst_ptr, src_ptr, mask_ptr, dst.size, src.size)
            elsif CPU.ssse3?
              X86::Compress.expand_{{width}}_ssse3(dst_ptr, src_ptr, mask_ptr, dst.size, src.size)
            else
              Scalar.expand_raw(dst_ptr, src_ptr, mask_ptr, dst.size)
            end
          {% else %}
            if CPU.avx512? && CPU.popcnt?
              X86::Compress.expand_{{width}}_avx512(dst_ptr, src_ptr, mask_ptr, dst.size, src.size)
            elsif CPU.supported?(Backend::AVX2)
              X86::Compress.expand_{{width}}_avx2(dst_ptr, src_ptr, mask_ptr, dst.size, src.size)
            elsif CPU.ssse3?
              X86::Compress.expand_{{width}}_ssse3(dst_ptr, src_ptr, mask_ptr, dst.size, src.size)
            else
              Scalar.expand_raw(dst_ptr, src_ptr, mask_ptr, dst.size)
            end
          {% end %}
        {% elsif flag?(:aarch64) %}
          if CPU.supported?(Backend::NEON)
            ARM::NEONCompress.expand_{{width}}(dst_ptr, src_ptr, mask_ptr, dst.size, src.size)
          else
            Scalar.expand_raw(dst_ptr, src_ptr, mask_ptr, dst.size)
          end
        {% else %}
          Scalar.expand_raw(dst_ptr, src_ptr, mask_ptr, dst.size)
        {% end %}
      when .avx2?
        {% if flag?(:x86_64) %}
          X86::Compress.expand_{{width}}_avx2(dst_ptr, src_ptr, mask_ptr, dst.size, src.size)
        {% else %}
          raise ArgumentError.new("AVX2 is not available on this architecture")
        {% end %}
      when .sse2?
        {% if flag?(:x86_64) %}
          if CPU.ssse3?
            X86::Compress.expand_{{width}}_ssse3(dst_ptr, src_ptr, mask_ptr, dst.size, src.size)
          else
            Scalar.expand_raw(dst_ptr, src_ptr, mask_ptr, dst.size)
          end
        {% else %}
          raise ArgumentError.new("SSE2 is not available on this architecture")
        {% end %}
      when .neon?
        {% if flag?(:aarch64) %}
          ARM::NEONCompress.expand_{{width}}(dst_ptr, src_ptr, mask_ptr, dst.size, src.size)
        {% else %}
          raise ArgumentError.new("NEON is not available on this architecture")
        {% end %}
      when .scalar?
        Scalar.expand_raw(dst_ptr, src_ptr, mask_ptr, dst.size)
      else
        raise ArgumentError.new("invalid SIMD backend")
      end
    end

    # Allocating convenience wrapper for `SIMD.expand`.
    def self.expand_copy(src : Slice({{elem_type}}), mask : Bytes, size : Int32? = nil, *, backend : Backend = Backend::Auto) : Slice({{elem_type}})
      CPU.validate!(backend)
      resolved_size = if size.nil?
                        raise ArgumentError.new("slice length must be non-negative") if mask.size < 0
                        total_bits = mask.size.to_i64 * 8_i64
                        if total_bits > Int32::MAX.to_i64
                          raise ArgumentError.new("mask size overflows Int32 element count")
                        end
                        total_bits.to_i32
                      else
                        size
                      end
      validate_packed_mask!(mask, resolved_size)
      raise ArgumentError.new("slice length must be non-negative") if src.size < 0
      needed = count_mask_bits(mask)
      raise ArgumentError.new("source too small for expanded output") if src.size < needed
      dst = Slice({{elem_type}}).new(resolved_size, {{elem_type}}.zero)
      expand(dst, src, mask, backend: backend) if resolved_size > 0
      dst
    end
  {% end %}
end
