# Stream compaction (`SIMD.compress`, `SIMD.compress_copy`)
# and expansion (`SIMD.expand`, `SIMD.expand_copy`) over all 10 primitive element types.
#
# Masks use exactly `ceil(n / 8)` bytes, LSB first, with unused high bits
# zero as in `SIMD.pack_mask` and `SIMD.select_mask_packed`. `n` counts source
# elements for compression and destination elements for expansion.
require "./core"

{% if flag?(:x86_64) %}
  require "./backends/x86/compress"
  require "./backends/x86/SSE2/compress"
  require "./backends/x86/AVX2/compress"
  require "./backends/x86/AVX-512/compress"
{% elsif flag?(:aarch64) %}
  require "./backends/ARM/NEON/compress"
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
  # All four methods validate the mask even for `n == 0`, then skip dispatch
  # in that case. For positive `n` after preflight, each traces its own mask
  # count under its name plus `/count_mask_bits`. A capacity failure stops there.
  # `SIMD.compress` reports its kernel only for a positive count. `SIMD.expand`
  # also reports its kernel for a zero count because it must zero the output.
  # A `_copy` wrapper that calls either method gets both its count and the
  # wrapped method's count in the trace, followed by the kernel event.
  # All events use the same element count `n` and omit `done` (docs/PLAN.md D8).
  #
  # Each selection takes the best supported kernel within the backend's tier
  # ceiling, with no length threshold (docs/PLAN.md D4). POPCNT for counting
  # and SSSE3 for shuffling are tier `SSE41`. Explicit `SSE2` runs Scalar.
  # Only 8-bit AVX2 compression uses BMI2, with a lookup table fallback.
  # All AVX-512 kernels require POPCNT in addition to the `AVX512` tier.
  # The 8- and 16-bit kernels also require AVX512-VBMI2.

  # Popcount of packed mask bytes that never reads past `mask.size`.
  # `popcntq` where the CPU has POPCNT and `t` allows it; otherwise plain
  # Crystal, which `Scalar` and `SSE2` always run.
  private def self.count_mask_bits(mask : Bytes, t : Int32, &) : Int32
    {% if flag?(:x86_64) %}
      if t >= 2 && CPU.popcnt?
        yield "popcnt"
        return X86::Compress.count_mask_bits_popcnt(mask)
      end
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

  # `count_mask_bits` while a dispatch sink is installed, for the `_copy`
  # variants: reports under `op`, the caller's literal name, with its element
  # count `n`.
  @[NoInline]
  private def self.count_mask_bits_traced(op : String, mask : Bytes, n : Int32, backend : Backend) : Int32
    ran = "scalar"
    total = count_mask_bits(mask, CPU.tier(backend)) { |kernel| ran = kernel }
    CPU.trace_dispatch(op, n, backend, ran)
    total
  end

  {% for width in [8, 16, 32, 64] %}
    {% raw_type = "UInt#{width}".id %}

    private def self.compress_by_tier(dst : Pointer({{raw_type}}), src : Pointer({{raw_type}}), mask : Pointer(UInt8), src_len : Int32, selected : Int32, t : Int32, &) : Int32
      {% if flag?(:x86_64) %}
        {% if width == 8 %}
          if t >= 4 && CPU.avx512? && CPU.popcnt? && CPU.avx512_vbmi2?
            yield "avx512"
            X86::Compress.compress_8_avx512(dst, src, mask, src_len, selected)
          elsif t >= 3 && CPU.supported?(Backend::AVX2)
            if CPU.bmi2?
              yield "avx2_bmi2"
              X86::Compress.compress_8_avx2_bmi2(dst, src, mask, src_len, selected)
            else
              yield "avx2_lut"
              X86::Compress.compress_8_avx2_lut(dst, src, mask, src_len, selected)
            end
          elsif t >= 2 && CPU.ssse3?
            yield "ssse3"
            X86::Compress.compress_8_ssse3(dst, src, mask, src_len, selected)
          else
            Scalar.compress_raw(dst, src, mask, src_len)
          end
        {% elsif width == 16 %}
          if t >= 4 && CPU.avx512? && CPU.popcnt? && CPU.avx512_vbmi2?
            yield "avx512"
            X86::Compress.compress_16_avx512(dst, src, mask, src_len, selected)
          elsif t >= 3 && CPU.supported?(Backend::AVX2)
            yield "avx2"
            X86::Compress.compress_16_avx2(dst, src, mask, src_len, selected)
          elsif t >= 2 && CPU.ssse3?
            yield "ssse3"
            X86::Compress.compress_16_ssse3(dst, src, mask, src_len, selected)
          else
            Scalar.compress_raw(dst, src, mask, src_len)
          end
        {% else %}
          if t >= 4 && CPU.avx512? && CPU.popcnt?
            yield "avx512"
            X86::Compress.compress_{{width}}_avx512(dst, src, mask, src_len, selected)
          elsif t >= 3 && CPU.supported?(Backend::AVX2)
            yield "avx2"
            X86::Compress.compress_{{width}}_avx2(dst, src, mask, src_len, selected)
          elsif t >= 2 && CPU.ssse3?
            yield "ssse3"
            X86::Compress.compress_{{width}}_ssse3(dst, src, mask, src_len, selected)
          else
            Scalar.compress_raw(dst, src, mask, src_len)
          end
        {% end %}
      {% elsif flag?(:aarch64) %}
        if t >= 1 && CPU.supported?(Backend::NEON)
          yield "neon"
          ARM::NEON::Compress.compress_{{width}}(dst, src, mask, src_len, selected)
        else
          Scalar.compress_raw(dst, src, mask, src_len)
        end
      {% else %}
        Scalar.compress_raw(dst, src, mask, src_len)
      {% end %}
    end

    private def self.expand_by_tier(dst : Pointer({{raw_type}}), src : Pointer({{raw_type}}), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32, t : Int32, &) : Int32
      {% if flag?(:x86_64) %}
        {% if width == 8 || width == 16 %}
          if t >= 4 && CPU.avx512? && CPU.popcnt? && CPU.avx512_vbmi2?
            yield "avx512"
            X86::Compress.expand_{{width}}_avx512(dst, src, mask, dst_len, src_len)
          elsif t >= 3 && CPU.supported?(Backend::AVX2)
            yield "avx2"
            X86::Compress.expand_{{width}}_avx2(dst, src, mask, dst_len, src_len)
          elsif t >= 2 && CPU.ssse3?
            yield "ssse3"
            X86::Compress.expand_{{width}}_ssse3(dst, src, mask, dst_len, src_len)
          else
            Scalar.expand_raw(dst, src, mask, dst_len)
          end
        {% else %}
          if t >= 4 && CPU.avx512? && CPU.popcnt?
            yield "avx512"
            X86::Compress.expand_{{width}}_avx512(dst, src, mask, dst_len, src_len)
          elsif t >= 3 && CPU.supported?(Backend::AVX2)
            yield "avx2"
            X86::Compress.expand_{{width}}_avx2(dst, src, mask, dst_len, src_len)
          elsif t >= 2 && CPU.ssse3?
            yield "ssse3"
            X86::Compress.expand_{{width}}_ssse3(dst, src, mask, dst_len, src_len)
          else
            Scalar.expand_raw(dst, src, mask, dst_len)
          end
        {% end %}
      {% elsif flag?(:aarch64) %}
        if t >= 1 && CPU.supported?(Backend::NEON)
          yield "neon"
          ARM::NEON::Compress.expand_{{width}}(dst, src, mask, dst_len, src_len)
        else
          Scalar.expand_raw(dst, src, mask, dst_len)
        end
      {% else %}
        Scalar.expand_raw(dst, src, mask, dst_len)
      {% end %}
    end

    # Report the count before checking capacity. Report compaction only
    # when at least one element was selected and the output fits.
    private def self.compress_passes(dst : Pointer({{raw_type}}), dst_size : Int32, src : Pointer({{raw_type}}), src_size : Int32, mask : Bytes, backend : Backend, &) : Int32
      t = CPU.tier(backend)
      ran = "scalar"
      selected = count_mask_bits(mask, t) { |kernel| ran = kernel }
      yield "SIMD.compress/count_mask_bits", ran
      raise ArgumentError.new("destination too small for compressed output") if dst_size < selected
      return 0 if selected == 0
      ran = "scalar"
      written = compress_by_tier(dst, src, mask.to_unsafe, src_size, selected, t) { |kernel| ran = kernel }
      yield "SIMD.compress", ran
      written
    end

    # `compress_passes` while a dispatch sink is installed: one event per
    # selection point, and one `trace?` check per call (docs/PLAN.md D8).
    @[NoInline]
    private def self.compress_traced(dst : Pointer({{raw_type}}), dst_size : Int32, src : Pointer({{raw_type}}), src_size : Int32, mask : Bytes, backend : Backend) : Int32
      compress_passes(dst, dst_size, src, src_size, mask, backend) { |op, kernel| CPU.trace_dispatch(op, src_size, backend, kernel) }
    end

    # Report the count before checking source capacity. Once it passes,
    # report expansion even when the mask selects no elements.
    private def self.expand_passes(dst : Pointer({{raw_type}}), dst_size : Int32, src : Pointer({{raw_type}}), src_size : Int32, mask : Bytes, backend : Backend, &) : Int32
      t = CPU.tier(backend)
      ran = "scalar"
      needed = count_mask_bits(mask, t) { |kernel| ran = kernel }
      yield "SIMD.expand/count_mask_bits", ran
      raise ArgumentError.new("source too small for expanded output") if src_size < needed
      ran = "scalar"
      consumed = expand_by_tier(dst, src, mask.to_unsafe, dst_size, src_size, t) { |kernel| ran = kernel }
      yield "SIMD.expand", ran
      consumed
    end

    # `expand_passes` while a dispatch sink is installed: one event per
    # selection point, and one `trace?` check per call (docs/PLAN.md D8).
    @[NoInline]
    private def self.expand_traced(dst : Pointer({{raw_type}}), dst_size : Int32, src : Pointer({{raw_type}}), src_size : Int32, mask : Bytes, backend : Backend) : Int32
      expand_passes(dst, dst_size, src, src_size, mask, backend) { |op, kernel| CPU.trace_dispatch(op, dst_size, backend, kernel) }
    end
  {% end %}

  {% for spec in [
                   {UInt8, UInt8},
                   {Int8, UInt8},
                   {UInt16, UInt16},
                   {Int16, UInt16},
                   {UInt32, UInt32},
                   {Int32, UInt32},
                   {Float32, UInt32},
                   {UInt64, UInt64},
                   {Int64, UInt64},
                   {Float64, UInt64},
                 ] %}
    {% elem_type = spec[0] %}
    {% raw_type = spec[1] %}

    # Compacts elements of `src` where the corresponding packed bit in `mask` is 1
    # into `dst[0...selected]`. Leaves `dst[selected...]` untouched.
    # Exact in-place `dst.to_unsafe == src.to_unsafe` is supported; partial overlap raises.
    def self.compress(dst : Slice({{elem_type}}), src : Slice({{elem_type}}), mask : Bytes, *, backend : Backend = Backend::Auto) : Int32
      CPU.validate!(backend)
      # Destination capacity depends on the count in `compress_passes`.
      validate_writable!(dst)
      validate_packed_mask!(mask, src.size)
      raise ArgumentError.new("destination must not overlap mask") if regions_overlap?(dst, mask)
      if dst.to_unsafe != src.to_unsafe && regions_overlap?(dst, src)
        raise ArgumentError.new("partial overlap with destination is not supported")
      end
      # An empty source has an empty mask, which selects nothing.
      return 0 if src.size == 0

      dst_ptr = dst.to_unsafe.as(Pointer({{raw_type}}))
      src_ptr = src.to_unsafe.as(Pointer({{raw_type}}))
      return compress_traced(dst_ptr, dst.size, src_ptr, src.size, mask, backend) if CPU.trace?
      compress_passes(dst_ptr, dst.size, src_ptr, src.size, mask, backend) { }
    end

    # Returns a slice sized to the number of set bits. For a nonempty source,
    # counts the mask first. Calls `SIMD.compress` only for a positive count.
    def self.compress_copy(src : Slice({{elem_type}}), mask : Bytes, *, backend : Backend = Backend::Auto) : Slice({{elem_type}})
      CPU.validate!(backend)
      validate_packed_mask!(mask, src.size)
      return Slice({{elem_type}}).new(0, {{elem_type}}.zero) if src.size == 0
      selected = CPU.trace? ? count_mask_bits_traced("SIMD.compress_copy/count_mask_bits", mask, src.size, backend) : count_mask_bits(mask, CPU.tier(backend)) { }
      dst = Slice({{elem_type}}).new(selected, {{elem_type}}.zero)
      compress(dst, src, mask, backend: backend) if selected > 0
      dst
    end

    # Expands contiguous elements from `src` into `dst` positions where the corresponding
    # packed bit in `mask` is 1, deterministically writing `0` (`0.0`) to masked-off lanes.
    # Rejects any overlap between `dst` and `src` or `mask`, before writing anything.
    def self.expand(dst : Slice({{elem_type}}), src : Slice({{elem_type}}), mask : Bytes, *, backend : Backend = Backend::Auto) : Int32
      CPU.validate!(backend)
      # Source capacity depends on the count in `expand_passes`.
      validate_writable!(dst)
      validate_packed_mask!(mask, dst.size)
      raise ArgumentError.new("destination must not overlap mask") if regions_overlap?(dst, mask)
      raise ArgumentError.new("destination must not overlap source") if regions_overlap?(dst, src)
      # An empty destination has an empty mask, which needs no source.
      return 0 if dst.size == 0

      dst_ptr = dst.to_unsafe.as(Pointer({{raw_type}}))
      src_ptr = src.to_unsafe.as(Pointer({{raw_type}}))
      return expand_traced(dst_ptr, dst.size, src_ptr, src.size, mask, backend) if CPU.trace?
      expand_passes(dst_ptr, dst.size, src_ptr, src.size, mask, backend) { }
    end

    # Returns `size` elements, defaulting to `mask.size * 8`. Pass `size` to
    # exclude padding bits from the output. For a positive size, checks the
    # source against the count before allocating and calls `SIMD.expand`
    # even for an all-zero mask.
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
      return Slice({{elem_type}}).new(0, {{elem_type}}.zero) if resolved_size == 0
      needed = CPU.trace? ? count_mask_bits_traced("SIMD.expand_copy/count_mask_bits", mask, resolved_size, backend) : count_mask_bits(mask, CPU.tier(backend)) { }
      raise ArgumentError.new("source too small for expanded output") if src.size < needed
      dst = Slice({{elem_type}}).new(resolved_size, {{elem_type}}.zero)
      expand(dst, src, mask, backend: backend)
      dst
    end
  {% end %}
end
