# Strict RFC 4648 Base64 encode and decode with SIMD kernels (`SIMD::Base64`).
#
# Supports Standard (`+`/`/`) and URL-safe (`-`/`_`) alphabets, padded and
# unpadded forms, strict canonical trailing-bit validation, tight-fit output
# buffers, and dispatch across AVX-512VBMI, AVX2, SSSE3, NEON and Scalar.
#
# Empty inputs and preflight failures skip dispatch, including in the allocating
# wrappers. Otherwise encode and decode each select once, regardless of length.
# `Auto` takes the best supported kernel and an explicit backend caps the tier
# (docs/PLAN.md D4). SSSE3 is tier `SSE41`, so explicit `SSE2` runs Scalar.
#
# `SIMD_TRACE_DISPATCH=1` reports `Base64.encode`, `Base64.encode_urlsafe`,
# `Base64.decode` or `Base64.decode_urlsafe`. Both `n` (input length) and
# `done` (whole blocks consumed before the scalar tail) count source bytes.
# `done` can be zero even when a vector kernel was selected.

require "./core"

{% if flag?(:x86_64) %}
  require "./backends/x86/Base64"
  require "./backends/x86/SSE2/Base64"
  require "./backends/x86/AVX2/Base64"
  require "./backends/x86/AVX-512/Base64"
{% elsif flag?(:aarch64) %}
  require "./backends/ARM/NEON/Base64"
{% end %}

module SIMD::Base64
  class Error < ArgumentError; end

  private STD_ENCODE_TABLE = StaticArray[
    'A'.ord.to_u8, 'B'.ord.to_u8, 'C'.ord.to_u8, 'D'.ord.to_u8, 'E'.ord.to_u8, 'F'.ord.to_u8, 'G'.ord.to_u8, 'H'.ord.to_u8,
    'I'.ord.to_u8, 'J'.ord.to_u8, 'K'.ord.to_u8, 'L'.ord.to_u8, 'M'.ord.to_u8, 'N'.ord.to_u8, 'O'.ord.to_u8, 'P'.ord.to_u8,
    'Q'.ord.to_u8, 'R'.ord.to_u8, 'S'.ord.to_u8, 'T'.ord.to_u8, 'U'.ord.to_u8, 'V'.ord.to_u8, 'W'.ord.to_u8, 'X'.ord.to_u8,
    'Y'.ord.to_u8, 'Z'.ord.to_u8, 'a'.ord.to_u8, 'b'.ord.to_u8, 'c'.ord.to_u8, 'd'.ord.to_u8, 'e'.ord.to_u8, 'f'.ord.to_u8,
    'g'.ord.to_u8, 'h'.ord.to_u8, 'i'.ord.to_u8, 'j'.ord.to_u8, 'k'.ord.to_u8, 'l'.ord.to_u8, 'm'.ord.to_u8, 'n'.ord.to_u8,
    'o'.ord.to_u8, 'p'.ord.to_u8, 'q'.ord.to_u8, 'r'.ord.to_u8, 's'.ord.to_u8, 't'.ord.to_u8, 'u'.ord.to_u8, 'v'.ord.to_u8,
    'w'.ord.to_u8, 'x'.ord.to_u8, 'y'.ord.to_u8, 'z'.ord.to_u8, '0'.ord.to_u8, '1'.ord.to_u8, '2'.ord.to_u8, '3'.ord.to_u8,
    '4'.ord.to_u8, '5'.ord.to_u8, '6'.ord.to_u8, '7'.ord.to_u8, '8'.ord.to_u8, '9'.ord.to_u8, '+'.ord.to_u8, '/'.ord.to_u8,
  ]

  private URL_ENCODE_TABLE = StaticArray[
    'A'.ord.to_u8, 'B'.ord.to_u8, 'C'.ord.to_u8, 'D'.ord.to_u8, 'E'.ord.to_u8, 'F'.ord.to_u8, 'G'.ord.to_u8, 'H'.ord.to_u8,
    'I'.ord.to_u8, 'J'.ord.to_u8, 'K'.ord.to_u8, 'L'.ord.to_u8, 'M'.ord.to_u8, 'N'.ord.to_u8, 'O'.ord.to_u8, 'P'.ord.to_u8,
    'Q'.ord.to_u8, 'R'.ord.to_u8, 'S'.ord.to_u8, 'T'.ord.to_u8, 'U'.ord.to_u8, 'V'.ord.to_u8, 'W'.ord.to_u8, 'X'.ord.to_u8,
    'Y'.ord.to_u8, 'Z'.ord.to_u8, 'a'.ord.to_u8, 'b'.ord.to_u8, 'c'.ord.to_u8, 'd'.ord.to_u8, 'e'.ord.to_u8, 'f'.ord.to_u8,
    'g'.ord.to_u8, 'h'.ord.to_u8, 'i'.ord.to_u8, 'j'.ord.to_u8, 'k'.ord.to_u8, 'l'.ord.to_u8, 'm'.ord.to_u8, 'n'.ord.to_u8,
    'o'.ord.to_u8, 'p'.ord.to_u8, 'q'.ord.to_u8, 'r'.ord.to_u8, 's'.ord.to_u8, 't'.ord.to_u8, 'u'.ord.to_u8, 'v'.ord.to_u8,
    'w'.ord.to_u8, 'x'.ord.to_u8, 'y'.ord.to_u8, 'z'.ord.to_u8, '0'.ord.to_u8, '1'.ord.to_u8, '2'.ord.to_u8, '3'.ord.to_u8,
    '4'.ord.to_u8, '5'.ord.to_u8, '6'.ord.to_u8, '7'.ord.to_u8, '8'.ord.to_u8, '9'.ord.to_u8, '-'.ord.to_u8, '_'.ord.to_u8,
  ]

  private macro build_scalar_dec_table(urlsafe)
    StaticArray[
      {% for c in 0...256 %}
        {% if c >= 65 && c <= 90 %}
          {{c - 65}}_u8,
        {% elsif c >= 97 && c <= 122 %}
          {{c - 97 + 26}}_u8,
        {% elsif c >= 48 && c <= 57 %}
          {{c - 48 + 52}}_u8,
        {% elsif !urlsafe && c == 43 %}
          62_u8,
        {% elsif !urlsafe && c == 47 %}
          63_u8,
        {% elsif urlsafe && c == 45 %}
          62_u8,
        {% elsif urlsafe && c == 95 %}
          63_u8,
        {% else %}
          0x80_u8,
        {% end %}
      {% end %}
    ]
  end

  private STD_DECODE_TABLE = build_scalar_dec_table(false)
  private URL_DECODE_TABLE = build_scalar_dec_table(true)

  # Exact encoded byte length:
  # - Rejects src_len < 0 with ArgumentError.
  # - Computes in Int64 and raises OverflowError if result > Int32::MAX.
  def self.encoded_size(src_len : Int32, *, padding : Bool = true) : Int32
    raise ArgumentError.new("source length must be non-negative (got #{src_len})") if src_len < 0
    len64 = src_len.to_i64
    res = if padding
            ((len64 + 2_i64) // 3_i64) * 4_i64
          else
            rem = src_len % 3
            tail = rem == 0 ? 0_i64 : (rem == 1 ? 2_i64 : 3_i64)
            (len64 // 3_i64) * 4_i64 + tail
          end
    raise OverflowError.new("encoded size overflows Int32") if res > Int32::MAX.to_i64
    res.to_i32
  end

  # Upper bound on decoded bytes, allowing three bytes per group of up to
  # four input bytes. At `Int32::MAX` the bound is `1_610_612_736` bytes.
  # Raises `ArgumentError` for a negative `src_len`.
  def self.max_decoded_size(src_len : Int32) : Int32
    raise ArgumentError.new("source length must be non-negative (got #{src_len})") if src_len < 0
    res = ((src_len.to_i64 + 3_i64) // 4_i64) * 3_i64
    raise OverflowError.new("decoded size overflows Int32") if res > Int32::MAX.to_i64
    res.to_i32
  end

  def self.encode(dst : Bytes, src : Bytes, *, padding : Bool = true, backend : Backend = Backend::Auto) : Int32
    encode_impl(dst, src, urlsafe: false, padding: padding, backend: backend)
  end

  def self.encode_urlsafe(dst : Bytes, src : Bytes, *, padding : Bool = true, backend : Backend = Backend::Auto) : Int32
    encode_impl(dst, src, urlsafe: true, padding: padding, backend: backend)
  end

  # Strict RFC 4648 decode. Checks the buffers and rejects `src.size % 4 == 1`
  # before any write. Invalid input raises `SIMD::Base64::Error`.
  # Invalid characters (including whitespace and misplaced `=`) or nonzero
  # trailing pad bits can be detected after writes, leaving `dst` unspecified.
  def self.decode(dst : Bytes, src : Bytes, *, backend : Backend = Backend::Auto) : Int32
    decode_impl(dst, src, urlsafe: false, backend: backend)
  end

  # Strict RFC 4648 URL-safe (`-`/`_`) decode. Shares `decode`'s error contract,
  # including unspecified `dst` contents on late validation errors.
  def self.decode_urlsafe(dst : Bytes, src : Bytes, *, backend : Backend = Backend::Auto) : Int32
    decode_impl(dst, src, urlsafe: true, backend: backend)
  end

  # Allocating convenience wrappers:
  def self.encode_to_string(src : Bytes, *, urlsafe : Bool = false, padding : Bool = true, backend : Backend = Backend::Auto) : String
    CPU.validate!(backend)
    raise ArgumentError.new("slice length must be non-negative") if src.size < 0
    out_len = encoded_size(src.size, padding: padding)
    return "" if out_len == 0
    String.new(out_len) do |buf|
      slice = Bytes.new(buf, out_len)
      written = encode_impl(slice, src, urlsafe: urlsafe, padding: padding, backend: backend)
      {written, written}
    end
  end

  def self.decode_to_bytes(src : Bytes | String, *, urlsafe : Bool = false, backend : Backend = Backend::Auto) : Bytes
    bytes = src.is_a?(String) ? src.to_slice : src
    CPU.validate!(backend)
    raise ArgumentError.new("slice length must be non-negative") if bytes.size < 0
    return Bytes.empty if bytes.empty?
    _, _, out_len = parse_decode_layout(bytes)
    dst = Bytes.new(out_len)
    written = decode_impl(dst, bytes, urlsafe: urlsafe, backend: backend)
    dst[0, written]
  end

  private def self.encode_impl(dst : Bytes, src : Bytes, *, urlsafe : Bool, padding : Bool, backend : Backend) : Int32
    CPU.validate!(backend)
    SIMD::Validation.validate_writable!(dst)
    raise ArgumentError.new("destination must not overlap source") if SIMD::Validation.regions_overlap?(dst, src)
    req = encoded_size(src.size, padding: padding)
    raise ArgumentError.new("destination buffer too small (need #{req}, got #{dst.size})") if dst.size < req
    return 0 if src.empty?

    dst_ptr = dst.to_unsafe
    src_ptr = src.to_unsafe
    src_len = src.size
    s_idx, d_idx = CPU.trace? ? encode_traced(dst_ptr, src_ptr, src_len, urlsafe, backend) : encode_by_tier(dst_ptr, src_ptr, src_len, urlsafe, backend) { }
    encode_scalar_tail(dst_ptr, src_ptr, src_len, s_idx, d_idx, urlsafe: urlsafe, padding: padding)
  end

  # `encode_by_tier` while a dispatch sink is installed: reports the kernel
  # and the source bytes it consumed (docs/PLAN.md D8). Out of line, so the
  # untraced path stays as it was.
  @[NoInline]
  private def self.encode_traced(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, urlsafe : Bool, backend : Backend) : Tuple(Int32, Int32)
    ran = "scalar"
    result = encode_by_tier(dst, src, src_len, urlsafe, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch(urlsafe ? "Base64.encode_urlsafe" : "Base64.encode", src_len, backend, ran, result[0])
    result
  end

  # Yields the vector kernel's suffix before running it. Returns source bytes
  # consumed and bytes written in whole blocks. Scalar returns `{0, 0}` without
  # yielding. The scalar tail encodes the rest.
  private def self.encode_by_tier(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, urlsafe : Bool, backend : Backend, &) : Tuple(Int32, Int32)
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_vbmi?
        yield "avx512vbmi"
        X86::Base64.encode_avx512vbmi(dst, src, src_len, urlsafe)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        yield "avx2"
        X86::Base64.encode_avx2(dst, src, src_len, urlsafe)
      elsif t >= 2 && CPU.ssse3?
        yield "ssse3"
        X86::Base64.encode_ssse3(dst, src, src_len, urlsafe)
      else
        {0, 0}
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        yield "neon"
        ARM::NEON::Base64.encode(dst, src, src_len, urlsafe)
      else
        {0, 0}
      end
    {% else %}
      {0, 0}
    {% end %}
  end

  private def self.encode_scalar_tail(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, s_idx : Int32, d_idx : Int32, *, urlsafe : Bool, padding : Bool) : Int32
    tbl = urlsafe ? URL_ENCODE_TABLE.to_unsafe : STD_ENCODE_TABLE.to_unsafe
    s = s_idx
    d = d_idx
    while s + 3 <= src_len
      b0 = src[s].to_u32
      b1 = src[s + 1].to_u32
      b2 = src[s + 2].to_u32
      dst[d] = tbl[b0 >> 2]
      dst[d + 1] = tbl[((b0 & 0x03_u32) << 4) | (b1 >> 4)]
      dst[d + 2] = tbl[((b1 & 0x0F_u32) << 2) | (b2 >> 6)]
      dst[d + 3] = tbl[b2 & 0x3F_u32]
      s += 3
      d += 4
    end

    rem = src_len - s
    if rem == 1
      b0 = src[s].to_u32
      dst[d] = tbl[b0 >> 2]
      dst[d + 1] = tbl[(b0 & 0x03_u32) << 4]
      d += 2
      if padding
        dst[d] = '='.ord.to_u8
        dst[d + 1] = '='.ord.to_u8
        d += 2
      end
    elsif rem == 2
      b0 = src[s].to_u32
      b1 = src[s + 1].to_u32
      dst[d] = tbl[b0 >> 2]
      dst[d + 1] = tbl[((b0 & 0x03_u32) << 4) | (b1 >> 4)]
      dst[d + 2] = tbl[(b1 & 0x0F_u32) << 2]
      d += 3
      if padding
        dst[d] = '='.ord.to_u8
        d += 1
      end
    end
    d
  end

  # Pre-parses input length and trailing '=' padding to compute:
  # {full_body_len, tail_chars, exact_out_len}.
  private def self.parse_decode_layout(src : Bytes) : Tuple(Int32, Int32, Int32)
    n = src.size
    raise ArgumentError.new("slice length must be non-negative") if n < 0
    rem = n & 3
    raise Error.new("invalid base64 length: #{n} (mod 4 == 1)") if rem == 1

    data_len = n
    if rem == 0
      p = src.to_unsafe
      if p[n - 1] == '='.ord.to_u8
        if p[n - 2] == '='.ord.to_u8
          data_len = n - 2
        else
          data_len = n - 1
        end
      end
    end

    full_quads = data_len // 4
    tail_chars = data_len & 3
    out_len = full_quads * 3 + (tail_chars == 0 ? 0 : tail_chars - 1)
    {full_quads * 4, tail_chars, out_len}
  end

  private def self.decode_impl(dst : Bytes, src : Bytes, *, urlsafe : Bool, backend : Backend) : Int32
    CPU.validate!(backend)
    SIMD::Validation.validate_writable!(dst)
    raise ArgumentError.new("destination must not overlap source") if SIMD::Validation.regions_overlap?(dst, src)
    return 0 if src.empty?

    full_body_len, tail_chars, out_len = parse_decode_layout(src)
    raise ArgumentError.new("destination buffer too small (need #{out_len}, got #{dst.size})") if dst.size < out_len

    dst_ptr = dst.to_unsafe
    src_ptr = src.to_unsafe
    s_idx, d_idx, ok = CPU.trace? ? decode_traced(dst_ptr, src_ptr, src.size, full_body_len, urlsafe, backend) : decode_by_tier(dst_ptr, src_ptr, full_body_len, urlsafe, backend) { }
    raise Error.new("invalid base64 character") unless ok

    decode_scalar_tail(dst_ptr, src_ptr, full_body_len, tail_chars, s_idx, d_idx, urlsafe: urlsafe)
  end

  # `decode_by_tier` while a dispatch sink is installed: reports the kernel
  # and the source bytes it consumed (docs/PLAN.md D8), before an invalid
  # character raises. Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.decode_traced(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, full_body_len : Int32, urlsafe : Bool, backend : Backend) : Tuple(Int32, Int32, Bool)
    ran = "scalar"
    result = decode_by_tier(dst, src, full_body_len, urlsafe, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch(urlsafe ? "Base64.decode_urlsafe" : "Base64.decode", src_len, backend, ran, result[0])
    result
  end

  # Yields the vector kernel's suffix even when `full_body_len` is zero.
  # Returns source bytes consumed, bytes written and whether the blocks
  # were valid. Scalar returns `{0, 0, true}` without yielding. On success
  # the scalar tail decodes the rest.
  private def self.decode_by_tier(dst : Pointer(UInt8), src : Pointer(UInt8), full_body_len : Int32, urlsafe : Bool, backend : Backend, &) : Tuple(Int32, Int32, Bool)
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_vbmi?
        yield "avx512vbmi"
        X86::Base64.decode_avx512vbmi(dst, src, full_body_len, urlsafe)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        yield "avx2"
        X86::Base64.decode_avx2(dst, src, full_body_len, urlsafe)
      elsif t >= 2 && CPU.ssse3?
        yield "ssse3"
        X86::Base64.decode_ssse3(dst, src, full_body_len, urlsafe)
      else
        {0, 0, true}
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        yield "neon"
        ARM::NEON::Base64.decode(dst, src, full_body_len, urlsafe)
      else
        {0, 0, true}
      end
    {% else %}
      {0, 0, true}
    {% end %}
  end

  private def self.decode_scalar_tail(dst : Pointer(UInt8), src : Pointer(UInt8), full_body_len : Int32, tail_chars : Int32, s_idx : Int32, d_idx : Int32, *, urlsafe : Bool) : Int32
    tbl = urlsafe ? URL_DECODE_TABLE.to_unsafe : STD_DECODE_TABLE.to_unsafe
    s = s_idx
    d = d_idx
    while s < full_body_len
      v0 = tbl[src[s]]
      v1 = tbl[src[s + 1]]
      v2 = tbl[src[s + 2]]
      v3 = tbl[src[s + 3]]
      if ((v0 | v1 | v2 | v3) & 0x80_u8) != 0_u8
        raise Error.new("invalid base64 character")
      end
      dst[d] = ((v0 << 2) | (v1 >> 4)).to_u8
      dst[d + 1] = (((v1 & 0x0F_u8) << 4) | (v2 >> 2)).to_u8
      dst[d + 2] = (((v2 & 0x03_u8) << 6) | v3).to_u8
      s += 4
      d += 3
    end

    if tail_chars == 2
      v0 = tbl[src[s]]
      v1 = tbl[src[s + 1]]
      if ((v0 | v1) & 0x80_u8) != 0_u8
        raise Error.new("invalid base64 character")
      end
      if (v1 & 0x0F_u8) != 0_u8
        raise Error.new("non-canonical trailing base64 padding bits")
      end
      dst[d] = ((v0 << 2) | (v1 >> 4)).to_u8
      d += 1
    elsif tail_chars == 3
      v0 = tbl[src[s]]
      v1 = tbl[src[s + 1]]
      v2 = tbl[src[s + 2]]
      if ((v0 | v1 | v2) & 0x80_u8) != 0_u8
        raise Error.new("invalid base64 character")
      end
      if (v2 & 0x03_u8) != 0_u8
        raise Error.new("non-canonical trailing base64 padding bits")
      end
      dst[d] = ((v0 << 2) | (v1 >> 4)).to_u8
      dst[d + 1] = (((v1 & 0x0F_u8) << 4) | (v2 >> 2)).to_u8
      d += 2
    end

    d
  end
end
