# `simd` Cookbook

Seven practical, copy-pasteable recipes covering both the ready-made operations (`require "simd"` and granular domain imports) and the compile-time macro kernel compiler (`require "simd/compiler"`). Every symbol and signature below is verified against `src/simd/`.

- [Recipe 1: Fast ASCII & Delimiter Scanning (`SIMD.find_any_of` + `SIMD::JSON`)](#recipe-1-fast-ascii--delimiter-scanning)
- [Recipe 2: UTF-8 Validation & Base64 Encoding/Decoding (`simd/utf8` + `simd/base64`)](#recipe-2-utf-8-validation--base64-encodingdecoding)
- [Recipe 3: Fused RGBA Image Channel Processing (`compile_family` + `load_lane` / `store_lanes`)](#recipe-3-fused-rgba-image-channel-processing)
- [Recipe 4: Vectorized Affine + Clamp + Opt-In FMA & Outlier Detection (`Float32`/`Float64`)](#recipe-4-vectorized-affine--clamp--opt-in-fma--outlier-detection)
- [Recipe 5: Stream Compaction & Expansion (`SIMD.compress` / `SIMD.expand`)](#recipe-5-stream-compaction--expansion)
- [Recipe 6: ML / Embedding Preprocessing (`SIMD::FP16`/`BF16`, `SIMD::Math`, Bit Distances)](#recipe-6-ml--embedding-preprocessing)
- [Recipe 7: Debugging, Tracing (`trace: :family`), and Differential Testing](#recipe-7-debugging-tracing-and-differential-testing)

---

## Recipe 1: Fast ASCII & Delimiter Scanning

Use `SIMD.find_any_of` to scan logs, headers, or delimited records for any byte in a needle set, and `SIMD::JSON.index_structural_copy` (or the zero-allocation `SIMD::JSON.index_structural`) to locate JSON structural tokens in a single pass.

> **Note on `String` overloads:** `SIMD.find_any_of` and `SIMD::JSON.index_structural_copy` operate on raw UTF-8 bytes (`String#to_slice`) and return 0-based **byte offsets**, not Unicode codepoint indices.

```crystal
require "simd"

# 1. Tokenize a query/header line with multi-needle delimiter search.
#    find_any_of dispatches to 1–4 needle kernels, a 5–8 needle nibble-LUT,
#    or a 9–255 needle LUT+bitmap automatically. A SIMD::ByteSet builds the
#    needle tables once instead of on every call.
line = "user=alice;role=admin&region=us-central\n"
delims = SIMD::ByteSet.new("=;&\n")
pos = 0
tokens = [] of String

while pos < line.bytesize
  slice = line.to_slice[pos..]
  hit = SIMD.find_any_of(slice, delims)
  if hit
    tokens << String.new(slice[0, hit]) if hit > 0
    pos += hit + 1
  else
    tokens << String.new(slice)
    break
  end
end
# tokens => ["user", "alice", "role", "admin", "region", "us-central"]

# 2. Index JSON structural characters ({ } [ ] : , opening " and primitive starts).
#    Validates UTF-8 upfront by default (validate_utf8: true) and raises
#    SIMD::JSON::Error on invalid UTF-8, unclosed strings, or unescaped control chars.
json = %({"id":42,"tags":["fast","simd"],"ok":true})
offsets = SIMD::JSON.index_structural_copy(json)

# Inspect each structural byte at its 0-based byte offset:
structural_chars = offsets.map { |i| json.to_slice[i].chr }
# offsets.size     => 17
# structural_chars => ['{', '"', ':', '4', ',', '"', ':', '[', '"', ',', '"', ']', ',', '"', ':', 't', '}']
```

For hot loops where you want zero heap allocations per document, reuse a caller-owned `Slice(UInt32)` buffer with `SIMD::JSON.index_structural(dst, payload)` (which returns the `Int32` count of offsets written).

---

## Recipe 2: UTF-8 Validation & Base64 Encoding/Decoding

When you only need UTF-8 validation and Base64 codecs, import `simd/utf8` and `simd/base64` directly to keep compile times minimal.

```crystal
require "simd/utf8"
require "simd/base64"

# 1. Strict RFC 3629 UTF-8 validation on raw bytes or Strings
valid_payload = "héllo, world 🚀".to_slice
bad_payload = Bytes[0xff_u8, 0xfe_u8, 0x41_u8]

SIMD::UTF8.valid?(valid_payload) # => true
SIMD::UTF8.valid?(bad_payload)   # => false

# 2. Convenience allocating wrappers (standard or URL-safe Base64)
encoded = SIMD::Base64.encode_to_string(valid_payload, urlsafe: true, padding: false)
decoded = SIMD::Base64.decode_to_bytes(encoded, urlsafe: true)
decoded == valid_payload # => true

# 3. Zero-allocation encode/decode into caller-owned buffers
enc_buf = Bytes.new(SIMD::Base64.encoded_size(valid_payload.size))
enc_len = SIMD::Base64.encode(enc_buf, valid_payload)

dec_buf = Bytes.new(SIMD::Base64.max_decoded_size(enc_len))
dec_len = SIMD::Base64.decode(dec_buf, enc_buf[0, enc_len])

# Invalid characters or non-canonical trailing bits raise SIMD::Base64::Error
begin
  SIMD::Base64.decode_to_bytes("not*valid*base64")
rescue ex : SIMD::Base64::Error
  # handle malformed input
end
```

---

## Recipe 3: Fused RGBA Image Channel Processing

Use `SIMD::KernelCompiler.compile_family` with `load_lane` and `store_lanes` to deinterleave 4-channel RGBA pixels, apply saturating arithmetic (`add_sat` / `sub_sat`) and clamping per channel, swap channels if needed (e.g. RGBA → BGRA), and re-interleave—all in one fused SIMD loop with zero intermediate buffers.

```crystal
require "simd/compiler"

module ImageKernels
  # Brighten RGB channels with saturating addition, clamp to [lo, hi],
  # preserve alpha untouched, and swizzle RGBA -> BGRA in one pass.
  SIMD::KernelCompiler.compile_family :brighten_rgba_to_bgra,
    params: {dst: Bytes, input: Bytes, boost: UInt8, lo: UInt8, hi: UInt8} do
    r = clamp(add_sat(load_lane(:input, 0, 4), :boost), :lo, :hi)
    g = clamp(add_sat(load_lane(:input, 1, 4), :boost), :lo, :hi)
    b = clamp(add_sat(load_lane(:input, 2, 4), :boost), :lo, :hi)
    a = load_lane(:input, 3, 4)
    store_lanes(:dst, b, g, r, a)
  end
end

# 2 RGBA pixels: (250, 100, 10, 255) and (5, 200, 240, 128)
rgba = Bytes[250, 100, 10, 255, 5, 200, 240, 128]
bgra = Bytes.new(rgba.size)

ImageKernels.brighten_rgba_to_bgra(bgra, rgba, 20_u8, 16_u8, 245_u8)
# Pixel 0 (BGRA): [30, 120, 245, 255]
# Pixel 1 (BGRA): [245, 220, 25, 128]
```

**Why this works cleanly:**
- `element_type` is automatically inferred as `UInt8` because `Bytes` and `UInt8` share the same element type.
- `load_lane(:input, lane, 4)` and `store_lanes(:dst, p0, p1, p2, p3)` automatically validate that `input.size` and `dst.size` are multiples of 4 with matching pixel counts.
- `add_sat` saturates at `255_u8` instead of wrapping, and `clamp(..., :lo, :hi)` accepts runtime scalar parameters.

---

## Recipe 4: Vectorized Affine + Clamp + Opt-In FMA & Outlier Detection

On `Float32` and `Float64` graphs, `fuse_fma: true` contracts `x * :scale + :bias` into a single fused multiply-add (`mul_add_float` → FMA3 on x86-64, `fmla` on AArch64, with matching fused scalar tail). Float graphs also support early-exit predicates (`any_match`, `first_match`, `all_match`) that stop scanning as soon as the outcome is decided.

```crystal
require "simd/compiler"

module SignalKernels
  # Fused affine transform + [0, 1] clamp with opt-in FMA contraction
  # and AVX-512 opmask tails.
  SIMD::KernelCompiler.compile_family :normalize_clamp_f32,
    params: {dst: Slice(Float32), input: Slice(Float32), scale: Float32, bias: Float32},
    fuse_fma: true,
    masked_tail: true do
    x = load(:input)
    store(:dst, clamp(x * :scale + :bias, 0.0_f32, 1.0_f32))
  end

  # Early-exit outlier check on Float64 telemetry: stops on the first lane where |x| > limit.
  SIMD::KernelCompiler.compile_family :has_outlier_f64,
    params: {input: Slice(Float64), limit: Float64} do
    x = load(:input)
    any_match(abs_float(x) > :limit)
  end

  # Locate the exact 0-based index of the first outlier (returns Int32?).
  SIMD::KernelCompiler.compile_family :first_outlier_f64,
    params: {input: Slice(Float64), limit: Float64} do
    x = load(:input)
    first_match(abs_float(x) > :limit)
  end
end

samples = Slice[-1.0_f32, 0.0_f32, 0.5_f32, 2.0_f32]
normalized = Slice(Float32).new(samples.size)
SignalKernels.normalize_clamp_f32(normalized, samples, 0.5_f32, 0.25_f32)
# normalized => Slice[0.0_f32, 0.25_f32, 0.5_f32, 1.0_f32]

telemetry = Slice[0.2, -1.4, 9.8, -0.5]
SignalKernels.has_outlier_f64(telemetry, 5.0)   # => true
SignalKernels.first_outlier_f64(telemetry, 5.0) # => 2
```

> **IEEE rounding note:** `fuse_fma` defaults to `false` so `a * b + c` keeps strict two-rounding IEEE-754 semantics unless you explicitly opt in.

---

## Recipe 5: Stream Compaction & Expansion

`SIMD.compress` packs active lanes (where a bit in a packed `Bytes` mask is `1`) into a contiguous output slice; `SIMD.expand` performs the inverse scatter (writing `0` into masked-off lanes). Both support all 10 numeric types (`UInt8`–`Int64`, `Float32`, `Float64`) and pair naturally with `SIMD.range_mask_packed`.

```crystal
require "simd"

# Packed mask convention: lane i maps to bit (i & 7) of mask[i >> 3].
scores = Slice[10_i32, 42_i32, 7_i32, 99_i32, 15_i32, 88_i32, 3_i32, 64_i32]

# Keep lanes 1, 3, 5, 7 -> binary 1010_1010 = 0xAA
mask = Bytes[0b1010_1010_u8]

# 1. Zero-allocation compaction into a caller-owned destination
compact_buf = Slice(Int32).new(scores.size)
kept = SIMD.compress(compact_buf, scores, mask)
active = compact_buf[0, kept]
# active => Slice[42, 99, 88, 64]

# 2. Allocating convenience wrapper
active_copy = SIMD.compress_copy(scores, mask)
# active_copy == active

# 3. Expand back to full width (masked-off lanes are zeroed)
expanded = Slice(Int32).new(scores.size)
consumed = SIMD.expand(expanded, active, mask)
# consumed => 4
# expanded => Slice[0, 42, 0, 99, 0, 88, 0, 64]

# 4. End-to-end byte filter: build packed mask with range_mask_packed, then compress
raw = "a1b2c3d4".to_slice
digit_mask = Bytes.new((raw.size + 7) // 8)
SIMD.range_mask_packed(digit_mask, raw, '0'.ord.to_u8, '9'.ord.to_u8)
digits = SIMD.compress_copy(raw, digit_mask)
String.new(digits) # => "1234"
```

---

## Recipe 6: ML / Embedding Preprocessing

Quantize `Float32` embeddings to `SIMD::FP16` or `SIMD::BF16` for compact storage, compute fused `Float32`-accumulated dot products and L2 distances directly on half-precision slices, apply `SIMD::Math` activations (`sigmoid_f32` / `exp_f32`), and score binary/hash embeddings with `SIMD.hamming_bits` and `SIMD.jaccard_bits`.

```crystal
require "simd/half_float"
require "simd/math"
require "simd/distances"

# 1. Quantize Float32 embeddings to BF16 and FP16 (stored as Slice(UInt16))
query_f32 = Slice[0.5_f32, -1.25_f32, 2.0_f32, 0.75_f32]
doc_f32   = Slice[1.0_f32, -0.5_f32, 1.5_f32, 0.25_f32]

query_bf16 = Slice(UInt16).new(query_f32.size)
doc_bf16   = Slice(UInt16).new(doc_f32.size)
SIMD::BF16.from_f32(query_bf16, query_f32)
SIMD::BF16.from_f32(doc_bf16, doc_f32)

query_fp16 = Slice(UInt16).new(query_f32.size)
doc_fp16   = Slice(UInt16).new(doc_f32.size)
SIMD::FP16.from_f32(query_fp16, query_f32)
SIMD::FP16.from_f32(doc_fp16, doc_f32)

# Fused Float32-accumulated similarity & distance directly on half-precision slices
dot_bf16 = SIMD::BF16.dot_f32(query_bf16, doc_bf16)
l2_fp16  = SIMD::FP16.l2_squared_f32(query_fp16, doc_fp16)

# 2. Vectorized Float32 activations (in-place dst == src is supported)
logits = Slice[-2.0_f32, 0.0_f32, 1.0_f32, 3.0_f32]
probs  = Slice(Float32).new(logits.size)
exps   = Slice(Float32).new(logits.size)
SIMD::Math.sigmoid_f32(probs, logits)
SIMD::Math.exp_f32(exps, logits)

# 3. Binary / quantized hash embeddings: bit Hamming distance & Jaccard similarity
hash_a = Slice[0xF0F0_00FF_1234_5678_u64, 0xAAAA_5555_0000_FFFF_u64]
hash_b = Slice[0xF0F0_00FF_1234_5670_u64, 0xAAAA_5555_0000_00FF_u64]

bit_dist = SIMD.hamming_bits(hash_a, hash_b) # => UInt64 differing bit count
jaccard  = SIMD.jaccard_bits(hash_a, hash_b) # => Float64 in [0.0, 1.0]
```

---

## Recipe 7: Debugging, Tracing, and Differential Testing

When authoring a custom `compile_family` kernel (`private_kernels: true` by default; pass `private_kernels: false` to export per-tier helpers publicly), use `trace: :family` to inspect tier selection and codegen at compile time, loop over `SIMD.supported_backends` in your specs to verify bit-exact parity against `SIMD::Backend::Scalar` (it lists every tier the host accepts, `SSE41`, `AVX512` and `SVE` included, and each runs its own tier's kernels), and run your binary under `SIMD_DISABLE_FEATURES` to see, on a single machine, what `Auto` runs on a smaller CPU or what a tier runs without one of its extensions (`AVX2` without AVX-VNNI, say).

```crystal
require "simd/core"
require "simd/compiler"

module DebugKernels
  # Pass trace: :family (or trace: true for full IR/register dumps) during development
  # to print which ISA tiers were emitted and how the family dispatches.
  SIMD::KernelCompiler.compile_family :scale_bias_u16,
    params: {dst: Slice(UInt16), input: Slice(UInt16), scale: UInt16, bias: UInt16},
    trace: :family do
    x = load(:input)
    store(:dst, (x &* :scale) &+ :bias)
  end
end

# Differential test across every backend supported on the host CPU
[0, 1, 7, 15, 16, 31, 32, 65, 131].each do |n|
  input = Slice(UInt16).new(n) { |i| (i * 37 &+ 13).to_u16 }
  expected = Slice(UInt16).new(n)
  DebugKernels.scale_bias_u16(expected, input, 3_u16, 7_u16, backend: SIMD::Backend::Scalar)

  SIMD.supported_backends.each do |bk|
    actual = Slice(UInt16).new(n)
    DebugKernels.scale_bias_u16(actual, input, 3_u16, 7_u16, backend: bk)
    raise "mismatch on #{bk} for n=#{n}" unless actual == expected
  end
end
```

Exercise lower ISA tiers and fallback paths from the shell without changing code:

```sh
# Force AVX2-only (disables AVX-512 and all its sub-extensions)
SIMD_DISABLE_FEATURES=avx512 crystal spec

# Force plain SSE2 (disables AVX2, FMA3, SSSE3, SSE4.1)
SIMD_DISABLE_FEATURES=avx2,ssse3 crystal spec

# Force pure Scalar on any architecture
SIMD_DISABLE_FEATURES=all crystal spec
```

See the full 55-token `SIMD_DISABLE_FEATURES` table in [README.md](../README.md#cpu-feature-dispatch--simd_disable_features) and the complete compiler op reference in [docs/OPS.md](OPS.md).
