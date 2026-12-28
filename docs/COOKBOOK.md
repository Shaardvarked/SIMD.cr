# `SIMD` Cookbook

Eight practical, copy-pasteable recipes covering both the ready-made operations (`require "SIMD"` and granular domain imports) and the compile-time macro kernel compiler (`require "SIMD/compiler"`). Recipes 3, 4, 7 and 8 use compiler macros available on x86-64 and AArch64 targets.

In a kernel, the first input slice must be named `input`, further input slices `src_<name>`, and outputs `dst` or `dst_<name>`. Every other parameter is a scalar, used in the block as `:name`.

- [Recipe 1: Fast ASCII & Delimiter Scanning (`SIMD.find_any_of` + `SIMD::JSON`)](#recipe-1-fast-ascii--delimiter-scanning)
- [Recipe 2: UTF-8 Validation & Base64 Encoding/Decoding (`SIMD/UTF-8` + `SIMD/Base64`)](#recipe-2-utf-8-validation--base64-encodingdecoding)
- [Recipe 3: Fused RGBA Image Channel Processing (`compile_family` + `load_lane` / `store_lanes`)](#recipe-3-fused-rgba-image-channel-processing)
- [Recipe 4: Vectorized Affine + Clamp + Opt-In FMA & Outlier Detection (`Float32`/`Float64`)](#recipe-4-vectorized-affine--clamp--opt-in-fma--outlier-detection)
- [Recipe 5: Stream Compaction & Expansion (`SIMD.compress` / `SIMD.expand`)](#recipe-5-stream-compaction--expansion)
- [Recipe 6: ML / Embedding Preprocessing (`SIMD::FP16`/`BF16`, `SIMD::Mathematics`, Bit Distances)](#recipe-6-ml--embedding-preprocessing)
- [Recipe 7: Debugging, Tracing (`trace: :family`), and Differential Testing](#recipe-7-debugging-tracing-and-differential-testing)
- [Recipe 8: Filter Numbers and Split Pixels by a Condition (`store_trunc` + `pack_mask` + `compress`)](#recipe-8-filter-numbers-and-split-pixels-by-a-condition)

---

## Recipe 1: Fast ASCII & Delimiter Scanning

Use `SIMD.find_any_of` to scan logs, headers, or delimited records for any byte in a needle set. `SIMD::JSON.index_structural_copy` and its caller-buffer counterpart `SIMD::JSON.index_structural` validate UTF-8 by default, then scan once for structural tokens.

> **Note on `String` overloads:** `SIMD.find_any_of` and `SIMD::JSON.index_structural_copy` operate on raw UTF-8 bytes (`String#to_slice`) and return 0-based **byte offsets**, not Unicode codepoint indices.

```crystal
require "SIMD"

# 1. Tokenize a query/header line with multi-needle delimiter search.
#    A prepared SIMD::Byte::Set builds the tables once and selects a search
#    by distinct byte count. Raw needle lists of 1–4 bytes use their original
#    length even when a byte repeats.
#    Nibble tables give exact matches for 5–8 distinct bytes and use bitmap
#    verification for 9–255. Eligible SVE2 searches can use MATCH up to 16.
line = "user=alice;role=admin&region=us-central\n"
delims = SIMD::Byte::Set.new("=;&\n")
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

For hot loops where you want zero heap allocations per document, reuse a caller-owned `Slice(UInt32)` buffer with `SIMD::JSON.index_structural(dst, payload)` (which returns the `Int32` count of offsets written). Discard the buffer contents if indexing raises, since the scan may already have written offsets.

---

## Recipe 2: UTF-8 Validation & Base64 Encoding/Decoding

When you only need UTF-8 validation and Base64 codecs, import `SIMD/UTF-8` and `SIMD/Base64` directly to keep compile times minimal.

```crystal
require "SIMD/UTF-8"
require "SIMD/Base64"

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

# Invalid characters or non-canonical trailing bits raise SIMD::Base64::Error.
# A failed decode into a caller-owned buffer can leave partial output.
begin
  SIMD::Base64.decode_to_bytes("not*valid*base64")
rescue ex : SIMD::Base64::Error
  # handle malformed input
end
```

---

## Recipe 3: Fused RGBA Image Channel Processing

Use `SIMD::Kernel::Compiler.compile_family` with `load_lane` and `store_lanes` to deinterleave 4-channel RGBA pixels, apply saturating arithmetic (`add_sat` / `sub_sat`) and clamping per channel, swap channels if needed (e.g. RGBA → BGRA), and re-interleave—all in one pass with no intermediate buffers. The two-pixel example below runs the scalar projection under `Auto`.

```crystal
require "SIMD/compiler"

module Example::Image::Kernels
  # Brighten RGB channels with saturating addition, clamp to [lo, hi],
  # preserve alpha untouched, and swizzle RGBA -> BGRA in one pass.
  SIMD::Kernel::Compiler.compile_family :brighten_rgba_to_bgra,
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

Example::Image::Kernels.brighten_rgba_to_bgra(bgra, rgba, 20_u8, 16_u8, 245_u8)
# Pixel 0 (BGRA): [30, 120, 245, 255]
# Pixel 1 (BGRA): [245, 220, 25, 128]
```

**Why this works cleanly:**
- The family infers `UInt8` from the `Bytes` slices and `UInt8` scalars.
- The family dispatcher checks that `input.size` and `dst.size` are multiples of 4 with matching pixel counts.
- `add_sat` saturates at `255_u8` instead of wrapping, and `clamp(..., :lo, :hi)` accepts runtime scalar parameters.

---

## Recipe 4: Vectorized Affine + Clamp + Opt-In FMA & Outlier Detection

On `Float32` and `Float64` graphs, `fuse_fma: true` contracts `x * :scale + :bias` into `mul_add_float`. The vector kernels use FMA3 on eligible x86-64 CPUs and `fmla` on AArch64. Scalar code uses `::Math.fma` for the same single rounding. Float graphs stop at the first match with `any_match`, `first_match` and `all_match`, as integer graphs without a store do.

```crystal
require "SIMD/compiler"

module Example::Signal::Kernels
  # Fuse the affine transform and clamp to [0, 1].
  SIMD::Kernel::Compiler.compile_family :normalize_clamp_f32,
    params: {dst: Slice(Float32), input: Slice(Float32), scale: Float32, bias: Float32},
    fuse_fma: true do
    x = load(:input)
    store(:dst, clamp(x * :scale + :bias, 0.0_f32, 1.0_f32))
  end

  # Early-exit outlier check on Float64 telemetry: stops on the first lane where |x| > limit.
  SIMD::Kernel::Compiler.compile_family :has_outlier_f64,
    params: {input: Slice(Float64), limit: Float64} do
    x = load(:input)
    any_match(abs_float(x) > :limit)
  end

  # Locate the exact 0-based index of the first outlier (returns Int32?).
  SIMD::Kernel::Compiler.compile_family :first_outlier_f64,
    params: {input: Slice(Float64), limit: Float64} do
    x = load(:input)
    first_match(abs_float(x) > :limit)
  end
end

samples = Slice[-1.0_f32, 0.0_f32, 0.5_f32, 2.0_f32]
normalized = Slice(Float32).new(samples.size)
Example::Signal::Kernels.normalize_clamp_f32(normalized, samples, 0.5_f32, 0.25_f32)
# normalized => Slice[0.0_f32, 0.25_f32, 0.5_f32, 1.0_f32]

telemetry = Slice[0.2, -1.4, 9.8, -0.5]
Example::Signal::Kernels.has_outlier_f64(telemetry, 5.0)   # => true
Example::Signal::Kernels.first_outlier_f64(telemetry, 5.0) # => 2
```

> **IEEE rounding note:** `fuse_fma` defaults to `false` so `a * b + c` keeps strict two-rounding IEEE-754 semantics unless you explicitly opt in.

---

## Recipe 5: Stream Compaction & Expansion

`SIMD.compress` packs active lanes (where a bit in a packed `Bytes` mask is `1`) into a contiguous output slice; `SIMD.expand` performs the inverse scatter (writing `0` into masked-off lanes). Both support all 10 numeric types (`UInt8`–`Int64`, `Float32`, `Float64`) and pair naturally with `SIMD.range_mask_packed`.

```crystal
require "SIMD"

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

To leave the other elements where they are, use the calls that take a mask. They handle `UInt32`
and never touch an element that is off.

```crystal
require "SIMD"

colors = Slice[10_u32, 20_u32, 30_u32, 40_u32]
picks = Slice[2_i32, -1_i32, 0_i32] # -1 means nothing to pick
wanted = Bytes[0b101_u8]            # so lane 1 is off

picked = Slice(UInt32).new(3)
SIMD.gather(picked, colors, picks, mask: wanted, fill: 7_u32)
# picked => Slice[30, 7, 10]

# Clear the elements that are off, in place
SIMD.masked_load(colors, colors, mask: Bytes[0b0110_u8])
# colors => Slice[0, 20, 30, 0]

# Overwrite only the elements that are on
SIMD.masked_store(colors, Slice[1_u32, 2_u32, 3_u32, 4_u32], mask: Bytes[0b1001_u8])
# colors => Slice[1, 20, 30, 4]
```

Where only about a tenth of a mask is on, and the CPU has AVX-512, there is a faster way than
`scatter` with `mask:`. `compress` the values and the indices, then `scatter` them without a mask.
That took up to 26% less time.

---

## Recipe 6: ML / Embedding Preprocessing

Quantize `Float32` embeddings to `SIMD::FP16` or `SIMD::BF16` for compact storage, compute `Float32`-accumulated dot products and squared L2 distances directly on half-precision slices, apply `SIMD::Mathematics` activations (`sigmoid_f32` / `exp_f32`), and score binary/hash embeddings with `SIMD.hamming_bits` and `SIMD.jaccard_bits`.

```crystal
require "SIMD/half-precision"
require "SIMD/mathematics"
require "SIMD/distances"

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

# Accumulate the dot product and squared L2 distance in Float32.
dot_bf16 = SIMD::BF16.dot_f32(query_bf16, doc_bf16)
l2_fp16  = SIMD::FP16.l2_squared_f32(query_fp16, doc_fp16)

# 2. Vectorized Float32 activations (in-place dst == src is supported)
logits = Slice[-2.0_f32, 0.0_f32, 1.0_f32, 3.0_f32]
probs  = Slice(Float32).new(logits.size)
exps   = Slice(Float32).new(logits.size)
SIMD::Mathematics.sigmoid_f32(probs, logits)
SIMD::Mathematics.exp_f32(exps, logits)

# 3. Binary / quantized hash embeddings: bit Hamming distance & Jaccard similarity
hash_a = Slice[0xF0F0_00FF_1234_5678_u64, 0xAAAA_5555_0000_FFFF_u64]
hash_b = Slice[0xF0F0_00FF_1234_5670_u64, 0xAAAA_5555_0000_00FF_u64]

bit_dist = SIMD.hamming_bits(hash_a, hash_b) # => UInt64 differing bit count
jaccard  = SIMD.jaccard_bits(hash_a, hash_b) # => Float64 in [0.0, 1.0]
```

---

## Recipe 7: Debugging, Tracing, and Differential Testing

Use `trace: :family` to list the tiers emitted at compile time. `trace: true` adds per-kernel IR, register allocation and clobbers. Set `SIMD_TRACE_DISPATCH=1` when running the program to see the selected kernel on standard error.

`SIMD.supported_backends` lists the explicit backends the host accepts. Each sets a tier ceiling, so several requests can run the same kernel. Include `Auto` in the comparison, because its size thresholds pick kernels that no single explicit backend picks. Compare integer results against `SIMD::Backend::Scalar` as below. For float graphs in the default floating-point environment, compare non-NaN results bit for bit and treat two NaNs as equivalent unless the operation specifies exact bits.

Keep the default `private_kernels: true` to expose just the checked dispatcher. `private_kernels: false` makes the tier helpers public. Direct calls bypass validation, so callers must check buffer lengths, writability, aliasing, `between` bounds and CPU/OS feature support.

```crystal
require "SIMD/core"
require "SIMD/compiler"

module Example::Debug::Kernels
  # Print the emitted tiers for this graph and target.
  SIMD::Kernel::Compiler.compile_family :scale_bias_u16,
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
  Example::Debug::Kernels.scale_bias_u16(expected, input, 3_u16, 7_u16, backend: SIMD::Backend::Scalar)

  ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |bk|
    actual = Slice(UInt16).new(n)
    Example::Debug::Kernels.scale_bias_u16(actual, input, 3_u16, 7_u16, backend: bk)
    raise "mismatch on #{bk} for n=#{n}" unless actual == expected
  end
end
```

Set `SIMD_DISABLE_FEATURES` before starting the process to remove detected features. The graph, remaining features and input size still determine which kernel `Auto` runs.

```sh
# Cap x86-64 dispatch at AVX2 by disabling AVX-512 and its extensions
SIMD_DISABLE_FEATURES=avx512 crystal spec

# Disable AVX2, FMA3, SSSE3 and SSE4.1. PCLMULQDQ, GFNI and POPCNT kernels can
# still run. For exactly SSE2, pass `backend: SIMD::Backend::SSE2` in the call.
SIMD_DISABLE_FEATURES=avx2,ssse3 crystal spec

# Disable all detected features for scalar dispatch
SIMD_DISABLE_FEATURES=all crystal spec
```

---

## Recipe 8: Filter Numbers and Split Pixels by a Condition

`SIMD.compress` needs one packed bit per element. For bytes, `store_packed` in a kernel or `SIMD.range_mask_packed` writes that mask directly. For wider elements it takes two steps: a kernel writes one byte per element (`0xFF` for keep, `0` for drop), and `SIMD.pack_mask` packs those bytes.

```crystal
require "SIMD"
require "SIMD/compiler"

module Example::Filter::Kernels
  # Int32 in, one byte out: element_type names the type the kernel works in.
  SIMD::Kernel::Compiler.compile_family :mark_above,
    params: {dst: Bytes, input: Slice(Int32), limit: Int32},
    element_type: Int32 do
    store_trunc(:dst, choose(load(:input) > :limit, -1, 0))
  end
end

values = Slice[7, -3, 12, 5, 40]
lanes = Bytes.new(values.size)
Example::Filter::Kernels.mark_above(lanes, values, 6)

mask = Bytes.new((values.size + 7) // 8)
SIMD.pack_mask(mask, lanes)
SIMD.compress_copy(values, mask) # => Slice[7, 12, 40]
```

The same split into passes handles interleaved pixels, because `store_packed` cannot share a kernel with `load_lane`. The first pass brightens RGB and also copies alpha to its own plane. The second turns that plane into a packed mask and counts the opaque pixels.

```crystal
require "SIMD/compiler"

module Example::Alpha::Kernels
  SIMD::Kernel::Compiler.compile_family :brighten_and_split,
    params: {dst: Bytes, dst_alpha: Bytes, input: Bytes, boost: UInt8} do
    r = add_sat(load_lane(:input, 0, 4), :boost)
    g = add_sat(load_lane(:input, 1, 4), :boost)
    b = add_sat(load_lane(:input, 2, 4), :boost)
    a = load_lane(:input, 3, 4)
    store_lanes(:dst, r, g, b, a)
    store(:dst_alpha, a)
  end

  SIMD::Kernel::Compiler.compile_family :pack_and_count,
    params: {dst: Bytes, input: Bytes, threshold: UInt8} do
    selected = load(:input) >= :threshold
    store_packed(:dst, selected)
    count_match(selected)
  end
end

rgba = Bytes[10, 20, 30, 255, 250, 60, 70, 0, 1, 2, 3, 128]
pixels = rgba.size // 4
bright = Bytes.new(rgba.size)
alpha = Bytes.new(pixels)
opaque = Bytes.new((pixels + 7) // 8)
Example::Alpha::Kernels.brighten_and_split(bright, alpha, rgba, 20_u8)
Example::Alpha::Kernels.pack_and_count(opaque, alpha, 128_u8) # => 2
bright # => Bytes[30, 40, 50, 255, 255, 80, 90, 0, 21, 22, 23, 128]
opaque # => Bytes[0b101]
```

---

See the full `SIMD_DISABLE_FEATURES` token table in [README.md](../README.md#cpu-feature-dispatch--simd_disable_features) and the complete compiler op reference in [docs/OPERATIONS.md](OPERATIONS.md).
