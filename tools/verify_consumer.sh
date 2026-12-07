#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
consumer=$(mktemp -d)
trap 'rm -rf "$consumer"' EXIT
mkdir -p "$consumer/src"
cat > "$consumer/shard.yml" <<EOF2
name: simd-consumer-probe
version: 0.1.0
dependencies:
  simd:
    path: "$root"
EOF2
cat > "$consumer/src/main.cr" <<'EOF2'
require "simd"

{% if SIMD.has_constant?("KernelCompiler") %}
  {% raise "require 'simd' must not load SIMD::KernelCompiler" %}
{% end %}

bytes = Bytes.new(97, 0x61_u8)
bytes[96] = 0xDF_u8
raise "incorrect search" unless SIMD.find_byte(bytes, 0xDF_u8) == 96
raise "incorrect count" unless SIMD.count_byte(bytes, 0x61_u8) == 96
raise "incorrect ASCII classification" unless SIMD.first_non_ascii(bytes) == 96
SIMD.xor!(bytes, 0x4_u8)
raise "incorrect mutation" unless bytes[0] == 0x65_u8
left = Slice(Float32).new(97, 2.0_f32)
right = Slice(Float32).new(97, 3.0_f32)
dst = Slice(Float32).new(97)
SIMD.add(dst, left, right)
raise "incorrect addition" unless dst[96] == 5.0_f32
SIMD.mul(dst, left, right)
raise "incorrect multiplication" unless dst[96] == 6.0_f32
raise "incorrect 2/3-byte search" unless SIMD.find_any2(bytes, 0x65_u8, 0x42_u8) == 0
raise "incorrect mismatching result" unless SIMD.first_mismatch(bytes, bytes.dup).nil?
integer_a = Slice(UInt64).new(65, UInt64::MAX)
integer_b = Slice(UInt64).new(65, 2_u64)
integer_dst = Slice(UInt64).new(65)
SIMD.add(integer_dst, integer_a, integer_b)
raise "incorrect wrapping integer" unless integer_dst[64] == 1_u64
SIMD.bit_xor(integer_dst, integer_a, integer_b)
raise "incorrect integer bitwise" unless integer_dst[64] == (UInt64::MAX ^ 2_u64)
sat_a = Slice(UInt8).new(65, 255_u8)
sat_b = Slice(UInt8).new(65, 4_u8)
sat_dst = Slice(UInt8).new(65)
SIMD.add_saturating(sat_dst, sat_a, sat_b)
raise "incorrect saturation" unless sat_dst[64] == 255_u8
float64_a = Slice(Float64).new(65, 6.0)
float64_b = Slice(Float64).new(65, 2.0)
float64_dst = Slice(Float64).new(65)
SIMD.div(float64_dst, float64_a, float64_b)
raise "incorrect double division" unless float64_dst[64] == 3.0
raise "incorrect string search" unless SIMD.find_byte("hello, simd world!", '!'.ord.to_u8) == 17
raise "incorrect string miss" unless SIMD.find_byte("hello, simd world!", 'z'.ord.to_u8).nil?

# Track 2 smoke: compress / expand
comp_src = Slice[10_u32, 20_u32, 30_u32, 40_u32]
comp_mask = Bytes[0b0000_0101_u8]
comp_out = Slice(UInt32).new(4, 0_u32)
raise "incorrect compress count" unless SIMD.compress(comp_out, comp_src, comp_mask) == 2
raise "incorrect compress values" unless comp_out[0] == 10_u32 && comp_out[1] == 30_u32
exp_out = Slice(UInt32).new(4, 99_u32)
raise "incorrect expand count" unless SIMD.expand(exp_out, comp_out[0, 2], comp_mask) == 2
raise "incorrect expand values" unless exp_out[0] == 10_u32 && exp_out[1] == 0_u32 && exp_out[2] == 30_u32 && exp_out[3] == 0_u32

# Track 3 smoke: CLMUL/CRC32C, UTF-8, Base64, JSON
lo, hi = SIMD.clmul64(0x3_u64, 0x5_u64)
raise "incorrect clmul64" unless lo == 0xF_u64 && hi == 0_u64
raise "incorrect crc32c" unless SIMD.crc32c("123456789") == 0xE3069283_u32
raise "incorrect utf8 valid" unless SIMD::UTF8.valid?("hello, 世界!")
raise "incorrect utf8 invalid" if SIMD::UTF8.valid?(Bytes[0xFF_u8, 0xFE_u8])
b64 = SIMD::Base64.encode_to_string("hello simd".to_slice)
raise "incorrect base64 encode" unless b64 == "aGVsbG8gc2ltZA=="
raise "incorrect base64 decode" unless SIMD::Base64.decode_to_bytes(b64) == "hello simd".to_slice
json_idx = SIMD::JSON.index_structural_copy(%({"a":1,"b":[true,false]}))
raise "incorrect json structural count" unless json_idx.size > 0 && json_idx[0] == 0_u32

# Track 4 smoke: FP16/BF16, Math, Distances, Complex
f32_in = Slice[1.0_f32, -2.5_f32, 0.0_f32, 4.0_f32]
fp16_buf = Slice(UInt16).new(4, 0_u16)
f32_rt = Slice(Float32).new(4, 0.0_f32)
SIMD::FP16.from_f32(fp16_buf, f32_in)
SIMD::FP16.to_f32(f32_rt, fp16_buf)
raise "incorrect fp16 roundtrip" unless f32_rt[0] == 1.0_f32 && f32_rt[1] == -2.5_f32
bf16_buf = Slice(UInt16).new(4, 0_u16)
SIMD::BF16.from_f32(bf16_buf, f32_in)
SIMD::BF16.to_f32(f32_rt, bf16_buf)
raise "incorrect bf16 roundtrip" unless f32_rt[0] == 1.0_f32 && f32_rt[3] == 4.0_f32
math_out = Slice(Float32).new(4, 0.0_f32)
SIMD::Math.exp_f32(math_out, Slice[0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32])
raise "incorrect math exp_f32" unless (math_out[0] - 1.0_f32).abs < 1e-6_f32
raise "incorrect hamming_bits" unless SIMD.hamming_bits(Bytes[0xFF_u8, 0x00_u8], Bytes[0x0F_u8, 0x01_u8]) == 5_u64
cx_dst = Slice(Float32).new(2, 0.0_f32)
SIMD::Complex.mul_f32(cx_dst, Slice[1.0_f32, 2.0_f32], Slice[3.0_f32, 4.0_f32])
raise "incorrect complex mul_f32" unless cx_dst[0] == -5.0_f32 && cx_dst[1] == 10.0_f32

puts "FRESH CONSUMER PASS"
EOF2
cat > "$consumer/src/compiler_main.cr" <<'EOF2'
require "simd/compiler"

module ConsumerKernels
  SIMD::KernelCompiler.compile_family :int_sat_count,
    params: {dst: Bytes, input: Bytes, src_delta: Bytes, low: UInt8, high: UInt8} do
    x = load(:input)
    y = load(:src_delta)
    z = add_sat(x, y)
    m = between(z, :low, :high)
    store(:dst, z)
    count_match(m)
  end

  SIMD::KernelCompiler.compile_family :float_fma_rsqrt,
    params: {dst: Slice(Float32), input: Slice(Float32), src_scale: Slice(Float32), bias: Float32},
    element_type: Float32 do
    x = load(:input)
    s = load(:src_scale)
    f = mul_add_float(x, s, :bias)
    r = rsqrt_float(f)
    store(:dst, r)
  end
end

[0, 1, 16, 32, 64, 97].each do |n|
  in_bytes = Bytes.new(n) { |i| ((i * 7) & 0xFF).to_u8 }
  delta = Bytes.new(n, 20_u8)
  out_auto = Bytes.new(n)
  out_scalar = Bytes.new(n)
  c_auto = ConsumerKernels.int_sat_count(out_auto, in_bytes, delta, 100_u8, 255_u8)
  c_scalar = ConsumerKernels.int_sat_count(out_scalar, in_bytes, delta, 100_u8, 255_u8, backend: SIMD::Backend::Scalar)
  raise "integer family count mismatch at n=#{n}" unless c_auto == c_scalar
  raise "integer family output mismatch at n=#{n}" unless out_auto == out_scalar

  f_in = Slice(Float32).new(n) { |i| (i + 1).to_f32 }
  f_scale = Slice(Float32).new(n, 2.5_f32)
  f_auto = Slice(Float32).new(n)
  f_scalar = Slice(Float32).new(n)
  ConsumerKernels.float_fma_rsqrt(f_auto, f_in, f_scale, 1.5_f32)
  ConsumerKernels.float_fma_rsqrt(f_scalar, f_in, f_scale, 1.5_f32, backend: SIMD::Backend::Scalar)
  n.times do |i|
    raise "float family mismatch at n=#{n}, i=#{i}" unless f_auto[i].unsafe_as(UInt32) == f_scalar[i].unsafe_as(UInt32)
  end
end
puts "FRESH COMPILER CONSUMER PASS"
EOF2

# Standalone granular import checks (--no-codegen)
cat > "$consumer/src/standalone_core.cr" <<'EOF2'
require "simd/core"
_ = SIMD.backend
_ = SIMD.supported_backends
EOF2
cat > "$consumer/src/standalone_utf8.cr" <<'EOF2'
require "simd/utf8"
_ = SIMD::UTF8.valid?("hello")
EOF2
cat > "$consumer/src/standalone_json.cr" <<'EOF2'
require "simd/json"
_ = SIMD::JSON.index_structural_copy(%({"k":1}))
EOF2
cat > "$consumer/src/standalone_compress.cr" <<'EOF2'
require "simd/compress"
_ = SIMD.compress_copy(Slice[1_u32, 2_u32], Bytes[0b1_u8])
EOF2
cat > "$consumer/src/standalone_clmul.cr" <<'EOF2'
require "simd/clmul"
_ = SIMD.clmul64(0x3_u64, 0x5_u64)
_ = SIMD.crc32c("123456789")
EOF2
cat > "$consumer/src/standalone_base64.cr" <<'EOF2'
require "simd/base64"
_ = SIMD::Base64.encode_to_string("hello".to_slice)
EOF2
cat > "$consumer/src/standalone_half_float.cr" <<'EOF2'
require "simd/half_float"
dst = Slice(UInt16).new(4, 0_u16)
SIMD::FP16.from_f32(dst, Slice(Float32).new(4, 0.0_f32))
EOF2
cat > "$consumer/src/standalone_math.cr" <<'EOF2'
require "simd/math"
dst = Slice(Float32).new(4, 0.0_f32)
SIMD::Math.exp_f32(dst, dst)
EOF2
cat > "$consumer/src/standalone_distances.cr" <<'EOF2'
require "simd/distances"
_ = SIMD.hamming_bits(Bytes[0xFF_u8], Bytes[0x0F_u8])
EOF2
cat > "$consumer/src/standalone_complex.cr" <<'EOF2'
require "simd/complex"
dst = Slice(Float32).new(2, 0.0_f32)
SIMD::Complex.mul_f32(dst, dst, dst)
EOF2
cat > "$consumer/src/standalone_norm.cr" <<'EOF2'
require "simd/norm"
dst = Slice(Float32).new(4, 1.0_f32)
SIMD::Math.rmsnorm_f32(dst, dst)
EOF2
cat > "$consumer/src/standalone_linalg.cr" <<'EOF2'
require "simd/linalg"
y = Slice(Float32).new(4, 1.0_f32)
SIMD::LinAlg.axpy_f32(y, 2.0_f32, y)
EOF2
cat > "$consumer/src/standalone_quant.cr" <<'EOF2'
require "simd/quant"
_ = SIMD::Quant.dot_u8_i8(Slice(UInt8).new(4, 1_u8), Slice(Int8).new(4, 1_i8))
EOF2
cat > "$consumer/src/standalone_compiler.cr" <<'EOF2'
require "simd/compiler"
module StandaloneCompilerProbe
  SIMD::KernelCompiler.compile_family :add_one, params: {dst: Bytes, input: Bytes} do
    store(:dst, load(:input) &+ 1_u8)
  end
end
_ = StandaloneCompilerProbe.add_one(Bytes.new(4), Bytes.new(4))
EOF2
cat > "$consumer/src/standalone_int_compiler.cr" <<'EOF2'
require "simd/int_compiler"
module StandaloneIntCompilerProbe
  {% if flag?(:aarch64) %}
    SIMD::KernelCompiler.compile :add_one, :neon, params: {dst: Bytes, input: Bytes}, element_type: UInt8 do
      store(:dst, load(:input) &+ 1_u8)
    end
  {% else %}
    SIMD::KernelCompiler.compile :add_one, :sse2, params: {dst: Bytes, input: Bytes}, element_type: UInt8 do
      store(:dst, load(:input) &+ 1_u8)
    end
  {% end %}
end
_ = StandaloneIntCompilerProbe.add_one(Bytes.new(4), Bytes.new(4))
EOF2
cat > "$consumer/src/standalone_float_compiler.cr" <<'EOF2'
require "simd/float_compiler"
module StandaloneFloatCompilerProbe
  {% if flag?(:aarch64) %}
    SIMD::KernelCompiler.compile_float :scale_f32, :neon, params: {dst: Slice(Float32), input: Slice(Float32), scale: Float32}, element_type: Float32 do
      store(:dst, load(:input) * :scale)
    end
  {% else %}
    SIMD::KernelCompiler.compile_float :scale_f32, :sse2, params: {dst: Slice(Float32), input: Slice(Float32), scale: Float32}, element_type: Float32 do
      store(:dst, load(:input) * :scale)
    end
  {% end %}
end
_ = StandaloneFloatCompilerProbe.scale_f32(Slice(Float32).new(4), Slice(Float32).new(4), 2.0_f32)
EOF2

cd "$consumer"
shards install
shards check
crystal run --warnings all --error-on-warnings src/main.cr
crystal run --warnings all --error-on-warnings --release src/main.cr
crystal run --warnings all --error-on-warnings src/compiler_main.cr
crystal run --warnings all --error-on-warnings --release src/compiler_main.cr
for probe in standalone_core standalone_compress standalone_clmul standalone_utf8 standalone_base64 standalone_json standalone_half_float standalone_math standalone_distances standalone_complex standalone_norm standalone_linalg standalone_quant standalone_compiler standalone_int_compiler standalone_float_compiler; do
  crystal build --no-codegen --warnings all --error-on-warnings "src/${probe}.cr"
done
echo "STANDALONE GRANULAR IMPORTS PASS"
