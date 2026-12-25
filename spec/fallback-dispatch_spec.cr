require "./spec-helper"
require "file_utils"

# Subprocess fallback dispatch parity smoke tests under
# SIMD_DISABLE_FEATURES masks. Compiles a single small runner binary once in
# TMPDIR and executes it across all 5 feature-disable masks.
private RUNNER_SRC = <<-CRYSTAL
require "SIMD"

def assert_eq(label, actual, expected)
  unless actual == expected
    STDERR.puts "FAIL [\#{label}]: actual=\#{actual.inspect} expected=\#{expected.inspect}"
    exit 1
  end
end

def assert_close_f32(label, actual : Slice(Float32), expected : Slice(Float32), tol : Float32 = 1e-4_f32)
  assert_eq("\#{label}.size", actual.size, expected.size)
  actual.size.times do |i|
    a = actual[i]
    e = expected[i]
    next if a.nan? && e.nan?
    diff = (a - e).abs
    limit = tol * {1.0_f32, e.abs}.max
    if diff > limit || diff.nan?
      STDERR.puts "FAIL [\#{label}[\#{i}]]: actual=\#{a} expected=\#{e} diff=\#{diff} limit=\#{limit}"
      exit 1
    end
  end
end

# 1. UTF8
utf8_ok = ("Hello, world! \u{1F680} \u{00E9} \u{4E2D}\u{6587} " * 8).to_slice
utf8_bad = Bytes[0x41, 0x42, 0xFF, 0x43, 0x44]
assert_eq("utf8.valid", SIMD::UTF8.valid?(utf8_ok), SIMD::UTF8.valid?(utf8_ok, backend: SIMD::Backend::Scalar))
assert_eq("utf8.invalid", SIMD::UTF8.valid?(utf8_bad), SIMD::UTF8.valid?(utf8_bad, backend: SIMD::Backend::Scalar))

# 2. Base64
b64_src = Bytes.new(97) { |i| ((i * 37 + 11) & 0xFF).to_u8 }
enc_auto = Bytes.new(SIMD::Base64.encoded_size(b64_src.size))
enc_scal = Bytes.new(SIMD::Base64.encoded_size(b64_src.size))
SIMD::Base64.encode(enc_auto, b64_src)
SIMD::Base64.encode(enc_scal, b64_src, backend: SIMD::Backend::Scalar)
assert_eq("base64.encode", enc_auto, enc_scal)
dec_auto = Bytes.new(b64_src.size + 4)
dec_scal = Bytes.new(b64_src.size + 4)
n_auto = SIMD::Base64.decode(dec_auto, enc_auto)
n_scal = SIMD::Base64.decode(dec_scal, enc_scal, backend: SIMD::Backend::Scalar)
assert_eq("base64.decode.len", n_auto, n_scal)
assert_eq("base64.decode", dec_auto[0, n_auto], dec_scal[0, n_scal])

# 3. JSON
json_in = (%( {"k1": [1, 2, "a\\\\"b"], "k2": true, "k3": {"nested": 42}} ) * 4).to_slice
j_auto = Slice(UInt32).new(json_in.size)
j_scal = Slice(UInt32).new(json_in.size)
jn_auto = SIMD::JSON.index_structural(j_auto, json_in)
jn_scal = SIMD::JSON.index_structural(j_scal, json_in, backend: SIMD::Backend::Scalar)
assert_eq("json.len", jn_auto, jn_scal)
assert_eq("json.idx", j_auto[0, jn_auto], j_scal[0, jn_scal])

# 4. CLMUL
assert_eq("clmul64", SIMD.clmul64(0x1234_5678_9ABC_DEF0_u64, 0x0FED_CBA9_8765_4321_u64),
          SIMD.clmul64(0x1234_5678_9ABC_DEF0_u64, 0x0FED_CBA9_8765_4321_u64, backend: SIMD::Backend::Scalar))
assert_eq("crc32c", SIMD.crc32c(b64_src), SIMD.crc32c(b64_src, backend: SIMD::Backend::Scalar))
px_src = Slice(UInt64).new(37) { |i| (i.to_u64 * 0x0102_0304_0506_0708_u64) ^ 0xAA55_u64 }
px_auto = Slice(UInt64).new(37)
px_scal = Slice(UInt64).new(37)
SIMD.prefix_xor(px_auto, px_src)
SIMD.prefix_xor(px_scal, px_src, backend: SIMD::Backend::Scalar)
assert_eq("clmul.prefix_xor", px_auto, px_scal)
gf_auto = Bytes.new(b64_src.size)
gf_scal = Bytes.new(b64_src.size)
SIMD.gf2p8affine(gf_auto, b64_src, 0x0102_0408_1020_4080_u64, 0x5A_u8)
SIMD.gf2p8affine(gf_scal, b64_src, 0x0102_0408_1020_4080_u64, 0x5A_u8, backend: SIMD::Backend::Scalar)
assert_eq("clmul.gf2p8affine", gf_auto, gf_scal)
br_auto = Bytes.new(b64_src.size)
br_scal = Bytes.new(b64_src.size)
SIMD.bit_reverse_bytes(br_auto, b64_src)
SIMD.bit_reverse_bytes(br_scal, b64_src, backend: SIMD::Backend::Scalar)
assert_eq("clmul.bit_reverse", br_auto, br_scal)

# 5. Compress and expand
c_src = Slice(UInt32).new(73) { |i| (i * 11 + 3).to_u32 }
c_mask = Bytes.new((73 + 7) // 8) { |i| (i.even? ? 0x55_u8 : 0xA3_u8) }
c_mask[-1] &= 0x01_u8
ca = Slice(UInt32).new(73)
cs = Slice(UInt32).new(73)
ka = SIMD.compress(ca, c_src, c_mask)
ks = SIMD.compress(cs, c_src, c_mask, backend: SIMD::Backend::Scalar)
assert_eq("compress.len", ka, ks)
assert_eq("compress.data", ca[0, ka], cs[0, ks])
ea = Slice(UInt32).new(73)
es = Slice(UInt32).new(73)
SIMD.expand(ea, ca[0, ka], c_mask)
SIMD.expand(es, cs[0, ks], c_mask, backend: SIMD::Backend::Scalar)
assert_eq("expand", ea, es)

# 6. Distances
da = Bytes.new(103) { |i| ((i * 13 + 7) & 0xFF).to_u8 }
db = Bytes.new(103) { |i| ((i * 29 + 3) & 0xFF).to_u8 }
assert_eq("dist.hamming_bits", SIMD.hamming_bits(da, db), SIMD.hamming_bits(da, db, backend: SIMD::Backend::Scalar))
assert_eq("dist.hamming_bytes", SIMD.hamming_bytes(da, db), SIMD.hamming_bytes(da, db, backend: SIMD::Backend::Scalar))
assert_eq("dist.jaccard_bits", SIMD.jaccard_bits(da, db), SIMD.jaccard_bits(da, db, backend: SIMD::Backend::Scalar))
assert_eq("dist.tanimoto", SIMD.tanimoto_distance_bits(da, db), SIMD.tanimoto_distance_bits(da, db, backend: SIMD::Backend::Scalar))

# 7. FP16 and BF16
f_in = Slice(Float32).new(67) { |i| ((i - 33).to_f32) * 0.375_f32 }
h_auto = Slice(UInt16).new(67)
h_scal = Slice(UInt16).new(67)
SIMD::FP16.from_f32(h_auto, f_in)
SIMD::FP16.from_f32(h_scal, f_in, backend: SIMD::Backend::Scalar)
assert_eq("fp16.from_f32", h_auto, h_scal)
f_auto = Slice(Float32).new(67)
f_scal = Slice(Float32).new(67)
SIMD::FP16.to_f32(f_auto, h_auto)
SIMD::FP16.to_f32(f_scal, h_scal, backend: SIMD::Backend::Scalar)
assert_eq("fp16.to_f32", f_auto, f_scal)
assert_close_f32("fp16.dot", Slice[SIMD::FP16.dot_f32(h_auto, h_auto)], Slice[SIMD::FP16.dot_f32(h_auto, h_auto, backend: SIMD::Backend::Scalar)], 1e-3_f32)
assert_close_f32("fp16.l2", Slice[SIMD::FP16.l2_squared_f32(h_auto, h_auto)], Slice[SIMD::FP16.l2_squared_f32(h_auto, h_auto, backend: SIMD::Backend::Scalar)], 1e-3_f32)

b_auto = Slice(UInt16).new(67)
b_scal = Slice(UInt16).new(67)
SIMD::BF16.from_f32(b_auto, f_in)
SIMD::BF16.from_f32(b_scal, f_in, backend: SIMD::Backend::Scalar)
assert_eq("bf16.from_f32", b_auto, b_scal)
SIMD::BF16.to_f32(f_auto, b_auto)
SIMD::BF16.to_f32(f_scal, b_scal, backend: SIMD::Backend::Scalar)
assert_eq("bf16.to_f32", f_auto, f_scal)
assert_close_f32("bf16.dot", Slice[SIMD::BF16.dot_f32(b_auto, b_auto)], Slice[SIMD::BF16.dot_f32(b_auto, b_auto, backend: SIMD::Backend::Scalar)], 1e-3_f32)
assert_close_f32("bf16.l2", Slice[SIMD::BF16.l2_squared_f32(b_auto, b_auto)], Slice[SIMD::BF16.l2_squared_f32(b_auto, b_auto, backend: SIMD::Backend::Scalar)], 1e-3_f32)

# 8. Math
m_in = Slice(Float32).new(67) { |i| (i + 1).to_f32 * 0.125_f32 }
ma = Slice(Float32).new(67)
ms = Slice(Float32).new(67)
ma2 = Slice(Float32).new(67)
ms2 = Slice(Float32).new(67)
SIMD::Mathematics.exp_f32(ma, m_in); SIMD::Mathematics.exp_f32(ms, m_in, backend: SIMD::Backend::Scalar); assert_close_f32("math.exp", ma, ms)
SIMD::Mathematics.log_f32(ma, m_in); SIMD::Mathematics.log_f32(ms, m_in, backend: SIMD::Backend::Scalar); assert_close_f32("math.log", ma, ms)
SIMD::Mathematics.sin_f32(ma, m_in); SIMD::Mathematics.sin_f32(ms, m_in, backend: SIMD::Backend::Scalar); assert_close_f32("math.sin", ma, ms)
SIMD::Mathematics.cos_f32(ma, m_in); SIMD::Mathematics.cos_f32(ms, m_in, backend: SIMD::Backend::Scalar); assert_close_f32("math.cos", ma, ms)
SIMD::Mathematics.sincos_f32(ma, ma2, m_in); SIMD::Mathematics.sincos_f32(ms, ms2, m_in, backend: SIMD::Backend::Scalar)
assert_close_f32("math.sincos.sin", ma, ms)
assert_close_f32("math.sincos.cos", ma2, ms2)
SIMD::Mathematics.tanh_f32(ma, m_in); SIMD::Mathematics.tanh_f32(ms, m_in, backend: SIMD::Backend::Scalar); assert_close_f32("math.tanh", ma, ms)
SIMD::Mathematics.sigmoid_f32(ma, m_in); SIMD::Mathematics.sigmoid_f32(ms, m_in, backend: SIMD::Backend::Scalar); assert_close_f32("math.sigmoid", ma, ms)

# 9. Complex
cx_a = Slice(Float32).new(66) { |i| (i % 13 - 6).to_f32 * 0.5_f32 }
cx_b = Slice(Float32).new(66) { |i| (i % 9 - 4).to_f32 * 0.5_f32 }
cx_auto = Slice(Float32).new(66)
cx_scal = Slice(Float32).new(66)
SIMD::Complex.mul_f32(cx_auto, cx_a, cx_b)
SIMD::Complex.mul_f32(cx_scal, cx_a, cx_b, backend: SIMD::Backend::Scalar)
assert_close_f32("complex.mul_f32", cx_auto, cx_scal)
SIMD::Complex.mul_conj_f32(cx_auto, cx_a, cx_b)
SIMD::Complex.mul_conj_f32(cx_scal, cx_a, cx_b, backend: SIMD::Backend::Scalar)
assert_close_f32("complex.mul_conj_f32", cx_auto, cx_scal)
mg_auto = Slice(Float32).new(33)
mg_scal = Slice(Float32).new(33)
SIMD::Complex.magnitude_sq_f32(mg_auto, cx_a)
SIMD::Complex.magnitude_sq_f32(mg_scal, cx_a, backend: SIMD::Backend::Scalar)
assert_close_f32("complex.mag_sq_f32", mg_auto, mg_scal)

puts "OK"
CRYSTAL

describe "subprocess fallback dispatch parity under SIMD_DISABLE_FEATURES" do
  it "maintains compress, UTF-8, Base64, JSON, CLMUL, distance, FP16, BF16, Complex and Mathematics parity across all feature-disable masks" do
    tmp_dir = ENV["TMPDIR"]? || Dir.tempdir
    Dir.mkdir_p(tmp_dir)
    stamp = "#{Process.pid}_#{Time.utc.to_unix_ns}"
    src_path = File.join(tmp_dir, "simd_fallback_runner_#{stamp}.cr")
    bin_path = File.join(tmp_dir, "simd_fallback_runner_#{stamp}")

    begin
      File.write(src_path, RUNNER_SRC)
      build_out = IO::Memory.new
      build_err = IO::Memory.new
      build_status = Process.run(
        "crystal",
        ["build", "--no-debug", "-o", bin_path, src_path],
        env: Test::Compilation.crystal_path_env,
        output: build_out,
        error: build_err
      )
      unless build_status.success?
        fail "Failed to compile fallback runner:\n#{build_err}"
      end

      masks = [
        "avx512",
        "fma,gfni,vpclmulqdq,f16c",
        "avx2,ssse3",
        "popcnt,bmi2",
        "all",
      ]

      masks.each do |mask|
        out_io = IO::Memory.new
        err_io = IO::Memory.new
        status = Process.run(
          bin_path,
          env: {"SIMD_DISABLE_FEATURES" => mask},
          output: out_io,
          error: err_io
        )
        unless status.success? && out_io.to_s.strip == "OK"
          fail "Fallback parity failed for SIMD_DISABLE_FEATURES=#{mask} (exit=#{status.exit_code}):\nstdout: #{out_io}\nstderr: #{err_io}"
        end
      end
    ensure
      File.delete?(src_path)
      File.delete?(bin_path)
    end
  end
end
