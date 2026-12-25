require "./spec-helper"
require "../src/SIMD/compiler"
require "file_utils"

module Test::Shift::Probe
  REPO_ROOT  = File.expand_path("..", __DIR__)
  SRC_PATH   = File.join(REPO_ROOT, "src")
  BASE_CPATH = `crystal env CRYSTAL_PATH`.strip

  def self.compile_fail(tag : String, body : String) : {Int32, String}
    tmp = ENV["TMPDIR"]? || Dir.tempdir
    FileUtils.mkdir_p(tmp)
    path = File.join(tmp, "bit_ops_w3_probe_#{tag}_#{Process.pid}_#{Random.rand(100_000)}.cr")
    out_bin = "#{path}.bin"
    File.write(path, "require \"SIMD/compiler\"\n#{body}\n")
    env = {
      "CRYSTAL_PATH" => "#{SRC_PATH}#{Process::PATH_DELIMITER}#{BASE_CPATH}",
    }
    stderr = IO::Memory.new
    stdout = IO::Memory.new
    status = Process.run("crystal", ["build", "--no-codegen", "-o", out_bin, path], env: env, output: stdout, error: stderr)
    {status.exit_code, stderr.to_s + stdout.to_s}
  ensure
    File.delete?(path) if path
    File.delete?(out_bin) if out_bin
    File.delete?("#{out_bin}.exe") if out_bin
  end
end

module Test::Shift::Kernels
  # ---- Variable shifts (16/32/64-bit) ----
  SIMD::Kernel::Compiler.compile_family :u16_shl_var,
    params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)},
    element_type: UInt16 do
    store(:dst, shl_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :i16_shl_var,
    params: {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16)},
    element_type: Int16 do
    store(:dst, shl_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :u32_shl_var,
    params: {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32)},
    element_type: UInt32 do
    store(:dst, shl_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :i32_shl_var,
    params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)},
    element_type: Int32 do
    store(:dst, shl_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :u64_shl_var,
    params: {dst: Slice(UInt64), input: Slice(UInt64), src_b: Slice(UInt64)},
    element_type: UInt64 do
    store(:dst, shl_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :i64_shl_var,
    params: {dst: Slice(Int64), input: Slice(Int64), src_b: Slice(Int64)},
    element_type: Int64 do
    store(:dst, shl_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :u16_shr_var,
    params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)},
    element_type: UInt16 do
    store(:dst, shr_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :u32_shr_var,
    params: {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32)},
    element_type: UInt32 do
    store(:dst, shr_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :u64_shr_var,
    params: {dst: Slice(UInt64), input: Slice(UInt64), src_b: Slice(UInt64)},
    element_type: UInt64 do
    store(:dst, shr_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :i16_sar_var,
    params: {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16)},
    element_type: Int16 do
    store(:dst, sar_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :i32_sar_var,
    params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)},
    element_type: Int32 do
    store(:dst, sar_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :i64_sar_var,
    params: {dst: Slice(Int64), input: Slice(Int64), src_b: Slice(Int64)},
    element_type: Int64 do
    store(:dst, sar_var(load(:input), load(:src_b)))
  end

  # Register reuse stress: keep a live past sar_var so b dies first, plus a == b
  SIMD::Kernel::Compiler.compile_family :i64_sar_var_reuse,
    params: {dst: Slice(Int64), input: Slice(Int64), src_b: Slice(Int64)},
    element_type: Int64 do
    a = load(:input)
    b = load(:src_b)
    r1 = sar_var(a, b)
    r2 = sar_var(a, a)
    store(:dst, bit_xor(r1, add_wrap(r2, a)))
  end

  # ---- Constant rotates (16/32/64-bit, including k = 0, 1, W-1, W, W+1) ----
  SIMD::Kernel::Compiler.compile_family :u16_rot_const,
    params: {dst: Slice(UInt16), input: Slice(UInt16)},
    element_type: UInt16 do
    a = load(:input)
    x = rotl_const(a, 0)
    y = rotl_const(a, 1)
    z = rotl_const(a, 15)
    w = rotl_const(a, 16)
    u = rotr_const(a, 17)
    v = rotr_const(a, 5)
    store(:dst, bit_xor(add_wrap(x, y), bit_xor(add_wrap(z, w), add_wrap(u, v))))
  end

  SIMD::Kernel::Compiler.compile_family :i16_rot_const,
    params: {dst: Slice(Int16), input: Slice(Int16)},
    element_type: Int16 do
    a = load(:input)
    x = rotl_const(a, 3)
    y = rotr_const(a, 15)
    z = rotr_const(a, 32)
    store(:dst, bit_xor(x, add_wrap(y, z)))
  end

  SIMD::Kernel::Compiler.compile_family :u32_rot_const,
    params: {dst: Slice(UInt32), input: Slice(UInt32)},
    element_type: UInt32 do
    a = load(:input)
    x = rotl_const(a, 0)
    y = rotl_const(a, 1)
    z = rotl_const(a, 31)
    w = rotl_const(a, 32)
    u = rotr_const(a, 33)
    v = rotr_const(a, 13)
    store(:dst, bit_xor(add_wrap(x, y), bit_xor(add_wrap(z, w), add_wrap(u, v))))
  end

  SIMD::Kernel::Compiler.compile_family :i32_rot_const,
    params: {dst: Slice(Int32), input: Slice(Int32)},
    element_type: Int32 do
    a = load(:input)
    store(:dst, bit_xor(rotl_const(a, 7), rotr_const(a, 19)))
  end

  SIMD::Kernel::Compiler.compile_family :u64_rot_const,
    params: {dst: Slice(UInt64), input: Slice(UInt64)},
    element_type: UInt64 do
    a = load(:input)
    x = rotl_const(a, 0)
    y = rotl_const(a, 1)
    z = rotl_const(a, 63)
    w = rotl_const(a, 64)
    u = rotr_const(a, 65)
    v = rotr_const(a, 29)
    store(:dst, bit_xor(add_wrap(x, y), bit_xor(add_wrap(z, w), add_wrap(u, v))))
  end

  SIMD::Kernel::Compiler.compile_family :i64_rot_const,
    params: {dst: Slice(Int64), input: Slice(Int64)},
    element_type: Int64 do
    a = load(:input)
    store(:dst, bit_xor(rotl_const(a, 11), rotr_const(a, 37)))
  end

  # ---- Variable rotates (16/32/64-bit, including the 2-scratch AVX2 16-bit form and VBMI2 register reuse) ----
  SIMD::Kernel::Compiler.compile_family :u16_rotl_var,
    params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)},
    element_type: UInt16 do
    store(:dst, rotl_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :u16_rotr_var,
    params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)},
    element_type: UInt16 do
    store(:dst, rotr_var(load(:input), load(:src_b)))
  end

  # Keep a live past rotl_var/rotr_var so b dies first (tests VBMI2 reuse: [0])
  SIMD::Kernel::Compiler.compile_family :i16_rot_var_reuse,
    params: {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16)},
    element_type: Int16 do
    a = load(:input)
    b = load(:src_b)
    r1 = rotl_var(a, b)
    r2 = rotr_var(a, a)
    store(:dst, bit_xor(r1, add_wrap(r2, a)))
  end

  SIMD::Kernel::Compiler.compile_family :u32_rotl_var,
    params: {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32)},
    element_type: UInt32 do
    store(:dst, rotl_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :i32_rotr_var,
    params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)},
    element_type: Int32 do
    store(:dst, rotr_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :u64_rotl_var,
    params: {dst: Slice(UInt64), input: Slice(UInt64), src_b: Slice(UInt64)},
    element_type: UInt64 do
    store(:dst, rotl_var(load(:input), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :i64_rotr_var,
    params: {dst: Slice(Int64), input: Slice(Int64), src_b: Slice(Int64)},
    element_type: Int64 do
    store(:dst, rotr_var(load(:input), load(:src_b)))
  end

  # ---- lzcnt and tzcnt across all 8 integer widths ----
  SIMD::Kernel::Compiler.compile_family :u8_lzcnt,
    params: {dst: Bytes, input: Bytes},
    element_type: UInt8 do
    store(:dst, lzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :i8_lzcnt,
    params: {dst: Slice(Int8), input: Slice(Int8)},
    element_type: Int8 do
    store(:dst, lzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :u16_lzcnt,
    params: {dst: Slice(UInt16), input: Slice(UInt16)},
    element_type: UInt16 do
    store(:dst, lzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :i16_lzcnt,
    params: {dst: Slice(Int16), input: Slice(Int16)},
    element_type: Int16 do
    store(:dst, lzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :u32_lzcnt,
    params: {dst: Slice(UInt32), input: Slice(UInt32)},
    element_type: UInt32 do
    store(:dst, lzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :i32_lzcnt,
    params: {dst: Slice(Int32), input: Slice(Int32)},
    element_type: Int32 do
    store(:dst, lzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :u64_lzcnt,
    params: {dst: Slice(UInt64), input: Slice(UInt64)},
    element_type: UInt64 do
    store(:dst, lzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :i64_lzcnt,
    params: {dst: Slice(Int64), input: Slice(Int64)},
    element_type: Int64 do
    store(:dst, lzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :u8_tzcnt,
    params: {dst: Bytes, input: Bytes},
    element_type: UInt8 do
    store(:dst, tzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :i8_tzcnt,
    params: {dst: Slice(Int8), input: Slice(Int8)},
    element_type: Int8 do
    store(:dst, tzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :u16_tzcnt,
    params: {dst: Slice(UInt16), input: Slice(UInt16)},
    element_type: UInt16 do
    store(:dst, tzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :i16_tzcnt,
    params: {dst: Slice(Int16), input: Slice(Int16)},
    element_type: Int16 do
    store(:dst, tzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :u32_tzcnt,
    params: {dst: Slice(UInt32), input: Slice(UInt32)},
    element_type: UInt32 do
    store(:dst, tzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :i32_tzcnt,
    params: {dst: Slice(Int32), input: Slice(Int32)},
    element_type: Int32 do
    store(:dst, tzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :u64_tzcnt,
    params: {dst: Slice(UInt64), input: Slice(UInt64)},
    element_type: UInt64 do
    store(:dst, tzcnt(load(:input)))
  end

  SIMD::Kernel::Compiler.compile_family :i64_tzcnt,
    params: {dst: Slice(Int64), input: Slice(Int64)},
    element_type: Int64 do
    store(:dst, tzcnt(load(:input)))
  end

  # Combined graph: lzcnt + tzcnt + shl_var (tests use_sse41 suppression + cd + vpopcnt together)
  SIMD::Kernel::Compiler.compile_family :u32_combo_r3,
    params: {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32)},
    element_type: UInt32 do
    a = load(:input)
    b = load(:src_b)
    l = lzcnt(a)
    t = tzcnt(a)
    s = shl_var(a, b)
    store(:dst, add_wrap(s, add_wrap(l, t)))
  end

  # ---- Direct x86-64 ISA probes (gated on flag?(:x86_64)) ----
  {% if flag?(:x86_64) %}
    SIMD::Kernel::Compiler.compile :direct_avx512_u32_lzcnt_cd, :avx512,
      params: {dst: Slice(UInt32), input: Slice(UInt32)},
      element_type: UInt32, cd: true do
      store(:dst, lzcnt(load(:input)))
    end

    SIMD::Kernel::Compiler.compile :direct_avx512_u64_lzcnt_cd, :avx512,
      params: {dst: Slice(UInt64), input: Slice(UInt64)},
      element_type: UInt64, cd: true do
      store(:dst, lzcnt(load(:input)))
    end

    SIMD::Kernel::Compiler.compile :direct_avx512_u32_lzcnt_nocd, :avx512,
      params: {dst: Slice(UInt32), input: Slice(UInt32)},
      element_type: UInt32, cd: false do
      store(:dst, lzcnt(load(:input)))
    end

    SIMD::Kernel::Compiler.compile :direct_avx512_u16_rot_vbmi2, :avx512,
      params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)},
      element_type: UInt16, vbmi2: true do
      a = load(:input)
      b = load(:src_b)
      store(:dst, bit_xor(rotl_var(a, b), rotr_const(a, 5)))
    end

    SIMD::Kernel::Compiler.compile :direct_avx512_u16_rot_novbmi2, :avx512,
      params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)},
      element_type: UInt16, vbmi2: false do
      a = load(:input)
      b = load(:src_b)
      store(:dst, bit_xor(rotl_var(a, b), rotr_const(a, 5)))
    end

    SIMD::Kernel::Compiler.compile :direct_sse2_u8_lzcnt, :sse2,
      params: {dst: Bytes, input: Bytes},
      element_type: UInt8 do
      store(:dst, lzcnt(load(:input)))
    end

    SIMD::Kernel::Compiler.compile :direct_sse41_u8_lzcnt, :sse41,
      params: {dst: Bytes, input: Bytes},
      element_type: UInt8 do
      store(:dst, lzcnt(load(:input)))
    end

    SIMD::Kernel::Compiler.compile :direct_sse2_u64_tzcnt, :sse2,
      params: {dst: Slice(UInt64), input: Slice(UInt64)},
      element_type: UInt64 do
      store(:dst, tzcnt(load(:input)))
    end

    SIMD::Kernel::Compiler.compile :direct_sse41_u64_tzcnt, :sse41,
      params: {dst: Slice(UInt64), input: Slice(UInt64)},
      element_type: UInt64 do
      store(:dst, tzcnt(load(:input)))
    end
  {% end %}
end

private def edge_values_u8 : Array(UInt8)
  vals = [0_u8, 1_u8, 2_u8, 3_u8, 7_u8, 8_u8, 15_u8, 16_u8, 0x55_u8, 0x7f_u8, 0x80_u8, 0xaa_u8, 0xfe_u8, 0xff_u8]
  8.times { |i| vals << (1_u8 << i) }
  vals
end

private def edge_values_u16 : Array(UInt16)
  vals = [0_u16, 1_u16, 2_u16, 15_u16, 16_u16, 17_u16, 0x00ff_u16, 0x0100_u16, 0x5555_u16, 0x7fff_u16, 0x8000_u16, 0xaaaa_u16, 0xfffe_u16, 0xffff_u16]
  16.times { |i| vals << (1_u16 << i) }
  vals
end

private def edge_values_u32 : Array(UInt32)
  vals = [0_u32, 1_u32, 2_u32, 31_u32, 32_u32, 33_u32, 0x0000_ffff_u32, 0x0001_0000_u32, 0x5555_5555_u32, 0x7fff_ffff_u32, 0x8000_0000_u32, 0xaaaa_aaaa_u32, 0xffff_fffe_u32, 0xffff_ffff_u32]
  32.times { |i| vals << (1_u32 << i) }
  vals
end

private def edge_values_u64 : Array(UInt64)
  vals = [0_u64, 1_u64, 2_u64, 63_u64, 64_u64, 65_u64, 0x0000_0000_ffff_ffff_u64, 0x0000_0001_0000_0000_u64, 0x5555_5555_5555_5555_u64, 0x7fff_ffff_ffff_ffff_u64, 0x8000_0000_0000_0000_u64, 0xaaaa_aaaa_aaaa_aaaa_u64, 0xffff_ffff_ffff_fffe_u64, 0xffff_ffff_ffff_ffff_u64]
  64.times { |i| vals << (1_u64 << i) }
  vals
end

private def shift_counts_for(width : Int32) : Array(Int64)
  [0_i64, 1_i64, 2_i64, 7_i64, (width - 1).to_i64, width.to_i64, (width + 1).to_i64, (width * 2).to_i64, 200_i64, 256_i64, -1_i64, -7_i64, -width.to_i64]
end

private def active_backends : Array(SIMD::Backend)
  list = [SIMD::Backend::Auto]
  {% if flag?(:x86_64) %}
    list << SIMD::Backend::AVX2 if SIMD::CPU.features.avx2?
    list << SIMD::Backend::SSE2 if SIMD::CPU.features.sse2?
  {% elsif flag?(:aarch64) %}
    list << SIMD::Backend::NEON if SIMD::CPU.features.neon?
  {% end %}
  list
end

private def fill_u8(n : Int32) : Bytes
  edges = edge_values_u8
  Bytes.new(n) { |i| i < edges.size ? edges[i] : ((i * 73 + 19) & 0xff).to_u8 }
end

private def fill_i8(n : Int32) : Slice(Int8)
  edges = edge_values_u8
  Slice(Int8).new(n) { |i| (i < edges.size ? edges[i] : ((i * 73 + 19) & 0xff).to_u8).to_i8! }
end

private def fill_u16(n : Int32) : Slice(UInt16)
  edges = edge_values_u16
  Slice(UInt16).new(n) { |i| i < edges.size ? edges[i] : ((i * 19571 + 0x1234) & 0xffff).to_u16 }
end

private def fill_i16(n : Int32) : Slice(Int16)
  edges = edge_values_u16
  Slice(Int16).new(n) { |i| (i < edges.size ? edges[i] : ((i * 19571 + 0x1234) & 0xffff).to_u16).to_i16! }
end

private def fill_u16_counts(n : Int32) : Slice(UInt16)
  cnts = shift_counts_for(16)
  Slice(UInt16).new(n) { |i| cnts[i % cnts.size].to_u16! }
end

private def fill_i16_counts(n : Int32) : Slice(Int16)
  cnts = shift_counts_for(16)
  Slice(Int16).new(n) { |i| cnts[i % cnts.size].to_i16! }
end

private def fill_u32(n : Int32) : Slice(UInt32)
  edges = edge_values_u32
  Slice(UInt32).new(n) { |i| i < edges.size ? edges[i] : (i.to_u32 &* 2654435761_u32 &+ 0x9e3779b9_u32) }
end

private def fill_i32(n : Int32) : Slice(Int32)
  edges = edge_values_u32
  Slice(Int32).new(n) { |i| (i < edges.size ? edges[i] : (i.to_u32 &* 2654435761_u32 &+ 0x9e3779b9_u32)).to_i32! }
end

private def fill_u32_counts(n : Int32) : Slice(UInt32)
  cnts = shift_counts_for(32)
  Slice(UInt32).new(n) { |i| cnts[i % cnts.size].to_u32! }
end

private def fill_i32_counts(n : Int32) : Slice(Int32)
  cnts = shift_counts_for(32)
  Slice(Int32).new(n) { |i| cnts[i % cnts.size].to_i32! }
end

private def fill_u64(n : Int32) : Slice(UInt64)
  edges = edge_values_u64
  Slice(UInt64).new(n) { |i| i < edges.size ? edges[i] : (i.to_u64 &* 0x9e3779b97f4a7c15_u64 &+ 0xbf58476d1ce4e5b9_u64) }
end

private def fill_i64(n : Int32) : Slice(Int64)
  edges = edge_values_u64
  Slice(Int64).new(n) { |i| (i < edges.size ? edges[i] : (i.to_u64 &* 0x9e3779b97f4a7c15_u64 &+ 0xbf58476d1ce4e5b9_u64)).to_i64! }
end

private def fill_u64_counts(n : Int32) : Slice(UInt64)
  cnts = shift_counts_for(64)
  Slice(UInt64).new(n) { |i| cnts[i % cnts.size].to_u64! }
end

private def fill_i64_counts(n : Int32) : Slice(Int64)
  cnts = shift_counts_for(64)
  Slice(Int64).new(n) { |i| cnts[i % cnts.size] }
end

describe "variable shifts, rotates, lzcnt, tzcnt" do
  it "matches Scalar across lengths 0..131 for variable shifts (16/32/64-bit)" do
    (0..131).each do |n|
      a16 = fill_u16(n)
      b16 = fill_u16_counts(n)
      ref_u16 = Slice(UInt16).new(n, 0_u16)
      got_u16 = Slice(UInt16).new(n, 0_u16)
      Test::Shift::Kernels.u16_shl_var(ref_u16, a16, b16, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u16.fill(0xdead_u16)
        Test::Shift::Kernels.u16_shl_var(got_u16, a16, b16, backend: bk)
        got_u16.should eq(ref_u16)
      end

      Test::Shift::Kernels.u16_shr_var(ref_u16, a16, b16, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u16.fill(0xdead_u16)
        Test::Shift::Kernels.u16_shr_var(got_u16, a16, b16, backend: bk)
        got_u16.should eq(ref_u16)
      end

      ai16 = fill_i16(n)
      bi16 = fill_i16_counts(n)
      ref_i16 = Slice(Int16).new(n, 0_i16)
      got_i16 = Slice(Int16).new(n, 0_i16)
      Test::Shift::Kernels.i16_shl_var(ref_i16, ai16, bi16, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i16.fill(-1_i16)
        Test::Shift::Kernels.i16_shl_var(got_i16, ai16, bi16, backend: bk)
        got_i16.should eq(ref_i16)
      end

      Test::Shift::Kernels.i16_sar_var(ref_i16, ai16, bi16, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i16.fill(-1_i16)
        Test::Shift::Kernels.i16_sar_var(got_i16, ai16, bi16, backend: bk)
        got_i16.should eq(ref_i16)
      end

      a32 = fill_u32(n)
      b32 = fill_u32_counts(n)
      ref_u32 = Slice(UInt32).new(n, 0_u32)
      got_u32 = Slice(UInt32).new(n, 0_u32)
      Test::Shift::Kernels.u32_shl_var(ref_u32, a32, b32, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u32.fill(0xdead_beef_u32)
        Test::Shift::Kernels.u32_shl_var(got_u32, a32, b32, backend: bk)
        got_u32.should eq(ref_u32)
      end

      Test::Shift::Kernels.u32_shr_var(ref_u32, a32, b32, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u32.fill(0xdead_beef_u32)
        Test::Shift::Kernels.u32_shr_var(got_u32, a32, b32, backend: bk)
        got_u32.should eq(ref_u32)
      end

      ai32 = fill_i32(n)
      bi32 = fill_i32_counts(n)
      ref_i32 = Slice(Int32).new(n, 0_i32)
      got_i32 = Slice(Int32).new(n, 0_i32)
      Test::Shift::Kernels.i32_shl_var(ref_i32, ai32, bi32, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i32.fill(-1_i32)
        Test::Shift::Kernels.i32_shl_var(got_i32, ai32, bi32, backend: bk)
        got_i32.should eq(ref_i32)
      end

      Test::Shift::Kernels.i32_sar_var(ref_i32, ai32, bi32, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i32.fill(-1_i32)
        Test::Shift::Kernels.i32_sar_var(got_i32, ai32, bi32, backend: bk)
        got_i32.should eq(ref_i32)
      end

      a64 = fill_u64(n)
      b64 = fill_u64_counts(n)
      ref_u64 = Slice(UInt64).new(n, 0_u64)
      got_u64 = Slice(UInt64).new(n, 0_u64)
      Test::Shift::Kernels.u64_shl_var(ref_u64, a64, b64, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u64.fill(0xdead_beef_cafe_babe_u64)
        Test::Shift::Kernels.u64_shl_var(got_u64, a64, b64, backend: bk)
        got_u64.should eq(ref_u64)
      end

      Test::Shift::Kernels.u64_shr_var(ref_u64, a64, b64, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u64.fill(0xdead_beef_cafe_babe_u64)
        Test::Shift::Kernels.u64_shr_var(got_u64, a64, b64, backend: bk)
        got_u64.should eq(ref_u64)
      end

      ai64 = fill_i64(n)
      bi64 = fill_i64_counts(n)
      ref_i64 = Slice(Int64).new(n, 0_i64)
      got_i64 = Slice(Int64).new(n, 0_i64)
      Test::Shift::Kernels.i64_shl_var(ref_i64, ai64, bi64, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i64.fill(-1_i64)
        Test::Shift::Kernels.i64_shl_var(got_i64, ai64, bi64, backend: bk)
        got_i64.should eq(ref_i64)
      end

      Test::Shift::Kernels.i64_sar_var(ref_i64, ai64, bi64, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i64.fill(-1_i64)
        Test::Shift::Kernels.i64_sar_var(got_i64, ai64, bi64, backend: bk)
        got_i64.should eq(ref_i64)
      end

      Test::Shift::Kernels.i64_sar_var_reuse(ref_i64, ai64, bi64, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i64.fill(-1_i64)
        Test::Shift::Kernels.i64_sar_var_reuse(got_i64, ai64, bi64, backend: bk)
        got_i64.should eq(ref_i64)
      end
    end
  end

  it "matches Scalar across lengths 0..131 for constant and variable rotates (16/32/64-bit)" do
    (0..131).each do |n|
      a16 = fill_u16(n)
      b16 = fill_u16_counts(n)
      ref_u16 = Slice(UInt16).new(n, 0_u16)
      got_u16 = Slice(UInt16).new(n, 0_u16)

      Test::Shift::Kernels.u16_rot_const(ref_u16, a16, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u16.fill(0_u16)
        Test::Shift::Kernels.u16_rot_const(got_u16, a16, backend: bk)
        got_u16.should eq(ref_u16)
      end

      Test::Shift::Kernels.u16_rotl_var(ref_u16, a16, b16, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u16.fill(0_u16)
        Test::Shift::Kernels.u16_rotl_var(got_u16, a16, b16, backend: bk)
        got_u16.should eq(ref_u16)
      end

      Test::Shift::Kernels.u16_rotr_var(ref_u16, a16, b16, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u16.fill(0_u16)
        Test::Shift::Kernels.u16_rotr_var(got_u16, a16, b16, backend: bk)
        got_u16.should eq(ref_u16)
      end

      ai16 = fill_i16(n)
      bi16 = fill_i16_counts(n)
      ref_i16 = Slice(Int16).new(n, 0_i16)
      got_i16 = Slice(Int16).new(n, 0_i16)
      Test::Shift::Kernels.i16_rot_const(ref_i16, ai16, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i16.fill(0_i16)
        Test::Shift::Kernels.i16_rot_const(got_i16, ai16, backend: bk)
        got_i16.should eq(ref_i16)
      end

      Test::Shift::Kernels.i16_rot_var_reuse(ref_i16, ai16, bi16, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i16.fill(0_i16)
        Test::Shift::Kernels.i16_rot_var_reuse(got_i16, ai16, bi16, backend: bk)
        got_i16.should eq(ref_i16)
      end

      a32 = fill_u32(n)
      b32 = fill_u32_counts(n)
      ref_u32 = Slice(UInt32).new(n, 0_u32)
      got_u32 = Slice(UInt32).new(n, 0_u32)
      Test::Shift::Kernels.u32_rot_const(ref_u32, a32, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u32.fill(0_u32)
        Test::Shift::Kernels.u32_rot_const(got_u32, a32, backend: bk)
        got_u32.should eq(ref_u32)
      end

      Test::Shift::Kernels.u32_rotl_var(ref_u32, a32, b32, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u32.fill(0_u32)
        Test::Shift::Kernels.u32_rotl_var(got_u32, a32, b32, backend: bk)
        got_u32.should eq(ref_u32)
      end

      ai32 = fill_i32(n)
      bi32 = fill_i32_counts(n)
      ref_i32 = Slice(Int32).new(n, 0_i32)
      got_i32 = Slice(Int32).new(n, 0_i32)
      Test::Shift::Kernels.i32_rot_const(ref_i32, ai32, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i32.fill(0_i32)
        Test::Shift::Kernels.i32_rot_const(got_i32, ai32, backend: bk)
        got_i32.should eq(ref_i32)
      end

      Test::Shift::Kernels.i32_rotr_var(ref_i32, ai32, bi32, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i32.fill(0_i32)
        Test::Shift::Kernels.i32_rotr_var(got_i32, ai32, bi32, backend: bk)
        got_i32.should eq(ref_i32)
      end

      a64 = fill_u64(n)
      b64 = fill_u64_counts(n)
      ref_u64 = Slice(UInt64).new(n, 0_u64)
      got_u64 = Slice(UInt64).new(n, 0_u64)
      Test::Shift::Kernels.u64_rot_const(ref_u64, a64, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u64.fill(0_u64)
        Test::Shift::Kernels.u64_rot_const(got_u64, a64, backend: bk)
        got_u64.should eq(ref_u64)
      end

      Test::Shift::Kernels.u64_rotl_var(ref_u64, a64, b64, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u64.fill(0_u64)
        Test::Shift::Kernels.u64_rotl_var(got_u64, a64, b64, backend: bk)
        got_u64.should eq(ref_u64)
      end

      ai64 = fill_i64(n)
      bi64 = fill_i64_counts(n)
      ref_i64 = Slice(Int64).new(n, 0_i64)
      got_i64 = Slice(Int64).new(n, 0_i64)
      Test::Shift::Kernels.i64_rot_const(ref_i64, ai64, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i64.fill(0_i64)
        Test::Shift::Kernels.i64_rot_const(got_i64, ai64, backend: bk)
        got_i64.should eq(ref_i64)
      end

      Test::Shift::Kernels.i64_rotr_var(ref_i64, ai64, bi64, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i64.fill(0_i64)
        Test::Shift::Kernels.i64_rotr_var(got_i64, ai64, bi64, backend: bk)
        got_i64.should eq(ref_i64)
      end
    end
  end

  it "matches Scalar across lengths 0..131 for lzcnt and tzcnt on all 8 integer widths" do
    (0..131).each do |n|
      a8 = fill_u8(n)
      ref_u8 = Bytes.new(n, 0_u8)
      got_u8 = Bytes.new(n, 0_u8)
      Test::Shift::Kernels.u8_lzcnt(ref_u8, a8, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u8.fill(0xff_u8)
        Test::Shift::Kernels.u8_lzcnt(got_u8, a8, backend: bk)
        got_u8.should eq(ref_u8)
      end
      Test::Shift::Kernels.u8_tzcnt(ref_u8, a8, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u8.fill(0xff_u8)
        Test::Shift::Kernels.u8_tzcnt(got_u8, a8, backend: bk)
        got_u8.should eq(ref_u8)
      end

      ai8 = fill_i8(n)
      ref_i8 = Slice(Int8).new(n, 0_i8)
      got_i8 = Slice(Int8).new(n, 0_i8)
      Test::Shift::Kernels.i8_lzcnt(ref_i8, ai8, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i8.fill(-1_i8)
        Test::Shift::Kernels.i8_lzcnt(got_i8, ai8, backend: bk)
        got_i8.should eq(ref_i8)
      end
      Test::Shift::Kernels.i8_tzcnt(ref_i8, ai8, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i8.fill(-1_i8)
        Test::Shift::Kernels.i8_tzcnt(got_i8, ai8, backend: bk)
        got_i8.should eq(ref_i8)
      end

      a16 = fill_u16(n)
      ref_u16 = Slice(UInt16).new(n, 0_u16)
      got_u16 = Slice(UInt16).new(n, 0_u16)
      Test::Shift::Kernels.u16_lzcnt(ref_u16, a16, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u16.fill(0xffff_u16)
        Test::Shift::Kernels.u16_lzcnt(got_u16, a16, backend: bk)
        got_u16.should eq(ref_u16)
      end
      Test::Shift::Kernels.u16_tzcnt(ref_u16, a16, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u16.fill(0xffff_u16)
        Test::Shift::Kernels.u16_tzcnt(got_u16, a16, backend: bk)
        got_u16.should eq(ref_u16)
      end

      ai16 = fill_i16(n)
      ref_i16 = Slice(Int16).new(n, 0_i16)
      got_i16 = Slice(Int16).new(n, 0_i16)
      Test::Shift::Kernels.i16_lzcnt(ref_i16, ai16, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i16.fill(-1_i16)
        Test::Shift::Kernels.i16_lzcnt(got_i16, ai16, backend: bk)
        got_i16.should eq(ref_i16)
      end
      Test::Shift::Kernels.i16_tzcnt(ref_i16, ai16, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i16.fill(-1_i16)
        Test::Shift::Kernels.i16_tzcnt(got_i16, ai16, backend: bk)
        got_i16.should eq(ref_i16)
      end

      a32 = fill_u32(n)
      b32 = fill_u32_counts(n)
      ref_u32 = Slice(UInt32).new(n, 0_u32)
      got_u32 = Slice(UInt32).new(n, 0_u32)
      Test::Shift::Kernels.u32_lzcnt(ref_u32, a32, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u32.fill(0xffff_ffff_u32)
        Test::Shift::Kernels.u32_lzcnt(got_u32, a32, backend: bk)
        got_u32.should eq(ref_u32)
      end
      Test::Shift::Kernels.u32_tzcnt(ref_u32, a32, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u32.fill(0xffff_ffff_u32)
        Test::Shift::Kernels.u32_tzcnt(got_u32, a32, backend: bk)
        got_u32.should eq(ref_u32)
      end
      Test::Shift::Kernels.u32_combo_r3(ref_u32, a32, b32, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u32.fill(0xffff_ffff_u32)
        Test::Shift::Kernels.u32_combo_r3(got_u32, a32, b32, backend: bk)
        got_u32.should eq(ref_u32)
      end

      ai32 = fill_i32(n)
      ref_i32 = Slice(Int32).new(n, 0_i32)
      got_i32 = Slice(Int32).new(n, 0_i32)
      Test::Shift::Kernels.i32_lzcnt(ref_i32, ai32, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i32.fill(-1_i32)
        Test::Shift::Kernels.i32_lzcnt(got_i32, ai32, backend: bk)
        got_i32.should eq(ref_i32)
      end
      Test::Shift::Kernels.i32_tzcnt(ref_i32, ai32, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i32.fill(-1_i32)
        Test::Shift::Kernels.i32_tzcnt(got_i32, ai32, backend: bk)
        got_i32.should eq(ref_i32)
      end

      a64 = fill_u64(n)
      ref_u64 = Slice(UInt64).new(n, 0_u64)
      got_u64 = Slice(UInt64).new(n, 0_u64)
      Test::Shift::Kernels.u64_lzcnt(ref_u64, a64, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u64.fill(0xffff_ffff_ffff_ffff_u64)
        Test::Shift::Kernels.u64_lzcnt(got_u64, a64, backend: bk)
        got_u64.should eq(ref_u64)
      end
      Test::Shift::Kernels.u64_tzcnt(ref_u64, a64, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_u64.fill(0xffff_ffff_ffff_ffff_u64)
        Test::Shift::Kernels.u64_tzcnt(got_u64, a64, backend: bk)
        got_u64.should eq(ref_u64)
      end

      ai64 = fill_i64(n)
      ref_i64 = Slice(Int64).new(n, 0_i64)
      got_i64 = Slice(Int64).new(n, 0_i64)
      Test::Shift::Kernels.i64_lzcnt(ref_i64, ai64, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i64.fill(-1_i64)
        Test::Shift::Kernels.i64_lzcnt(got_i64, ai64, backend: bk)
        got_i64.should eq(ref_i64)
      end
      Test::Shift::Kernels.i64_tzcnt(ref_i64, ai64, backend: SIMD::Backend::Scalar)
      active_backends.each do |bk|
        got_i64.fill(-1_i64)
        Test::Shift::Kernels.i64_tzcnt(got_i64, ai64, backend: bk)
        got_i64.should eq(ref_i64)
      end
    end
  end

  it "verifies exact edge values for lzcnt, tzcnt, variable shifts, and rotates" do
    # lzcnt(0) == W, tzcnt(0) == W, MSB-set values
    u8_in = Bytes[0_u8, 1_u8, 0x80_u8, 0xff_u8]
    u8_out = Bytes.new(4, 0_u8)
    Test::Shift::Kernels.u8_lzcnt(u8_out, u8_in)
    u8_out.to_a.should eq([8_u8, 7_u8, 0_u8, 0_u8])
    Test::Shift::Kernels.u8_tzcnt(u8_out, u8_in)
    u8_out.to_a.should eq([8_u8, 0_u8, 7_u8, 0_u8])

    i64_in = Slice[0_i64, 1_i64, Int64::MIN, Int64::MAX, -1_i64]
    i64_out = Slice(Int64).new(5, 0_i64)
    Test::Shift::Kernels.i64_lzcnt(i64_out, i64_in)
    i64_out.to_a.should eq([64_i64, 63_i64, 0_i64, 1_i64, 0_i64])
    Test::Shift::Kernels.i64_tzcnt(i64_out, i64_in)
    i64_out.to_a.should eq([64_i64, 0_i64, 63_i64, 0_i64, 0_i64])

    # sar_var with negative counts and out-of-range counts saturates to sign bit
    sar_cnt = Slice[0_i64, 1_i64, 63_i64, 64_i64, -1_i64]
    sar_val = Slice[Int64::MIN, Int64::MIN, Int64::MIN, Int64::MIN, Int64::MIN]
    Test::Shift::Kernels.i64_sar_var(i64_out, sar_val, sar_cnt)
    i64_out.to_a.should eq([Int64::MIN, Int64::MIN >> 1, -1_i64, -1_i64, -1_i64])

    # rotl_var / rotr_var mask counts modulo width
    u16_in = Slice[0x1234_u16, 0x1234_u16, 0x1234_u16, 0x1234_u16]
    u16_cnt = Slice[0_u16, 4_u16, 16_u16, 20_u16]
    u16_out = Slice(UInt16).new(4, 0_u16)
    Test::Shift::Kernels.u16_rotl_var(u16_out, u16_in, u16_cnt)
    u16_out.to_a.should eq([0x1234_u16, 0x2341_u16, 0x1234_u16, 0x2341_u16])
    Test::Shift::Kernels.u16_rotr_var(u16_out, u16_in, u16_cnt)
    u16_out.to_a.should eq([0x1234_u16, 0x4123_u16, 0x1234_u16, 0x4123_u16])
  end

  {% if flag?(:x86_64) %}
    it "verifies direct x86-64 ISA lowerings (AVX-512CD, AVX-512VBMI2, SSE2, SSE4.1)" do
      if SIMD::CPU.avx512?
        a32 = fill_u32(73)
        ref32 = Slice(UInt32).new(73, 0_u32)
        got32 = Slice(UInt32).new(73, 0_u32)
        Test::Shift::Kernels.u32_lzcnt(ref32, a32, backend: SIMD::Backend::Scalar)
        Test::Shift::Kernels.direct_avx512_u32_lzcnt_nocd(got32, a32)
        got32.should eq(ref32)
        if SIMD::CPU.avx512_cd?
          got32.fill(0_u32)
          Test::Shift::Kernels.direct_avx512_u32_lzcnt_cd(got32, a32)
          got32.should eq(ref32)
        end

        a64 = fill_u64(73)
        ref64 = Slice(UInt64).new(73, 0_u64)
        got64 = Slice(UInt64).new(73, 0_u64)
        Test::Shift::Kernels.u64_lzcnt(ref64, a64, backend: SIMD::Backend::Scalar)
        if SIMD::CPU.avx512_cd?
          Test::Shift::Kernels.direct_avx512_u64_lzcnt_cd(got64, a64)
          got64.should eq(ref64)
        end

        a16 = fill_u16(73)
        b16 = fill_u16_counts(73)
        ref16 = Slice(UInt16).new(73) do |i|
          v = a16[i]
          c = (b16[i] & 15_u16).to_i32
          rotl = c == 0 ? v : ((v << c) | (v >> (16 - c)))
          rotr = (v >> 5) | (v << 11)
          rotl ^ rotr
        end
        got16_no = Slice(UInt16).new(73, 0_u16)
        Test::Shift::Kernels.direct_avx512_u16_rot_novbmi2(got16_no, a16, b16)
        got16_no.should eq(ref16)
        if SIMD::CPU.avx512_vbmi2?
          got16_yes = Slice(UInt16).new(73, 0_u16)
          Test::Shift::Kernels.direct_avx512_u16_rot_vbmi2(got16_yes, a16, b16)
          got16_yes.should eq(ref16)
        end
      end

      if SIMD::CPU.features.sse2?
        a8 = fill_u8(67)
        ref8 = Bytes.new(67, 0_u8)
        got8 = Bytes.new(67, 0_u8)
        Test::Shift::Kernels.u8_lzcnt(ref8, a8, backend: SIMD::Backend::Scalar)
        Test::Shift::Kernels.direct_sse2_u8_lzcnt(got8, a8)
        got8.should eq(ref8)
        if SIMD::CPU.sse41?
          got8.fill(0_u8)
          Test::Shift::Kernels.direct_sse41_u8_lzcnt(got8, a8)
          got8.should eq(ref8)
        end

        a64 = fill_u64(37)
        ref64 = Slice(UInt64).new(37, 0_u64)
        got64 = Slice(UInt64).new(37, 0_u64)
        Test::Shift::Kernels.u64_tzcnt(ref64, a64, backend: SIMD::Backend::Scalar)
        Test::Shift::Kernels.direct_sse2_u64_tzcnt(got64, a64)
        got64.should eq(ref64)
        if SIMD::CPU.sse41?
          got64.fill(0_u64)
          Test::Shift::Kernels.direct_sse41_u64_tzcnt(got64, a64)
          got64.should eq(ref64)
        end
      end
    end
  {% end %}

  it "rejects invalid variable shift, rotate, lzcnt and tzcnt op/type/ISA/option combinations at compile time" do
    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      isa_sym = {% if flag?(:aarch64) %} ":neon" {% else %} ":avx2" {% end %}

      code, out = Test::Shift::Probe.compile_fail("u8_shl_var", <<-CR)
        module Probe
          SIMD::Kernel::Compiler.compile :k, #{isa_sym}, params: {dst: Bytes, input: Bytes, src_b: Bytes}, element_type: UInt8 do
            store(:dst, shl_var(load(:input), load(:src_b)))
          end
        end
      CR
      code.should_not eq(0)
      out.should contain("shl_var requires a 16-, 32- or 64-bit element_type")

      code, out = Test::Shift::Probe.compile_fail("i32_shr_var", <<-CR)
        module Probe
          SIMD::Kernel::Compiler.compile :k, #{isa_sym}, params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)}, element_type: Int32 do
            store(:dst, shr_var(load(:input), load(:src_b)))
          end
        end
      CR
      code.should_not eq(0)
      out.should contain("shr_var requires UInt16, UInt32 or UInt64 element_type")

      code, out = Test::Shift::Probe.compile_fail("u32_sar_var", <<-CR)
        module Probe
          SIMD::Kernel::Compiler.compile :k, #{isa_sym}, params: {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32)}, element_type: UInt32 do
            store(:dst, sar_var(load(:input), load(:src_b)))
          end
        end
      CR
      code.should_not eq(0)
      out.should contain("sar_var requires Int16, Int32 or Int64 element_type")

      code, out = Test::Shift::Probe.compile_fail("u8_rotl_const", <<-CR)
        module Probe
          SIMD::Kernel::Compiler.compile :k, #{isa_sym}, params: {dst: Bytes, input: Bytes}, element_type: UInt8 do
            store(:dst, rotl_const(load(:input), 3))
          end
        end
      CR
      code.should_not eq(0)
      out.should contain("rotl_const requires a 16-, 32- or 64-bit element_type")

      {% if flag?(:x86_64) %}
        code, out = Test::Shift::Probe.compile_fail("sse2_shl_var", <<-CR)
          module Probe
            SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32)}, element_type: UInt32 do
              store(:dst, shl_var(load(:input), load(:src_b)))
            end
          end
        CR
        code.should_not eq(0)
        out.should contain("shl_var requires :avx2, :avx512 or :neon")

        code, out = Test::Shift::Probe.compile_fail("cd_16bit", <<-CR)
          module Probe
            SIMD::Kernel::Compiler.compile :k, :avx512, params: {dst: Slice(UInt16), input: Slice(UInt16)}, element_type: UInt16, cd: true do
              store(:dst, lzcnt(load(:input)))
            end
          end
        CR
        code.should_not eq(0)
        out.should contain("cd: true needs :avx512 and a 32- or 64-bit lzcnt graph")

        code, out = Test::Shift::Probe.compile_fail("vbmi2_32bit", <<-CR)
          module Probe
            SIMD::Kernel::Compiler.compile :k, :avx512, params: {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32)}, element_type: UInt32, vbmi2: true do
              store(:dst, rotl_var(load(:input), load(:src_b)))
            end
          end
        CR
        code.should_not eq(0)
        out.should contain("vbmi2: true needs :avx512 and a 16-bit rotate graph")

        code, out = Test::Shift::Probe.compile_fail("vpopcnt_no_pop", <<-CR)
          module Probe
            SIMD::Kernel::Compiler.compile :k, :avx512, params: {dst: Slice(UInt32), input: Slice(UInt32)}, element_type: UInt32, vpopcnt: true do
              store(:dst, add_wrap(load(:input), 1))
            end
          end
        CR
        code.should_not eq(0)
        out.should contain("vpopcnt: true needs :avx512 and a popcount")
      {% end %}
    end
  end
end
