require "./spec-helper"
require "../src/SIMD/compiler"
require "file_utils"
require "json"

# DSL runtime scalar parameters and inline compile-time literals for integer
# and float graphs, and namespace and visibility isolation: visibility:
# :private on compile/compile_float, private_kernels: true on compile_family,
# and private layout constants for the load_lane (deinterleave) and
# store_lanes (interleaving store) graphs.
module Test::Literals::Kernels
  # Integer runtime scalars + inline literals (UInt8, including ASCII CharLiteral)
  SIMD::Kernel::Compiler.compile_family :ascii_to_digit,
    params: {dst: Bytes, input: Bytes},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    ge0 = cmp_ge_unsigned(x, '0')
    le9 = cmp_le_unsigned(x, '9')
    valid = mask_and(ge0, le9)
    d = sub_wrap(x, 48)
    res = choose(valid, d, 0)
    store(:dst, res)
  end

  SIMD::Kernel::Compiler.compile_family :u8_bias_clamp_scalars,
    params: {dst: Bytes, input: Bytes, delta: UInt8, lo: UInt8, hi: UInt8},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    y = add_sat(x, :delta)
    z = clamp_value(y, :lo, :hi)
    store(:dst, z)
  end

  SIMD::Kernel::Compiler.compile_family :u8_choose_scalars,
    params: {dst: Bytes, input: Bytes, thresh: UInt8, yes_v: UInt8, no_v: UInt8} do
    x = load(:input)
    m = cmp_gt_unsigned(x, :thresh)
    y = choose(m, :yes_v, :no_v)
    store(:dst, y)
  end

  # 6+ live runtime scalars + inline literals sharing 1 _simd_ppar GPR
  SIMD::Kernel::Compiler.compile_family :u8_many_scalars_lits,
    params: {dst: Bytes, input: Bytes, s1: UInt8, s2: UInt8, s3: UInt8, s4: UInt8, s5: UInt8, s6: UInt8} do
    x = load(:input)
    a = add_wrap(x, :s1)
    b = bit_xor(a, :s2)
    c = add_wrap(b, :s3)
    d = bit_or(c, :s4)
    e = sub_wrap(d, :s5)
    f = bit_and(e, :s6)
    g = add_wrap(f, 0x1F)
    h = bit_xor(g, 0x55)
    store(:dst, h)
  end

  # Int8 negative literals (-128, -1, 127) + runtime scalar
  SIMD::Kernel::Compiler.compile_family :i8_scalars_lits,
    params: {dst: Slice(Int8), input: Slice(Int8), bias: Int8},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    a = add_sat(x, :bias)
    b = max_value(a, -128)
    c = min_value(b, 127)
    d = sub_wrap(c, -1)
    store(:dst, d)
  end

  # UInt16 and Int16 scalars and literals + sum_widen / dot_widen
  SIMD::Kernel::Compiler.compile_family :u16_scalar_sum_widen,
    params: {input: Slice(UInt16), bias: UInt16},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    y = add_wrap(x, :bias)
    z = bit_and(y, 65535)
    sum_widen(z)
  end

  SIMD::Kernel::Compiler.compile_family :i16_dot_scalar,
    params: {input: Slice(Int16), weight: Int16},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    y = add_sat(x, -32768)
    z = sub_sat(y, -32768)
    dot_widen(z, :weight)
  end

  SIMD::Kernel::Compiler.compile_family :i16_dot_scalar_rev,
    params: {input: Slice(Int16), weight: Int16},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    dot_widen(:weight, x)
  end

  # UInt32: literal 4294967295 (:i64 -> UInt32) + between(:k, :hi) and add_wrap(:k)
  SIMD::Kernel::Compiler.compile_family :u32_lit_max_and_shared_bound,
    params: {dst: Slice(UInt32), input: Slice(UInt32), k: UInt32, hi: UInt32},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    in_rng = between(x, :k, :hi)
    added = add_wrap(x, :k)
    xored = bit_xor(added, 4294967295)
    res = choose(in_rng, xored, 0x12345678)
    store(:dst, res)
  end

  # Int32: -2147483648 and 2147483647 literals + linear fold with scalar
  SIMD::Kernel::Compiler.compile_family :i32_linear_fold_scalar,
    params: {dst: Slice(Int32), input: Slice(Int32), step: Int32} do
    x = load(:input)
    a = add_wrap(x, :step)
    b = add_wrap(a, :step)
    c = bit_xor(b, -2147483648)
    d = min_value(c, 2147483647)
    store(:dst, d)
  end

  # UInt8 dot_widen with runtime scalar and AVX-512 masked_tail: 1
  SIMD::Kernel::Compiler.compile_family :u8_dot_scalar_tail,
    params: {input: Bytes, weight: UInt8},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    dot_widen(x, :weight)
  end

  SIMD::Kernel::Compiler.compile_family :u8_dot_lit_tail,
    params: {input: Bytes},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    dot_widen(x, 7)
  end

  # Float32 and Float64 inline literals + runtime scalars
  SIMD::Kernel::Compiler.compile_family :f32_affine_lits,
    params: {dst: Slice(Float32), input: Slice(Float32), gain: Float32},
    masked_tail: 1 do
    x = load(:input)
    s = mul_float(x, :gain)
    a = add_float(s, 0.299)
    b = mul_float(a, 2)
    c = add_float(b, -0.5)
    store(:dst, c)
  end

  SIMD::Kernel::Compiler.compile_family :f64_dot_lit,
    params: {input: Slice(Float64), bias: Float64},
    masked_tail: 1 do
    x = load(:input)
    y = add_float(x, :bias)
    dot_float(y, 1.25)
  end

  SIMD::Kernel::Compiler.compile_family :f32_choose_lit,
    params: {dst: Slice(Float32), input: Slice(Float32)} do
    x = load(:input)
    m = cmp_gt_float(x, 0.0)
    y = choose(m, x, -1.0)
    store(:dst, y)
  end

  # Visibility isolation (private_kernels: true and compile visibility: :private)
  SIMD::Kernel::Compiler.compile_family :private_u8_add,
    params: {dst: Bytes, input: Bytes, bias: UInt8},
    private_kernels: true do
    x = load(:input)
    y = add_wrap(x, :bias)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :private_f32_scale,
    params: {dst: Slice(Float32), input: Slice(Float32), gain: Float32},
    private_kernels: true do
    x = load(:input)
    y = mul_float(x, :gain)
    z = add_float(y, 1.5)
    store(:dst, z)
  end

  {% if flag?(:x86_64) %}
    SIMD::Kernel::Compiler.compile :direct_private_u8, :sse2,
      params: {dst: Bytes, input: Bytes, bias: UInt8},
      visibility: :private do
      x = load(:input)
      y = add_wrap(x, :bias)
      store(:dst, y)
    end

    SIMD::Kernel::Compiler.compile_float :direct_private_f32, :sse2,
      params: {dst: Slice(Float32), input: Slice(Float32)},
      element_type: Float32,
      visibility: :private do
      x = load(:input)
      y = add_float(x, 2.5)
      store(:dst, y)
    end

    def self.call_direct_private_u8(dst : Bytes, input : Bytes, bias : UInt8) : Nil
      direct_private_u8(dst, input, bias)
    end

    def self.call_direct_private_f32(dst : Slice(Float32), input : Slice(Float32)) : Nil
      direct_private_f32(dst, input)
    end
  {% end %}

  # --- dot_widen with hoisted param/const_lit in args[0] ---
  SIMD::Kernel::Compiler.compile_family :rt01_dot_u8_ab,
    params: {input: Bytes, a: UInt8, b: UInt8},
    masked_tail: 1,
    private_kernels: false do
    dot_widen(:a, :b)
  end

  SIMD::Kernel::Compiler.compile_family :rt01_dot_u8_lits,
    params: {input: Bytes},
    masked_tail: 1,
    private_kernels: false do
    dot_widen(3, 5)
  end

  SIMD::Kernel::Compiler.compile_family :rt01_dot_u8_aa,
    params: {input: Bytes, a: UInt8},
    masked_tail: 1,
    private_kernels: false do
    dot_widen(:a, :a)
  end

  SIMD::Kernel::Compiler.compile_family :rt01_dot_i8_ab,
    params: {input: Slice(Int8), a: Int8, b: Int8},
    masked_tail: 1,
    private_kernels: false do
    dot_widen(:a, :b)
  end

  SIMD::Kernel::Compiler.compile_family :rt01_dot_u16_ab,
    params: {input: Slice(UInt16), a: UInt16, b: UInt16},
    masked_tail: 1,
    private_kernels: false do
    dot_widen(:a, :b)
  end

  SIMD::Kernel::Compiler.compile_family :rt01_dot_i16_ab,
    params: {input: Slice(Int16), a: Int16, b: Int16},
    masked_tail: 1,
    private_kernels: false do
    dot_widen(:a, :b)
  end

  SIMD::Kernel::Compiler.compile_family :rt01_dot_i16_aa,
    params: {input: Slice(Int16), a: Int16},
    masked_tail: 1,
    private_kernels: false do
    dot_widen(:a, :a)
  end

  SIMD::Kernel::Compiler.compile_family :rt01_dot_u32_ab,
    params: {input: Slice(UInt32), a: UInt32, b: UInt32},
    masked_tail: 1,
    private_kernels: false do
    dot_widen(:a, :b)
  end

  SIMD::Kernel::Compiler.compile_family :rt01_dot_i32_ab,
    params: {input: Slice(Int32), a: Int32, b: Int32},
    masked_tail: 1,
    private_kernels: false do
    dot_widen(:a, :b)
  end

  SIMD::Kernel::Compiler.compile_family :rt01_dot_mixed_lit,
    params: {input: Bytes, src_i8: Slice(Int8)},
    element_type: UInt8,
    masked_tail: 1,
    private_kernels: false do
    y = load(:src_i8)
    dot_widen(3, y)
  end

  SIMD::Kernel::Compiler.compile_family :rt01_dot_mixed_param,
    params: {input: Bytes, src_i8: Slice(Int8), u8_c: UInt8},
    element_type: UInt8,
    masked_tail: 1,
    private_kernels: false do
    y = load(:src_i8)
    dot_widen(:u8_c, y)
  end

  # --- sum_widen with hoisted param/const_lit (+ shared store and high register pressure) ---
  SIMD::Kernel::Compiler.compile_family :rt02_sum_u8_a,
    params: {input: Bytes, a: UInt8},
    masked_tail: 1 do
    sum_widen(:a)
  end

  SIMD::Kernel::Compiler.compile_family :rt02_sum_u8_lit,
    params: {input: Bytes},
    masked_tail: 1 do
    sum_widen(40)
  end

  SIMD::Kernel::Compiler.compile_family :rt02_sum_u8_shared,
    params: {dst: Bytes, input: Bytes, a: UInt8},
    masked_tail: 1 do
    store(:dst, :a)
    sum_widen(:a)
  end

  SIMD::Kernel::Compiler.compile_family :rt02_sum_i8_shared,
    params: {dst: Slice(Int8), input: Slice(Int8), a: Int8},
    masked_tail: 1 do
    store(:dst, :a)
    sum_widen(:a)
  end

  SIMD::Kernel::Compiler.compile_family :rt02_sum_u16_shared,
    params: {dst: Slice(UInt16), input: Slice(UInt16), a: UInt16},
    masked_tail: 1 do
    store(:dst, :a)
    sum_widen(:a)
  end

  SIMD::Kernel::Compiler.compile_family :rt02_sum_i16_shared,
    params: {dst: Slice(Int16), input: Slice(Int16), a: Int16},
    masked_tail: 1,
    private_kernels: false do
    store(:dst, :a)
    sum_widen(:a)
  end

  SIMD::Kernel::Compiler.compile_family :rt02_sum_u32_shared,
    params: {dst: Slice(UInt32), input: Slice(UInt32), a: UInt32},
    masked_tail: 1 do
    store(:dst, :a)
    sum_widen(:a)
  end

  SIMD::Kernel::Compiler.compile_family :rt02_sum_i32_shared,
    params: {dst: Slice(Int32), input: Slice(Int32), a: Int32},
    masked_tail: 1,
    private_kernels: false do
    store(:dst, :a)
    sum_widen(:a)
  end

  # High-pressure Int16 and Int32 sum_widen(:a); on 16-reg x86 they still keep the vector sum
  SIMD::Kernel::Compiler.compile_family :rt02_sum_i16_high_pressure,
    params: {
      dst: Slice(Int16), input: Slice(Int16),
      a: Int16, p1: Int16, p2: Int16, p3: Int16, p4: Int16, p5: Int16, p6: Int16, p7: Int16, p8: Int16,
    },
    masked_tail: 1 do
    x = load(:input)
    v1 = add_wrap(x, :p1)
    v2 = add_wrap(x, :p2)
    v3 = add_wrap(x, :p3)
    v4 = add_wrap(v1, v2)
    v5 = add_wrap(v3, :p4)
    v6 = add_wrap(v4, :p5)
    v7 = add_wrap(v5, :p6)
    v8 = add_wrap(v6, :p7)
    v9 = add_wrap(v7, :p8)
    res = add_wrap(v8, v9)
    store(:dst, res)
    sum_widen(:a)
  end

  SIMD::Kernel::Compiler.compile_family :rt02_sum_i32_high_pressure,
    params: {
      dst: Slice(Int32), input: Slice(Int32),
      a: Int32, p1: Int32, p2: Int32, p3: Int32, p4: Int32, p5: Int32, p6: Int32, p7: Int32, p8: Int32,
    },
    masked_tail: 1 do
    x = load(:input)
    v1 = add_wrap(x, :p1)
    v2 = add_wrap(x, :p2)
    v3 = add_wrap(x, :p3)
    v4 = add_wrap(v1, v2)
    v5 = add_wrap(v3, :p4)
    v6 = add_wrap(v4, :p5)
    v7 = add_wrap(v5, :p6)
    v8 = add_wrap(v6, :p7)
    v9 = add_wrap(v7, :p8)
    res = add_wrap(v8, v9)
    store(:dst, res)
    sum_widen(:a)
  end

  # --- Plain SSE2 min_reduce/max_reduce on hoisted param/const_lit ---
  SIMD::Kernel::Compiler.compile_family :rt03_min_u8_a,
    params: {input: Bytes, a: UInt8} do
    min_reduce(:a)
  end

  SIMD::Kernel::Compiler.compile_family :rt03_max_u8_lit,
    params: {input: Bytes} do
    max_reduce(40)
  end

  SIMD::Kernel::Compiler.compile_family :rt03_min_i8_shared,
    params: {dst: Slice(Int8), input: Slice(Int8), a: Int8} do
    store(:dst, :a)
    min_reduce(:a)
  end

  SIMD::Kernel::Compiler.compile_family :rt03_max_i8_lit,
    params: {input: Slice(Int8)} do
    max_reduce(40)
  end

  SIMD::Kernel::Compiler.compile_family :rt03_min_u16_shared,
    params: {dst: Slice(UInt16), input: Slice(UInt16), a: UInt16} do
    store(:dst, :a)
    min_reduce(:a)
  end

  SIMD::Kernel::Compiler.compile_family :rt03_max_u16_lit,
    params: {input: Slice(UInt16)} do
    max_reduce(40)
  end

  SIMD::Kernel::Compiler.compile_family :rt03_min_i16_a,
    params: {input: Slice(Int16), a: Int16} do
    min_reduce(:a)
  end

  SIMD::Kernel::Compiler.compile_family :rt03_min_u32_shared,
    params: {dst: Slice(UInt32), input: Slice(UInt32), a: UInt32} do
    store(:dst, :a)
    min_reduce(:a)
  end

  SIMD::Kernel::Compiler.compile_family :rt03_max_u32_lit,
    params: {input: Slice(UInt32)} do
    max_reduce(40)
  end

  SIMD::Kernel::Compiler.compile_family :rt03_min_i32_shared,
    params: {dst: Slice(Int32), input: Slice(Int32), a: Int32} do
    store(:dst, :a)
    min_reduce(:a)
  end

  SIMD::Kernel::Compiler.compile_family :rt03_max_i32_lit,
    params: {input: Slice(Int32)} do
    max_reduce(40)
  end
end

private module Probe
  REPO_ROOT = File.expand_path("..", __DIR__)
  SRC_PATH  = File.join(REPO_ROOT, "src")

  def self.tmp_dir : String
    base = ENV["TMPDIR"]? || Dir.tempdir
    dir = File.join(base, "lits_probes_#{Process.pid}")
    FileUtils.mkdir_p(dir)
    dir
  end

  def self.crystal_env : Hash(String, String)
    base_path = `crystal env CRYSTAL_PATH`.strip
    {"CRYSTAL_PATH" => "#{SRC_PATH}#{Process::PATH_DELIMITER}#{base_path}"}
  end

  def self.compile_fail(tag : String, body : String) : {Int32, String}
    dir = tmp_dir
    src = File.join(dir, "#{tag}.cr")
    out_bin = File.join(dir, "#{tag}.bin")
    File.write(src, "require \"SIMD/compiler\"\n#{body}\n")
    stderr = IO::Memory.new
    status = Process.run("crystal", Test::Compilation.args(["build", "--no-codegen", "-o", out_bin, src]), env: crystal_env, error: stderr)
    {status.exit_code, stderr.to_s}
  end
end

private def lits_backends : Array(SIMD::Backend)
  list = [SIMD::Backend::Scalar]
  list << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
  list << SIMD::Backend::AVX2 if SIMD::CPU.supported?(SIMD::Backend::AVX2)
  list << SIMD::Backend::Auto
  list
end

private LITS_LENGTHS = [0, 1, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255]

describe "DSL runtime scalars, inline literals and visibility isolation" do
  describe "integer runtime scalars & inline literals" do
    it "handles UInt8 ASCII CharLiteral & numeric literals across all backends" do
      LITS_LENGTHS.each do |n|
        input = Bytes.new(n) { |i| ((i * 7 + 40) & 0x7F).to_u8 }
        expected = Bytes.new(n) { |i| b = input[i]; (b >= 48_u8 && b <= 57_u8) ? (b &- 48_u8) : 0_u8 }
        lits_backends.each do |backend|
          dst = Bytes.new(n, 0xEE_u8)
          Test::Literals::Kernels.ascii_to_digit(dst, input, backend: backend)
          dst.should eq(expected)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            dst = Bytes.new(n, 0xEE_u8)
            Test::Literals::Kernels.ascii_to_digit_avx512(dst, input)
            dst.should eq(expected)
          end
        {% end %}
      end
    end

    it "handles UInt8 runtime scalars in add_sat, clamp_value, and choose" do
      LITS_LENGTHS.each do |n|
        input = Bytes.new(n) { |i| ((i * 19 + 5) & 0xFF).to_u8 }
        exp_clamp = Bytes.new(n) do |i|
          v = Math.min(input[i].to_i32 + 30, 255).to_u8
          v = 20_u8 if v < 20_u8
          v = 200_u8 if v > 200_u8
          v
        end
        exp_choose = Bytes.new(n) { |i| input[i] > 100_u8 ? 0xAA_u8 : 0x55_u8 }
        lits_backends.each do |backend|
          dst1 = Bytes.new(n)
          Test::Literals::Kernels.u8_bias_clamp_scalars(dst1, input, 30_u8, 20_u8, 200_u8, backend: backend)
          dst1.should eq(exp_clamp)

          dst2 = Bytes.new(n)
          Test::Literals::Kernels.u8_choose_scalars(dst2, input, 100_u8, 0xAA_u8, 0x55_u8, backend: backend)
          dst2.should eq(exp_choose)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            dst1 = Bytes.new(n)
            Test::Literals::Kernels.u8_bias_clamp_scalars_avx512(dst1, input, 30_u8, 20_u8, 200_u8)
            dst1.should eq(exp_clamp)
          end
        {% end %}
      end
    end

    it "packs 6 runtime scalars + 2 inline literals into one _simd_ppar GPR" do
      LITS_LENGTHS.each do |n|
        input = Bytes.new(n) { |i| ((i * 13 + 7) & 0xFF).to_u8 }
        expected = Bytes.new(n)
        Test::Literals::Kernels.u8_many_scalars_lits(expected, input, 3_u8, 0x11_u8, 7_u8, 0x04_u8, 5_u8, 0xFE_u8, backend: SIMD::Backend::Scalar)
        lits_backends.each do |backend|
          dst = Bytes.new(n)
          Test::Literals::Kernels.u8_many_scalars_lits(dst, input, 3_u8, 0x11_u8, 7_u8, 0x04_u8, 5_u8, 0xFE_u8, backend: backend)
          dst.should eq(expected)
        end
      end
    end

    it "handles Int8 negative literals (-128, -1, 127) and runtime scalars" do
      LITS_LENGTHS.each do |n|
        input = Slice(Int8).new(n) { |i| ((i * 23 - 120) % 256 - 128).to_i8! }
        expected = Slice(Int8).new(n)
        Test::Literals::Kernels.i8_scalars_lits(expected, input, -15_i8, backend: SIMD::Backend::Scalar)
        lits_backends.each do |backend|
          dst = Slice(Int8).new(n)
          Test::Literals::Kernels.i8_scalars_lits(dst, input, -15_i8, backend: backend)
          dst.should eq(expected)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.sse41?
            dst = Slice(Int8).new(n)
            Test::Literals::Kernels.i8_scalars_lits_sse41(dst, input, -15_i8)
            dst.should eq(expected)
          end
        {% end %}
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            dst = Slice(Int8).new(n)
            Test::Literals::Kernels.i8_scalars_lits_avx512(dst, input, -15_i8)
            dst.should eq(expected)
          end
        {% end %}
      end
    end

    it "handles UInt16 sum_widen and Int16 dot_widen with scalars/literals" do
      LITS_LENGTHS.each do |n|
        u16_in = Slice(UInt16).new(n) { |i| ((i * 751) & 0xFFFF).to_u16 }
        exp_sum = Test::Literals::Kernels.u16_scalar_sum_widen(u16_in, 1000_u16, backend: SIMD::Backend::Scalar)
        lits_backends.each do |backend|
          Test::Literals::Kernels.u16_scalar_sum_widen(u16_in, 1000_u16, backend: backend).should eq(exp_sum)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            Test::Literals::Kernels.u16_scalar_sum_widen_avx512(u16_in, 1000_u16).should eq(exp_sum)
          end
        {% end %}

        i16_in = Slice(Int16).new(n) { |i| (((i * 997) % 65536) - 32768).to_i16! }
        exp_dot = Test::Literals::Kernels.i16_dot_scalar(i16_in, -7_i16, backend: SIMD::Backend::Scalar)
        exp_dot_rev = Test::Literals::Kernels.i16_dot_scalar_rev(i16_in, -7_i16, backend: SIMD::Backend::Scalar)
        lits_backends.each do |backend|
          Test::Literals::Kernels.i16_dot_scalar(i16_in, -7_i16, backend: backend).should eq(exp_dot)
          Test::Literals::Kernels.i16_dot_scalar_rev(i16_in, -7_i16, backend: backend).should eq(exp_dot_rev)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            Test::Literals::Kernels.i16_dot_scalar_avx512(i16_in, -7_i16).should eq(exp_dot)
            Test::Literals::Kernels.i16_dot_scalar_rev_avx512(i16_in, -7_i16).should eq(exp_dot_rev)
          end
        {% end %}
      end
    end

    it "handles UInt32 4294967295 literal and shared bound/scalar :k on SSE2/AVX2/AVX-512" do
      LITS_LENGTHS.each do |n|
        input = Slice(UInt32).new(n) { |i| (i.to_u32 &* 0x10203041_u32) }
        lo = 0x20000000_u32
        hi = 0xB0000000_u32
        expected = Slice(UInt32).new(n)
        Test::Literals::Kernels.u32_lit_max_and_shared_bound(expected, input, lo, hi, backend: SIMD::Backend::Scalar)
        lits_backends.each do |backend|
          dst = Slice(UInt32).new(n)
          Test::Literals::Kernels.u32_lit_max_and_shared_bound(dst, input, lo, hi, backend: backend)
          dst.should eq(expected)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            dst = Slice(UInt32).new(n)
            Test::Literals::Kernels.u32_lit_max_and_shared_bound_avx512(dst, input, lo, hi)
            dst.should eq(expected)
          end
        {% end %}
      end
    end

    it "handles Int32 min/max literals and linear folding with runtime scalar" do
      LITS_LENGTHS.each do |n|
        input = Slice(Int32).new(n) { |i| (i * 1234567 - 50000000).to_i32 }
        expected = Slice(Int32).new(n)
        Test::Literals::Kernels.i32_linear_fold_scalar(expected, input, 42_i32, backend: SIMD::Backend::Scalar)
        lits_backends.each do |backend|
          dst = Slice(Int32).new(n)
          Test::Literals::Kernels.i32_linear_fold_scalar(dst, input, 42_i32, backend: backend)
          dst.should eq(expected)
        end
      end
    end

    it "handles UInt8 dot_widen with runtime scalar and literal under AVX-512 masked_tail: 1" do
      LITS_LENGTHS.each do |n|
        input = Bytes.new(n) { |i| ((i * 37 + 11) & 0xFF).to_u8 }
        exp_s = Test::Literals::Kernels.u8_dot_scalar_tail(input, 9_u8, backend: SIMD::Backend::Scalar)
        exp_l = Test::Literals::Kernels.u8_dot_lit_tail(input, backend: SIMD::Backend::Scalar)
        lits_backends.each do |backend|
          Test::Literals::Kernels.u8_dot_scalar_tail(input, 9_u8, backend: backend).should eq(exp_s)
          Test::Literals::Kernels.u8_dot_lit_tail(input, backend: backend).should eq(exp_l)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            Test::Literals::Kernels.u8_dot_scalar_tail_avx512(input, 9_u8).should eq(exp_s)
            Test::Literals::Kernels.u8_dot_lit_tail_avx512(input).should eq(exp_l)
          end
        {% end %}
      end
    end
  end

  describe "Float32 & Float64 inline literals" do
    it "matches scalar reference across backends for Float32 and Float64 inline literals" do
      LITS_LENGTHS.each do |n|
        f32_in = Slice(Float32).new(n) { |i| (i - 50).to_f32 * 0.25_f32 }
        exp_aff = Slice(Float32).new(n)
        Test::Literals::Kernels.f32_affine_lits(exp_aff, f32_in, 1.5_f32, backend: SIMD::Backend::Scalar)
        exp_ch = Slice(Float32).new(n)
        Test::Literals::Kernels.f32_choose_lit(exp_ch, f32_in, backend: SIMD::Backend::Scalar)

        lits_backends.each do |backend|
          dst1 = Slice(Float32).new(n)
          Test::Literals::Kernels.f32_affine_lits(dst1, f32_in, 1.5_f32, backend: backend)
          dst1.should eq(exp_aff)

          dst2 = Slice(Float32).new(n)
          Test::Literals::Kernels.f32_choose_lit(dst2, f32_in, backend: backend)
          dst2.should eq(exp_ch)
        end

        f64_in = Slice(Float64).new(n) { |i| (i - 30).to_f64 * 0.5 }
        exp_dot = Test::Literals::Kernels.f64_dot_lit(f64_in, 0.75, backend: SIMD::Backend::Scalar)
        lits_backends.each do |backend|
          Test::Literals::Kernels.f64_dot_lit(f64_in, 0.75, backend: backend).should eq(exp_dot)
        end
      end
    end
  end

  describe "compile-time rejection contracts" do
    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "rejects float literals in integer graphs" do
        code, err = Probe.compile_fail("float_in_int", <<-CR)
        module Literal::Floating
          SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Bytes, input: Bytes} do
            x = load(:input)
            y = add_wrap(x, 1.5)
            store(:dst, y)
          end
        end
      CR
        code.should_not eq(0)
        err.should contain("float literal 1.5 is not allowed in an integer UInt8 graph")
      end

      it "rejects non-ASCII CharLiteral 'é'" do
        code, err = Probe.compile_fail("non_ascii_char", <<-CR)
        module Literal::Character
          SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Bytes, input: Bytes} do
            x = load(:input)
            y = add_wrap(x, 'é')
            store(:dst, y)
          end
        end
      CR
        code.should_not eq(0)
        err.should contain("non-ASCII")
      end

      it "rejects out-of-range integer literals" do
        code, err = Probe.compile_fail("oob_u8", <<-CR)
        module Literal::Range
          SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Bytes, input: Bytes} do
            x = load(:input)
            y = add_wrap(x, 256)
            store(:dst, y)
          end
        end
      CR
        code.should_not eq(0)
        err.should contain("out of range for UInt8")
      end

      it "rejects runtime scalar symbols when params: is omitted" do
        code, err = Probe.compile_fail("no_params_scalar", <<-CR)
        module Missing::Parameters
          SIMD::Kernel::Compiler.compile :k, :sse2 do
            x = load(:input)
            y = add_wrap(x, :bias)
            store(:dst, y)
          end
        end
      CR
        code.should_not eq(0)
        err.should contain("requires an explicit params: declaration")
      end

      it "keeps between(x, :lo, :hi) strictly for runtime bound symbols" do
        code, err = Probe.compile_fail("between_char_lit", <<-CR)
        module Literal::Between
          SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Bytes, input: Bytes} do
            x = load(:input)
            m = between(x, '0', '9')
            store_packed(:dst, m)
          end
        end
      CR
        code.should_not eq(0)
        err.should contain("invalid bound parameter")
      end
    end
  end

  describe "namespace & visibility isolation" do
    it "runs public dispatchers of private_kernels: true families and internal private direct kernels" do
      input = Bytes.new(65) { |i| i.to_u8 }
      expected = Bytes.new(65) { |i| (i &+ 11).to_u8 }
      lits_backends.each do |backend|
        dst = Bytes.new(65)
        Test::Literals::Kernels.private_u8_add(dst, input, 11_u8, backend: backend)
        dst.should eq(expected)
      end

      {% if flag?(:x86_64) %}
        dst_dir = Bytes.new(65)
        Test::Literals::Kernels.call_direct_private_u8(dst_dir, input, 11_u8)
        dst_dir.should eq(expected)
      {% end %}

      f_in = Slice(Float32).new(65) { |i| i.to_f32 }
      f_exp = Slice(Float32).new(65) { |i| i.to_f32 * 2.0_f32 + 1.5_f32 }
      lits_backends.each do |backend|
        f_dst = Slice(Float32).new(65)
        Test::Literals::Kernels.private_f32_scale(f_dst, f_in, 2.0_f32, backend: backend)
        f_dst.should eq(f_exp)
      end

      {% if flag?(:x86_64) %}
        f_dir = Slice(Float32).new(65)
        Test::Literals::Kernels.call_direct_private_f32(f_dir, f_in)
        f_dir.should eq(Slice(Float32).new(65) { |i| i.to_f32 + 2.5_f32 })
      {% end %}
    end

    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "rejects external calls to private tier helpers and private direct kernels" do
        code1, err1 = Probe.compile_fail("call_priv_tier", <<-CR)
        module Hidden::Family
          SIMD::Kernel::Compiler.compile_family :foo,
            params: {dst: Bytes, input: Bytes, bias: UInt8} do
            x = load(:input)
            y = add_wrap(x, :bias)
            store(:dst, y)
          end
        end
        d = Bytes.new(16)
        i = Bytes.new(16)
        Hidden::Family.foo_avx2(d, i, 1_u8)
      CR
        code1.should_not eq(0)
        err1.should contain("private method")

        code2, err2 = Probe.compile_fail("call_priv_direct", <<-CR)
        module Hidden::Direct
          SIMD::Kernel::Compiler.compile :secret, :sse2,
            params: {dst: Bytes, input: Bytes},
            visibility: :private do
            x = load(:input)
            store(:dst, x)
          end
        end
        Hidden::Direct.secret(Bytes.new(16), Bytes.new(16))
      CR
        code2.should_not eq(0)
        err2.should contain("private method")
      end

      it "validates visibility and private_kernels options" do
        code1, err1 = Probe.compile_fail("bad_vis_int", <<-CR)
        module Invalid::Visibility
          SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Bytes, input: Bytes}, visibility: :internal do
            x = load(:input)
            store(:dst, x)
          end
        end
      CR
        code1.should_not eq(0)
        err1.should contain("visibility must be :public or :private")

        code2, err2 = Probe.compile_fail("bad_priv_fam", <<-CR)
        module Invalid::Family
          SIMD::Kernel::Compiler.compile_family :k, params: {dst: Bytes, input: Bytes}, private_kernels: :yes do
            x = load(:input)
            store(:dst, x)
          end
        end
      CR
        code2.should_not eq(0)
        err2.should contain("private_kernels must be a Boolean literal")
      end

      it "hides tier methods by default (private_kernels: true) and exposes them with private_kernels: false in crystal docs --format=json" do
        dir = Probe.tmp_dir
        src = File.join(dir, "docs-priv-probe.cr")
        File.write(src, <<-CR)
        require "SIMD/compiler"
        module Hidden
          SIMD::Kernel::Compiler.compile_family :brighten,
            params: {dst: Bytes, input: Bytes, delta: UInt8} do
            x = load(:input)
            y = add_sat(x, :delta)
            store(:dst, y)
          end
        end
        module Visible
          SIMD::Kernel::Compiler.compile_family :brighten_pub,
            params: {dst: Bytes, input: Bytes, delta: UInt8},
            private_kernels: false do
            x = load(:input)
            y = add_sat(x, :delta)
            store(:dst, y)
          end
        end
      CR
        stdout = IO::Memory.new
        stderr = IO::Memory.new
        status = Process.run("crystal", ["docs", "--format=json", src], env: Probe.crystal_env, output: stdout, error: stderr)
        status.exit_code.should eq(0), "crystal docs failed: #{stderr}"
        json = JSON.parse(stdout.to_s)
        types = json["program"]["types"].as_a
        mod = types.find { |t| t["name"] == "Hidden" }.not_nil!
        class_methods = mod["class_methods"].as_a.map { |m| m["name"].as_s }
        class_methods.should eq(["brighten"])
        pub_mod = types.find { |t| t["name"] == "Visible" }.not_nil!
        pub_methods = pub_mod["class_methods"].as_a.map { |m| m["name"].as_s }
        pub_methods.should contain("brighten_pub")
        pub_methods.should contain("brighten_pub_scalar")
      end
    end
  end

  describe "hoisted invariant protection on x86 terminals" do
    rt_lengths = [1, 15, 16, 31, 32, 63, 64, 129, 257]

    it "preserves hoisted param/literal operands in dot_widen across all types and mixed_dot" do
      rt_lengths.each do |n|
        u8_in = Bytes.new(n, 0_u8)
        i8_in = Slice(Int8).new(n) { |i| ((i * 13 - 60) % 127).to_i8 }
        u16_in = Slice(UInt16).new(n, 0_u16)
        i16_in = Slice(Int16).new(n, 0_i16)
        u32_in = Slice(UInt32).new(n, 0_u32)
        i32_in = Slice(Int32).new(n, 0_i32)

        exp_mixed_lit = i8_in.sum(0_i64) { |v| 3_i64 * v.to_i64 }
        exp_mixed_param = i8_in.sum(0_i64) { |v| 7_i64 * v.to_i64 }

        lits_backends.each do |backend|
          Test::Literals::Kernels.rt01_dot_u8_ab(u8_in, 3_u8, 5_u8, backend: backend).should eq(15_u64 * n)
          Test::Literals::Kernels.rt01_dot_u8_lits(u8_in, backend: backend).should eq(15_u64 * n)
          Test::Literals::Kernels.rt01_dot_u8_aa(u8_in, 7_u8, backend: backend).should eq(49_u64 * n)
          Test::Literals::Kernels.rt01_dot_i8_ab(i8_in, -3_i8, 5_i8, backend: backend).should eq(-15_i64 * n)
          Test::Literals::Kernels.rt01_dot_u16_ab(u16_in, 11_u16, 13_u16, backend: backend).should eq(143_u64 * n)
          Test::Literals::Kernels.rt01_dot_i16_ab(i16_in, -11_i16, 13_i16, backend: backend).should eq(-143_i64 * n)
          Test::Literals::Kernels.rt01_dot_i16_aa(i16_in, -17_i16, backend: backend).should eq(289_i64 * n)
          Test::Literals::Kernels.rt01_dot_u32_ab(u32_in, 1000_u32, 2000_u32, backend: backend).should eq(2_000_000_u64 * n)
          Test::Literals::Kernels.rt01_dot_i32_ab(i32_in, -1000_i32, 2000_i32, backend: backend).should eq(-2_000_000_i64 * n)
          Test::Literals::Kernels.rt01_dot_mixed_lit(u8_in, i8_in, backend: backend).should eq(exp_mixed_lit)
          Test::Literals::Kernels.rt01_dot_mixed_param(u8_in, i8_in, 7_u8, backend: backend).should eq(exp_mixed_param)
        end

        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            Test::Literals::Kernels.rt01_dot_u8_ab_avx512(u8_in, 3_u8, 5_u8).should eq(15_u64 * n)
            Test::Literals::Kernels.rt01_dot_u8_lits_avx512(u8_in).should eq(15_u64 * n)
            Test::Literals::Kernels.rt01_dot_u8_aa_avx512(u8_in, 7_u8).should eq(49_u64 * n)
            Test::Literals::Kernels.rt01_dot_i8_ab_avx512(i8_in, -3_i8, 5_i8).should eq(-15_i64 * n)
            Test::Literals::Kernels.rt01_dot_u16_ab_avx512(u16_in, 11_u16, 13_u16).should eq(143_u64 * n)
            Test::Literals::Kernels.rt01_dot_i16_ab_avx512(i16_in, -11_i16, 13_i16).should eq(-143_i64 * n)
            Test::Literals::Kernels.rt01_dot_i16_aa_avx512(i16_in, -17_i16).should eq(289_i64 * n)
            Test::Literals::Kernels.rt01_dot_u32_ab_avx512(u32_in, 1000_u32, 2000_u32).should eq(2_000_000_u64 * n)
            Test::Literals::Kernels.rt01_dot_i32_ab_avx512(i32_in, -1000_i32, 2000_i32).should eq(-2_000_000_i64 * n)
            Test::Literals::Kernels.rt01_dot_mixed_lit_avx512(u8_in, i8_in).should eq(exp_mixed_lit)
            Test::Literals::Kernels.rt01_dot_mixed_param_avx512(u8_in, i8_in, 7_u8).should eq(exp_mixed_param)
          end
        {% end %}
      end
    end

    it "preserves hoisted param/literal operands in sum_widen (standalone, shared store, and !widen_vec)" do
      rt_lengths.each do |n|
        u8_in = Bytes.new(n, 0_u8)
        i8_in = Slice(Int8).new(n, 0_i8)
        u16_in = Slice(UInt16).new(n, 0_u16)
        i16_in = Slice(Int16).new(n) { |i| (i % 50).to_i16 }
        u32_in = Slice(UInt32).new(n, 0_u32)
        i32_in = Slice(Int32).new(n) { |i| (i % 50).to_i32 }

        lits_backends.each do |backend|
          Test::Literals::Kernels.rt02_sum_u8_a(u8_in, 40_u8, backend: backend).should eq(40_u64 * n)
          Test::Literals::Kernels.rt02_sum_u8_lit(u8_in, backend: backend).should eq(40_u64 * n)

          d_u8 = Bytes.new(n, 0_u8)
          Test::Literals::Kernels.rt02_sum_u8_shared(d_u8, u8_in, 41_u8, backend: backend).should eq(41_u64 * n)
          d_u8.all? { |v| v == 41_u8 }.should be_true

          d_i8 = Slice(Int8).new(n, 0_i8)
          Test::Literals::Kernels.rt02_sum_i8_shared(d_i8, i8_in, -19_i8, backend: backend).should eq(-19_i64 * n)
          d_i8.all? { |v| v == -19_i8 }.should be_true

          d_u16 = Slice(UInt16).new(n, 0_u16)
          Test::Literals::Kernels.rt02_sum_u16_shared(d_u16, u16_in, 500_u16, backend: backend).should eq(500_u64 * n)
          d_u16.all? { |v| v == 500_u16 }.should be_true

          d_i16 = Slice(Int16).new(n, 0_i16)
          Test::Literals::Kernels.rt02_sum_i16_shared(d_i16, i16_in, -500_i16, backend: backend).should eq(-500_i64 * n)
          d_i16.all? { |v| v == -500_i16 }.should be_true

          d_u32 = Slice(UInt32).new(n, 0_u32)
          Test::Literals::Kernels.rt02_sum_u32_shared(d_u32, u32_in, 100_000_u32, backend: backend).should eq(100_000_u64 * n)
          d_u32.all? { |v| v == 100_000_u32 }.should be_true

          d_i32 = Slice(Int32).new(n, 0_i32)
          Test::Literals::Kernels.rt02_sum_i32_shared(d_i32, i32_in, -100_000_i32, backend: backend).should eq(-100_000_i64 * n)
          d_i32.all? { |v| v == -100_000_i32 }.should be_true

          d_hp16 = Slice(Int16).new(n, 0_i16)
          Test::Literals::Kernels.rt02_sum_i16_high_pressure(d_hp16, i16_in, -37_i16, 1_i16, 2_i16, 3_i16, 4_i16, 5_i16, 6_i16, 7_i16, 8_i16, backend: backend).should eq(-37_i64 * n)

          d_hp32 = Slice(Int32).new(n, 0_i32)
          Test::Literals::Kernels.rt02_sum_i32_high_pressure(d_hp32, i32_in, -37_i32, 1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32, backend: backend).should eq(-37_i64 * n)
        end

        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            d_i16 = Slice(Int16).new(n, 0_i16)
            Test::Literals::Kernels.rt02_sum_i16_shared_avx512(d_i16, i16_in, -500_i16).should eq(-500_i64 * n)
            d_i16.all? { |v| v == -500_i16 }.should be_true

            d_i32 = Slice(Int32).new(n, 0_i32)
            Test::Literals::Kernels.rt02_sum_i32_shared_avx512(d_i32, i32_in, -100_000_i32).should eq(-100_000_i64 * n)
            d_i32.all? { |v| v == -100_000_i32 }.should be_true
          end
        {% end %}
      end
    end

    it "preserves hoisted param/literal operands in plain SSE2 min_reduce and max_reduce across all types" do
      rt_lengths.each do |n|
        u8_in = Bytes.new(n, 0_u8)
        i8_in = Slice(Int8).new(n, 0_i8)
        u16_in = Slice(UInt16).new(n, 0_u16)
        i16_in = Slice(Int16).new(n, 0_i16)
        u32_in = Slice(UInt32).new(n, 0_u32)
        i32_in = Slice(Int32).new(n, 0_i32)

        lits_backends.each do |backend|
          Test::Literals::Kernels.rt03_min_u8_a(u8_in, 77_u8, backend: backend).should eq(77_u8)
          Test::Literals::Kernels.rt03_max_u8_lit(u8_in, backend: backend).should eq(40_u8)

          d_i8 = Slice(Int8).new(n, 0_i8)
          Test::Literals::Kernels.rt03_min_i8_shared(d_i8, i8_in, -42_i8, backend: backend).should eq(-42_i8)
          d_i8.all? { |v| v == -42_i8 }.should be_true
          Test::Literals::Kernels.rt03_max_i8_lit(i8_in, backend: backend).should eq(40_i8)

          d_u16 = Slice(UInt16).new(n, 0_u16)
          Test::Literals::Kernels.rt03_min_u16_shared(d_u16, u16_in, 40_000_u16, backend: backend).should eq(40_000_u16)
          d_u16.all? { |v| v == 40_000_u16 }.should be_true
          Test::Literals::Kernels.rt03_max_u16_lit(u16_in, backend: backend).should eq(40_u16)

          Test::Literals::Kernels.rt03_min_i16_a(i16_in, -1234_i16, backend: backend).should eq(-1234_i16)

          d_u32 = Slice(UInt32).new(n, 0_u32)
          Test::Literals::Kernels.rt03_min_u32_shared(d_u32, u32_in, 3_000_000_000_u32, backend: backend).should eq(3_000_000_000_u32)
          d_u32.all? { |v| v == 3_000_000_000_u32 }.should be_true
          Test::Literals::Kernels.rt03_max_u32_lit(u32_in, backend: backend).should eq(40_u32)

          d_i32 = Slice(Int32).new(n, 0_i32)
          Test::Literals::Kernels.rt03_min_i32_shared(d_i32, i32_in, -123_456_i32, backend: backend).should eq(-123_456_i32)
          d_i32.all? { |v| v == -123_456_i32 }.should be_true
          Test::Literals::Kernels.rt03_max_i32_lit(i32_in, backend: backend).should eq(40_i32)
        end
      end
    end
  end
end
