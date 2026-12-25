require "./spec-helper"
require "../src/SIMD/compiler"
require "file_utils"

# The DSL ops bit_and_not, neg_wrap and abs_wrap, and mask_xor in float
# graphs (floating-point-kernel-compiler).
module Test::Core::Kernels
  # --- bit_and_not (a & ~b, non-commutative) across the 8- to 32-bit integer types ---
  SIMD::Kernel::Compiler.compile_family :u8_bit_and_not,
    params: {dst: Bytes, input: Bytes, src_b: Bytes},
    masked_tail: 1,
    private_kernels: false do
    a = load(:input)
    b = load(:src_b)
    r = bit_and_not(a, b)
    store(:dst, r)
  end

  SIMD::Kernel::Compiler.compile_family :u8_bit_and_not_scalar_lit,
    params: {dst: Bytes, input: Bytes, mask: UInt8},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    a = bit_and_not(x, :mask)
    b = bit_and_not(a, 0x0F)
    c = bit_and_not(:mask, x)
    d = bit_or(b, c)
    store(:dst, d)
  end

  SIMD::Kernel::Compiler.compile_family :i8_bit_and_not,
    params: {dst: Slice(Int8), input: Slice(Int8), src_b: Slice(Int8)},
    masked_tail: 1,
    private_kernels: false do
    a = load(:input)
    b = load(:src_b)
    r = bit_and_not(a, b)
    store(:dst, r)
  end

  SIMD::Kernel::Compiler.compile_family :u16_bit_and_not,
    params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)},
    masked_tail: 1,
    private_kernels: false do
    a = load(:input)
    b = load(:src_b)
    r = bit_and_not(a, b)
    store(:dst, r)
  end

  SIMD::Kernel::Compiler.compile_family :i16_bit_and_not,
    params: {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16)},
    masked_tail: 1,
    private_kernels: false do
    a = load(:input)
    b = load(:src_b)
    r = bit_and_not(a, b)
    store(:dst, r)
  end

  SIMD::Kernel::Compiler.compile_family :u32_bit_and_not,
    params: {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32)},
    masked_tail: 1,
    private_kernels: false do
    a = load(:input)
    b = load(:src_b)
    r = bit_and_not(a, b)
    store(:dst, r)
  end

  SIMD::Kernel::Compiler.compile_family :i32_bit_and_not,
    params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)},
    masked_tail: 1,
    private_kernels: false do
    a = load(:input)
    b = load(:src_b)
    r = bit_and_not(a, b)
    store(:dst, r)
  end

  # Reuse stress: both inputs stay live across bit_and_not, and self-operand bit_and_not(a, a)
  SIMD::Kernel::Compiler.compile_family :u8_bit_and_not_live,
    params: {dst: Bytes, input: Bytes, src_b: Bytes} do
    a = load(:input)
    b = load(:src_b)
    ab = bit_and_not(a, b)
    ba = bit_and_not(b, a)
    z = bit_and_not(a, a)
    r1 = bit_or(ab, ba)
    r2 = bit_xor(r1, z)
    store(:dst, r2)
  end

  # --- neg_wrap (0 &- a) across the 8- to 32-bit integer types ---
  SIMD::Kernel::Compiler.compile_family :u8_neg_wrap,
    params: {dst: Bytes, input: Bytes},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    y = neg_wrap(x)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :i8_neg_wrap,
    params: {dst: Slice(Int8), input: Slice(Int8)},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    y = neg_wrap(x)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :u16_neg_wrap,
    params: {dst: Slice(UInt16), input: Slice(UInt16)},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    y = neg_wrap(x)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :i16_neg_wrap,
    params: {dst: Slice(Int16), input: Slice(Int16)},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    y = neg_wrap(x)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :u32_neg_wrap,
    params: {dst: Slice(UInt32), input: Slice(UInt32)},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    y = neg_wrap(x)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :i32_neg_wrap,
    params: {dst: Slice(Int32), input: Slice(Int32)},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    y = neg_wrap(x)
    store(:dst, y)
  end

  # Involution identity neg_wrap(neg_wrap(x)) -> x and scalar/literal input
  SIMD::Kernel::Compiler.compile_family :i16_neg_wrap_identity_and_scalar,
    params: {dst: Slice(Int16), input: Slice(Int16), bias: Int16} do
    x = load(:input)
    n1 = neg_wrap(x)
    n2 = neg_wrap(n1)
    nb = neg_wrap(:bias)
    nl = neg_wrap(-7)
    s1 = add_wrap(n2, nb)
    s2 = add_wrap(s1, nl)
    store(:dst, s2)
  end

  # --- abs_wrap (signed only: Int8, Int16, Int32 and Int64) ---
  SIMD::Kernel::Compiler.compile_family :i8_abs_wrap,
    params: {dst: Slice(Int8), input: Slice(Int8)},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    y = abs_wrap(x)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :i16_abs_wrap,
    params: {dst: Slice(Int16), input: Slice(Int16)},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    y = abs_wrap(x)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :i32_abs_wrap,
    params: {dst: Slice(Int32), input: Slice(Int32)},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    y = abs_wrap(x)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :i64_abs_wrap,
    params: {dst: Slice(Int64), input: Slice(Int64)},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    y = abs_wrap(x)
    store(:dst, y)
  end

  # Idempotence identity abs_wrap(abs_wrap(x)) -> abs_wrap(x) + scalar/literal
  SIMD::Kernel::Compiler.compile_family :i8_abs_wrap_idem_scalar,
    params: {dst: Slice(Int8), input: Slice(Int8), k: Int8} do
    x = load(:input)
    a1 = abs_wrap(x)
    a2 = abs_wrap(a1)
    ak = abs_wrap(:k)
    al = abs_wrap(-128)
    s1 = add_wrap(a2, ak)
    s2 = bit_xor(s1, al)
    store(:dst, s2)
  end

  # --- mask_xor in floating-point-kernel-compiler (Float32 and Float64) ---
  SIMD::Kernel::Compiler.compile_family :f32_mask_xor_choose,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)},
    masked_tail: 1,
    private_kernels: false do
    a = load(:input)
    b = load(:src_b)
    m1 = cmp_gt_float(a, 0.0)
    m2 = cmp_gt_float(b, 0.0)
    mx = mask_xor(m1, m2)
    res = choose(mx, a, b)
    store(:dst, res)
  end

  SIMD::Kernel::Compiler.compile_family :f32_mask_xor_count,
    params: {input: Slice(Float32), src_b: Slice(Float32)},
    masked_tail: 1 do
    a = load(:input)
    b = load(:src_b)
    m1 = cmp_lt_float(a, 10.0)
    m2 = cmp_ge_float(b, 5.0)
    mx1 = mask_xor(m1, m2)
    mx2 = mask_xor(m2, m1)
    both = mask_and(mx1, mx2)
    count_match(both)
  end

  SIMD::Kernel::Compiler.compile_family :f64_mask_xor_choose,
    params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64)},
    masked_tail: 1,
    private_kernels: false do
    a = load(:input)
    b = load(:src_b)
    m1 = cmp_ge_float(a, 0.0)
    m2 = cmp_le_float(b, 0.0)
    mx = mask_xor(m1, m2)
    res = choose(mx, 1.0, -1.0)
    store(:dst, res)
  end

  SIMD::Kernel::Compiler.compile_family :f64_mask_xor_count,
    params: {input: Slice(Float64), src_b: Slice(Float64)},
    masked_tail: 1 do
    a = load(:input)
    b = load(:src_b)
    m1 = cmp_eq_float(a, b)
    m2 = cmp_gt_float(a, 0.0)
    mx = mask_xor(m1, m2)
    count_match(mx)
  end
end

private module Probe
  REPO_ROOT = File.expand_path("..", __DIR__)
  SRC_PATH  = File.join(REPO_ROOT, "src")

  def self.tmp_dir : String
    base = ENV["TMPDIR"]? || Dir.tempdir
    dir = File.join(base, "core_probes_#{Process.pid}")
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

private def core_backends : Array(SIMD::Backend)
  list = [SIMD::Backend::Scalar]
  list << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
  list << SIMD::Backend::AVX2 if SIMD::CPU.supported?(SIMD::Backend::AVX2)
  list << SIMD::Backend::Auto
  list
end

private CORE_LENGTHS = [0, 1, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129]

describe "bit_and_not, neg_wrap, abs_wrap and float mask_xor" do
  describe "bit_and_not(a, b) = a & ~b" do
    it "computes non-commutative a & ~b accurately for UInt8 across all tiers" do
      CORE_LENGTHS.each do |n|
        a = Bytes.new(n) { |i| ((i * 37 + 13) & 0xFF).to_u8 }
        b = Bytes.new(n) { |i| ((i * 53 + 7) & 0xFF).to_u8 }
        expected = Bytes.new(n) { |i| a[i] & ~b[i] }
        core_backends.each do |backend|
          dst = Bytes.new(n, 0xCC_u8)
          Test::Core::Kernels.u8_bit_and_not(dst, a, b, backend: backend)
          dst.should eq(expected)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            dst = Bytes.new(n, 0xCC_u8)
            Test::Core::Kernels.u8_bit_and_not_avx512(dst, a, b)
            dst.should eq(expected)
          end
        {% end %}
      end
    end

    it "verifies bit_and_not non-commutativity, live reuse, runtime scalars, and literals" do
      CORE_LENGTHS.each do |n|
        a = Bytes.new(n) { |i| ((i * 19 + 0xA5) & 0xFF).to_u8 }
        b = Bytes.new(n) { |i| ((i * 29 + 0x3C) & 0xFF).to_u8 }
        exp_live = Bytes.new(n) { |i| (a[i] & ~b[i]) | (b[i] & ~a[i]) }
        mask = 0x5A_u8
        exp_scalar = Bytes.new(n) { |i| ((a[i] & ~mask) & ~0x0F_u8) | (mask & ~a[i]) }
        core_backends.each do |backend|
          d1 = Bytes.new(n, 0xEE_u8)
          Test::Core::Kernels.u8_bit_and_not_live(d1, a, b, backend: backend)
          d1.should eq(exp_live)

          d2 = Bytes.new(n, 0xEE_u8)
          Test::Core::Kernels.u8_bit_and_not_scalar_lit(d2, a, mask, backend: backend)
          d2.should eq(exp_scalar)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            d2 = Bytes.new(n, 0xEE_u8)
            Test::Core::Kernels.u8_bit_and_not_scalar_lit_avx512(d2, a, mask)
            d2.should eq(exp_scalar)
          end
        {% end %}
      end
    end

    it "computes bit_and_not accurately for Int8, UInt16, Int16, UInt32, Int32 across all tiers" do
      CORE_LENGTHS.each do |n|
        # Int8
        a_i8 = Slice(Int8).new(n) { |i| ((i * 23 - 100) & 0xFF).to_i8! }
        b_i8 = Slice(Int8).new(n) { |i| ((i * 41 + 17) & 0xFF).to_i8! }
        exp_i8 = Slice(Int8).new(n) { |i| a_i8[i] & ~b_i8[i] }
        # UInt16
        a_u16 = Slice(UInt16).new(n) { |i| ((i * 1021 + 33) & 0xFFFF).to_u16 }
        b_u16 = Slice(UInt16).new(n) { |i| ((i * 2053 + 77) & 0xFFFF).to_u16 }
        exp_u16 = Slice(UInt16).new(n) { |i| a_u16[i] & ~b_u16[i] }
        # Int16
        a_i16 = Slice(Int16).new(n) { |i| ((i * 1301 - 20000) & 0xFFFF).to_i16! }
        b_i16 = Slice(Int16).new(n) { |i| ((i * 3109 + 500) & 0xFFFF).to_i16! }
        exp_i16 = Slice(Int16).new(n) { |i| a_i16[i] & ~b_i16[i] }
        # UInt32
        a_u32 = Slice(UInt32).new(n) { |i| (i.to_u32 &* 0x9E3779B1_u32) ^ 0xF0F00F0F_u32 }
        b_u32 = Slice(UInt32).new(n) { |i| (i.to_u32 &* 0x85EBCA77_u32) ^ 0x0FF0F00F_u32 }
        exp_u32 = Slice(UInt32).new(n) { |i| a_u32[i] & ~b_u32[i] }
        # Int32
        a_i32 = Slice(Int32).new(n) { |i| a_u32[i].to_i32! }
        b_i32 = Slice(Int32).new(n) { |i| b_u32[i].to_i32! }
        exp_i32 = Slice(Int32).new(n) { |i| a_i32[i] & ~b_i32[i] }

        core_backends.each do |backend|
          d_i8 = Slice(Int8).new(n)
          Test::Core::Kernels.i8_bit_and_not(d_i8, a_i8, b_i8, backend: backend)
          d_i8.should eq(exp_i8)

          d_u16 = Slice(UInt16).new(n)
          Test::Core::Kernels.u16_bit_and_not(d_u16, a_u16, b_u16, backend: backend)
          d_u16.should eq(exp_u16)

          d_i16 = Slice(Int16).new(n)
          Test::Core::Kernels.i16_bit_and_not(d_i16, a_i16, b_i16, backend: backend)
          d_i16.should eq(exp_i16)

          d_u32 = Slice(UInt32).new(n)
          Test::Core::Kernels.u32_bit_and_not(d_u32, a_u32, b_u32, backend: backend)
          d_u32.should eq(exp_u32)

          d_i32 = Slice(Int32).new(n)
          Test::Core::Kernels.i32_bit_and_not(d_i32, a_i32, b_i32, backend: backend)
          d_i32.should eq(exp_i32)
        end

        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            d_i8 = Slice(Int8).new(n)
            Test::Core::Kernels.i8_bit_and_not_avx512(d_i8, a_i8, b_i8)
            d_i8.should eq(exp_i8)

            d_u16 = Slice(UInt16).new(n)
            Test::Core::Kernels.u16_bit_and_not_avx512(d_u16, a_u16, b_u16)
            d_u16.should eq(exp_u16)

            d_i16 = Slice(Int16).new(n)
            Test::Core::Kernels.i16_bit_and_not_avx512(d_i16, a_i16, b_i16)
            d_i16.should eq(exp_i16)

            d_u32 = Slice(UInt32).new(n)
            Test::Core::Kernels.u32_bit_and_not_avx512(d_u32, a_u32, b_u32)
            d_u32.should eq(exp_u32)

            d_i32 = Slice(Int32).new(n)
            Test::Core::Kernels.i32_bit_and_not_avx512(d_i32, a_i32, b_i32)
            d_i32.should eq(exp_i32)
          end
        {% end %}
      end
    end
  end

  describe "neg_wrap(a) = 0 &- a" do
    it "computes two's-complement wrapping negation on the 8- to 32-bit integer types including MIN values" do
      CORE_LENGTHS.each do |n|
        in_u8 = Bytes.new(n) { |i| i == 0 ? 0_u8 : (i == 1 ? 128_u8 : (i == 2 ? 255_u8 : ((i * 29) & 0xFF).to_u8)) }
        exp_u8 = Bytes.new(n) { |i| 0_u8 &- in_u8[i] }

        in_i8 = Slice(Int8).new(n) { |i| i == 0 ? Int8::MIN : (i == 1 ? Int8::MAX : (i == 2 ? 0_i8 : (i == 3 ? -1_i8 : ((i * 31 - 64) & 0xFF).to_i8!))) }
        exp_i8 = Slice(Int8).new(n) { |i| 0_i8 &- in_i8[i] }

        in_u16 = Slice(UInt16).new(n) { |i| i == 0 ? 0_u16 : (i == 1 ? 0x8000_u16 : (i == 2 ? UInt16::MAX : ((i * 701) & 0xFFFF).to_u16)) }
        exp_u16 = Slice(UInt16).new(n) { |i| 0_u16 &- in_u16[i] }

        in_i16 = Slice(Int16).new(n) { |i| i == 0 ? Int16::MIN : (i == 1 ? Int16::MAX : (i == 2 ? 0_i16 : (i == 3 ? -1_i16 : ((i * 997 - 16000) & 0xFFFF).to_i16!))) }
        exp_i16 = Slice(Int16).new(n) { |i| 0_i16 &- in_i16[i] }

        in_u32 = Slice(UInt32).new(n) { |i| i == 0 ? 0_u32 : (i == 1 ? 0x80000000_u32 : (i == 2 ? UInt32::MAX : (i.to_u32 &* 0x1234567_u32))) }
        exp_u32 = Slice(UInt32).new(n) { |i| 0_u32 &- in_u32[i] }

        in_i32 = Slice(Int32).new(n) { |i| i == 0 ? Int32::MIN : (i == 1 ? Int32::MAX : (i == 2 ? 0_i32 : (i == 3 ? -1_i32 : (i.to_u32 &* 0x9E3779B9_u32).to_i32!))) }
        exp_i32 = Slice(Int32).new(n) { |i| 0_i32 &- in_i32[i] }

        core_backends.each do |backend|
          d_u8 = Bytes.new(n)
          Test::Core::Kernels.u8_neg_wrap(d_u8, in_u8, backend: backend)
          d_u8.should eq(exp_u8)

          d_i8 = Slice(Int8).new(n)
          Test::Core::Kernels.i8_neg_wrap(d_i8, in_i8, backend: backend)
          d_i8.should eq(exp_i8)
          d_i8[0].should eq(Int8::MIN) if n > 0

          d_u16 = Slice(UInt16).new(n)
          Test::Core::Kernels.u16_neg_wrap(d_u16, in_u16, backend: backend)
          d_u16.should eq(exp_u16)

          d_i16 = Slice(Int16).new(n)
          Test::Core::Kernels.i16_neg_wrap(d_i16, in_i16, backend: backend)
          d_i16.should eq(exp_i16)
          d_i16[0].should eq(Int16::MIN) if n > 0

          d_u32 = Slice(UInt32).new(n)
          Test::Core::Kernels.u32_neg_wrap(d_u32, in_u32, backend: backend)
          d_u32.should eq(exp_u32)

          d_i32 = Slice(Int32).new(n)
          Test::Core::Kernels.i32_neg_wrap(d_i32, in_i32, backend: backend)
          d_i32.should eq(exp_i32)
          d_i32[0].should eq(Int32::MIN) if n > 0
        end

        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            d_u8 = Bytes.new(n)
            Test::Core::Kernels.u8_neg_wrap_avx512(d_u8, in_u8)
            d_u8.should eq(exp_u8)

            d_i8 = Slice(Int8).new(n)
            Test::Core::Kernels.i8_neg_wrap_avx512(d_i8, in_i8)
            d_i8.should eq(exp_i8)

            d_u16 = Slice(UInt16).new(n)
            Test::Core::Kernels.u16_neg_wrap_avx512(d_u16, in_u16)
            d_u16.should eq(exp_u16)

            d_i16 = Slice(Int16).new(n)
            Test::Core::Kernels.i16_neg_wrap_avx512(d_i16, in_i16)
            d_i16.should eq(exp_i16)

            d_u32 = Slice(UInt32).new(n)
            Test::Core::Kernels.u32_neg_wrap_avx512(d_u32, in_u32)
            d_u32.should eq(exp_u32)

            d_i32 = Slice(Int32).new(n)
            Test::Core::Kernels.i32_neg_wrap_avx512(d_i32, in_i32)
            d_i32.should eq(exp_i32)
          end
        {% end %}
      end
    end

    it "handles neg_wrap(neg_wrap(x)) identity, runtime scalar, and literal inputs" do
      n = 65
      input = Slice(Int16).new(n) { |i| i == 0 ? Int16::MIN : (i * 111 - 500).to_i16! }
      bias = Int16::MIN
      expected = Slice(Int16).new(n) { |i| input[i] &+ (0_i16 &- bias) &+ 7_i16 }
      core_backends.each do |backend|
        dst = Slice(Int16).new(n)
        Test::Core::Kernels.i16_neg_wrap_identity_and_scalar(dst, input, bias, backend: backend)
        dst.should eq(expected)
      end
    end
  end

  describe "abs_wrap(a) (signed Int8, Int16, Int32, Int64)" do
    it "computes wrapping abs accurately including MIN->MIN across Scalar, SSE2, SSE4.1, AVX2, AVX-512" do
      CORE_LENGTHS.each do |n|
        in_i8 = Slice(Int8).new(n) { |i| i == 0 ? Int8::MIN : (i == 1 ? Int8::MAX : (i == 2 ? 0_i8 : (i == 3 ? -1_i8 : (i == 4 ? 1_i8 : ((i * 37 - 128) & 0xFF).to_i8!)))) }
        exp_i8 = Slice(Int8).new(n) { |i| v = in_i8[i]; v < 0 ? (0_i8 &- v) : v }

        in_i16 = Slice(Int16).new(n) { |i| i == 0 ? Int16::MIN : (i == 1 ? Int16::MAX : (i == 2 ? 0_i16 : (i == 3 ? -1_i16 : (i == 4 ? 1_i16 : ((i * 1009 - 32000) & 0xFFFF).to_i16!)))) }
        exp_i16 = Slice(Int16).new(n) { |i| v = in_i16[i]; v < 0 ? (0_i16 &- v) : v }

        in_i32 = Slice(Int32).new(n) { |i| i == 0 ? Int32::MIN : (i == 1 ? Int32::MAX : (i == 2 ? 0_i32 : (i == 3 ? -1_i32 : (i == 4 ? 1_i32 : (i.to_u32 &* 0x9E3779B9_u32).to_i32!)))) }
        exp_i32 = Slice(Int32).new(n) { |i| v = in_i32[i]; v < 0 ? (0_i32 &- v) : v }

        # MIN, MAX, 0, -1, 1, MIN + 1, then values whose upper 32 bits differ in
        # sign from the lower 32 (a 32-bit sign test would get them wrong).
        in_i64 = Slice(Int64).new(n) { |i| i == 0 ? Int64::MIN : (i == 1 ? Int64::MAX : (i == 2 ? 0_i64 : (i == 3 ? -1_i64 : (i == 4 ? 1_i64 : (i == 5 ? Int64::MIN + 1 : (i.to_u64 &* 0x9E3779B97F4A7C15_u64).to_i64!))))) }
        exp_i64 = Slice(Int64).new(n) { |i| v = in_i64[i]; v < 0 ? (0_i64 &- v) : v }

        core_backends.each do |backend|
          d_i8 = Slice(Int8).new(n)
          Test::Core::Kernels.i8_abs_wrap(d_i8, in_i8, backend: backend)
          d_i8.should eq(exp_i8)
          d_i8[0].should eq(Int8::MIN) if n > 0

          d_i16 = Slice(Int16).new(n)
          Test::Core::Kernels.i16_abs_wrap(d_i16, in_i16, backend: backend)
          d_i16.should eq(exp_i16)
          d_i16[0].should eq(Int16::MIN) if n > 0

          d_i32 = Slice(Int32).new(n)
          Test::Core::Kernels.i32_abs_wrap(d_i32, in_i32, backend: backend)
          d_i32.should eq(exp_i32)
          d_i32[0].should eq(Int32::MIN) if n > 0

          d_i64 = Slice(Int64).new(n)
          Test::Core::Kernels.i64_abs_wrap(d_i64, in_i64, backend: backend)
          d_i64.should eq(exp_i64)
          d_i64[0].should eq(Int64::MIN) if n > 0
        end

        {% if flag?(:x86_64) %}
          if SIMD::CPU.sse41?
            d_i8 = Slice(Int8).new(n)
            Test::Core::Kernels.i8_abs_wrap_sse41(d_i8, in_i8)
            d_i8.should eq(exp_i8)

            d_i16 = Slice(Int16).new(n)
            Test::Core::Kernels.i16_abs_wrap_sse41(d_i16, in_i16)
            d_i16.should eq(exp_i16)

            d_i32 = Slice(Int32).new(n)
            Test::Core::Kernels.i32_abs_wrap_sse41(d_i32, in_i32)
            d_i32.should eq(exp_i32)
          end
        {% end %}

        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            d_i8 = Slice(Int8).new(n)
            Test::Core::Kernels.i8_abs_wrap_avx512(d_i8, in_i8)
            d_i8.should eq(exp_i8)

            d_i16 = Slice(Int16).new(n)
            Test::Core::Kernels.i16_abs_wrap_avx512(d_i16, in_i16)
            d_i16.should eq(exp_i16)

            d_i32 = Slice(Int32).new(n)
            Test::Core::Kernels.i32_abs_wrap_avx512(d_i32, in_i32)
            d_i32.should eq(exp_i32)

            d_i64 = Slice(Int64).new(n)
            Test::Core::Kernels.i64_abs_wrap_avx512(d_i64, in_i64)
            d_i64.should eq(exp_i64)
          end
        {% end %}
      end
    end

    it "handles abs_wrap(abs_wrap(x)) idempotence, runtime scalar, and literal inputs" do
      n = 65
      input = Slice(Int8).new(n) { |i| i == 0 ? Int8::MIN : ((i * 19 - 60) & 0xFF).to_i8! }
      k = -42_i8
      expected = Slice(Int8).new(n) do |i|
        v = input[i] < 0 ? (0_i8 &- input[i]) : input[i]
        (v &+ 42_i8) ^ Int8::MIN
      end
      core_backends.each do |backend|
        dst = Slice(Int8).new(n)
        Test::Core::Kernels.i8_abs_wrap_idem_scalar(dst, input, k, backend: backend)
        dst.should eq(expected)
      end
    end

    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "rejects unsigned element_types (UInt8, UInt16, UInt32) at compile time" do
        [
          {"u8", "Bytes", "UInt8"},
          {"u16", "Slice(UInt16)", "UInt16"},
          {"u32", "Slice(UInt32)", "UInt32"},
        ].each do |tag, slice_t, elem_t|
          code, err = Probe.compile_fail("abs_unsigned_#{tag}", <<-CR)
          module Unsigned::Absolute
            SIMD::Kernel::Compiler.compile :k, :sse2,
              params: {dst: #{slice_t}, input: #{slice_t}},
              element_type: #{elem_t} do
              x = load(:input)
              y = abs_wrap(x)
              store(:dst, y)
            end
          end
        CR
          code.should_not eq(0)
          err.should contain("SIMD kernel: abs_wrap requires Int8, Int16, Int32 or Int64 element_type")
        end
      end
    end
  end

  describe "mask_xor in floating-point-kernel-compiler" do
    it "computes Float32 mask_xor in choose and count_match across all tiers including NaN" do
      CORE_LENGTHS.each do |n|
        a = Slice(Float32).new(n) do |i|
          case i % 7
          when 0 then -5.0_f32
          when 1 then 0.0_f32
          when 2 then 3.5_f32
          when 3 then 12.0_f32
          when 4 then Float32::NAN
          when 5 then -0.0_f32
          else        7.25_f32
          end
        end
        b = Slice(Float32).new(n) do |i|
          case i % 5
          when 0 then 6.0_f32
          when 1 then -2.0_f32
          when 2 then 5.0_f32
          when 3 then Float32::NAN
          else        1.5_f32
          end
        end

        exp_choose = Slice(Float32).new(n) { |i| ((a[i] > 0.0_f32) ^ (b[i] > 0.0_f32)) ? a[i] : b[i] }
        exp_count = (0...n).count { |i| (a[i] < 10.0_f32) ^ (b[i] >= 5.0_f32) }

        core_backends.each do |backend|
          dst = Slice(Float32).new(n, 0.0_f32)
          Test::Core::Kernels.f32_mask_xor_choose(dst, a, b, backend: backend)
          n.times do |i|
            if exp_choose[i].nan?
              dst[i].nan?.should be_true
            else
              dst[i].unsafe_as(UInt32).should eq(exp_choose[i].unsafe_as(UInt32))
            end
          end

          Test::Core::Kernels.f32_mask_xor_count(a, b, backend: backend).should eq(exp_count)
        end

        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            dst = Slice(Float32).new(n, 0.0_f32)
            Test::Core::Kernels.f32_mask_xor_choose_avx512(dst, a, b)
            n.times do |i|
              if exp_choose[i].nan?
                dst[i].nan?.should be_true
              else
                dst[i].unsafe_as(UInt32).should eq(exp_choose[i].unsafe_as(UInt32))
              end
            end
          end
        {% end %}
      end
    end

    it "computes Float64 mask_xor in choose and count_match across all tiers including NaN" do
      CORE_LENGTHS.each do |n|
        a = Slice(Float64).new(n) do |i|
          case i % 6
          when 0 then -3.0
          when 1 then 0.0
          when 2 then 4.5
          when 3 then Float64::NAN
          when 4 then -0.0
          else        9.0
          end
        end
        b = Slice(Float64).new(n) do |i|
          case i % 4
          when 0 then -3.0
          when 1 then 4.5
          when 2 then 0.0
          else        Float64::NAN
          end
        end

        exp_choose = Slice(Float64).new(n) { |i| ((a[i] >= 0.0) ^ (b[i] <= 0.0)) ? 1.0 : -1.0 }
        exp_count = (0...n).count { |i| (a[i] == b[i]) ^ (a[i] > 0.0) }

        core_backends.each do |backend|
          dst = Slice(Float64).new(n, 0.0)
          Test::Core::Kernels.f64_mask_xor_choose(dst, a, b, backend: backend)
          dst.should eq(exp_choose)

          Test::Core::Kernels.f64_mask_xor_count(a, b, backend: backend).should eq(exp_count)
        end

        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            dst = Slice(Float64).new(n, 0.0)
            Test::Core::Kernels.f64_mask_xor_choose_avx512(dst, a, b)
            dst.should eq(exp_choose)
          end
        {% end %}
      end
    end
  end

  describe "AArch64 NEON cross-compile for bit_and_not, neg_wrap, abs_wrap" do
    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "emits legal NEON bic, neg, and abs instructions" do
        pending!("targeting AArch64 needs LLVM 16") unless Test::Compilation::AARCH64_TARGET
        dir = Probe.tmp_dir
        src = File.join(dir, "core-NEON-cross.cr")
        out_obj = File.join(dir, "core-NEON-cross")
        File.write(src, <<-CR)
        require "SIMD/compiler"

        module Example::NEON
          SIMD::Kernel::Compiler.compile :u8_bic, :neon,
            params: {dst: Bytes, input: Bytes, src_b: Bytes} do
            a = load(:input)
            b = load(:src_b)
            r = bit_and_not(a, b)
            store(:dst, r)
          end

          SIMD::Kernel::Compiler.compile :i16_neg, :neon,
            params: {dst: Slice(Int16), input: Slice(Int16)},
            element_type: Int16 do
            x = load(:input)
            y = neg_wrap(x)
            store(:dst, y)
          end

          SIMD::Kernel::Compiler.compile :i32_abs, :neon,
            params: {dst: Slice(Int32), input: Slice(Int32)},
            element_type: Int32 do
            x = load(:input)
            y = abs_wrap(x)
            store(:dst, y)
          end
        end

        d8 = Bytes.new(32)
        Example::NEON.u8_bic(d8, Bytes.new(32), Bytes.new(32))
        d16 = Slice(Int16).new(16)
        Example::NEON.i16_neg(d16, Slice(Int16).new(16))
        d32 = Slice(Int32).new(8)
        Example::NEON.i32_abs(d32, Slice(Int32).new(8))
      CR

        stdout = IO::Memory.new
        stderr = IO::Memory.new
        status = Process.run(
          "crystal",
          # -Dgc_none keeps the cross-compile from requiring gc/boehm, whose
          # compile-time pkg-config call fails on a Windows host; the emitted
          # kernels are the same.
          ["build", "--cross-compile", "--target", "aarch64-unknown-linux-gnu", "-Dgc_none", "--release", "--emit", "asm", "-o", out_obj, src],
          env: Probe.crystal_env,
          output: stdout,
          error: stderr
        )
        status.exit_code.should eq(0), "NEON cross-compile failed: #{stderr}"
        asm_text = File.read("#{out_obj}.s")
        asm_text.should contain("bic")
        asm_text.should contain("neg")
        asm_text.should contain("abs")
      end
    end
  end
end
