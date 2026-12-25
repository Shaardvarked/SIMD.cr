require "./spec-helper"
require "../src/SIMD/compiler"
require "file_utils"

# DSL expression sugar and the Hash-IR front end, with post-store ordering checks
# (15-desugar.crfrag + 18-scan.crfrag) and float ^ lowered to mask_xor.
module Test::Sugar::Kernels
  # --- Integer expression sugar: ASCII digit filter + auto-fused bit_and_not + nested choose ---
  SIMD::Kernel::Compiler.compile_family :u8_ascii_clean,
    params: {dst: Bytes, input: Bytes, mask: UInt8},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    in_digit = (x >= '0') & (x <= '9')
    masked = x & ~:mask
    store(:dst, choose(in_digit, x &- 48, masked))
  end

  # Auto-fusion symmetry: a & ~b, ~a & b, and a & ~(b | c)
  SIMD::Kernel::Compiler.compile_family :u8_and_not_fusion,
    params: {dst: Bytes, input: Bytes, src_b: Bytes, src_c: Bytes},
    masked_tail: 1 do
    a = load(:input)
    b = load(:src_b)
    c = load(:src_c)
    r1 = a & ~b
    r2 = ~a & b
    r3 = a & ~(b | c)
    store(:dst, (r1 | r2) ^ r3)
  end

  # Mask sugar: !m, ~m, m1 & ~m2, ~m1 & m2, m1 & !m2, !m1 & m2, m1 | m2, m1 ^ m2
  SIMD::Kernel::Compiler.compile_family :u8_mask_sugar,
    params: {dst: Bytes, input: Bytes, src_b: Bytes},
    masked_tail: 1 do
    a = load(:input)
    b = load(:src_b)
    m1 = (a == b) | (a > 200)
    m2 = (a != 0) & (b < 100)
    k1 = m1 & ~m2
    k2 = ~m1 & m2
    k3 = m1 & !m2
    k4 = !m1 & m2
    combined = (k1 ^ k2) | ((k3 & k4) ^ ~m1)
    store(:dst, choose(!combined, a &+ b, &-a))
  end

  # Signed Int16: wrapping &+, &-, &*, unary &-, signed < / <= / > / >=, arithmetic shift >> and <<
  SIMD::Kernel::Compiler.compile_family :i16_signed_sugar,
    params: {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16), bias: Int16},
    masked_tail: 1 do
    x = load(:input)
    y = load(:src_b)
    neg_or_big = (x < 0) | (x >= 1000)
    mid = (x <= y) & (y > -50)
    shifted = ((x &+ :bias) >> 2) &+ ((y &- 3) << 1)
    prod = (&-x) &* y
    store(:dst, choose(neg_or_big ^ mid, prod, shifted))
  end

  # Unsigned UInt32: &* (triggers sse41_op in compile_family), unsigned < / >=, logical shift >>, inferred element_type + private_kernels: true
  SIMD::Kernel::Compiler.compile_family :u32_private_sugar,
    params: {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32), factor: UInt32},
    masked_tail: 1,
    private_kernels: true do
    a = load(:input)
    b = load(:src_b)
    hi = (a >= 100000) & (b < 500000)
    v1 = (a &* :factor) &+ (b >> 3)
    v2 = (a & ~b) ^ (~a & b)
    store(:dst, choose(hi, v1, v2))
  end

  # Signed Int32: unary &-, abs_wrap inside nested expression, inferred element_type
  SIMD::Kernel::Compiler.compile_family :i32_nested_abs_neg,
    params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)},
    masked_tail: 1,
    private_kernels: false do
    a = load(:input)
    b = load(:src_b)
    store(:dst, abs_wrap(a &- b) &+ (&-b))
  end

  # Int8: signed comparisons and wrapping arithmetic
  SIMD::Kernel::Compiler.compile_family :i8_signed_cmp_sugar,
    params: {dst: Slice(Int8), input: Slice(Int8)},
    masked_tail: 1 do
    x = load(:input)
    m = (x >= -10) & (x <= 10)
    store(:dst, choose(m, x &+ 5, &-x))
  end

  # Reduction with nested expression
  SIMD::Kernel::Compiler.compile_family :u16_nested_sum,
    params: {input: Slice(UInt16), src_b: Slice(UInt16)},
    masked_tail: 1 do
    a = load(:input)
    b = load(:src_b)
    sum_widen((a &+ b) & ~1)
  end

  # --- Float32 expression sugar: +, -, *, /, unary -, comparisons, &, |, ^ (lowered to mask_xor), !m, ~m ---
  SIMD::Kernel::Compiler.compile_family :f32_full_sugar,
    params: {dst: Slice(Float32), input: Slice(Float32), src_y: Slice(Float32), lo: Float32, hi: Float32},
    masked_tail: 1 do
    x = load(:input)
    y = load(:src_y)
    m1 = (x >= :lo) & (x <= :hi)
    m2 = (y < 0.0) | (y == :lo)
    sel = (m1 ^ m2) & !(x != x)
    branch_a = (-x + y * 2.0) / (y * y + 1.0)
    branch_b = x * y - 0.5
    store(:dst, choose(~sel, branch_b, branch_a))
  end

  # Float32: rsqrt_float(x * x + y * y + 1.0) and store(:dst, x * r)
  SIMD::Kernel::Compiler.compile_family :f32_normalise,
    params: {dst: Slice(Float32), input: Slice(Float32), src_y: Slice(Float32)},
    masked_tail: 1,
    private_kernels: true do
    x = load(:input)
    y = load(:src_y)
    r = rsqrt_float(x * x + y * y + 1.0)
    store(:dst, x * r)
  end

  # Float64 expression sugar + mask_xor (^) + count_match
  SIMD::Kernel::Compiler.compile_family :f64_mask_xor_count,
    params: {input: Slice(Float64), src_y: Slice(Float64), thresh: Float64},
    masked_tail: 1 do
    x = load(:input)
    y = load(:src_y)
    count_match((x > :thresh) ^ (y <= -1.0))
  end

  # Float64 arithmetic sugar (no div_float so AVX-512 masked_tail: 1 is active)
  SIMD::Kernel::Compiler.compile_family :f64_arith_sugar,
    params: {dst: Slice(Float64), input: Slice(Float64), src_y: Slice(Float64), gain: Float64},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    y = load(:src_y)
    m = (x < y) ^ (x >= 0.0)
    store(:dst, choose(!m, x * :gain + y, -x - y * 0.25))
  end

  # --- Multi-output stores and store + reduction with inline expressions ---
  SIMD::Kernel::Compiler.compile_family :rt06_multi_store_sugar,
    params: {dst: Bytes, dst_b: Bytes, input: Bytes},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    store(:dst, x &+ 1)
    store(:dst_b, x &- 1)
  end

  SIMD::Kernel::Compiler.compile_family :rt06_store_and_sum_sugar,
    params: {dst: Bytes, input: Bytes},
    masked_tail: 1,
    private_kernels: false do
    x = load(:input)
    store(:dst, x &+ 1)
    sum_widen(x &+ 2)
  end

  # --- User variable named __simd_t_0 does not collide with internal desugar temps ---
  SIMD::Kernel::Compiler.compile_family :rt09c_user_temp_name,
    params: {dst: Bytes, input: Bytes},
    masked_tail: 1 do
    __simd_t_0 = load(:input)
    store(:dst, __simd_t_0 &+ 1)
  end
end

private module Probe
  REPO_ROOT = File.expand_path("..", __DIR__)
  SRC_PATH  = File.join(REPO_ROOT, "src")

  def self.run_crystal(args : Array(String), code : String) : {Int32, String, String}
    tmp_dir = ENV["TMPDIR"]? || Dir.tempdir
    Dir.mkdir_p(tmp_dir)
    path = File.join(tmp_dir, "sugar_probe_#{Random.rand(1_000_000_000)}.cr")
    File.write(path, code)
    begin
      cp_io = IO::Memory.new
      Process.run("crystal", ["env", "CRYSTAL_PATH"], output: cp_io)
      env = {"CRYSTAL_PATH" => "#{SRC_PATH}#{Process::PATH_DELIMITER}#{cp_io.to_s.strip}"}
      stdout = IO::Memory.new
      stderr = IO::Memory.new
      status = Process.run("crystal", Test::Compilation.args(args + [path]), env: env, output: stdout, error: stderr)
      {status.exit_code, stdout.to_s, stderr.to_s}
    ensure
      File.delete?(path)
    end
  end
end

private def sugar_active_backends : Array(SIMD::Backend)
  backends = [SIMD::Backend::Scalar]
  {% if flag?(:x86_64) %}
    backends << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
    backends << SIMD::Backend::AVX2 if SIMD::CPU.supported?(SIMD::Backend::AVX2)
  {% elsif flag?(:aarch64) %}
    backends << SIMD::Backend::NEON
  {% end %}
  backends << SIMD::Backend::Auto
  backends
end

private SUGAR_LENGTHS = [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257]

describe "expression sugar and the Hash-IR front end" do
  describe "integer expression sugar & cross-backend parity" do
    it "evaluates u8_ascii_clean with (x >= '0') & (x <= '9'), x &- 48, and auto-fused x & ~:mask" do
      SUGAR_LENGTHS.each do |n|
        input = Bytes.new(n) { |i| ((i * 19 + 37) & 0xFF).to_u8 }
        mask = 0x5A_u8
        expected = Bytes.new(n) do |i|
          x = input[i]
          (x >= '0'.ord.to_u8 && x <= '9'.ord.to_u8) ? (x &- 48_u8) : (x & ~mask)
        end
        sugar_active_backends.each do |backend|
          dst = Bytes.new(n, 0xCC_u8)
          Test::Sugar::Kernels.u8_ascii_clean(dst, input, mask, backend: backend)
          dst.should eq(expected), "u8_ascii_clean mismatch for n=#{n} backend=#{backend}"
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            dst512 = Bytes.new(n, 0xCC_u8)
            Test::Sugar::Kernels.u8_ascii_clean_avx512(dst512, input, mask)
            dst512.should eq(expected), "u8_ascii_clean_avx512 mismatch for n=#{n}"
          end
        {% end %}
      end
    end

    it "evaluates u8_and_not_fusion (a & ~b, ~a & b, a & ~(b | c)) across all backends" do
      SUGAR_LENGTHS.each do |n|
        a = Bytes.new(n) { |i| ((i * 31 + 7) & 0xFF).to_u8 }
        b = Bytes.new(n) { |i| ((i * 53 + 13) & 0xFF).to_u8 }
        c = Bytes.new(n) { |i| ((i * 17 + 99) & 0xFF).to_u8 }
        expected = Bytes.new(n) do |i|
          r1 = a[i] & ~b[i]
          r2 = ~a[i] & b[i]
          r3 = a[i] & ~(b[i] | c[i])
          (r1 | r2) ^ r3
        end
        sugar_active_backends.each do |backend|
          dst = Bytes.new(n, 0_u8)
          Test::Sugar::Kernels.u8_and_not_fusion(dst, a, b, c, backend: backend)
          dst.should eq(expected), "u8_and_not_fusion mismatch for n=#{n} backend=#{backend}"
        end
      end
    end

    it "evaluates u8_mask_sugar (!m, ~m, m1 & ~m2, ~m1 & m2, m1 & !m2, !m1 & m2, ^, |)" do
      SUGAR_LENGTHS.each do |n|
        a = Bytes.new(n) { |i| ((i * 29 + 5) & 0xFF).to_u8 }
        b = Bytes.new(n) { |i| ((i * 11 + 5) & 0xFF).to_u8 }
        expected = Bytes.new(n) do |i|
          ai = a[i]
          bi = b[i]
          m1 = (ai == bi) || (ai > 200_u8)
          m2 = (ai != 0_u8) && (bi < 100_u8)
          k1 = m1 && !m2
          k2 = !m1 && m2
          k3 = m1 && !m2
          k4 = !m1 && m2
          combined = (k1 ^ k2) || ((k3 && k4) ^ !m1)
          !combined ? (ai &+ bi) : (0_u8 &- ai)
        end
        sugar_active_backends.each do |backend|
          dst = Bytes.new(n, 0_u8)
          Test::Sugar::Kernels.u8_mask_sugar(dst, a, b, backend: backend)
          dst.should eq(expected), "u8_mask_sugar mismatch for n=#{n} backend=#{backend}"
        end
      end
    end

    it "evaluates i16_signed_sugar (signed <, <=, >, >=, &+, &-, &*, unary &-, >>, <<)" do
      SUGAR_LENGTHS.each do |n|
        x = Slice(Int16).new(n) { |i| ((i * 137 - 4000) & 0xFFFF).to_i16! }
        y = Slice(Int16).new(n) { |i| ((i * 89 - 1200) & 0xFFFF).to_i16! }
        bias = -321_i16
        expected = Slice(Int16).new(n) do |i|
          xi = x[i]
          yi = y[i]
          neg_or_big = (xi < 0_i16) || (xi >= 1000_i16)
          mid = (xi <= yi) && (yi > -50_i16)
          shifted = ((xi &+ bias) >> 2) &+ ((yi &- 3_i16) << 1)
          prod = (0_i16 &- xi) &* yi
          (neg_or_big ^ mid) ? prod : shifted
        end
        sugar_active_backends.each do |backend|
          dst = Slice(Int16).new(n, 0_i16)
          Test::Sugar::Kernels.i16_signed_sugar(dst, x, y, bias, backend: backend)
          dst.should eq(expected), "i16_signed_sugar mismatch for n=#{n} backend=#{backend}"
        end
      end
    end

    it "evaluates u32_private_sugar with inferred element_type, private_kernels: true, and &* / >>" do
      SUGAR_LENGTHS.each do |n|
        a = Slice(UInt32).new(n) { |i| (i.to_u32 &* 75000_u32) &+ 12345_u32 }
        b = Slice(UInt32).new(n) { |i| (i.to_u32 &* 41000_u32) &+ 9876_u32 }
        factor = 7_u32
        expected = Slice(UInt32).new(n) do |i|
          ai = a[i]
          bi = b[i]
          hi = (ai >= 100000_u32) && (bi < 500000_u32)
          v1 = (ai &* factor) &+ (bi >> 3)
          v2 = (ai & ~bi) ^ (~ai & bi)
          hi ? v1 : v2
        end
        sugar_active_backends.each do |backend|
          dst = Slice(UInt32).new(n, 0_u32)
          Test::Sugar::Kernels.u32_private_sugar(dst, a, b, factor, backend: backend)
          dst.should eq(expected), "u32_private_sugar mismatch for n=#{n} backend=#{backend}"
        end
      end
    end

    it "evaluates i32_nested_abs_neg, i8_signed_cmp_sugar, and u16_nested_sum across all backends" do
      SUGAR_LENGTHS.each do |n|
        a32 = Slice(Int32).new(n) { |i| i == 0 ? Int32::MIN : (i * 10007 - 500000) }
        b32 = Slice(Int32).new(n) { |i| i == 0 ? 0_i32 : (i * 3001 - 200000) }
        exp32 = Slice(Int32).new(n) do |i|
          d = a32[i] &- b32[i]
          ad = d < 0 ? (0_i32 &- d) : d
          ad &+ (0_i32 &- b32[i])
        end
        sugar_active_backends.each do |backend|
          dst = Slice(Int32).new(n, 0_i32)
          Test::Sugar::Kernels.i32_nested_abs_neg(dst, a32, b32, backend: backend)
          dst.should eq(exp32)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.sse41?
            dst41 = Slice(Int32).new(n, 0_i32)
            Test::Sugar::Kernels.i32_nested_abs_neg_sse41(dst41, a32, b32)
            dst41.should eq(exp32)
          end
        {% end %}

        a8 = Slice(Int8).new(n) { |i| ((i * 7 - 64) & 0xFF).to_i8! }
        exp8 = Slice(Int8).new(n) { |i| (a8[i] >= -10_i8 && a8[i] <= 10_i8) ? (a8[i] &+ 5_i8) : (0_i8 &- a8[i]) }
        sugar_active_backends.each do |backend|
          dst = Slice(Int8).new(n, 0_i8)
          Test::Sugar::Kernels.i8_signed_cmp_sugar(dst, a8, backend: backend)
          dst.should eq(exp8)
        end

        u16a = Slice(UInt16).new(n) { |i| ((i * 251 + 17) & 0xFFFF).to_u16 }
        u16b = Slice(UInt16).new(n) { |i| ((i * 113 + 42) & 0xFFFF).to_u16 }
        exp_sum = 0_u64
        n.times { |i| exp_sum &+= ((u16a[i] &+ u16b[i]) & ~1_u16).to_u64 }
        sugar_active_backends.each do |backend|
          Test::Sugar::Kernels.u16_nested_sum(u16a, u16b, backend: backend).should eq(exp_sum)
        end
      end
    end
  end

  describe "float expression sugar & ^ as mask_xor" do
    it "evaluates f32_full_sugar (+, -, *, /, unary -, cmp, &, |, ^ -> mask_xor, !m, ~m)" do
      SUGAR_LENGTHS.each do |n|
        x = Slice(Float32).new(n) { |i| ((i % 23) - 11).to_f32 * 0.5_f32 }
        y = Slice(Float32).new(n) { |i| ((i % 17) - 8).to_f32 * 0.25_f32 }
        lo = -2.0_f32
        hi = 3.0_f32
        expected = Slice(Float32).new(n, 0.0_f32)
        Test::Sugar::Kernels.f32_full_sugar(expected, x, y, lo, hi, backend: SIMD::Backend::Scalar)
        sugar_active_backends.each do |backend|
          dst = Slice(Float32).new(n, 0.0_f32)
          Test::Sugar::Kernels.f32_full_sugar(dst, x, y, lo, hi, backend: backend)
          dst.size.times do |i|
            dst[i].unsafe_as(UInt32).should eq(expected[i].unsafe_as(UInt32)), "f32_full_sugar mismatch at i=#{i} n=#{n} backend=#{backend}"
          end
        end
      end
    end

    it "evaluates f32_normalise (rsqrt_float(x * x + y * y + 1.0)) with private_kernels: true" do
      SUGAR_LENGTHS.each do |n|
        x = Slice(Float32).new(n) { |i| ((i % 19) - 9).to_f32 * 0.3_f32 }
        y = Slice(Float32).new(n) { |i| ((i % 13) - 6).to_f32 * 0.4_f32 }
        expected = Slice(Float32).new(n, 0.0_f32)
        Test::Sugar::Kernels.f32_normalise(expected, x, y, backend: SIMD::Backend::Scalar)
        sugar_active_backends.each do |backend|
          dst = Slice(Float32).new(n, 0.0_f32)
          Test::Sugar::Kernels.f32_normalise(dst, x, y, backend: backend)
          dst.size.times do |i|
            dst[i].unsafe_as(UInt32).should eq(expected[i].unsafe_as(UInt32)), "f32_normalise mismatch at i=#{i} n=#{n} backend=#{backend}"
          end
        end
      end
    end

    it "evaluates f64_mask_xor_count and f64_arith_sugar across all backends (including AVX-512 masked_tail)" do
      SUGAR_LENGTHS.each do |n|
        x = Slice(Float64).new(n) { |i| ((i % 29) - 14).to_f64 * 0.75 }
        y = Slice(Float64).new(n) { |i| ((i % 19) - 9).to_f64 * 0.5 }
        exp_count = Test::Sugar::Kernels.f64_mask_xor_count(x, y, 1.5, backend: SIMD::Backend::Scalar)
        exp_arith = Slice(Float64).new(n, 0.0)
        Test::Sugar::Kernels.f64_arith_sugar(exp_arith, x, y, 2.5, backend: SIMD::Backend::Scalar)
        sugar_active_backends.each do |backend|
          Test::Sugar::Kernels.f64_mask_xor_count(x, y, 1.5, backend: backend).should eq(exp_count)
          dst = Slice(Float64).new(n, 0.0)
          Test::Sugar::Kernels.f64_arith_sugar(dst, x, y, 2.5, backend: backend)
          dst.size.times do |i|
            dst[i].unsafe_as(UInt64).should eq(exp_arith[i].unsafe_as(UInt64)), "f64_arith_sugar mismatch at i=#{i} n=#{n} backend=#{backend}"
          end
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            dst512 = Slice(Float64).new(n, 0.0)
            Test::Sugar::Kernels.f64_arith_sugar_avx512(dst512, x, y, 2.5)
            dst512.size.times do |i|
              dst512[i].unsafe_as(UInt64).should eq(exp_arith[i].unsafe_as(UInt64)), "f64_arith_sugar_avx512 mismatch at i=#{i} n=#{n}"
            end
          end
        {% end %}
      end
    end
  end

  describe "compile-time trace verification & compile-fail diagnostics" do
    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "auto-fuses a & ~b and ~b & a to bit_and_not and m1 & !m2 to mask_and_not in IR trace" do
        code = <<-CR
        require "SIMD/compiler"
        module Trace::Fusion
          SIMD::Kernel::Compiler.compile :fuse_probe, :sse2, trace: true,
            params: {dst: Bytes, input: Bytes, mask: UInt8} do
            x = load(:input)
            m1 = x >= '0'
            m2 = x > '9'
            m = m1 & !m2
            a = x & ~:mask
            b = ~:mask & x
            c = ~x & :mask
            store(:dst, choose(m, a | b, c))
          end
        end
      CR
        status, stdout, stderr = Probe.run_crystal(["build", "--no-codegen"], code)
        status.should eq(0), "trace build failed: #{stderr}"
        stdout.should contain("bit_and_not")
        stdout.should contain("mask_and_not")
      end

      it "rejects && and || in integer and float graphs with helpful diagnostics" do
        int_and = <<-CR
        require "SIMD/compiler"
        module Invalid::Conjunction
          SIMD::Kernel::Compiler.compile_family :bad, params: {dst: Bytes, input: Bytes} do
            x = load(:input)
            m = (x >= '0') && (x <= '9')
            store(:dst, choose(m, x, 0))
          end
        end
      CR
        status, _, stderr = Probe.run_crystal(["build", "--no-codegen"], int_and)
        status.should_not eq(0)
        stderr.should contain("use & or | for lane-wise mask logic instead of && or ||")

        float_or = <<-CR
        require "SIMD/compiler"
        module Invalid::Disjunction
          SIMD::Kernel::Compiler.compile_family :bad, params: {input: Slice(Float32)} do
            x = load(:input)
            count_match((x < 0.0) || (x > 1.0))
          end
        end
      CR
        status2, _, stderr2 = Probe.run_crystal(["build", "--no-codegen"], float_or)
        status2.should_not eq(0)
        stderr2.should contain("use & or | for lane-wise mask logic instead of && or ||")
      end

      it "rejects bare +, -, *, and unary - on integer vectors with helpful guidance" do
        ["x + 1", "x - 1", "x * 2", "-x"].each do |expr|
          code = <<-CR
          require "SIMD/compiler"
          module Invalid::Checked
            SIMD::Kernel::Compiler.compile_family :bad, params: {dst: Bytes, input: Bytes} do
              x = load(:input)
              store(:dst, #{expr})
            end
          end
        CR
          status, _, stderr = Probe.run_crystal(["build", "--no-codegen"], code)
          status.should_not eq(0), "expected #{expr} to fail compilation"
          stderr.should contain("integer graphs have no checked")
          stderr.should contain("help: use &")
        end
      end

      it "rejects mixing vector and mask operands in bitwise/mask operators" do
        code = <<-CR
        require "SIMD/compiler"
        module Invalid::Mixture
          SIMD::Kernel::Compiler.compile_family :bad, params: {dst: Bytes, input: Bytes} do
            x = load(:input)
            m = x >= 10
            store(:dst, x & m)
          end
        end
      CR
        status, _, stderr = Probe.run_crystal(["build", "--no-codegen"], code)
        status.should_not eq(0)
        stderr.should contain("cannot mix vector and mask operands")
        stderr.should contain("parenthesize comparisons")
      end

      it "cross-compiles integer expression sugar to AArch64 NEON with bic and neg" do
        pending!("targeting AArch64 needs LLVM 16") unless Test::Compilation::AARCH64_TARGET
        code = <<-CR
        require "SIMD/compiler"
        module Example::NEON
          SIMD::Kernel::Compiler.compile_family :neon_sugar,
            params: {dst: Bytes, input: Bytes, mask: UInt8} do
            x = load(:input)
            m = (x >= '0') & (x <= '9')
            cleared = x & ~:mask
            store(:dst, choose(m, &-x, cleared &+ 1))
          end
        end
        d = Bytes.new(32, 0_u8)
        a = Bytes.new(32, 48_u8)
        Example::NEON.neon_sugar(d, a, 0x0F_u8)
      CR
        tmp_dir = ENV["TMPDIR"]? || Dir.tempdir
        Dir.mkdir_p(tmp_dir)
        out_base = File.join(tmp_dir, "sugar_neon_#{Random.rand(1_000_000_000)}")
        asm_path = "#{out_base}.s"
        begin
          status, _, stderr = Probe.run_crystal(
            # -Dgc_none keeps the cross-compile from requiring gc/boehm, whose
            # compile-time pkg-config call fails on a Windows host; the emitted
            # kernels are the same.
            ["build", "--cross-compile", "--target", "aarch64-linux-gnu", "-Dgc_none", "--release", "--emit", "asm", "-o", out_base],
            code
          )
          status.should eq(0), "AArch64 cross-compile failed: #{stderr}"
          File.exists?(asm_path).should be_true
          asm_text = File.read(asm_path)
          asm_text.should contain("bic")
          asm_text.should contain("neg")
        ensure
          File.delete?(asm_path)
          File.delete?("#{out_base}.o")
        end
      end
    end
  end

  describe "DSL red-team regressions" do
    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "rejects vector operands in ! fusion (x & !y, !y & x, x & !0x0F)" do
        ["x & !y", "!y & x", "x & !0x0F"].each do |expr|
          code = <<-CR
          require "SIMD/compiler"
          module Invalid::Fusion
            SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Bytes, input: Bytes, src_b: Bytes} do
              x = load(:input)
              y = load(:src_b)
              store(:dst, #{expr})
            end
          end
        CR
          status, _, stderr = Probe.run_crystal(["build", "--no-codegen"], code)
          status.should_not eq(0), "expected #{expr} to fail compilation"
          stderr.should contain("mask_and_not expects :mask, got :vector")
        end
      end
    end

    it "supports multi-output stores and store + reduction with inline expressions" do
      SUGAR_LENGTHS.each do |n|
        input = Bytes.new(n) { |i| ((i * 23 + 7) & 0xFF).to_u8 }
        exp_a = Bytes.new(n) { |i| input[i] &+ 1_u8 }
        exp_b = Bytes.new(n) { |i| input[i] &- 1_u8 }
        exp_sum = input.sum(0_u64) { |v| (v &+ 2_u8).to_u64 }

        sugar_active_backends.each do |backend|
          dst_a = Bytes.new(n, 0_u8)
          dst_b = Bytes.new(n, 0_u8)
          Test::Sugar::Kernels.rt06_multi_store_sugar(dst_a, dst_b, input, backend: backend)
          dst_a.should eq(exp_a)
          dst_b.should eq(exp_b)

          dst_s = Bytes.new(n, 0_u8)
          got_sum = Test::Sugar::Kernels.rt06_store_and_sum_sugar(dst_s, input, backend: backend)
          dst_s.should eq(exp_a)
          got_sum.should eq(exp_sum)
        end

        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            dst_a = Bytes.new(n, 0_u8)
            dst_b = Bytes.new(n, 0_u8)
            Test::Sugar::Kernels.rt06_multi_store_sugar_avx512(dst_a, dst_b, input)
            dst_a.should eq(exp_a)
            dst_b.should eq(exp_b)

            dst_s = Bytes.new(n, 0_u8)
            got_sum = Test::Sugar::Kernels.rt06_store_and_sum_sugar_avx512(dst_s, input)
            dst_s.should eq(exp_a)
            got_sum.should eq(exp_sum)
          end
        {% end %}
      end
    end

    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "rejects post-store loads, user assignments, and choose implicit loads with ordering errors" do
        probes = [
          {
            "post_store_load",
            <<-CR,
            require "SIMD/compiler"
            module Store::Load
              SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Bytes, dst_b: Bytes, input: Bytes, src_b: Bytes} do
                x = load(:input)
                store(:dst, x &+ 1)
                store(:dst_b, load(:src_b) &- 1)
              end
            end
          CR
          },
          {
            "post_store_assign",
            <<-CR,
            require "SIMD/compiler"
            module Store::Assignment
              SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Bytes, dst_b: Bytes, input: Bytes} do
                x = load(:input)
                store(:dst, x &+ 1)
                y = x &- 1
                store(:dst_b, y)
              end
            end
          CR
          },
          {
            "post_store_assign_redline_r1a",
            <<-CR,
            require "SIMD/compiler"
            module Store::Reassignment
              SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Bytes, dst_b: Bytes, input: Bytes} do
                x = load(:input)
                store(:dst, x &+ 1)
                y = x &- 1
                store(:dst_b, y &+ 2)
              end
            end
          CR
          },
          {
            "post_store_choose_src_redline_r1b",
            <<-CR,
            require "SIMD/compiler"
            module Store::Selection
              SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Bytes, dst_b: Bytes, input: Bytes, src_b: Bytes} do
                x = load(:input)
                m = x > 10
                store(:dst, x &+ 1)
                store(:dst_b, choose(m, :src_b, x))
              end
            end
          CR
          },
        ]

        probes.each do |tag, code|
          status, _, stderr = Probe.run_crystal(["build", "--no-codegen"], code)
          status.should_not eq(0), "expected #{tag} to fail compilation"
          stderr.should contain("invalid operation ordering"), "#{tag} got unexpected error: #{stderr}"
        end
      end

      it "reports undefined virtual value before bitwise/mask resolution" do
        ["(x == 0) & bogus", "bogus | (x == 0)"].each do |expr|
          code = <<-CR
          require "SIMD/compiler"
          module Invalid::Mask
            SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Bytes, input: Bytes} do
              x = load(:input)
              m = #{expr}
              store(:dst, choose(m, x, 0))
            end
          end
        CR
          status, _, stderr = Probe.run_crystal(["build", "--no-codegen"], code)
          status.should_not eq(0)
          stderr.should contain("undefined virtual value bogus")
        end
      end

      it "reports arity error for zero-arg known ops like load() &+ 1" do
        code = <<-CR
        require "SIMD/compiler"
        module Invalid::Load
          SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Bytes, input: Bytes} do
            store(:dst, load() &+ 1)
          end
        end
      CR
        status, _, stderr = Probe.run_crystal(["build", "--no-codegen"], code)
        status.should_not eq(0)
        stderr.should contain("load expects 1 arguments")
      end
    end

    it "allows user variable named __simd_t_0 without temp collision" do
      SUGAR_LENGTHS.each do |n|
        input = Bytes.new(n) { |i| (i & 0xFF).to_u8 }
        expected = Bytes.new(n) { |i| input[i] &+ 1_u8 }
        sugar_active_backends.each do |backend|
          dst = Bytes.new(n, 0_u8)
          Test::Sugar::Kernels.rt09c_user_temp_name(dst, input, backend: backend)
          dst.should eq(expected)
        end
      end
    end

    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "rejects user-written .simd_t_* string literals in compile, compile_float, and compile_family" do
        probes = [
          {"compile_int_fast", <<-CR},
          require "SIMD/compiler"
          module Temporary::Integer
            SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Bytes, input: Bytes} do
              x = load(:input)
              y = add_wrap(x, ".simd_t_0")
              store(:dst, y)
            end
          end
        CR
          {"compile_float_sugar", <<-CR},
          require "SIMD/compiler"
          module Temporary::Floating
            SIMD::Kernel::Compiler.compile_float :k, :sse2,
              params: {dst: Slice(Float32), input: Slice(Float32)},
              element_type: Float32 do
              x = load(:input)
              store(:dst, x + ".simd_t_0")
            end
          end
        CR
          {"compile_family_nested", <<-CR},
          require "SIMD/compiler"
          module Temporary::Family
            SIMD::Kernel::Compiler.compile_family :k, params: {dst: Bytes, input: Bytes} do
              x = load(:input)
              store(:dst, (x &+ 1) &+ ".simd_t_0")
            end
          end
        CR
        ]
        probes.each do |tag, code|
          status, _, stderr = Probe.run_crystal(["build", "--no-codegen"], code)
          status.should_not eq(0), "expected #{tag} to fail compilation"
          stderr.should contain("reserved internal temporary name"), "#{tag} got unexpected error: #{stderr}"
        end
      end
    end
  end
end
