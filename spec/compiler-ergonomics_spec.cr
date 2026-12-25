require "./spec-helper"
require "../src/SIMD/compiler"
require "file_utils"

# DSL ergonomics: Slice(UInt8)/Bytes interchangeability, 1-statement blocks,
# compile_family element_type inference and trace: :family/true, and
# AST-pinned diagnostics (defaulted-parameter errors included) with
# SUGGEST_ALIAS / cross-domain op hints.
module Test::Ergonomics::Kernels
  # Slice(UInt8) accepted interchangeably with Bytes everywhere.
  SIMD::Kernel::Compiler.compile_family :xor_slice_u8,
    params: {dst: Slice(UInt8), input: Slice(UInt8), src_mask: Slice(UInt8)} do
    x = load(:input)
    m = load(:src_mask)
    y = bit_xor(x, m)
    store(:dst, y)
  end

  {% if flag?(:x86_64) %}
    SIMD::Kernel::Compiler.compile_family :packed_slice_u8,
      params: {dst: Slice(UInt8), input: Slice(UInt8), lo: UInt8, hi: UInt8} do
      x = load(:input)
      m = between(x, :lo, :hi)
      store_packed(:dst, m)
    end
  {% end %}

  {% if flag?(:x86_64) %}
    SIMD::Kernel::Compiler.compile :direct_slice_u8_sse2, :sse2,
      params: {dst: Slice(UInt8), input: Slice(UInt8), src_b: Slice(UInt8)} do
      x = load(:input)
      b = load(:src_b)
      y = add_wrap(x, b)
      store(:dst, y)
    end
  {% end %}

  # 1-statement blocks across compile_family, compile, and compile_float.
  SIMD::Kernel::Compiler.compile_family :one_stmt_sum_f32,
    params: {input: Slice(Float32)} do
    sum_float(:input)
  end

  SIMD::Kernel::Compiler.compile_family :one_stmt_dot_f64,
    params: {input: Slice(Float64), src_b: Slice(Float64)} do
    dot_float(:input, :src_b)
  end

  SIMD::Kernel::Compiler.compile_family :one_stmt_copy_f32,
    params: {dst: Slice(Float32), input: Slice(Float32)} do
    store(:dst, :input)
  end

  {% if flag?(:x86_64) %}
    SIMD::Kernel::Compiler.compile :one_stmt_compile_f32, :sse2,
      params: {input: Slice(Float32)}, element_type: Float32 do
      sum_float(:input)
    end

    SIMD::Kernel::Compiler.compile_float :one_stmt_compile_float_f32, :sse2,
      params: {input: Slice(Float32)}, element_type: Float32 do
      sum_float(:input)
    end
  {% end %}

  # Inferred element_type on compile_family for the 8- to 32-bit integer types, Float32 and Float64.
  SIMD::Kernel::Compiler.compile_family :infer_u8,
    params: {dst: Bytes, input: Bytes, src_b: Bytes} do
    x = load(:input)
    b = load(:src_b)
    y = add_wrap(x, b)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :infer_i8,
    params: {dst: Slice(Int8), input: Slice(Int8), src_b: Slice(Int8)} do
    x = load(:input)
    b = load(:src_b)
    y = add_sat(x, b)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :infer_u16,
    params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)} do
    x = load(:input)
    b = load(:src_b)
    y = add_wrap(x, b)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :infer_i16,
    params: {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16)} do
    x = load(:input)
    b = load(:src_b)
    y = add_sat(x, b)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :infer_u32,
    params: {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32)} do
    x = load(:input)
    b = load(:src_b)
    y = add_wrap(x, b)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :infer_i32,
    params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)} do
    x = load(:input)
    b = load(:src_b)
    y = add_wrap(x, b)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :infer_f32,
    params: {dst: Slice(Float32), input: Slice(Float32), gain: Float32} do
    x = load(:input)
    y = mul_float(x, :gain)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :infer_f64,
    params: {dst: Slice(Float64), input: Slice(Float64), gain: Float64} do
    x = load(:input)
    y = mul_float(x, :gain)
    store(:dst, y)
  end

  # store_packed ignores Bytes/Slice(UInt8) dst when inferring UInt16.
  {% if flag?(:x86_64) %}
    SIMD::Kernel::Compiler.compile_family :infer_packed_u16,
      params: {dst: Slice(UInt8), input: Slice(UInt16), lo: UInt16, hi: UInt16} do
      x = load(:input)
      m = between(x, :lo, :hi)
      store_packed(:dst, m)
    end
  {% end %}

  # Mixed u8 x i8 dot_widen preserved with omitted element_type.
  SIMD::Kernel::Compiler.compile_family :infer_dot_u8_i8_bytes,
    params: {input: Bytes, src_w: Slice(Int8)} do
    x = load(:input)
    w = load(:src_w)
    dot_widen(x, w)
  end

  SIMD::Kernel::Compiler.compile_family :infer_dot_u8_i8_slice,
    params: {input: Slice(UInt8), src_w: Slice(Int8)} do
    x = load(:input)
    w = load(:src_w)
    dot_widen(x, w)
  end

  # Signed-zero and Float64 f32-vs-f64 literal distinctness.
  SIMD::Kernel::Compiler.compile_family :rt07_signed_zero_f32,
    params: {dst: Slice(Float32), input: Slice(Float32)} do
    x = load(:input)
    store(:dst, choose(x > 0.0, 0.0_f32, -0.0_f32))
  end

  SIMD::Kernel::Compiler.compile_family :rt07_signed_zero_f64,
    params: {dst: Slice(Float64), input: Slice(Float64)} do
    x = load(:input)
    store(:dst, choose(x > 0.0, 0.0_f64, -0.0_f64))
  end

  SIMD::Kernel::Compiler.compile_family :rt07_f32_vs_f64_lit,
    params: {dst: Slice(Float64), input: Slice(Float64)} do
    x = load(:input)
    store(:dst, choose(x > 0.0, 0.1_f32, 0.1))
  end

  # Float graph: user variable named __simd_t_0 must not collide with synthetic temps.
  SIMD::Kernel::Compiler.compile_family :rt09c_float_user_temp,
    params: {dst: Slice(Float32), input: Slice(Float32)} do
    __simd_t_0 = load(:input)
    store(:dst, __simd_t_0 + 1.0_f32)
  end
end

private module Probe
  REPO_ROOT = File.expand_path("..", __DIR__)
  SRC_PATH  = File.join(REPO_ROOT, "src")

  def self.run_probe(code : String) : {Int32, String, String, String}
    tmp_dir = ENV["TMPDIR"]? || Dir.tempdir
    Dir.mkdir_p(tmp_dir)
    path = File.join(tmp_dir, "ergo_probe_#{Random.rand(1_000_000_000)}.cr")
    File.write(path, code)
    begin
      cp_io = IO::Memory.new
      Process.run("crystal", ["env", "CRYSTAL_PATH"], output: cp_io)
      env = {"CRYSTAL_PATH" => "#{SRC_PATH}#{Process::PATH_DELIMITER}#{cp_io.to_s.strip}"}
      stdout = IO::Memory.new
      stderr = IO::Memory.new
      status = Process.run("crystal", Test::Compilation.args(["build", "--no-codegen", path]), env: env, output: stdout, error: stderr)
      {status.exit_code, stdout.to_s, stderr.to_s, path}
    ensure
      File.delete(path) if File.exists?(path)
    end
  end
end

describe "DSL ergonomics: slices, short blocks, inference, trace and diagnostics" do
  describe "Slice(UInt8) and Bytes interchangeability" do
    it "compiles and executes Slice(UInt8) compile_family, store_packed, and direct compile" do
      n = 73
      input = Slice(UInt8).new(n) { |i| (i * 13 + 7).to_u8! }
      mask = Slice(UInt8).new(n) { |i| (i * 5 + 3).to_u8! }
      dst = Slice(UInt8).new(n, 0_u8)

      Test::Ergonomics::Kernels.xor_slice_u8(dst, input, mask)
      n.times { |i| dst[i].should eq(input[i] ^ mask[i]) }

      {% if flag?(:x86_64) %}
        packed = Slice(UInt8).new((n + 7) // 8, 0_u8)
        Test::Ergonomics::Kernels.packed_slice_u8(packed, input, 32_u8, 128_u8)
        n.times do |i|
          bit = (packed[i >> 3] >> (i & 7)) & 1_u8
          expected = (input[i] >= 32_u8 && input[i] <= 128_u8) ? 1_u8 : 0_u8
          bit.should eq(expected)
        end
      {% end %}

      {% if flag?(:x86_64) %}
        dst2 = Slice(UInt8).new(n, 0_u8)
        Test::Ergonomics::Kernels.direct_slice_u8_sse2(dst2, input, mask)
        n.times { |i| dst2[i].should eq(input[i] &+ mask[i]) }
      {% end %}
    end
  end

  describe "1-statement blocks" do
    it "compiles and runs 1-statement float blocks across compile_family, compile, and compile_float" do
      a = Slice(Float32).new(37) { |i| (i + 1).to_f32 }
      b = Slice(Float64).new(29) { |i| (i + 1).to_f64 }
      c = Slice(Float64).new(29) { |i| (29 - i).to_f64 }
      dst = Slice(Float32).new(37, 0.0_f32)

      expected_sum = a.reduce(0.0_f32) { |acc, v| acc + v }
      Test::Ergonomics::Kernels.one_stmt_sum_f32(a).should eq(expected_sum)
      {% if flag?(:x86_64) %}
        Test::Ergonomics::Kernels.one_stmt_compile_f32(a).should eq(expected_sum)
        Test::Ergonomics::Kernels.one_stmt_compile_float_f32(a).should eq(expected_sum)
      {% end %}

      expected_dot = 0.0_f64
      29.times { |i| expected_dot += b[i] * c[i] }
      Test::Ergonomics::Kernels.one_stmt_dot_f64(b, c).should eq(expected_dot)

      Test::Ergonomics::Kernels.one_stmt_copy_f32(dst, a)
      dst.should eq(a)
    end

    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "parses a 1-statement integer block without rejecting it as a non-Expressions block" do
        code = <<-CR
        require "SIMD/compiler"
        module Probe
          SIMD::Kernel::Compiler.compile :one_int, :sse2, params: {input: Bytes} do
            x = load(:input)
          end
        end
        CR
        exit_code, _out, err, _path = Probe.run_probe(code)
        exit_code.should_not eq(0)
        err.should contain("graph has no observable output")
        err.should_not contain("expected a sequence of operations")
      end
    end
  end

  describe "compile_family element_type inference" do
    it "infers element_type for the 8- to 32-bit integer types, Float32 and Float64, store_packed, and mixed u8 x i8" do
      n = 35
      u8a = Bytes.new(n) { |i| i.to_u8 }
      u8b = Bytes.new(n) { |i| (i * 3).to_u8 }
      u8d = Bytes.new(n, 0_u8)
      Test::Ergonomics::Kernels.infer_u8(u8d, u8a, u8b)
      n.times { |i| u8d[i].should eq(u8a[i] &+ u8b[i]) }

      i8a = Slice(Int8).new(n) { |i| (i - 10).to_i8 }
      i8b = Slice(Int8).new(n) { |i| (i * 2).to_i8 }
      i8d = Slice(Int8).new(n, 0_i8)
      Test::Ergonomics::Kernels.infer_i8(i8d, i8a, i8b)
      n.times { |i| i8d[i].should eq((i8a[i].to_i32 + i8b[i].to_i32).clamp(-128, 127).to_i8) }

      u16a = Slice(UInt16).new(n) { |i| (i * 100).to_u16 }
      u16b = Slice(UInt16).new(n) { |i| (i * 50).to_u16 }
      u16d = Slice(UInt16).new(n, 0_u16)
      Test::Ergonomics::Kernels.infer_u16(u16d, u16a, u16b)
      n.times { |i| u16d[i].should eq(u16a[i] &+ u16b[i]) }

      i16a = Slice(Int16).new(n) { |i| (i * 1000 - 15000).to_i16 }
      i16b = Slice(Int16).new(n) { |i| (i * 500).to_i16 }
      i16d = Slice(Int16).new(n, 0_i16)
      Test::Ergonomics::Kernels.infer_i16(i16d, i16a, i16b)
      n.times { |i| i16d[i].should eq((i16a[i].to_i32 + i16b[i].to_i32).clamp(-32768, 32767).to_i16) }

      u32a = Slice(UInt32).new(n) { |i| (i * 1000).to_u32 }
      u32b = Slice(UInt32).new(n) { |i| (i * 7).to_u32 }
      u32d = Slice(UInt32).new(n, 0_u32)
      Test::Ergonomics::Kernels.infer_u32(u32d, u32a, u32b)
      n.times { |i| u32d[i].should eq(u32a[i] &+ u32b[i]) }

      i32a = Slice(Int32).new(n) { |i| i * 1000 - 10000 }
      i32b = Slice(Int32).new(n) { |i| i * 11 }
      i32d = Slice(Int32).new(n, 0)
      Test::Ergonomics::Kernels.infer_i32(i32d, i32a, i32b)
      n.times { |i| i32d[i].should eq(i32a[i] &+ i32b[i]) }

      f32a = Slice(Float32).new(n) { |i| (i + 1).to_f32 }
      f32d = Slice(Float32).new(n, 0.0_f32)
      Test::Ergonomics::Kernels.infer_f32(f32d, f32a, 2.5_f32)
      n.times { |i| f32d[i].should eq(f32a[i] * 2.5_f32) }

      f64a = Slice(Float64).new(n) { |i| (i + 1).to_f64 }
      f64d = Slice(Float64).new(n, 0.0_f64)
      Test::Ergonomics::Kernels.infer_f64(f64d, f64a, 0.5_f64)
      n.times { |i| f64d[i].should eq(f64a[i] * 0.5_f64) }

      {% if flag?(:x86_64) %}
        packed16 = Slice(UInt8).new((n + 7) // 8, 0_u8)
        Test::Ergonomics::Kernels.infer_packed_u16(packed16, u16a, 500_u16, 2000_u16)
        n.times do |i|
          bit = (packed16[i >> 3] >> (i & 7)) & 1_u8
          expected = (u16a[i] >= 500_u16 && u16a[i] <= 2000_u16) ? 1_u8 : 0_u8
          bit.should eq(expected)
        end
      {% end %}

      expected_dot = 0_i64
      n.times { |i| expected_dot += u8a[i].to_i64 * i8a[i].to_i64 }
      Test::Ergonomics::Kernels.infer_dot_u8_i8_bytes(u8a, i8a).should eq(expected_dot)
      Test::Ergonomics::Kernels.infer_dot_u8_i8_slice(u8a, i8a).should eq(expected_dot)
    end

    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "rejects ambiguous mixed-width params when element_type is omitted and pins to caller" do
        code = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_family :mixed_err,
          params: {dst: Slice(UInt16), input: Bytes} do
          x = load(:input)
          store(:dst, x)
        end
      end
      CR
        exit_code, _out, err, path = Probe.run_probe(code)
        exit_code.should_not eq(0)
        err.should contain("SIMD family: mixed parameter types (UInt16, UInt8); specify element_type: explicitly")
        err.should contain("#{path}:4:")
      end
    end
  end

  describe "compile_family trace: :family and trace: true" do
    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "prints a 1-line tier summary for trace: :family without per-tier dumps" do
        code = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_family :tr_f32,
          params: {dst: Slice(Float32), input: Slice(Float32), gain: Float32},
          trace: :family do
          x = load(:input)
          y = mul_float(x, :gain)
          store(:dst, y)
        end
      end
      CR
        exit_code, out, err, _path = Probe.run_probe(code)
        exit_code.should eq(0), "stderr: #{err}"
        out.should contain("SIMD FAMILY tr_f32 element_type=Float32 tiers=")
        out.should_not contain("SIMD FLOAT")
        out.should_not contain("SIMD ALLOCATION")
      end

      it "prints tier summary and per-tier allocation trace for trace: true (including float avx512)" do
        code = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_family :tr_int,
          params: {dst: Bytes, input: Bytes, src_b: Bytes},
          trace: true do
          x = load(:input)
          b = load(:src_b)
          y = bit_xor(x, b)
          store(:dst, y)
        end
        SIMD::Kernel::Compiler.compile_family :tr_flt,
          params: {dst: Slice(Float32), input: Slice(Float32), gain: Float32},
          trace: true,
          private_kernels: false do
          x = load(:input)
          y = mul_float(x, :gain)
          store(:dst, y)
        end
      end
      CR
        exit_code, out, err, _path = Probe.run_probe(code)
        exit_code.should eq(0), "stderr: #{err}"
        out.should contain("SIMD FAMILY tr_int element_type=UInt8 tiers=")
        out.should contain("SIMD ALLOCATION")
        out.should contain("SIMD FAMILY tr_flt element_type=Float32 tiers=")
        out.should contain("SIMD ALLOCATION tr_flt_avx512 :avx512")
      end
    end
  end

  describe "AST-pinned diagnostics, defaulted-parameter errors, and SUGGEST_ALIAS hints" do
    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "pins defaulted-parameter errors to the caller line, never kernel-compiler.cr:1" do
        # Omitted params: on UInt16
        code1 = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile :no_params_u16, :sse2, element_type: UInt16 do
          x = load(:input)
          store(:dst, x)
        end
      end
      CR
        ec1, _o1, err1, path1 = Probe.run_probe(code1)
        ec1.should_not eq(0)
        err1.should contain("UInt16 element_type requires explicit params: declaration")
        err1.should contain("#{path1}:3:")

        # Omitted element_type: with store_trunc
        code2 = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile :narrow_u8, :sse2, params: {dst: Bytes, input: Bytes} do
          x = load(:input)
          store_trunc(:dst, x)
        end
      end
      CR
        ec2, _o2, err2, path2 = Probe.run_probe(code2)
        ec2.should_not eq(0)
        err2.should contain("store_trunc/store_sat need a 16- or 32-bit element_type")
        err2.should contain("#{path2}:3:")

        # Omitted params: on compile_float
        code3 = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_float :no_params_f32, :sse2 do
          sum_float(:input)
        end
      end
      CR
        ec3, _o3, err3, path3 = Probe.run_probe(code3)
        ec3.should_not eq(0)
        err3.should contain("an explicit params: named-tuple literal is required")
        err3.should contain("#{path3}:3:")
      end

      it "preserves Line-1 contracts while adding note:/help: and AST pinning for options and slice naming" do
        code_name = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile :BadName, :sse2 do
          x = load(:input)
          store(:dst, x)
        end
      end
      CR
        ec, _o, err, path = Probe.run_probe(code_name)
        ec.should_not eq(0)
        err.should contain("Error: SIMD kernel: invalid method name or trace option")
        err.should contain("note: method name :BadName")
        err.should contain("help: use a lower-case symbol")
        err.should contain("#{path}:3:")

        code_et = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile :bad_et, :sse2, element_type: Float16 do
          x = load(:input)
          store(:dst, x)
        end
      end
      CR
        ec, _o, err, path = Probe.run_probe(code_et)
        ec.should_not eq(0)
        err.should contain("Error: SIMD kernel: element_type must be UInt8, Int8, UInt16, Int16, UInt32, Int32, UInt64 or Int64")
        err.should contain("help: for floating-point graphs, pass element_type: Float32 or element_type: Float64")
        err.should contain("#{path}:3:")

        code_slice = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile :bad_slice_role, :sse2,
          params: {dst: Bytes, input: Bytes, weights: Bytes} do
          x = load(:input)
          store(:dst, x)
        end
      end
      CR
        ec, _o, err, path = Probe.run_probe(code_slice)
        ec.should_not eq(0)
        err.should contain("Error: SIMD kernel: bound parameter weights requires UInt8")
        err.should contain("note: weights was declared as Bytes, which is a slice type")
        err.should contain("help: extra slice sources must be named src_<name> (e.g. src_weights: Bytes)")
        err.should contain("#{path}:4:")
      end

      it "emits SUGGEST_ALIAS and cross-domain op hints pinned to the call site" do
        code_add = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile :bad_add, :sse2, params: {dst: Bytes, input: Bytes, src_b: Bytes} do
          x = load(:input)
          b = load(:src_b)
          y = add(x, b)
          store(:dst, y)
        end
      end
      CR
        ec, _o, err, path = Probe.run_probe(code_add)
        ec.should_not eq(0)
        err.should contain("Error: SIMD kernel: unsupported assignment or operand shape: unknown operation add")
        err.should contain("help: integer addition must specify overflow behavior: use add_wrap or add_sat (or add_float for floats)")
        err.should contain("#{path}:6:")

        code_sum = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile :bad_sum, :sse2, params: {dst: Bytes, input: Bytes} do
          x = load(:input)
          y = sum(x)
          store(:dst, y)
        end
      end
      CR
        ec, _o, err, path = Probe.run_probe(code_sum)
        ec.should_not eq(0)
        err.should contain("help: use sum_widen (full-width UInt64/Int64) or sum_wrap (lane-width wrapping, or sum_float for floats)")
        err.should contain("#{path}:5:")

        code_xdom_int = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile :bad_xdom_int, :sse2, params: {dst: Bytes, input: Bytes, src_b: Bytes} do
          x = load(:input)
          b = load(:src_b)
          y = add_float(x, b)
          store(:dst, y)
        end
      end
      CR
        ec, _o, err, path = Probe.run_probe(code_xdom_int)
        ec.should_not eq(0)
        err.should contain("help: add_float is a Float32/Float64 operation; pass element_type: Float32 or element_type: Float64")
        err.should contain("#{path}:6:")

        code_xdom_flt = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile :bad_xdom_flt, :sse2,
          params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)},
          element_type: Float32 do
          x = load(:input)
          b = load(:src_b)
          y = add_wrap(x, b)
          store(:dst, y)
        end
      end
      CR
        ec, _o, err, path = Probe.run_probe(code_xdom_flt)
        ec.should_not eq(0)
        err.should contain("help: add_wrap is an integer graph operation")
        err.should contain("#{path}:8:")
      end
    end
  end

  describe "DSL red-team regressions" do
    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "rejects non-slice input params cleanly instead of Division by 0" do
        code_f32_inferred = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_family :bad_in_f32, params: {input: Float32} do
          sum_float(:input)
        end
      end
      CR
        ec, _o, err, _path = Probe.run_probe(code_f32_inferred)
        ec.should_not eq(0)
        err.should contain("SIMD family: parameter input must be a Slice or Bytes (got Float32)")
        err.should_not contain("Division by 0")

        code_f32_explicit = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_family :bad_in_f32_exp, params: {input: Float32}, element_type: Float32 do
          sum_float(:input)
        end
      end
      CR
        ec2, _o2, err2, _path2 = Probe.run_probe(code_f32_explicit)
        ec2.should_not eq(0)
        err2.should contain("SIMD family: parameter input must be a Slice or Bytes (got Float32)")
        err2.should_not contain("Division by 0")

        code_f64 = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_family :bad_in_f64, params: {input: Float64} do
          sum_float(:input)
        end
      end
      CR
        ec3, _o3, err3, _path3 = Probe.run_probe(code_f64)
        ec3.should_not eq(0)
        err3.should contain("SIMD family: parameter input must be a Slice or Bytes (got Float64)")
        err3.should_not contain("Division by 0")

        code_u8 = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_family :bad_in_u8, params: {input: UInt8} do
          sum_widen(:input)
        end
      end
      CR
        ec4, _o4, err4, _path4 = Probe.run_probe(code_u8)
        ec4.should_not eq(0)
        err4.should contain("SIMD family: parameter input must be a Slice or Bytes (got UInt8)")
        err4.should_not contain("Division by 0")
      end

      it "rejects Slice(Int128) and asks for element_type on store_sat, store_round and a u8/i8 graph without dot_widen" do
        code_sat = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_family :sat_suggest,
          params: {dst: Bytes, input: Slice(Int16)} do
          x = load(:input)
          store_sat(:dst, x)
        end
      end
      CR
        ec1, _o1, err1, _p1 = Probe.run_probe(code_sat)
        ec1.should_not eq(0)
        err1.should contain("SIMD family: mixed parameter types (UInt8, Int16); specify element_type: explicitly (e.g. element_type: Int16)")

        code_round = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_family :round_suggest,
          params: {dst: Slice(Int32), input: Slice(Float32)} do
          x = load(:input)
          store_round(:dst, x)
        end
      end
      CR
        ec2, _o2, err2, _p2 = Probe.run_probe(code_round)
        ec2.should_not eq(0)
        err2.should contain("SIMD family: mixed parameter types (Int32, Float32); specify element_type: explicitly (e.g. element_type: Float32)")

        code_i128 = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_family :bad_i128,
          params: {dst: Slice(Int128), input: Slice(Int128)} do
          x = load(:input)
          store(:dst, x)
        end
      end
      CR
        ec3, _o3, err3, _p3 = Probe.run_probe(code_i128)
        ec3.should_not eq(0)
        err3.should contain("SIMD family: unsupported parameter type Slice(Int128) for dst")

        code_u8_i8_no_dot = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_family :bad_u8_i8,
          params: {dst: Slice(Int8), input: Bytes} do
          x = load(:input)
          store(:dst, x)
        end
      end
      CR
        ec4, _o4, err4, _p4 = Probe.run_probe(code_u8_i8_no_dot)
        ec4.should_not eq(0)
        err4.should contain("SIMD family: mixed parameter types (Int8, UInt8); specify element_type: explicitly")
      end
    end

    it "deduplicates zero float literals while preserving -0.0 and Float64 f32-vs-f64 precision" do
      if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
        code_dedup = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_float :dedup_zero, :sse2,
          params: {dst: Slice(Float32), input: Slice(Float32)},
          element_type: Float32, trace: true do
          x = load(:input)
          y = ((x + 0) + 0.0) + (0.0_f32 + 0.0_f64)
          store(:dst, y)
        end
      end
      CR
        ec1, out1, err1, _p1 = Probe.run_probe(code_dedup)
        ec1.should eq(0), "stderr: #{err1}"
        out1.scan(/hoist lit_\d+ reg=/).size.should eq(1)

        code_signed_zero = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_float :signed_zero_trace, :sse2,
          params: {dst: Slice(Float32), input: Slice(Float32)},
          element_type: Float32, trace: true do
          x = load(:input)
          store(:dst, choose(x > 0.0, 0.0_f32, -0.0_f32))
        end
      end
      CR
        ec2, out2, err2, _p2 = Probe.run_probe(code_signed_zero)
        ec2.should eq(0), "stderr: #{err2}"
        out2.scan(/hoist lit_\d+ reg=/).size.should eq(2)

        code_f64_f32_lit = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_float :f64_f32_lit_trace, :sse2,
          params: {dst: Slice(Float64), input: Slice(Float64)},
          element_type: Float64, trace: true do
          x = load(:input)
          store(:dst, choose(x > 0.0, 0.1_f32, 0.1))
        end
      end
      CR
        ec3, out3, err3, _p3 = Probe.run_probe(code_f64_f32_lit)
        ec3.should eq(0), "stderr: #{err3}"
        # 3 distinct literals: 0.0, 0.1_f32, and 0.1
        out3.scan(/hoist lit_\d+ reg=/).size.should eq(3)
      end

      backends = [SIMD::Backend::Scalar, SIMD::Backend::Auto]
      backends << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
      backends << SIMD::Backend::AVX2 if SIMD::CPU.supported?(SIMD::Backend::AVX2)
      n = 37
      f32_in = Slice(Float32).new(n) { |i| i.even? ? 1.0_f32 : -1.0_f32 }
      f32_dst = Slice(Float32).new(n, 0.0_f32)
      f64_in = Slice(Float64).new(n) { |i| i.even? ? 1.0_f64 : -1.0_f64 }
      f64_dst = Slice(Float64).new(n, 0.0_f64)

      backends.each do |backend|
        Test::Ergonomics::Kernels.rt07_signed_zero_f32(f32_dst, f32_in, backend: backend)
        n.times do |i|
          expected_bits = i.even? ? 0x00000000_u32 : 0x80000000_u32
          f32_dst[i].unsafe_as(UInt32).should eq(expected_bits)
        end

        Test::Ergonomics::Kernels.rt07_signed_zero_f64(f64_dst, f64_in, backend: backend)
        n.times do |i|
          expected_bits = i.even? ? 0x0000000000000000_u64 : 0x8000000000000000_u64
          f64_dst[i].unsafe_as(UInt64).should eq(expected_bits)
        end

        Test::Ergonomics::Kernels.rt07_f32_vs_f64_lit(f64_dst, f64_in, backend: backend)
        n.times do |i|
          expected_bits = i.even? ? Float64.new(0.1_f32).unsafe_as(UInt64) : 0.1_f64.unsafe_as(UInt64)
          f64_dst[i].unsafe_as(UInt64).should eq(expected_bits)
        end
      end
    end

    it "checks float post-store sugar, load() arity, and __simd_t_0 isolation" do
      # Runtime check for user variable __simd_t_0 in float kernel
      n = 35
      f32_in = Slice(Float32).new(n) { |i| i.to_f32 }
      f32_dst = Slice(Float32).new(n, 0.0_f32)
      Test::Ergonomics::Kernels.rt09c_float_user_temp(f32_dst, f32_in)
      n.times { |i| f32_dst[i].should eq(f32_in[i] + 1.0_f32) }

      if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
        # Float load() + 1.0 reports arity error, not undefined virtual value
        code_arity = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_float :flt_bad_load, :sse2,
          params: {dst: Slice(Float32), input: Slice(Float32)},
          element_type: Float32 do
          store(:dst, load() + 1.0_f32)
        end
      end
      CR
        ec1, _o1, err1, _p1 = Probe.run_probe(code_arity)
        ec1.should_not eq(0)
        err1.should contain("load expects 1 arguments")
        err1.should_not contain("undefined virtual value load()")

        # Illegal post-store assignment followed by sugared reduction must not hoist over y
        code_r1 = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_float :flt_post_store_assign, :sse2,
          params: {dst: Slice(Float32), input: Slice(Float32)},
          element_type: Float32 do
          x = load(:input)
          store(:dst, x + 1.0_f32)
          y = x + 2.0_f32
          sum_float(y + 3.0_f32)
        end
      end
      CR
        ec2, _o2, err2, _p2 = Probe.run_probe(code_r1)
        ec2.should_not eq(0)
        err2.should contain("follows the graph's output")
        err2.should_not contain("undefined virtual value y")

        # Float multi-output with inline sugar cleanly rejected
        code_multi = <<-CR
      require "SIMD/compiler"
      module Probe
        SIMD::Kernel::Compiler.compile_family :flt_multi_store,
          params: {dst: Slice(Float32), dst_b: Slice(Float32), input: Slice(Float32)} do
          x = load(:input)
          store(:dst, x + 1.0_f32)
          store(:dst_b, x + 2.0_f32)
        end
      end
      CR
        ec3, _o3, err3, _p3 = Probe.run_probe(code_multi)
        ec3.should_not eq(0)
        err3.should contain("a float graph takes one store")
      end
    end
  end

  describe "frontend validation of between bounds, options, lanes and keyword parameter names" do
    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "rejects non-symbol, literal, and undeclared/keyword bounds in compile_family between" do
        probes = [
          {"nested_expr", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt406_nested, params: {dst: Bytes, input: Bytes} do
              x = load(:input)
              m = between(x, 1 &+ 2, 10)
              store(:dst, choose(m, x, 0))
            end
          end
        CR
          {"literal_bounds", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt406_lit, params: {dst: Bytes, input: Bytes} do
              x = load(:input)
              m = between(x, 0, 10)
              store(:dst, choose(m, x, 0))
            end
          end
        CR
          {"undeclared_keyword_bounds", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt406_kw, params: {dst: Bytes, input: Bytes} do
              x = load(:input)
              m = between(x, :end, :out)
              store(:dst, choose(m, x, 0))
            end
          end
        CR
        ]
        probes.each do |tag, code|
          ec, _out, err, _path = Probe.run_probe(code)
          ec.should_not eq(0), "expected #{tag} to fail compilation"
          err.should contain("between requires declared scalar bound symbols"), "#{tag} got: #{err}"
          err.should_not contain("unexpected token"), "#{tag} leaked syntax error: #{err}"
        end
      end

      it "validates range_lowering and fold_linear upfront in compile_family for int and float" do
        probes = [
          {"u8_range", "SIMD family: range_lowering must be :saturating or :minmax", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt407_u8_rl,
              params: {dst: Bytes, input: Bytes}, range_lowering: :bogus do
              store(:dst, load(:input))
            end
          end
        CR
          {"f32_range", "SIMD family: range_lowering must be :saturating or :minmax", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt407_f32_rl,
              params: {dst: Slice(Float32), input: Slice(Float32)}, range_lowering: :bogus do
              store(:dst, load(:input))
            end
          end
        CR
          {"u8_fold", "SIMD family: fold_linear must be a Boolean literal", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt407_u8_fl,
              params: {dst: Bytes, input: Bytes}, fold_linear: :yes do
              store(:dst, load(:input))
            end
          end
        CR
          {"f32_fold", "SIMD family: fold_linear must be a Boolean literal", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt407_f32_fl,
              params: {dst: Slice(Float32), input: Slice(Float32)}, fold_linear: :yes do
              store(:dst, load(:input))
            end
          end
        CR
        ]
        probes.each do |tag, expected, code|
          ec, _out, err, _path = Probe.run_probe(code)
          ec.should_not eq(0), "expected #{tag} to fail compilation"
          err.should contain(expected), "#{tag} got: #{err}"
        end
      end

      it "rejects out-of-range lane counts and lane indices in compile_family load_lane" do
        probes = [
          {"zero_lanes", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt409_zero, params: {dst: Bytes, input: Bytes} do
              x = load_lane(:input, 0, 0)
              store(:dst, x)
            end
          end
        CR
          {"oob_lane", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt409_oob, params: {dst: Bytes, input: Bytes} do
              x = load_lane(:input, 2, 2)
              store(:dst, x)
            end
          end
        CR
        ]
        probes.each do |tag, code|
          ec, _out, err, _path = Probe.run_probe(code)
          ec.should_not eq(0), "expected #{tag} to fail compilation"
          err.should contain("load_lane(source, lane, lanes) takes 2, 3 or 4 lanes"), "#{tag} got: #{err}"
        end
      end

      it "reports Float32/Float64 diagnostic for store_round in integer compile_family and compile" do
        probes = [
          {"family_int", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt415_fam, params: {dst: Bytes, input: Bytes} do
              x = load(:input)
              store_round(:dst, x)
            end
          end
        CR
          {"direct_int", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile :rt415_dir, :sse2, params: {dst: Bytes, input: Bytes} do
              x = load(:input)
              store_round(:dst, x)
            end
          end
        CR
        ]
        probes.each do |tag, code|
          ec, _out, err, _path = Probe.run_probe(code)
          ec.should_not eq(0), "expected #{tag} to fail compilation"
          err.should contain("store_round is a Float32/Float64 operation"), "#{tag} got: #{err}"
        end
      end

      it "rejects Crystal reserved keywords as parameter names across compile_family, compile, and compile_float" do
        probes = [
          {"family_out", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt416_fam, params: {dst: Bytes, input: Bytes, out: UInt8} do
              x = load(:input)
              store(:dst, x &+ :out)
            end
          end
        CR
          {"compile_out", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile :rt416_int, :sse2, params: {dst: Bytes, input: Bytes, out: UInt8} do
              x = load(:input)
              store(:dst, x &+ :out)
            end
          end
        CR
          {"compile_float_end", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_float :rt416_flt, :sse2,
              params: {dst: Slice(Float32), input: Slice(Float32), end: Float32},
              element_type: Float32 do
              x = load(:input)
              store(:dst, x + :end)
            end
          end
        CR
        ]
        probes.each do |tag, code|
          ec, _out, err, _path = Probe.run_probe(code)
          ec.should_not eq(0), "expected #{tag} to fail compilation"
          err.should contain("is a Crystal reserved keyword"), "#{tag} got: #{err}"
        end
      end
    end
  end

  describe "frontend validation of alignof/offsetof parameter names, load_lane literals and slice bounds" do
    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "rejects alignof, instance_alignof, and offsetof as parameter names across compile_family, compile, and compile_float" do
        %w(alignof instance_alignof offsetof).each do |kw|
          probes = [
            {"family_#{kw}", <<-CR},
            require "SIMD/compiler"
            module Probe
              SIMD::Kernel::Compiler.compile_family :rt506_fam_#{kw}, params: {dst: Bytes, input: Bytes, #{kw}: UInt8} do
                x = load(:input)
                store(:dst, x &+ :#{kw})
              end
            end
          CR
            {"compile_#{kw}", <<-CR},
            require "SIMD/compiler"
            module Probe
              SIMD::Kernel::Compiler.compile :rt506_int_#{kw}, :sse2, params: {dst: Bytes, input: Bytes, #{kw}: UInt8} do
                x = load(:input)
                store(:dst, x &+ :#{kw})
              end
            end
          CR
            {"compile_float_#{kw}", <<-CR},
            require "SIMD/compiler"
            module Probe
              SIMD::Kernel::Compiler.compile_float :rt506_flt_#{kw}, :sse2,
                params: {dst: Slice(Float32), input: Slice(Float32), #{kw}: Float32},
                element_type: Float32 do
                x = load(:input)
                store(:dst, x + :#{kw})
              end
            end
          CR
          ]
          probes.each do |tag, code|
            ec, _out, err, _path = Probe.run_probe(code)
            ec.should_not eq(0), "expected #{tag} to fail compilation"
            err.should contain("is a Crystal reserved keyword"), "#{tag} got: #{err}"
            err.should_not contain("unexpected token"), "#{tag} leaked syntax error: #{err}"
          end
        end
      end

      it "rejects float and suffixed-integer literals in compile_family load_lane without macro to_i tracebacks" do
        probes = [
          {"lanes_float", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt507_lanes_f, params: {dst: Bytes, input: Bytes} do
              x = load_lane(:input, 0, 2.0)
              store(:dst, x)
            end
          end
        CR
          {"lanes_suffixed", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt507_lanes_s, params: {dst: Bytes, input: Bytes} do
              x = load_lane(:input, 0, 2_u8)
              store(:dst, x)
            end
          end
        CR
          {"lane_float", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt507_lane_f, params: {dst: Bytes, input: Bytes} do
              x = load_lane(:input, 0.0, 2)
              store(:dst, x)
            end
          end
        CR
          {"lane_suffixed", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt507_lane_s, params: {dst: Bytes, input: Bytes} do
              x = load_lane(:input, 0_u8, 2)
              store(:dst, x)
            end
          end
        CR
        ]
        probes.each do |tag, code|
          ec, _out, err, _path = Probe.run_probe(code)
          ec.should_not eq(0), "expected #{tag} to fail compilation"
          err.should contain("load_lane(source, lane, lanes) takes 2, 3 or 4 lanes"), "#{tag} got: #{err}"
          err.should_not contain("to_i"), "#{tag} leaked to_i traceback: #{err}"
        end
      end

      it "rejects declared slice parameters as between bounds in compile_family and compile" do
        family_probes = [
          {"family_src_a", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt508_fam_src,
              params: {dst: Bytes, input: Bytes, src_a: Bytes, hi: UInt8} do
              x = load(:input)
              m = between(x, :src_a, :hi)
              store(:dst, choose(m, x, 0))
            end
          end
        CR
          {"family_dst_a", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile_family :rt508_fam_dst,
              params: {dst: Bytes, dst_a: Bytes, input: Bytes, lo: UInt8} do
              x = load(:input)
              m = between(x, :lo, :dst_a)
              store(:dst, choose(m, x, 0))
              store(:dst_a, x)
            end
          end
        CR
        ]
        family_probes.each do |tag, code|
          ec, _out, err, _path = Probe.run_probe(code)
          ec.should_not eq(0), "expected #{tag} to fail compilation"
          err.should contain("between requires declared scalar bound symbols"), "#{tag} got: #{err}"
          err.should_not contain("no overload matches"), "#{tag} leaked type error: #{err}"
          err.should_not contain("undefined method"), "#{tag} leaked type error: #{err}"
        end

        compile_probes = [
          {"compile_src_a", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile :rt508_dir_src, :sse2,
              params: {dst: Bytes, input: Bytes, src_a: Bytes, hi: UInt8} do
              x = load(:input)
              m = between(x, :src_a, :hi)
              store(:dst, choose(m, x, 0))
            end
          end
        CR
          {"compile_dst_a", <<-CR},
          require "SIMD/compiler"
          module Probe
            SIMD::Kernel::Compiler.compile :rt508_dir_dst, :sse2,
              params: {dst: Bytes, dst_a: Bytes, input: Bytes, lo: UInt8} do
              x = load(:input)
              m = between(x, :lo, :dst_a)
              store(:dst, choose(m, x, 0))
              store(:dst_a, x)
            end
          end
        CR
        ]
        compile_probes.each do |tag, code|
          ec, _out, err, _path = Probe.run_probe(code)
          ec.should_not eq(0), "expected #{tag} to fail compilation"
          err.should contain("invalid bound parameter"), "#{tag} got: #{err}"
          err.should_not contain("no overload matches"), "#{tag} leaked type error: #{err}"
          err.should_not contain("undefined method"), "#{tag} leaked type error: #{err}"
        end
      end
    end
  end
end
