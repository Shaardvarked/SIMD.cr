require "spec"
require "file_utils"
require "../src/SIMD/compiler"

{% if flag?(:aarch64) %}
  module Test::ARM64::Integer::Kernels
    SIMD::Kernel::Compiler.compile :packed_u8_neon, :neon,
      params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8} do
      values = load(:input)
      pred = between(values, :low, :high)
      store_packed(:dst, pred)
    end

    SIMD::Kernel::Compiler.compile :packed_u8_scalar, :neon,
      scalar_only: true,
      params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8} do
      values = load(:input)
      pred = between(values, :low, :high)
      store_packed(:dst, pred)
    end

    SIMD::Kernel::Compiler.compile :packed_u8_first_neon, :neon,
      params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8} do
      values = load(:input)
      pred = between(values, :low, :high)
      store_packed(:dst, pred)
      first_match(pred)
    end

    SIMD::Kernel::Compiler.compile :packed_u8_first_scalar, :neon,
      scalar_only: true,
      params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8} do
      values = load(:input)
      pred = between(values, :low, :high)
      store_packed(:dst, pred)
      first_match(pred)
    end

    SIMD::Kernel::Compiler.compile :packed_i8_neon, :neon,
      element_type: Int8,
      params: {dst: Bytes, input: Slice(Int8), low: Int8, high: Int8} do
      values = load(:input)
      pred = between(values, :low, :high)
      store_packed(:dst, pred)
    end

    SIMD::Kernel::Compiler.compile :packed_i8_scalar, :neon,
      element_type: Int8,
      scalar_only: true,
      params: {dst: Bytes, input: Slice(Int8), low: Int8, high: Int8} do
      values = load(:input)
      pred = between(values, :low, :high)
      store_packed(:dst, pred)
    end

    SIMD::Kernel::Compiler.compile :packed_u16_neon, :neon,
      element_type: UInt16,
      params: {dst: Bytes, input: Slice(UInt16), low: UInt16, high: UInt16} do
      values = load(:input)
      pred = between(values, :low, :high)
      store_packed(:dst, pred)
    end

    SIMD::Kernel::Compiler.compile :packed_u16_scalar, :neon,
      element_type: UInt16,
      scalar_only: true,
      params: {dst: Bytes, input: Slice(UInt16), low: UInt16, high: UInt16} do
      values = load(:input)
      pred = between(values, :low, :high)
      store_packed(:dst, pred)
    end

    SIMD::Kernel::Compiler.compile :dot_u8_neon, :neon,
      params: {input: Bytes, src_b: Bytes} do
      dot_widen(load(:input), load(:src_b))
    end

    SIMD::Kernel::Compiler.compile :dot_u8_scalar, :neon,
      scalar_only: true,
      params: {input: Bytes, src_b: Bytes} do
      dot_widen(load(:input), load(:src_b))
    end

    SIMD::Kernel::Compiler.compile :dot_u8_neon_dotprod, :neon,
      dotprod: true,
      params: {input: Bytes, src_b: Bytes} do
      dot_widen(load(:input), load(:src_b))
    end

    SIMD::Kernel::Compiler.compile :dot_i8_neon, :neon,
      element_type: Int8,
      params: {input: Slice(Int8), src_b: Slice(Int8)} do
      dot_widen(load(:input), load(:src_b))
    end

    SIMD::Kernel::Compiler.compile :dot_i8_scalar, :neon,
      element_type: Int8,
      scalar_only: true,
      params: {input: Slice(Int8), src_b: Slice(Int8)} do
      dot_widen(load(:input), load(:src_b))
    end

    SIMD::Kernel::Compiler.compile :dot_i8_neon_dotprod, :neon,
      element_type: Int8,
      dotprod: true,
      params: {input: Slice(Int8), src_b: Slice(Int8)} do
      dot_widen(load(:input), load(:src_b))
    end

    SIMD::Kernel::Compiler.compile :dot_mixed_neon, :neon,
      params: {input: Bytes, src_b: Slice(Int8)} do
      dot_widen(load(:input), load(:src_b))
    end

    SIMD::Kernel::Compiler.compile :dot_mixed_scalar, :neon,
      scalar_only: true,
      params: {input: Bytes, src_b: Slice(Int8)} do
      dot_widen(load(:input), load(:src_b))
    end

    SIMD::Kernel::Compiler.compile :dot_mixed_neon_i8mm, :neon,
      i8mm: true,
      params: {input: Bytes, src_b: Slice(Int8)} do
      dot_widen(load(:input), load(:src_b))
    end
  end
{% end %}

private module Probe
  @@crystal_path : String? = nil

  private def self.crystal_path : String
    @@crystal_path ||= begin
      cp_io = IO::Memory.new
      Process.run("crystal", ["env", "CRYSTAL_PATH"], output: cp_io)
      repo_root = File.expand_path("..", __DIR__)
      "#{File.join(repo_root, "src")}#{Process::PATH_DELIMITER}#{cp_io.to_s.strip}"
    end
  end

  def self.expect_rejected(code : String, expected_substring : String, target : String? = nil) : Nil
    dir = File.tempname("simd_arm64_int_reject")
    FileUtils.mkdir_p(dir)
    begin
      src = File.join(dir, "probe.cr")
      out_bin = File.join(dir, "probe_out")
      File.write(src, "require \"SIMD/compiler\"\n#{code}\n")

      args = ["build"]
      if t = target
        # -Dgc_none keeps the cross-compile from requiring gc/boehm, whose
        # compile-time pkg-config call fails on a Windows host; the emitted
        # kernels are the same.
        args << "--cross-compile" << "--target" << t << "-Dgc_none"
      else
        args << "--no-codegen"
      end
      args << "-o" << out_bin << src

      stdout = IO::Memory.new
      stderr = IO::Memory.new
      status = Process.run("crystal", args, env: {"CRYSTAL_PATH" => crystal_path}, output: stdout, error: stderr)
      combined = stdout.to_s + stderr.to_s
      status.success?.should be_false, "Expected compilation failure for:\n#{code}\nOutput:\n#{combined}"
      combined.should contain(expected_substring)
    ensure
      FileUtils.rm_rf(dir)
    end
  end
end

describe "ARM64 integer kernel compiler (NEON store_packed, DotProd, I8MM)" do
  {% if flag?(:aarch64) %}
    it "matches scalar for NEON store_packed on UInt8, Int8, and UInt16" do
      sizes = [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 130]
      sizes.each do |n|
        packed_len = (n + 7) // 8

        u8_in = Bytes.new(n) { |i| ((i * 37 + 11) & 0xFF).to_u8 }
        u8_neon = Bytes.new(packed_len, 0xAA_u8)
        u8_scal = Bytes.new(packed_len, 0xAA_u8)
        Test::ARM64::Integer::Kernels.packed_u8_neon(u8_neon, u8_in, 40_u8, 180_u8)
        Test::ARM64::Integer::Kernels.packed_u8_scalar(u8_scal, u8_in, 40_u8, 180_u8)
        u8_neon.should eq(u8_scal)

        u8_f_neon = Bytes.new(packed_len, 0xAA_u8)
        u8_f_scal = Bytes.new(packed_len, 0xAA_u8)
        f_neon = Test::ARM64::Integer::Kernels.packed_u8_first_neon(u8_f_neon, u8_in, 100_u8, 140_u8)
        f_scal = Test::ARM64::Integer::Kernels.packed_u8_first_scalar(u8_f_scal, u8_in, 100_u8, 140_u8)
        u8_f_neon.should eq(u8_f_scal)
        f_neon.should eq(f_scal)

        i8_in = Slice(Int8).new(n) { |i| (((i * 29) & 0xFF) - 128).to_i8 }
        i8_neon = Bytes.new(packed_len, 0xAA_u8)
        i8_scal = Bytes.new(packed_len, 0xAA_u8)
        Test::ARM64::Integer::Kernels.packed_i8_neon(i8_neon, i8_in, -45_i8, 60_i8)
        Test::ARM64::Integer::Kernels.packed_i8_scalar(i8_scal, i8_in, -45_i8, 60_i8)
        i8_neon.should eq(i8_scal)

        u16_in = Slice(UInt16).new(n) { |i| ((i * 1021 + 17) & 0xFFFF).to_u16 }
        u16_neon = Bytes.new(packed_len, 0xAA_u8)
        u16_scal = Bytes.new(packed_len, 0xAA_u8)
        Test::ARM64::Integer::Kernels.packed_u16_neon(u16_neon, u16_in, 5000_u16, 45000_u16)
        Test::ARM64::Integer::Kernels.packed_u16_scalar(u16_scal, u16_in, 5000_u16, 45000_u16)
        u16_neon.should eq(u16_scal)
      end
    end

    it "matches scalar for baseline NEON, DotProd, and I8MM dot_widen kernels" do
      sizes = [0, 1, 15, 16, 17, 63, 64, 65, 128, 257]
      sizes.each do |n|
        u8_a = Bytes.new(n) { |i| ((i * 53 + 7) & 0xFF).to_u8 }
        u8_b = Bytes.new(n) { |i| ((i * 97 + 13) & 0xFF).to_u8 }
        i8_a = Slice(Int8).new(n) { |i| (((i * 41 + 3) & 0xFF) - 128).to_i8 }
        i8_b = Slice(Int8).new(n) { |i| (((i * 71 + 19) & 0xFF) - 128).to_i8 }

        u8_ref = Test::ARM64::Integer::Kernels.dot_u8_scalar(u8_a, u8_b)
        Test::ARM64::Integer::Kernels.dot_u8_neon(u8_a, u8_b).should eq(u8_ref)
        if SIMD::CPU.dotprod?
          Test::ARM64::Integer::Kernels.dot_u8_neon_dotprod(u8_a, u8_b).should eq(u8_ref)
        end

        i8_ref = Test::ARM64::Integer::Kernels.dot_i8_scalar(i8_a, i8_b)
        Test::ARM64::Integer::Kernels.dot_i8_neon(i8_a, i8_b).should eq(i8_ref)
        if SIMD::CPU.dotprod?
          Test::ARM64::Integer::Kernels.dot_i8_neon_dotprod(i8_a, i8_b).should eq(i8_ref)
        end

        mix_ref = Test::ARM64::Integer::Kernels.dot_mixed_scalar(u8_a, i8_b)
        Test::ARM64::Integer::Kernels.dot_mixed_neon(u8_a, i8_b).should eq(mix_ref)
        if SIMD::CPU.i8mm?
          Test::ARM64::Integer::Kernels.dot_mixed_neon_i8mm(u8_a, i8_b).should eq(mix_ref)
        end
      end

      # Multi-chunk strip-mining boundary test (> 4096 blocks = 65536 bytes) with max magnitudes.
      big_n = 65_569
      if SIMD::CPU.dotprod?
        max_u8 = Bytes.new(big_n, 255_u8)
        Test::ARM64::Integer::Kernels.dot_u8_neon_dotprod(max_u8, max_u8).should eq(big_n.to_u64 * 255_u64 * 255_u64)

        min_i8 = Slice(Int8).new(big_n, -128_i8)
        Test::ARM64::Integer::Kernels.dot_i8_neon_dotprod(min_i8, min_i8).should eq(big_n.to_i64 * 128_i64 * 128_i64)
      end

      if SIMD::CPU.i8mm?
        max_u8 = Bytes.new(big_n, 255_u8)
        min_i8 = Slice(Int8).new(big_n, -128_i8)
        Test::ARM64::Integer::Kernels.dot_mixed_neon_i8mm(max_u8, min_i8).should eq(big_n.to_i64 * 255_i64 * -128_i64)
      end
    end
  {% end %}

  it "rejects invalid dotprod and i8mm option combinations at compile time" do
    {% if flag?(:x86_64) %}
      Probe.expect_rejected(<<-CR, "dotprod: true requires :neon")
        module Invalid::DotProd::ISA
          SIMD::Kernel::Compiler.compile :bad_dp_x86, :avx2,
            dotprod: true,
            params: {input: Bytes, src_b: Bytes} do
            dot_widen(load(:input), load(:src_b))
          end
        end
      CR

      Probe.expect_rejected(<<-CR, "i8mm: true requires :neon")
        module Invalid::I8MM::ISA
          SIMD::Kernel::Compiler.compile :bad_i8mm_x86, :avx2,
            i8mm: true,
            params: {input: Bytes, src_b: Slice(Int8)} do
            dot_widen(load(:input), load(:src_b))
          end
        end
      CR
    {% end %}

    Probe.expect_rejected(<<-CR, "dotprod is only supported for integer NEON dot_widen graphs")
      module Invalid::DotProd::Floating
        SIMD::Kernel::Compiler.compile :bad_dp_f32, :neon,
          element_type: Float32,
          dotprod: true,
          params: {input: Slice(Float32), src_b: Slice(Float32)} do
          dot_float(load(:input), load(:src_b))
        end
      end
    CR

    Probe.expect_rejected(<<-CR, "i8mm is only supported for integer NEON dot_widen graphs")
      module Invalid::I8MM::Floating
        SIMD::Kernel::Compiler.compile :bad_i8mm_f64, :neon,
          element_type: Float64,
          i8mm: true,
          params: {input: Slice(Float64), src_b: Slice(Float64)} do
          dot_float(load(:input), load(:src_b))
        end
      end
    CR
  end

  it "rejects invalid dotprod and i8mm graphs that reach AArch64 codegen" do
    # Off AArch64 these cross-compile, which needs LLVM 16 (src/SIMD/core.cr).
    {% unless flag?(:aarch64) || compare_versions(Crystal::LLVM_VERSION, "16.0.0") >= 0 %}
      pending!("targeting AArch64 needs LLVM 16")
    {% end %}
    arm_target = {% if flag?(:aarch64) %} nil {% else %} "aarch64-unknown-linux-gnu" {% end %}

    Probe.expect_rejected(<<-CR, "dotprod and i8mm cannot both be true", target: arm_target)
      module Invalid::Extensions
        SIMD::Kernel::Compiler.compile :bad_both, :neon,
          dotprod: true,
          i8mm: true,
          params: {input: Bytes, src_b: Bytes} do
          dot_widen(load(:input), load(:src_b))
        end
      end
    CR

    Probe.expect_rejected(<<-CR, "dotprod: true needs :neon and a UInt8 or Int8 dot_widen graph", target: arm_target)
      module Invalid::DotProd::Terminal
        SIMD::Kernel::Compiler.compile :bad_dp_sum, :neon,
          dotprod: true,
          params: {input: Bytes} do
          sum_widen(load(:input))
        end
      end
    CR

    Probe.expect_rejected(<<-CR, "dotprod: true needs :neon and a UInt8 or Int8 dot_widen graph", target: arm_target)
      module Invalid::DotProd::Width
        SIMD::Kernel::Compiler.compile :bad_dp_u16, :neon,
          element_type: UInt16,
          dotprod: true,
          params: {input: Slice(UInt16), src_b: Slice(UInt16)} do
          dot_widen(load(:input), load(:src_b))
        end
      end
    CR

    Probe.expect_rejected(<<-CR, "dotprod: true does not support mixed UInt8 x Int8 dot_widen", target: arm_target)
      module Invalid::DotProd::Mixed
        SIMD::Kernel::Compiler.compile :bad_dp_mixed, :neon,
          dotprod: true,
          params: {input: Bytes, src_b: Slice(Int8)} do
          dot_widen(load(:input), load(:src_b))
        end
      end
    CR

    Probe.expect_rejected(<<-CR, "i8mm: true requires a mixed UInt8 x Int8 dot_widen graph", target: arm_target)
      module Invalid::I8MM::Homogeneous
        SIMD::Kernel::Compiler.compile :bad_i8mm_u8, :neon,
          i8mm: true,
          params: {input: Bytes, src_b: Bytes} do
          dot_widen(load(:input), load(:src_b))
        end
      end
    CR

    Probe.expect_rejected(<<-CR, "i8mm: true needs :neon and a mixed UInt8 x Int8 dot_widen graph", target: arm_target)
      module Invalid::I8MM::Signed
        SIMD::Kernel::Compiler.compile :bad_i8mm_i8, :neon,
          element_type: Int8,
          i8mm: true,
          params: {input: Slice(Int8), src_b: Slice(Int8)} do
          dot_widen(load(:input), load(:src_b))
        end
      end
    CR
  end
end
