require "file_utils"
require "./spec_helper"
require "../src/simd/compiler"

module CompilerParityKernels
  # Axis 2: visibility / private_kernels
  {% if flag?(:aarch64) %}
    SIMD::KernelCompiler.compile :priv_int_add, :neon,
      params: {dst: Bytes, input: Bytes, delta: UInt8},
      scalar_only: true,
      visibility: :private do
      x = load(:input)
      store(:dst, add_wrap(x, :delta))
    end

    SIMD::KernelCompiler.compile_float :priv_flt_add, :neon,
      params: {dst: Slice(Float32), input: Slice(Float32), delta: Float32},
      scalar_only: true,
      visibility: :private do
      x = load(:input)
      store(:dst, x + :delta)
    end
  {% else %}
    SIMD::KernelCompiler.compile :priv_int_add, :sse2,
      params: {dst: Bytes, input: Bytes, delta: UInt8},
      scalar_only: true,
      visibility: :private do
      x = load(:input)
      store(:dst, add_wrap(x, :delta))
    end

    SIMD::KernelCompiler.compile_float :priv_flt_add, :sse2,
      params: {dst: Slice(Float32), input: Slice(Float32), delta: Float32},
      scalar_only: true,
      visibility: :private do
      x = load(:input)
      store(:dst, x + :delta)
    end
  {% end %}

  SIMD::KernelCompiler.compile_family :priv_fam_int,
    params: {dst: Bytes, input: Bytes, delta: UInt8},
    private_kernels: true do
    x = load(:input)
    store(:dst, add_wrap(x, :delta))
  end

  SIMD::KernelCompiler.compile_family :priv_fam_flt,
    params: {dst: Slice(Float32), input: Slice(Float32), delta: Float32},
    private_kernels: true do
    x = load(:input)
    store(:dst, x + :delta)
  end

  def self.call_priv_int_add(dst : Bytes, input : Bytes, delta : UInt8) : Nil
    priv_int_add(dst, input, delta)
  end

  def self.call_priv_flt_add(dst : Slice(Float32), input : Slice(Float32), delta : Float32) : Nil
    priv_flt_add(dst, input, delta)
  end

  # Axis 3: fuse_fma parity on compile_float and compile_family
  {% if flag?(:x86_64) %}
    SIMD::KernelCompiler.compile_float :flt_fma_direct_avx2, :avx2,
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)},
      fuse_fma: true do
      a = load(:input)
      bv = load(:src_b)
      cv = load(:src_c)
      store(:dst, (a * bv) + cv)
    end
  {% elsif flag?(:aarch64) %}
    SIMD::KernelCompiler.compile_float :flt_fma_direct_neon, :neon,
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)},
      fuse_fma: true do
      a = load(:input)
      bv = load(:src_b)
      cv = load(:src_c)
      store(:dst, (a * bv) + cv)
    end
  {% end %}

  SIMD::KernelCompiler.compile_family :flt_fma_family,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)},
    fuse_fma: true do
    a = load(:input)
    bv = load(:src_b)
    cv = load(:src_c)
    store(:dst, (a * bv) + cv)
  end

  # Axis 5: SIMD_TEST_HIGH_REGISTERS=1 parity (x86-64 AVX-512)
  {% if flag?(:x86_64) %}
    SIMD::KernelCompiler.compile :int_avx512_add, :avx512,
      params: {dst: Bytes, input: Bytes, src_b: Bytes} do
      x = load(:input)
      y = load(:src_b)
      store(:dst, add_wrap(x, y))
    end

    SIMD::KernelCompiler.compile_float :flt_avx512_add, :avx512,
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)} do
      x = load(:input)
      y = load(:src_b)
      store(:dst, x + y)
    end

    SIMD::KernelCompiler.compile_family :int_fam_add,
      params: {dst: Bytes, input: Bytes, src_b: Bytes} do
      x = load(:input)
      y = load(:src_b)
      store(:dst, add_wrap(x, y))
    end

    SIMD::KernelCompiler.compile_family :flt_fam_add,
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)} do
      x = load(:input)
      y = load(:src_b)
      store(:dst, x + y)
    end
  {% end %}

  # Axis 6: expression sugar parity (clamp)
  {% if flag?(:aarch64) %}
    SIMD::KernelCompiler.compile :int_clamp_direct, :neon,
      params: {dst: Bytes, input: Bytes, lo: UInt8, hi: UInt8} do
      x = load(:input)
      store(:dst, clamp(x, :lo, :hi))
    end

    SIMD::KernelCompiler.compile_float :flt_clamp_direct, :neon,
      params: {dst: Slice(Float32), input: Slice(Float32), lo: Float32, hi: Float32} do
      x = load(:input)
      store(:dst, clamp(x, :lo, :hi))
    end
  {% else %}
    SIMD::KernelCompiler.compile :int_clamp_direct, :sse2,
      params: {dst: Bytes, input: Bytes, lo: UInt8, hi: UInt8} do
      x = load(:input)
      store(:dst, clamp(x, :lo, :hi))
    end

    SIMD::KernelCompiler.compile_float :flt_clamp_direct, :sse2,
      params: {dst: Slice(Float32), input: Slice(Float32), lo: Float32, hi: Float32} do
      x = load(:input)
      store(:dst, clamp(x, :lo, :hi))
    end
  {% end %}

  SIMD::KernelCompiler.compile_family :int_clamp_family,
    params: {dst: Bytes, input: Bytes, lo: UInt8, hi: UInt8} do
    x = load(:input)
    store(:dst, clamp(x, :lo, :hi))
  end

  SIMD::KernelCompiler.compile_family :flt_clamp_family,
    params: {dst: Slice(Float32), input: Slice(Float32), lo: Float32, hi: Float32} do
    x = load(:input)
    store(:dst, clamp(x, :lo, :hi))
  end
end

private module CompilerParityProbe
  REPO_ROOT  = File.expand_path("..", __DIR__)
  SRC_PATH   = File.join(REPO_ROOT, "src")
  BASE_CPATH = `crystal env CRYSTAL_PATH`.strip
  PROBE_SEQ  = Atomic(Int32).new(0)
  TARGET_ISA = {% if flag?(:aarch64) %} ":neon" {% else %} ":sse2" {% end %}
  FLOAT_SCAL = "false"

  def self.run(tag : String, body : String, extra_env : Hash(String, String)? = nil) : {Int32, String, String}
    seq = PROBE_SEQ.add(1)
    base = ENV["TMPDIR"]? || Dir.tempdir
    dir = File.join(base, "compiler_parity_#{Process.pid}_#{seq}_#{tag}")
    FileUtils.mkdir_p(dir)
    src = File.join(dir, "#{tag}.cr")
    out_bin = File.join(dir, "#{tag}.bin")
    File.write(src, "require \"simd/compiler\"\n#{body}\n")
    env = {"CRYSTAL_PATH" => "#{SRC_PATH}#{Process::PATH_DELIMITER}#{BASE_CPATH}"}
    extra_env.try(&.each { |k, v| env[k] = v })
    stdout = IO::Memory.new
    stderr = IO::Memory.new
    status = Process.run("crystal", ["build", "--no-codegen", "-o", out_bin, src], env: env, output: stdout, error: stderr)
    {status.exit_code, stdout.to_s, stderr.to_s}
  ensure
    FileUtils.rm_rf(dir) if dir
  end

  def self.gpr_graph(n_sources : Int32, elem : String, op : String) : {String, String}
    slice_t = elem == "UInt8" ? "Bytes" : "Slice(#{elem})"
    params = String.build do |io|
      io << "{dst: " << slice_t << ", input: " << slice_t
      (1...n_sources).each { |i| io << ", src_" << ('a'.ord + i - 1).chr << ": " << slice_t }
      io << "}"
    end
    body = String.build do |io|
      io << "  a0 = load(:input)\n"
      (1...n_sources).each do |i|
        io << "  v" << i << " = load(:src_" << ('a'.ord + i - 1).chr << ")\n"
        io << "  a" << i << " = " << op << "(a" << (i - 1) << ", v" << i << ")\n"
      end
      io << "  store(:dst, a" << (n_sources - 1) << ")"
    end
    {params, body}
  end
end

describe "Dual-compiler parity (compile, compile_float, compile_family)" do
  # Axis 1: Option validation (masked_tail)
  describe "Axis 1: masked_tail option validation" do
    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "rejects masked_tail: 0, -1, and :auto identically across compile, compile_float, and compile_family" do
        ["0", "-1", ":auto"].each_with_index do |bad, idx|
          c1, _, e1 = CompilerParityProbe.run("mt_int_#{idx}", <<-CR)
            module MtInt#{idx}
              SIMD::KernelCompiler.compile :k, #{CompilerParityProbe::TARGET_ISA},
                params: {dst: Bytes, input: Bytes}, masked_tail: #{bad} do
                x = load(:input)
                store(:dst, x)
              end
            end
          CR
          c1.should_not eq(0)
          e1.should contain("masked_tail must be a Boolean literal or a positive integer literal")

          c2, _, e2 = CompilerParityProbe.run("mt_flt_#{idx}", <<-CR)
            module MtFlt#{idx}
              SIMD::KernelCompiler.compile_float :k, #{CompilerParityProbe::TARGET_ISA},
                params: {dst: Slice(Float32), input: Slice(Float32)},
                scalar_only: #{CompilerParityProbe::FLOAT_SCAL}, masked_tail: #{bad} do
                x = load(:input)
                store(:dst, x)
              end
            end
          CR
          c2.should_not eq(0)
          e2.should contain("masked_tail must be a Boolean literal or a positive integer literal")

          c3, _, e3 = CompilerParityProbe.run("mt_fam_#{idx}", <<-CR)
            module MtFam#{idx}
              SIMD::KernelCompiler.compile_family :k,
                params: {dst: Bytes, input: Bytes}, masked_tail: #{bad} do
                x = load(:input)
                store(:dst, x)
              end
            end
          CR
          c3.should_not eq(0)
          e3.should contain("masked_tail must be a Boolean literal or a positive integer literal")
        end
      end
    end
  end

  # Axis 2: Option validation (visibility / private_kernels)
  describe "Axis 2: visibility and private_kernels parity" do
    it "allows private compiled kernels internally and keeps compile_family dispatchers public" do
      src_u8 = Fixture.bytes(45)
      dst1 = Bytes.new(45, 0_u8)
      dst2 = Bytes.new(45, 0_u8)
      CompilerParityKernels.call_priv_int_add(dst1, src_u8, 7_u8)
      CompilerParityKernels.priv_fam_int(dst2, src_u8, 7_u8)
      dst1.should eq(dst2)

      src_f32 = Fixture.floats(45)
      fdst1 = Slice(Float32).new(45, 0.0_f32)
      fdst2 = Slice(Float32).new(45, 0.0_f32)
      CompilerParityKernels.call_priv_flt_add(fdst1, src_f32, 2.5_f32)
      CompilerParityKernels.priv_fam_flt(fdst2, src_f32, 2.5_f32)
      fdst1.should eq(fdst2)
    end

    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "rejects invalid visibility and non-Bool private_kernels" do
        c1, _, e1 = CompilerParityProbe.run("vis_int", <<-CR)
          module VisInt
            SIMD::KernelCompiler.compile :k, #{CompilerParityProbe::TARGET_ISA},
              params: {dst: Bytes, input: Bytes}, visibility: :protected do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        c1.should_not eq(0)
        e1.should contain("visibility must be :public or :private")

        c2, _, e2 = CompilerParityProbe.run("vis_flt", <<-CR)
          module VisFlt
            SIMD::KernelCompiler.compile_float :k, #{CompilerParityProbe::TARGET_ISA},
              params: {dst: Slice(Float32), input: Slice(Float32)},
              scalar_only: #{CompilerParityProbe::FLOAT_SCAL}, visibility: :protected do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        c2.should_not eq(0)
        e2.should contain("visibility must be :public or :private")

        c3, _, e3 = CompilerParityProbe.run("vis_fam", <<-CR)
          module VisFam
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: Bytes, input: Bytes}, private_kernels: :yes do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        c3.should_not eq(0)
        e3.should contain("private_kernels must be a Boolean literal")
      end

      it "hides visibility: :private kernels and private_kernels: true tier helpers from external callers" do
        c1, _, e1 = CompilerParityProbe.run("hide_int", <<-CR)
          module HideInt
            SIMD::KernelCompiler.compile :secret, #{CompilerParityProbe::TARGET_ISA},
              params: {dst: Bytes, input: Bytes}, scalar_only: true, visibility: :private do
              x = load(:input)
              store(:dst, x)
            end
          end
          HideInt.secret(Bytes.new(4), Bytes.new(4))
        CR
        c1.should_not eq(0)
        e1.should contain("private method 'secret'")

        c2, _, e2 = CompilerParityProbe.run("hide_flt", <<-CR)
          module HideFlt
            SIMD::KernelCompiler.compile_float :secret, #{CompilerParityProbe::TARGET_ISA},
              params: {dst: Slice(Float32), input: Slice(Float32)}, scalar_only: true, visibility: :private do
              x = load(:input)
              store(:dst, x)
            end
          end
          HideFlt.secret(Slice(Float32).new(4, 0.0_f32), Slice(Float32).new(4, 0.0_f32))
        CR
        c2.should_not eq(0)
        e2.should contain("private method 'secret'")

        c3, _, e3 = CompilerParityProbe.run("hide_fam", <<-CR)
          module HideFam
            SIMD::KernelCompiler.compile_family :pub_disp,
              params: {dst: Bytes, input: Bytes} do
              x = load(:input)
              store(:dst, x)
            end
          end
          HideFam.pub_disp_scalar(Bytes.new(4), Bytes.new(4))
        CR
        c3.should_not eq(0)
        e3.should contain("private method 'pub_disp_scalar'")

        c4, _, e4 = CompilerParityProbe.run("show_fam_optout", <<-CR)
          module ShowFam
            SIMD::KernelCompiler.compile_family :pub_disp,
              params: {dst: Bytes, input: Bytes}, private_kernels: false do
              x = load(:input)
              store(:dst, x)
            end
          end
          ShowFam.pub_disp_scalar(Bytes.new(4), Bytes.new(4))
        CR
        c4.should eq(0), "expected private_kernels: false opt-out to expose tier helper: \#{e4}"
      end
    end
  end

  # Axis 3: Option validation (fuse_fma)
  describe "Axis 3: fuse_fma option validation and fusion behavior" do
    it "produces bit-exact Math.fma results across compile_float and compile_family" do
      [0, 1, 7, 16, 33, 65].each do |n|
        a = Fixture.floats(n, 1)
        b = Fixture.floats(n, 7)
        c = Fixture.floats(n, 13)
        d_family = Slice(Float32).new(n, 0.0_f32)
        d_scalar = Slice(Float32).new(n, 0.0_f32)

        CompilerParityKernels.flt_fma_family(d_family, a, b, c)
        CompilerParityKernels.flt_fma_family(d_scalar, a, b, c, backend: SIMD::Backend::Scalar)

        n.times do |i|
          expected = Math.fma(a[i], b[i], c[i])
          d_scalar[i].should eq(expected)
          d_family[i].should eq(expected)
        end

        {% if flag?(:x86_64) %}
          if SIMD::CPU.fma?
            d_direct = Slice(Float32).new(n, 0.0_f32)
            CompilerParityKernels.flt_fma_direct_avx2(d_direct, a, b, c)
            d_direct.should eq(d_scalar)
          end
        {% elsif flag?(:aarch64) %}
          d_direct = Slice(Float32).new(n, 0.0_f32)
          CompilerParityKernels.flt_fma_direct_neon(d_direct, a, b, c)
          d_direct.should eq(d_scalar)
        {% end %}
      end
    end

    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "rejects fuse_fma: true on integer graphs and non-Bool fuse_fma on all three compilers" do
        c1, _, e1 = CompilerParityProbe.run("fma_int_true", <<-CR)
          module FmaIntTrue
            SIMD::KernelCompiler.compile :k, #{CompilerParityProbe::TARGET_ISA},
              params: {dst: Bytes, input: Bytes}, fuse_fma: true do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        c1.should_not eq(0)
        e1.should contain("fuse_fma is only supported for Float32 and Float64 graphs")

        c2, _, e2 = CompilerParityProbe.run("fma_int_bad", <<-CR)
          module FmaIntBad
            SIMD::KernelCompiler.compile :k, #{CompilerParityProbe::TARGET_ISA},
              params: {dst: Bytes, input: Bytes}, fuse_fma: :yes do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        c2.should_not eq(0)
        e2.should contain("fuse_fma must be a Boolean literal")

        c3, _, e3 = CompilerParityProbe.run("fma_flt_bad", <<-CR)
          module FmaFltBad
            SIMD::KernelCompiler.compile_float :k, #{CompilerParityProbe::TARGET_ISA},
              params: {dst: Slice(Float32), input: Slice(Float32)},
              scalar_only: #{CompilerParityProbe::FLOAT_SCAL}, fuse_fma: :yes do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        c3.should_not eq(0)
        e3.should contain("fuse_fma must be a Boolean literal")

        c4, _, e4 = CompilerParityProbe.run("fma_fam_int", <<-CR)
          module FmaFamInt
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: Bytes, input: Bytes}, fuse_fma: true do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        c4.should_not eq(0)
        e4.should contain("fuse_fma is only supported for Float32 and Float64 families")

        c5, _, e5 = CompilerParityProbe.run("fma_fam_bad", <<-CR)
          module FmaFamBad
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: Slice(Float32), input: Slice(Float32)}, fuse_fma: :yes do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        c5.should_not eq(0)
        e5.should contain("fuse_fma must be a Boolean literal")
      end
    end
  end

  # Axis 4: Trace output (trace: true / trace: :family)
  describe "Axis 4: trace output parity" do
    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "emits matching trace headers/footers and rejects invalid trace values" do
        c1, o1, e1 = CompilerParityProbe.run("tr_int", <<-CR)
          module TrInt
            SIMD::KernelCompiler.compile :k_int, #{CompilerParityProbe::TARGET_ISA},
              params: {dst: Bytes, input: Bytes}, trace: true do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        c1.should eq(0), e1
        o1.should contain("SIMD ALLOCATION k_int ")
        o1.should contain("END SIMD ALLOCATION")

        c2, o2, e2 = CompilerParityProbe.run("tr_flt", <<-CR)
          module TrFlt
            SIMD::KernelCompiler.compile_float :k_flt, #{CompilerParityProbe::TARGET_ISA},
              params: {dst: Slice(Float32), input: Slice(Float32)},
              scalar_only: #{CompilerParityProbe::FLOAT_SCAL}, trace: true do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        c2.should eq(0), e2
        o2.should contain("SIMD ALLOCATION k_flt ")
        o2.should contain("END SIMD ALLOCATION")

        c3, o3, e3 = CompilerParityProbe.run("tr_fam_summary", <<-CR)
          module TrFamSummary
            SIMD::KernelCompiler.compile_family :k_fam,
              params: {dst: Bytes, input: Bytes}, trace: :family do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        c3.should eq(0), e3
        o3.should contain("SIMD FAMILY k_fam element_type=UInt8 tiers=")
        o3.should_not contain("SIMD ALLOCATION")

        c4, o4, e4 = CompilerParityProbe.run("tr_fam_full", <<-CR)
          module TrFamFull
            SIMD::KernelCompiler.compile_family :k_fam_full,
              params: {dst: Bytes, input: Bytes}, trace: true do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        c4.should eq(0), e4
        o4.should contain("SIMD FAMILY k_fam_full element_type=UInt8 tiers=")
        o4.should contain("SIMD ALLOCATION k_fam_full_")
        o4.should contain("END SIMD ALLOCATION")

        b1, _, be1 = CompilerParityProbe.run("tr_int_bad", <<-CR)
          module TrIntBad
            SIMD::KernelCompiler.compile :k, #{CompilerParityProbe::TARGET_ISA},
              params: {dst: Bytes, input: Bytes}, trace: :verbose do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        b1.should_not eq(0)
        be1.should contain("invalid method name or trace option")

        b2, _, be2 = CompilerParityProbe.run("tr_flt_bad", <<-CR)
          module TrFltBad
            SIMD::KernelCompiler.compile_float :k, #{CompilerParityProbe::TARGET_ISA},
              params: {dst: Slice(Float32), input: Slice(Float32)},
              scalar_only: #{CompilerParityProbe::FLOAT_SCAL}, trace: :verbose do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        b2.should_not eq(0)
        be2.should contain("trace and scalar_only must be Boolean literals")

        b3, _, be3 = CompilerParityProbe.run("tr_fam_bad", <<-CR)
          module TrFamBad
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: Bytes, input: Bytes}, trace: :verbose do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        b3.should_not eq(0)
        be3.should contain("trace must be true, false, or :family")
      end
    end
  end

  # Axis 5: SIMD_TEST_HIGH_REGISTERS=1 parity (x86-64 only)
  {% if flag?(:x86_64) %}
    describe "Axis 5: SIMD_TEST_HIGH_REGISTERS=1 parity" do
      it "matches scalar references across AVX-512 direct and family kernels when AVX-512 is available" do
        [0, 1, 15, 16, 31, 63, 64, 65, 129].each do |n|
          a_u8 = Fixture.bytes(n, 0x1111_u32)
          b_u8 = Fixture.bytes(n, 0x2222_u32)
          d_fam_auto = Bytes.new(n, 0_u8)
          d_fam_scalar = Bytes.new(n, 0_u8)
          CompilerParityKernels.int_fam_add(d_fam_auto, a_u8, b_u8)
          CompilerParityKernels.int_fam_add(d_fam_scalar, a_u8, b_u8, backend: SIMD::Backend::Scalar)
          d_fam_auto.should eq(d_fam_scalar)

          a_f32 = Fixture.floats(n, 3)
          b_f32 = Fixture.floats(n, 11)
          f_fam_auto = Slice(Float32).new(n, 0.0_f32)
          f_fam_scalar = Slice(Float32).new(n, 0.0_f32)
          CompilerParityKernels.flt_fam_add(f_fam_auto, a_f32, b_f32)
          CompilerParityKernels.flt_fam_add(f_fam_scalar, a_f32, b_f32, backend: SIMD::Backend::Scalar)
          f_fam_auto.should eq(f_fam_scalar)

          if SIMD::CPU.avx512?
            d_avx512 = Bytes.new(n, 0_u8)
            CompilerParityKernels.int_avx512_add(d_avx512, a_u8, b_u8)
            d_avx512.should eq(d_fam_scalar)

            f_avx512 = Slice(Float32).new(n, 0.0_f32)
            CompilerParityKernels.flt_avx512_add(f_avx512, a_f32, b_f32)
            f_avx512.should eq(f_fam_scalar)
          end
        end
      end

      if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
        it "renumbers AVX-512 integer and float kernels to zmm16..zmm31 under SIMD_TEST_HIGH_REGISTERS=1" do
          int_src = <<-CR
            module HighRegInt
              SIMD::KernelCompiler.compile :k_hi_int, :avx512,
                params: {dst: Bytes, input: Bytes, src_b: Bytes}, trace: true do
                x = load(:input)
                y = load(:src_b)
                store(:dst, add_wrap(x, y))
              end
            end
          CR

          c_hi, o_hi, e_hi = CompilerParityProbe.run("hi_int_1", int_src, {"SIMD_TEST_HIGH_REGISTERS" => "1"})
          c_hi.should eq(0), e_hi
          o_hi.should contain("zmm16")

          c_lo, o_lo, e_lo = CompilerParityProbe.run("hi_int_0", int_src, {"SIMD_TEST_HIGH_REGISTERS" => "0"})
          c_lo.should eq(0), e_lo
          o_lo.should_not contain("zmm16")

          flt_src = <<-CR
            module HighRegFlt
              SIMD::KernelCompiler.compile_float :k_hi_flt, :avx512,
                params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, trace: true do
                x = load(:input)
                y = load(:src_b)
                store(:dst, x + y)
              end
            end
          CR

          cf_hi, of_hi, ef_hi = CompilerParityProbe.run("hi_flt_1", flt_src, {"SIMD_TEST_HIGH_REGISTERS" => "1"})
          cf_hi.should eq(0), ef_hi
          of_hi.should contain("reg=%zmm16")

          cf_lo, of_lo, ef_lo = CompilerParityProbe.run("hi_flt_0", flt_src, {"SIMD_TEST_HIGH_REGISTERS" => "0"})
          cf_lo.should eq(0), ef_lo
          of_lo.should contain("SIMD ALLOCATION k_hi_flt :avx512")
          of_lo.should contain("reg=%zmm0")
          of_lo.should_not contain("reg=%zmm16")
          of_lo.should_not contain("zmm16")
        end
      end
    end
  {% end %}

  # Axis 6: Expression sugar parity (clamp, &&/||)
  describe "Axis 6: expression sugar parity (clamp, &&/||)" do
    it "executes clamp(x, lo, hi) identically across compile, compile_float, and compile_family" do
      [0, 1, 15, 16, 33, 65].each do |n|
        src_u8 = Fixture.bytes(n, 0xCAFE_u32)
        d_int_direct = Bytes.new(n, 0_u8)
        d_int_fam = Bytes.new(n, 0_u8)
        CompilerParityKernels.int_clamp_direct(d_int_direct, src_u8, 40_u8, 200_u8)
        CompilerParityKernels.int_clamp_family(d_int_fam, src_u8, 40_u8, 200_u8)
        d_int_direct.should eq(d_int_fam)
        n.times { |i| d_int_fam[i].should eq(src_u8[i].clamp(40_u8, 200_u8)) }

        src_f32 = Fixture.floats(n, 5)
        d_flt_direct = Slice(Float32).new(n, 0.0_f32)
        d_flt_fam = Slice(Float32).new(n, 0.0_f32)
        CompilerParityKernels.flt_clamp_direct(d_flt_direct, src_f32, -2.0_f32, 2.0_f32)
        CompilerParityKernels.flt_clamp_family(d_flt_fam, src_f32, -2.0_f32, 2.0_f32)
        d_flt_direct.should eq(d_flt_fam)
        n.times { |i| d_flt_fam[i].should eq(src_f32[i].clamp(-2.0_f32, 2.0_f32)) }
      end
    end

    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "rejects 2-argument clamp and &&/|| identically across compile, compile_float, and compile_family" do
        [
          {"clamp2_int", "SIMD::KernelCompiler.compile :k, #{CompilerParityProbe::TARGET_ISA}, params: {dst: Bytes, input: Bytes, lo: UInt8} do\n  x = load(:input)\n  store(:dst, clamp(x, :lo))\nend"},
          {"clamp2_flt", "SIMD::KernelCompiler.compile_float :k, #{CompilerParityProbe::TARGET_ISA}, params: {dst: Slice(Float32), input: Slice(Float32), lo: Float32}, scalar_only: #{CompilerParityProbe::FLOAT_SCAL} do\n  x = load(:input)\n  store(:dst, clamp(x, :lo))\nend"},
          {"clamp2_fam_int", "SIMD::KernelCompiler.compile_family :k, params: {dst: Bytes, input: Bytes, lo: UInt8} do\n  x = load(:input)\n  store(:dst, clamp(x, :lo))\nend"},
          {"clamp2_fam_flt", "SIMD::KernelCompiler.compile_family :k, params: {dst: Slice(Float32), input: Slice(Float32), lo: Float32} do\n  x = load(:input)\n  store(:dst, clamp(x, :lo))\nend"},
        ].each do |tag, snippet|
          code, _, err = CompilerParityProbe.run(tag, "module M_#{tag}\n#{snippet}\nend")
          code.should_not eq(0)
          err.should contain("clamp expects 3 arguments")
        end

        ["&&", "||"].each_with_index do |op, idx|
          [
            {"logic_int_#{idx}", "SIMD::KernelCompiler.compile :k, #{CompilerParityProbe::TARGET_ISA}, params: {input: Bytes, lo: UInt8, hi: UInt8} do\n  x = load(:input)\n  m = (x >= :lo) #{op} (x <= :hi)\n  count_match(m)\nend"},
            {"logic_flt_#{idx}", "SIMD::KernelCompiler.compile_float :k, #{CompilerParityProbe::TARGET_ISA}, params: {input: Slice(Float32), lo: Float32, hi: Float32}, scalar_only: #{CompilerParityProbe::FLOAT_SCAL} do\n  x = load(:input)\n  m = (x >= :lo) #{op} (x <= :hi)\n  count_match(m)\nend"},
            {"logic_fam_int_#{idx}", "SIMD::KernelCompiler.compile_family :k, params: {input: Bytes, lo: UInt8, hi: UInt8} do\n  x = load(:input)\n  m = (x >= :lo) #{op} (x <= :hi)\n  count_match(m)\nend"},
            {"logic_fam_flt_#{idx}", "SIMD::KernelCompiler.compile_family :k, params: {input: Slice(Float32), lo: Float32, hi: Float32} do\n  x = load(:input)\n  m = (x >= :lo) #{op} (x <= :hi)\n  count_match(m)\nend"},
          ].each do |tag, snippet|
            code, _, err = CompilerParityProbe.run(tag, "module M_#{tag}\n#{snippet}\nend")
            code.should_not eq(0)
            err.should contain("use & or | for lane-wise mask logic instead of && or ||")
          end
        end
      end
    end
  end

  # Axis 7: x86-64 GPR boundary enforcement: 15 registers, 14 on macOS,
  # whose ABI keeps rbp as the frame pointer (x86-64 only)
  {% if flag?(:x86_64) %}
    describe "Axis 7: x86-64 GPR boundary enforcement" do
      if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
        it "accepts the GPR budget and rejects one operand more across compile, compile_float, and compile_family" do
          # The probes compile for this x86-64 host; gpr_graph(n) needs n + 3 GPRs.
          budget = {% if flag?(:darwin) %}14{% else %}15{% end %}
          pfit_int, bfit_int = CompilerParityProbe.gpr_graph(budget - 3, "UInt8", "add_wrap")
          cfit_int, _, efit_int = CompilerParityProbe.run("gprfit_int", <<-CR)
            module GprFitInt
              SIMD::KernelCompiler.compile :kfit, :avx2, params: #{pfit_int} do
              #{bfit_int}
              end
            end
          CR
          cfit_int.should eq(0), efit_int

          pover_int, bover_int = CompilerParityProbe.gpr_graph(budget - 2, "UInt8", "add_wrap")
          cover_int, _, eover_int = CompilerParityProbe.run("gprover_int", <<-CR)
            module GprOverInt
              SIMD::KernelCompiler.compile :kover, :avx2, params: #{pover_int} do
              #{bover_int}
              end
            end
          CR
          cover_int.should_not eq(0)
          eover_int.should contain("exceed the #{budget} general registers available")

          pfit_flt, bfit_flt = CompilerParityProbe.gpr_graph(budget - 3, "Float32", "add_float")
          cfit_flt, _, efit_flt = CompilerParityProbe.run("gprfit_flt", <<-CR)
            module GprFitFlt
              SIMD::KernelCompiler.compile_float :kfit, :avx2, params: #{pfit_flt} do
              #{bfit_flt}
              end
            end
          CR
          cfit_flt.should eq(0), efit_flt

          cover_flt, _, eover_flt = CompilerParityProbe.run("gprover_flt", <<-CR)
            module GprOverFlt
              SIMD::KernelCompiler.compile_float :kover, :avx512, params: #{pfit_flt}, masked_tail: 1 do
              #{bfit_flt}
              end
            end
          CR
          cover_flt.should_not eq(0)
          eover_flt.should contain("exceed the #{budget} x86-64 GPRs available")

          cfit_fam_int, _, efit_fam_int = CompilerParityProbe.run("gprfit_fam_int", <<-CR)
            module GprFitFamInt
              SIMD::KernelCompiler.compile_family :kfit, params: #{pfit_int} do
              #{bfit_int}
              end
            end
          CR
          cfit_fam_int.should eq(0), efit_fam_int

          cfit_fam_flt, _, efit_fam_flt = CompilerParityProbe.run("gprfit_fam_flt", <<-CR)
            module GprFitFamFlt
              SIMD::KernelCompiler.compile_family :kfit, params: #{pfit_flt}, masked_tail: false do
              #{bfit_flt}
              end
            end
          CR
          cfit_fam_flt.should eq(0), efit_fam_flt

          cover_fam_int, _, eover_fam_int = CompilerParityProbe.run("gprover_fam_int", <<-CR)
            module GprOverFamInt
              SIMD::KernelCompiler.compile_family :kover, params: #{pover_int} do
              #{bover_int}
              end
            end
          CR
          cover_fam_int.should_not eq(0)
          eover_fam_int.should contain("exceed the #{budget} general registers available")

          cover_fam_flt, _, eover_fam_flt = CompilerParityProbe.run("gprover_fam_flt", <<-CR)
            module GprOverFamFlt
              SIMD::KernelCompiler.compile_family :kover, params: #{pfit_flt}, masked_tail: 1 do
              #{bfit_flt}
              end
            end
          CR
          cover_fam_flt.should_not eq(0)
          eover_fam_flt.should contain("exceed the #{budget} x86-64 GPRs available")
        end
      end
    end
  {% end %}
end
