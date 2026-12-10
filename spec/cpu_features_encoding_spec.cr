require "json"
require "./spec_helper"

# Spec-only bridge to exercise SIMD::CPU.apply_disabled directly against
# synthetic x86-64 and AArch64 feature masks on any host architecture.
module SIMD::CPU
  # :nodoc:
  def self._encoding_spec_apply_disabled(detected : Feature, setting : String?) : Feature
    apply_disabled(detected, setting)
  end
end

describe "SIMD::CPU PCLMULQDQ, VPCLMULQDQ, GFNI and PMULL features, and SIMD::Validation" do
  all_x86 = SIMD::CPU::Feature::SSE2 |
            SIMD::CPU::Feature::SSSE3 |
            SIMD::CPU::Feature::SSE41 |
            SIMD::CPU::Feature::AVX2 |
            SIMD::CPU::Feature::POPCNT |
            SIMD::CPU::Feature::AVX512 |
            SIMD::CPU::Feature::AVX512VNNI |
            SIMD::CPU::Feature::AVXVNNI |
            SIMD::CPU::Feature::FMA |
            SIMD::CPU::Feature::AVX512VBMI |
            SIMD::CPU::Feature::AVX512POPCNT |
            SIMD::CPU::Feature::BMI2 |
            SIMD::CPU::Feature::AVX512CD |
            SIMD::CPU::Feature::AVX512VBMI2 |
            SIMD::CPU::Feature::PCLMULQDQ |
            SIMD::CPU::Feature::VPCLMULQDQ |
            SIMD::CPU::Feature::GFNI

  all_arm64 = SIMD::CPU::Feature::NEON |
              SIMD::CPU::Feature::DOTPROD |
              SIMD::CPU::Feature::I8MM |
              SIMD::CPU::Feature::SVE |
              SIMD::CPU::Feature::SVE2 |
              SIMD::CPU::Feature::PMULL

  it "defines PCLMULQDQ, VPCLMULQDQ, GFNI, and PMULL as distinct UInt32 flag bits" do
    flags = [
      SIMD::CPU::Feature::SSE2,
      SIMD::CPU::Feature::SSSE3,
      SIMD::CPU::Feature::SSE41,
      SIMD::CPU::Feature::AVX2,
      SIMD::CPU::Feature::POPCNT,
      SIMD::CPU::Feature::AVX512,
      SIMD::CPU::Feature::NEON,
      SIMD::CPU::Feature::AVX512VNNI,
      SIMD::CPU::Feature::AVXVNNI,
      SIMD::CPU::Feature::FMA,
      SIMD::CPU::Feature::AVX512VBMI,
      SIMD::CPU::Feature::AVX512POPCNT,
      SIMD::CPU::Feature::DOTPROD,
      SIMD::CPU::Feature::I8MM,
      SIMD::CPU::Feature::SVE,
      SIMD::CPU::Feature::SVE2,
      SIMD::CPU::Feature::BMI2,
      SIMD::CPU::Feature::AVX512CD,
      SIMD::CPU::Feature::AVX512VBMI2,
      SIMD::CPU::Feature::PCLMULQDQ,
      SIMD::CPU::Feature::VPCLMULQDQ,
      SIMD::CPU::Feature::GFNI,
      SIMD::CPU::Feature::PMULL,
    ]

    sizeof(SIMD::CPU::Feature).should eq(4)
    flags.size.should eq(23)
    flags.map(&.value).uniq.size.should eq(flags.size)

    flags.each do |flag|
      flag.value.should be > 0_u32
      (flag.value & (flag.value - 1_u32)).should eq(0_u32)
    end

    SIMD::CPU::Feature::PCLMULQDQ.value.should eq(SIMD::CPU::Feature::AVX512VBMI2.value << 1)
    SIMD::CPU::Feature::VPCLMULQDQ.value.should eq(SIMD::CPU::Feature::PCLMULQDQ.value << 1)
    SIMD::CPU::Feature::GFNI.value.should eq(SIMD::CPU::Feature::VPCLMULQDQ.value << 1)
    SIMD::CPU::Feature::PMULL.value.should eq(SIMD::CPU::Feature::GFNI.value << 1)

    all_x86.pclmulqdq?.should be_true
    all_x86.vpclmulqdq?.should be_true
    all_x86.gfni?.should be_true
    all_x86.pmull?.should be_false

    all_arm64.pmull?.should be_true
    all_arm64.pclmulqdq?.should be_false
    all_arm64.vpclmulqdq?.should be_false
    all_arm64.gfni?.should be_false
  end

  it "exposes query methods consistent with SIMD::CPU.features and hierarchy invariants" do
    feats = SIMD::CPU.features
    SIMD::CPU.pclmulqdq?.should eq(feats.pclmulqdq? && feats.sse2?)
    SIMD::CPU.vpclmulqdq?.should eq(feats.vpclmulqdq? && feats.pclmulqdq? && feats.avx2?)
    SIMD::CPU.vpclmulqdq_avx512?.should eq(feats.vpclmulqdq? && feats.pclmulqdq? && SIMD::CPU.avx512?)
    SIMD::CPU.gfni?.should eq(feats.gfni? && feats.sse2?)
    SIMD::CPU.gfni_avx2?.should eq(feats.gfni? && feats.avx2?)
    SIMD::CPU.gfni_avx512?.should eq(feats.gfni? && SIMD::CPU.avx512?)
    SIMD::CPU.pmull?.should eq(feats.pmull? && feats.neon?)

    if SIMD::CPU.vpclmulqdq_avx512?
      SIMD::CPU.vpclmulqdq?.should be_true
      SIMD::CPU.pclmulqdq?.should be_true
      SIMD::CPU.avx512?.should be_true
    end

    if SIMD::CPU.vpclmulqdq?
      SIMD::CPU.pclmulqdq?.should be_true
      SIMD::CPU.supported?(SIMD::Backend::AVX2).should be_true
    end

    if SIMD::CPU.pclmulqdq?
      SIMD::CPU.supported?(SIMD::Backend::SSE2).should be_true
    end

    if SIMD::CPU.gfni_avx512?
      SIMD::CPU.gfni_avx2?.should be_true
      SIMD::CPU.gfni?.should be_true
      SIMD::CPU.avx512?.should be_true
    end

    if SIMD::CPU.gfni_avx2?
      SIMD::CPU.gfni?.should be_true
      SIMD::CPU.supported?(SIMD::Backend::AVX2).should be_true
    end

    if SIMD::CPU.gfni?
      SIMD::CPU.supported?(SIMD::Backend::SSE2).should be_true
    end

    if SIMD::CPU.pmull?
      SIMD::CPU.supported?(SIMD::Backend::NEON).should be_true
    end
  end

  it "enforces platform-gated detection invariants" do
    hw = SIMD::CPU.hardware_features

    {% if flag?(:x86_64) %}
      hw.pmull?.should be_false
      SIMD::CPU.pmull?.should be_false

      if hw.vpclmulqdq?
        hw.pclmulqdq?.should be_true
        hw.avx2?.should be_true
      end

      hw.pclmulqdq?.should be_true if SIMD::CPU.pclmulqdq?
      hw.vpclmulqdq?.should be_true if SIMD::CPU.vpclmulqdq?
      hw.gfni?.should be_true if SIMD::CPU.gfni?
    {% elsif flag?(:aarch64) %}
      hw.pclmulqdq?.should be_false
      hw.vpclmulqdq?.should be_false
      hw.gfni?.should be_false

      SIMD::CPU.pclmulqdq?.should be_false
      SIMD::CPU.vpclmulqdq?.should be_false
      SIMD::CPU.vpclmulqdq_avx512?.should be_false
      SIMD::CPU.gfni?.should be_false
      SIMD::CPU.gfni_avx2?.should be_false
      SIMD::CPU.gfni_avx512?.should be_false

      hw.neon?.should be_true if hw.pmull?
      hw.pmull?.should be_true if SIMD::CPU.pmull?
    {% end %}
  end

  it "handles PCLMULQDQ, VPCLMULQDQ, GFNI and PMULL tokens and cascading rules in apply_disabled" do
    # Empty or nil setting leaves features unchanged.
    SIMD::CPU._encoding_spec_apply_disabled(all_x86, nil).should eq(all_x86)
    SIMD::CPU._encoding_spec_apply_disabled(all_x86, "").should eq(all_x86)
    SIMD::CPU._encoding_spec_apply_disabled(all_x86, " , ").should eq(all_x86)
    SIMD::CPU._encoding_spec_apply_disabled(all_arm64, nil).should eq(all_arm64)

    # Disabling pclmulqdq / clmul / pclmul clears PCLMULQDQ and cascades to VPCLMULQDQ.
    {"pclmulqdq", "clmul", "pclmul", " PCLMULQDQ ", " ClMul "}.each do |token|
      res = SIMD::CPU._encoding_spec_apply_disabled(all_x86, token)
      res.pclmulqdq?.should be_false
      res.vpclmulqdq?.should be_false
      res.gfni?.should be_true
      res.avx2?.should be_true
      res.avx512?.should be_true
      res.sse2?.should be_true
    end

    # Disabling vpclmulqdq / vpclmul clears only VPCLMULQDQ, leaving 128-bit PCLMULQDQ active.
    {"vpclmulqdq", "vpclmul", " VPCLMULQDQ "}.each do |token|
      res = SIMD::CPU._encoding_spec_apply_disabled(all_x86, token)
      res.vpclmulqdq?.should be_false
      res.pclmulqdq?.should be_true
      res.gfni?.should be_true
      res.avx2?.should be_true
      res.avx512?.should be_true
    end

    # Disabling gfni clears only GFNI.
    {"gfni", " GFNI "}.each do |token|
      res = SIMD::CPU._encoding_spec_apply_disabled(all_x86, token)
      res.gfni?.should be_false
      res.pclmulqdq?.should be_true
      res.vpclmulqdq?.should be_true
      res.avx2?.should be_true
      res.avx512?.should be_true
      res.sse2?.should be_true
    end

    # Disabling pmull clears only PMULL, leaving NEON and other ARM64 features active.
    {"pmull", " PMULL "}.each do |token|
      res = SIMD::CPU._encoding_spec_apply_disabled(all_arm64, token)
      res.pmull?.should be_false
      res.neon?.should be_true
      res.dotprod?.should be_true
      res.i8mm?.should be_true
      res.sve?.should be_true
      res.sve2?.should be_true
    end

    # Disabling avx512 / avx512f preserves AVX2, PCLMULQDQ, VPCLMULQDQ, and GFNI.
    {"avx512", "avx512f"}.each do |token|
      res = SIMD::CPU._encoding_spec_apply_disabled(all_x86, token)
      res.avx512?.should be_false
      res.avx2?.should be_true
      res.pclmulqdq?.should be_true
      res.vpclmulqdq?.should be_true
      res.gfni?.should be_true
    end

    # Disabling avx2 cascades to VPCLMULQDQ, while preserving legacy PCLMULQDQ and GFNI.
    no_avx2 = SIMD::CPU._encoding_spec_apply_disabled(all_x86, "avx2")
    no_avx2.avx2?.should be_false
    no_avx2.avx512?.should be_false
    no_avx2.vpclmulqdq?.should be_false
    no_avx2.pclmulqdq?.should be_true
    no_avx2.gfni?.should be_true
    no_avx2.sse2?.should be_true

    # Disabling sse2 cascades to PCLMULQDQ, VPCLMULQDQ, and GFNI, preserving POPCNT and BMI2.
    no_sse2 = SIMD::CPU._encoding_spec_apply_disabled(all_x86, "sse2")
    no_sse2.sse2?.should be_false
    no_sse2.pclmulqdq?.should be_false
    no_sse2.vpclmulqdq?.should be_false
    no_sse2.gfni?.should be_false
    no_sse2.popcnt?.should be_true
    no_sse2.bmi2?.should be_true

    # Disabling neon cascades to PMULL.
    no_neon = SIMD::CPU._encoding_spec_apply_disabled(all_arm64, "neon")
    no_neon.neon?.should be_false
    no_neon.pmull?.should be_false
    no_neon.dotprod?.should be_false
    no_neon.i8mm?.should be_false
    no_neon.sve?.should be_false
    no_neon.sve2?.should be_false

    # "all" clears every bit on both architectures.
    SIMD::CPU._encoding_spec_apply_disabled(all_x86, "all").should eq(SIMD::CPU::Feature::None)
    SIMD::CPU._encoding_spec_apply_disabled(all_arm64, "all").should eq(SIMD::CPU::Feature::None)

    # Disabling never enables undetected features.
    sse2_only = SIMD::CPU::Feature::SSE2
    SIMD::CPU._encoding_spec_apply_disabled(sse2_only, "pclmulqdq,vpclmulqdq,gfni,pmull").should eq(SIMD::CPU::Feature::SSE2)

    # Unknown tokens raise ArgumentError.
    expect_raises(ArgumentError, /unknown SIMD_DISABLE_FEATURES entry/) do
      SIMD::CPU._encoding_spec_apply_disabled(all_x86, "gfni2")
    end
  end

  it "computes SIMD::Validation.bytesize_u64 from the runtime element size, including for union-typed slices" do
    SIMD::Validation.bytesize_u64(Bytes.new(3)).should eq(3_u64)
    SIMD::Validation.bytesize_u64(Slice(Float64).new(5)).should eq(40_u64)
    SIMD::Validation.bytesize_u64(Slice(UInt16).new(0)).should eq(0_u64)

    # A union-typed slice has no single T (family validation iterates mixed-type
    # Tuples); each member must still count its own element size.
    slices = [Bytes.new(7), Slice(Int32).new(7), Slice(Float64).new(3), Slice(Int32).new(0)] of Bytes | Slice(Int32) | Slice(Float64)
    slices.map { |s| SIMD::Validation.bytesize_u64(s) }.should eq([7_u64, 28_u64, 24_u64, 0_u64])
  end

  it "exposes public SIMD::Validation.validate_writable! for writable and read-only slices" do
    # Writable non-empty slices pass.
    writable_bytes = Bytes.new(16, 0_u8)
    SIMD::Validation.validate_writable!(writable_bytes).should be_nil

    writable_u64 = Slice(UInt64).new(4, 0_u64)
    SIMD::Validation.validate_writable!(writable_u64).should be_nil

    # Empty writable slices pass; empty read-only slices raise ArgumentError (stdlib-aligned).
    SIMD::Validation.validate_writable!(Bytes.empty).should be_nil
    expect_raises(ArgumentError, /read-only/) do
      SIMD::Validation.validate_writable!("".to_slice)
    end

    # Non-empty read-only slices raise ArgumentError.
    ro_bytes = "immutable".to_slice
    ro_bytes.read_only?.should be_true
    expect_raises(ArgumentError, /read-only/) do
      SIMD::Validation.validate_writable!(ro_bytes)
    end

    ro_u64 = Slice(UInt64).new(writable_u64.to_unsafe, writable_u64.size, read_only: true)
    ro_u64.read_only?.should be_true
    expect_raises(ArgumentError, /read-only/) do
      SIMD::Validation.validate_writable!(ro_u64)
    end
  end

  if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
    it "honors PCLMULQDQ and VPCLMULQDQ SIMD_DISABLE_FEATURES tokens in subprocesses" do
      repo_root = File.expand_path("..", __DIR__)
      src_path = File.join(repo_root, "src")
      tmp_dir = ENV["TMPDIR"]? || Dir.tempdir
      probe_src = File.join(tmp_dir, "encoding_cpu_probe_#{Process.pid}.cr")
      probe_bin = File.join(tmp_dir, "encoding_cpu_probe_#{Process.pid}")

      cp_io = IO::Memory.new
      Process.run("crystal", ["env", "CRYSTAL_PATH"], output: cp_io)
      crystal_path = "#{src_path}#{Process::PATH_DELIMITER}#{cp_io.to_s.strip}"

      File.write(probe_src, <<-CRYSTAL)
        require "json"
        require "simd"
        hw = SIMD::CPU.hardware_features
        puts({
          features: SIMD::CPU.features.value,
          pclmulqdq: SIMD::CPU.pclmulqdq?,
          vpclmulqdq: SIMD::CPU.vpclmulqdq?,
          vpclmulqdq_avx512: SIMD::CPU.vpclmulqdq_avx512?,
          gfni: SIMD::CPU.gfni?,
          gfni_avx2: SIMD::CPU.gfni_avx2?,
          gfni_avx512: SIMD::CPU.gfni_avx512?,
          pmull: SIMD::CPU.pmull?,
          hw_pclmulqdq: hw.pclmulqdq? && hw.sse2?,
          hw_vpclmulqdq: hw.vpclmulqdq? && hw.pclmulqdq? && hw.avx2?,
          hw_vpclmulqdq_avx512: hw.vpclmulqdq? && hw.pclmulqdq? && hw.avx512? && hw.avx2?,
          hw_gfni: hw.gfni? && hw.sse2?,
          hw_gfni_avx2: hw.gfni? && hw.avx2?,
          hw_gfni_avx512: hw.gfni? && hw.avx512? && hw.avx2?,
          hw_pmull: hw.pmull? && hw.neon?,
        }.to_json)
      CRYSTAL

      begin
        build_err = IO::Memory.new
        build_status = Process.run("crystal", ["build", probe_src, "-o", probe_bin], env: {"CRYSTAL_PATH" => crystal_path}, error: build_err)
        build_status.success?.should be_true, build_err.to_s

        run_probe = ->(disable : String) do
          out_io = IO::Memory.new
          err_io = IO::Memory.new
          status = Process.run(probe_bin, env: {"SIMD_DISABLE_FEATURES" => disable}, output: out_io, error: err_io)
          status.success?.should be_true, "probe failed for SIMD_DISABLE_FEATURES=#{disable}: #{err_io}"
          ::JSON.parse(out_io.to_s)
        end

        {"pclmulqdq", "clmul", "pclmul"}.each do |token|
          res = run_probe.call(token)
          res["pclmulqdq"].as_bool.should be_false
          res["vpclmulqdq"].as_bool.should be_false
          res["vpclmulqdq_avx512"].as_bool.should be_false
          res["gfni"].as_bool.should eq(res["hw_gfni"].as_bool)
          res["gfni_avx2"].as_bool.should eq(res["hw_gfni_avx2"].as_bool)
          res["gfni_avx512"].as_bool.should eq(res["hw_gfni_avx512"].as_bool)
          res["pmull"].as_bool.should eq(res["hw_pmull"].as_bool)
        end

        {"vpclmulqdq", "vpclmul"}.each do |token|
          res = run_probe.call(token)
          res["vpclmulqdq"].as_bool.should be_false
          res["vpclmulqdq_avx512"].as_bool.should be_false
          res["pclmulqdq"].as_bool.should eq(res["hw_pclmulqdq"].as_bool)
          res["gfni"].as_bool.should eq(res["hw_gfni"].as_bool)
        end

        gfni_res = run_probe.call("gfni")
        gfni_res["gfni"].as_bool.should be_false
        gfni_res["gfni_avx2"].as_bool.should be_false
        gfni_res["gfni_avx512"].as_bool.should be_false
        gfni_res["pclmulqdq"].as_bool.should eq(gfni_res["hw_pclmulqdq"].as_bool)
        gfni_res["vpclmulqdq"].as_bool.should eq(gfni_res["hw_vpclmulqdq"].as_bool)

        pmull_res = run_probe.call("pmull")
        pmull_res["pmull"].as_bool.should be_false
        pmull_res["pclmulqdq"].as_bool.should eq(pmull_res["hw_pclmulqdq"].as_bool)

        avx512_res = run_probe.call("avx512")
        avx512_res["vpclmulqdq_avx512"].as_bool.should be_false
        avx512_res["gfni_avx512"].as_bool.should be_false
        avx512_res["vpclmulqdq"].as_bool.should eq(avx512_res["hw_vpclmulqdq"].as_bool)
        avx512_res["gfni_avx2"].as_bool.should eq(avx512_res["hw_gfni_avx2"].as_bool)

        avx2_res = run_probe.call("avx2")
        avx2_res["vpclmulqdq"].as_bool.should be_false
        avx2_res["vpclmulqdq_avx512"].as_bool.should be_false
        avx2_res["gfni_avx2"].as_bool.should be_false
        avx2_res["gfni_avx512"].as_bool.should be_false
        avx2_res["pclmulqdq"].as_bool.should eq(avx2_res["hw_pclmulqdq"].as_bool)
        avx2_res["gfni"].as_bool.should eq(avx2_res["hw_gfni"].as_bool)

        sse2_res = run_probe.call("sse2")
        sse2_res["pclmulqdq"].as_bool.should be_false
        sse2_res["vpclmulqdq"].as_bool.should be_false
        sse2_res["vpclmulqdq_avx512"].as_bool.should be_false
        sse2_res["gfni"].as_bool.should be_false
        sse2_res["gfni_avx2"].as_bool.should be_false
        sse2_res["gfni_avx512"].as_bool.should be_false

        neon_res = run_probe.call("neon")
        neon_res["pmull"].as_bool.should be_false

        all_res = run_probe.call("all")
        all_res["features"].as_i.should eq(0)
        all_res["pclmulqdq"].as_bool.should be_false
        all_res["vpclmulqdq"].as_bool.should be_false
        all_res["vpclmulqdq_avx512"].as_bool.should be_false
        all_res["gfni"].as_bool.should be_false
        all_res["gfni_avx2"].as_bool.should be_false
        all_res["gfni_avx512"].as_bool.should be_false
        all_res["pmull"].as_bool.should be_false
      ensure
        File.delete?(probe_src)
        File.delete?(probe_bin)
        File.delete?("#{probe_bin}.exe")
        File.delete?("#{probe_bin}.pdb")
      end
    end
  end
end
