require "json"
require "./spec_helper"

# Spec-only bridge to exercise SIMD::CPU.apply_disabled directly against
# synthetic AArch64 feature masks on any host architecture.
module SIMD::CPU
  # :nodoc:
  def self._spec_apply_disabled(detected : Feature, setting : String?) : Feature
    apply_disabled(detected, setting)
  end
end

describe "SIMD::CPU AArch64 features" do
  all_arm = SIMD::CPU::Feature::NEON |
            SIMD::CPU::Feature::DOTPROD |
            SIMD::CPU::Feature::I8MM |
            SIMD::CPU::Feature::SVE |
            SIMD::CPU::Feature::SVE2

  it "defines DOTPROD, I8MM, SVE, and SVE2 as distinct UInt32 flag bits" do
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
    ]

    sizeof(SIMD::CPU::Feature).should eq(4)
    flags.map(&.value).uniq.size.should eq(flags.size)

    flags.each do |flag|
      flag.value.should be > 0_u32
      (flag.value & (flag.value - 1_u32)).should eq(0_u32)
    end

    SIMD::CPU::Feature::DOTPROD.value.should eq(SIMD::CPU::Feature::AVX512POPCNT.value << 1)
    SIMD::CPU::Feature::I8MM.value.should eq(SIMD::CPU::Feature::DOTPROD.value << 1)
    SIMD::CPU::Feature::SVE.value.should eq(SIMD::CPU::Feature::I8MM.value << 1)
    SIMD::CPU::Feature::SVE2.value.should eq(SIMD::CPU::Feature::SVE.value << 1)

    all_arm.neon?.should be_true
    all_arm.dotprod?.should be_true
    all_arm.i8mm?.should be_true
    all_arm.sve?.should be_true
    all_arm.sve2?.should be_true
  end

  it "exposes query methods consistent with SIMD::CPU.features invariants" do
    feats = SIMD::CPU.features
    SIMD::CPU.dotprod?.should eq(feats.dotprod? && feats.neon?)
    SIMD::CPU.i8mm?.should eq(feats.i8mm? && feats.neon?)
    SIMD::CPU.sve?.should eq(feats.sve? && feats.neon?)
    SIMD::CPU.sve2?.should eq(feats.sve2? && SIMD::CPU.sve?)

    # Hierarchy invariants hold on all platforms.
    SIMD::CPU.features.neon?.should be_true if SIMD::CPU.dotprod?
    SIMD::CPU.features.neon?.should be_true if SIMD::CPU.i8mm?
    SIMD::CPU.features.neon?.should be_true if SIMD::CPU.sve?
    SIMD::CPU.sve?.should be_true if SIMD::CPU.sve2?
  end

  it "enforces platform-gated detection invariants" do
    hw = SIMD::CPU.hardware_features

    {% if flag?(:x86_64) %}
      hw.neon?.should be_false
      hw.dotprod?.should be_false
      hw.i8mm?.should be_false
      hw.sve?.should be_false
      hw.sve2?.should be_false

      SIMD::CPU.dotprod?.should be_false
      SIMD::CPU.i8mm?.should be_false
      SIMD::CPU.sve?.should be_false
      SIMD::CPU.sve2?.should be_false
    {% elsif flag?(:aarch64) %}
      hw.neon?.should be_true
      hw.sse2?.should be_false
      hw.avx2?.should be_false
      hw.avx512?.should be_false

      # SVE2 requires SVE.
      hw.sve?.should be_true if hw.sve2?

      {% if flag?(:darwin) %}
        # Apple Silicon does not implement SVE/SVE2.
        hw.sve?.should be_false
        hw.sve2?.should be_false
      {% elsif !flag?(:linux) && !flag?(:win32) %}
        # BSD and other AArch64 OSes retain baseline NEON only; Linux (HWCAP)
        # and Windows (IsProcessorFeaturePresent) report the optional features.
        hw.dotprod?.should be_false
        hw.i8mm?.should be_false
        hw.sve?.should be_false
        hw.sve2?.should be_false
      {% end %}
    {% end %}
  end

  it "defines SME, SME_F64F64 and SME2 after BF16, masked by sme, sme_f64f64, sme2 and neon" do
    SIMD::CPU::Feature::SME.value.should eq(SIMD::CPU::Feature::BF16.value << 1)
    SIMD::CPU::Feature::SME_F64F64.value.should eq(SIMD::CPU::Feature::SME.value << 1)
    SIMD::CPU::Feature::SME2.value.should eq(SIMD::CPU::Feature::SME_F64F64.value << 1)
    SIMD::CPU::Feature::SME_F64F64.sme_f64f64?.should be_true
    SIMD::CPU::Feature::SME.sme_f64f64?.should be_false
    SIMD::CPU::Feature::SME2.sme2?.should be_true

    with_sme = SIMD::CPU::Feature::NEON | SIMD::CPU::Feature::DOTPROD | SIMD::CPU::Feature::SME | SIMD::CPU::Feature::SME_F64F64 | SIMD::CPU::Feature::SME2
    no_sme = SIMD::CPU._spec_apply_disabled(with_sme, "sme")
    no_sme.should eq(SIMD::CPU::Feature::NEON | SIMD::CPU::Feature::DOTPROD)
    no_f64 = SIMD::CPU._spec_apply_disabled(with_sme, "sme_f64f64")
    no_f64.sme?.should be_true
    no_f64.sme_f64f64?.should be_false
    no_f64.sme2?.should be_true
    no_sme2 = SIMD::CPU._spec_apply_disabled(with_sme, "sme2")
    no_sme2.should eq(with_sme & ~SIMD::CPU::Feature::SME2)
    SIMD::CPU._spec_apply_disabled(with_sme, "neon").should eq(SIMD::CPU::Feature::None)

    # The predicates follow the features, and F64F64 and SME2 need SME; the
    # streaming vector length is read only where SME is.
    SIMD::CPU.sme?.should eq(SIMD::CPU.features.sme? && SIMD::CPU.features.neon?)
    SIMD::CPU.sme_f64f64?.should eq(SIMD::CPU.features.sme_f64f64? && SIMD::CPU.sme?)
    SIMD::CPU.sme2?.should eq(SIMD::CPU.features.sme2? && SIMD::CPU.sme?)
    if SIMD::CPU.sme?
      SIMD::CPU.sme_vector_bytes.should be >= 16
      (SIMD::CPU.sme_vector_bytes & (SIMD::CPU.sme_vector_bytes - 1)).should eq(0)
    else
      SIMD::CPU.sme_vector_bytes.should eq(0)
    end
    {% if flag?(:x86_64) %}
      SIMD::CPU.hardware_features.sme?.should be_false
    {% end %}
  end

  it "cascades neon and sve in apply_disabled and handles individual AArch64 tokens" do
    # Empty or nil setting leaves features unchanged.
    SIMD::CPU._spec_apply_disabled(all_arm, nil).should eq(all_arm)
    SIMD::CPU._spec_apply_disabled(all_arm, "").should eq(all_arm)
    SIMD::CPU._spec_apply_disabled(all_arm, " ,  ").should eq(all_arm)

    # Disabling neon cascades to DOTPROD, I8MM, SVE, and SVE2, without clearing unrelated x86 flags.
    mixed = all_arm | SIMD::CPU::Feature::SSE2 | SIMD::CPU::Feature::POPCNT
    no_neon = SIMD::CPU._spec_apply_disabled(mixed, "neon")
    no_neon.neon?.should be_false
    no_neon.dotprod?.should be_false
    no_neon.i8mm?.should be_false
    no_neon.sve?.should be_false
    no_neon.sve2?.should be_false
    no_neon.sse2?.should be_true
    no_neon.popcnt?.should be_true

    # Disabling dotprod or asimddp clears only DOTPROD.
    {"dotprod", "asimddp", " DOTPROD ", "ASIMDDP"}.each do |token|
      res = SIMD::CPU._spec_apply_disabled(all_arm, token)
      res.neon?.should be_true
      res.dotprod?.should be_false
      res.i8mm?.should be_true
      res.sve?.should be_true
      res.sve2?.should be_true
    end

    # Disabling i8mm clears only I8MM.
    no_i8mm = SIMD::CPU._spec_apply_disabled(all_arm, "i8mm")
    no_i8mm.neon?.should be_true
    no_i8mm.dotprod?.should be_true
    no_i8mm.i8mm?.should be_false
    no_i8mm.sve?.should be_true
    no_i8mm.sve2?.should be_true

    # Disabling sve cascades to SVE2 while preserving NEON, DOTPROD, and I8MM.
    no_sve = SIMD::CPU._spec_apply_disabled(all_arm, "sve")
    no_sve.neon?.should be_true
    no_sve.dotprod?.should be_true
    no_sve.i8mm?.should be_true
    no_sve.sve?.should be_false
    no_sve.sve2?.should be_false

    # Disabling sve2 clears only SVE2 while preserving SVE.
    no_sve2 = SIMD::CPU._spec_apply_disabled(all_arm, "sve2")
    no_sve2.neon?.should be_true
    no_sve2.dotprod?.should be_true
    no_sve2.i8mm?.should be_true
    no_sve2.sve?.should be_true
    no_sve2.sve2?.should be_false

    # Combining multiple tokens clears each requested feature.
    combo = SIMD::CPU._spec_apply_disabled(all_arm, "asimddp, i8mm, sve2")
    combo.neon?.should be_true
    combo.dotprod?.should be_false
    combo.i8mm?.should be_false
    combo.sve?.should be_true
    combo.sve2?.should be_false

    # "all" clears everything.
    SIMD::CPU._spec_apply_disabled(all_arm, "all").should eq(SIMD::CPU::Feature::None)

    # Disabling never enables a feature that was not detected.
    neon_only = SIMD::CPU::Feature::NEON
    SIMD::CPU._spec_apply_disabled(neon_only, "dotprod,i8mm,sve,sve2").should eq(SIMD::CPU::Feature::NEON)

    # Unknown tokens still raise ArgumentError.
    expect_raises(ArgumentError, /unknown SIMD_DISABLE_FEATURES entry/) do
      SIMD::CPU._spec_apply_disabled(all_arm, "sve3")
    end
  end

  # Tagged `no-avx512-children`: the probe reads AArch64 features only;
  # CI skips it under Intel SDE, where its build and runs are emulated.
  it "accepts AArch64 SIMD_DISABLE_FEATURES tokens in subprocesses", tags: "no-avx512-children" do
    repo_root = File.expand_path("..", __DIR__)
    src_path = File.join(repo_root, "src")
    tmp_dir = ENV["TMPDIR"]? || Dir.tempdir
    probe_src = File.join(tmp_dir, "arm64_cpu_probe_#{Process.pid}.cr")
    probe_bin = File.join(tmp_dir, "arm64_cpu_probe_#{Process.pid}")

    cp_io = IO::Memory.new
    Process.run("crystal", ["env", "CRYSTAL_PATH"], output: cp_io)
    crystal_path = "#{src_path}#{Process::PATH_DELIMITER}#{cp_io.to_s.strip}"

    File.write(probe_src, <<-CRYSTAL)
      require "json"
      require "simd"
      puts({
        neon: SIMD::CPU.features.neon?,
        dotprod: SIMD::CPU.dotprod?,
        i8mm: SIMD::CPU.i8mm?,
        sve: SIMD::CPU.sve?,
        sve2: SIMD::CPU.sve2?,
        sme: SIMD::CPU.sme?,
        sme_f64f64: SIMD::CPU.sme_f64f64?,
        sme2: SIMD::CPU.sme2?,
        best: SIMD::CPU.best.to_s,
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
        JSON.parse(out_io.to_s)
      end

      neon_res = run_probe.call("neon")
      neon_res["neon"].as_bool.should be_false
      neon_res["dotprod"].as_bool.should be_false
      neon_res["i8mm"].as_bool.should be_false
      neon_res["sve"].as_bool.should be_false
      neon_res["sve2"].as_bool.should be_false
      neon_res["sme"].as_bool.should be_false
      neon_res["sme_f64f64"].as_bool.should be_false
      neon_res["sme2"].as_bool.should be_false

      sme_res = run_probe.call("sme")
      sme_res["sme"].as_bool.should be_false
      sme_res["sme_f64f64"].as_bool.should be_false
      sme_res["sme2"].as_bool.should be_false
      run_probe.call("sme_f64f64")["sme_f64f64"].as_bool.should be_false
      run_probe.call("sme2")["sme2"].as_bool.should be_false

      run_probe.call("dotprod")["dotprod"].as_bool.should be_false
      run_probe.call("asimddp")["dotprod"].as_bool.should be_false
      run_probe.call("i8mm")["i8mm"].as_bool.should be_false

      sve_res = run_probe.call("sve")
      sve_res["sve"].as_bool.should be_false
      sve_res["sve2"].as_bool.should be_false

      run_probe.call("sve2")["sve2"].as_bool.should be_false

      all_tokens_res = run_probe.call("neon,dotprod,asimddp,i8mm,sve,sve2")
      all_tokens_res["neon"].as_bool.should be_false
      all_tokens_res["dotprod"].as_bool.should be_false
      all_tokens_res["i8mm"].as_bool.should be_false
      all_tokens_res["sve"].as_bool.should be_false
      all_tokens_res["sve2"].as_bool.should be_false
    ensure
      File.delete?(probe_src)
      File.delete?(probe_bin)
    end
  end
end
