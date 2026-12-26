require "json"
require "./spec-helper"

# Spec-only bridge to exercise SIMD::CPU.apply_disabled directly against
# synthetic x86-64 feature masks on any host architecture.
module SIMD::CPU
  # :nodoc:
  def self._bit_ops_spec_apply_disabled(detected : Feature, setting : String?) : Feature
    apply_disabled(detected, setting)
  end
end

describe "SIMD::CPU BMI2, AVX512CD and AVX512VBMI2 features" do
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
            SIMD::CPU::Feature::VPMASKMOV

  it "defines BMI2, AVX512CD, and AVX512VBMI2 as distinct UInt32 flag bits" do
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
      SIMD::CPU::Feature::VPMASKMOV,
    ]

    sizeof(SIMD::CPU::Feature).should eq(4)
    flags.map(&.value).uniq.size.should eq(flags.size)

    flags.each do |flag|
      flag.value.should be > 0_u32
      (flag.value & (flag.value - 1_u32)).should eq(0_u32)
    end

    SIMD::CPU::Feature::BMI2.value.should eq(SIMD::CPU::Feature::SVE2.value << 1)
    SIMD::CPU::Feature::AVX512CD.value.should eq(SIMD::CPU::Feature::BMI2.value << 1)
    SIMD::CPU::Feature::AVX512VBMI2.value.should eq(SIMD::CPU::Feature::AVX512CD.value << 1)

    all_x86.bmi2?.should be_true
    all_x86.avx512_cd?.should be_true
    all_x86.avx512_vbmi2?.should be_true
  end

  it "exposes query methods consistent with SIMD::CPU.features invariants" do
    feats = SIMD::CPU.features
    SIMD::CPU.bmi2?.should eq(feats.bmi2?)
    SIMD::CPU.avx512_cd?.should eq(feats.avx512_cd? && SIMD::CPU.avx512?)
    SIMD::CPU.avx512_vbmi2?.should eq(feats.avx512_vbmi2? && SIMD::CPU.avx512?)

    # Hierarchy invariants hold on all platforms.
    SIMD::CPU.avx512?.should be_true if SIMD::CPU.avx512_cd?
    SIMD::CPU.avx512?.should be_true if SIMD::CPU.avx512_vbmi2?
  end

  it "enforces platform-gated detection invariants" do
    hw = SIMD::CPU.hardware_features

    {% if flag?(:x86_64) %}
      hw.avx512?.should be_true if hw.avx512_cd?
      hw.avx512?.should be_true if hw.avx512_vbmi2?

      # Guard optional ISA assertions with SIMD::CPU.* for portable CI.
      hw.bmi2?.should be_true if SIMD::CPU.bmi2?
      hw.avx512_cd?.should be_true if SIMD::CPU.avx512_cd?
      hw.avx512_vbmi2?.should be_true if SIMD::CPU.avx512_vbmi2?
    {% elsif flag?(:aarch64) %}
      hw.bmi2?.should be_false
      hw.avx512_cd?.should be_false
      hw.avx512_vbmi2?.should be_false

      SIMD::CPU.bmi2?.should be_false
      SIMD::CPU.avx512_cd?.should be_false
      SIMD::CPU.avx512_vbmi2?.should be_false
    {% end %}
  end

  it "handles BMI2, AVX512CD and AVX512VBMI2 tokens and cascading rules in apply_disabled" do
    # Empty or nil setting leaves features unchanged.
    SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, nil).should eq(all_x86)
    SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, "").should eq(all_x86)
    SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, " , ").should eq(all_x86)

    # Disabling bmi2 clears only BMI2.
    {"bmi2", " BMI2 "}.each do |token|
      res = SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, token)
      res.bmi2?.should be_false
      res.avx512_cd?.should be_true
      res.avx512_vbmi2?.should be_true
      res.avx512?.should be_true
      res.avx2?.should be_true
      res.popcnt?.should be_true
      res.sse2?.should be_true
    end

    # The switch for one AVX2 instruction clears nothing else, and goes with AVX2.
    {"vpmaskmov", " VPMASKMOVD "}.each do |token|
      SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, token).should eq(all_x86 & ~SIMD::CPU::Feature::VPMASKMOV)
    end
    {"avx2", "sse2", "all"}.each do |token|
      SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, token).vpmaskmov?.should be_false
    end
    SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, "avx512").vpmaskmov?.should be_true

    # Disabling cd / avx512cd / avx512_cd clears only AVX512CD.
    {"cd", "avx512cd", "avx512_cd", " AVX512CD "}.each do |token|
      res = SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, token)
      res.avx512_cd?.should be_false
      res.avx512_vbmi2?.should be_true
      res.avx512?.should be_true
      res.bmi2?.should be_true
    end

    # Disabling vbmi2 / avx512vbmi2 / avx512_vbmi2 clears only AVX512VBMI2.
    {"vbmi2", "avx512vbmi2", "avx512_vbmi2", " AVX512_VBMI2 "}.each do |token|
      res = SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, token)
      res.avx512_vbmi2?.should be_false
      res.avx512_cd?.should be_true
      res.avx512?.should be_true
      res.bmi2?.should be_true
    end

    # Disabling avx512 / avx512f cascades to AVX512CD and AVX512VBMI2, preserving BMI2.
    {"avx512", "avx512f"}.each do |token|
      res = SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, token)
      res.avx512?.should be_false
      res.avx512_cd?.should be_false
      res.avx512_vbmi2?.should be_false
      res.avx512_vnni?.should be_false
      res.avx512_vbmi?.should be_false
      res.avx512_popcnt?.should be_false
      res.avx2?.should be_true
      res.fma?.should be_true
      res.bmi2?.should be_true
      res.popcnt?.should be_true
    end

    # Disabling fma cascades to AVX512, AVX512CD, and AVX512VBMI2, preserving AVX2 and BMI2.
    no_fma = SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, "fma")
    no_fma.fma?.should be_false
    no_fma.avx512?.should be_false
    no_fma.avx512_cd?.should be_false
    no_fma.avx512_vbmi2?.should be_false
    no_fma.avx2?.should be_true
    no_fma.bmi2?.should be_true
    no_fma.popcnt?.should be_true

    # Disabling avx2 cascades to AVX512, AVX512CD, and AVX512VBMI2, preserving SSE2, POPCNT, and BMI2.
    no_avx2 = SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, "avx2")
    no_avx2.avx2?.should be_false
    no_avx2.fma?.should be_false
    no_avx2.avx512?.should be_false
    no_avx2.avx512_cd?.should be_false
    no_avx2.avx512_vbmi2?.should be_false
    no_avx2.sse2?.should be_true
    no_avx2.ssse3?.should be_true
    no_avx2.sse41?.should be_true
    no_avx2.bmi2?.should be_true
    no_avx2.popcnt?.should be_true

    # Disabling sse2 cascades to AVX2/AVX512/AVX512CD/AVX512VBMI2, while preserving independent scalar POPCNT and BMI2.
    no_sse2 = SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, "sse2")
    no_sse2.sse2?.should be_false
    no_sse2.ssse3?.should be_false
    no_sse2.sse41?.should be_false
    no_sse2.avx2?.should be_false
    no_sse2.avx512?.should be_false
    no_sse2.avx512_cd?.should be_false
    no_sse2.avx512_vbmi2?.should be_false
    no_sse2.bmi2?.should be_true
    no_sse2.popcnt?.should be_true

    # Disabling ssse3 or sse41 does not clear BMI2, AVX512CD, or AVX512VBMI2.
    {"ssse3", "sse41"}.each do |token|
      res = SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, token)
      res.bmi2?.should be_true
      res.avx512_cd?.should be_true
      res.avx512_vbmi2?.should be_true
    end

    # "all" clears everything including BMI2, AVX512CD, and AVX512VBMI2.
    SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, "all").should eq(SIMD::CPU::Feature::None)

    # Disabling never enables undetected features.
    sse2_only = SIMD::CPU::Feature::SSE2
    SIMD::CPU._bit_ops_spec_apply_disabled(sse2_only, "bmi2,avx512cd,avx512vbmi2").should eq(SIMD::CPU::Feature::SSE2)

    # Unknown tokens raise ArgumentError.
    expect_raises(ArgumentError, /unknown SIMD_DISABLE_FEATURES entry/) do
      SIMD::CPU._bit_ops_spec_apply_disabled(all_x86, "bmi3")
    end
  end

  if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
    it "honors BMI2, AVX512CD and AVX512VBMI2 SIMD_DISABLE_FEATURES tokens in subprocesses" do
      repo_root = File.expand_path("..", __DIR__)
      src_path = File.join(repo_root, "src")
      tmp_dir = ENV["TMPDIR"]? || Dir.tempdir
      probe_src = File.join(tmp_dir, "bit_ops_cpu_probe_#{Process.pid}.cr")
      probe_bin = File.join(tmp_dir, "bit_ops_cpu_probe_#{Process.pid}")

      cp_io = IO::Memory.new
      Process.run("crystal", ["env", "CRYSTAL_PATH"], output: cp_io)
      crystal_path = "#{src_path}#{Process::PATH_DELIMITER}#{cp_io.to_s.strip}"

      File.write(probe_src, <<-CRYSTAL)
        require "json"
        require "SIMD"
        hw = SIMD::CPU.hardware_features
        puts({
          features: SIMD::CPU.features.value,
          bmi2: SIMD::CPU.bmi2?,
          avx512: SIMD::CPU.avx512?,
          avx512_cd: SIMD::CPU.avx512_cd?,
          avx512_vbmi2: SIMD::CPU.avx512_vbmi2?,
          hw_bmi2: hw.bmi2?,
          hw_avx512: hw.avx512? && hw.avx2?,
          hw_avx512_cd: hw.avx512_cd? && hw.avx512? && hw.avx2?,
          hw_avx512_vbmi2: hw.avx512_vbmi2? && hw.avx512? && hw.avx2?,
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

        bmi2_res = run_probe.call("bmi2")
        bmi2_res["bmi2"].as_bool.should be_false
        bmi2_res["avx512_cd"].as_bool.should eq(bmi2_res["hw_avx512_cd"].as_bool)
        bmi2_res["avx512_vbmi2"].as_bool.should eq(bmi2_res["hw_avx512_vbmi2"].as_bool)

        {"avx512cd", "cd", "avx512_cd"}.each do |token|
          cd_res = run_probe.call(token)
          cd_res["avx512_cd"].as_bool.should be_false
          cd_res["avx512"].as_bool.should eq(cd_res["hw_avx512"].as_bool)
          cd_res["avx512_vbmi2"].as_bool.should eq(cd_res["hw_avx512_vbmi2"].as_bool)
          cd_res["bmi2"].as_bool.should eq(cd_res["hw_bmi2"].as_bool)
        end

        {"avx512vbmi2", "vbmi2", "avx512_vbmi2"}.each do |token|
          vbmi2_res = run_probe.call(token)
          vbmi2_res["avx512_vbmi2"].as_bool.should be_false
          vbmi2_res["avx512"].as_bool.should eq(vbmi2_res["hw_avx512"].as_bool)
          vbmi2_res["avx512_cd"].as_bool.should eq(vbmi2_res["hw_avx512_cd"].as_bool)
          vbmi2_res["bmi2"].as_bool.should eq(vbmi2_res["hw_bmi2"].as_bool)
        end

        avx512_res = run_probe.call("avx512")
        avx512_res["avx512"].as_bool.should be_false
        avx512_res["avx512_cd"].as_bool.should be_false
        avx512_res["avx512_vbmi2"].as_bool.should be_false
        avx512_res["bmi2"].as_bool.should eq(avx512_res["hw_bmi2"].as_bool)

        {"fma", "avx2", "sse2"}.each do |token|
          cascade_res = run_probe.call(token)
          cascade_res["avx512_cd"].as_bool.should be_false
          cascade_res["avx512_vbmi2"].as_bool.should be_false
          cascade_res["bmi2"].as_bool.should eq(cascade_res["hw_bmi2"].as_bool)
        end

        all_res = run_probe.call("all")
        all_res["features"].as_i.should eq(0)
        all_res["bmi2"].as_bool.should be_false
        all_res["avx512_cd"].as_bool.should be_false
        all_res["avx512_vbmi2"].as_bool.should be_false
      ensure
        File.delete?(probe_src)
        File.delete?(probe_bin)
        File.delete?("#{probe_bin}.exe")
      end
    end
  end
end
