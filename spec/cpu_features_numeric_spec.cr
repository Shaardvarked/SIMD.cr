require "json"
require "./spec_helper"

# Spec-only bridge to exercise SIMD::CPU.apply_disabled directly against
# synthetic x86-64 and AArch64 feature masks on any host architecture.
module SIMD::CPU
  # :nodoc:
  def self._numeric_spec_apply_disabled(detected : Feature, setting : String?) : Feature
    apply_disabled(detected, setting)
  end
end

describe "SIMD::CPU F16C, AVX512BF16, AVX512FP16, FP16 and BF16 features" do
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
            SIMD::CPU::Feature::GFNI |
            SIMD::CPU::Feature::F16C |
            SIMD::CPU::Feature::AVX512BF16 |
            SIMD::CPU::Feature::AVX512FP16

  all_arm64 = SIMD::CPU::Feature::NEON |
              SIMD::CPU::Feature::DOTPROD |
              SIMD::CPU::Feature::I8MM |
              SIMD::CPU::Feature::SVE |
              SIMD::CPU::Feature::SVE2 |
              SIMD::CPU::Feature::PMULL |
              SIMD::CPU::Feature::FP16 |
              SIMD::CPU::Feature::BF16

  it "defines F16C, AVX512BF16, AVX512FP16, FP16, and BF16 as distinct UInt32 flag bits" do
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
      SIMD::CPU::Feature::F16C,
      SIMD::CPU::Feature::AVX512BF16,
      SIMD::CPU::Feature::AVX512FP16,
      SIMD::CPU::Feature::FP16,
      SIMD::CPU::Feature::BF16,
    ]

    sizeof(SIMD::CPU::Feature).should eq(4)
    flags.size.should eq(28)
    flags.map(&.value).uniq.size.should eq(flags.size)

    flags.each do |flag|
      flag.value.should be > 0_u32
      (flag.value & (flag.value - 1_u32)).should eq(0_u32)
    end

    SIMD::CPU::Feature::F16C.value.should eq(SIMD::CPU::Feature::PMULL.value << 1)
    SIMD::CPU::Feature::AVX512BF16.value.should eq(SIMD::CPU::Feature::F16C.value << 1)
    SIMD::CPU::Feature::AVX512FP16.value.should eq(SIMD::CPU::Feature::AVX512BF16.value << 1)
    SIMD::CPU::Feature::FP16.value.should eq(SIMD::CPU::Feature::AVX512FP16.value << 1)
    SIMD::CPU::Feature::BF16.value.should eq(SIMD::CPU::Feature::FP16.value << 1)

    # Verify both Crystal's underscored `f16_c?` and the explicit `f16c?` alias.
    SIMD::CPU::Feature::F16C.f16_c?.should be_true
    SIMD::CPU::Feature::F16C.f16c?.should be_true
    SIMD::CPU::Feature::None.f16_c?.should be_false
    SIMD::CPU::Feature::None.f16c?.should be_false

    SIMD::CPU::Feature::AVX512BF16.avx512_bf16?.should be_true
    SIMD::CPU::Feature::AVX512FP16.avx512_fp16?.should be_true
    SIMD::CPU::Feature::FP16.fp16?.should be_true
    SIMD::CPU::Feature::BF16.bf16?.should be_true

    all_x86.f16c?.should be_true
    all_x86.f16_c?.should be_true
    all_x86.avx512_bf16?.should be_true
    all_x86.avx512_fp16?.should be_true
    all_x86.fp16?.should be_false
    all_x86.bf16?.should be_false

    all_arm64.fp16?.should be_true
    all_arm64.bf16?.should be_true
    all_arm64.f16c?.should be_false
    all_arm64.avx512_bf16?.should be_false
    all_arm64.avx512_fp16?.should be_false
  end

  it "exposes query methods consistent with SIMD::CPU.features and hierarchy invariants" do
    feats = SIMD::CPU.features
    SIMD::CPU.f16c?.should eq(feats.f16c? && feats.sse2?)
    SIMD::CPU.f16c_avx2?.should eq(feats.f16c? && feats.avx2?)
    SIMD::CPU.f16c_fma?.should eq(feats.f16c? && SIMD::CPU.fma?)
    SIMD::CPU.avx512_bf16?.should eq(feats.avx512_bf16? && SIMD::CPU.avx512?)
    # Detection for the FP16 arithmetic kernels: explicitly exercise avx512_fp16? and arm_fp16?.
    SIMD::CPU.avx512_fp16?.should eq(feats.avx512_fp16? && SIMD::CPU.avx512?)
    SIMD::CPU.arm_fp16?.should eq(feats.fp16? && feats.neon?)
    SIMD::CPU.arm_bf16?.should eq(feats.bf16? && feats.neon?)

    if SIMD::CPU.avx512_bf16?
      SIMD::CPU.avx512?.should be_true
      SIMD::CPU.supported?(SIMD::Backend::AVX2).should be_true
    end

    if SIMD::CPU.avx512_fp16?
      SIMD::CPU.avx512?.should be_true
      SIMD::CPU.supported?(SIMD::Backend::AVX2).should be_true
    end

    if SIMD::CPU.f16c_fma?
      SIMD::CPU.f16c?.should be_true
      SIMD::CPU.fma?.should be_true
      SIMD::CPU.f16c_avx2?.should be_true
    end

    if SIMD::CPU.f16c_avx2?
      SIMD::CPU.f16c?.should be_true
      SIMD::CPU.supported?(SIMD::Backend::AVX2).should be_true
    end

    if SIMD::CPU.f16c?
      SIMD::CPU.supported?(SIMD::Backend::SSE2).should be_true
    end

    if SIMD::CPU.arm_fp16?
      SIMD::CPU.supported?(SIMD::Backend::NEON).should be_true
    end

    if SIMD::CPU.arm_bf16?
      SIMD::CPU.supported?(SIMD::Backend::NEON).should be_true
    end
  end

  it "enforces platform-gated detection invariants" do
    hw = SIMD::CPU.hardware_features

    {% if flag?(:x86_64) %}
      hw.fp16?.should be_false
      hw.bf16?.should be_false
      SIMD::CPU.arm_fp16?.should be_false
      SIMD::CPU.arm_bf16?.should be_false

      if hw.avx512_bf16?
        hw.avx512?.should be_true
        hw.avx2?.should be_true
      end

      if hw.avx512_fp16?
        hw.avx512?.should be_true
        hw.avx2?.should be_true
      end

      hw.f16c?.should be_true if SIMD::CPU.f16c?
      hw.avx512_bf16?.should be_true if SIMD::CPU.avx512_bf16?
      hw.avx512_fp16?.should be_true if SIMD::CPU.avx512_fp16?
    {% elsif flag?(:aarch64) %}
      hw.f16c?.should be_false
      hw.avx512_bf16?.should be_false
      hw.avx512_fp16?.should be_false

      SIMD::CPU.f16c?.should be_false
      SIMD::CPU.f16c_avx2?.should be_false
      SIMD::CPU.f16c_fma?.should be_false
      SIMD::CPU.avx512_bf16?.should be_false
      SIMD::CPU.avx512_fp16?.should be_false

      hw.neon?.should be_true if hw.fp16?
      hw.neon?.should be_true if hw.bf16?
      hw.fp16?.should be_true if SIMD::CPU.arm_fp16?
      hw.bf16?.should be_true if SIMD::CPU.arm_bf16?
    {% end %}
  end

  it "handles F16C, FP16 and BF16 tokens and cascading rules in apply_disabled" do
    # Empty or nil setting leaves features unchanged.
    SIMD::CPU._numeric_spec_apply_disabled(all_x86, nil).should eq(all_x86)
    SIMD::CPU._numeric_spec_apply_disabled(all_x86, "").should eq(all_x86)
    SIMD::CPU._numeric_spec_apply_disabled(all_x86, " , ").should eq(all_x86)
    SIMD::CPU._numeric_spec_apply_disabled(all_arm64, nil).should eq(all_arm64)

    # Disabling f16c clears only F16C.
    {"f16c", " F16C "}.each do |token|
      res = SIMD::CPU._numeric_spec_apply_disabled(all_x86, token)
      res.f16c?.should be_false
      res.avx512_bf16?.should be_true
      res.avx512_fp16?.should be_true
      res.avx2?.should be_true
      res.avx512?.should be_true
      res.sse2?.should be_true
    end

    # Disabling avx512bf16 / avx512_bf16 clears only AVX512BF16.
    {"avx512bf16", "avx512_bf16", " AVX512BF16 ", " Avx512_Bf16 "}.each do |token|
      res = SIMD::CPU._numeric_spec_apply_disabled(all_x86, token)
      res.avx512_bf16?.should be_false
      res.avx512_fp16?.should be_true
      res.f16c?.should be_true
      res.avx512?.should be_true
      res.avx2?.should be_true
    end

    # Disabling avx512fp16 / avx512_fp16 clears only AVX512FP16.
    {"avx512fp16", "avx512_fp16", " AVX512FP16 ", " Avx512_Fp16 "}.each do |token|
      res = SIMD::CPU._numeric_spec_apply_disabled(all_x86, token)
      res.avx512_fp16?.should be_false
      res.avx512_bf16?.should be_true
      res.f16c?.should be_true
      res.avx512?.should be_true
      res.avx2?.should be_true
    end

    # Disabling arm_fp16 clears only FP16 on ARM64 (and leaves AVX512FP16 untouched).
    {"arm_fp16", " ARM_FP16 "}.each do |token|
      arm_res = SIMD::CPU._numeric_spec_apply_disabled(all_arm64, token)
      arm_res.fp16?.should be_false
      arm_res.bf16?.should be_true
      arm_res.neon?.should be_true

      x86_res = SIMD::CPU._numeric_spec_apply_disabled(all_x86, token)
      x86_res.avx512_fp16?.should be_true
    end

    # Disabling arm_bf16 clears only BF16 on ARM64 (and leaves AVX512BF16 untouched).
    {"arm_bf16", " ARM_BF16 "}.each do |token|
      arm_res = SIMD::CPU._numeric_spec_apply_disabled(all_arm64, token)
      arm_res.bf16?.should be_false
      arm_res.fp16?.should be_true
      arm_res.neon?.should be_true

      x86_res = SIMD::CPU._numeric_spec_apply_disabled(all_x86, token)
      x86_res.avx512_bf16?.should be_true
    end

    # Cross-arch alias "fp16" clears both AVX512FP16 and FP16, preserving F16C and BF16.
    {"fp16", " FP16 "}.each do |token|
      x86_res = SIMD::CPU._numeric_spec_apply_disabled(all_x86, token)
      x86_res.avx512_fp16?.should be_false
      x86_res.avx512_bf16?.should be_true
      x86_res.f16c?.should be_true

      arm_res = SIMD::CPU._numeric_spec_apply_disabled(all_arm64, token)
      arm_res.fp16?.should be_false
      arm_res.bf16?.should be_true
      arm_res.neon?.should be_true
    end

    # Cross-arch alias "bf16" clears both AVX512BF16 and BF16, preserving FP16 and F16C.
    {"bf16", " BF16 "}.each do |token|
      x86_res = SIMD::CPU._numeric_spec_apply_disabled(all_x86, token)
      x86_res.avx512_bf16?.should be_false
      x86_res.avx512_fp16?.should be_true
      x86_res.f16c?.should be_true

      arm_res = SIMD::CPU._numeric_spec_apply_disabled(all_arm64, token)
      arm_res.bf16?.should be_false
      arm_res.fp16?.should be_true
      arm_res.neon?.should be_true
    end

    # Extended AVX512POPCNT aliases clear AVX512POPCNT without clearing AVX512 or the F16C, FP16 and BF16 flags.
    {"avx512vpopcntdq", "avx512_vpopcntdq", "avx512bitalg", "avx512_bitalg", " AVX512VPOPCNTDQ "}.each do |token|
      res = SIMD::CPU._numeric_spec_apply_disabled(all_x86, token)
      res.avx512_popcnt?.should be_false
      res.avx512?.should be_true
      res.avx512_bf16?.should be_true
      res.avx512_fp16?.should be_true
      res.f16c?.should be_true
    end

    # Disabling avx512 / avx512f cascades to AVX512BF16 and AVX512FP16, preserving F16C and AVX2.
    {"avx512", "avx512f"}.each do |token|
      res = SIMD::CPU._numeric_spec_apply_disabled(all_x86, token)
      res.avx512?.should be_false
      res.avx512_bf16?.should be_false
      res.avx512_fp16?.should be_false
      res.avx2?.should be_true
      res.f16c?.should be_true
    end

    # Disabling fma cascades to AVX512BF16 and AVX512FP16, preserving F16C and AVX2.
    no_fma = SIMD::CPU._numeric_spec_apply_disabled(all_x86, "fma")
    no_fma.fma?.should be_false
    no_fma.avx512?.should be_false
    no_fma.avx512_bf16?.should be_false
    no_fma.avx512_fp16?.should be_false
    no_fma.avx2?.should be_true
    no_fma.f16c?.should be_true

    # Disabling avx2 cascades to AVX512BF16 and AVX512FP16, while preserving F16C (128-bit VEX F16C exists without AVX2).
    no_avx2 = SIMD::CPU._numeric_spec_apply_disabled(all_x86, "avx2")
    no_avx2.avx2?.should be_false
    no_avx2.avx512?.should be_false
    no_avx2.avx512_bf16?.should be_false
    no_avx2.avx512_fp16?.should be_false
    no_avx2.f16c?.should be_true
    no_avx2.sse2?.should be_true

    # Disabling sse2 cascades to F16C, AVX512BF16, and AVX512FP16, preserving POPCNT and BMI2.
    no_sse2 = SIMD::CPU._numeric_spec_apply_disabled(all_x86, "sse2")
    no_sse2.sse2?.should be_false
    no_sse2.f16c?.should be_false
    no_sse2.avx512_bf16?.should be_false
    no_sse2.avx512_fp16?.should be_false
    no_sse2.popcnt?.should be_true
    no_sse2.bmi2?.should be_true

    # Disabling neon cascades to FP16 and BF16.
    no_neon = SIMD::CPU._numeric_spec_apply_disabled(all_arm64, "neon")
    no_neon.neon?.should be_false
    no_neon.fp16?.should be_false
    no_neon.bf16?.should be_false
    no_neon.pmull?.should be_false
    no_neon.dotprod?.should be_false
    no_neon.i8mm?.should be_false
    no_neon.sve?.should be_false
    no_neon.sve2?.should be_false

    # "all" clears every bit on both architectures.
    SIMD::CPU._numeric_spec_apply_disabled(all_x86, "all").should eq(SIMD::CPU::Feature::None)
    SIMD::CPU._numeric_spec_apply_disabled(all_arm64, "all").should eq(SIMD::CPU::Feature::None)

    # Disabling never enables undetected features.
    sse2_only = SIMD::CPU::Feature::SSE2
    SIMD::CPU._numeric_spec_apply_disabled(sse2_only, "f16c,avx512bf16,avx512fp16,arm_fp16,arm_bf16,fp16,bf16").should eq(SIMD::CPU::Feature::SSE2)

    # Unknown tokens raise ArgumentError.
    expect_raises(ArgumentError, /unknown SIMD_DISABLE_FEATURES entry/) do
      SIMD::CPU._numeric_spec_apply_disabled(all_x86, "f16c_bogus")
    end
  end

  if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
    it "honors F16C, FP16 and BF16 SIMD_DISABLE_FEATURES tokens in subprocesses" do
      repo_root = File.expand_path("..", __DIR__)
      src_path = File.join(repo_root, "src")
      tmp_dir = ENV["TMPDIR"]? || Dir.tempdir
      probe_src = File.join(tmp_dir, "numeric_cpu_probe_#{Process.pid}.cr")
      probe_bin = File.join(tmp_dir, "numeric_cpu_probe_#{Process.pid}")

      cp_io = IO::Memory.new
      Process.run("crystal", ["env", "CRYSTAL_PATH"], output: cp_io)
      crystal_path = "#{src_path}#{Process::PATH_DELIMITER}#{cp_io.to_s.strip}"

      File.write(probe_src, <<-CRYSTAL)
        require "json"
        require "simd"
        hw = SIMD::CPU.hardware_features
        puts({
          features: SIMD::CPU.features.value,
          f16c: SIMD::CPU.f16c?,
          f16c_avx2: SIMD::CPU.f16c_avx2?,
          f16c_fma: SIMD::CPU.f16c_fma?,
          avx512_bf16: SIMD::CPU.avx512_bf16?,
          avx512_fp16: SIMD::CPU.avx512_fp16?,
          avx512_popcnt: SIMD::CPU.avx512_popcnt?,
          arm_fp16: SIMD::CPU.arm_fp16?,
          arm_bf16: SIMD::CPU.arm_bf16?,
          hw_f16c: hw.f16c? && hw.sse2?,
          hw_f16c_avx2: hw.f16c? && hw.avx2?,
          hw_f16c_fma: hw.f16c? && hw.fma? && hw.avx2?,
          hw_avx512_bf16: hw.avx512_bf16? && hw.avx512? && hw.avx2?,
          hw_avx512_fp16: hw.avx512_fp16? && hw.avx512? && hw.avx2?,
          hw_avx512_popcnt: hw.avx512_popcnt? && hw.avx512? && hw.avx2?,
          hw_arm_fp16: hw.fp16? && hw.neon?,
          hw_arm_bf16: hw.bf16? && hw.neon?,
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

        f16c_res = run_probe.call("f16c")
        f16c_res["f16c"].as_bool.should be_false
        f16c_res["f16c_avx2"].as_bool.should be_false
        f16c_res["f16c_fma"].as_bool.should be_false
        f16c_res["avx512_bf16"].as_bool.should eq(f16c_res["hw_avx512_bf16"].as_bool)
        f16c_res["avx512_fp16"].as_bool.should eq(f16c_res["hw_avx512_fp16"].as_bool)
        f16c_res["arm_fp16"].as_bool.should eq(f16c_res["hw_arm_fp16"].as_bool)
        f16c_res["arm_bf16"].as_bool.should eq(f16c_res["hw_arm_bf16"].as_bool)

        {"avx512bf16", "avx512_bf16"}.each do |token|
          res = run_probe.call(token)
          res["avx512_bf16"].as_bool.should be_false
          res["avx512_fp16"].as_bool.should eq(res["hw_avx512_fp16"].as_bool)
          res["f16c"].as_bool.should eq(res["hw_f16c"].as_bool)
        end

        {"avx512fp16", "avx512_fp16"}.each do |token|
          res = run_probe.call(token)
          res["avx512_fp16"].as_bool.should be_false
          res["avx512_bf16"].as_bool.should eq(res["hw_avx512_bf16"].as_bool)
          res["f16c"].as_bool.should eq(res["hw_f16c"].as_bool)
        end

        {"avx512vpopcntdq", "avx512bitalg"}.each do |token|
          res = run_probe.call(token)
          res["avx512_popcnt"].as_bool.should be_false
          res["avx512_bf16"].as_bool.should eq(res["hw_avx512_bf16"].as_bool)
          res["avx512_fp16"].as_bool.should eq(res["hw_avx512_fp16"].as_bool)
        end

        fp16_res = run_probe.call("fp16")
        fp16_res["avx512_fp16"].as_bool.should be_false
        fp16_res["arm_fp16"].as_bool.should be_false
        fp16_res["f16c"].as_bool.should eq(fp16_res["hw_f16c"].as_bool)
        fp16_res["avx512_bf16"].as_bool.should eq(fp16_res["hw_avx512_bf16"].as_bool)
        fp16_res["arm_bf16"].as_bool.should eq(fp16_res["hw_arm_bf16"].as_bool)

        bf16_res = run_probe.call("bf16")
        bf16_res["avx512_bf16"].as_bool.should be_false
        bf16_res["arm_bf16"].as_bool.should be_false
        bf16_res["f16c"].as_bool.should eq(bf16_res["hw_f16c"].as_bool)
        bf16_res["avx512_fp16"].as_bool.should eq(bf16_res["hw_avx512_fp16"].as_bool)
        bf16_res["arm_fp16"].as_bool.should eq(bf16_res["hw_arm_fp16"].as_bool)

        avx512_res = run_probe.call("avx512")
        avx512_res["avx512_bf16"].as_bool.should be_false
        avx512_res["avx512_fp16"].as_bool.should be_false
        avx512_res["f16c"].as_bool.should eq(avx512_res["hw_f16c"].as_bool)
        avx512_res["f16c_avx2"].as_bool.should eq(avx512_res["hw_f16c_avx2"].as_bool)

        fma_res = run_probe.call("fma")
        fma_res["f16c_fma"].as_bool.should be_false
        fma_res["avx512_bf16"].as_bool.should be_false
        fma_res["avx512_fp16"].as_bool.should be_false
        fma_res["f16c"].as_bool.should eq(fma_res["hw_f16c"].as_bool)
        fma_res["f16c_avx2"].as_bool.should eq(fma_res["hw_f16c_avx2"].as_bool)

        avx2_res = run_probe.call("avx2")
        avx2_res["f16c_avx2"].as_bool.should be_false
        avx2_res["f16c_fma"].as_bool.should be_false
        avx2_res["avx512_bf16"].as_bool.should be_false
        avx2_res["avx512_fp16"].as_bool.should be_false
        avx2_res["f16c"].as_bool.should eq(avx2_res["hw_f16c"].as_bool)

        sse2_res = run_probe.call("sse2")
        sse2_res["f16c"].as_bool.should be_false
        sse2_res["f16c_avx2"].as_bool.should be_false
        sse2_res["f16c_fma"].as_bool.should be_false
        sse2_res["avx512_bf16"].as_bool.should be_false
        sse2_res["avx512_fp16"].as_bool.should be_false

        neon_res = run_probe.call("neon")
        neon_res["arm_fp16"].as_bool.should be_false
        neon_res["arm_bf16"].as_bool.should be_false

        all_res = run_probe.call("all")
        all_res["features"].as_i.should eq(0)
        all_res["f16c"].as_bool.should be_false
        all_res["f16c_avx2"].as_bool.should be_false
        all_res["f16c_fma"].as_bool.should be_false
        all_res["avx512_bf16"].as_bool.should be_false
        all_res["avx512_fp16"].as_bool.should be_false
        all_res["arm_fp16"].as_bool.should be_false
        all_res["arm_bf16"].as_bool.should be_false
      ensure
        File.delete?(probe_src)
        File.delete?(probe_bin)
        File.delete?("#{probe_bin}.exe")
        File.delete?("#{probe_bin}.pdb")
      end
    end
  end
end
