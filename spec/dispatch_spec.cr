require "json"
require "./spec-helper"

private def find_doc_type(node : JSON::Any, full_name : String) : JSON::Any?
  return node if node["full_name"]?.try(&.as_s?) == full_name
  if types = node["types"]?.try(&.as_a?)
    types.each do |child|
      found = find_doc_type(child, full_name)
      return found if found
    end
  end
  nil
end

describe SIMD do
  it "always supports the reference backend and chooses a supported default" do
    SIMD.supported_backends.should contain(SIMD::Backend::Scalar)
    SIMD.supported_backends.should contain(SIMD.backend)
    SIMD.supported_backends.uniq.should eq(SIMD.supported_backends)
  end

  it "rejects unsupported backend overrides rather than executing illegal instructions" do
    unsupported = [SIMD::Backend::AVX2, SIMD::Backend::SSE2, SIMD::Backend::NEON].find do |backend|
      !SIMD::CPU.supported?(backend)
    end
    if unsupported
      expect_raises(ArgumentError, /unsupported SIMD backend/) do
        SIMD.find_byte(Bytes[1_u8], 1_u8, backend: unsupported)
      end
    end
  end

  it "has a backend-independent scalar contract" do
    SIMD.find_byte(Bytes.empty, 12_u8, backend: SIMD::Backend::Scalar).should be_nil
    SIMD.count_byte(Bytes.empty, 12_u8, backend: SIMD::Backend::Scalar).should eq(0)
    SIMD.first_non_ascii(Bytes.empty, backend: SIMD::Backend::Scalar).should be_nil
  end

  it "selects narrow kernels for narrow buffers before wider AVX2 kernels" do
    SIMD::CPU.resolve(SIMD::Backend::Auto, 0, 16).should eq(SIMD::Backend::Scalar)
    SIMD::CPU.resolve(SIMD::Backend::Auto, 15, 16).should eq(SIMD::Backend::Scalar)
    if SIMD::CPU.features.sse2?
      SIMD::CPU.resolve(SIMD::Backend::Auto, 16, 16).should eq(SIMD::Backend::SSE2)
      SIMD::CPU.resolve(SIMD::Backend::Auto, 31, 16).should eq(SIMD::Backend::SSE2)
    elsif SIMD::CPU.features.neon?
      SIMD::CPU.resolve(SIMD::Backend::Auto, 16, 16).should eq(SIMD::Backend::NEON)
    end
    if SIMD::CPU.features.avx2?
      SIMD::CPU.resolve(SIMD::Backend::Auto, 32, 16).should eq(SIMD::Backend::AVX2)
    end
    SIMD::CPU.resolve(SIMD::Backend::Scalar, 4_096, 16).should eq(SIMD::Backend::Scalar)
  end

  it "starts generated matches on bytes at half a vector on x86-64" do
    features = SIMD::CPU.features
    # Both are false on AArch64, where these graphs keep `resolve`.
    narrow = features.sse2? ? SIMD::Backend::SSE2 : SIMD::Backend::Scalar
    wide = features.avx2? ? SIMD::Backend::AVX2 : narrow
    { {0, SIMD::Backend::Scalar}, {7, SIMD::Backend::Scalar}, {8, narrow}, {31, narrow}, {32, wide}, {Int32::MAX, wide} }.each do |n, expected|
      SIMD::CPU.resolve_half(SIMD::Backend::Auto, n, 8).should eq(expected)
    end
    explicit_backends.each { |backend| SIMD::CPU.resolve_half(backend, 1, 8).should eq(backend.family) }
  end

  it "guards negative lengths/minimums and Int32 overflow in SIMD::CPU.resolve" do
    expect_raises(ArgumentError, /SIMD minimum must be non-negative/) do
      SIMD::CPU.resolve(SIMD::Backend::Auto, 0, -1)
    end
    expect_raises(ArgumentError, /SIMD length must be non-negative/) do
      SIMD::CPU.resolve(SIMD::Backend::Auto, -1, 16)
    end
    expect_raises(ArgumentError, /SIMD length must be non-negative/) do
      SIMD::CPU.resolve(SIMD::Backend::Scalar, -1, 16)
    end

    expected_narrow =
      if SIMD::CPU.features.sse2?
        SIMD::Backend::SSE2
      elsif SIMD::CPU.features.neon?
        SIMD::Backend::NEON
      else
        SIMD::Backend::Scalar
      end

    SIMD::CPU.resolve(SIMD::Backend::Auto, Int32::MAX, Int32::MAX).should eq(expected_narrow)
    SIMD::CPU.resolve(SIMD::Backend::Auto, Int32::MAX, (Int32::MAX // 2) + 1).should eq(expected_narrow)
  end

  {% if flag?(:x86_64) %}
    # A search inside `capture_dispatch` takes the full dispatcher, so no trace shows these.
    it "sends a search straight to AVX2 or AVX-512 only with their features and without a sink" do
      next if SIMD::CPU.trace?
      limits = -> { {SIMD::CPU.direct_comparison, SIMD::CPU.direct_avx2_max, SIMD::CPU.direct_avx512_over} }
      features = SIMD::CPU.features
      wide = {features.avx512?, features.avx2?, features.bmi2?, features.popcnt?, features.ssse3?}.all?
      avx2 = features.avx2? && features.ssse3? && features.sse2?
      # Zen 5 is AMD's family 26. Linux says what the CPU is, elsewhere either answer will do.
      cpu = File.exists?("/proc/cpuinfo") ? File.read("/proc/cpuinfo") : nil
      zen5 = cpu ? cpu.includes?("AuthenticAMD") && cpu.matches?(/^cpu family\s*: 26$/m) : SIMD::CPU.direct_comparison == 3
      expected = if wide
                   {zen5 ? 3 : 2, 64, 64}
                 else
                   {features.sse2? ? 1 : 0, avx2 ? Int32::MAX : 0, Int32::MAX}
                 end
      limits.call.should eq(expected)
      SIMD::CPU.capture_dispatch { limits.call.should eq({0, 0, Int32::MAX}) }
      limits.call.should eq(expected)
    end

    it "sends a generated match straight to the best kernels of this CPU, and nowhere with a sink" do
      next if SIMD::CPU.trace?
      features = SIMD::CPU.features
      expected = SIMD::CPU.avx512? ? 3 : (features.avx2? ? 2 : (features.sse2? ? 1 : 0))
      SIMD::CPU.direct_match_tier.should eq(expected)
      SIMD::CPU.capture_dispatch { SIMD::CPU.direct_match_tier.should eq(0) }
      SIMD::CPU.direct_match_tier.should eq(expected)
    end
  {% end %}

  it "supports SIMD_DISABLE_FEATURES aliases, independent VNNI flags, fma->AVX512 cascade, and all" do
    repo_root = File.expand_path("..", __DIR__)
    src_path = File.join(repo_root, "src")
    tmp_dir = ENV["TMPDIR"]? || Dir.tempdir
    probe_src = File.join(tmp_dir, "rt4_11_cpu_probe_#{Process.pid}.cr")
    probe_bin = File.join(tmp_dir, "rt4_11_cpu_probe_#{Process.pid}")

    cp_io = IO::Memory.new
    Process.run("crystal", ["env", "CRYSTAL_PATH"], output: cp_io)
    crystal_path = "#{src_path}#{Process::PATH_DELIMITER}#{cp_io.to_s.strip}"

    File.write(probe_src, <<-CRYSTAL)
      require "json"
      require "SIMD"
      puts({
        features: SIMD::CPU.features.value,
        best: SIMD::CPU.best.to_s,
        fma: SIMD::CPU.fma?,
        avx512: SIMD::CPU.avx512?,
        avx512_vnni: SIMD::CPU.avx512_vnni?,
        avx_vnni: SIMD::CPU.avx_vnni?,
        avx512_vbmi: SIMD::CPU.avx512_vbmi?,
        avx512_popcnt: SIMD::CPU.avx512_popcnt?,
        sse41: SIMD::CPU.sse41?,
        popcnt: SIMD::CPU.popcnt?,
        hw_avx_vnni: SIMD::CPU.hardware_features.avxvnni? && SIMD::CPU.hardware_features.avx2?,
        hw_avx512_vnni: SIMD::CPU.hardware_features.avx512_vnni? && SIMD::CPU.hardware_features.avx512? && SIMD::CPU.hardware_features.avx2?,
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

      fma_res = run_probe.call("fma")
      fma_res["fma"].as_bool.should be_false
      fma_res["avx512"].as_bool.should be_false
      fma_res["avx512_vnni"].as_bool.should be_false
      fma_res["avx512_vbmi"].as_bool.should be_false
      fma_res["avx512_popcnt"].as_bool.should be_false

      avx512f_res = run_probe.call("avx512f")
      avx512f_res["avx512"].as_bool.should be_false

      avx512vnni_res = run_probe.call("avx512vnni")
      avx512vnni_res["avx512_vnni"].as_bool.should be_false
      avx512vnni_res["avx_vnni"].as_bool.should eq(avx512vnni_res["hw_avx_vnni"].as_bool)

      avxvnni_res = run_probe.call("avxvnni")
      avxvnni_res["avx_vnni"].as_bool.should be_false
      avxvnni_res["avx512_vnni"].as_bool.should eq(avxvnni_res["hw_avx512_vnni"].as_bool)

      aliases_res = run_probe.call("avx512vbmi,avx512popcnt,sse4_1")
      aliases_res["avx512_vbmi"].as_bool.should be_false
      aliases_res["avx512_popcnt"].as_bool.should be_false
      aliases_res["sse41"].as_bool.should be_false

      all_res = run_probe.call("all")
      all_res["features"].as_i.should eq(0)
      all_res["best"].as_s.should eq("Scalar")
      all_res["popcnt"].as_bool.should be_false
    ensure
      File.delete?(probe_src)
      File.delete?(probe_bin)
    end
  end

  {% if flag?(:x86_64) %}
    if SIMD::CPU.features.avx2? && SIMD::CPU.ssse3? && ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "honors the SSSE3 mask inside short AVX2 searches", tags: "no-avx512-children" do
        source = File.join(__DIR__, "support", "SSSE3-search.cr")
        binary = File.tempname("simd-ssse3-", {% if flag?(:win32) %}".exe"{% else %}""{% end %})
        begin
          errors = IO::Memory.new
          build = Process.run("crystal", ["build", source, "--no-debug", "-o", binary], error: errors)
          build.success?.should be_true, errors.to_s
          ["", "ssse3"].each do |mask|
            status = Process.run(binary, env: {"SIMD_DISABLE_FEATURES" => mask}, error: errors)
            status.success?.should be_true, "SIMD_DISABLE_FEATURES=#{mask}: #{errors}"
          end
        ensure
          File.delete?(binary)
        end
      end
    end
  {% end %}

  # Tagged `no-avx512-children`: the child is the compiler, which runs no
  # SIMD kernel; CI skips it under Intel SDE, where it would be emulated.
  it "documents dispatch types and hides internal CPU constants and bindings", tags: "no-avx512-children" do
    repo_root = File.expand_path("..", __DIR__)
    out_io = IO::Memory.new
    err_io = IO::Memory.new
    status = Process.run("crystal", ["docs", "--format=json", "src/SIMD.cr", "src/SIMD/compiler.cr"], chdir: repo_root, output: out_io, error: err_io)
    status.success?.should be_true, err_io.to_s

    docs = JSON.parse(out_io.to_s)
    program = docs["program"]
    cpu_doc = find_doc_type(program, "SIMD::CPU").not_nil!

    method_names = (cpu_doc["class_methods"]?.try(&.as_a) || [] of JSON::Any).map(&.["name"].as_s)
    method_names.should contain("features")
    method_names.should contain("hardware_features")
    method_names.should contain("l1d_bytes")

    const_names = (cpu_doc["constants"]?.try(&.as_a) || [] of JSON::Any).map(&.["name"].as_s)
    const_names.should_not contain("FEATURES")
    const_names.should_not contain("HARDWARE_FEATURES")
    const_names.should_not contain("L1D_BYTES")

    %w(SIMD::CPU::Dispatch::Event SIMD::CPU::Dispatch::Sink).each do |name|
      find_doc_type(cpu_doc, name).should_not be_nil
    end
    %w(SIMD::CPU::Darwin SIMD::CPU::Linux SIMD::CPU::Win32).each do |name|
      find_doc_type(cpu_doc, name).should be_nil
    end
  end
end
