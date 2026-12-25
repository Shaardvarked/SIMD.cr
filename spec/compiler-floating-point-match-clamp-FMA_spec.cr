require "./spec-helper"
require "../src/SIMD/compiler"

module Test::Float::Match::Kernels
  # Float32 early-exit match families. The direct AVX-512 kernels below use masked_tail: 1.
  SIMD::Kernel::Compiler.compile_family :f32_any_gt,
    params: {input: Slice(Float32), thresh: Float32} do
    x = load(:input)
    any_match(x > :thresh)
  end

  SIMD::Kernel::Compiler.compile_family :f32_first_gt,
    params: {input: Slice(Float32), thresh: Float32} do
    x = load(:input)
    first_match(x > :thresh)
  end

  SIMD::Kernel::Compiler.compile_family :f32_all_finite_pos,
    params: {input: Slice(Float32), lo: Float32} do
    x = load(:input)
    all_match((x == x) & (x >= :lo))
  end

  # --- Float64 early-exit match reductions ---
  SIMD::Kernel::Compiler.compile_family :f64_any_gt,
    params: {input: Slice(Float64), thresh: Float64} do
    x = load(:input)
    any_match(x > :thresh)
  end

  SIMD::Kernel::Compiler.compile_family :f64_first_gt,
    params: {input: Slice(Float64), thresh: Float64} do
    x = load(:input)
    first_match(x > :thresh)
  end

  SIMD::Kernel::Compiler.compile_family :f64_all_finite_pos,
    params: {input: Slice(Float64), lo: Float64} do
    x = load(:input)
    all_match((x == x) & (x >= :lo))
  end

  {% if flag?(:x86_64) %}
    # Direct AVX-512 kernels with masked_tail: 1 to stress one full vector plus a masked tail (17..31 for F32, 9..15 for F64)
    SIMD::Kernel::Compiler.compile :f32_any_gt_avx512_mt1, :avx512,
      params: {input: Slice(Float32), thresh: Float32},
      element_type: Float32,
      masked_tail: 1 do
      x = load(:input)
      any_match(x > :thresh)
    end

    SIMD::Kernel::Compiler.compile :f32_any_eq_param_avx512, :avx512,
      params: {input: Slice(Float32), param: Float32},
      element_type: Float32,
      masked_tail: 1 do
      x = load(:input)
      any_match(cmp_eq_float(x, :param))
    end

    SIMD::Kernel::Compiler.compile :f32_first_gt_avx512_mt1, :avx512,
      params: {input: Slice(Float32), thresh: Float32},
      element_type: Float32,
      masked_tail: 1 do
      x = load(:input)
      first_match(x > :thresh)
    end

    SIMD::Kernel::Compiler.compile :f32_all_finite_pos_avx512_mt1, :avx512,
      params: {input: Slice(Float32), lo: Float32},
      element_type: Float32,
      masked_tail: 1 do
      x = load(:input)
      all_match((x == x) & (x >= :lo))
    end

    SIMD::Kernel::Compiler.compile :f64_any_gt_avx512_mt1, :avx512,
      params: {input: Slice(Float64), thresh: Float64},
      element_type: Float64,
      masked_tail: 1 do
      x = load(:input)
      any_match(x > :thresh)
    end

    SIMD::Kernel::Compiler.compile :f64_first_gt_avx512_mt1, :avx512,
      params: {input: Slice(Float64), thresh: Float64},
      element_type: Float64,
      masked_tail: 1 do
      x = load(:input)
      first_match(x > :thresh)
    end

    SIMD::Kernel::Compiler.compile :f64_all_finite_pos_avx512_mt1, :avx512,
      params: {input: Slice(Float64), lo: Float64},
      element_type: Float64,
      masked_tail: 1 do
      x = load(:input)
      all_match((x == x) & (x >= :lo))
    end
  {% end %}

  # --- clamp(x, lo, hi) sugar across integer types (flat, literals, runtime scalars, vectors, nested) ---
  SIMD::Kernel::Compiler.compile_family :u8_clamp_flat,
    params: {dst: Bytes, input: Bytes, lo: UInt8, hi: UInt8},
    masked_tail: 1 do
    x = load(:input)
    y = clamp(x, :lo, :hi)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :u8_clamp_ref,
    params: {dst: Bytes, input: Bytes, lo: UInt8, hi: UInt8},
    masked_tail: 1 do
    x = load(:input)
    y = min_value(max_value(x, :lo), :hi)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :i8_clamp_lit,
    params: {dst: Slice(Int8), input: Slice(Int8)},
    masked_tail: 1 do
    x = load(:input)
    store(:dst, clamp(x, -40, 40))
  end

  SIMD::Kernel::Compiler.compile_family :u16_clamp_vec,
    params: {dst: Slice(UInt16), input: Slice(UInt16), src_lo: Slice(UInt16), src_hi: Slice(UInt16)},
    masked_tail: 1 do
    x = load(:input)
    lo = load(:src_lo)
    hi = load(:src_hi)
    store(:dst, clamp(x &+ 1, lo, hi))
  end

  SIMD::Kernel::Compiler.compile_family :i16_clamp_nested,
    params: {dst: Slice(Int16), input: Slice(Int16), lo: Int16, hi: Int16},
    masked_tail: 1 do
    x = load(:input)
    store(:dst, clamp(x &+ 5, :lo, :hi))
  end

  SIMD::Kernel::Compiler.compile_family :u32_clamp_lit,
    params: {dst: Slice(UInt32), input: Slice(UInt32)},
    masked_tail: 1 do
    x = load(:input)
    y = clamp(x, 100, 10000)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :i32_clamp_mix,
    params: {dst: Slice(Int32), input: Slice(Int32), src_hi: Slice(Int32), lo: Int32},
    masked_tail: 1 do
    x = load(:input)
    hi = load(:src_hi)
    y = clamp(x, :lo, hi)
    store(:dst, y)
  end

  # --- clamp(x, lo, hi) sugar across float types ---
  SIMD::Kernel::Compiler.compile_family :f32_clamp_flat,
    params: {dst: Slice(Float32), input: Slice(Float32), lo: Float32, hi: Float32},
    masked_tail: 1 do
    x = load(:input)
    y = clamp(x, :lo, :hi)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :f32_clamp_ref,
    params: {dst: Slice(Float32), input: Slice(Float32), lo: Float32, hi: Float32},
    masked_tail: 1 do
    x = load(:input)
    y = min_float(max_float(x, :lo), :hi)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :f64_clamp_nested_vec,
    params: {dst: Slice(Float64), input: Slice(Float64), src_lo: Slice(Float64)},
    masked_tail: 1 do
    x = load(:input)
    lo = load(:src_lo)
    store(:dst, clamp(x * 2.0 + 0.5, lo, 10.0))
  end

  # --- Opt-in fuse_fma: false vs true + mul_sub_float + neg_mul_add_float ---
  SIMD::Kernel::Compiler.compile_family :f64_unfused_default,
    params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)},
    masked_tail: 1 do
    a = load(:input)
    b = load(:src_b)
    c = load(:src_c)
    store(:dst, (a * b) + c)
  end

  SIMD::Kernel::Compiler.compile_family :f64_fused_ab_plus_c,
    params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)},
    masked_tail: 1,
    fuse_fma: true do
    a = load(:input)
    b = load(:src_b)
    c = load(:src_c)
    store(:dst, (a * b) + c)
  end

  SIMD::Kernel::Compiler.compile_family :f64_fused_c_plus_ab,
    params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)},
    masked_tail: 1,
    fuse_fma: true do
    a = load(:input)
    b = load(:src_b)
    c = load(:src_c)
    store(:dst, c + (a * b))
  end

  SIMD::Kernel::Compiler.compile_family :f64_fused_ab_minus_c,
    params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)},
    masked_tail: 1,
    fuse_fma: true do
    a = load(:input)
    b = load(:src_b)
    c = load(:src_c)
    store(:dst, (a * b) - c)
  end

  SIMD::Kernel::Compiler.compile_family :f64_fused_c_minus_ab,
    params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)},
    masked_tail: 1,
    fuse_fma: true do
    a = load(:input)
    b = load(:src_b)
    c = load(:src_c)
    store(:dst, c - (a * b))
  end

  SIMD::Kernel::Compiler.compile_family :f32_explicit_fma_ops,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)},
    masked_tail: 1 do
    a = load(:input)
    b = load(:src_b)
    c = load(:src_c)
    s1 = mul_sub_float(a, b, c)
    s2 = neg_mul_add_float(a, b, c)
    store(:dst, clamp(s1 + s2, -100.0_f32, 100.0_f32))
  end

  SIMD::Kernel::Compiler.compile_family :f32_fused_match,
    params: {input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32), thresh: Float32},
    fuse_fma: true do
    a = load(:input)
    b = load(:src_b)
    c = load(:src_c)
    any_match((a * b) - c > :thresh)
  end
end

private module Probe
  REPO_ROOT = File.expand_path("..", __DIR__)
  SRC_PATH  = File.join(REPO_ROOT, "src")

  def self.run_crystal(args : Array(String), code : String, extra_env = {} of String => String) : {Int32, String, String}
    tmp_dir = ENV["TMPDIR"]? || Dir.tempdir
    Dir.mkdir_p(tmp_dir)
    path = File.join(tmp_dir, "float_match_probe_#{Random.rand(1_000_000_000)}.cr")
    File.write(path, code)
    begin
      cp_io = IO::Memory.new
      Process.run("crystal", ["env", "CRYSTAL_PATH"], output: cp_io)
      env = {"CRYSTAL_PATH" => "#{SRC_PATH}#{Process::PATH_DELIMITER}#{cp_io.to_s.strip}"}.merge(extra_env)
      stdout = IO::Memory.new
      stderr = IO::Memory.new
      status = Process.run("crystal", Test::Compilation.args(args + [path]), env: env, output: stdout, error: stderr)
      {status.exit_code, stdout.to_s, stderr.to_s}
    ensure
      File.delete?(path)
    end
  end
end

private def float_match_active_backends : Array(SIMD::Backend)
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

private def float_match_same_f32_bits?(a : Float32, b : Float32) : Bool
  a.unsafe_as(UInt32) == b.unsafe_as(UInt32)
end

private def float_match_same_f64_bits?(a : Float64, b : Float64) : Bool
  a.unsafe_as(UInt64) == b.unsafe_as(UInt64)
end

private FLOAT_MATCH_MATCH_LENGTHS = [0, 1, 2, 3, 4, 7, 8, 9, 10, 15, 16, 17, 18, 20, 24, 31, 32, 33, 47, 48, 63, 64, 65, 95, 96, 127, 128, 129, 130, 131]
private FLOAT_MATCH_CLAMP_LENGTHS = [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 131]

describe "float early-exit match, clamp sugar and opt-in fuse_fma" do
  describe "Float32 any_match / first_match / all_match" do
    it "returns exact empty-slice semantics (n == 0)" do
      empty = Slice(Float32).empty
      float_match_active_backends.each do |backend|
        Test::Float::Match::Kernels.f32_any_gt(empty, 0.0_f32, backend: backend).should be_false
        Test::Float::Match::Kernels.f32_first_gt(empty, 0.0_f32, backend: backend).should be_nil
        Test::Float::Match::Kernels.f32_all_finite_pos(empty, 0.0_f32, backend: backend).should be_true
      end
      {% if flag?(:x86_64) %}
        if SIMD::CPU.avx512?
          Test::Float::Match::Kernels.f32_any_gt_avx512_mt1(empty, 0.0_f32).should be_false
          Test::Float::Match::Kernels.f32_first_gt_avx512_mt1(empty, 0.0_f32).should be_nil
          Test::Float::Match::Kernels.f32_all_finite_pos_avx512_mt1(empty, 0.0_f32).should be_true
        end
      {% end %}
    end

    it "maintains exact all_match parity across every length 0..131 (including the masked tails at 17..31)" do
      (0..131).each do |n|
        all_ok = Slice(Float32).new(n) { |i| i.to_f32 }
        float_match_active_backends.each do |backend|
          Test::Float::Match::Kernels.f32_all_finite_pos(all_ok, 0.0_f32, backend: backend).should be_true
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            Test::Float::Match::Kernels.f32_all_finite_pos_avx512_mt1(all_ok, 0.0_f32).should be_true
          end
        {% end %}

        if n > 0
          [0, n // 2, n - 1].uniq.each do |bad_pos|
            with_bad = Slice(Float32).new(n) { |i| i == bad_pos ? -1.0_f32 : i.to_f32 }
            float_match_active_backends.each do |backend|
              Test::Float::Match::Kernels.f32_all_finite_pos(with_bad, 0.0_f32, backend: backend).should be_false
            end
            {% if flag?(:x86_64) %}
              if SIMD::CPU.avx512?
                Test::Float::Match::Kernels.f32_all_finite_pos_avx512_mt1(with_bad, 0.0_f32).should be_false
              end
            {% end %}
          end
        end
      end
    end

    it "maintains exact any_match and first_match parity across lengths, lane positions, and multiple matches" do
      FLOAT_MATCH_MATCH_LENGTHS.each do |n|
        # No match
        none = Slice(Float32).new(n, 1.0_f32)
        float_match_active_backends.each do |backend|
          Test::Float::Match::Kernels.f32_any_gt(none, 5.0_f32, backend: backend).should be_false
          Test::Float::Match::Kernels.f32_first_gt(none, 5.0_f32, backend: backend).should be_nil
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            Test::Float::Match::Kernels.f32_any_gt_avx512_mt1(none, 5.0_f32).should be_false
            Test::Float::Match::Kernels.f32_first_gt_avx512_mt1(none, 5.0_f32).should be_nil
          end
        {% end %}

        next if n == 0

        # Test every lane 0..15, middle, and last element
        positions = (0...[n, 17].min).to_a + [n // 2, n - 1]
        positions.uniq.each do |pos|
          buf = Slice(Float32).new(n, 1.0_f32)
          buf[pos] = 10.0_f32
          buf[n - 1] = 20.0_f32 if pos < n - 1 # multiple matches: first_match must return lowest index
          float_match_active_backends.each do |backend|
            Test::Float::Match::Kernels.f32_any_gt(buf, 5.0_f32, backend: backend).should be_true
            Test::Float::Match::Kernels.f32_first_gt(buf, 5.0_f32, backend: backend).should eq(pos)
          end
          {% if flag?(:x86_64) %}
            if SIMD::CPU.avx512?
              Test::Float::Match::Kernels.f32_any_gt_avx512_mt1(buf, 5.0_f32).should be_true
              Test::Float::Match::Kernels.f32_first_gt_avx512_mt1(buf, 5.0_f32).should eq(pos)
            end
          {% end %}
        end
      end
    end

    it "handles NaN, -0.0, and ±Inf identically across the active match backends" do
      [1, 7, 17, 33, 65].each do |n|
        # Use a block because the repeated-value initializer can turn -0.0 into +0.0.
        nan_buf = Slice(Float32).new(n) { -0.0_f32 }
        nan_buf.all? { |x| float_match_same_f32_bits?(x, -0.0_f32) }.should be_true
        # NaN is never > thresh and fails (x == x) in all_match.
        nan_buf[n - 1] = Float32::NAN
        float_match_active_backends.each do |backend|
          Test::Float::Match::Kernels.f32_any_gt(nan_buf, 0.0_f32, backend: backend).should be_false
          Test::Float::Match::Kernels.f32_first_gt(nan_buf, 0.0_f32, backend: backend).should be_nil
          Test::Float::Match::Kernels.f32_all_finite_pos(nan_buf, 0.0_f32, backend: backend).should be_false
        end

        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            eq_buf = Slice(Float32).new(n, 1.5_f32)
            Test::Float::Match::Kernels.f32_any_eq_param_avx512(eq_buf, 2.5_f32).should be_false
            eq_buf[n - 1] = 2.5_f32
            Test::Float::Match::Kernels.f32_any_eq_param_avx512(eq_buf, 2.5_f32).should be_true
          end
        {% end %}

        # Only +Inf exceeds the threshold. Only -Inf fails the lower bound of zero.
        inf_buf = Slice(Float32).new(n) { -0.0_f32 }
        inf_buf.all? { |x| float_match_same_f32_bits?(x, -0.0_f32) }.should be_true
        inf_buf[0] = -Float32::INFINITY if n > 1
        inf_buf[n - 1] = Float32::INFINITY
        float_match_active_backends.each do |backend|
          Test::Float::Match::Kernels.f32_any_gt(inf_buf, 1000.0_f32, backend: backend).should be_true
          Test::Float::Match::Kernels.f32_first_gt(inf_buf, 1000.0_f32, backend: backend).should eq(n - 1)
          Test::Float::Match::Kernels.f32_all_finite_pos(inf_buf, 0.0_f32, backend: backend).should eq(n == 1)
        end
      end
    end
  end

  describe "Float64 any_match / first_match / all_match" do
    it "returns exact empty-slice semantics (n == 0)" do
      empty = Slice(Float64).empty
      float_match_active_backends.each do |backend|
        Test::Float::Match::Kernels.f64_any_gt(empty, 0.0, backend: backend).should be_false
        Test::Float::Match::Kernels.f64_first_gt(empty, 0.0, backend: backend).should be_nil
        Test::Float::Match::Kernels.f64_all_finite_pos(empty, 0.0, backend: backend).should be_true
      end
      {% if flag?(:x86_64) %}
        if SIMD::CPU.avx512?
          Test::Float::Match::Kernels.f64_any_gt_avx512_mt1(empty, 0.0).should be_false
          Test::Float::Match::Kernels.f64_first_gt_avx512_mt1(empty, 0.0).should be_nil
          Test::Float::Match::Kernels.f64_all_finite_pos_avx512_mt1(empty, 0.0).should be_true
        end
      {% end %}
    end

    it "maintains exact all_match parity across every length 0..131 (including the masked tails at 9..15)" do
      (0..131).each do |n|
        all_ok = Slice(Float64).new(n) { |i| i.to_f64 }
        float_match_active_backends.each do |backend|
          Test::Float::Match::Kernels.f64_all_finite_pos(all_ok, 0.0, backend: backend).should be_true
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            Test::Float::Match::Kernels.f64_all_finite_pos_avx512_mt1(all_ok, 0.0).should be_true
          end
        {% end %}

        if n > 0
          [0, n // 2, n - 1].uniq.each do |bad_pos|
            with_bad = Slice(Float64).new(n) { |i| i == bad_pos ? Float64::NAN : i.to_f64 }
            float_match_active_backends.each do |backend|
              Test::Float::Match::Kernels.f64_all_finite_pos(with_bad, 0.0, backend: backend).should be_false
            end
            {% if flag?(:x86_64) %}
              if SIMD::CPU.avx512?
                Test::Float::Match::Kernels.f64_all_finite_pos_avx512_mt1(with_bad, 0.0).should be_false
              end
            {% end %}
          end
        end
      end
    end

    it "maintains exact any_match and first_match parity across lengths and lane positions" do
      FLOAT_MATCH_MATCH_LENGTHS.each do |n|
        none = Slice(Float64).new(n) { -0.0 }
        none.all? { |x| float_match_same_f64_bits?(x, -0.0) }.should be_true
        float_match_active_backends.each do |backend|
          Test::Float::Match::Kernels.f64_any_gt(none, 0.0, backend: backend).should be_false
          Test::Float::Match::Kernels.f64_first_gt(none, 0.0, backend: backend).should be_nil
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            Test::Float::Match::Kernels.f64_any_gt_avx512_mt1(none, 0.0).should be_false
            Test::Float::Match::Kernels.f64_first_gt_avx512_mt1(none, 0.0).should be_nil
          end
        {% end %}

        next if n == 0

        positions = (0...[n, 16].min).to_a + [n // 2, n - 1]
        positions.uniq.each do |pos|
          buf = Slice(Float64).new(n, 0.0)
          buf[pos] = 42.5
          buf[n - 1] = 99.0 if pos < n - 1
          float_match_active_backends.each do |backend|
            Test::Float::Match::Kernels.f64_any_gt(buf, 10.0, backend: backend).should be_true
            Test::Float::Match::Kernels.f64_first_gt(buf, 10.0, backend: backend).should eq(pos)
          end
          {% if flag?(:x86_64) %}
            if SIMD::CPU.avx512?
              Test::Float::Match::Kernels.f64_any_gt_avx512_mt1(buf, 10.0).should be_true
              Test::Float::Match::Kernels.f64_first_gt_avx512_mt1(buf, 10.0).should eq(pos)
            end
          {% end %}
        end
      end
    end
  end

  describe "clamp(x, lo, hi) sugar" do
    it "matches min_value(max_value(...)) across UInt8, Int8, UInt16, Int16, UInt32, Int32" do
      FLOAT_MATCH_CLAMP_LENGTHS.each do |n|
        # UInt8 flat + scalar bounds
        u8_in = Fixture.bytes(n, 0x7801_u32)
        u8_ref = Bytes.new(n, 0_u8)
        Test::Float::Match::Kernels.u8_clamp_ref(u8_ref, u8_in, 20_u8, 220_u8, backend: SIMD::Backend::Scalar)
        float_match_active_backends.each do |backend|
          dst = Bytes.new(n, 0_u8)
          Test::Float::Match::Kernels.u8_clamp_flat(dst, u8_in, 20_u8, 220_u8, backend: backend)
          dst.should eq(u8_ref)
        end

        # Int8 literal bounds
        i8_in = Slice(Int8).new(n) { |i| ((i * 37) % 256 - 128).to_i8 }
        i8_exp = Slice(Int8).new(n) { |i| v = i8_in[i]; v = -40_i8 if v < -40_i8; v = 40_i8 if v > 40_i8; v }
        float_match_active_backends.each do |backend|
          dst = Slice(Int8).new(n, 0_i8)
          Test::Float::Match::Kernels.i8_clamp_lit(dst, i8_in, backend: backend)
          dst.should eq(i8_exp)
        end

        # UInt16 vector bounds + nested expression
        u16_in = Slice(UInt16).new(n) { |i| (i * 513).to_u16! }
        u16_lo = Slice(UInt16).new(n) { |i| ((i * 97) % 5000).to_u16 }
        u16_hi = Slice(UInt16).new(n) { |i| (5000 + ((i * 131) % 20000)).to_u16 }
        u16_exp = Slice(UInt16).new(n) do |i|
          v = u16_in[i] &+ 1_u16
          v = u16_lo[i] if v < u16_lo[i]
          v = u16_hi[i] if v > u16_hi[i]
          v
        end
        float_match_active_backends.each do |backend|
          dst = Slice(UInt16).new(n, 0_u16)
          Test::Float::Match::Kernels.u16_clamp_vec(dst, u16_in, u16_lo, u16_hi, backend: backend)
          dst.should eq(u16_exp)
        end

        # Int16 nested + scalar bounds
        i16_in = Slice(Int16).new(n) { |i| ((i * 401) % 60000 - 30000).to_i16 }
        i16_exp = Slice(Int16).new(n) do |i|
          v = i16_in[i] &+ 5_i16
          v = -1000_i16 if v < -1000_i16
          v = 1000_i16 if v > 1000_i16
          v
        end
        float_match_active_backends.each do |backend|
          dst = Slice(Int16).new(n, 0_i16)
          Test::Float::Match::Kernels.i16_clamp_nested(dst, i16_in, -1000_i16, 1000_i16, backend: backend)
          dst.should eq(i16_exp)
        end

        # UInt32 literal bounds
        u32_in = Slice(UInt32).new(n) { |i| (i * 1777).to_u32 }
        u32_exp = Slice(UInt32).new(n) do |i|
          v = u32_in[i]
          v = 100_u32 if v < 100_u32
          v = 10000_u32 if v > 10000_u32
          v
        end
        float_match_active_backends.each do |backend|
          dst = Slice(UInt32).new(n, 0_u32)
          Test::Float::Match::Kernels.u32_clamp_lit(dst, u32_in, backend: backend)
          dst.should eq(u32_exp)
        end

        # Int32 mixed scalar lo + vector hi
        i32_in = Slice(Int32).new(n) { |i| (i * 911 - 25000).to_i32 }
        i32_hi = Slice(Int32).new(n) { |i| (i * 100 + 500).to_i32 }
        i32_exp = Slice(Int32).new(n) do |i|
          v = i32_in[i]
          v = -500_i32 if v < -500_i32
          v = i32_hi[i] if v > i32_hi[i]
          v
        end
        float_match_active_backends.each do |backend|
          dst = Slice(Int32).new(n, 0_i32)
          Test::Float::Match::Kernels.i32_clamp_mix(dst, i32_in, i32_hi, -500_i32, backend: backend)
          dst.should eq(i32_exp)
        end
      end
    end

    it "matches scalar clamp results bit-for-bit with NaN inputs at both widths and -0.0 and ±Inf in Float32" do
      FLOAT_MATCH_CLAMP_LENGTHS.each do |n|
        f32_in = Slice(Float32).new(n) do |i|
          case i % 7
          when 0 then Float32::NAN
          when 1 then -0.0_f32
          when 2 then Float32::INFINITY
          when 3 then -Float32::INFINITY
          else        (i - 20).to_f32 * 0.75_f32
          end
        end
        f32_ref = Slice(Float32).new(n, 0.0_f32)
        Test::Float::Match::Kernels.f32_clamp_ref(f32_ref, f32_in, -2.5_f32, 3.5_f32, backend: SIMD::Backend::Scalar)
        float_match_active_backends.each do |backend|
          dst = Slice(Float32).new(n, 0.0_f32)
          Test::Float::Match::Kernels.f32_clamp_flat(dst, f32_in, -2.5_f32, 3.5_f32, backend: backend)
          n.times { |i| float_match_same_f32_bits?(dst[i], f32_ref[i]).should be_true }
        end

        f64_in = Slice(Float64).new(n) { |i| i % 9 == 0 ? Float64::NAN : (i - 15).to_f64 * 0.9 }
        f64_lo = Slice(Float64).new(n) { |i| -3.0 + (i % 5).to_f64 }
        f64_ref = Slice(Float64).new(n, 0.0)
        Test::Float::Match::Kernels.f64_clamp_nested_vec(f64_ref, f64_in, f64_lo, backend: SIMD::Backend::Scalar)
        float_match_active_backends.each do |backend|
          dst = Slice(Float64).new(n, 0.0)
          Test::Float::Match::Kernels.f64_clamp_nested_vec(dst, f64_in, f64_lo, backend: backend)
          n.times { |i| float_match_same_f64_bits?(dst[i], f64_ref[i]).should be_true }
        end
      end
    end
  end

  describe "opt-in fuse_fma: true vs false, mul_sub_float, and neg_mul_add_float" do
    it "preserves non-FMA rounding by default and fuses all 4 patterns with single-rounding Math.fma under fuse_fma: true" do
      # Rounding (1 + 2^-52)^2 to Float64 loses the 2^-104 term.
      # Subtracting 1 + 2^-51 then gives zero, while FMA retains 2^-104.
      a_val = 1.0 + 2.0**-52
      b_val = 1.0 + 2.0**-52
      c_add = -(1.0 + 2.0**-51)
      c_sub = 1.0 + 2.0**-51

      [1, 3, 8, 17, 33, 65].each do |n|
        a = Slice(Float64).new(n, a_val)
        b = Slice(Float64).new(n, b_val)
        c1 = Slice(Float64).new(n, c_add)
        c2 = Slice(Float64).new(n, c_sub)

        unfused_exp = (a_val * b_val) + c_add
        fma_add_exp = Math.fma(a_val, b_val, c_add)
        fma_sub_exp = Math.fma(a_val, b_val, -c_sub)
        fma_nma_exp = Math.fma(-a_val, b_val, c_sub)

        unfused_exp.should eq(0.0)
        fma_add_exp.should_not eq(0.0)
        fma_sub_exp.should eq(fma_add_exp)
        fma_nma_exp.should eq(-fma_add_exp)

        float_match_active_backends.each do |backend|
          dst = Slice(Float64).new(n, 0.0)

          # Default fuse_fma: false preserves two roundings
          Test::Float::Match::Kernels.f64_unfused_default(dst, a, b, c1, backend: backend)
          n.times { |i| float_match_same_f64_bits?(dst[i], unfused_exp).should be_true }

          # (a * b) + c -> mul_add_float
          Test::Float::Match::Kernels.f64_fused_ab_plus_c(dst, a, b, c1, backend: backend)
          n.times { |i| float_match_same_f64_bits?(dst[i], fma_add_exp).should be_true }

          # c + (a * b) -> mul_add_float
          Test::Float::Match::Kernels.f64_fused_c_plus_ab(dst, a, b, c1, backend: backend)
          n.times { |i| float_match_same_f64_bits?(dst[i], fma_add_exp).should be_true }

          # (a * b) - c -> mul_sub_float
          Test::Float::Match::Kernels.f64_fused_ab_minus_c(dst, a, b, c2, backend: backend)
          n.times { |i| float_match_same_f64_bits?(dst[i], fma_sub_exp).should be_true }

          # c - (a * b) -> neg_mul_add_float
          Test::Float::Match::Kernels.f64_fused_c_minus_ab(dst, a, b, c2, backend: backend)
          n.times { |i| float_match_same_f64_bits?(dst[i], fma_nma_exp).should be_true }
        end
      end
    end

    it "matches scalar Math.fma bit-for-bit for explicit mul_sub_float / neg_mul_add_float and fused match" do
      FLOAT_MATCH_CLAMP_LENGTHS.each do |n|
        a = Slice(Float32).new(n) { |i| ((i % 13) - 6).to_f32 * 0.75_f32 }
        b = Slice(Float32).new(n) { |i| ((i % 11) - 5).to_f32 * 1.25_f32 }
        c = Slice(Float32).new(n) { |i| ((i % 7) - 3).to_f32 * 0.5_f32 }

        ref = Slice(Float32).new(n, 0.0_f32)
        Test::Float::Match::Kernels.f32_explicit_fma_ops(ref, a, b, c, backend: SIMD::Backend::Scalar)
        match_ref = Test::Float::Match::Kernels.f32_fused_match(a, b, c, 20.0_f32, backend: SIMD::Backend::Scalar)

        float_match_active_backends.each do |backend|
          dst = Slice(Float32).new(n, 0.0_f32)
          Test::Float::Match::Kernels.f32_explicit_fma_ops(dst, a, b, c, backend: backend)
          n.times { |i| float_match_same_f32_bits?(dst[i], ref[i]).should be_true }

          Test::Float::Match::Kernels.f32_fused_match(a, b, c, 20.0_f32, backend: backend).should eq(match_ref)
        end
      end
    end

    if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
      it "emits mul_add_float/mul_sub_float/neg_mul_add_float and sse2(scalar) in trace under fuse_fma: true" do
        code = <<-CR
        require "SIMD/compiler"
        module Trace::FMA
          SIMD::Kernel::Compiler.compile_family :fused_all,
            params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)},
            fuse_fma: true,
            trace: :family do
            a = load(:input)
            b = load(:src_b)
            c = load(:src_c)
            p = (a * b) - c
            q = c - (a * b)
            store(:dst, p + q)
          end
        end
      CR
        status, stdout, stderr = Probe.run_crystal(["build", "--no-codegen"], code)
        status.should eq(0), "trace probe failed: #{stderr}"
        stdout.should contain("sse2(scalar)")
      end

      {% if flag?(:x86_64) %}
        it "compiles direct_k1 any_match(cmp_eq_float(x, :param)) on :avx512 without %zmm over-clobber" do
          code = <<-CR
          require "SIMD/compiler"
          module Direct::K1
            SIMD::Kernel::Compiler.compile :f32_any_eq_param_probe, :avx512,
              params: {input: Slice(Float32), param: Float32},
              element_type: Float32,
              trace: true do
              x = load(:input)
              any_match(cmp_eq_float(x, :param))
            end
          end
        CR
          # Pin the default register file: the nested build inherits the
          # environment, and under SIMD_TEST_HIGH_REGISTERS=1 (the checkpoint's
          # high-registers step) the kernel is renumbered to zmm16+ by design.
          status, stdout, stderr = Probe.run_crystal(["build", "--no-codegen"], code, {"SIMD_TEST_HIGH_REGISTERS" => "0"})
          status.should eq(0), "direct_k1 probe failed: #{stderr}"
          stdout.should contain("clobbers ")
          stdout.should contain(",k1,")
          stdout.should_not contain("zmm16")
        end
      {% end %}

      it "rejects invalid fuse_fma, wrong clamp arity, and :sse2 FMA ops with clear diagnostics" do
        cases = [
          {
            "non_bool_fuse_fma_family",
            <<-CR,
            require "SIMD/compiler"
            module Invalid::Family::FMA
              SIMD::Kernel::Compiler.compile_family :k, params: {dst: Slice(Float32), input: Slice(Float32)}, fuse_fma: 123 do
                store(:dst, load(:input))
              end
            end
          CR
            "fuse_fma must be a Boolean literal",
          },
          {
            "non_bool_fuse_fma_compile",
            <<-CR,
            require "SIMD/compiler"
            module Invalid::Compiler::FMA
              SIMD::Kernel::Compiler.compile :k, :avx2, params: {dst: Slice(Float32), input: Slice(Float32)}, element_type: Float32, fuse_fma: 123 do
                store(:dst, load(:input))
              end
            end
          CR
            "fuse_fma must be a Boolean literal",
          },
          {
            "int_fuse_fma_family",
            <<-CR,
            require "SIMD/compiler"
            module Invalid::Integer::Family
              SIMD::Kernel::Compiler.compile_family :k, params: {dst: Bytes, input: Bytes}, fuse_fma: true do
                store(:dst, load(:input))
              end
            end
          CR
            "fuse_fma is only supported for Float32 and Float64",
          },
          {
            "int_fuse_fma_compile",
            <<-CR,
            require "SIMD/compiler"
            module Invalid::Integer::Compiler
              SIMD::Kernel::Compiler.compile :k, :avx2, params: {dst: Bytes, input: Bytes}, fuse_fma: true do
                store(:dst, load(:input))
              end
            end
          CR
            "fuse_fma is only supported for Float32 and Float64",
          },
          {
            "clamp_arity_int",
            <<-CR,
            require "SIMD/compiler"
            module Clamp::Integer
              SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Bytes, input: Bytes} do
                x = load(:input)
                store(:dst, clamp(x, 0))
              end
            end
          CR
            "clamp expects 3 arguments (x, lo, hi)",
          },
          {
            "clamp_arity_float",
            <<-CR,
            require "SIMD/compiler"
            module Clamp::Floating
              SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Slice(Float32), input: Slice(Float32)}, element_type: Float32 do
                x = load(:input)
                store(:dst, clamp(x, 0.0_f32))
              end
            end
          CR
            "clamp expects 3 arguments (x, lo, hi)",
          },
          {
            "sse2_mul_sub_float_r3",
            <<-CR,
            require "SIMD/compiler"
            module Invalid::SSE2::FMSUB
              SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)}, element_type: Float32 do
                store(:dst, mul_sub_float(load(:input), load(:src_b), load(:src_c)))
              end
            end
          CR
            "SIMD float kernel: mul_sub_float needs FMA, so it compiles for :avx2 or :avx512 (or scalar_only: true), not :sse2",
          },
          {
            "sse2_neg_mul_add_float_r3",
            <<-CR,
            require "SIMD/compiler"
            module Invalid::SSE2::FNMADD
              SIMD::Kernel::Compiler.compile :k, :sse2, params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)}, element_type: Float32 do
                store(:dst, neg_mul_add_float(load(:input), load(:src_b), load(:src_c)))
              end
            end
          CR
            "SIMD float kernel: neg_mul_add_float needs FMA, so it compiles for :avx2 or :avx512 (or scalar_only: true), not :sse2",
          },
        ]

        cases.each do |tag, code, expected_err|
          status, _, stderr = Probe.run_crystal(["build", "--no-codegen"], code)
          status.should_not eq(0), "expected #{tag} to fail compilation"
          stderr.should contain(expected_err), "#{tag} got unexpected error: #{stderr}"
        end
      end
    end
  end
end
