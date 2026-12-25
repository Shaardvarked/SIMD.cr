require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"
require "./support/canary-buffers"

# mul_add_float(a, b, c) is a*b + c with one rounding (FMA3). Every
# operand case of the lowering (the addend dies and is overwritten, the first
# or second factor dies, nothing dies and a is copied, a parameter in each
# position, the same value as both factors, chains, a sum terminal, a dot
# over fused values), Float32 and Float64, on :avx2 and on :avx512 with a
# masked tail for every nonempty remainder, must match the scalar projection
# (Math.fma) bit for bit, treating any two NaNs as equal. Test lengths
# 0-200, 255-257, 1,023 and 4,097 with -0.0, NaN, infinities and
# denormals in the data and NaN past the end. A store must leave the
# elements past the end of dst untouched.
module Test::FMA::Kernels
  macro g(name, params, element_type = Float32, &block)
    SIMD::Kernel::Compiler.compile :{{name.id}}_x2, :avx2, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
    SIMD::Kernel::Compiler.compile :{{name.id}}_x512, :avx512, masked_tail: 1, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
    SIMD::Kernel::Compiler.compile :{{name.id}}_ref, :sse2, scalar_only: true, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
  end

  {% if flag?(:x86_64) %}
    # c (the loaded addend) dies: vfmadd231 into it.
    g :axpy32, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), a: Float32} do
      x = load(:input)
      y = load(:src_b)
      r = mul_add_float(:a, x, y)
      store(:dst, r)
    end

    g :axpy64, {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), a: Float64}, Float64 do
      x = load(:input)
      y = load(:src_b)
      r = mul_add_float(x, :a, y)
      store(:dst, r)
    end

    # The first factor as written dies; the factors are ordered by value, so
    # it is lowered as the second factor dying.
    g :swapped_dies, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)} do
      x = load(:input)
      y = load(:src_b)
      t = sub_float(x, y)
      r = mul_add_float(t, x, y)
      s = add_float(r, x)
      u = add_float(s, y)
      store(:dst, u)
    end

    # The first factor (after ordering) dies while the second and the addend
    # live on: vfmadd213 into the first factor.
    g :a_dies, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)} do
      x = load(:input)
      y = load(:src_b)
      t = sub_float(x, y)
      r = mul_add_float(x, t, y)
      s = add_float(r, t)
      u = add_float(s, y)
      store(:dst, u)
    end

    # As above, then nothing dies at the next fused node, which copies into a
    # free register: the live second factor's register must not be free.
    g :a_dies_reuse, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)} do
      x = load(:input)
      y = load(:src_b)
      t = sub_float(x, y)
      r = mul_add_float(x, t, y)
      q = mul_add_float(t, y, r)
      s = add_float(r, q)
      u = add_float(s, t)
      w = add_float(u, y)
      store(:dst, w)
    end

    # b dies, a and c live on.
    g :b_dies, {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64)}, Float64 do
      x = load(:input)
      y = load(:src_b)
      t = sub_float(x, y)
      r = mul_add_float(x, t, y)
      s = add_float(r, x)
      u = mul_float(s, y)
      store(:dst, u)
    end

    # Nothing dies: a is copied.
    g :copy32, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)} do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      r = mul_add_float(x, y, z)
      s = add_float(r, x)
      u = sub_float(s, y)
      v = max_float(u, z)
      store(:dst, v)
    end

    # Parameters in every position, and the addend a parameter (it never dies).
    g :params64, {dst: Slice(Float64), input: Slice(Float64), k: Float64, m: Float64}, Float64 do
      x = load(:input)
      p = mul_add_float(:k, :m, x)
      q = mul_add_float(p, :k, :m)
      r = mul_add_float(:m, q, :k)
      store(:dst, r)
    end

    # The same value as both factors.
    g :square32, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)} do
      x = load(:input)
      y = load(:src_b)
      r = mul_add_float(x, x, y)
      s = mul_add_float(r, r, x)
      store(:dst, s)
    end

    # Horner, degree 7: the accumulator dies each step, the coefficients are
    # parameters.
    g :horner64, {dst: Slice(Float64), input: Slice(Float64), c0: Float64, c1: Float64, c2: Float64, c3: Float64, c4: Float64, c5: Float64, c6: Float64, c7: Float64}, Float64 do
      x = load(:input)
      p6 = mul_add_float(:c7, x, :c6)
      p5 = mul_add_float(p6, x, :c5)
      p4 = mul_add_float(p5, x, :c4)
      p3 = mul_add_float(p4, x, :c3)
      p2 = mul_add_float(p3, x, :c2)
      p1 = mul_add_float(p2, x, :c1)
      p0 = mul_add_float(p1, x, :c0)
      store(:dst, p0)
    end

    # A sum of fused values (lerp), and fused values feeding a dot.
    g :lerp_sum32, {input: Slice(Float32), src_b: Slice(Float32), src_t: Slice(Float32)} do
      a = load(:input)
      b = load(:src_b)
      t = load(:src_t)
      d = sub_float(b, a)
      r = mul_add_float(d, t, a)
      sum_float(r)
    end

    g :fused_dot64, {input: Slice(Float64), src_b: Slice(Float64), k: Float64}, Float64 do
      x = load(:input)
      y = load(:src_b)
      p = mul_add_float(x, :k, y)
      q = mul_add_float(y, :k, x)
      dot_float(p, q)
    end

    # A converting store and a mask over a fused value.
    g :fused_round32, {dst: Slice(Int32), input: Slice(Float32), k: Float32, m: Float32} do
      x = load(:input)
      r = mul_add_float(x, :k, :m)
      store_round(:dst, r)
    end

    g :fused_choose64, {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), k: Float64}, Float64 do
      x = load(:input)
      y = load(:src_b)
      r = mul_add_float(x, y, :k)
      m = cmp_lt_float(r, x)
      c = choose(m, r, y)
      store(:dst, c)
    end

    SIMD::Kernel::Compiler.compile :unfused32, :avx2, params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)}, element_type: Float32 do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      m = mul_float(x, y)
      r = add_float(m, z)
      store(:dst, r)
    end
  {% end %}

  SIMD::Kernel::Compiler.compile_family :fam_axpy32, params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), a: Float32}, element_type: Float32, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    r = mul_add_float(:a, x, y)
    store(:dst, r)
  end

  SIMD::Kernel::Compiler.compile_family :fam_lerp32, params: {input: Slice(Float32), src_b: Slice(Float32), src_t: Slice(Float32)}, element_type: Float32, private_kernels: false do
    a = load(:input)
    b = load(:src_b)
    t = load(:src_t)
    d = sub_float(b, a)
    r = mul_add_float(d, t, a)
    sum_float(r)
  end

  SIMD::Kernel::Compiler.compile_family :fam_horner64, params: {dst: Slice(Float64), input: Slice(Float64), c0: Float64, c1: Float64, c2: Float64}, element_type: Float64, private_kernels: false do
    x = load(:input)
    p1 = mul_add_float(:c2, x, :c1)
    p0 = mul_add_float(p1, x, :c0)
    store(:dst, p0)
  end
end

module Test::FMA
  PAD     = 70
  LENGTHS = (0..200).to_a + [255, 256, 257, 1023, 4097]
  SPECIAL = [-0.0, 0.0, Float64::NAN, Float64::INFINITY, -Float64::INFINITY, 1.0e-310, 1.0e-40, -1.5, 2.5, 3.0e9, -3.0e9, 1.0 + 2.0**-23, 1.0 - 2.0**-24, 1.0 + 2.0**-52]

  def self.value(rng : Random) : Float64
    case rng.rand(6)
    when 0 then SPECIAL[rng.rand(SPECIAL.size)]
    when 1 then -0.0
    else        (rng.rand - 0.5) * 600.0
    end
  end

  def self.fill(t : T.class, n : Int32, off : Int32, rng : Random) forall T
    # NaN padding can expose extra lanes included in a finite sum.
    buf = Slice(T).new(off + n + PAD, T::NAN)
    n.times { |i| buf[off + i] = T.new!(value(rng)) }
    buf[off, n]
  end
end

private macro reduction(name, args, slices)
  it "{{name.id}} matches the scalar projection" do
    next unless SIMD::CPU.fma?
    rng = Random.new(57)
    Test::FMA::LENGTHS.each do |n|
      {0, 1, 3}.each do |off|
        {% for s, i in slices %}
          s{{i}} = Test::FMA.fill({{s}}, n, off, rng)
        {% end %}
        want = Test::FMA::Kernels.{{name.id}}_ref({{args.splat}})
        got = Test::FMA::Kernels.{{name.id}}_x2({{args.splat}})
        Test::Support.same_bits?(got, want).should be_true, "#{ {{name.stringify}} } avx2 n=#{n} off=#{off}: #{got} vs #{want}"
        if SIMD::CPU.avx512?
          Test::Support.poison_zmm
          got = Test::FMA::Kernels.{{name.id}}_x512({{args.splat}})
          Test::Support.same_bits?(got, want).should be_true, "#{ {{name.stringify}} } avx512 n=#{n} off=#{off}: #{got} vs #{want}"
        end
      end
    end
  end
end

private macro storing(name, dst_type, args, slices)
  it "{{name.id}} matches the scalar projection and writes nothing past dst" do
    next unless SIMD::CPU.fma?
    rng = Random.new(57)
    Test::FMA::LENGTHS.each do |n|
      {0, 2}.each do |off|
        {% for s, i in slices %}
          s{{i}} = Test::FMA.fill({{s}}, n, off, rng)
        {% end %}
        want = Test::Support.dest_canary({{dst_type}}, n, Test::FMA::PAD)
        Test::FMA::Kernels.{{name.id}}_ref(want[0, n], {{args.splat}})
        {% for kind in ["x2", "x512"] %}
          if {{kind}} == "x2" || SIMD::CPU.avx512?
            got = Test::Support.dest_canary({{dst_type}}, n, Test::FMA::PAD)
            Test::Support.poison_zmm if {{kind}} == "x512"
            Test::FMA::Kernels.{{name.id}}_{{kind.id}}(got[0, n], {{args.splat}})
            (0...got.size).each do |i|
              Test::Support.same_bits?(got[i], want[i]).should be_true, "#{ {{name.stringify}} } {{kind.id}} n=#{n} off=#{off} i=#{i}: #{got[i]} vs #{want[i]}"
            end
          end
        {% end %}
      end
    end
  end
end

{% if flag?(:x86_64) %}
  describe "fused multiply-add kernels" do
    storing :axpy32, Float32, [s0, s1, 1.5_f32], [Float32, Float32]
    storing :axpy64, Float64, [s0, s1, -0.75], [Float64, Float64]
    storing :a_dies, Float32, [s0, s1], [Float32, Float32]
    storing :swapped_dies, Float32, [s0, s1], [Float32, Float32]
    storing :a_dies_reuse, Float32, [s0, s1], [Float32, Float32]
    storing :b_dies, Float64, [s0, s1], [Float64, Float64]
    storing :copy32, Float32, [s0, s1, s2], [Float32, Float32, Float32]
    storing :params64, Float64, [s0, 1.0 + 2.0**-30, -3.25], [Float64]
    storing :square32, Float32, [s0, s1], [Float32, Float32]
    storing :horner64, Float64, [s0, 1.0, 1.0, 0.5, 1.0/6, 1.0/24, 1.0/120, 1.0/720, 1.0/5040], [Float64]
    storing :fused_round32, Int32, [s0, 3.0_f32, 0.5_f32], [Float32]
    storing :fused_choose64, Float64, [s0, s1, -1.0], [Float64, Float64]
    reduction :lerp_sum32, [s0, s1, s2], [Float32, Float32, Float32]
    reduction :fused_dot64, [s0, s1, 1.0 - 2.0**-30], [Float64, Float64]

    it "rounds once: a*b + c differs from the separate multiply and add" do
      next unless SIMD::CPU.fma?
      # (1 + 2^-23)(1 - 2^-23) = 1 - 2^-46, which rounds to 1.0 as a Float32
      # product; fused with -1 it keeps -2^-46.
      a = Slice(Float32).new(9, (1.0 + 2.0**-23).to_f32)
      b = Slice(Float32).new(9, (1.0 - 2.0**-23).to_f32)
      c = Slice(Float32).new(9, -1.0_f32)
      fused = Slice(Float32).new(9)
      plain = Slice(Float32).new(9)
      Test::FMA::Kernels.axpy32_x2(fused, b, c, (1.0 + 2.0**-23).to_f32)
      Test::FMA::Kernels.unfused32(plain, a, b, c)
      fused.each { |v| v.should eq(-(2.0_f32**-46)) }
      plain.each { |v| v.should eq(0.0_f32) }
      want = Slice(Float32).new(9)
      Test::FMA::Kernels.axpy32_ref(want, b, c, (1.0 + 2.0**-23).to_f32)
      want.should eq(fused)
    end
  end
{% end %}

describe "FMA families" do
  it "Auto matches Scalar bit for bit, treating any two NaNs as equal" do
    rng = Random.new(5757)
    Test::FMA::LENGTHS.each do |n|
      a = Test::FMA.fill(Float32, n, 1, rng)
      b = Test::FMA.fill(Float32, n, 1, rng)
      t = Test::FMA.fill(Float32, n, 1, rng)
      d = Test::FMA.fill(Float64, n, 1, rng)
      Test::Support.same_bits?(Test::FMA::Kernels.fam_lerp32(a, b, t), Test::FMA::Kernels.fam_lerp32(a, b, t, backend: SIMD::Backend::Scalar)).should be_true
      want = Slice(Float32).new(n + 8, 7.0_f32)
      got = Slice(Float32).new(n + 8, 7.0_f32)
      Test::FMA::Kernels.fam_axpy32(want[0, n], a, b, 1.5_f32, backend: SIMD::Backend::Scalar)
      Test::FMA::Kernels.fam_axpy32(got[0, n], a, b, 1.5_f32)
      (0...got.size).each { |i| Test::Support.same_bits?(got[i], want[i]).should be_true }
      want64 = Slice(Float64).new(n + 8, 7.0)
      got64 = Slice(Float64).new(n + 8, 7.0)
      Test::FMA::Kernels.fam_horner64(want64[0, n], d, 1.0, -0.5, 0.25, backend: SIMD::Backend::Scalar)
      Test::FMA::Kernels.fam_horner64(got64[0, n], d, 1.0, -0.5, 0.25)
      (0...got64.size).each { |i| Test::Support.same_bits?(got64[i], want64[i]).should be_true }
      backends = [] of SIMD::Backend
      backends << SIMD::Backend::SSE2 if SIMD::CPU::FEATURES.sse2?
      backends << SIMD::Backend::AVX2 if SIMD::CPU::FEATURES.avx2?
      backends.each do |backend|
        Test::Support.same_bits?(Test::FMA::Kernels.fam_lerp32(a, b, t, backend: backend), Test::FMA::Kernels.fam_lerp32(a, b, t, backend: SIMD::Backend::Scalar)).should be_true
      end
    end
  end

  {% if flag?(:x86_64) %}
    it "has AVX2 and AVX-512 FMA kernels and a scalar SSE2 entry" do
      Test::FMA::Kernels.responds_to?(:fam_axpy32_avx2).should be_true
      Test::FMA::Kernels.responds_to?(:fam_lerp32_avx512).should be_true
      Test::FMA::Kernels.responds_to?(:fam_horner64_sse2).should be_true
    end
  {% end %}

  it "reports FMA only with AVX2" do
    SIMD::CPU.fma?.should eq(SIMD::CPU::FEATURES.fma? && SIMD::CPU::FEATURES.avx2?)
    {% if flag?(:linux) %}
      flags = File.read("/proc/cpuinfo").lines.find(&.starts_with?("flags")).try(&.split) || [] of String
      if ENV["SIMD_DISABLE_FEATURES"]?.nil?
        SIMD::CPU::FEATURES.fma?.should eq(flags.includes?("fma"))
      end
    {% end %}
  end
end
