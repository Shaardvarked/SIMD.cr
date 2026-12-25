require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"
require "./support/canary-buffers"
require "./support/guard-page"

# With `masked_tail: 1`, AVX-512 float kernels process any remainder after
# the last 128-byte block in one masked block. The default tail policy
# depends on the output and conversions. Both variants must match the
# scalar projection bit for bit, treating any two NaNs as equal.
# Cover stores, converting stores and loads, sums, dots and counts with
# Float32 and Float64, including register and memory accumulators. Test
# lengths 0-200, 255-257, 1,023 and 4,097 at input offsets 0, 1 and 3
# (0 and 2 for stores), with -0.0, NaN, infinities and denormals in the
# data. A store must leave the elements past the end of dst untouched.
module Test::Float::Tail::Kernels
  macro g(name, params, element_type = Float32, &block)
    SIMD::Kernel::Compiler.compile :{{name.id}}_x512, :avx512, masked_tail: 1, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
    SIMD::Kernel::Compiler.compile :{{name.id}}_dflt, :avx512, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
    SIMD::Kernel::Compiler.compile :{{name.id}}_ref, :sse2, scalar_only: true, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
  end

  {% if flag?(:x86_64) %}
    g :arith, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), k: Float32} do
      a = load(:input)
      b = load(:src_b)
      s = add_float(a, b)
      d = div_float(s, :k)
      q = sqrt_float(d)
      m = min_float(q, a)
      n = neg_float(m)
      store(:dst, n)
    end

    g :masks64, {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), lo: Float64}, Float64 do
      a = load(:input)
      b = load(:src_b)
      lt = cmp_lt_float(a, b)
      ne = cmp_ne_float(a, :lo)
      m = mask_and(lt, ne)
      n = mask_not(m)
      c = choose(n, a, b)
      e = choose(n, c, a)
      store(:dst, e)
    end

    g :count32, {input: Slice(Float32), lo: Float32, hi: Float32} do
      x = load(:input)
      a = cmp_ge_float(x, :lo)
      b = cmp_lt_float(x, :hi)
      m = mask_or(a, b)
      count_match(m)
    end

    g :count64, {input: Slice(Float64), src_b: Slice(Float64)}, Float64 do
      x = load(:input)
      y = load(:src_b)
      m = cmp_le_float(x, y)
      count_match(m)
    end

    g :sum32, {input: Slice(Float32)} do
      x = load(:input)
      sum_float(x)
    end

    g :sum_abs64, {input: Slice(Float64)}, Float64 do
      x = load(:input)
      a = abs_float(x)
      sum_float(a)
    end

    g :dot32, {input: Slice(Float32), src_b: Slice(Float32)} do
      x = load(:input)
      y = load(:src_b)
      dot_float(x, y)
    end

    g :dot64, {input: Slice(Float64), src_b: Slice(Float64)}, Float64 do
      x = load(:input)
      y = load(:src_b)
      dot_float(x, y)
    end

    g :pixel, {dst: Bytes, input: Bytes, gain: Float32, bias: Float32} do
      x = load(:input)
      y = mul_float(x, :gain)
      z = add_float(y, :bias)
      store_sat(:dst, z)
    end

    g :sat16, {dst: Slice(Int16), input: Slice(Float32)} do
      x = load(:input)
      store_sat(:dst, x)
    end

    g :round32, {dst: Slice(Int32), input: Slice(Float32)} do
      x = load(:input)
      store_round(:dst, x)
    end

    g :trunc64, {dst: Slice(Int32), input: Slice(Float64)}, Float64 do
      x = load(:input)
      store_trunc(:dst, x)
    end

    g :to_f32, {dst: Slice(Float32), input: Slice(Float64)}, Float64 do
      x = load(:input)
      store_round(:dst, x)
    end

    g :mixed, {dst: Slice(Float32), input: Slice(Int16), src_b: Slice(UInt16), src_c: Bytes, src_d: Slice(Int32)} do
      a = load(:input)
      b = load(:src_b)
      c = load(:src_c)
      d = load(:src_d)
      s = add_float(a, b)
      t = mul_float(s, c)
      u = sub_float(t, d)
      store(:dst, u)
    end

    g :widen64, {input: Slice(Float32), src_b: Slice(Int32)}, Float64 do
      a = load(:input)
      b = load(:src_b)
      s = mul_float(a, b)
      sum_float(s)
    end

    # Thirty-one values live at once: the partial sums do not fit next to
    # them in registers and live in memory (trace: accumulators=memory).
    g :pressure, {input: Slice(Float32), src_b: Slice(Float32)} do
      x = load(:input)
      y = load(:src_b)
      v1 = sub_float(x, y)
      v2 = add_float(v1, y)
      v3 = sub_float(v2, x)
      v4 = add_float(v3, y)
      v5 = sub_float(v4, y)
      v6 = add_float(v5, x)
      v7 = sub_float(v6, y)
      v8 = add_float(v7, y)
      v9 = sub_float(v8, x)
      v10 = add_float(v9, y)
      v11 = sub_float(v10, y)
      v12 = add_float(v11, x)
      v13 = sub_float(v12, y)
      v14 = add_float(v13, y)
      v15 = sub_float(v14, x)
      v16 = add_float(v15, y)
      v17 = sub_float(v16, y)
      v18 = add_float(v17, x)
      v19 = sub_float(v18, y)
      v20 = add_float(v19, y)
      v21 = sub_float(v20, x)
      v22 = add_float(v21, y)
      v23 = sub_float(v22, y)
      v24 = add_float(v23, x)
      v25 = sub_float(v24, y)
      v26 = add_float(v25, y)
      v27 = sub_float(v26, x)
      v28 = add_float(v27, y)
      v29 = sub_float(v28, y)
      v30 = add_float(v29, x)
      v31 = sub_float(v30, y)
      w1 = add_float(v31, v1)
      w2 = add_float(w1, v2)
      w3 = add_float(w2, v3)
      w4 = add_float(w3, v4)
      w5 = add_float(w4, v5)
      w6 = add_float(w5, v6)
      w7 = add_float(w6, v7)
      w8 = add_float(w7, v8)
      w9 = add_float(w8, v9)
      w10 = add_float(w9, v10)
      w11 = add_float(w10, v11)
      w12 = add_float(w11, v12)
      w13 = add_float(w12, v13)
      w14 = add_float(w13, v14)
      w15 = add_float(w14, v15)
      w16 = add_float(w15, v16)
      w17 = add_float(w16, v17)
      w18 = add_float(w17, v18)
      w19 = add_float(w18, v19)
      w20 = add_float(w19, v20)
      w21 = add_float(w20, v21)
      w22 = add_float(w21, v22)
      w23 = add_float(w22, v23)
      w24 = add_float(w23, v24)
      w25 = add_float(w24, v25)
      w26 = add_float(w25, v26)
      w27 = add_float(w26, v27)
      w28 = add_float(w27, v28)
      w29 = add_float(w28, v29)
      w30 = add_float(w29, v30)
      w31 = add_float(w30, v31)
      sum_float(w31)
    end
  {% end %}
  SIMD::Kernel::Compiler.compile_family :fam_sum32, params: {input: Slice(Float32)}, element_type: Float32, private_kernels: false do
    x = load(:input)
    sum_float(x)
  end
  SIMD::Kernel::Compiler.compile_family :fam_dot64, params: {input: Slice(Float64), src_b: Slice(Float64)}, element_type: Float64, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    dot_float(x, y)
  end
  SIMD::Kernel::Compiler.compile_family :fam_count32, params: {input: Slice(Float32), lo: Float32, hi: Float32}, element_type: Float32, private_kernels: false do
    x = load(:input)
    a = cmp_ge_float(x, :lo)
    b = cmp_lt_float(x, :hi)
    m = mask_and(a, b)
    count_match(m)
  end
  SIMD::Kernel::Compiler.compile_family :fam_axpy32, params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), k: Float32}, element_type: Float32, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    p = mul_float(x, :k)
    s = add_float(p, y)
    store(:dst, s)
  end
  SIMD::Kernel::Compiler.compile_family :fam_pixel, params: {dst: Bytes, input: Bytes, gain: Float32, bias: Float32}, element_type: Float32 do
    x = load(:input)
    y = mul_float(x, :gain)
    z = add_float(y, :bias)
    store_sat(:dst, z)
  end
end

module Test::Float::Tail
  PAD     = 70
  LENGTHS = (0..200).to_a + [255, 256, 257, 1023, 4097]
  SPECIAL = [-0.0, 0.0, Float64::NAN, Float64::INFINITY, -Float64::INFINITY, 1.0e-310, -1.5, 2.5, 3.0e9, -3.0e9, 65535.5, 300.0, -40000.0]

  def self.value(rng : Random, i : Int32) : Float64
    case rng.rand(6)
    when 0 then SPECIAL[rng.rand(SPECIAL.size)]
    when 1 then -0.0
    else        (rng.rand - 0.5) * 600.0
    end
  end

  def self.fill(t : T.class, n : Int32, off : Int32, rng : Random) forall T
    buf = Slice(T).new(off + n + PAD) { T.new!(999) }
    {% if T == Float32 || T == Float64 %}
      # NaN padding can expose extra lanes included in a finite sum.
      buf = Slice(T).new(off + n + PAD, T::NAN)
      n.times { |i| buf[off + i] = T.new!(value(rng, i)) }
    {% else %}
      n.times { |i| buf[off + i] = T.new!(rng.rand(T::MAX.to_i64 + 1) * (rng.rand(2) == 0 ? 1 : -1)) }
    {% end %}
    buf[off, n]
  end

  # Two pages of data followed by an inaccessible page; returns a pointer
  # to the first byte of the inaccessible page.
  def self.guarded : UInt8*
    Test::Support.guarded_end
  end
end

private macro reduction(name, args, slices)
  it "{{name.id}} matches the scalar projection" do
    next unless SIMD::CPU.avx512?
    rng = Random.new(56)
    Test::Float::Tail::LENGTHS.each do |n|
      {0, 1, 3}.each do |off|
        {% for s, i in slices %}
          s{{i}} = Test::Float::Tail.fill({{s}}, n, off, rng)
        {% end %}
        want = Test::Float::Tail::Kernels.{{name.id}}_ref({{args.splat}})
        Test::Support.poison_zmm
        got = Test::Float::Tail::Kernels.{{name.id}}_x512({{args.splat}})
        Test::Support.same_bits?(got, want).should be_true, "#{ {{name.stringify}} } n=#{n} off=#{off}: #{got} vs #{want}"
        got = Test::Float::Tail::Kernels.{{name.id}}_dflt({{args.splat}})
        Test::Support.same_bits?(got, want).should be_true, "#{ {{name.stringify}} } default n=#{n} off=#{off}: #{got} vs #{want}"
      end
    end
  end
end

private macro storing(name, dst_type, args, slices)
  it "{{name.id}} matches the scalar projection and writes nothing past dst" do
    next unless SIMD::CPU.avx512?
    rng = Random.new(56)
    Test::Float::Tail::LENGTHS.each do |n|
      {0, 2}.each do |off|
        {% for s, i in slices %}
          s{{i}} = Test::Float::Tail.fill({{s}}, n, off, rng)
        {% end %}
        want = Test::Support.dest_canary({{dst_type}}, n, Test::Float::Tail::PAD)
        Test::Float::Tail::Kernels.{{name.id}}_ref(want[0, n], {{args.splat}})
        {% for kind in ["x512", "dflt"] %}
          got = Test::Support.dest_canary({{dst_type}}, n, Test::Float::Tail::PAD)
          Test::Support.poison_zmm
          Test::Float::Tail::Kernels.{{name.id}}_{{kind.id}}(got[0, n], {{args.splat}})
          (0...got.size).each do |i|
            Test::Support.same_bits?(got[i], want[i]).should be_true, "#{ {{name.stringify}} } {{kind.id}} n=#{n} off=#{off} i=#{i}: #{got[i]} vs #{want[i]}"
          end
        {% end %}
      end
    end
  end
end

{% if flag?(:x86_64) %}
  describe "AVX-512 float masked tails" do
    reduction :count32, [s0, 25.0_f32, 200.0_f32], [Float32]
    reduction :count64, [s0, s1], [Float64, Float64]
    reduction :sum32, [s0], [Float32]
    reduction :sum_abs64, [s0], [Float64]
    reduction :dot32, [s0, s1], [Float32, Float32]
    reduction :dot64, [s0, s1], [Float64, Float64]
    reduction :widen64, [s0, s1], [Float32, Int32]
    reduction :pressure, [s0, s1], [Float32, Float32]
    storing :arith, Float32, [s0, s1, 3.0_f32], [Float32, Float32]
    storing :masks64, Float64, [s0, s1, 2.5], [Float64, Float64]
    storing :pixel, UInt8, [s0, 1.5_f32, -20.0_f32], [UInt8]
    storing :sat16, Int16, [s0], [Float32]
    storing :round32, Int32, [s0], [Float32]
    storing :trunc64, Int32, [s0], [Float64]
    storing :to_f32, Float32, [s0], [Float64]
    storing :mixed, Float32, [s0, s1, s2, s3], [Int16, UInt16, UInt8, Int32]
  end
{% end %}

describe "float families with AVX-512 masked tails" do
  it "Auto matches Scalar at every short length, treating any two NaNs as equal" do
    rng = Random.new(5656)
    Test::Float::Tail::LENGTHS.each do |n|
      a = Test::Float::Tail.fill(Float32, n, 1, rng)
      b = Test::Float::Tail.fill(Float32, n, 1, rng)
      c = Test::Float::Tail.fill(Float64, n, 1, rng)
      d = Test::Float::Tail.fill(Float64, n, 1, rng)
      u = Test::Float::Tail.fill(UInt8, n, 1, rng)
      Test::Support.same_bits?(Test::Float::Tail::Kernels.fam_sum32(a), Test::Float::Tail::Kernels.fam_sum32(a, backend: SIMD::Backend::Scalar)).should be_true
      Test::Support.same_bits?(Test::Float::Tail::Kernels.fam_dot64(c, d), Test::Float::Tail::Kernels.fam_dot64(c, d, backend: SIMD::Backend::Scalar)).should be_true
      Test::Float::Tail::Kernels.fam_count32(a, -50.0_f32, 50.0_f32).should eq(Test::Float::Tail::Kernels.fam_count32(a, -50.0_f32, 50.0_f32, backend: SIMD::Backend::Scalar))
      want = Slice(Float32).new(n + 8, 7.0_f32)
      got = Slice(Float32).new(n + 8, 7.0_f32)
      Test::Float::Tail::Kernels.fam_axpy32(want[0, n], a, b, 1.5_f32, backend: SIMD::Backend::Scalar)
      Test::Float::Tail::Kernels.fam_axpy32(got[0, n], a, b, 1.5_f32)
      (0...got.size).each { |i| Test::Support.same_bits?(got[i], want[i]).should be_true }
      pw = Bytes.new(n + 70, 9_u8)
      pg = Bytes.new(n + 70, 9_u8)
      Test::Float::Tail::Kernels.fam_pixel(pw[0, n], u, 1.5_f32, -20.0_f32, backend: SIMD::Backend::Scalar)
      Test::Float::Tail::Kernels.fam_pixel(pg[0, n], u, 1.5_f32, -20.0_f32)
      pg.should eq(pw)
    end
  end

  {% if flag?(:x86_64) %}
    it "has AVX-512 kernels for float sums, dots and stores but not counts" do
      Test::Float::Tail::Kernels.responds_to?(:fam_sum32_avx512).should be_true
      Test::Float::Tail::Kernels.responds_to?(:fam_dot64_avx512).should be_true
      Test::Float::Tail::Kernels.responds_to?(:fam_axpy32_avx512).should be_true
      Test::Float::Tail::Kernels.responds_to?(:fam_count32_avx512).should be_false
    end

    it "never faults on masked lanes beyond an inaccessible page" do
      next unless SIMD::CPU.avx512?
      end_in = Test::Float::Tail.guarded
      end_out = Test::Float::Tail.guarded
      rng = Random.new(565)
      (1..200).each do |n|
        f = Slice(Float32).new((end_in - 4 * n).as(Float32*), n)
        f.map! { (rng.rand - 0.5).to_f32 * 100 }
        g = Slice(Float64).new((end_in - 8 * n).as(Float64*), n)
        Test::Support.same_bits?(Test::Float::Tail::Kernels.sum32_x512(f), Test::Float::Tail::Kernels.sum32_ref(f)).should be_true
        Test::Support.same_bits?(Test::Float::Tail::Kernels.dot32_x512(f, f), Test::Float::Tail::Kernels.dot32_ref(f, f)).should be_true
        Test::Support.same_bits?(Test::Float::Tail::Kernels.sum_abs64_x512(g), Test::Float::Tail::Kernels.sum_abs64_ref(g)).should be_true
        Test::Float::Tail::Kernels.count32_x512(f, -10.0_f32, 10.0_f32).should eq(Test::Float::Tail::Kernels.count32_ref(f, -10.0_f32, 10.0_f32))
        b = Bytes.new(end_in - n, n)
        o = Bytes.new(end_out - n, n)
        Test::Float::Tail::Kernels.pixel_x512(o, b, 1.5_f32, 3.0_f32)
        w = Bytes.new(n)
        Test::Float::Tail::Kernels.pixel_ref(w, b, 1.5_f32, 3.0_f32)
        o.should eq(w)
        r = Slice(Int32).new((end_out - 4 * n).as(Int32*), n)
        Test::Float::Tail::Kernels.round32_x512(r, f)
        rw = Slice(Int32).new(n)
        Test::Float::Tail::Kernels.round32_ref(rw, f)
        r.should eq(rw)
        t = Slice(Float32).new((end_out - 4 * n).as(Float32*), n)
        Test::Float::Tail::Kernels.to_f32_x512(t, g)
        tw = Slice(Float32).new(n)
        Test::Float::Tail::Kernels.to_f32_ref(tw, g)
        (0...n).each { |i| Test::Support.same_bits?(t[i], tw[i]).should be_true }
      end
    end
  {% end %}
end
