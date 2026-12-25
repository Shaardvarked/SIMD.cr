require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"
require "./support/canary-buffers"

# AVX-512 float kernels use EVEX, 32 zmm registers and k1 for comparisons.
# On x86-64, `avx512_graph` builds a family and a direct AVX-512 kernel
# (`_x512`). The high-pressure graph has just the direct kernel and its
# scalar projection. Direct calls with poisoned zmm0-31 and k1-7
# must match Scalar bit for bit, treating any two NaNs as equal. Separate
# float graph, operation and conversion specs provide independent oracles.
# Auto selects AVX-512 only for eligible graphs and lengths on supported
# CPUs. Ordinary float stores have an L1 size limit. Saturating stores
# bypass that limit.
module SIMD::X86::Family::Generated
  macro avx512_graph(name, params, element_type, &block)
    SIMD::Kernel::Compiler.compile_family {{name}}, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
    {% if flag?(:x86_64) %}
      SIMD::Kernel::Compiler.compile {{(":" + name.id.stringify + "_x512").id}}, :avx512, params: {{params}}, element_type: {{element_type}} do
        {{block.body}}
      end
    {% end %}
  end

  {% for t in %w(Float32 Float64) %}
    {% s = t == "Float32" ? "f32" : "f64" %}
    # Every arithmetic operation and a scalar parameter, operands crossed.
    avx512_graph :avx512_arith_{{s.id}}, {dst: Slice({{t.id}}), input: Slice({{t.id}}), src_b: Slice({{t.id}}), k: {{t.id}}}, {{t.id}} do
      a = load(:input)
      b = load(:src_b)
      sm = add_float(b, a)
      df = sub_float(a, :k)
      ml = mul_float(sm, df)
      dv = div_float(ml, b)
      mn = min_float(dv, a)
      mx = max_float(:k, mn)
      ab = abs_float(mx)
      ng = neg_float(ab)
      sq = sqrt_float(sm)
      r = add_float(ng, sq)
      store(:dst, r)
    end

    # All six comparisons, mask_and, mask_or, mask_not and choose; m1 is used
    # again after its first choose, so AVX-512 must copy it first.
    avx512_graph :avx512_masks_{{s.id}}, {dst: Slice({{t.id}}), input: Slice({{t.id}}), src_b: Slice({{t.id}}), lo: {{t.id}}}, {{t.id}} do
      a = load(:input)
      b = load(:src_b)
      lt = cmp_lt_float(a, b)
      le = cmp_le_float(a, :lo)
      gt = cmp_gt_float(a, b)
      ge = cmp_ge_float(b, :lo)
      eq = cmp_eq_float(a, b)
      ne = cmp_ne_float(a, :lo)
      m1 = mask_and(lt, ge)
      m2 = mask_or(le, eq)
      m3 = mask_not(gt)
      m4 = mask_and(m3, ne)
      c1 = choose(m1, a, b)
      c2 = choose(m2, c1, :lo)
      c3 = choose(m4, c2, a)
      c4 = choose(m1, c3, c1)
      store(:dst, c4)
    end

    avx512_graph :avx512_count_{{s.id}}, {input: Slice({{t.id}}), src_b: Slice({{t.id}}), lo: {{t.id}}, hi: {{t.id}}}, {{t.id}} do
      x = load(:input)
      y = load(:src_b)
      a = cmp_ge_float(x, :lo)
      b = cmp_lt_float(x, :hi)
      c = cmp_eq_float(x, y)
      m = mask_and(a, b)
      o = mask_or(m, c)
      count_match(o)
    end

    avx512_graph :avx512_dot_{{s.id}}, {input: Slice({{t.id}}), src_b: Slice({{t.id}})}, {{t.id}} do
      x = load(:input)
      y = load(:src_b)
      dot_float(x, y)
    end

    avx512_graph :avx512_relu_{{s.id}}, {input: Slice({{t.id}}), z: {{t.id}}}, {{t.id}} do
      x = load(:input)
      a = abs_float(x)
      m = cmp_gt_float(x, :z)
      r = choose(m, x, a)
      sum_float(r)
    end

    # Eight parameters: AVX2 keeps the accumulators in memory, AVX-512 in
    # registers.
    avx512_graph :avx512_band_{{s.id}}, {input: Slice({{t.id}}), src_b: Slice({{t.id}}), p1: {{t.id}}, p2: {{t.id}}, p3: {{t.id}}, p4: {{t.id}}, p5: {{t.id}}, p6: {{t.id}}, p7: {{t.id}}, p8: {{t.id}}}, {{t.id}} do
      x = load(:input)
      y = load(:src_b)
      a1 = cmp_ge_float(x, :p1)
      a2 = cmp_lt_float(x, :p2)
      a3 = cmp_ge_float(y, :p3)
      a4 = cmp_lt_float(y, :p4)
      a5 = cmp_gt_float(x, :p5)
      a6 = cmp_le_float(y, :p6)
      a7 = cmp_ne_float(x, :p7)
      a8 = cmp_eq_float(y, :p8)
      b1 = mask_and(a1, a2)
      b2 = mask_and(a3, a4)
      b3 = mask_or(a5, a6)
      b4 = mask_and(a7, a8)
      c1 = mask_or(b1, b2)
      c2 = mask_and(b3, b4)
      d = mask_or(c1, c2)
      count_match(d)
    end
  {% end %}

  # Conversions.
  avx512_graph :avx512_pixel, {dst: Bytes, input: Bytes, gain: Float32, bias: Float32}, Float32 do
    x = load(:input)
    y = mul_float(x, :gain)
    z = add_float(y, :bias)
    store_sat(:dst, z)
  end

  avx512_graph :avx512_sat16, {dst: Slice(Int16), input: Slice(Float32), src_b: Slice(Float32)}, Float32 do
    x = load(:input)
    y = load(:src_b)
    p = mul_float(x, y)
    store_sat(:dst, p)
  end

  avx512_graph :avx512_trunc_f32, {dst: Slice(Int32), input: Slice(Float32)}, Float32 do
    x = load(:input)
    store_trunc(:dst, x)
  end

  avx512_graph :avx512_round_f32, {dst: Slice(Int32), input: Slice(Float32), src_b: Slice(Float32)}, Float32 do
    x = load(:input)
    y = load(:src_b)
    s = add_float(x, y)
    store_round(:dst, s)
  end

  avx512_graph :avx512_mixed, {dst: Slice(Float32), input: Slice(Int16), src_b: Slice(UInt16), src_c: Bytes, src_d: Slice(Int32)}, Float32 do
    a = load(:input)
    b = load(:src_b)
    c = load(:src_c)
    d = load(:src_d)
    s = add_float(a, b)
    t = mul_float(s, c)
    u = sub_float(t, d)
    store(:dst, u)
  end

  avx512_graph :avx512_u8_count, {input: Bytes, lo: Float32}, Float32 do
    x = load(:input)
    m = cmp_ge_float(x, :lo)
    count_match(m)
  end

  avx512_graph :avx512_param_store, {dst: Slice(Int32), input: Slice(Float32), k: Float32}, Float32 do
    x = load(:input)
    store_trunc(:dst, :k)
  end

  avx512_graph :avx512_f32_sum64, {input: Slice(Float32)}, Float64 do
    x = load(:input)
    sum_float(x)
  end

  avx512_graph :avx512_i32_dot64, {input: Slice(Int32), src_b: Slice(Float64)}, Float64 do
    x = load(:input)
    y = load(:src_b)
    dot_float(x, y)
  end

  avx512_graph :avx512_to_f32, {dst: Slice(Float32), input: Slice(Float64), src_b: Slice(Float32)}, Float64 do
    x = load(:input)
    y = load(:src_b)
    s = add_float(x, y)
    store_round(:dst, s)
  end

  avx512_graph :avx512_trunc_f64, {dst: Slice(Int32), input: Slice(Float64)}, Float64 do
    x = load(:input)
    store_trunc(:dst, x)
  end

  avx512_graph :avx512_round_f64, {dst: Slice(Int32), input: Slice(Float64), src_b: Slice(Int32)}, Float64 do
    x = load(:input)
    y = load(:src_b)
    s = mul_float(x, y)
    store_round(:dst, s)
  end

  {% if flag?(:x86_64) %}
    # Twenty live values: more than AVX2's 16 registers hold, so this graph
    # exists only as an AVX-512 kernel and a scalar projection.
    SIMD::Kernel::Compiler.compile_float :avx512_wide_x512, :avx512, params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32), src_d: Slice(Float32), src_e: Slice(Float32), src_f: Slice(Float32), src_g: Slice(Float32), src_h: Slice(Float32), src_i: Slice(Float32), src_j: Slice(Float32)}, element_type: Float32 do
      a = load(:input)
      b = load(:src_b)
      c = load(:src_c)
      d = load(:src_d)
      e = load(:src_e)
      f = load(:src_f)
      g = load(:src_g)
      h = load(:src_h)
      i = load(:src_i)
      j = load(:src_j)
      qa = mul_float(a, a)
      qb = mul_float(b, b)
      qc = mul_float(c, c)
      qd = mul_float(d, d)
      qe = mul_float(e, e)
      qf = mul_float(f, f)
      qg = mul_float(g, g)
      qh = mul_float(h, h)
      qi = mul_float(i, i)
      qj = mul_float(j, j)
      ta = sub_float(qa, b)
      tb = sub_float(qb, c)
      tc = sub_float(qc, d)
      td = sub_float(qd, e)
      te = sub_float(qe, f)
      tf = sub_float(qf, g)
      tg = sub_float(qg, h)
      th = sub_float(qh, i)
      ti = sub_float(qi, j)
      tj = sub_float(qj, a)
      u1 = add_float(ta, tb)
      u2 = add_float(tc, td)
      u3 = add_float(te, tf)
      u4 = add_float(tg, th)
      u5 = add_float(ti, tj)
      v1 = mul_float(u1, u2)
      v2 = mul_float(u3, u4)
      v3 = add_float(v1, v2)
      r = sub_float(v3, u5)
      store(:dst, r)
    end

    SIMD::Kernel::Compiler.compile_float :avx512_wide_scalar, :sse2, scalar_only: true, params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32), src_d: Slice(Float32), src_e: Slice(Float32), src_f: Slice(Float32), src_g: Slice(Float32), src_h: Slice(Float32), src_i: Slice(Float32), src_j: Slice(Float32)}, element_type: Float32 do
      a = load(:input)
      b = load(:src_b)
      c = load(:src_c)
      d = load(:src_d)
      e = load(:src_e)
      f = load(:src_f)
      g = load(:src_g)
      h = load(:src_h)
      i = load(:src_i)
      j = load(:src_j)
      qa = mul_float(a, a)
      qb = mul_float(b, b)
      qc = mul_float(c, c)
      qd = mul_float(d, d)
      qe = mul_float(e, e)
      qf = mul_float(f, f)
      qg = mul_float(g, g)
      qh = mul_float(h, h)
      qi = mul_float(i, i)
      qj = mul_float(j, j)
      ta = sub_float(qa, b)
      tb = sub_float(qb, c)
      tc = sub_float(qc, d)
      td = sub_float(qd, e)
      te = sub_float(qe, f)
      tf = sub_float(qf, g)
      tg = sub_float(qg, h)
      th = sub_float(qh, i)
      ti = sub_float(qi, j)
      tj = sub_float(qj, a)
      u1 = add_float(ta, tb)
      u2 = add_float(tc, td)
      u3 = add_float(te, tf)
      u4 = add_float(tg, th)
      u5 = add_float(ti, tj)
      v1 = mul_float(u1, u2)
      v2 = mul_float(u3, u4)
      v3 = add_float(v1, v2)
      r = sub_float(v3, u5)
      store(:dst, r)
    end
  {% end %}
end

module Test::AVX512
  LENGTHS  = (0..70).to_a + [127, 128, 129, 255, 256, 257, 1023, 1025, 4097, 8193]
  BACKENDS = [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto]

  def self.supported
    BACKENDS.select { |b| b.auto? || SIMD::CPU.supported?(b) }
  end

  SPECIALS = [0.0, -0.0, 0.5, -0.5, 1.5, 2.5, -2.5, 254.5, 255.5, 256.0, -1.0, 32767.5, -32768.5, 16777216.0,
              2147483520.0, 2147483648.0, -2147483648.0, 2147483647.5, -2147483648.5, 3.4028236e38, 1e300, 1e-30, 1e-320,
              Float64::INFINITY, -Float64::INFINITY, Float64::NAN]

  def self.floats(t : T.class, n : Int32, kind : Int32, rng : Random) : Slice(T) forall T
    Slice(T).new(n) do
      v = case kind
          when 0 then rng.rand(-300.0..300.0)
          when 1 then rng.rand(-1.0..1.0) * 10.0 ** rng.rand(-3..12)
          else        SPECIALS[rng.rand(SPECIALS.size)]
          end
      {% if T == Float32 %}v.to_f32!{% else %}v{% end %}
    end
  end

  def self.ints(n : Int32, kind : Int32, rng : Random) : Slice(Int32)
    Slice(Int32).new(n) { kind == 1 ? rng.rand(Int32::MIN..Int32::MAX) : rng.rand(-1000..1000) }
  end

  def self.param(t : T.class, kind : Int32, rng : Random) : T forall T
    v = kind == 2 ? SPECIALS[rng.rand(SPECIALS.size)] : rng.rand(-200.0..200.0)
    {% if T == Float32 %}v.to_f32!{% else %}v{% end %}
  end

  def self.each_case(&)
    rng = Random.new(49)
    LENGTHS.each do |n|
      3.times { |kind| yield n, kind, rng }
    end
  end

  # Runs a store graph on Scalar (the reference), every supported backend
  # and the direct AVX-512 kernel; `run` fills the slice it is given.
  def self.check_store(dst_type : D.class, n : Int32, &run : Slice(D), Symbol, SIMD::Backend -> Nil) forall D
    want = Slice(D).new(n) { D.zero }
    run.call(want, :family, SIMD::Backend::Scalar)
    supported.each do |b|
      got = Slice(D).new(n) { D.zero }
      run.call(got, :family, b)
      Test::Support.same_bits?(got, want).should be_true
    end
    {% if flag?(:x86_64) %}
      if SIMD::CPU.avx512?
        got = Slice(D).new(n) { D.zero }
        run.call(got, :x512, SIMD::Backend::Auto)
        Test::Support.same_bits?(got, want).should be_true
      end
    {% end %}
  end
end

describe "AVX-512 float kernels" do
  it "detects AVX-512 only together with AVX2" do
    (SIMD::CPU.avx512? ? SIMD::CPU.supported?(SIMD::Backend::AVX2) : true).should be_true
    SIMD::CPU.hardware_features.avx512?.should eq(SIMD::CPU.hardware_features.avx2? && SIMD::CPU.hardware_features.avx512?)
  end

  {% for t in %w(Float32 Float64) %}
    {% s = t == "Float32" ? "f32" : "f64" %}
    it "matches Scalar for every arithmetic, mask and choose operation ({{t.id}})" do
      g = SIMD::X86::Family::Generated
      Test::AVX512.each_case do |n, kind, rng|
        a = Test::AVX512.floats({{t.id}}, n, kind, rng)
        b = Test::AVX512.floats({{t.id}}, n, kind, rng)
        k = Test::AVX512.param({{t.id}}, kind, rng)
        Test::AVX512.check_store({{t.id}}, n) do |dst, how, be|
          {% if flag?(:x86_64) %}
            if how == :x512
              Test::Support.poison_zmm
              g.avx512_arith_{{s.id}}_x512(dst, a, b, k)
            else
              g.avx512_arith_{{s.id}}(dst, a, b, k, backend: be)
            end
          {% else %}
            g.avx512_arith_{{s.id}}(dst, a, b, k, backend: be)
          {% end %}
        end
        Test::AVX512.check_store({{t.id}}, n) do |dst, how, be|
          {% if flag?(:x86_64) %}
            if how == :x512
              Test::Support.poison_zmm
              g.avx512_masks_{{s.id}}_x512(dst, a, b, k)
            else
              g.avx512_masks_{{s.id}}(dst, a, b, k, backend: be)
            end
          {% else %}
            g.avx512_masks_{{s.id}}(dst, a, b, k, backend: be)
          {% end %}
        end
      end
    end

    it "matches Scalar for counts, sums and dot products ({{t.id}})" do
      g = SIMD::X86::Family::Generated
      Test::AVX512.each_case do |n, kind, rng|
        a = Test::AVX512.floats({{t.id}}, n, kind, rng)
        b = n.even? ? a.dup : Test::AVX512.floats({{t.id}}, n, kind, rng)
        p = Array({{t.id}}).new(8) { Test::AVX512.param({{t.id}}, kind, rng) }
        lo, hi = p[0] < p[1] ? {p[0], p[1]} : {p[1], p[0]}
        want_count = g.avx512_count_{{s.id}}(a, b, lo, hi, backend: SIMD::Backend::Scalar)
        want_dot = g.avx512_dot_{{s.id}}(a, b, backend: SIMD::Backend::Scalar)
        want_relu = g.avx512_relu_{{s.id}}(a, p[2], backend: SIMD::Backend::Scalar)
        want_band = g.avx512_band_{{s.id}}(a, b, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], backend: SIMD::Backend::Scalar)
        Test::AVX512.supported.each do |be|
          g.avx512_count_{{s.id}}(a, b, lo, hi, backend: be).should eq(want_count)
          Test::Support.same_bits?(g.avx512_dot_{{s.id}}(a, b, backend: be), want_dot).should be_true
          Test::Support.same_bits?(g.avx512_relu_{{s.id}}(a, p[2], backend: be), want_relu).should be_true
          g.avx512_band_{{s.id}}(a, b, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], backend: be).should eq(want_band)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.avx512?
            Test::Support.poison_zmm
            g.avx512_count_{{s.id}}_x512(a, b, lo, hi).should eq(want_count)
            Test::Support.poison_zmm
            Test::Support.same_bits?(g.avx512_dot_{{s.id}}_x512(a, b), want_dot).should be_true
            Test::Support.poison_zmm
            Test::Support.same_bits?(g.avx512_relu_{{s.id}}_x512(a, p[2]), want_relu).should be_true
            Test::Support.poison_zmm
            g.avx512_band_{{s.id}}_x512(a, b, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]).should eq(want_band)
          end
        {% end %}
      end
    end
  {% end %}

  it "matches Scalar for converting loads and narrowing stores" do
    g = SIMD::X86::Family::Generated
    Test::AVX512.each_case do |n, kind, rng|
      bytes = Bytes.new(n) { rng.rand(256).to_u8 }
      f = Test::AVX512.floats(Float32, n, kind, rng)
      f2 = Test::AVX512.floats(Float32, n, kind, rng)
      d = Test::AVX512.floats(Float64, n, kind, rng)
      i32 = Test::AVX512.ints(n, kind, rng)
      i16 = Slice(Int16).new(n) { rng.rand(Int16::MIN..Int16::MAX) }
      u16 = Slice(UInt16).new(n) { rng.rand(UInt16::MIN..UInt16::MAX) }
      gain = Test::AVX512.param(Float32, kind, rng)
      bias = Test::AVX512.param(Float32, kind, rng)
      Test::AVX512.check_store(UInt8, n) do |dst, how, be|
        {% if flag?(:x86_64) %}
          how == :x512 ? (Test::Support.poison_zmm; g.avx512_pixel_x512(dst, bytes, gain, bias)) : g.avx512_pixel(dst, bytes, gain, bias, backend: be)
        {% else %}
          g.avx512_pixel(dst, bytes, gain, bias, backend: be)
        {% end %}
      end
      Test::AVX512.check_store(Int16, n) do |dst, how, be|
        {% if flag?(:x86_64) %}
          how == :x512 ? (Test::Support.poison_zmm; g.avx512_sat16_x512(dst, f, f2)) : g.avx512_sat16(dst, f, f2, backend: be)
        {% else %}
          g.avx512_sat16(dst, f, f2, backend: be)
        {% end %}
      end
      Test::AVX512.check_store(Int32, n) do |dst, how, be|
        {% if flag?(:x86_64) %}
          how == :x512 ? (Test::Support.poison_zmm; g.avx512_trunc_f32_x512(dst, f)) : g.avx512_trunc_f32(dst, f, backend: be)
        {% else %}
          g.avx512_trunc_f32(dst, f, backend: be)
        {% end %}
      end
      Test::AVX512.check_store(Int32, n) do |dst, how, be|
        {% if flag?(:x86_64) %}
          how == :x512 ? (Test::Support.poison_zmm; g.avx512_round_f32_x512(dst, f, f2)) : g.avx512_round_f32(dst, f, f2, backend: be)
        {% else %}
          g.avx512_round_f32(dst, f, f2, backend: be)
        {% end %}
      end
      Test::AVX512.check_store(Float32, n) do |dst, how, be|
        {% if flag?(:x86_64) %}
          how == :x512 ? (Test::Support.poison_zmm; g.avx512_mixed_x512(dst, i16, u16, bytes, i32)) : g.avx512_mixed(dst, i16, u16, bytes, i32, backend: be)
        {% else %}
          g.avx512_mixed(dst, i16, u16, bytes, i32, backend: be)
        {% end %}
      end
      Test::AVX512.check_store(Int32, n) do |dst, how, be|
        {% if flag?(:x86_64) %}
          how == :x512 ? (Test::Support.poison_zmm; g.avx512_param_store_x512(dst, f, gain)) : g.avx512_param_store(dst, f, gain, backend: be)
        {% else %}
          g.avx512_param_store(dst, f, gain, backend: be)
        {% end %}
      end
      Test::AVX512.check_store(Float32, n) do |dst, how, be|
        {% if flag?(:x86_64) %}
          how == :x512 ? (Test::Support.poison_zmm; g.avx512_to_f32_x512(dst, d, f)) : g.avx512_to_f32(dst, d, f, backend: be)
        {% else %}
          g.avx512_to_f32(dst, d, f, backend: be)
        {% end %}
      end
      Test::AVX512.check_store(Int32, n) do |dst, how, be|
        {% if flag?(:x86_64) %}
          how == :x512 ? (Test::Support.poison_zmm; g.avx512_trunc_f64_x512(dst, d)) : g.avx512_trunc_f64(dst, d, backend: be)
        {% else %}
          g.avx512_trunc_f64(dst, d, backend: be)
        {% end %}
      end
      Test::AVX512.check_store(Int32, n) do |dst, how, be|
        {% if flag?(:x86_64) %}
          how == :x512 ? (Test::Support.poison_zmm; g.avx512_round_f64_x512(dst, d, i32)) : g.avx512_round_f64(dst, d, i32, backend: be)
        {% else %}
          g.avx512_round_f64(dst, d, i32, backend: be)
        {% end %}
      end
      want_count = g.avx512_u8_count(bytes, gain, backend: SIMD::Backend::Scalar)
      want_sum = g.avx512_f32_sum64(f, backend: SIMD::Backend::Scalar)
      want_dot = g.avx512_i32_dot64(i32, d, backend: SIMD::Backend::Scalar)
      Test::AVX512.supported.each do |be|
        g.avx512_u8_count(bytes, gain, backend: be).should eq(want_count)
        Test::Support.same_bits?(g.avx512_f32_sum64(f, backend: be), want_sum).should be_true
        Test::Support.same_bits?(g.avx512_i32_dot64(i32, d, backend: be), want_dot).should be_true
      end
      {% if flag?(:x86_64) %}
        if SIMD::CPU.avx512?
          Test::Support.poison_zmm
          g.avx512_u8_count_x512(bytes, gain).should eq(want_count)
          Test::Support.poison_zmm
          Test::Support.same_bits?(g.avx512_f32_sum64_x512(f), want_sum).should be_true
          Test::Support.poison_zmm
          Test::Support.same_bits?(g.avx512_i32_dot64_x512(i32, d), want_dot).should be_true
        end
      {% end %}
    end
  end

  {% if flag?(:x86_64) %}
    it "keeps twenty live values in zmm0-31" do
      g = SIMD::X86::Family::Generated
      Test::AVX512.each_case do |n, kind, rng|
        s = Array(Slice(Float32)).new(10) { Test::AVX512.floats(Float32, n, kind, rng) }
        want = Slice(Float32).new(n, 0_f32)
        g.avx512_wide_scalar(want, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9])
        if SIMD::CPU.avx512?
          got = Slice(Float32).new(n, 0_f32)
          Test::Support.poison_zmm
          g.avx512_wide_x512(got, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9])
          Test::Support.same_bits?(got, want).should be_true
        end
      end
    end
  {% end %}

  it "matches Scalar on both sides of Auto's L1 threshold" do
    SIMD::CPU.l1d_bytes.should be >= 16384
    SIMD::CPU.l1d_bytes.should be <= 262144
    g = SIMD::X86::Family::Generated
    rng = Random.new(4950)
    edge = SIMD::CPU.l1d_bytes // 12 # dst, input and src_b: 12 bytes per element
    [edge - 1, edge, edge + 1].each do |n|
      a = Test::AVX512.floats(Float32, n, 0, rng)
      b = Test::AVX512.floats(Float32, n, 2, rng)
      want = Slice(Float32).new(n, 0_f32)
      got = Slice(Float32).new(n, 0_f32)
      g.avx512_masks_f32(want, a, b, 0.5_f32, backend: SIMD::Backend::Scalar)
      g.avx512_masks_f32(got, a, b, 0.5_f32)
      Test::Support.same_bits?(got, want).should be_true
    end
  end

  it "runs an in-place pixel kernel on AVX-512" do
    g = SIMD::X86::Family::Generated
    rng = Random.new(4949)
    [64, 1000, 4097].each do |n|
      buf = Bytes.new(n) { rng.rand(256).to_u8 }
      want = Bytes.new(n, 0_u8)
      g.avx512_pixel(want, buf, 1.25_f32, -3.5_f32, backend: SIMD::Backend::Scalar)
      copy = buf.dup
      g.avx512_pixel(copy, copy, 1.25_f32, -3.5_f32)
      copy.should eq(want)
      {% if flag?(:x86_64) %}
        if SIMD::CPU.avx512?
          copy = buf.dup
          g.avx512_pixel_x512(copy, copy, 1.25_f32, -3.5_f32)
          copy.should eq(want)
        end
      {% end %}
    end
  end
end
