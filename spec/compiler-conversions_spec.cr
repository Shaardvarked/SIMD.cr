require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"
require "./support/canary-buffers"

# Conversions in Float32/Float64 graphs. Slices may hold another storage
# type: a load converts it to the element type (Int32, Int16, UInt16 and
# UInt8 into Float32; Float32 and Int32 into Float64), and store_trunc,
# store_round and store_sat convert on the way out (Float32/Float64 to
# Int32, Float64 to Float32, Float32 to UInt8/Int16 with saturation).
# Check Scalar, Auto and supported SSE2 and AVX2 backends against oracles
# written here without Float#round. Selected SSE2 and AVX2 kernels also run
# directly with poisoned vector registers. The store_round and store_sat
# checks assume the default rounding mode (nearest, ties to even).
module SIMD::X86::Family::Generated
  # Loads: every storage type widened into Float32.
  SIMD::Kernel::Compiler.compile_family :conv_i32_f32, params: {dst: Slice(Float32), input: Slice(Int32)}, element_type: Float32, private_kernels: false do
    x = load(:input)
    store(:dst, x)
  end

  SIMD::Kernel::Compiler.compile_family :conv_u8_scale, params: {dst: Slice(Float32), input: Bytes, scale: Float32}, element_type: Float32 do
    x = load(:input)
    y = mul_float(x, :scale)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :conv_mixed_sum, params: {input: Slice(Int16), src_b: Slice(UInt16), src_c: Bytes, src_d: Slice(Int32)}, element_type: Float32, private_kernels: false do
    a = load(:input)
    b = load(:src_b)
    c = load(:src_c)
    d = load(:src_d)
    s = add_float(a, b)
    t = mul_float(s, c)
    u = sub_float(t, d)
    sum_float(u)
  end

  SIMD::Kernel::Compiler.compile_family :conv_i16_count, params: {input: Slice(Int16), lo: Float32}, element_type: Float32, private_kernels: false do
    x = load(:input)
    m = cmp_ge_float(x, :lo)
    count_match(m)
  end

  # Stores out of Float32.
  SIMD::Kernel::Compiler.compile_family :conv_trunc_f32, params: {dst: Slice(Int32), input: Slice(Float32)}, element_type: Float32, private_kernels: false do
    x = load(:input)
    store_trunc(:dst, x)
  end

  SIMD::Kernel::Compiler.compile_family :conv_round_f32, params: {dst: Slice(Int32), input: Slice(Float32), src_b: Slice(Float32)}, element_type: Float32, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    s = add_float(x, y)
    store_round(:dst, s)
  end

  SIMD::Kernel::Compiler.compile_family :conv_sat_u8, params: {dst: Bytes, input: Slice(Float32), src_b: Slice(Float32)}, element_type: Float32, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    p = mul_float(x, y)
    store_sat(:dst, p)
  end

  SIMD::Kernel::Compiler.compile_family :conv_sat_i16, params: {dst: Slice(Int16), input: Slice(Float32)}, element_type: Float32, private_kernels: false do
    x = load(:input)
    store_sat(:dst, x)
  end

  # Bytes in, gain and bias, bytes out: a pixel transform.
  SIMD::Kernel::Compiler.compile_family :conv_pixel, params: {dst: Bytes, input: Bytes, gain: Float32, bias: Float32}, element_type: Float32, private_kernels: false do
    x = load(:input)
    y = mul_float(x, :gain)
    z = add_float(y, :bias)
    store_sat(:dst, z)
  end

  # A stored scalar parameter is copied before it is converted.
  SIMD::Kernel::Compiler.compile_family :conv_param_store, params: {dst: Slice(Int32), input: Slice(Float32), k: Float32}, element_type: Float32, private_kernels: false do
    x = load(:input)
    store_trunc(:dst, :k)
  end

  # Float64 graphs: Float32 and Int32 in, Float32 and Int32 out.
  SIMD::Kernel::Compiler.compile_family :conv_f32_sum64, params: {input: Slice(Float32)}, element_type: Float64, private_kernels: false do
    x = load(:input)
    sum_float(x)
  end

  SIMD::Kernel::Compiler.compile_family :conv_i32_dot64, params: {input: Slice(Int32), src_b: Slice(Float64)}, element_type: Float64, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    dot_float(x, y)
  end

  SIMD::Kernel::Compiler.compile_family :conv_to_f32, params: {dst: Slice(Float32), input: Slice(Float64), src_b: Slice(Float32)}, element_type: Float64, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    s = add_float(x, y)
    store_round(:dst, s)
  end

  SIMD::Kernel::Compiler.compile_family :conv_trunc_f64, params: {dst: Slice(Int32), input: Slice(Float64)}, element_type: Float64, private_kernels: false do
    x = load(:input)
    store_trunc(:dst, x)
  end

  SIMD::Kernel::Compiler.compile_family :conv_round_f64, params: {dst: Slice(Int32), input: Slice(Float64), src_b: Slice(Int32)}, element_type: Float64, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    s = mul_float(x, y)
    store_round(:dst, s)
  end
end

module Test::Conversion
  BACKENDS = [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto]
  LENGTHS  = (0..70).to_a + [127, 128, 129, 255, 256, 257, 1023, 1025, 4097]

  def self.supported
    BACKENDS.select { |b| b.auto? || SIMD::CPU.supported?(b) }
  end

  def self.canonical(values : Array(T)) : T forall T
    lanes = 128 // sizeof(T)
    p = Array(T).new(lanes, T.zero)
    values.each_with_index { |v, i| p[i % lanes] = p[i % lanes] + v }
    h = lanes // 2
    while h > 0
      h.times { |j| p[j] = p[j] + p[j + h] }
      h //= 2
    end
    p[0]
  end

  # Nearest integer, ties to even, computed in Float64 without Float#round
  # (exact for every Float32 and for Float64 below 2^52).
  def self.round_even(x : Float64) : Float64
    return x if x.nan? || x.infinite? || x.abs >= 4503599627370496.0
    f = x.floor
    d = x - f
    if d > 0.5 || (d == 0.5 && (f / 2.0).floor * 2.0 != f)
      f + 1.0
    else
      f
    end
  end

  # cvtt*2dq / cvt*2dq: Int32::MIN ("integer indefinite") when NaN or the
  # truncated/rounded value is outside Int32.
  def self.to_i32(r : Float64) : Int32
    return Int32::MIN if r.nan? || r < -2147483648.0 || r > 2147483647.0
    r.to_i32
  end

  def self.trunc(x : Float64) : Int32
    to_i32(x.nan? ? x : x.trunc)
  end

  def self.round(x : Float64) : Int32
    to_i32(round_even(x))
  end

  # Saturating store: NaN takes the lower bound.
  def self.sat(x : Float32, lo : Float64, hi : Float64) : Float64
    return lo if x.nan?
    round_even(x.to_f64.clamp(lo, hi))
  end

  F32_SPECIALS = [0.0, -0.0, 0.5, -0.5, 1.5, 2.5, -2.5, 3.5, 254.5, 255.5, 255.49998, 256.0, -1.0, 32767.5, 32766.5, -32768.5, -32767.5,
                  65535.0, 16777216.0, 2147483520.0, 2147483648.0, -2147483648.0, -2147483904.0, 1e10, -1e10, 1e-30,
                  Float64::INFINITY, -Float64::INFINITY, Float64::NAN]
  F64_SPECIALS = [0.0, -0.0, 0.5, -0.5, 1.5, 2.5, -2.5, 2147483647.0, 2147483647.4, 2147483647.5, 2147483647.6, 2147483648.0,
                  -2147483648.0, -2147483648.4, -2147483648.5, -2147483648.6, -2147483649.0, 3.4028235677973366e38, 3.4028236e38,
                  1e300, -1e300, 1.0000000596046448, 1.0000001192092896, 1.401298464324817e-45, 7.0e-46, 1e-320,
                  Float64::INFINITY, -Float64::INFINITY, Float64::NAN]
  I32_SPECIALS = [0, 1, -1, 16777216, 16777217, 16777219, -16777217, Int32::MAX, Int32::MIN, Int32::MAX - 64, 2147483584, 1 << 30]

  def self.f32s(n : Int32, kind : Int32, rng : Random) : Slice(Float32)
    Slice(Float32).new(n) do
      case kind
      when 0 then rng.rand(-300.0..300.0).to_f32
      when 1 then (rng.rand(-1.0..1.0) * 10.0 ** rng.rand(-3..12)).to_f32
      else        F32_SPECIALS[rng.rand(F32_SPECIALS.size)].to_f32!
      end
    end
  end

  def self.f64s(n : Int32, kind : Int32, rng : Random) : Slice(Float64)
    Slice(Float64).new(n) do
      case kind
      when 0 then rng.rand(-1e5..1e5)
      when 1 then rng.rand(-1.0..1.0) * 10.0 ** rng.rand(-3..12)
      else        F64_SPECIALS[rng.rand(F64_SPECIALS.size)]
      end
    end
  end

  def self.i32s(n : Int32, kind : Int32, rng : Random) : Slice(Int32)
    Slice(Int32).new(n) do
      case kind
      when 0 then rng.rand(-1000..1000)
      when 1 then rng.rand(Int32::MIN..Int32::MAX)
      else        I32_SPECIALS[rng.rand(I32_SPECIALS.size)]
      end
    end
  end

  def self.each_case(&)
    rng = Random.new(48)
    LENGTHS.each do |n|
      3.times { |kind| yield n, kind, rng }
    end
  end
end

describe "conversions in float graphs" do
  it "widens Int32, UInt8, Int16 and UInt16 into Float32" do
    g = SIMD::X86::Family::Generated
    Test::Conversion.each_case do |n, kind, rng|
      ints = Test::Conversion.i32s(n, kind, rng)
      want = Slice(Float32).new(n) { |i| ints[i].to_f64.to_f32! }
      Test::Conversion.supported.each do |b|
        got = Slice(Float32).new(n, Float32::NAN)
        g.conv_i32_f32(got, ints, backend: b)
        n.times { |i| Test::Support.same_bits?(got[i], want[i]).should be_true }
      end
      {% if flag?(:x86_64) %}
        {% for k in %w(sse2 avx2) %}
        if SIMD::CPU.supported?(SIMD::Backend::{{k.upcase.id}})
          got = Slice(Float32).new(n, Float32::NAN)
          Test::Support.poison_xmm
          g.conv_i32_f32_{{k.id}}(got, ints)
          n.times { |i| Test::Support.same_bits?(got[i], want[i]).should be_true }
        end
        {% end %}
      {% end %}

      bytes = Bytes.new(n) { rng.rand(256).to_u8 }
      scale = kind == 2 ? -0.0_f32 : rng.rand(-2.0..2.0).to_f32
      want = Slice(Float32).new(n) { |i| bytes[i].to_f32 * scale }
      Test::Conversion.supported.each do |b|
        got = Slice(Float32).new(n, Float32::NAN)
        g.conv_u8_scale(got, bytes, scale, backend: b)
        n.times { |i| Test::Support.same_bits?(got[i], want[i]).should be_true }
      end

      a = Slice(Int16).new(n) { rng.rand(Int16::MIN..Int16::MAX) }
      bb = Slice(UInt16).new(n) { rng.rand(UInt16::MIN..UInt16::MAX) }
      c = Bytes.new(n) { rng.rand(256).to_u8 }
      d = Test::Conversion.i32s(n, kind, rng)
      expect = Test::Conversion.canonical(Array(Float32).new(n) { |i| (a[i].to_f32 + bb[i].to_f32) * c[i].to_f32 - d[i].to_f64.to_f32! })
      lo = (kind == 2 ? -32768 : rng.rand(-40000..40000)).to_f32
      count = a.count { |v| v.to_f32 >= lo }
      Test::Conversion.supported.each do |b|
        Test::Support.same_bits?(g.conv_mixed_sum(a, bb, c, d, backend: b), expect).should be_true
        g.conv_i16_count(a, lo, backend: b).should eq(count)
      end
      {% if flag?(:x86_64) %}
        {% for k in %w(sse2 avx2) %}
        if SIMD::CPU.supported?(SIMD::Backend::{{k.upcase.id}})
          Test::Support.poison_xmm
          Test::Support.same_bits?(g.conv_mixed_sum_{{k.id}}(a, bb, c, d), expect).should be_true
          Test::Support.poison_xmm
          g.conv_i16_count_{{k.id}}(a, lo).should eq(count)
        end
        {% end %}
      {% end %}
    end
  end

  it "truncates and rounds Float32 into Int32 with x86 out-of-range results" do
    g = SIMD::X86::Family::Generated
    Test::Conversion.each_case do |n, kind, rng|
      x = Test::Conversion.f32s(n, kind, rng)
      y = Test::Conversion.f32s(n, kind == 2 ? 2 : 0, rng)
      want_t = Slice(Int32).new(n) { |i| Test::Conversion.trunc(x[i].to_f64) }
      want_r = Slice(Int32).new(n) { |i| Test::Conversion.round((x[i] + y[i]).to_f64) }
      k = x.size > 0 ? x[0] : 7.9_f32
      want_k = Slice(Int32).new(n) { Test::Conversion.trunc(k.to_f64) }
      Test::Conversion.supported.each do |b|
        got = Slice(Int32).new(n, 12345)
        g.conv_trunc_f32(got, x, backend: b)
        got.should eq(want_t)
        g.conv_round_f32(got, x, y, backend: b)
        got.should eq(want_r)
        g.conv_param_store(got, x, k, backend: b)
        got.should eq(want_k)
      end
      {% if flag?(:x86_64) %}
        {% for k in %w(sse2 avx2) %}
        if SIMD::CPU.supported?(SIMD::Backend::{{k.upcase.id}})
          got = Slice(Int32).new(n, 12345)
          Test::Support.poison_xmm
          g.conv_trunc_f32_{{k.id}}(got, x)
          got.should eq(want_t)
          Test::Support.poison_xmm
          g.conv_round_f32_{{k.id}}(got, x, y)
          got.should eq(want_r)
          Test::Support.poison_xmm
          g.conv_param_store_{{k.id}}(got, x, k)
          got.should eq(want_k)
        end
        {% end %}
      {% end %}
    end
  end

  it "rounds and saturates Float32 into UInt8 and Int16" do
    g = SIMD::X86::Family::Generated
    Test::Conversion.each_case do |n, kind, rng|
      x = Test::Conversion.f32s(n, kind, rng)
      y = Test::Conversion.f32s(n, kind == 1 ? 0 : kind, rng)
      want8 = Bytes.new(n) { |i| Test::Conversion.sat(x[i] * y[i], 0.0, 255.0).to_u8 }
      want16 = Slice(Int16).new(n) { |i| Test::Conversion.sat(x[i], -32768.0, 32767.0).to_i16 }
      pix = Bytes.new(n) { rng.rand(256).to_u8 }
      gain = kind == 2 ? 1.0_f32 : rng.rand(-2.0..3.0).to_f32
      bias = kind == 2 ? 0.5_f32 : rng.rand(-64.0..64.0).to_f32
      wantp = Bytes.new(n) { |i| Test::Conversion.sat(pix[i].to_f32 * gain + bias, 0.0, 255.0).to_u8 }
      Test::Conversion.supported.each do |b|
        got8 = Bytes.new(n, 77_u8)
        g.conv_sat_u8(got8, x, y, backend: b)
        got8.should eq(want8)
        got16 = Slice(Int16).new(n, 77_i16)
        g.conv_sat_i16(got16, x, backend: b)
        got16.should eq(want16)
        g.conv_pixel(got8, pix, gain, bias, backend: b)
        got8.should eq(wantp)
        # In place: a pixel transform may write over its own input.
        inplace = pix.dup
        g.conv_pixel(inplace, inplace, gain, bias, backend: b)
        inplace.should eq(wantp)
      end
      {% if flag?(:x86_64) %}
        {% for k in %w(sse2 avx2) %}
        if SIMD::CPU.supported?(SIMD::Backend::{{k.upcase.id}})
          got8 = Bytes.new(n, 77_u8)
          Test::Support.poison_xmm
          g.conv_sat_u8_{{k.id}}(got8, x, y)
          got8.should eq(want8)
          got16 = Slice(Int16).new(n, 77_i16)
          Test::Support.poison_xmm
          g.conv_sat_i16_{{k.id}}(got16, x)
          got16.should eq(want16)
          Test::Support.poison_xmm
          g.conv_pixel_{{k.id}}(got8, pix, gain, bias)
          got8.should eq(wantp)
        end
        {% end %}
      {% end %}
    end
  end

  it "converts Float32 and Int32 into Float64 and back" do
    g = SIMD::X86::Family::Generated
    Test::Conversion.each_case do |n, kind, rng|
      f = Test::Conversion.f32s(n, kind, rng)
      i = Test::Conversion.i32s(n, kind, rng)
      d = Test::Conversion.f64s(n, kind, rng)
      sum = Test::Conversion.canonical(Array(Float64).new(n) { |j| f[j].to_f64 })
      dot = Test::Conversion.canonical(Array(Float64).new(n) { |j| i[j].to_f64 * d[j] })
      want_f = Slice(Float32).new(n) { |j| (d[j] + f[j].to_f64).to_f32! }
      want_t = Slice(Int32).new(n) { |j| Test::Conversion.trunc(d[j]) }
      want_r = Slice(Int32).new(n) { |j| Test::Conversion.round(d[j] * i[j].to_f64) }
      Test::Conversion.supported.each do |b|
        Test::Support.same_bits?(g.conv_f32_sum64(f, backend: b), sum).should be_true
        Test::Support.same_bits?(g.conv_i32_dot64(i, d, backend: b), dot).should be_true
        gf = Slice(Float32).new(n, Float32::NAN)
        g.conv_to_f32(gf, d, f, backend: b)
        n.times { |j| Test::Support.same_bits?(gf[j], want_f[j]).should be_true }
        gi = Slice(Int32).new(n, 12345)
        g.conv_trunc_f64(gi, d, backend: b)
        gi.should eq(want_t)
        g.conv_round_f64(gi, d, i, backend: b)
        gi.should eq(want_r)
        # Exact alias with the same element size: Int32 written over the
        # Int32 source it reads.
        alias_i = i.dup
        g.conv_round_f64(alias_i, d, alias_i, backend: b)
        alias_i.should eq(want_r)
      end
      {% if flag?(:x86_64) %}
        {% for k in %w(sse2 avx2) %}
        if SIMD::CPU.supported?(SIMD::Backend::{{k.upcase.id}})
          Test::Support.poison_xmm
          Test::Support.same_bits?(g.conv_f32_sum64_{{k.id}}(f), sum).should be_true
          Test::Support.poison_xmm
          Test::Support.same_bits?(g.conv_i32_dot64_{{k.id}}(i, d), dot).should be_true
          gf = Slice(Float32).new(n, Float32::NAN)
          Test::Support.poison_xmm
          g.conv_to_f32_{{k.id}}(gf, d, f)
          n.times { |j| Test::Support.same_bits?(gf[j], want_f[j]).should be_true }
          gi = Slice(Int32).new(n, 12345)
          Test::Support.poison_xmm
          g.conv_trunc_f64_{{k.id}}(gi, d)
          gi.should eq(want_t)
          Test::Support.poison_xmm
          g.conv_round_f64_{{k.id}}(gi, d, i)
          gi.should eq(want_r)
        end
        {% end %}
      {% end %}
    end
  end

  it "rejects mismatched lengths and overlap across element sizes" do
    g = SIMD::X86::Family::Generated
    f = Slice(Float32).new(64) { |i| i.to_f32 }
    expect_raises(ArgumentError, /destination length mismatch/) { g.conv_trunc_f32(Slice(Int32).new(63), f) }
    expect_raises(ArgumentError, /source length mismatch/) { g.conv_round_f32(Slice(Int32).new(64), f, Slice(Float32).new(63)) }
    expect_raises(ArgumentError, /source length mismatch/) { g.conv_mixed_sum(Slice(Int16).new(8), Slice(UInt16).new(8), Bytes.new(7), Slice(Int32).new(8)) }
    bytes = Bytes.new(64 * 4)
    floats = Slice(Float32).new(bytes.to_unsafe.as(Float32*), 64)
    # UInt8 output over its own Float32 input: same start, different size.
    expect_raises(ArgumentError, /overlaps a source of another element size/) { g.conv_sat_u8(bytes[0, 64], floats, floats) }
    g.conv_sat_u8(Bytes.new(64), floats, floats)
  end
end
