# Scratch differential fuzzer for the x86 stream_loops kernels (from the NEON one): every converted
# operation and type, lengths 0..200 plus a few long ones, explicit NEON
# against Scalar, on fresh outputs and on exact aliases (dst == a, dst == b),
# with 24 guard elements after each destination that must stay untouched.
require "simd"

module NeonFuzz
  BK    = SIMD::Backend.parse(ENV["FUZZ_BK"]? || "AVX2")
  LENS  = (0..200).to_a + [255, 256, 257, 1000, 1023, 1024, 1031, 4099]
  GUARD = 24
  @@fail = 0
  @@checks = 0_i64
  @@rng = Random.new(42)

  def self.fail(msg)
    @@fail += 1
    puts "FAIL #{msg}" if @@fail <= 40
  end

  def self.same?(x : Float32, y : Float32) : Bool
    x.unsafe_as(UInt32) == y.unsafe_as(UInt32)
  end

  def self.same?(x : Float64, y : Float64) : Bool
    x.unsafe_as(UInt64) == y.unsafe_as(UInt64)
  end

  def self.same?(x, y) : Bool
    x == y
  end

  def self.eq?(a, b) : Bool
    return false unless a.size == b.size
    a.size.times { |i| return false unless same?(a[i], b[i]) }
    true
  end

  macro rand_val(type)
    {% t = type.stringify %}
    {% if t == "Float32" %}
      (case @@rng.rand(10)
       when 0 then Float32::NAN
       when 1 then -0.0_f32
       when 2 then 0.0_f32
       when 3 then (@@rng.rand(2) == 0 ? Float32::INFINITY : -Float32::INFINITY)
       when 4 then @@rng.rand(4).to_f32 - 2.0_f32
       else        (@@rng.rand * 200 - 100).to_f32
       end)
    {% elsif t == "Float64" %}
      (case @@rng.rand(10)
       when 0 then Float64::NAN
       when 1 then -0.0
       when 2 then 0.0
       when 3 then (@@rng.rand(2) == 0 ? Float64::INFINITY : -Float64::INFINITY)
       when 4 then @@rng.rand(4).to_f64 - 2.0
       else        @@rng.rand * 200 - 100
       end)
    {% else %}
      (@@rng.rand(4) == 0 ? {{type}}.new!(@@rng.rand(5) - 2) : {{type}}.new!(@@rng.rand(UInt64::MAX)))
    {% end %}
  end

  # A destination with guard elements behind it, and the view of n.
  macro with_dst(type, n)
    %buf = Slice({{type}}).new({{n}} + GUARD) { rand_val({{type}}) }
    %guard = %buf[{{n}}, GUARD].dup
    { %buf[0, {{n}}], %buf, %guard }
  end

  macro binary(call, type)
    LENS.each do |n|
      a = Slice({{type}}).new(n) { rand_val({{type}}) }
      b = Slice({{type}}).new(n) { |i| @@rng.rand(5) == 0 ? a[i] : rand_val({{type}}) }
      want = Slice({{type}}).new(n)
      SIMD.{{call.id}}(want, a, b, backend: SIMD::Backend::Scalar)
      d, buf, guard = with_dst({{type}}, n)
      SIMD.{{call.id}}(d, a, b, backend: BK)
      @@checks += 1
      fail("{{call.id}} {{type}} n=#{n}") unless eq?(d, want)
      fail("{{call.id}} {{type}} n=#{n} guard") unless eq?(buf[n, GUARD], guard)
      # dst == a and dst == b, inside a guarded buffer
      {% for side in [:a, :b] %}
        abuf = Slice({{type}}).new(n + GUARD) { |i| i < n ? {{side.id}}[i] : rand_val({{type}}) }
        g = abuf[n, GUARD].dup
        view = abuf[0, n]
        {% if side == :a %}
          SIMD.{{call.id}}(view, view, b, backend: BK)
        {% else %}
          SIMD.{{call.id}}(view, a, view, backend: BK)
        {% end %}
        @@checks += 1
        fail("{{call.id}} {{type}} n=#{n} alias {{side.id}}") unless eq?(view, want)
        fail("{{call.id}} {{type}} n=#{n} alias {{side.id}} guard") unless eq?(abuf[n, GUARD], g)
      {% end %}
    end
  end

  macro unary(call, type)
    LENS.each do |n|
      a = Slice({{type}}).new(n) { rand_val({{type}}) }
      want = Slice({{type}}).new(n)
      SIMD.{{call.id}}(want, a, backend: SIMD::Backend::Scalar)
      d, buf, guard = with_dst({{type}}, n)
      SIMD.{{call.id}}(d, a, backend: BK)
      @@checks += 1
      fail("{{call.id}} {{type}} n=#{n}") unless eq?(d, want)
      fail("{{call.id}} {{type}} n=#{n} guard") unless eq?(buf[n, GUARD], guard)
      abuf = Slice({{type}}).new(n + GUARD) { |i| i < n ? a[i] : rand_val({{type}}) }
      g = abuf[n, GUARD].dup
      view = abuf[0, n]
      SIMD.{{call.id}}(view, view, backend: BK)
      @@checks += 1
      fail("{{call.id}} {{type}} n=#{n} alias") unless eq?(view, want)
      fail("{{call.id}} {{type}} n=#{n} alias guard") unless eq?(abuf[n, GUARD], g)
    end
  end

  macro selectb(type)
    LENS.each do |n|
      m = Slice({{type}}).new(n) { rand_val({{type}}) }
      a = Slice({{type}}).new(n) { rand_val({{type}}) }
      b = Slice({{type}}).new(n) { rand_val({{type}}) }
      want = Slice({{type}}).new(n)
      SIMD.select_bits(want, m, a, b, backend: SIMD::Backend::Scalar)
      d, buf, guard = with_dst({{type}}, n)
      SIMD.select_bits(d, m, a, b, backend: BK)
      @@checks += 1
      fail("select_bits {{type}} n=#{n}") unless d == want && buf[n, GUARD] == guard
      mm = m.dup
      SIMD.select_bits(mm, mm, a, b, backend: BK)
      fail("select_bits {{type}} n=#{n} alias mask") unless mm == want
      bb = b.dup
      SIMD.select_bits(bb, m, a, bb, backend: BK)
      fail("select_bits {{type}} n=#{n} alias b") unless bb == want
    end
  end

  macro clamp(type)
    LENS.each do |n|
      lo = Slice({{type}}).new(n) { rand_val({{type}}) }
      hi = Slice({{type}}).new(n) { |i| v = rand_val({{type}}); v < lo[i] ? lo[i] : v }
      x = Slice({{type}}).new(n) { rand_val({{type}}) }
      want = Slice({{type}}).new(n)
      SIMD.clamp(want, x, lo, hi, backend: SIMD::Backend::Scalar)
      d, buf, guard = with_dst({{type}}, n)
      SIMD.clamp(d, x, lo, hi, backend: BK)
      @@checks += 1
      fail("clamp {{type}} n=#{n}") unless d == want && buf[n, GUARD] == guard
      xx = x.dup
      SIMD.clamp(xx, xx, lo, hi, backend: BK)
      fail("clamp {{type}} n=#{n} alias") unless xx == want
    end
  end

  def self.run
    {% for t in [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64] %}
      binary add, {{t}}
      binary sub, {{t}}
      binary bit_and, {{t}}
      binary bit_or, {{t}}
      binary bit_xor, {{t}}
      binary bit_andnot, {{t}}
      unary bit_not, {{t}}
      selectb {{t}}
    {% end %}
    {% for t in [Float32, Float64] %}
      binary add, {{t}}
      binary sub, {{t}}
      binary mul, {{t}}
      binary div, {{t}}
      binary min_num, {{t}}
      binary max_num, {{t}}
    {% end %}
    {% for t in [Int16, UInt16] %}
      binary mul, {{t}}
    {% end %}
    {% for t in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
      binary add_saturating, {{t}}
      binary sub_saturating, {{t}}
      binary min, {{t}}
      binary max, {{t}}
      binary equal_mask, {{t}}
      binary greater_mask, {{t}}
      binary not_equal_mask, {{t}}
      binary less_equal_mask, {{t}}
      clamp {{t}}
    {% end %}
    {% for t in [UInt8, UInt16] %}
      binary average_ceil, {{t}}
      binary average_floor, {{t}}
      binary abs_diff, {{t}}
    {% end %}
    {% for t in [Int8, Int16, Int32, Int64] %}
      unary negate_wrapping, {{t}}
    {% end %}
    unary abs_wrapping, Int16
    {% for t in [Float32, Float64] %}
      unary abs_bits, {{t}}
      unary negate_bits, {{t}}
      unary sqrt, {{t}}
      binary copy_sign_bits, {{t}}
    {% end %}
    {% for t in [Int32, UInt32] %}
      binary mul, {{t}}
    {% end %}
    {% for t in [Int16, UInt16] %}
      binary mul_high, {{t}}
    {% end %}
    # Shifts: one count for the whole slice, and a count per element.
    LENS.each do |n|
      a = Slice(UInt32).new(n) { rand_val(UInt32) }
      s32 = Slice(Int32).new(n) { rand_val(Int32) }
      counts = Slice(UInt32).new(n) { @@rng.rand(40).to_u32 }
      [0_u32, 1_u32, 7_u32, 31_u32, 32_u32, 33_u32].each do |c|
        {% for op in [:shift_left, :shift_right, :rotate_left, :rotate_right] %}
          want = Slice(UInt32).new(n)
          SIMD.{{op.id}}(want, a, c, backend: SIMD::Backend::Scalar)
          d, buf, guard = with_dst(UInt32, n)
          SIMD.{{op.id}}(d, a, c, backend: BK)
          @@checks += 1
          fail("{{op.id}} count=#{c} n=#{n}") unless eq?(d, want) && eq?(buf[n, GUARD], guard)
        {% end %}
        want = Slice(Int32).new(n)
        SIMD.shift_right_arithmetic(want, s32, c, backend: SIMD::Backend::Scalar)
        d, buf, guard = with_dst(Int32, n)
        SIMD.shift_right_arithmetic(d, s32, c, backend: BK)
        @@checks += 1
        fail("shift_right_arithmetic count=#{c} n=#{n}") unless eq?(d, want) && eq?(buf[n, GUARD], guard)
      end
      {% for op in [:shift_left, :shift_right] %}
        want = Slice(UInt32).new(n)
        SIMD.{{op.id}}(want, a, counts, backend: SIMD::Backend::Scalar)
        d, buf, guard = with_dst(UInt32, n)
        SIMD.{{op.id}}(d, a, counts, backend: BK)
        @@checks += 1
        fail("{{op.id}} counts n=#{n}") unless eq?(d, want) && eq?(buf[n, GUARD], guard)
        aa = a.dup
        SIMD.{{op.id}}(aa, aa, counts, backend: BK)
        @@checks += 1
        fail("{{op.id}} counts n=#{n} alias") unless eq?(aa, want)
      {% end %}
      want = Slice(Int32).new(n)
      SIMD.shift_right_arithmetic(want, s32, counts, backend: SIMD::Backend::Scalar)
      d, buf, guard = with_dst(Int32, n)
      SIMD.shift_right_arithmetic(d, s32, counts, backend: BK)
      @@checks += 1
      fail("shift_right_arithmetic counts n=#{n}") unless eq?(d, want) && eq?(buf[n, GUARD], guard)
    end
    # lookup16_zero and xor!
    LENS.each do |n|
      table = Bytes.new(16) { @@rng.rand(256).to_u8 }
      idx = Bytes.new(n) { @@rng.rand(4) == 0 ? @@rng.rand(256).to_u8 : @@rng.rand(16).to_u8 }
      want = Bytes.new(n)
      SIMD.lookup16_zero(want, table, idx, backend: SIMD::Backend::Scalar)
      d, buf, guard = with_dst(UInt8, n)
      SIMD.lookup16_zero(d, table, idx, backend: BK)
      @@checks += 1
      fail("lookup16_zero n=#{n}") unless d == want && buf[n, GUARD] == guard
      ii = idx.dup
      SIMD.lookup16_zero(ii, table, ii, backend: BK)
      fail("lookup16_zero n=#{n} alias") unless ii == want
      mask = @@rng.rand(256).to_u8
      x = Bytes.new(n + GUARD) { @@rng.rand(256).to_u8 }
      y = x.dup
      SIMD.xor!(x[0, n], mask, backend: BK)
      SIMD.xor!(y[0, n], mask, backend: SIMD::Backend::Scalar)
      @@checks += 1
      fail("xor! n=#{n}") unless x == y
    end
    puts "backend=#{BK} checks=#{@@checks} fail=#{@@fail}"
    exit 1 if @@fail > 0
  end
end

NeonFuzz.run
