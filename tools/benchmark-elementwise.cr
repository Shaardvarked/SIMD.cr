# Times one call of each of a group of elementwise operations, the way a
# program calls them, from 4 to 16,384 elements: the dispatch counts as much
# as the kernel at the shorter lengths. Each is checked against a scalar loop
# first. GROUP=core (the default) has eleven operations; GROUP=more has the
# rest of Track 1's elementwise operations that run on `stream_loops`.
#
#   crystal run --release tools/benchmark-elementwise.cr
#   BACKEND=AVX2 LENS=8,64,1024 GROUP=more crystal run --release tools/benchmark-elementwise.cr
#
# OFFSET=k starts each destination k elements into its allocation, which
# moves it against the inputs: on Zen, some kernels' times at 1-4K elements
# depend on that placement.
#
# Prints one line per length: n, then ns per call of each operation in the
# order of the header line.
require "../src/SIMD"
require "./elementwise/comparison"

module Benchmark::Elementwise
  BACKEND = SIMD::Backend.parse(ENV["BACKEND"]? || "Auto")
  GROUP   = ENV["GROUP"]? || "core"
  OFFSET  = (ENV["OFFSET"]? || "0").to_i # destination offset, in elements
  LENS    = (ENV["LENS"]? || "4,8,16,32,64,128,256,1024,4096,16384").split(',').map(&.to_i)
  BUDGET  = 2_000_000 # elements per timed batch
  BATCHES =         7

  def self.time(n : Int32, & : ->) : Float64
    reps = Math.max(BUDGET // n, 32)
    yield
    samples = Array(Float64).new(BATCHES) do
      start = Time.instant
      reps.times { yield }
      (Time.instant - start).total_nanoseconds / reps
    end
    samples.sort[BATCHES // 2]
  end

  def self.check(name : String, n : Int32, ok : Bool) : Nil
    abort "#{name} at #{n} disagrees with the scalar loop" unless ok
  end

  # One method per operation, so each keeps its own slice types. `b_input`
  # replaces `b`'s values, as a function of `i`.
  # With no lane expression, use the Scalar implementation. In particular,
  # Math.min/max do not implement the signed-zero and NaN rules of SIMD.
  macro binary(name, type, conv, call, expect = nil, b_input = nil)
    def self.{{name.id}}(n : Int32) : Float64
      a = Slice({{type}}).new(n) { |i| (i &* 37 &+ 11).{{conv.id}} }
      b = Slice({{type}}).new(n) { |i| ({% if b_input %}{{b_input}}{% else %}i &* 91 &+ 200{% end %}).{{conv.id}} }
      d = Slice({{type}}).new(n + OFFSET)[OFFSET, n]
      {% if expect.is_a?(NilLiteral) %}
        expected = Slice({{type}}).new(n)
        SIMD::Scalar.{{call.id}}(expected, a, b)
      {% end %}
      SIMD.{{call.id}}(d, a, b, backend: BACKEND)
      {% unless expect.is_a?(NilLiteral) %}
        check({{name.stringify}}, n, (0...n).all? { |i| ::Elementwise::Comparison.same?(:{{call.id}}, d[i], ({{expect}})) })
      {% else %}
        check({{name.stringify}}, n, ::Elementwise::Comparison.same_slice?(:{{call.id}}, d, expected))
      {% end %}
      time(n) { SIMD.{{call.id}}(d, a, b, backend: BACKEND) }
    end
  end

  # `call` takes `d` and `a`, then `args`. `a`'s first 14 values are
  # negative unless `input` replaces them.
  macro unary(name, type, conv, call, expect, args = nil, input = nil)
    def self.{{name.id}}(n : Int32) : Float64
      a = Slice({{type}}).new(n) { |i| ({% if input %}{{input}}{% else %}i &* 37 &- 500{% end %}).{{conv.id}} }
      d = Slice({{type}}).new(n + OFFSET)[OFFSET, n]
      SIMD.{{call.id}}(d, a, {% if args %}{{args}}, {% end %}backend: BACKEND)
      check({{name.stringify}}, n, (0...n).all? { |i| ::Elementwise::Comparison.same?(:{{call.id}}, d[i], ({{expect}})) })
      time(n) { SIMD.{{call.id}}(d, a, {% if args %}{{args}}, {% end %}backend: BACKEND) }
    end
  end

  # `call` takes `d`, then `a`, `b` and `c`. `b <= c` in every lane, for
  # clamp, and both stay below 127, so they fit every 8-bit type.
  macro ternary(name, type, conv, call, expect)
    def self.{{name.id}}(n : Int32) : Float64
      a = Slice({{type}}).new(n) { |i| (i &* 37 &+ 11).{{conv.id}} }
      b = Slice({{type}}).new(n) { |i| (i % 64).{{conv.id}} }
      c = Slice({{type}}).new(n) { |i| (i % 64 + 63).{{conv.id}} }
      d = Slice({{type}}).new(n + OFFSET)[OFFSET, n]
      SIMD.{{call.id}}(d, a, b, c, backend: BACKEND)
      check({{name.stringify}}, n, (0...n).all? { |i| ::Elementwise::Comparison.same?(:{{call.id}}, d[i], ({{expect}})) })
      time(n) { SIMD.{{call.id}}(d, a, b, c, backend: BACKEND) }
    end
  end

  binary add_f32, Float32, to_f32, add, a[i] + b[i]
  binary mul_f32, Float32, to_f32, mul, a[i] * b[i]
  binary add_f64, Float64, to_f64, add, a[i] + b[i]
  binary add_u8, UInt8, to_u8!, add, a[i] &+ b[i]
  binary add_u16, UInt16, to_u16!, add, a[i] &+ b[i]
  binary add_u32, UInt32, to_u32!, add, a[i] &+ b[i]
  binary sub_i64, Int64, to_i64!, sub, a[i] &- b[i]
  binary bit_xor_u32, UInt32, to_u32!, bit_xor, a[i] ^ b[i]
  binary min_u8, UInt8, to_u8!, min, Math.min(a[i], b[i])
  binary add_saturating_u8, UInt8, to_u8!, add_saturating, (a[i].to_i32 + b[i].to_i32).clamp(0, 255).to_u8
  binary greater_mask_u16, UInt16, to_u16!, greater_mask, a[i] > b[i] ? UInt16::MAX : 0_u16

  binary min_num_f32, Float32, to_f32, min_num
  binary max_num_f64, Float64, to_f64, max_num
  binary abs_diff_u8, UInt8, to_u8!, abs_diff, (a[i] > b[i] ? a[i] - b[i] : b[i] - a[i])
  binary average_ceil_u8, UInt8, to_u8!, average_ceil, ((a[i].to_u16 + b[i].to_u16 + 1) >> 1).to_u8
  binary not_equal_mask_u32, UInt32, to_u32!, not_equal_mask, a[i] != b[i] ? UInt32::MAX : 0_u32
  binary less_equal_mask_i16, Int16, to_i16!, less_equal_mask, a[i] <= b[i] ? -1_i16 : 0_i16
  binary mul_high_i16, Int16, to_i16!, mul_high, ((a[i].to_i32 * b[i].to_i32) >> 16).to_i16!
  binary mul_u32, UInt32, to_u32!, mul, a[i] &* b[i]
  binary bit_andnot_u8, UInt8, to_u8!, bit_andnot, a[i] & ~b[i]
  binary min_u32, UInt32, to_u32!, min, Math.min(a[i], b[i])
  binary add_saturating_i32, Int32, to_i32!, add_saturating, (a[i].to_i64 + b[i].to_i64).clamp(Int32::MIN.to_i64, Int32::MAX.to_i64).to_i32
  # Counts 0-47: a third of them zero-fill.
  binary shift_left_var_u32, UInt32, to_u32!, shift_left, (b[i] < 32 ? a[i] << b[i] : 0_u32), (i &* 13 &+ 5) % 48
  unary abs_bits_f32, Float32, to_f32, abs_bits, a[i].abs
  unary negate_bits_f64, Float64, to_f64, negate_bits, -a[i]
  unary sqrt_f32, Float32, to_f32, sqrt, Math.sqrt(a[i]), input: i &* 37 &+ 11
  unary negate_wrapping_i32, Int32, to_i32!, negate_wrapping, 0 &- a[i]
  unary abs_wrapping_i16, Int16, to_i16!, abs_wrapping, a[i] < 0 ? 0_i16 &- a[i] : a[i]
  unary shift_left_u32, UInt32, to_u32!, shift_left, a[i] << 5, 5_u32
  ternary clamp_u8, UInt8, to_u8!, clamp, a[i].clamp(b[i], c[i])
  ternary select_bits_u32, UInt32, to_u32!, select_bits, (a[i] & b[i]) | (~a[i] & c[i])

  def self.run : Nil
    if GROUP == "more"
      puts "n min_num_f32 max_num_f64 abs_diff_u8 average_ceil_u8 not_equal_mask_u32 less_equal_mask_i16 mul_high_i16 mul_u32 bit_andnot_u8 min_u32 add_saturating_i32 shift_left_var_u32 abs_bits_f32 negate_bits_f64 sqrt_f32 negate_wrapping_i32 abs_wrapping_i16 shift_left_u32 clamp_u8 select_bits_u32"
      LENS.each do |n|
        row = [min_num_f32(n), max_num_f64(n), abs_diff_u8(n), average_ceil_u8(n), not_equal_mask_u32(n),
               less_equal_mask_i16(n), mul_high_i16(n), mul_u32(n), bit_andnot_u8(n), min_u32(n),
               add_saturating_i32(n), shift_left_var_u32(n), abs_bits_f32(n), negate_bits_f64(n), sqrt_f32(n),
               negate_wrapping_i32(n), abs_wrapping_i16(n), shift_left_u32(n), clamp_u8(n), select_bits_u32(n)]
        puts "#{n} #{row.map(&.round(2)).join(' ')}"
      end
      return
    end
    puts "n add_f32 mul_f32 add_f64 add_u8 add_u16 add_u32 sub_i64 bit_xor_u32 min_u8 add_saturating_u8 greater_mask_u16"
    LENS.each do |n|
      row = [add_f32(n), mul_f32(n), add_f64(n), add_u8(n), add_u16(n), add_u32(n), sub_i64(n),
             bit_xor_u32(n), min_u8(n), add_saturating_u8(n), greater_mask_u16(n)]
      puts "#{n} #{row.map(&.round(2)).join(' ')}"
    end
  end
end

Benchmark::Elementwise.run
