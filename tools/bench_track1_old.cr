# Scratch: times one call of Track 1 operations whose x86 kernels still take
# slices and run one vector per asm statement, next to add_u8/add_f32 (already
# converted), so the cost per call can be compared. Each is checked against a
# scalar loop first.
#
#   BACKEND=AVX2 LENS=16,256,4096 crystal run --release tools/bench_track1_old.cr
require "../src/simd"

module OldShapeBench
  BACKEND = SIMD::Backend.parse(ENV["BACKEND"]? || "Auto")
  LENS    = (ENV["LENS"]? || "8,16,32,64,128,256,1024,4096,16384").split(',').map(&.to_i)
  BUDGET  = 2_000_000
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

  def self.same?(x : Float, y : Float) : Bool
    x == y || (x.nan? && y.nan?)
  end

  def self.same?(x, y) : Bool
    x == y
  end

  def self.check(name : String, n : Int32, ok : Bool) : Nil
    abort "#{name} at #{n} disagrees with the scalar loop" unless ok
  end

  macro binary(name, type, conv, call, expect)
    def self.{{name.id}}(n : Int32) : Float64
      a = Slice({{type}}).new(n) { |i| (i &* 37 &+ 11).{{conv.id}} }
      b = Slice({{type}}).new(n) { |i| (i &* 91 &+ 200).{{conv.id}} }
      d = Slice({{type}}).new(n)
      SIMD.{{call.id}}(d, a, b, backend: BACKEND)
      check({{name.stringify}}, n, (0...n).all? { |i| same?(d[i], ({{expect}})) })
      time(n) { SIMD.{{call.id}}(d, a, b, backend: BACKEND) }
    end
  end

  macro unary(name, type, conv, call, expect)
    def self.{{name.id}}(n : Int32) : Float64
      a = Slice({{type}}).new(n) { |i| (i &* 37 &- 500).{{conv.id}} }
      d = Slice({{type}}).new(n)
      SIMD.{{call.id}}(d, a, backend: BACKEND)
      check({{name.stringify}}, n, (0...n).all? { |i| same?(d[i], ({{expect}})) })
      time(n) { SIMD.{{call.id}}(d, a, backend: BACKEND) }
    end
  end

  binary add_u8, UInt8, to_u8!, add, a[i] &+ b[i]
  binary add_f32, Float32, to_f32, add, a[i] + b[i]
  binary min_num_f32, Float32, to_f32, min_num, Math.min(a[i], b[i])
  binary abs_diff_u8, UInt8, to_u8!, abs_diff, (a[i] > b[i] ? a[i] - b[i] : b[i] - a[i])
  binary average_ceil_u8, UInt8, to_u8!, average_ceil, ((a[i].to_u16 + b[i].to_u16 + 1) >> 1).to_u8
  binary equal_mask_u8, UInt8, to_u8!, equal_mask, a[i] == b[i] ? 0xFF_u8 : 0_u8
  binary not_equal_mask_u32, UInt32, to_u32!, not_equal_mask, a[i] != b[i] ? UInt32::MAX : 0_u32
  binary mul_high_i16, Int16, to_i16!, mul_high, ((a[i].to_i32 * b[i].to_i32) >> 16).to_i16!
  binary bit_andnot_u8, UInt8, to_u8!, bit_andnot, a[i] & ~b[i]
  binary min_u32, UInt32, to_u32!, min, Math.min(a[i], b[i])
  unary abs_bits_f32, Float32, to_f32, abs_bits, a[i].abs
  unary sqrt_f32, Float32, to_f32, sqrt, Math.sqrt(a[i])
  unary negate_wrapping_i32, Int32, to_i32!, negate_wrapping, 0 &- a[i]
  unary abs_wrapping_i16, Int16, to_i16!, abs_wrapping, a[i] < 0 ? 0_i16 &- a[i] : a[i]

  def self.run : Nil
    puts "n add_u8 add_f32 min_num_f32 abs_diff_u8 average_ceil_u8 equal_mask_u8 not_equal_mask_u32 mul_high_i16 bit_andnot_u8 min_u32 abs_bits_f32 sqrt_f32 negate_wrapping_i32 abs_wrapping_i16"
    LENS.each do |n|
      row = [add_u8(n), add_f32(n), min_num_f32(n), abs_diff_u8(n), average_ceil_u8(n), equal_mask_u8(n),
             not_equal_mask_u32(n), mul_high_i16(n), bit_andnot_u8(n), min_u32(n), abs_bits_f32(n),
             sqrt_f32(n), negate_wrapping_i32(n), abs_wrapping_i16(n)]
      puts "#{n} #{row.map(&.round(2)).join(' ')}"
    end
  end
end

OldShapeBench.run
