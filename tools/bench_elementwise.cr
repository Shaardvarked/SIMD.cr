# Times one call of each of eleven elementwise operations, the way a program
# calls them, from 4 to 16,384 elements: the dispatch counts as much as the
# kernel at the shorter lengths. Each is checked against a scalar loop first.
#
#   crystal run --release tools/bench_elementwise.cr
#   BACKEND=AVX2 LENS=8,64,1024 crystal run --release tools/bench_elementwise.cr
#
# Prints one line per length: n, then ns per call of each operation in the
# order of the header line.
require "../src/simd"

module ElementwiseBench
  BACKEND = SIMD::Backend.parse(ENV["BACKEND"]? || "Auto")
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

  # One method per operation, so each keeps its own slice types.
  macro binary(name, type, conv, call, expect)
    def self.{{name.id}}(n : Int32) : Float64
      a = Slice({{type}}).new(n) { |i| (i &* 37 &+ 11).{{conv.id}} }
      b = Slice({{type}}).new(n) { |i| (i &* 91 &+ 200).{{conv.id}} }
      d = Slice({{type}}).new(n)
      SIMD.{{call.id}}(d, a, b, backend: BACKEND)
      check({{name.stringify}}, n, (0...n).all? { |i| d[i] == ({{expect}}) })
      time(n) { SIMD.{{call.id}}(d, a, b, backend: BACKEND) }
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

  def self.run : Nil
    puts "n add_f32 mul_f32 add_f64 add_u8 add_u16 add_u32 sub_i64 bit_xor_u32 min_u8 add_saturating_u8 greater_mask_u16"
    LENS.each do |n|
      row = [add_f32(n), mul_f32(n), add_f64(n), add_u8(n), add_u16(n), add_u32(n), sub_i64(n),
             bit_xor_u32(n), min_u8(n), add_saturating_u8(n), greater_mask_u16(n)]
      puts "#{n} #{row.map(&.round(2)).join(' ')}"
    end
  end
end

ElementwiseBench.run
