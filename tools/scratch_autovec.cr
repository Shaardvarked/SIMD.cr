# Scratch: SIMD.* (Auto) against a plain Crystal pointer loop that LLVM is
# free to vectorize, same work, same buffers. ns per call, median of 7.
require "../src/simd"

module AV
  BUDGET = 4_000_000
  LENS   = (ENV["LENS"]? || "8,16,33,100,256,1024,4096,16384").split(',').map(&.to_i)

  def self.time(n, &) : Float64
    reps = Math.max(BUDGET // n, 64)
    yield
    s = Array(Float64).new(7) do
      t = Time.instant
      reps.times { yield }
      (Time.instant - t).total_nanoseconds / reps
    end
    s.sort[3]
  end

  macro case2(name, type, gen_a, gen_b, simd_call, loop_expr)
    def self.{{name.id}}(n) : {Float64, Float64}
      a = Slice({{type}}).new(n) { |i| {{gen_a}} }
      b = Slice({{type}}).new(n) { |i| {{gen_b}} }
      d1 = Slice({{type}}).new(n)
      d2 = Slice({{type}}).new(n)
      {{simd_call.id}}(d1, a, b)
      loop_{{name.id}}(d2.to_unsafe, a.to_unsafe, b.to_unsafe, n)
      n.times { |i| raise "{{name.id}} differs at #{i} (n=#{n}): #{d1[i]} vs #{d2[i]}" unless d1[i] == d2[i] || (d1[i].to_f.nan? && d2[i].to_f.nan?) }
      ts = time(n) { {{simd_call.id}}(d1, a, b) }
      tl = time(n) { loop_{{name.id}}(d2.to_unsafe, a.to_unsafe, b.to_unsafe, n) }
      {ts, tl}
    end

    @[NoInline]
    def self.loop_{{name.id}}(d : Pointer({{type}}), pa : Pointer({{type}}), pb : Pointer({{type}}), n : Int32) : Nil
      i = 0
      while i < n
        x = pa[i]
        y = pb[i]
        d[i] = {{loop_expr}}
        i &+= 1
      end
    end
  end

  case2 add_f32, Float32, (i * 0.37_f32), (i * 1.5_f32 - 3), SIMD.add, x + y
  case2 mul_f32, Float32, (i * 0.37_f32), (i * 1.5_f32 - 3), SIMD.mul, x * y
  case2 add_u8, UInt8, (i &* 37).to_u8!, (i &* 91 &+ 200).to_u8!, SIMD.add, x &+ y
  case2 add_i32, Int32, i &* 37, i &* 91 &+ 200, SIMD.add, x &+ y
  case2 mul_i16, Int16, (i &* 37).to_i16!, (i &* 91 &+ 200).to_i16!, SIMD.mul, x &* y
  case2 min_u8, UInt8, (i &* 37).to_u8!, (i &* 91 &+ 200).to_u8!, SIMD.min, (x < y ? x : y)
  case2 adds_u8, UInt8, (i &* 37).to_u8!, (i &* 91 &+ 200).to_u8!, SIMD.add_saturating, ((s = x &+ y) < x ? 255_u8 : s)
  case2 avg_u8, UInt8, (i &* 37).to_u8!, (i &* 91 &+ 200).to_u8!, SIMD.average_ceil, ((x.to_u16 + y.to_u16 + 1) >> 1).to_u8!
  case2 andnot_u64, UInt64, (i.to_u64 &* 0x9E3779B97F4A7C15), (i.to_u64 &* 0xC2B2AE3D27D4EB4F), SIMD.bit_andnot, (x & ~y)
  case2 eqmask_u8, UInt8, (i % 7).to_u8, (i % 5).to_u8, SIMD.equal_mask, (x == y ? 255_u8 : 0_u8)

  def self.run
    {% begin %}
    puts "n".ljust(12) + LENS.map { |n| n.to_s.rjust(18) }.join
    {% for name in %w(add_f32 mul_f32 add_u8 add_i32 mul_i16 min_u8 adds_u8 avg_u8 andnot_u64 eqmask_u8) %}
      cells = LENS.map do |n|
        ts, tl = {{name.id}}(n)
        "#{ts.round(1)}/#{tl.round(1)} #{(tl / ts).round(2)}x".rjust(18)
      end
      puts {{name}}.ljust(12) + cells.join
    {% end %}
    {% end %}
  end
end

puts "cells: SIMD ns / plain-loop ns, then plain/SIMD (above 1: SIMD faster)"
AV.run
