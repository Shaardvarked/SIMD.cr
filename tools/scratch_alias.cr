# Scratch: does LLVM's vectorized loop fall back to scalar code when the
# destination is an input (dst == a)? Plain pointer loop, distinct vs in-place,
# and the NEON kernel the same two ways. ns per call, median of 5 rounds.
require "../src/simd"

module AL
  @[NoInline]
  def self.plain(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    i = 0
    while i < n
      d[i] = a[i] + b[i]
      i &+= 1
    end
  end

  @[NoInline]
  def self.plain_u8(d : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), n : Int32) : Nil
    i = 0
    while i < n
      d[i] = a[i] &+ b[i]
      i &+= 1
    end
  end

  def self.time(n, &) : Float64
    reps = Math.max(4_000_000 // n, 64)
    yield
    s = Array(Float64).new(5) do
      t = Time.instant
      reps.times { yield }
      (Time.instant - t).total_nanoseconds / reps
    end
    s.sort[2]
  end

  def self.run
    puts "n       f32 distinct  f32 d==a  f32 d==b  | u8 distinct  u8 d==a | neon d==a  neon distinct"
    [16, 64, 256, 1024, 4096].each do |n|
      a = Slice(Float32).new(n) { |i| i * 0.5_f32 }
      b = Slice(Float32).new(n) { |i| 1.0_f32 }
      d = Slice(Float32).new(n)
      a8 = Slice(UInt8).new(n) { |i| i.to_u8! }
      b8 = Slice(UInt8).new(n) { 1_u8 }
      d8 = Slice(UInt8).new(n)
      r = Array(Array(Float64)).new(7) { [] of Float64 }
      5.times do
        r[0] << time(n) { plain(d.to_unsafe, a.to_unsafe, b.to_unsafe, n) }
        r[1] << time(n) { plain(a.to_unsafe, a.to_unsafe, b.to_unsafe, n) }
        r[2] << time(n) { plain(b.to_unsafe, a.to_unsafe, b.to_unsafe, n) }
        r[3] << time(n) { plain_u8(d8.to_unsafe, a8.to_unsafe, b8.to_unsafe, n) }
        r[4] << time(n) { plain_u8(a8.to_unsafe, a8.to_unsafe, b8.to_unsafe, n) }
        r[5] << time(n) { SIMD::ARM::NEON.add_neon(a.to_unsafe, a.to_unsafe, b.to_unsafe, n) }
        r[6] << time(n) { SIMD::ARM::NEON.add_neon(d.to_unsafe, a.to_unsafe, b.to_unsafe, n) }
      end
      puts n.to_s.ljust(8) + r.map { |x| x.sort[2].round(1).to_s.rjust(11) }.join
    end
  end
end

AL.run
