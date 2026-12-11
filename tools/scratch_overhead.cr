# Scratch: where SIMD.add(Float32)'s time goes on arm64. Per n, five rounds;
# each round times Auto, explicit NEON, the NEON pointer kernel directly, and
# a plain pointer loop; prints the median over rounds of each (ns per call).
require "../src/simd"

module OH
  BUDGET = 4_000_000

  def self.time(n, &) : Float64
    reps = Math.max(BUDGET // n, 64)
    yield
    s = Array(Float64).new(5) do
      t = Time.instant
      reps.times { yield }
      (Time.instant - t).total_nanoseconds / reps
    end
    s.sort[2]
  end

  @[NoInline]
  def self.plain(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    i = 0
    while i < n
      d[i] = a[i] + b[i]
      i &+= 1
    end
  end

  @[NoInline]
  def self.direct(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    SIMD::ARM::NEON.add_neon(d, a, b, n)
  end

  def self.run
    puts "n         auto   neon  kernel  plain   (ns per call, median of 5 rounds)"
    [4, 8, 16, 33, 100, 256, 1024, 4096, 16384].each do |n|
      a = Slice(Float32).new(n) { |i| i * 0.5_f32 }
      b = Slice(Float32).new(n) { |i| i * 0.25_f32 }
      d = Slice(Float32).new(n)
      r = Array(Array(Float64)).new(4) { [] of Float64 }
      5.times do
        r[0] << time(n) { SIMD.add(d, a, b) }
        r[1] << time(n) { SIMD.add(d, a, b, backend: SIMD::Backend::NEON) }
        r[2] << time(n) { direct(d.to_unsafe, a.to_unsafe, b.to_unsafe, n) }
        r[3] << time(n) { plain(d.to_unsafe, a.to_unsafe, b.to_unsafe, n) }
      end
      puts n.to_s.ljust(8) + r.map { |x| x.sort[2].round(2).to_s.rjust(7) }.join
    end
  end
end

OH.run
