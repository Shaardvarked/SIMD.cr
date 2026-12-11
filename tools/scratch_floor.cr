# Scratch: how low can the call layer go? A lean dispatcher for
# SIMD.add(Float32) that keeps the whole contract (equal lengths, read-only
# destination, partial overlap, explicit-backend validation first, tracing,
# Auto's short-input path) against today's SIMD.add and the bare NEON kernel.
# ns per call, median of 5 interleaved rounds.
require "../src/simd"

module Floor
  @[NoInline]
  def self.fail(msg : String) : NoReturn
    raise ArgumentError.new(msg)
  end

  @[NoInline]
  def self.validate_cold(d : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : NoReturn
    fail("length mismatch") unless d.size == a.size && a.size == b.size
    fail("destination slice is read-only") if d.read_only?
    fail("partial overlap with destination is not supported")
  end

  @[NoInline]
  def self.trace_cold(n : Int32, backend : SIMD::Backend, ran : String) : Nil
    SIMD::CPU.trace_dispatch("SIMD.add", n, backend, ran)
  end

  # True when the two regions overlap but do not start at the same address.
  @[AlwaysInline]
  def self.partial?(d : Pointer(Float32), a : Pointer(Float32), bytes : UInt64) : Bool
    delta = d.address &- a.address
    delta != 0 && bytes != 0 && (delta &+ bytes &- 1) < (bytes &* 2 &- 1)
  end

  @[AlwaysInline]
  def self.loop(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    i = 0
    while i < n
      d[i] = a[i] + b[i]
      i &+= 1
    end
  end

  @[AlwaysInline]
  def self.add(d : Slice(Float32), a : Slice(Float32), b : Slice(Float32), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    SIMD::CPU.validate!(backend) unless backend.auto?
    n = d.size
    bytes = n.to_u64 &* 4
    dp, ap, bp = d.to_unsafe, a.to_unsafe, b.to_unsafe
    if n != a.size || n != b.size || d.read_only? || partial?(dp, ap, bytes) || partial?(dp, bp, bytes)
      validate_cold(d, a, b)
    end
    if n < 4 && backend.auto?
      trace_cold(n, backend, "scalar") if SIMD::CPU.trace?
      loop(dp, ap, bp, n)
    else
      trace_cold(n, backend, "neon") if SIMD::CPU.trace?
      SIMD::ARM::NEON.add_neon(dp, ap, bp, n)
    end
  end
end

def time(n, &) : Float64
  reps = Math.max(4_000_000 // n, 64)
  yield
  s = Array(Float64).new(5) do
    t = Time.instant
    reps.times { yield }
    (Time.instant - t).total_nanoseconds / reps
  end
  s.sort[2]
end

# Correctness: same results, same errors.
a0 = Slice(Float32).new(37) { |i| i * 0.5_f32 }
b0 = Slice(Float32).new(37) { |i| 1.5_f32 - i }
d1 = Slice(Float32).new(37)
d2 = Slice(Float32).new(37)
SIMD.add(d1, a0, b0)
Floor.add(d2, a0, b0)
abort "results differ" unless d1 == d2
[{"length", -> { Floor.add(Slice(Float32).new(3), a0, b0) }},
 {"read-only", -> { Floor.add(Slice(Float32).new(37, read_only: true), a0, b0) }},
 {"overlap", -> { Floor.add(a0[1, 36], a0[0, 36], b0[0, 36]) }}].each do |label, call|
  begin
    call.call
    abort "#{label}: no error"
  rescue ArgumentError
  end
end
Floor.add(a0, a0, b0) # exact alias is allowed
Floor.add(Slice(Float32).new(0), a0[0, 0], b0[0, 0]) # empty, distinct pointers
Floor.add(a0[2, 4], a0[0, 4][4, 0].size == 0 ? a0[6, 4] : a0[6, 4], b0[0, 4]) # adjacent, no overlap

puts "n       today   lean   kernel   (today-kernel  lean-kernel, ns)"
[4, 8, 16, 33, 100, 256].each do |n|
  a = Slice(Float32).new(n) { |i| i * 0.5_f32 }
  b = Slice(Float32).new(n) { |i| i * 0.25_f32 }
  d = Slice(Float32).new(n)
  r = Array(Array(Float64)).new(3) { [] of Float64 }
  5.times do
    r[0] << time(n) { SIMD.add(d, a, b) }
    r[1] << time(n) { Floor.add(d, a, b) }
    r[2] << time(n) { SIMD::ARM::NEON.add_neon(d.to_unsafe, a.to_unsafe, b.to_unsafe, n) }
  end
  m = r.map { |x| x.sort[2] }
  puts "#{n.to_s.ljust(6)} #{m[0].round(2).to_s.rjust(6)} #{m[1].round(2).to_s.rjust(6)} #{m[2].round(2).to_s.rjust(7)}   #{(m[0] - m[2]).round(2).to_s.rjust(6)} #{(m[1] - m[2]).round(2).to_s.rjust(11)}"
end
