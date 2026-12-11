# C16 re-measured for r7 (finding X5.2, on top of X4.1).
# - r6's harness timed `Floor.add(d, a, b)` directly, but Crystal drops
#   @[NoInline]/@[AlwaysInline] on a method with keyword or default
#   arguments, and LLVM inlined the prototype into the timed loop and
#   hoisted its checks out of it. Here each prototype's body is a macro,
#   expanded into a positional @[NoInline] `add_auto(d, a, b)` with
#   `backend = Auto`, which is what the default-argument instantiation of
#   `add` is. The timing loop calls `add_auto`; check with objdump that each
#   timed loop holds a `bl` to its column's function.
# - Floor2 is the prototype with its traced path in one cold helper, reached
#   by `return traced(...) if CPU.trace?` (T5).
# - Columns: today's SIMD.add (default backend), today's SIMD.add with a
#   run-time `backend:` value (as tools/bench_elementwise.cr passes it),
#   Floor, Floor2, and the NEON kernel in its own @[NoInline] function.
# ns per call, median of 5 interleaved rounds.
require "../../src/simd"

module Floor
  @[NoInline]
  def self.fail(msg : String) : NoReturn
    raise ArgumentError.new(msg)
  end

  @[NoInline]
  def self.negative(n : Int32) : NoReturn
    fail("SIMD length must be non-negative (got #{n})")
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

  @[AlwaysInline]
  def self.partial?(d : Pointer(Float32), a : Pointer(Float32), bytes : UInt64) : Bool
    delta = d.address &- a.address
    delta != 0 && bytes != 0 && (delta &+ bytes &- 1) < (bytes &* 2 &- 1)
  end

  @[AlwaysInline]
  def self.loop(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    i = 0_i64
    while i < n
      (d + i).value = (a + i).value + (b + i).value
      i &+= 1
    end
  end

  macro add_body
    SIMD::CPU.validate!(backend) unless backend.auto?
    n = d.size
    negative(n) if n < 0
    bytes = n.to_u64! &* 4
    dp, ap, bp = d.to_unsafe, a.to_unsafe, b.to_unsafe
    if n != a.size || n != b.size || d.read_only? || partial?(dp, ap, bytes) || partial?(dp, bp, bytes)
      validate_cold(d, a, b)
    end
    if backend.scalar?
      trace_cold(n, backend, "scalar") if SIMD::CPU.trace?
      SIMD::Scalar.add(d, a, b)
    elsif backend.auto? && (n < 4 || !SIMD::CPU::FEATURES.neon?)
      trace_cold(n, backend, "loop_baseline") if SIMD::CPU.trace?
      loop(dp, ap, bp, n)
    else
      trace_cold(n, backend, "neon") if SIMD::CPU.trace?
      SIMD::ARM::NEON.add_neon(dp, ap, bp, n)
    end
  end

  @[AlwaysInline]
  def self.add(d : Slice(Float32), a : Slice(Float32), b : Slice(Float32), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    add_body
  end

  @[NoInline]
  def self.add_auto(d : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    backend = SIMD::Backend::Auto
    add_body
  end
end

module Floor2
  @[NoInline]
  def self.fail(msg : String) : NoReturn
    raise ArgumentError.new(msg)
  end

  @[NoInline]
  def self.negative(n : Int32) : NoReturn
    fail("SIMD length must be non-negative (got #{n})")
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

  @[AlwaysInline]
  def self.partial?(d : Pointer(Float32), a : Pointer(Float32), bytes : UInt64) : Bool
    delta = d.address &- a.address
    delta != 0 && bytes != 0 && (delta &+ bytes &- 1) < (bytes &* 2 &- 1)
  end

  @[AlwaysInline]
  def self.loop(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    i = 0_i64
    while i < n
      (d + i).value = (a + i).value + (b + i).value
      i &+= 1
    end
  end

  macro add_body
    SIMD::CPU.validate!(backend) unless backend.auto?
    n = d.size
    negative(n) if n < 0
    bytes = n.to_u64! &* 4
    dp, ap, bp = d.to_unsafe, a.to_unsafe, b.to_unsafe
    if n != a.size || n != b.size || d.read_only? || partial?(dp, ap, bytes) || partial?(dp, bp, bytes)
      validate_cold(d, a, b)
    end
    return traced(d, a, b, backend, n) if SIMD::CPU.trace?
    if backend.scalar?
      SIMD::Scalar.add(d, a, b)
    elsif backend.auto? && (n < 4 || !SIMD::CPU::FEATURES.neon?)
      loop(dp, ap, bp, n)
    else
      SIMD::ARM::NEON.add_neon(dp, ap, bp, n)
    end
  end

  @[AlwaysInline]
  def self.add(d : Slice(Float32), a : Slice(Float32), b : Slice(Float32), *, backend : SIMD::Backend = SIMD::Backend::Auto) : Nil
    add_body
  end

  @[NoInline]
  def self.add_auto(d : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    backend = SIMD::Backend::Auto
    add_body
  end

  # Cold: trace, then run the same selection.
  @[NoInline]
  def self.traced(d : Slice(Float32), a : Slice(Float32), b : Slice(Float32), backend : SIMD::Backend, n : Int32) : Nil
    dp, ap, bp = d.to_unsafe, a.to_unsafe, b.to_unsafe
    if backend.scalar?
      SIMD::CPU.trace_dispatch("SIMD.add", n, backend, "scalar")
      SIMD::Scalar.add(d, a, b)
    elsif backend.auto? && (n < 4 || !SIMD::CPU::FEATURES.neon?)
      SIMD::CPU.trace_dispatch("SIMD.add", n, backend, "loop_baseline")
      loop(dp, ap, bp, n)
    else
      SIMD::CPU.trace_dispatch("SIMD.add", n, backend, "neon")
      SIMD::ARM::NEON.add_neon(dp, ap, bp, n)
    end
  end
end

@[NoInline]
def kern(d : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
  SIMD::ARM::NEON.add_neon(d.to_unsafe, a.to_unsafe, b.to_unsafe, d.size)
end

RT = SIMD::Backend.parse(ENV["RT_BACKEND"]? || "Auto")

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

# Contract checks.
a0 = Slice(Float32).new(37) { |i| i * 0.5_f32 }
b0 = Slice(Float32).new(37) { |i| 1.5_f32 - i }
d1 = Slice(Float32).new(37)
d2 = Slice(Float32).new(37)
SIMD.add(d1, a0, b0)
Floor.add(d2, a0, b0)
abort "results differ" unless d1 == d2
neg = Slice(Float32).new(Pointer(Float32).new(0x1000_u64), -1)
[{"negative", /non-negative/, -> { Floor.add(neg, neg, neg) }},
 {"length", /length mismatch/, -> { Floor.add(Slice(Float32).new(3), a0, b0) }},
 {"read-only", /read-only/, -> { Floor.add(Slice(Float32).new(37, read_only: true), a0, b0) }},
 {"overlap", /partial overlap/, -> { Floor.add(a0[1, 36], a0[0, 36], b0[0, 36]) }}].each do |label, pattern, call|
  begin
    call.call
    abort "#{label}: no error"
  rescue e : ArgumentError
    abort "#{label}: wrong message #{e.message}" unless e.message.to_s =~ pattern
  end
end
ran = SIMD::CPU.capture_dispatch { Floor.add(d2, a0, b0, backend: SIMD::Backend::Scalar) }.map(&.ran)
abort "explicit Scalar ran #{ran}" unless ran == ["scalar"]
Floor.add(a0, a0, b0)
auto_ran = SIMD::CPU.capture_dispatch { Floor.add(d2, a0, b0) }.map(&.ran)
today_ran = SIMD::CPU.capture_dispatch { SIMD.add(d1, a0, b0) }.map(&.ran)
puts "features=#{SIMD::CPU::FEATURES} SIMD.add ran=#{today_ran} Floor.add ran=#{auto_ran}"
exit 0 if ENV["SIMD_DISABLE_FEATURES"]?
Floor.add(Slice(Float32).new(0), a0[0, 0], b0[0, 0])
Floor.add(a0[2, 4], a0[6, 4], b0[0, 4])
puts "contract: ok"

# Floor2 keeps the contract too.
SIMD.add(d1, a0, b0)
Floor2.add(d2, a0, b0)
abort "floor2 results differ" unless d1 == d2
ran2 = SIMD::CPU.capture_dispatch { Floor2.add(d2, a0, b0, backend: SIMD::Backend::Scalar) }.map(&.ran)
abort "floor2 explicit Scalar ran #{ran2}" unless ran2 == ["scalar"]
ran2 = SIMD::CPU.capture_dispatch { Floor2.add(d2, a0, b0) }.map(&.ran)
abort "floor2 Auto ran #{ran2}" unless ran2 == ["neon"]
begin
  Floor2.add(neg, neg, neg)
  abort "floor2 negative: no error"
rescue e : ArgumentError
end

puts "n      today  today_rt  lean  lean2   kern | today-k rt-k  lean-k lean2-k (ns; positional @[NoInline] calls)"
[2, 4, 8, 16, 33, 100].each do |n|
  a = Slice(Float32).new(n) { |i| i * 0.5_f32 }
  b = Slice(Float32).new(n) { |i| i * 0.25_f32 }
  d = Slice(Float32).new(n)
  r = Array(Array(Float64)).new(5) { [] of Float64 }
  5.times do
    r[0] << time(n) { SIMD.add(d, a, b) }
    r[1] << time(n) { SIMD.add(d, a, b, backend: RT) }
    r[2] << time(n) { Floor.add_auto(d, a, b) }
    r[3] << time(n) { Floor2.add_auto(d, a, b) }
    r[4] << time(n) { kern(d, a, b) }
  end
  m = r.map { |x| x.sort[2] }
  cols = m.map { |v| v.round(2).to_s.rjust(6) }.join(" ")
  diffs = [0, 1, 2, 3].map { |c| (m[c] - m[4]).round(2).to_s.rjust(7) }.join(" ")
  puts "#{n.to_s.ljust(5)} #{cols} | #{diffs}"
end
