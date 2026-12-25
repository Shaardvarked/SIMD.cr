# Line-oriented worker for pilot.py. Each invocation of a timed loop calls
# the real public API. All fixture setup, verification and I/O are untimed.
require "../../src/SIMD"
require "./comparison"
require "./arena"

module Pilot
  extend self

  def route(op, n)
    f = SIMD::CPU.features
    return "scalar" if n < 4
    if op == "add" && n >= 64 && SIMD::CPU.avx512_scans? && (SIMD::CPU.avx_vnni? || SIMD::CPU.avx512_fp16?)
      return "avx512"
    end
    return "avx2" if n >= 8 && f.avx2?
    return "sse41" if op == "mul" && SIMD::CPU.sse41?
    return "sse2" if f.sse2? && op != "clamp"
    return "neon" if f.neon? && op != "mul"
    "scalar"
  end

  def measure(op, dst, warm, inputs, expected, count, warmup, &)
    d = dst.data
    ptr = d.to_unsafe.as(Void*)
    w = warm.data
    warm_ptr = w.to_unsafe.as(Void*)
    saved = inputs.map(&.data.dup)
    events = SIMD::CPU.capture_dispatch { yield d }
    ran = route(op, d.size)
    want = SIMD::CPU::Dispatch::Event.new("SIMD.#{op}", d.size, SIMD::Backend::Auto, ran, nil)
    raise "dispatch #{events} != #{want}" unless events == [want]
    check(op, dst, inputs, saved, expected)
    # The warm-up uses the same inputs and a separate destination at the
    # same offset. Leave the timed destination poisoned until the clock starts.
    d.fill(typeof(d[0]).new(998))
    warmup.times do
      asm("" :: "r"(warm_ptr) : "memory" : "volatile")
      yield w
    end
    started = Time.instant
    count.times do
      asm("" :: "r"(ptr) : "memory" : "volatile")
      yield d
    end
    elapsed = (Time.instant - started).total_nanoseconds.to_i64
    check(op, dst, inputs, saved, expected)
    warm.check_guards
    puts "#{elapsed} #{count} #{ran}"
  end

  def check_inputs(inputs, saved)
    inputs.each_with_index do |buf, i|
      buf.check_guards
      raise "modified source" unless buf.data == saved[i]
    end
  end

  def check(op, dst, inputs, saved, expected)
    check_inputs(inputs, saved)
    dst.check_guards
    dst.data.each_with_index do |x, i|
      raise "wrong result at #{i}" unless Elementwise::Comparison.same?(op == "add" ? :add : :integer, x, expected[i])
    end
  end

  # Additional public omitted-Auto cases for the checked Scalar path.
  def mul(type : T.class, n, offset, count, warmup) forall T
    arena = Arena(T).new(n, 4)
    left, right = arena.buffer(0), arena.buffer(1)
    a, b = left.data, right.data
    expected = Slice(T).new(n) do |i|
      a[i] = T.new(i * 37 + 11)
      b[i] = T.new(i * 19 + 17)
      a[i] &* b[i]
    end
    measure("mul", arena.buffer(2, offset), arena.buffer(3, offset), {left, right}, expected, count, warmup) do |d|
      SIMD.mul(d, a, b)
    end
  end

  def clamp(n, offset, count, warmup)
    arena = Arena(Int32).new(n, 5)
    values, low, high = arena.buffer(0), arena.buffer(1), arena.buffer(2)
    a, b, c = values.data, low.data, high.data
    # Reproducible mix of values below, within and above varying bounds.
    seed = 42_u32
    expected = Slice(Int32).new(n) do |i|
      seed = seed &* 1664525_u32 &+ 1013904223_u32
      a[i] = (seed >> 22).to_i - 512
      b[i] = (seed & 127).to_i - 234
      c[i] = b[i] + 340
      a[i].clamp(b[i], c[i])
    end
    measure("clamp", arena.buffer(3, offset), arena.buffer(4, offset), {values, low, high}, expected, count, warmup) do |d|
      SIMD.clamp(d, a, b, c)
    end
  end

  # Specialize the call form outside the timed loop. Use #139's inputs.
  {% for runtime in [false, true] %}
    @[NoInline]
    def select_bits_{{runtime.id}}(op, n, offset, count, warmup, backend)
        arena = Arena(UInt32).new(n, 5)
        mask = arena.buffer(0)
        left = arena.buffer(1)
        right = arena.buffer(2)
        dst = arena.buffer(3, offset)
        m, a, b = mask.data, left.data, right.data
        expected = Slice(UInt32).new(n) do |i|
          m[i] = (i &* 37 &+ 11).to_u32!
          a[i] = (i % 64).to_u32!
          b[i] = (i % 64 + 63).to_u32!
          (m[i] & a[i]) | (~m[i] & b[i])
        end
        measure(op, dst, arena.buffer(4, offset), {mask, left, right}, expected, count, warmup) do |d|
          {% if runtime %}
            SIMD.select_bits(d, m, a, b, backend: backend)
          {% else %}
            SIMD.select_bits(d, m, a, b)
          {% end %}
        end
    end

    @[NoInline]
    def add_{{runtime.id}}(op, n, offset, count, warmup, backend)
        arena = Arena(Float32).new(n, 4)
        left = arena.buffer(0)
        right = arena.buffer(1)
        dst = arena.buffer(2, offset)
        a, b = left.data, right.data
        expected = Slice(Float32).new(n) do |i|
          a[i] = (i &* 37 &+ 11).to_f32
          b[i] = (i &* 91 &+ 200).to_f32
          a[i] + b[i]
        end
        measure(op, dst, arena.buffer(3, offset), {left, right}, expected, count, warmup) do |d|
          {% if runtime %}
            SIMD.add(d, a, b, backend: backend)
          {% else %}
            SIMD.add(d, a, b)
          {% end %}
        end
    end

    @[NoInline]
    def run_{{runtime.id}}(op, n, offset, count, warmup, backend)
      if op == "add"
        add_{{runtime.id}}(op, n, offset, count, warmup, backend)
      elsif op == "select_bits"
        select_bits_{{runtime.id}}(op, n, offset, count, warmup, backend)
      {% unless runtime %}
        elsif op == "mul_u32"
          mul(UInt32, n, offset, count, warmup)
        elsif op == "mul_i32"
          mul(Int32, n, offset, count, warmup)
        elsif op == "clamp"
          clamp(n, offset, count, warmup)
      {% end %}
      else
        raise "unknown operation"
      end
    end
  {% end %}

  def serve
    raise "disable dispatch logging" if SIMD::CPU.trace?
    backend = SIMD::Backend.parse(ARGV[0])
    ticks = Array(Int64).new(10001) do
      t = Time.instant
      (Time.instant - t).total_nanoseconds.to_i64
    end
    puts "#{ticks.sort![5000]} #{ticks.select(&.positive?).min} #{ticks.sum / ticks.size}"
    STDOUT.flush
    while command = gets
      op, length, displacement, form, reps, warm = command.split
      warmup = warm.to_i
      n, offset, count = length.to_i, displacement.to_i, reps.to_i
      raise "invalid grid" unless {0, 8}.includes?(offset) && 1 <= n <= 16384 && count > 0 && warmup > 0
      case form
      when "default" then run_false(op, n, offset, count, warmup, backend)
      when "runtime" then run_true(op, n, offset, count, warmup, backend)
      else                raise "unknown backend form"
      end
      STDOUT.flush
    end
  end
end

Pilot.serve
