require "../src/SIMD/half-precision"

# Times `SIMD::FP16.dot_f32`, `FP16.l2_squared_f32`, `BF16.dot_f32`,
# `BF16.l2_squared_f32`, `FP16.to_f32`, `FP16.from_f32` and `FP16.add` with
# `SIMD::Backend::Auto`, to compare half-float kernels across commits: build
# this at each, run the builds in turn, and divide.
#
#   crystal build --release tools/benchmark-half-precision.cr -o /tmp/bench_half_float
#   /tmp/bench_half_float
#
# Prints one line per length: the length, then ns per call (best of seven
# samples) for each operation in that order. Each result is checked first
# against a Float64 computation of the same values. Set LENS (for example
# "64,4096") to time other lengths.

module Benchmark::Precision::Half
  LENGTHS = (ENV["LENS"]? || "8,16,31,64,96,128,192,256,512,1024,4096,16384,65536").split(",").map(&.to_i)
  SINK    = [0.0_f32]

  def self.time(iters : Int32, & : ->) : Float64
    best = Float64::MAX
    7.times do
      start = Time.instant
      iters.times { yield }
      best = Math.min(best, (Time.instant - start).total_nanoseconds / iters)
    end
    best
  end

  def self.check(name : String, n : Int32, got : Float32, want : Float64) : Nil
    return if (got.to_f64 - want).abs <= 1e-4 * Math.max(1.0, want.abs)
    raise "#{name} at #{n}: got #{got}, the Float64 result is #{want}"
  end

  def self.run : Nil
    LENGTHS.each do |n|
      fa = Slice(Float32).new(n) { |i| (((i * 37 + 11) % 211) - 105).to_f32 / 64 }
      fb = Slice(Float32).new(n) { |i| (((i * 53 + 7) % 199) - 99).to_f32 / 64 }
      ha = Slice(UInt16).new(n)
      hb = Slice(UInt16).new(n)
      ba = Slice(UInt16).new(n)
      bb = Slice(UInt16).new(n)
      SIMD::FP16.from_f32(ha, fa)
      SIMD::FP16.from_f32(hb, fb)
      SIMD::BF16.from_f32(ba, fa)
      SIMD::BF16.from_f32(bb, fb)

      {ha, hb, ba, bb}.each_with_index do |h, k|
        n.times do |i|
          v = k < 2 ? SIMD::FP16.to_f32_scalar(h[i]) : SIMD::BF16.to_f32_scalar(h[i])
          raise "input #{k} at #{i} does not round-trip" unless v == (k.even? ? fa[i] : fb[i])
        end
      end
      dot = 0.0
      l2 = 0.0
      n.times do |i|
        dot += fa[i].to_f64 * fb[i].to_f64
        l2 += (fa[i].to_f64 - fb[i].to_f64) ** 2
      end
      check("FP16.dot_f32", n, SIMD::FP16.dot_f32(ha, hb), dot)
      check("FP16.l2_squared_f32", n, SIMD::FP16.l2_squared_f32(ha, hb), l2)
      check("BF16.dot_f32", n, SIMD::BF16.dot_f32(ba, bb), dot)
      check("BF16.l2_squared_f32", n, SIMD::BF16.l2_squared_f32(ba, bb), l2)
      wide = Slice(Float32).new(n)
      SIMD::FP16.to_f32(wide, ha)
      raise "FP16.to_f32 at #{n}" unless wide == fa
      back = Slice(UInt16).new(n)
      SIMD::FP16.from_f32(back, fa)
      raise "FP16.from_f32 at #{n}" unless back == ha
      sum = Slice(UInt16).new(n)
      SIMD::FP16.add(sum, ha, hb)
      n.times do |i|
        raise "FP16.add at #{n}, element #{i}" unless sum[i] == SIMD::FP16.from_f32_scalar(fa[i] + fb[i])
      end

      iters = Math.max(3, 20_000_000 // n)
      times = {
        time(iters) { SINK[0] += SIMD::FP16.dot_f32(ha, hb) },
        time(iters) { SINK[0] += SIMD::FP16.l2_squared_f32(ha, hb) },
        time(iters) { SINK[0] += SIMD::BF16.dot_f32(ba, bb) },
        time(iters) { SINK[0] += SIMD::BF16.l2_squared_f32(ba, bb) },
        time(iters) { SIMD::FP16.to_f32(wide, ha); SINK[0] += wide[0] },
        time(iters) { SIMD::FP16.from_f32(back, fa); SINK[0] += back[0] },
        time(iters) { SIMD::FP16.add(sum, ha, hb); SINK[0] += sum[0] },
      }
      puts "#{n} #{times.map(&.round(2)).join(" ")}"
    end
    STDERR.puts SINK[0]
  end
end

# Arm FP16 arithmetic. Run fresh processes with native arithmetic enabled
# and masked, reversing the order on alternate pairs.
#   ./bench_half_float --fma
#   SIMD_DISABLE_FEATURES=arm_fp16 ./bench_half_float --fma
#   ./bench_half_float --check-fma  # verify routes and results without timing
#   ./bench_half_float --binary
#   SIMD_DISABLE_FEATURES=arm_fp16 ./bench_half_float --binary
#   ./bench_half_float --check-binary
#
# Report the median of seven samples. Refill aliased inputs outside timing
# so a call never consumes the previous call's result.
module Benchmark::Precision::Half::Arithmetic
  private alias Buffer = Slice(UInt16)

  # Each batch calls one public operation without a timed case statement.
  {% for op in %w(add sub mul div) %}
    private record {{op.capitalize.id}}, dst : Buffer, a : Buffer, b : Buffer do
      @[AlwaysInline]
      def run(backend)
        SIMD::FP16.{{op.id}}(dst, a, b, backend: backend)
      end
    end
  {% end %}

  private record FMA, dst : Buffer, a : Buffer, b : Buffer, c : Buffer do
    @[AlwaysInline]
    def run(backend)
      SIMD::FP16.fma(dst, a, b, c, backend: backend)
    end
  end

  private def self.sample(calls, restore, backend, batches)
    elapsed = 0.0
    batches.times do
      calls.each { |call| call.dst.copy_from(restore) } if restore
      start = Time.instant
      calls.each { |call| call.run(backend) }
      elapsed += (Time.instant - start).total_nanoseconds
    end
    elapsed / (batches * calls.size)
  end

  private def self.compare(n, backend, layout, a, b, c, expected, time)
    # Each destination is distinct within a batch. Bound storage and work
    # at the small sizes where the cost per call is only a few nanoseconds.
    count = (65_536 // n).clamp(1, 256)
    restore = case layout
              when :a then a
              when :b then b
              when :c then c
              end
    calls = Array.new(count) do
      dst = restore.try(&.dup) || Buffer.new(n)
      FMA.new(dst, layout == :a ? dst : a, layout == :b ? dst : b, layout == :c ? dst : c)
    end

    suffix = backend.auto? && n < 8 ? "scalar" : (SIMD::CPU.arm_fp16? ? "fp16" : "neon")
    batches = (2_000_000 // n // count).clamp(5, 512)
    result = measure("FP16.fma", calls, restore, backend, suffix, expected, batches, time)
    puts "#{n}\t#{backend}\t#{layout}\t#{suffix}\t#{result}"
  end

  private def self.measure(op, calls, restore, backend, suffix, expected, batches, time)
    events = SIMD::CPU.capture_dispatch { calls.first.run(backend) }
    event = SIMD::CPU::Dispatch::Event.new(op, expected.size, backend, suffix, nil)
    raise "expected #{event}, got #{events}" unless events == [event]
    raise "wrong traced result" unless calls.first.dst == expected
    calls.first.dst.copy_from(restore) if restore
    calls.each { |call| call.run(backend) }
    raise "wrong warm-up result" unless calls.all? { |call| call.dst == expected }

    if time
      times = Array.new(7) { sample(calls, restore, backend, batches) }
      raise "wrong timed result" unless calls.all? { |call| call.dst == expected }
      times.sort![3].round(3).to_s
    else
      "checked"
    end
  end

  private def self.binary_suffix(backend, n)
    return "scalar" if backend.scalar? || (backend.auto? && n < 8)
    !backend.auto? && SIMD::CPU.arm_fp16? ? "fp16" : "neon"
  end

  def self.binary(time : Bool)
    lengths = (ENV["LENS"]? || "1,2,3,4,5,6,7,8,9,15,16,32,64,1024,1031,4096,65536").split(",").map(&.to_i)
    puts "op\tlength\tbackend\talias\tsuffix\tns_per_call"
    lengths.each do |n|
      abort "binary lengths must be positive" unless n > 0
      # Both inputs lie in [0.25, 2]. Division has no zeros or subnormals.
      rng = Random.new(34)
      a, b = Array.new(2) { Buffer.new(n) { rng.rand(0x3400..0x4000).to_u16 } }
      expected = Buffer.new(n)
      count = (65_536 // n).clamp(1, 256)
      batches = (400_000 // n // count).clamp(5, 128)
      {% for op in %w(add sub mul div) %}
        SIMD::FP16.{{op.id}}(expected, a, b, backend: SIMD::Backend::Scalar)
        {SIMD::Backend::Scalar, SIMD::Backend::NEON, SIMD::Backend::Auto}.each do |backend|
          suffix = binary_suffix(backend, n)
          {:disjoint, :a, :b}.each do |layout|
            restore = layout == :a ? a : (layout == :b ? b : nil)
            calls = Array.new(count) do
              dst = restore.try(&.dup) || Buffer.new(n)
              {{op.capitalize.id}}.new(dst, layout == :a ? dst : a, layout == :b ? dst : b)
            end
            result = measure("FP16.{{op.id}}", calls, restore, backend, suffix, expected, batches, time)
            puts "{{op.id}}\t#{n}\t#{backend}\t#{layout}\t#{suffix}\t#{result}"
          end
        end
      {% end %}
    end
  end

  def self.fma(time : Bool)
    lengths = (ENV["LENS"]? || "1,2,3,4,5,6,7,8,9,15,1024,1031").split(",").map(&.to_i)
    puts "length\tbackend\talias\tsuffix\tns_per_call"
    lengths.each do |n|
      abort "FMA lengths must be positive" unless n > 0
      rng = Random.new(34)
      a, b, c = Array.new(3) { Buffer.new(n) { rng.rand(0x3400..0x4000).to_u16 } }
      expected = Buffer.new(n)
      SIMD::FP16.fma(expected, a, b, c, backend: SIMD::Backend::Scalar)
      {SIMD::Backend::NEON, SIMD::Backend::Auto}.each do |backend|
        {:disjoint, :a, :b, :c}.each do |layout|
          compare(n, backend, layout, a, b, c, expected, time)
        end
      end
    end
  end
end

if ARGV.empty?
  Benchmark::Precision::Half.run
elsif ARGV.size == 1 && %w(--fma --check-fma --binary --check-binary).includes?(ARGV.first)
  abort "requires NEON" unless SIMD::CPU.supported?(SIMD::Backend::NEON)
  abort "unset SIMD_TRACE_DISPATCH" if SIMD::CPU.trace?
  if ARGV.first.ends_with?("binary")
    Benchmark::Precision::Half::Arithmetic.binary(time: ARGV.first == "--binary")
  else
    Benchmark::Precision::Half::Arithmetic.fma(time: ARGV.first == "--fma")
  end
else
  abort "usage: benchmark-half-precision [--fma|--check-fma|--binary|--check-binary]"
end
