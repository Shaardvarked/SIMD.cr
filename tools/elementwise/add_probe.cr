# Worker for compare_add.py, using pilot.py's line protocol.
require "../../src/simd"
require "./arena"
require "./comparison"

module Addition
  extend self

  # Select the entry outside the clock. All four loops take the same slices.
  {% for entry in ["public", "scalar", "sse2", "avx2"] %}
    @[NoInline]
    def time_{{entry.id}}(d, a, b, count)
      ptr = d.to_unsafe.as(Void*)
      start = Time.instant
      count.times do
        asm("" :: "r"(ptr) : "memory" : "volatile")
        {% if entry == "public" %}
          SIMD.add(d, a, b)
        {% elsif entry == "scalar" %}
          SIMD::Scalar.add(d, a, b)
        {% elsif entry == "sse2" %}
          SIMD::X86::SSE2.add(d, a, b)
        {% else %}
          SIMD::X86::AVX2.add(d, a, b)
        {% end %}
      end
      (Time.instant - start).total_nanoseconds.to_i64
    end
  {% end %}

  def sample(type : T.class, n, offset, form, count, warm) forall T
    arena = Pilot::Arena(T).new(n, 3)
    left, right, dest = arena.buffer(0), arena.buffer(1), arena.buffer(2, offset)
    a, b, d = left.data, right.data, dest.data
    expected = Slice(T).new(n) do |i|
      {% if T == UInt8 %}
        a[i] = (37*i + 11).to_u8!
        b[i] = (94*i + 200).to_u8!
        ((131*i + 211) & 255).to_u8
      {% else %}
        a[i] = (37*i + 11).to_f32
        b[i] = (91*i + 200).to_f32
        (128*i + 211).to_f32
      {% end %}
    end
    before_a, before_b = a.dup, b.dup
    route = n < 16 // sizeof(T) ? "scalar" : (n < 32 // sizeof(T) ? "sse2" : "avx2")
    trace = SIMD::CPU.capture_dispatch { SIMD.add(d, a, b) }
    want = SIMD::CPU::DispatchEvent.new("SIMD.add", n, SIMD::Backend::Auto, route, nil)
    raise "unexpected dispatch #{trace}" unless trace == [want] && !SIMD::CPU.trace?
    raise "traced result" unless ElementwiseComparison.same_slice?(:add, d, expected)
    entry = form == "public" ? "public" : route
    elapsed = 0_i64
    {warm, count}.each do |reps|
      n.times { |i| d[i] = expected[i] == T.zero ? T.new(1) : T.zero }
      elapsed = case entry
                when "public" then time_public(d, a, b, reps)
                when "scalar" then time_scalar(d, a, b, reps)
                when "sse2"   then time_sse2(d, a, b, reps)
                when "avx2"   then time_avx2(d, a, b, reps)
                else               raise "entry"
                end
      raise "output" unless ElementwiseComparison.same_slice?(:add, d, expected)
      raise "input mutation" unless a == before_a && b == before_b
      left.check_guards
      right.check_guards
      dest.check_guards
    end
    puts "#{elapsed} #{count} #{route}"
  end
end

raise "require AVX2 and mask AVX-512" unless SIMD::CPU.features.avx2? && !SIMD::CPU.features.avx512?
raise "disable tracing" if SIMD::CPU.trace?
STDERR.puts "features: #{SIMD::CPU.features}"
steps = Array.new(10001) do
  t = Time.instant
  (Time.instant - t).total_nanoseconds.to_i64
end
STDOUT.sync = true
puts "#{steps.sort![5000]} #{steps.select(&.positive?).min} #{steps.sum / steps.size}"
while line = gets
  op, length, placement, form, reps, warm = line.split
  n, offset, count, warmup = length.to_i, placement.to_i, reps.to_i, warm.to_i
  raise "case" unless 1 <= n <= 16384 && {0, 8}.includes?(offset) && {"direct", "public"}.includes?(form) && count > 0 && warmup > 0
  case op
  when "u8"  then Addition.sample(UInt8, n, offset, form, count, warmup)
  when "f32" then Addition.sample(Float32, n, offset, form, count, warmup)
  else            raise "operation"
  end
end
