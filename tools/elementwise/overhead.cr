# Signed cost of the omitted-Auto call layer. See overhead.py for the
# paired schedule, assembly controls and aggregation across builds.
require "../../src/simd"
require "./arena"

module Overhead
  extend self

  # Keep the same Slice ABI across all entry points. The positional
  # wrappers must inline their implementations or the assembly check fails.
  @[NoInline]
  def bare_add(d, a, b)
    i = 0_i64
    while i < d.size
      d.to_unsafe[i] = a.to_unsafe[i] + b.to_unsafe[i]
      i &+= 1
    end
  end

  @[NoInline]
  def bare_select_bits(d, m, a, b)
    i = 0_i64
    while i < d.size
      mask = m.to_unsafe[i]
      d.to_unsafe[i] = (mask & a.to_unsafe[i]) | (~mask & b.to_unsafe[i])
      i &+= 1
    end
  end

  {% for op, args in {"add" => %w(d a b), "select_bits" => %w(d m a b)} %}
    {% if flag?(:aarch64) %}
      {% backends = {"scalar" => SIMD::Scalar, "neon" => SIMD::ARM::NEON} %}
    {% elsif flag?(:x86_64) %}
      {% backends = {"scalar" => SIMD::Scalar, "sse2" => SIMD::X86::SSE2, "avx2" => SIMD::X86::AVX2} %}
    {% else %}
      {% raise "overhead requires AArch64 or x86-64" %}
    {% end %}

    {% if flag?(:x86_64) && op == "add" %}
      {% backends["avx512"] = SIMD::X86::AVX512 %}
    {% end %}
    {% for name, mod in backends %}
      @[NoInline]
      def {{name.id}}_{{op.id}}({{args.join(", ").id}})
        {% if name == "scalar" %}
          # Calling Scalar twice changes its inlining into select_bits.
          # Expand the same reference body as a standalone direct entry.
          {% expected = op == "add" ? "Slice(Float32)" : "Slice(UInt32)" %}
          {% methods = SIMD::Scalar.class.methods.select { |f| f.name == op } %}
          {% ref = methods.find { |f| f.args.first.restriction.stringify == expected } %}
          dst = d
          {% if op == "select_bits" %}mask = m{% end %}
          {{ref.body}}
        {% elsif op == "add" %}
          {{mod}}.{{op.id}}({{args.join(", ").id}})
        {% else %}
          {{mod}}.select_bits_bytes(d.to_unsafe.as(UInt8*), m.to_unsafe.as(UInt8*),
            a.to_unsafe.as(UInt8*), b.to_unsafe.as(UInt8*), d.size.to_i64 * 4)
        {% end %}
      end
    {% end %}

    @[NoInline]
    def public_{{op.id}}({{args.join(", ").id}})
      SIMD.{{op.id}}({{args.join(", ").id}})
    end

    # The choice and setup stay outside the timed loop.
    {% for entry in backends.keys + %w(bare public) %}
      @[NoInline]
      def time_{{entry.id}}_{{op.id}}(reps, {{args.join(", ").id}})
        start = Time.instant
        reps.times do
          {{entry.id}}_{{op.id}}({{args.join(", ").id}})
        end
        (Time.instant - start).total_nanoseconds.to_i64
      end
    {% end %}

    def measure_{{op.id}}(name, reps, {{args.join(", ").id}})
      case name
      when "public"
        time_public_{{op.id}}(reps, {{args.join(", ").id}})
      when "bare"
        time_bare_{{op.id}}(reps, {{args.join(", ").id}})
      {% unless flag?(:overhead_control) %}
        {% for entry in backends.keys %}
          when {{entry}}
            time_{{entry.id}}_{{op.id}}(reps, {{args.join(", ").id}})
        {% end %}
      {% end %}
      else
        raise "unsupported route #{name}"
      end
    end
  {% end %}

  # Match the pilot's input order, stride and destination residues.
  def buffer(arena, slot, offset = 0, &)
    buf = arena.buffer(slot, offset)
    buf.data.size.times { |i| buf.data[i] = yield i }
    buf
  end

  def compare(op, offset, d, inputs, expected, &sample_time : String, Int32 -> Int64)
    n = d.data.size
    before = inputs.map(&.data.dup)
    initial = d.data.dup
    sample = ->(side : String, reps : Int32) do
      d.data.copy_from(initial)
      ns = sample_time.call(side, reps)
      d.check_guards
      abort "output" unless d.data == expected
      inputs.each_with_index do |buf, j|
        buf.check_guards
        abort "mutation" unless buf.data == before[j]
      end
      ns
    end
    events = SIMD::CPU.capture_dispatch { sample.call("public", 1) }
    e = events.first
    abort "event" unless events.size == 1 && e.op == "SIMD.#{op}" && e.n == n && e.requested.auto? && e.done.nil?
    abort "tracing enabled" if SIMD::CPU.trace?
    refs = [] of String
    {% unless flag?(:overhead_control) %}
      refs << e.ran
    {% end %}
    refs << "bare" if n <= 16
    refs.each do |ref|
      sample.call(ref, 1)
      reps = 64
      loop do
        a = sample.call("public", reps)
        b = sample.call(ref, reps)
        break if a >= 200_000 && b >= 200_000
        reps *= 2
      end
      (n <= 16 ? [1, 2] : [1]).each do |scale|
        count = reps * scale
        %w(AB BA BA AB AB BA BA AB).each_with_index do |order, round|
          if order == "AB"
            public_ns = sample.call("public", count)
            ref_ns = sample.call(ref, count)
          else
            ref_ns = sample.call(ref, count)
            public_ns = sample.call("public", count)
          end
          abort "short bracket" if public_ns < 50_000 || ref_ns < 50_000
          puts "#{op},#{n},#{offset},#{e.ran},#{ref},#{scale},#{round},#{order},#{count},#{public_ns},#{ref_ns}"
        end
      end
    end
  end

  def run(n, offset)
    floats = Pilot::Arena(Float32).new(n, 3)
    d = buffer(floats, 2, offset) { -1_f32 }
    a = buffer(floats, 0) { |i| (i &* 37 &+ 11).to_f32 }
    b = buffer(floats, 1) { |i| (i &* 91 &+ 200).to_f32 }
    expected = Slice(Float32).new(n) { |i| (128*i + 211).to_f32 }
    compare("add", offset, d, [a, b], expected) do |side, reps|
      measure_add(side, reps, d.data, a.data, b.data)
    end
    words = Pilot::Arena(UInt32).new(n, 4)
    u = buffer(words, 3, offset) { UInt32::MAX }
    m = buffer(words, 0) { |i| (i &* 37 &+ 11).to_u32! }
    x = buffer(words, 1) { |i| (i % 64).to_u32! }
    y = buffer(words, 2) { |i| (i % 64 + 63).to_u32! }
    bits = Slice(UInt32).new(n) { |i| y.data[i] ^ ((x.data[i] ^ y.data[i]) & m.data[i]) }
    compare("select_bits", offset, u, [m, x, y], bits) do |side, reps|
      measure_select_bits(side, reps, u.data, m.data, x.data, y.data)
    end
  end
end

steps = Array.new(10_001) do
  t = Time.instant
  (Time.instant - t).total_nanoseconds.to_i64
end
steps.sort!
STDERR.puts "empty_ns=#{steps[steps.size // 2]} min_positive_ns=#{steps.find(&.positive?)}"

ARGV.each do |arg|
  n = arg.to_i
  [0, 8].each { |offset| Overhead.run(n, offset) }
end
