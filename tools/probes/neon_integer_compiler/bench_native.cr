# ARM benchmark of the generated NEON integer ops and reductions in graphs.cr.
# Run on a real AArch64 machine:
#   crystal run --release tools/probes/neon_integer_compiler/bench_native.cr
# Prints ns per call and the Scalar / NEON speedup of each family at
# several sizes. No numbers have been measured yet: there was no ARM host.
require "./graphs"

{% if flag?(:aarch64) %}
  module R54Bench
    SIZES = [64, 1024, 16384, 262144, 4194304]

    def self.time(n : Int32, &block : -> _) : Float64
      reps = Math.max(5, 50_000_000 // Math.max(n, 1))
      sink = block.call
      best = Float64::MAX
      3.times do
        start = Time.instant
        reps.times { sink = block.call }
        best = Math.min(best, (Time.instant - start).total_nanoseconds / reps)
      end
      raise "unreachable" if sink.is_a?(String)
      best
    end

    def self.row(name : String, n : Int32, scalar : Float64, neon : Float64) : Nil
      printf("%-12s %9d %12.1f %12.1f %7.2fx\n", name, n, scalar, neon, scalar / neon)
    end
  end

  printf("%-12s %9s %12s %12s %8s\n", "kernel", "n", "scalar ns", "neon ns", "speedup")
  {% for t in [{UInt8, "u8", true}, {UInt16, "u16", true}, {Int16, "i16", true}, {UInt32, "u32", false}, {Int32, "i32", false}] %}
    R54Bench::SIZES.each do |n|
      a = Slice({{t[0]}}).new(n) { |i| {{t[0]}}.new!(i &* 2654435761) }
      b = Slice({{t[0]}}).new(n) { |i| {{t[0]}}.new!(i &* 40503 &+ 17) }
      d = Slice({{t[0]}}).new(n)
      {% for k in ["count", "wrap", "min"] %}
        R54Bench.row("{{k.id}}_{{t[1].id}}", n,
          R54Bench.time(n) { R54Neon.{{k.id}}_{{t[1].id}}(a, b, backend: SIMD::Backend::Scalar) },
          R54Bench.time(n) { R54Neon.{{k.id}}_{{t[1].id}}(a, b, backend: SIMD::Backend::NEON) })
      {% end %}
      R54Bench.row("widen_{{t[1].id}}", n,
        R54Bench.time(n) { R54Neon.widen_{{t[1].id}}(a, backend: SIMD::Backend::Scalar) },
        R54Bench.time(n) { R54Neon.widen_{{t[1].id}}(a, backend: SIMD::Backend::NEON) })
      {% if t[2] %}
        R54Bench.row("dot_{{t[1].id}}", n,
          R54Bench.time(n) { R54Neon.dot_{{t[1].id}}(a, b, backend: SIMD::Backend::Scalar) },
          R54Bench.time(n) { R54Neon.dot_{{t[1].id}}(a, b, backend: SIMD::Backend::NEON) })
      {% end %}
      {% if t[1] == "u16" %}
        R54Bench.row("ops_u16", n,
          R54Bench.time(n) { R54Neon.ops_u16(d, a, b, backend: SIMD::Backend::Scalar) },
          R54Bench.time(n) { R54Neon.ops_u16(d, a, b, backend: SIMD::Backend::NEON) })
      {% else %}
        lo = {{t[0]}}.new!(10)
        hi = {{t[0]}}.new!(100)
        R54Bench.row("ops_{{t[1].id}}", n,
          R54Bench.time(n) { R54Neon.ops_{{t[1].id}}(d, a, b, lo, hi, backend: SIMD::Backend::Scalar) },
          R54Bench.time(n) { R54Neon.ops_{{t[1].id}}(d, a, b, lo, hi, backend: SIMD::Backend::NEON) })
      {% end %}
    end
  {% end %}
{% end %}
