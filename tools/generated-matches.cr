# Times generated integer graphs that end in first_match, any_match or
# all_match, each from four places in its cache line. Prints the best of
# several runs per case; tools/compare-generated-matches.py compares trees.
require "../src/SIMD"
require "../src/SIMD/compiler"

module K
  {% for t in %w(UInt8 Int16 Int32) %}
    {% s = t.downcase.id %}
    SIMD::Kernel::Compiler.compile_family :first_{{s}}, params: {input: Slice({{t.id}}), v: {{t.id}}} { first_match(load(:input) == :v) }
    SIMD::Kernel::Compiler.compile_family :any_{{s}}, params: {input: Slice({{t.id}}), v: {{t.id}}} { any_match(load(:input) == :v) }
    SIMD::Kernel::Compiler.compile_family :all_{{s}}, params: {input: Slice({{t.id}}), v: {{t.id}}} { all_match(load(:input) == :v) }
  {% end %}
end

module Run
  class_property sink = 0_i64
end

{% if flag?(:x86_64) %}
  BACKENDS = [SIMD::Backend::Auto, SIMD::Backend::SSE2, SIMD::Backend::AVX2]
{% else %}
  BACKENDS = [SIMD::Backend::Auto]
{% end %}

{% for t in %w(UInt8 Int16 Int32) %}
  {% s = t.downcase.id %}
  {% for op in %w(first any all) %}
    {% for off in 0..3 %}
      @[NoInline]
      def {{op.id}}_{{s}}_{{off}}(z : Slice({{t.id}}), v : {{t.id}}, be : SIMD::Backend, count : Int32) : Nil
        {% if off > 0 %}asm("{{(["nop"] * (off * (flag?(:x86_64) ? 16 : 4))).join("\n").id}}" :::: "volatile"){% end %}
        r = 0_i64
        count.times { r &+= {% if op == "first" %}(K.first_{{s}}(z, v, backend: be) || -1){% else %}(K.{{op.id}}_{{s}}(z, v, backend: be) ? 1 : 0){% end %} }
        Run.sink &+= r
      end

      # As most callers write it, without a backend.
      @[NoInline]
      def {{op.id}}_{{s}}_plain_{{off}}(z : Slice({{t.id}}), v : {{t.id}}, count : Int32) : Nil
        {% if off > 0 %}asm("{{(["nop"] * (off * (flag?(:x86_64) ? 16 : 4))).join("\n").id}}" :::: "volatile"){% end %}
        r = 0_i64
        count.times { r &+= {% if op == "first" %}(K.first_{{s}}(z, v) || -1){% else %}(K.{{op.id}}_{{s}}(z, v) ? 1 : 0){% end %} }
        Run.sink &+= r
      end
    {% end %}

    def run_{{op.id}}_{{s}}(be, label, z : Slice({{t.id}}), v : {{t.id}})
      count = Math.max(4, 40_000 // (Math.min(z.bytesize, label.starts_with?("hit") ? 64 : Int32::MAX) // 32 + 4))
      times = StaticArray(Float64, 4).new(Float64::MAX)
      9.times do
        {% for off in 0..3 %}
          t = Time.instant
          {{op.id}}_{{s}}_{{off}}(z, v, be, count)
          times[{{off}}] = Math.min(times[{{off}}], (Time.instant - t).total_nanoseconds / count)
        {% end %}
      end
      puts "#{be} {{op.id}} {{t.id}} #{label} #{times.to_a.sort.map(&.round(2)).join(" ")}"
      return unless be.auto?
      times = StaticArray(Float64, 4).new(Float64::MAX)
      9.times do
        {% for off in 0..3 %}
          t = Time.instant
          {{op.id}}_{{s}}_plain_{{off}}(z, v, count)
          times[{{off}}] = Math.min(times[{{off}}], (Time.instant - t).total_nanoseconds / count)
        {% end %}
      end
      puts "Default {{op.id}} {{t.id}} #{label} #{times.to_a.sort.map(&.round(2)).join(" ")}"
    end
  {% end %}
{% end %}

BACKENDS.each do |be|
  next unless be.auto? || SIMD::CPU.supported?(be)
  {% for t in %w(UInt8 Int16 Int32) %}
    {% s = t.downcase.id %}
    {% size = {"UInt8" => 1, "Int16" => 2, "Int32" => 4}[t] %}
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 23, 31, 32, 33, 47, 48, 63, 64, 65, 95, 127, 128, 129, 255, 256, 1024, 4096, 65536].each do |n|
      z = Slice({{t.id}}).new(n, {{t.id}}.new(3))
      STDERR.puts "ADDRESS #{be} {{t.id}} 0x#{z.to_unsafe.address.to_s(16)}" if n == 65536
      run_first_{{s}}(be, "none:#{n}", z, {{t.id}}.new(5))
      run_any_{{s}}(be, "none:#{n}", z, {{t.id}}.new(5))
      run_all_{{s}}(be, "none:#{n}", z, {{t.id}}.new(3))
    end
    [{4, 0}, {4, 3}, {6, 1}, {6, 4}, {8, 0}, {8, 2}, {8, 6}, {12, 0}, {12, 1}, {12, 6}, {12, 10}, {64, 50}, {1024, 50}, {1024, 700}, {(1 << 20) // {{size}}, 50}].each do |n, at|
      z = Slice({{t.id}}).new(n, {{t.id}}.new(3))
      z[at] = {{t.id}}.new(5)
      run_first_{{s}}(be, "hit:#{n}@#{at}", z, {{t.id}}.new(5))
      run_any_{{s}}(be, "hit:#{n}@#{at}", z, {{t.id}}.new(5))
      run_all_{{s}}(be, "hit:#{n}@#{at}", z, {{t.id}}.new(3))
    end
  {% end %}
end
z = Bytes.new(1 << 20, 3_u8)
z[50] = 5_u8
best = Float64::MAX
9.times { t = Time.instant; 2000.times { Run.sink &+= SIMD.find_byte(z, 5_u8) || -1 }; best = Math.min(best, (Time.instant - t).total_nanoseconds / 2000) }
puts "Auto find_byte UInt8 hit:1048576@50 #{best.round(2)} #{best.round(2)} #{best.round(2)} #{best.round(2)}"
STDERR.puts Run.sink
