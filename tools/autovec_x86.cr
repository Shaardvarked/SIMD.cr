# Scratch (bench/ branch only): SIMD.* under Auto against plain Crystal pointer
# loops that LLVM vectorizes, compiled three ways: for the baseline target
# (SSE2), inside @[TargetFeature("+avx2")], and inside an AVX-512 one (run only
# where the CPU has it). Also the AVX2 pointer kernel called directly, for the
# call layer's cost. Every variant is checked against SIMD.* first.
# Prints per op and n the median over five interleaved rounds, ns per call.
require "../src/simd"

module AVX
  BUDGET = 4_000_000
  LENS   = [8, 16, 33, 100, 256, 1024, 4096, 16384]
  HAS512 = SIMD.supported_backends.includes?(SIMD::Backend::AVX512)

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

  macro op(name, type, gen_a, gen_b, simd_call, expr, kernel = nil)
    {% for v in [{"base", nil}, {"avx2", "+avx2"}, {"avx512", "+avx512f,+avx512bw,+avx512vl,+avx512dq"}] %}
      @[NoInline]
      {% if v[1] %}@[TargetFeature({{v[1]}})]{% end %}
      def self.{{name.id}}_{{v[0].id}}(d : Pointer({{type}}), pa : Pointer({{type}}), pb : Pointer({{type}}), n : Int32) : Nil
        i = 0
        while i < n
          x = pa[i]
          y = pb[i]
          d[i] = {{expr}}
          i &+= 1
        end
      end
    {% end %}

    def self.run_{{name.id}}
      LENS.each do |n|
        a = Slice({{type}}).new(n) { |i| {{gen_a}} }
        b = Slice({{type}}).new(n) { |i| {{gen_b}} }
        want = Slice({{type}}).new(n)
        {{simd_call.id}}(want, a, b)
        d = Slice({{type}}).new(n)
        variants = [:base, :avx2] of Symbol
        variants << :avx512 if HAS512
        {% for v in ["base", "avx2", "avx512"] %}
          if variants.includes?(:{{v.id}})
            d.fill({{type}}.zero)
            {{name.id}}_{{v.id}}(d.to_unsafe, a.to_unsafe, b.to_unsafe, n)
            n.times { |i| abort "{{name.id}} {{v.id}} differs at #{i} n=#{n}" unless d[i] == want[i] }
          end
        {% end %}
        r = Hash(String, Array(Float64)).new { |h, k| h[k] = [] of Float64 }
        5.times do
          r["simd"] << time(n) { {{simd_call.id}}(d, a, b) }
          {% if kernel %}
            r["kernel"] << time(n) { {{kernel.id}}(d.to_unsafe, a.to_unsafe, b.to_unsafe, n) }
          {% end %}
          r["base"] << time(n) { {{name.id}}_base(d.to_unsafe, a.to_unsafe, b.to_unsafe, n) }
          r["avx2"] << time(n) { {{name.id}}_avx2(d.to_unsafe, a.to_unsafe, b.to_unsafe, n) }
          r["avx512"] << time(n) { {{name.id}}_avx512(d.to_unsafe, a.to_unsafe, b.to_unsafe, n) } if HAS512
        end
        puts "{{name.id}} #{n} " + r.map { |k, v| "#{k}=#{v.sort[2].round(2)}" }.join(" ")
      end
    end
  end

  op add_f32, Float32, (i * 0.37_f32), (i * 1.5_f32 - 3), SIMD.add, x + y, SIMD::X86::AVX2.add_avx2
  op mul_f32, Float32, (i * 0.37_f32), (i * 1.5_f32 - 3), SIMD.mul, x * y, SIMD::X86::AVX2.mul_avx2
  op add_u8, UInt8, (i &* 37).to_u8!, (i &* 91 &+ 200).to_u8!, SIMD.add, x &+ y, SIMD::X86::AVX2.add_avx2
  op add_i32, Int32, i &* 37, i &* 91 &+ 200, SIMD.add, x &+ y, SIMD::X86::AVX2.add_avx2
  op mul_i16, Int16, (i &* 37).to_i16!, (i &* 91 &+ 200).to_i16!, SIMD.mul, x &* y, SIMD::X86::AVX2.mul_avx2
  op min_u8, UInt8, (i &* 37).to_u8!, (i &* 91 &+ 200).to_u8!, SIMD.min, (x < y ? x : y), SIMD::X86::AVX2.min_avx2
  op adds_u8, UInt8, (i &* 37).to_u8!, (i &* 91 &+ 200).to_u8!, SIMD.add_saturating, ((s = x &+ y) < x ? 255_u8 : s), SIMD::X86::AVX2.add_saturating_avx2
  op avg_u8, UInt8, (i &* 37).to_u8!, (i &* 91 &+ 200).to_u8!, SIMD.average_ceil, ((x.to_u16 + y.to_u16 + 1) >> 1).to_u8!
  op eqmask_u8, UInt8, (i % 7).to_u8, (i % 5).to_u8, SIMD.equal_mask, (x == y ? 255_u8 : 0_u8), SIMD::X86::AVX2.equal_mask_avx2
  op mul_i32, Int32, i &* 37, i &* 91 &+ 200, SIMD.mul, x &* y
end

puts "cpu: #{(File.read("/proc/cpuinfo") rescue "").lines.find(&.starts_with?("model name")).try(&.split(": ", 2)[1]?)}"
puts "avx512: #{AVX::HAS512}"
{% for name in %w(add_f32 mul_f32 add_u8 add_i32 mul_i16 min_u8 adds_u8 avg_u8 eqmask_u8 mul_i32) %}
  AVX.run_{{name.id}}
{% end %}
