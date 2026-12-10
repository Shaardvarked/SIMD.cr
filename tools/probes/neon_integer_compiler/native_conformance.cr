# ARM conformance of the generated NEON integer ops and reductions in
# graphs.cr. Run on a real AArch64 machine (Linux or macOS):
#   crystal run --release tools/probes/neon_integer_compiler/native_conformance.cr
# Every family's NEON kernel and Auto must equal its plain-Crystal
# Scalar projection, and every reduction must also equal an independent
# oracle written here, for lengths 0-200 and larger sizes across vector
# blocks, offsets 0-3 and five value patterns. A store must leave the
# elements past the end of its destination untouched. On an x86 host this
# file is only cross-compiled: it proves codegen, not native correctness.
require "./graphs"

{% if flag?(:aarch64) %}
  module NeonIntCheck
    LENGTHS  = (0..200).to_a + [255, 256, 257, 1023, 1024, 1025, 4097, 65536, 65537]
    BACKENDS = [SIMD::Backend::Scalar, SIMD::Backend::NEON, SIMD::Backend::Auto]
    class_property checks = 0_i64

    def self.check(actual, expected, what : String) : Nil
      raise "ARM #{what}: got #{actual.inspect}, want #{expected.inspect}" unless actual == expected
      @@checks += 1
    end

    # 0 zero, 1 maximum, 2 alternating minimum/maximum, 3 pseudo-random, 4 ramp.
    def self.value(t : T.class, pattern : Int32, i : Int32, seed : Int32) : T forall T
      case pattern
      when 0 then T.zero
      when 1 then T::MAX
      when 2 then i.even? ? T::MIN : T::MAX
      when 3 then T.new!((i.to_u64 &* 0x9E3779B97F4A7C15_u64 &+ seed.to_u64 &* 0xBF58476D1CE4E5B9_u64) >> 29)
      else        T.new!(i &* 3 &+ seed)
      end
    end

    # A view at offset off into a buffer padded with the type's maximum.
    def self.view(t : T.class, n : Int32, off : Int32, pattern : Int32, seed : Int32) : Slice(T) forall T
      buffer = Slice(T).new(off + n + 40, T::MAX)
      n.times { |i| buffer[off + i] = value(T, pattern, i, seed) }
      buffer[off, n]
    end
  end

  {% for t in [{UInt8, "u8", UInt64, true, false}, {UInt16, "u16", UInt64, true, false}, {Int16, "i16", Int64, true, true},
               {UInt32, "u32", UInt64, false, false}, {Int32, "i32", Int64, false, true}] %}
    {% type = t[0] %}{% tag = t[1] %}{% wide = t[2] %}
    NeonIntCheck::LENGTHS.each do |n|
      4.times do |off|
        5.times do |pattern|
          a = NeonIntCheck.view({{type}}, n, off, pattern, 1)
          b = NeonIntCheck.view({{type}}, n, off, (pattern + 3) % 5, 7)
          lo = {{type}}.new!(NeonIntCheck.value({{type}}, 3, n, 5) // 2)
          # Midpoint of lo..MAX, computed in Int64: for a signed type with a
          # negative lo, MAX - lo exceeds the type and raises OverflowError.
          hi = {{type}}.new(lo.to_i64 + ({{type}}::MAX.to_i64 - lo.to_i64) // 2)
          oracle = {
            count: (0...n).count { |i| a[i] < b[i] },
            any:   (0...n).any? { |i| a[i] == b[i] },
            all:   (0...n).all? { |i| a[i] != b[i] },
            first: (0...n).index { |i| a[i] >= lo && a[i] <= hi },
            wrap:  (0...n).reduce({{type}}.zero) { |s, i| s &+ (a[i] &- b[i]) },
            widen: a.sum({{wide}}.zero) { |v| {{wide}}.new(v) },
            min:   n == 0 ? nil : (0...n).min_of { |i| a[i] &+ b[i] },
            max:   n == 0 ? nil : a.max,
            # Only the types with a dot_widen family (t[3]) check this oracle,
            # and only their sums fit the widened type; for 32-bit inputs two
            # products already overflow it.
            dot: {% if t[3] %}(0...n).sum({{wide}}.zero) { |i| {{wide}}.new(a[i]) &* {{wide}}.new(b[i]) }{% else %}nil{% end %},
          }
          NeonIntCheck::BACKENDS.each do |backend|
            next if backend.neon? && !SIMD::CPU.supported?(backend)
            where = "{{tag.id}} n=#{n} off=#{off} pattern=#{pattern} #{backend}"
            NeonIntCheck.check(NeonIntGraphs.count_{{tag.id}}(a, b, backend: backend), oracle[:count], "count #{where}")
            NeonIntCheck.check(NeonIntGraphs.any_{{tag.id}}(a, b, backend: backend), oracle[:any], "any #{where}")
            NeonIntCheck.check(NeonIntGraphs.all_{{tag.id}}(a, b, backend: backend), oracle[:all], "all #{where}")
            NeonIntCheck.check(NeonIntGraphs.first_{{tag.id}}(a, lo, hi, backend: backend), oracle[:first], "first #{where}")
            NeonIntCheck.check(NeonIntGraphs.wrap_{{tag.id}}(a, b, backend: backend), oracle[:wrap], "sum_wrap #{where}")
            NeonIntCheck.check(NeonIntGraphs.widen_{{tag.id}}(a, backend: backend), oracle[:widen], "sum_widen #{where}")
            NeonIntCheck.check(NeonIntGraphs.min_{{tag.id}}(a, b, backend: backend), oracle[:min], "min_reduce #{where}")
            NeonIntCheck.check(NeonIntGraphs.max_{{tag.id}}(a, backend: backend), oracle[:max], "max_reduce #{where}")
            {% if t[3] %}NeonIntCheck.check(NeonIntGraphs.dot_{{tag.id}}(a, b, backend: backend), oracle[:dot], "dot_widen #{where}"){% end %}
          end
          # Element-wise ops: NEON and Auto against the Scalar projection,
          # destinations padded past the end.
          want = Slice({{type}}).new(n + 8, {{type}}.new!(0x5A))
          {% if tag == "u16" %}
            NeonIntGraphs.ops_{{tag.id}}(want[0, n], a, b, backend: SIMD::Backend::Scalar)
          {% else %}
            NeonIntGraphs.ops_{{tag.id}}(want[0, n], a, b, lo, hi, backend: SIMD::Backend::Scalar)
          {% end %}
          [SIMD::Backend::NEON, SIMD::Backend::Auto].each do |backend|
            next if backend.neon? && !SIMD::CPU.supported?(backend)
            got = Slice({{type}}).new(n + 8, {{type}}.new!(0x5A))
            {% if tag == "u16" %}
              NeonIntGraphs.ops_{{tag.id}}(got[0, n], a, b, backend: backend)
            {% else %}
              NeonIntGraphs.ops_{{tag.id}}(got[0, n], a, b, lo, hi, backend: backend)
            {% end %}
            NeonIntCheck.check(got, want, "ops {{tag.id}} n=#{n} off=#{off} pattern=#{pattern} #{backend}")
          end
        end
      end
    end
  {% end %}
  puts "NEON INTEGER COMPILER ARM64 NATIVE CONFORMANCE PASS: #{NeonIntCheck.checks} checks; neon=#{SIMD::CPU.features.neon?}"
{% end %}
