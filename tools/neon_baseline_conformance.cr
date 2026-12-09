# Native AArch64 conformance for the existing *ordinary* require "simd"
# NEON baseline, separate from the opt-in generated compiler probes.
# A cross-compiled object is not native execution evidence.
require "../src/simd"

{% if flag?(:aarch64) %}
  module R15ManualNeonConformance
    SIZES = (0..35).to_a + [47, 48, 49, 63, 64, 65, 127, 128, 129, 257, 1023, 1024, 4097]
    @@checks = 0_i64

    def self.check(ok : Bool, label : String) : Nil
      raise "R15 manual NEON: #{label}" unless ok
      @@checks += 1
    end

    def self.run : Nil
      backends = [SIMD::Backend::Scalar, SIMD::Backend::Auto]
      backends << SIMD::Backend::NEON if SIMD::CPU.supported?(SIMD::Backend::NEON)
      SIZES.each do |n|
        4.times do |offset|
          3.times do |pattern|
            input = Bytes.new(n + offset + 3) do |i|
              case pattern
              when 0 then 0_u8
              when 1 then 255_u8
              else        ((i * 31 + n * 7 + 19) & 255).to_u8
              end
            end[offset, n]
            needle = (pattern == 1 ? 255 : 31).to_u8
            expected_first = input.index(needle)
            expected_count = input.count(needle)
            expected_high = input.index { |b| b >= 128_u8 }
            mask = 0xa9_u8
            lhs = Slice(Float32).new(n + offset + 3) { |i| ((i * 5 + 11) % 89).to_f32 }[offset, n]
            rhs = Slice(Float32).new(n + offset + 3) { |i| ((i * 7 + 3) % 37).to_f32 }[offset, n]
            original = input.dup
            backends.each do |backend|
              check(SIMD.find_byte(input, needle, backend: backend) == expected_first, "find/#{n}/#{offset}/#{backend}")
              check(SIMD.count_byte(input, needle, backend: backend) == expected_count, "count/#{n}/#{offset}/#{backend}")
              check(SIMD.first_non_ascii(input, backend: backend) == expected_high, "nonascii/#{n}/#{offset}/#{backend}")
              mutated = input.dup
              SIMD.xor!(mutated, mask, backend: backend)
              check(n.times.all? { |i| mutated[i] == (original[i] ^ mask) }, "xor/#{n}/#{offset}/#{backend}")
              sum = Slice(Float32).new(n, Float32::NAN)
              product = Slice(Float32).new(n, Float32::NAN)
              SIMD.add(sum, lhs, rhs, backend: backend)
              SIMD.mul(product, lhs, rhs, backend: backend)
              check(n.times.all? { |i| sum[i] == lhs[i] + rhs[i] }, "add/#{n}/#{offset}/#{backend}")
              check(n.times.all? { |i| product[i] == lhs[i] * rhs[i] }, "mul/#{n}/#{offset}/#{backend}")
              check(input == original, "input unchanged/#{n}/#{offset}/#{backend}")
            end
          end
        end
      end
      unless SIMD::CPU.supported?(SIMD::Backend::NEON)
        original = Bytes.new(20, 44_u8)
        begin
          SIMD.xor!(original, 13_u8, backend: SIMD::Backend::NEON)
          raise "explicit masked-off NEON unexpectedly succeeded"
        rescue ArgumentError
        end
        check(original.all? { |v| v == 44_u8 }, "masked-off NEON no writes")
      end
      puts "NEON BASELINE CONFORMANCE PASS: #{@@checks} independent scalar-grounded checks"
    end
  end

  R15ManualNeonConformance.run
{% end %}
