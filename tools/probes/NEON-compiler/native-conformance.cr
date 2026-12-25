# Executable on a real Linux/macOS AArch64 machine with Crystal installed.
# On x86 hosts, cross-compiling it proves codegen only, not native correctness.
require "./graphs"

{% if flag?(:aarch64) %}
  private def neon_check(actual, expected, what : String)
    raise "ARM #{what}: #{actual} != #{expected}" unless actual == expected
  end

  checks = 0_i64
  lengths = (0..35).to_a + [36, 47, 48, 49, 63, 64, 65, 127, 128, 129, 257, 1023, 1024, 1025, 4096, 4097, 65536]
  lengths.each do |n|
    4.times do |offset|
      4.times do |pattern|
        input = Bytes.new(n + offset + 5) do |i|
          case pattern
          when 0 then 0_u8
          when 1 then 255_u8
          when 2 then ((i * 107 + n) & 255).to_u8
          else        ((i * 43 + n * 11 + 7) & 255).to_u8
          end
        end[offset, n]
        yes = Bytes.new(n + offset + 5) { |i| ((i * 23 + 51) & 255).to_u8 }[offset, n]
        no = Bytes.new(n + offset + 5) { |i| ((i * 41 + 89) & 255).to_u8 }[offset, n]
        extra = Bytes.new(n + offset + 5) { |i| ((i * 31 + pattern * 47) & 255).to_u8 }[offset, n]
        words = Slice(UInt16).new(n + offset + 5) { |i| ((i * 1991 + 64000 + pattern) & 65535).to_u16 }[offset, n]
        word_yes = Slice(UInt16).new(n + offset + 5) { |i| ((i * 43 + 741) & 65535).to_u16 }[offset, n]
        word_no = Slice(UInt16).new(n, 10_u16)
        signed = Slice(Int16).new(n + offset + 5) { |i| ((i * 4057 + 9001 + pattern) & 65535).to_u16.unsafe_as(Int16) }[offset, n]
        signed_yes = Slice(Int16).new(n + offset + 5) { |i| ((i * 307 + 20001) & 65535).to_u16.unsafe_as(Int16) }[offset, n]
        signed_no = Slice(Int16).new(n, -13_i16)

        byte_expected = Bytes.new(n) { |i| input[i] >= 25 && input[i] <= 180 ? yes[i] : no[i] }
        first_byte = input.index { |v| v >= 25 && v <= 180 }
        mixed_expected = Bytes.new(n)
        first_mixed = nil.as(Int32?)
        input.each_with_index do |v, i|
          e = extra[i]
          merged = (((v &- e) ^ e) & v) | e
          good = (merged < v) || ((v == e) != (v > e))
          mixed_expected[i] = good ? yes[i] : no[i]
          first_mixed ||= i if good
        end
        word_expected = Slice(UInt16).new(n)
        first_word = nil.as(Int32?)
        words.each_with_index do |v, i|
          good = (v &+ word_yes[i]).in?(111_u16..34000_u16)
          word_expected[i] = good ? word_yes[i] : word_no[i]
          first_word ||= i if good
        end
        signed_expected = Slice(Int16).new(n)
        first_signed = nil.as(Int32?)
        signed.each_with_index do |v, i|
          y = signed_yes[i]
          added = ((v.to_i32 + y.to_i32) & 65535).to_u16.unsafe_as(Int16)
          good = (added >= -16000_i16 && added <= 16000_i16) || ((v < y) != (v > y))
          signed_expected[i] = good ? y : signed_no[i]
          first_signed ||= i if good
        end

        [SIMD::Backend::Scalar, SIMD::Backend::Auto, SIMD::Backend::NEON].each do |backend|
          next if backend.neon? && !SIMD::CPU.supported?(backend)
          byte_output = Bytes.new(n + 8, 0xa5_u8)[3, n]
          mixed_output = Bytes.new(n + 8, 0xa5_u8)[3, n]
          word_output = Slice(UInt16).new(n + 8, 4567_u16)[3, n]
          signed_output = Slice(Int16).new(n + 8, 4567_i16)[3, n]
          neon_check(SIMD::ARM::Family::Generated.neon_byte_union(byte_output, input, 25_u8, 180_u8, yes, no, backend: backend), first_byte, "byte first/#{n}/#{backend}")
          neon_check(byte_output, byte_expected, "byte values/#{n}/#{backend}")
          neon_check(SIMD::ARM::Family::Generated.neon_byte_mixed(mixed_output, input, extra, yes, no, backend: backend), first_mixed, "mixed first/#{n}/#{backend}")
          neon_check(mixed_output, mixed_expected, "mixed values/#{n}/#{backend}")
          neon_check(SIMD::ARM::Family::Generated.neon_word_arithmetic(word_output, words, 111_u16, 34000_u16, word_yes, word_no, backend: backend), first_word, "word first/#{n}/#{backend}")
          neon_check(word_output, word_expected, "word values/#{n}/#{backend}")
          neon_check(SIMD::ARM::Family::Generated.neon_signed_filter(signed_output, signed, -16000_i16, 16000_i16, signed_yes, signed_no, backend: backend), first_signed, "signed first/#{n}/#{backend}")
          neon_check(signed_output, signed_expected, "signed values/#{n}/#{backend}")
          checks += n.to_i64 * 4 + 4
        end
      end
    end
  end

  input = Bytes.new(65) { |i| (i * 43 & 255).to_u8 }
  yes = Bytes.new(65, 89_u8)
  no = Bytes.new(65, 17_u8)
  dest = Bytes.new(65, 33_u8)
  before = dest.dup
  begin
    SIMD::ARM::Family::Generated.neon_byte_union(dest[0, 64], input, 10_u8, 150_u8, yes, no)
    raise "missing short-destination rejection"
  rescue ArgumentError
  end
  neon_check(dest, before, "no mutation after failed length validation")
  begin
    SIMD::ARM::Family::Generated.neon_byte_union(dest, input, 160_u8, 10_u8, yes, no)
    raise "missing invalid-bound rejection"
  rescue ArgumentError
  end
  neon_check(dest, before, "no mutation after failed bound validation")
  if !SIMD::CPU.supported?(SIMD::Backend::NEON)
    begin
      SIMD::ARM::Family::Generated.neon_byte_union(dest, input, 10_u8, 160_u8, yes, no, backend: SIMD::Backend::NEON)
      raise "NEON unexpectedly eligible while masked"
    rescue ArgumentError
    end
    neon_check(dest, before, "no mutation after missing NEON")
  end
  puts "NEON COMPILER ARM64 NATIVE CONFORMANCE PASS: #{checks} scalar-grounded checks; neon=#{SIMD::CPU.features.neon?}"
{% end %}
