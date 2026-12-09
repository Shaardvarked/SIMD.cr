require "./spec_helper"

# Every find operation, one match at every position: the NEON kernels take
# 64 bytes per step from 64 bytes, locate a match vector by vector, and finish
# the last 16 to 63 bytes in an overlapping 16-byte loop, so each length from
# 0 to 160 and a few past 256 and 1,024 cross every one of those paths. The
# AVX-512 kernels (explicit AVX512) take 256 bytes per step, then up to three
# 64-byte blocks and the block ending at the input's end; the lengths around
# each multiple of 64 up to 576 cross those. The bytes around each slice
# match too, so a read past either end would answer.
describe "SIMD byte scans" do
  it "return every single match position at every length" do
    filler = 0x67_u8
    two = Bytes[0x22, 0x5c]
    three = Bytes[0x22, 0x5c, 0x0a]
    four = "\"\\\n\r".to_slice
    six = "{}[]:,".to_slice
    spaces = Bytes[0x20, 0x09, 0x0a, 0x0d]
    sizes = (0..160).to_a + (3..9).flat_map { |k| [64 * k - 1, 64 * k, 64 * k + 1] } + [1023, 1024, 1025]
    ops = {
      "find_byte"       => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_byte(input, 0x22_u8, backend: b) },
      "first_non_ascii" => ->(input : Bytes, b : SIMD::Backend) { SIMD.first_non_ascii(input, backend: b) },
      "find_any2"       => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_any2(input, two[0], two[1], backend: b) },
      "find_any3"       => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_any3(input, three[0], three[1], three[2], backend: b) },
      "find_any_of 4"   => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_any_of(input, four, backend: b) },
      "find_any_of 6"   => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_any_of(input, six, backend: b) },
      "find_byte_range" => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_byte_range(input, 0x30_u8, 0x39_u8, backend: b) },
      "find_byte_class" => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_byte_class(input, SIMD::ByteClass::AsciiWhitespace, backend: b) },
    }
    hit = ->(name : String, position : Int32) do
      case name
      when "find_byte"       then 0x22_u8
      when "first_non_ascii" then 0x80_u8 | position.to_u8!
      when "find_any2"       then two[position % 2]
      when "find_any3"       then three[position % 3]
      when "find_any_of 4"   then four[position % 4]
      when "find_any_of 6"   then six[position % 6]
      when "find_byte_range" then 0x30_u8 + (position % 10).to_u8
      else                        spaces[position % 4]
      end
    end
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      sizes.each do |size|
        ops.each do |name, op|
          storage = Bytes.new(size + 48, filler)
          input = storage[16, size]
          storage[0, 16].fill(hit.call(name, 0))
          storage[16 + size, 32].fill(hit.call(name, 1))
          op.call(input, backend).should be_nil
          size.times do |position|
            input[position] = hit.call(name, position)
            got = op.call(input, backend)
            fail "#{name} size=#{size} position=#{position} backend=#{backend}: got #{got.inspect}" unless got == position
            input[position] = filler
          end
        end

        left = Bytes.new(size + 48, filler)
        right = Bytes.new(size + 48, 0x68_u8)
        right[16, size].copy_from(left[16, size])
        a = left[16, size]
        b = right[16, size]
        SIMD.first_mismatch(a, b, backend: backend).should be_nil
        size.times do |position|
          b[position] = 0x41_u8
          got = SIMD.first_mismatch(a, b, backend: backend)
          fail "first_mismatch size=#{size} position=#{position} backend=#{backend}: got #{got.inspect}" unless got == position
          b[position] = filler
        end
      end
    end
  end

  # count_byte at every length to 600 and around 1, 2 and 16 KiB (AVX-512's
  # byte-lane counters from 2 KiB, summed every 63 steps of 256 bytes), on a
  # slice of a larger buffer whose bytes around it match too: each kernel's
  # last block (AVX2's and AVX-512's overlap bytes already counted and clear
  # them) must count only the slice's own bytes, once.
  it "counts every byte at every length" do
    buffer = Bytes.new(17_000) { |i| ((i &* 7) % 3).to_u8 }
    sizes = (0..600).to_a + [1023, 1024, 1025, 2047, 2048, 2049, 16_127, 16_128, 16_129, 16_384, 16_639]
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      sizes.each do |size|
        input = buffer[64, size]
        3_u8.times do |needle|
          got = SIMD.count_byte(input, needle, backend: backend)
          expected = SIMD::Scalar.count_byte(input, needle)
          fail "count_byte size=#{size} needle=#{needle} backend=#{backend}: got #{got}, expected #{expected}" unless got == expected
        end
      end
    end
  end
end
