require "./spec_helper"

describe "P04 independent POPCNT count eligibility" do
  it "never exposes a masked-in unsupported hardware feature" do
    # The effective set may disable hardware features, never enable them.
    hardware = SIMD::CPU.hardware_features
    active = SIMD::CPU.features
    (active.value & ~hardware.value).should eq(0)
    SIMD::CPU.popcnt?.should eq(active.popcnt?)
  end

  it "agrees on byte-class counts across boundary lengths and byte offsets" do
    [0, 1, 15, 16, 31, 32, 63, 64, 65, 95, 127, 128, 129, 255, 4096, 4097, 4103, 262_144, 262_145].each do |length|
      [0, 1, 7, 15].each do |offset|
        raw = Bytes.new(length + offset + 32, 0xeb_u8)
        bytes = raw[offset, length]
        length.times do |i|
          bytes[i] = ((i * 73 + i // 7 * 9 + offset * 31) & 255).to_u8
        end
        old = raw.dup
        SIMD::ByteClass.values.each do |klass|
          expected = SIMD::Scalar.count_byte_class(bytes, klass)
          # Explicit backends from AVX2 up run the POPCNT kernel at every
          # length, Auto from 4,096 bytes (docs/PLAN.md D4).
          ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
            SIMD.count_byte_class(bytes, klass, backend: backend).should eq(expected)
          end
          {% if flag?(:x86_64) %}
            if SIMD::CPU.features.avx2?
              SIMD::X86::AVX2.count_byte_class(bytes, klass).should eq(expected)
              if SIMD::CPU.popcnt?
                SIMD::X86::AVX2.count_byte_class_popcnt(bytes, klass).should eq(expected)
              end
            end
          {% end %}
        end
        raw.should eq(old)
      end
    end
  end

  {% if flag?(:x86_64) %}
    it "rejects explicitly invoking the POPCNT path when masked or absent" do
      if !SIMD::CPU.popcnt? || !SIMD::CPU.features.avx2?
        expect_raises(ArgumentError, /POPCNT requires/) do
          SIMD::X86::AVX2.count_byte_class_popcnt(Bytes.new(128, 0_u8), SIMD::ByteClass::AsciiDigit)
        end
      end
    end
  {% end %}
end
