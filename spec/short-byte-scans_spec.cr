require "./spec-helper"

# `SIMD.find_byte` and `SIMD.find_any2` hold the search of 32 to 64 bytes themselves, and
# `SIMD.find_any_of` that of 16 to 32 for a set with exact tables, except on Windows.
{% if flag?(:x86_64) && !flag?(:win32) %}
  @[AlwaysInline]
  private def position_in_caller(input : Bytes, needle : UInt8) : Int64
    SIMD::X86::AVX2.return_position_to_64(input, needle)
  end

  @[AlwaysInline]
  private def position_in_caller(input : Bytes, pair : {UInt8, UInt8}) : Int64
    SIMD::X86::AVX2.return_any2_position_to_64(input, pair[0], pair[1])
  end

  @[AlwaysInline]
  private def position_in_caller(input : Bytes, set : SIMD::Byte::Set) : Int64
    SIMD::X86::AVX2.return_member_position_to_32(input, set.lo_ptr)
  end

  # Holds twelve sums in registers during the search, in a method built without AVX. With
  # few, LLVM may pick only registers that the search leaves alone. A call in here,
  # such as the allocation of an `Array`, would make it keep the sums in memory.
  @[NoInline]
  private def products_around_search(input : Bytes, wanted, values : Pointer(Float64), products : Pointer(Float64)) : Int32?
    {% begin %}
      {% for i in 0...12 %} sum{{i}} = values[{{i}}] + values[{{i + 1}}]
      {% end %}
      at = SIMD.position_or_nil(position_in_caller(input, wanted))
      {% for i in 0...12 %} products[{{i}}] = sum{{i}} * sum{{(i + 1) % 12}}
      {% end %}
      at
    {% end %}
  end
{% end %}

# 32..63 byte searches use two bounded overlapping YMM loads;
# the second load may overlap the first but must never change first-match
# ordering or count an overlapping byte twice.
describe "short AVX2 byte scans" do
  {% if flag?(:x86_64) %}
    if SIMD::CPU.supported?(SIMD::Backend::AVX2)
      it "finds every position correctly across short-vector and block boundaries" do
        [32, 33, 47, 48, 49, 62, 63, 64, 65].each do |n|
          8.times do |offset|
            raw = Bytes.new(n + offset + 32, 0xfd_u8)
            input = raw[offset, n]
            input.fill(0x11_u8)
            SIMD.find_any3(input, 0xfa_u8, 0xfb_u8, 0xfd_u8, backend: SIMD::Backend::AVX2).should be_nil
            SIMD.find_byte(input, 0xfd_u8, backend: SIMD::Backend::AVX2).should be_nil
            n.times do |i|
              input[i] = 0xfd_u8
              SIMD.find_any3(input, 0xfa_u8, 0xfb_u8, 0xfd_u8, backend: SIMD::Backend::AVX2).should eq(i)
              input[i] = 0x11_u8
            end
            raw[0, offset].all? { |value| value == 0xfd_u8 }.should be_true
            raw[offset + n, 32].all? { |value| value == 0xfd_u8 }.should be_true
          end
        end
      end

      {% unless flag?(:win32) %}
      it "keeps the caller's floating-point values when the search is part of the caller" do
        values = Array.new(13) { |i| 1.5 + i * i }
        sums = Array.new(12) { |i| values[i] + values[i + 1] }
        expected = Array.new(12) { |i| sums[i] * sums[(i + 1) % 12] }
        products = Array.new(12, 0.0)
        set = SIMD::Byte::Set.new(Bytes[0xfd, 0x7b])
        [nil, 47, 31, 3].each do |at|
          input = Bytes.new(48, 0x11_u8)
          input[at] = 0xfd_u8 if at
          # One call for each search, as a union of the two would share one method, in which
          # LLVM picked other registers and a missing clobber went unnoticed.
          products_around_search(input, 0xfd_u8, values.to_unsafe, products.to_unsafe).should eq(at)
          products.should eq(expected)
          products.fill(0.0)
          products_around_search(input, {0x7b_u8, 0xfd_u8}, values.to_unsafe, products.to_unsafe).should eq(at)
          products.should eq(expected)
          next if at == 47 || at == 31
          products_around_search(input[0, 24], set, values.to_unsafe, products.to_unsafe).should eq(at)
          products.should eq(expected)
        end
      end
      {% end %}

      it "finds the earliest mismatch even inside overlapping vector tails" do
        [32, 33, 47, 48, 49, 62, 63, 64, 65].each do |n|
          8.times do |offset|
            raw = Bytes.new(n + offset + 32, 0xee_u8)
            left = raw[offset, n]
            left.fill(0x20_u8)
            other = Bytes.new(n, 0x20_u8)
            SIMD.first_mismatch(left, other, backend: SIMD::Backend::AVX2).should be_nil
            n.times do |i|
              other[i] = 0x22_u8
              SIMD.first_mismatch(left, other, backend: SIMD::Backend::AVX2).should eq(i)
              other[i] = 0x20_u8
            end
            raw[0, offset].all? { |value| value == 0xee_u8 }.should be_true
            raw[offset + n, 32].all? { |value| value == 0xee_u8 }.should be_true
          end
        end
      end

      it "counts short buffers with correct overlap masking and no POPCNT assumption" do
        [31, 32, 33, 47, 48, 49, 62, 63, 64, 65].each do |n|
          8.times do |offset|
            raw = Bytes.new(n + offset + 32, 0xcc_u8)
            input = raw[offset, n]
            input.fill(0x7b_u8)
            [0_u8, 0x7b_u8, 0xcc_u8].each do |needle|
              SIMD.count_byte(input, needle, backend: SIMD::Backend::AVX2).should eq(SIMD::Scalar.count_byte(input, needle))
            end
            n.times do |i|
              input[i] = 0x40_u8
              SIMD.count_byte(input, 0x40_u8, backend: SIMD::Backend::AVX2).should eq(1)
              SIMD.count_byte(input, 0x7b_u8, backend: SIMD::Backend::AVX2).should eq(n - 1)
              input[i] = 0x7b_u8
            end
            raw[0, offset].all? { |value| value == 0xcc_u8 }.should be_true
            raw[offset + n, 32].all? { |value| value == 0xcc_u8 }.should be_true
          end
        end
      end
    end
  {% end %}
end
