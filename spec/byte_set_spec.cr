require "./spec_helper"

# SIMD::ByteSet: a byte set built once for repeated find_any_of searches. It
# must find what find_any_of(haystack, needles) finds, through the same
# kernels, at every backend.
private def reference_find_any_of(haystack : Bytes, needles : Bytes) : Int32?
  haystack.index { |b| needles.includes?(b) }
end

# Distinct needle bytes in a deterministic shuffle, so the sets cover every
# nibble table: low bytes, high bytes, and bytes sharing nibbles.
private def needle_bytes(count : Int32, seed : Int32) : Bytes
  all = (0..255).map(&.to_u8).to_a.shuffle(Random.new(seed))
  Bytes.new(count) { |i| all[i] }
end

describe SIMD::ByteSet do
  it "holds the distinct bytes of its input" do
    set = SIMD::ByteSet.new(Bytes[7, 200, 7, 0, 255, 200])
    set.size.should eq(4)
    set.empty?.should be_false
    {0_u8, 7_u8, 200_u8, 255_u8}.each { |b| set.includes?(b).should be_true }
    {1_u8, 8_u8, 199_u8, 254_u8}.each { |b| set.includes?(b).should be_false }

    empty = SIMD::ByteSet.new(Bytes.empty)
    empty.size.should eq(0)
    empty.empty?.should be_true
    256.times { |b| empty.includes?(b.to_u8).should be_false }

    full = SIMD::ByteSet.new(Bytes.new(256) { |i| i.to_u8 })
    full.size.should eq(256)
    256.times { |b| full.includes?(b.to_u8).should be_true }
  end

  it "takes a String's raw UTF-8 bytes, each on its own" do
    set = SIMD::ByteSet.new("é,")
    set.size.should eq(3)
    "é,".to_slice.each { |b| set.includes?(b).should be_true }
    SIMD.find_any_of("café", set).should eq(3)
    SIMD.find_any_of("key=value;next", SIMD::ByteSet.new(",;\t\n")).should eq(9)
    SIMD.find_any_of("plain", set).should be_nil
  end

  it "returns nil for an empty haystack or set" do
    explicit_backends.each do |backend|
      SIMD.find_any_of(Bytes.empty, SIMD::ByteSet.new("abc"), backend: backend).should be_nil
      SIMD.find_any_of("abc".to_slice, SIMD::ByteSet.new(""), backend: backend).should be_nil
    end
    SIMD.find_any_of("abc", SIMD::ByteSet.new(Bytes.new(256) { |i| i.to_u8 })).should eq(0)
  end

  it "finds what find_any_of(haystack, needles) finds, at every backend and set size" do
    rng = Random.new(1234)
    counts = (1..20).to_a + [31, 64, 128, 200, 255, 256]
    lengths = [1, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 255, 256, 257, 1000]
    counts.each do |count|
      needles = needle_bytes(count, count)
      set = SIMD::ByteSet.new(needles)
      set.size.should eq(count)
      lengths.each do |len|
        # Mostly bytes outside the set, so the first match lands anywhere.
        haystack = Bytes.new(len) { rng.rand(256).to_u8 }
        haystack.map! { |b| set.includes?(b) && rng.rand(4) != 0 ? needles[0] ^ 0x80_u8 : b } if count < 256
        haystack.map! { |b| set.includes?(b) ? (b ^ 0x01_u8) : b } if count < 128 && rng.rand(2) == 0
        expected = reference_find_any_of(haystack, needles)
        explicit_backends.each do |backend|
          SIMD.find_any_of(haystack, set, backend: backend).should eq(expected),
            "count=#{count} len=#{len} backend=#{backend}"
          SIMD.find_any_of(haystack, needles, backend: backend).should eq(expected)
        end
      end
    end
  end

  it "finds a needle at every position of inputs up to 160 bytes" do
    {5, 8, 9, 16, 17, 40}.each do |count|
      needles = needle_bytes(count, 99 + count)
      set = SIMD::ByteSet.new(needles)
      filler = (0..255).map(&.to_u8).find! { |b| !set.includes?(b) }
      (1..160).each do |len|
        len.times do |pos|
          haystack = Bytes.new(len, filler)
          haystack[pos] = needles[pos % count]
          explicit_backends.each do |backend|
            SIMD.find_any_of(haystack, set, backend: backend).should eq(pos)
          end
        end
      end
    end
  end

  it "runs the kernels find_any_of(haystack, needles) runs for the same distinct needles" do
    [1, 2, 3, 4, 5, 8, 9, 16, 17, 255].each do |count|
      needles = needle_bytes(count, 7 * count)
      set = SIMD::ByteSet.new(needles)
      [16, 31, 32, 64, 1000].each do |len|
        haystack = Bytes.new(len, 0_u8)
        explicit_backends.each do |backend|
          from_set = SIMD::CPU.capture_dispatch { SIMD.find_any_of(haystack, set, backend: backend) }
          from_needles = SIMD::CPU.capture_dispatch { SIMD.find_any_of(haystack, needles, backend: backend) }
          from_set.should eq(from_needles)
        end
      end
    end
  end
end
