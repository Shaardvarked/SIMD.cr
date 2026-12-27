require "./spec-helper"

{% if flag?(:aarch64) && flag?(:linux) %}
  # Holds twelve sums in registers during both comparisons, in a method built without SVE.
  # It calls the kernels themselves, because a call to the dispatcher in here would make
  # LLVM keep the sums in memory, and a missing clobber would go unnoticed.
  @[NoInline]
  private def products_around_comparison(left : Bytes, right : Bytes, values : Pointer(Float64), products : Pointer(Float64)) : {Bool, Int32?}
    {% begin %}
      {% for i in 0...12 %} sum{{i}} = values[{{i}}] + values[{{i + 1}}]
      {% end %}
      equal = SIMD::ARM::SVE.short_equal_bytes?(left, right)
      at = SIMD::ARM::SVE.short_first_mismatch(left, right)
      {% for i in 0...12 %} products[{{i}}] = sum{{i}} * sum{{(i + 1) % 12}}
      {% end %}
      {equal, at}
    {% end %}
  end
{% end %}

# 49..63 SSE2/AVX2 mismatch uses one opaque asm block with only in-bounds
# unaligned loads. Every possible mismatch position must return the first hit.
# Explicit AVX512 runs the AVX-512 kernel, one block loaded under a mask below
# 64 bytes.
describe "short first_mismatch" do
  {% if flag?(:aarch64) && flag?(:linux) %}
    it "keeps the caller's floating-point values when SVE compares in the caller" do
      next unless SIMD::CPU.sve?
      values = Array.new(13) { |i| 1.5 + i * i }
      sums = Array.new(12) { |i| values[i] + values[i + 1] }
      expected = Array.new(12) { |i| sums[i] * sums[(i + 1) % 12] }
      products = Array.new(12, 0.0)
      left = Bytes.new(16) { |i| (i &* 37).to_u8! }
      [nil, 0, 7, 15].each do |at|
        right = left.dup
        right[at] ^= 0x10_u8 if at
        products.fill(0.0)
        products_around_comparison(left, right, values.to_unsafe, products.to_unsafe).should eq({at.nil?, at})
        products.should eq(expected)
      end
    end
  {% end %}

  # Up to 32 bytes the inputs are compared as words or vectors that overlap, or under
  # a mask. Two differences at once show that the first is found from either one.
  it "finds the first of any two differences up to 33 bytes" do
    backends = [SIMD::Backend::Auto] + explicit_backends
    (0..33).each do |n|
      {0, 1, 3, 7}.each do |offset|
        left_raw = Bytes.new(n + 40) { |i| (i &* 37 &+ n).to_u8! }
        left = left_raw[offset, n]
        # The bytes around the two inputs differ everywhere.
        right_raw = Bytes.new(n + 40) { |i| ~left_raw[i] }
        right = right_raw[offset + 1, n]
        right.copy_from(left)
        backends.each do |backend|
          SIMD.first_mismatch(left, right, backend: backend).should be_nil
          SIMD.equal_bytes?(left, right, backend: backend).should be_true
        end
        n.times do |first|
          (first...n).each do |second|
            { {0x01_u8, 0x80_u8}, {0x80_u8, 0x01_u8}, {0xff_u8, 0xff_u8} }.each do |one, two|
              right.copy_from(left)
              right[second] ^= two
              right[first] = left[first] ^ one
              backends.each do |backend|
                got = SIMD.first_mismatch(left, right, backend: backend)
                fail "#{backend} n=#{n} first=#{first} second=#{second}: got #{got.inspect}" unless got == first
                fail "#{backend} n=#{n} first=#{first} second=#{second}: equal" if SIMD.equal_bytes?(left, right, backend: backend)
              end
            end
          end
        end
      end
    end
  end

  {% if flag?(:x86_64) %}
    it "matches scalar across 32..63 lengths and unaligned offsets" do
      (32..63).each do |n|
        8.times do |offset|
          raw = Bytes.new(n + offset + 32, 0xee_u8)
          left = raw[offset, n]
          left.fill(0x31_u8)
          right_raw = Bytes.new(n + offset + 32, 0xdd_u8)
          right = right_raw[offset, n]
          right.fill(0x31_u8)
          backends = [SIMD::Backend::Auto] + explicit_backends
          backends.each do |backend|
            SIMD.first_mismatch(left, right, backend: backend).should be_nil
            SIMD.equal_bytes?(left, right, backend: backend).should be_true
          end
          n.times do |index|
            right[index] = 0x32_u8
            backends.each do |backend|
              SIMD.first_mismatch(left, right, backend: backend).should eq(index)
              SIMD.equal_bytes?(left, right, backend: backend).should be_false
            end
            right[index] = 0x31_u8
          end
          right[n - 1] = 0x32_u8
          right[0] = 0x34_u8
          backends.each do |backend|
            SIMD.first_mismatch(left, right, backend: backend).should eq(0)
          end
          raw[0, offset].all?(0xee_u8).should be_true
          raw[offset + n, 32].all?(0xee_u8).should be_true
          right_raw[0, offset].all?(0xdd_u8).should be_true
          right_raw[offset + n, 32].all?(0xdd_u8).should be_true
        end
      end
    end

    it "leaves the outside sizes on their original implementations" do
      [0, 1, 15, 16, 17, 31, 64, 65, 96, 127, 128].each do |n|
        a = Bytes.new(n, 0x10_u8)
        b = a.dup
        backends = [SIMD::Backend::Auto] + explicit_backends
        backends.each { |backend| SIMD.first_mismatch(a, b, backend: backend).should be_nil }
        next if n == 0
        [0, n // 2, n - 1].uniq.each do |index|
          b[index] = 0x11_u8
          backends.each { |backend| SIMD.first_mismatch(a, b, backend: backend).should eq(index) }
          b[index] = 0x10_u8
        end
      end
    end

    it "rejects unequal input lengths" do
      expect_raises(ArgumentError) { SIMD.first_mismatch(Bytes[1, 2, 3], Bytes[1, 2], backend: SIMD::Backend::Scalar) }
    end
  {% end %}
end
