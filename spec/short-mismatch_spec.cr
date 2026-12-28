require "./spec-helper"

{% if flag?(:aarch64) && flag?(:linux) %}
  # Each holds twelve sums in registers during one comparison, in a method built without SVE.
  # They call the kernels themselves, because a call to the dispatcher in here would make
  # LLVM keep the sums in memory, and a missing clobber would go unnoticed. So would one
  # beside another comparison, as LLVM keeps the sums out of the registers that either lists.
  {% for name, comparison in {equal: "short_equal_bytes?", first: "short_first_mismatch"} %}
    @[NoInline]
    private def products_around_{{name.id}}(left : Bytes, right : Bytes, values : Pointer(Float64), products : Pointer(Float64))
      {% for i in 0...12 %} sum{{i}} = values[{{i}}] + values[{{i + 1}}]
      {% end %}
      result = SIMD::ARM::SVE.{{comparison.id}}(left, right)
      {% for i in 0...12 %} products[{{i}}] = sum{{i}} * sum{{(i + 1) % 12}}
      {% end %}
      result
    end
  {% end %}
{% elsif flag?(:x86_64) %}
  # The same for x86-64. Each sum is made from the one before it, so that LLVM cannot put
  # several into one register. Twelve fit into the registers of SSE2 with room for the
  # comparison. Of 24 in a method built with AVX-512 some are in xmm16 to xmm31. Each method
  # has one comparison, as LLVM keeps the sums out of the registers that any of them lists.
  {% avx512 = "+avx2,+bmi,+bmi2,+avx512f,+avx512bw,+avx512dq,+avx512vl" %}
  {% for name, traits in {
                           sse2_equal:          {12, "+sse2", "SSE2.short_equal_bytes?"},
                           sse2_first:          {12, "+sse2", "SSE2.short_first_mismatch"},
                           avx512_equal:        {24, avx512, "AVX512.short_equal_bytes?"},
                           avx512_first:        {24, avx512, "AVX512.short_first_mismatch"},
                           avx512_to_128_equal: {24, avx512, "AVX512.half_block_equal_bytes?"},
                           avx512_to_128_first: {24, avx512, "AVX512.two_block_first_mismatch"},
                           avx512_direct_first: {24, avx512, "AVX512.direct_first_mismatch", 2},
                           avx512_zen5_first:   {24, avx512, "AVX512.direct_first_mismatch", 3},
                           avx512_to_256_first: {24, avx512, "AVX512.four_block_first_mismatch"},
                           avx512_to_512_first: {24, avx512, "AVX512.wide_first_mismatch"},
                         } %}
    @[NoInline]
    @[TargetFeature({{traits[1]}})]
    private def sums_around_{{name.id}}(left : Bytes, right : Bytes, values : Pointer(Float64), sums : Pointer(Float64))
      sum0 = values[0]
      {% for i in 1...traits[0] %} sum{{i}} = sum{{i - 1}} * 0.5 + values[{{i}}]
      {% end %}
      result = SIMD::X86::{{traits[2].id}}(left, right{% if traits[3] %}, {{traits[3]}}{% end %})
      total = 0.0
      {% for i in 0...traits[0] %} total = total * 0.5 + sum{{i}}
        sums[{{i}}] = total
      {% end %}
      result
    end
  {% end %}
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
        products_around_equal(left, right, values.to_unsafe, products.to_unsafe).should eq(at.nil?)
        products.should eq(expected)
        products.fill(0.0)
        products_around_first(left, right, values.to_unsafe, products.to_unsafe).should eq(at)
        products.should eq(expected)
      end
    end
  {% end %}

  {% if flag?(:x86_64) %}
    it "keeps the caller's floating-point values when a vector compares in the caller" do
      values = Array.new(24) { |i| 1.5 + i * i }
      sum = total = 0.0
      totals = values.map { |value| sum = sum * 0.5 + value }.map { |value| total = total * 0.5 + value }
      sums = Array.new(24, 0.0)
      {15, 16, 25, 32, 33, 100, 200, 300, 500}.each do |n|
        next if !(16..32).includes?(n) && !SIMD::CPU.avx512_scans?
        left = Bytes.new(n) { |i| (i &* 37).to_u8! }
        [nil, 0, 7, n - 1].each do |at|
          right = left.dup
          right[at] ^= 0x10_u8 if at
          count = (16..32).includes?(n) ? 12 : 24
          # Over 128 bytes equality uses the comparison that finds the position.
          if n <= 128
            sums.fill(0.0)
            equal = case n
                    when ..15 then sums_around_avx512_equal(left, right, values.to_unsafe, sums.to_unsafe)
                    when ..32 then sums_around_sse2_equal(left, right, values.to_unsafe, sums.to_unsafe)
                    else           sums_around_avx512_to_128_equal(left, right, values.to_unsafe, sums.to_unsafe)
                    end
            equal.should eq(at.nil?)
            sums.first(count).should eq(totals.first(count))
          end
          sums.fill(0.0)
          first = case n
                  when ..15  then sums_around_avx512_first(left, right, values.to_unsafe, sums.to_unsafe)
                  when ..32  then sums_around_sse2_first(left, right, values.to_unsafe, sums.to_unsafe)
                  when ..128 then sums_around_avx512_to_128_first(left, right, values.to_unsafe, sums.to_unsafe)
                  when ..256 then sums_around_avx512_to_256_first(left, right, values.to_unsafe, sums.to_unsafe)
                  else            sums_around_avx512_to_512_first(left, right, values.to_unsafe, sums.to_unsafe)
                  end
          first.should eq(at)
          sums.first(count).should eq(totals.first(count))
          next unless (33..128).includes?(n)
          sums.fill(0.0)
          sums_around_avx512_direct_first(left, right, values.to_unsafe, sums.to_unsafe).should eq(at)
          sums.should eq(totals)
          sums.fill(0.0)
          sums_around_avx512_zen5_first(left, right, values.to_unsafe, sums.to_unsafe).should eq(at)
          sums.should eq(totals)
        end
      end
    end
  {% end %}

  {% if flag?(:x86_64) %}
    # `Auto` takes one of these for each CPU, so both are called here on every CPU that can run them.
    it "finds the first of any two differences in 32 to 128 bytes with both AVX-512 comparisons in the caller" do
      next unless SIMD::CPU.avx512_scans?
      (32..128).each do |n|
        # The bytes around the two inputs differ everywhere.
        left_raw = Bytes.new(n + 40) { |i| (i &* 37 &+ n).to_u8! }
        right_raw = Bytes.new(n + 40) { |i| ~left_raw[i] }
        left, right = left_raw[7, n], right_raw[8, n]
        right.copy_from(left)
        {2, 3}.each { |how| SIMD::X86::AVX512.direct_first_mismatch(left, right, how).should be_nil }
        n.times do |first|
          right[first] ^= 0x80_u8
          (first...n).each do |second|
            right[second] ^= 0x01_u8
            {2, 3}.each do |how|
              got = SIMD::X86::AVX512.direct_first_mismatch(left, right, how)
              fail "how=#{how} n=#{n} first=#{first} second=#{second}: got #{got.inspect}" unless got == first
            end
            right[second] ^= 0x01_u8
          end
          right[first] ^= 0x80_u8
        end
      end
    end
  {% end %}

  # Longer inputs are compared in vectors that overlap at the end, and the position comes from
  # several masks at once. The second difference is in the same vector, in each later one
  # and in the last byte.
  it "finds the first of two differences on either side of every vector" do
    backends = [SIMD::Backend::Auto] + explicit_backends
    {34, 48, 63, 64, 65, 95, 96, 97, 127, 128, 129, 160, 191, 192, 193, 255, 256, 257, 272, 273, 288, 289, 383, 384, 385, 511, 512, 513, 528, 529, 640, 641}.each do |n|
      left = Bytes.new(n) { |i| (i &* 37 &+ n).to_u8! }
      right = left.dup
      n.times do |first|
        right[first] ^= 0x80_u8
        {0, 1, 31, 32, 63, 64, 127, 128, 192, 256, n - 1 - first}.each do |distance|
          second = first + distance
          next if second >= n
          right[second] ^= 0x01_u8
          backends.each do |backend|
            got = SIMD.first_mismatch(left, right, backend: backend)
            fail "#{backend} n=#{n} first=#{first} second=#{second}: got #{got.inspect}" unless got == first
            fail "#{backend} n=#{n} first=#{first} second=#{second}: equal" if SIMD.equal_bytes?(left, right, backend: backend)
          end
          right[second] ^= 0x01_u8
        end
        right[first] ^= 0x80_u8
      end
      backends.each { |backend| SIMD.first_mismatch(left, right, backend: backend).should be_nil }
    end
  end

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
