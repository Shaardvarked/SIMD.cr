require "./spec-helper"

# A prepared SIMD::Byte::Set must find the same position as raw needles.
# We compare dispatch for distinct needles. Duplicates can change dispatch
# because raw inputs of up to four bytes use their original length.
private def reference_find_any_of(haystack : Bytes, needles : Bytes) : Int32?
  haystack.index { |b| needles.includes?(b) }
end

# Distinct needle bytes in a deterministic shuffle, so the sets cover every
# nibble table: low bytes, high bytes, and bytes sharing nibbles.
private def needle_bytes(count : Int32, seed : Int32) : Bytes
  all = (0..255).map(&.to_u8).to_a.shuffle(Random.new(seed))
  Bytes.new(count) { |i| all[i] }
end

{% if flag?(:x86_64) %}
  # Each holds 24 sums in registers during one search that is written into its caller, some of
  # them in xmm16 to xmm31. spec/short-mismatch_spec.cr explains the method.
  {% for search in {"half_block_bitmap_position", "two_block_bitmap_position"} %}
    @[NoInline]
    @[TargetFeature("+avx2,+bmi,+bmi2,+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512vbmi")]
    private def sums_around_{{search.id}}(input : Bytes, bitmap : Pointer(UInt64), values : Pointer(Float64), sums : Pointer(Float64))
      sum0 = values[0]
      {% for i in 1...24 %} sum{{i}} = sum{{i - 1}} * 0.5 + values[{{i}}]
      {% end %}
      result = SIMD.position_or_nil(SIMD::X86::AVX512.{{search.id}}(input, bitmap))
      total = 0.0
      {% for i in 0...24 %} total = total * 0.5 + sum{{i}}
        sums[{{i}}] = total
      {% end %}
      result
    end
  {% end %}

  {% for search in {"two_block_byte_position", "half_block_any2_position", "two_block_any2_position"} %}
    @[NoInline]
    @[TargetFeature("+avx2,+bmi,+bmi2,+avx512f,+avx512bw,+avx512dq,+avx512vl")]
    private def sums_around_{{search.id}}(input : Bytes, first : UInt8, second : UInt8, values : Pointer(Float64), sums : Pointer(Float64))
      sum0 = values[0]
      {% for i in 1...24 %} sum{{i}} = sum{{i - 1}} * 0.5 + values[{{i}}]
      {% end %}
      {% if search == "two_block_byte_position" %}
        result = SIMD.position_or_nil(SIMD::X86::AVX512.two_block_byte_position(input, first))
      {% else %}
        result = SIMD.position_or_nil(SIMD::X86::AVX512.{{search.id}}(input, first, second))
      {% end %}
      total = 0.0
      {% for i in 0...24 %} total = total * 0.5 + sum{{i}}
        sums[{{i}}] = total
      {% end %}
      result
    end
  {% end %}
{% end %}

describe SIMD::Byte::Set do
  it "holds the distinct bytes of its input" do
    set = SIMD::Byte::Set.new(Bytes[7, 200, 7, 0, 255, 200])
    set.size.should eq(4)
    set.empty?.should be_false
    {0_u8, 7_u8, 200_u8, 255_u8}.each { |b| set.includes?(b).should be_true }
    {1_u8, 8_u8, 199_u8, 254_u8}.each { |b| set.includes?(b).should be_false }

    empty = SIMD::Byte::Set.new(Bytes.empty)
    empty.size.should eq(0)
    empty.empty?.should be_true
    256.times { |b| empty.includes?(b.to_u8).should be_false }

    full = SIMD::Byte::Set.new(Bytes.new(256) { |i| i.to_u8 })
    full.size.should eq(256)
    256.times { |b| full.includes?(b.to_u8).should be_true }
  end

  it "takes a String's raw UTF-8 bytes, each on its own" do
    set = SIMD::Byte::Set.new("é,")
    set.size.should eq(3)
    "é,".to_slice.each { |b| set.includes?(b).should be_true }
    SIMD.find_any_of("café", set).should eq(3)
    SIMD.find_any_of("key=value;next", SIMD::Byte::Set.new(",;\t\n")).should eq(9)
    SIMD.find_any_of("plain", set).should be_nil
  end

  it "returns nil for an empty haystack or set" do
    explicit_backends.each do |backend|
      SIMD.find_any_of(Bytes.empty, SIMD::Byte::Set.new("abc"), backend: backend).should be_nil
      SIMD.find_any_of("abc".to_slice, SIMD::Byte::Set.new(""), backend: backend).should be_nil
    end
    SIMD.find_any_of("abc", SIMD::Byte::Set.new(Bytes.new(256) { |i| i.to_u8 })).should eq(0)
  end

  it "matches raw needle results across explicit backends and sampled set sizes" do
    rng = Random.new(1234)
    counts = (1..20).to_a + [31, 64, 128, 200, 255, 256]
    lengths = [1, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 255, 256, 257, 1000]
    counts.each do |count|
      needles = needle_bytes(count, count)
      set = SIMD::Byte::Set.new(needles)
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

  # Each group of high nibbles with the same low nibbles needs a table bit.
  it "has exact tables unless its bytes form more than eight groups" do
    rows = ->(highs : Range(Int32, Int32)) do
      # High nibble `h` with the low nibbles 0 to `h`, so that all differ.
      highs.flat_map { |h| (0..h).map { |low| (h << 4 | low).to_u8 } }
    end
    sets = {
      {"A to Z", ('A'..'Z').map(&.ord.to_u8), true},
      {"letters and digits", (('A'..'Z').to_a + ('a'..'z').to_a + ('0'..'9').to_a).map(&.ord.to_u8), true},
      {"all bytes from 128", (128..255).map(&.to_u8), true},
      {"every byte but one", (0..255).map(&.to_u8).reject(0x5a_u8), true},
      {"every even byte", (0..255).map(&.to_u8).select(&.even?), true},
      {"eight groups", rows.call(0..7), true},
      {"eight groups, high half", rows.call(8..15), true},
      {"nine groups", rows.call(0..8), false},
      {"sixteen groups", rows.call(0..15), false},
      {"eight bytes, no two alike", (0..7).map { |i| (i * 0x11).to_u8 }, true},
      {"no byte", [] of UInt8, false},
      {"every byte", (0..255).map(&.to_u8), false},
    }
    sets.each do |name, members, exact|
      needles = Bytes.new(members.size) { |i| members[i] }
      set = SIMD::Byte::Set.new(needles)
      set.exact?.should eq(exact), name
      next if set.empty? || set.size == 256
      256.times do |byte|
        shares = set.lo_ptr[byte & 15] & set.hi_ptr[byte >> 4] != 0
        # Tables that are not exact may only let too much through.
        fail "#{name}: byte #{byte}" if exact ? shares != set.includes?(byte.to_u8) : (set.includes?(byte.to_u8) && !shares)
      end
      other = (0..255).find! { |b| !set.includes?(b.to_u8) }.to_u8
      [1, 7, 15, 16, 17, 32, 33, 48, 63, 64, 65, 96, 97, 128, 129, 200].each do |size|
        haystack = Bytes.new(size, other)
        ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
          SIMD.find_any_of(haystack, set, backend: backend).should be_nil
          size.times do |position|
            haystack[position] = members[position % members.size]
            got = SIMD.find_any_of(haystack, set, backend: backend)
            fail "#{name} size=#{size} position=#{position} backend=#{backend}: got #{got.inspect}" unless got == position
            haystack[position] = other
          end
        end
      end
    end
  end

  {% if flag?(:x86_64) %}
    it "keeps the caller's floating-point values when AVX-512 searches in the caller" do
      next unless SIMD::CPU.avx512_sets?
      values = Array.new(24) { |i| 1.5 + i * i }
      sum = total = 0.0
      totals = values.map { |value| sum = sum * 0.5 + value }.map { |value| total = total * 0.5 + value }
      sums = Array.new(24, 0.0)
      set = SIMD::Byte::Set.new("<>&")
      {1, 20, 33, 64, 65, 128}.each do |n|
        {nil, 0, n // 2, n - 1}.each do |at|
          input = Bytes.new(n, 0x61_u8)
          input[at] = 0x26_u8 if at
          if n <= 64
            sums.fill(0.0)
            sums_around_half_block_bitmap_position(input, set.bitmap_ptr, values.to_unsafe, sums.to_unsafe).should eq(at)
            sums.should eq(totals)
          end
          if n >= 64
            sums.fill(0.0)
            sums_around_two_block_bitmap_position(input, set.bitmap_ptr, values.to_unsafe, sums.to_unsafe).should eq(at)
            sums.should eq(totals)
          end
        end
      end
    end

    it "keeps them when AVX-512 searches for one byte or two in the caller" do
      next unless SIMD::CPU.avx512_scans?
      values = Array.new(24) { |i| 1.5 + i * i }
      sum = total = 0.0
      totals = values.map { |value| sum = sum * 0.5 + value }.map { |value| total = total * 0.5 + value }
      sums = Array.new(24, 0.0)
      {1, 20, 33, 64, 65, 100, 128}.each do |n|
        {nil, 0, n // 2, n - 1}.each do |at|
          input = Bytes.new(n, 0x61_u8)
          input[at] = 0x26_u8 if at
          {% for search in {"half_block_any2_position", "two_block_any2_position", "two_block_byte_position"} %}
            if {% if search.starts_with?("half") %} n <= 64 {% else %} n >= 64 {% end %}
              sums.fill(0.0)
              sums_around_{{search.id}}(input, 0x26_u8, 0x3c_u8, values.to_unsafe, sums.to_unsafe).should eq(at)
              sums.should eq(totals)
            end
          {% end %}
        end
      end
    end
  {% end %}

  it "finds the first needle at every position of inputs up to 160 bytes" do
    backends = [SIMD::Backend::Auto] + explicit_backends
    {1, 2, 5, 8, 9, 16, 17, 40}.each do |count|
      needles = needle_bytes(count, 99 + count)
      set = SIMD::Byte::Set.new(needles)
      filler = (0..255).map(&.to_u8).find! { |b| !set.includes?(b) }
      (1..160).each do |len|
        len.times do |pos|
          haystack = Bytes.new(len, filler)
          haystack[pos] = needles[pos % count]
          backends.each { |backend| SIMD.find_any_of(haystack, set, backend: backend).should eq(pos) }
          # The rest are needles as well, so both of two overlapping blocks have matches.
          (haystack + pos).fill(needles[pos % count])
          SIMD.find_any_of(haystack, set).should eq(pos)
        end
      end
    end
  end

  # Under 16 bytes `Auto` on NEON loads eight or four bytes from each end,
  # which overlap. Every pair of matches checks that the first one wins.
  it "returns the first of two matches in every input under 16 bytes" do
    backends = [SIMD::Backend::Auto] + explicit_backends
    {1, 2, 3, 4, 8, 9, 40, 255}.each do |count|
      # Byte 0 is a member of every other set: it fills the unused half of a
      # four-byte load.
      needles = needle_bytes(count, 300 + count)
      needles[0] = 0_u8 if count.even? && !needles.includes?(0_u8)
      set = SIMD::Byte::Set.new(needles)
      filler = (0..255).map(&.to_u8).find! { |b| !set.includes?(b) }
      (0..17).each do |len|
        storage = Bytes.new(len + 32, needles[0])
        haystack = storage[16, len]
        haystack.fill(filler)
        backends.each { |backend| SIMD.find_any_of(haystack, set, backend: backend).should be_nil }
        len.times do |first|
          (first...len).each do |second|
            haystack[first] = needles[first % count]
            haystack[second] = needles[second % count]
            backends.each do |backend|
              got = SIMD.find_any_of(haystack, set, backend: backend)
              fail "count=#{count} len=#{len} #{first},#{second} backend=#{backend}: got #{got.inspect}" unless got == first
            end
            haystack[first] = haystack[second] = filler
          end
        end
      end
    end
    (0..17).each do |len|
      haystack = Bytes.new(len, 7_u8)
      SIMD.find_any_of(haystack, SIMD::Byte::Set.new(Bytes.empty)).should be_nil
      SIMD.find_any_of(haystack, SIMD::Byte::Set.new(Bytes.new(256) { |i| i.to_u8 })).should eq(len == 0 ? nil : 0)
    end
  end

  {% if flag?(:aarch64) %}
    it "reports the NEON search Auto runs for a prepared set" do
      pending!("needs NEON") unless SIMD::CPU.supported?(SIMD::Backend::NEON)
      event = ->(len : Int32, count : Int32) do
        set = SIMD::Byte::Set.new(needle_bytes(count, 11))
        SIMD::CPU.capture_dispatch { SIMD.find_any_of(Bytes.new(len, 1_u8), set) }.map { |e| {e.op, e.n, e.ran} }
      end
      # SVE2's MATCH holds 16 bytes. It takes sets whose tables are not exact from
      # 16 bytes, and the others from 128.
      sve2 = SIMD::CPU.sve2? ? "sve2" : "neon"
      {1, 5, 15, 16, 127}.each do |len|
        {1, 2, 3, 4, 8, 9, 255}.each do |count|
          exact = SIMD::Byte::Set.new(needle_bytes(count, 11)).exact?
          event.call(len, count).should eq([{"SIMD.find_any_of", len, len < 16 || exact || count > 16 ? "neon" : sve2}])
        end
      end
      {1, 2}.each { |count| event.call(128, count).should eq([{"SIMD.find_any_of", 128, "neon"}]) }
      event.call(129, 1).should eq([{"SIMD.find_byte", 129, "neon"}])
      event.call(129, 2).should eq([{"SIMD.find_any2", 129, sve2}])
      {3, 4, 8}.each do |count|
        event.call(127, count).should eq([{"SIMD.find_any_of", 127, "neon"}])
        op = count == 3 && SIMD::CPU.sve2? ? "SIMD.find_any3" : "SIMD.find_any_of"
        event.call(128, count).should eq([{op, 128, sve2}])
      end
      event.call(0, 3).should be_empty
      event.call(5, 0).should be_empty
    end
  {% end %}

  {% if flag?(:x86_64) %}
    it "changes the search Auto runs for a prepared set at its limits" do
      next unless SIMD::CPU.features.avx2? && SIMD::CPU.ssse3?
      # A set of two traces the same on both sides of this limit.
      pair = SIMD::Byte::Set.new(needle_bytes(2, 11))
      pair.compare_two_over.should eq(SIMD::CPU.avx512_sets? ? 256 : Int32::MAX)
      event = ->(len : Int32, count : Int32) do
        set = SIMD::Byte::Set.new(needle_bytes(count, 11))
        set.exact?.should be_true
        SIMD::CPU.capture_dispatch { SIMD.find_any_of(Bytes.new(len, 1_u8), set) }.map { |e| {e.op, e.n, e.ran} }
      end
      vbmi = SIMD::CPU.avx512_scans? && SIMD::CPU.features.avx512_vbmi?
      if vbmi
        # One search from the first byte, but `find_byte` for a set of one over 128 bytes.
        {1, 15, 16, 63, 64, 65, 128, 129, 255, 256, 5000}.each do |len|
          (1..4).each do |count|
            expected = {"SIMD.find_any_of", len, "avx512"}
            expected = {"SIMD.find_byte", len, len < SIMD::CPU::AVX512_SEARCH_MIN ? "avx2" : "avx512"} if count == 1 && len > 128
            event.call(len, count).should eq([expected])
          end
        end
        next
      end
      limits = {256, 256, 512, nil}
      # `find_byte` has its own AVX-512 limit, so it can use that without VBMI.
      find_byte = SIMD::CPU.avx512_scans? && limits[0] + 1 >= SIMD::CPU::AVX512_SEARCH_MIN ? "avx512" : "avx2"
      above = {
        {"SIMD.find_byte", find_byte},
        {"SIMD.find_any2", SIMD::CPU.avx512_scans? ? "avx512" : "avx2"},
        {"SIMD.find_any3", "avx2"},
      }
      4.times do |i|
        event.call(15, i + 1).should eq([{"SIMD.find_any_of", 15, "ssse3"}])
        event.call(16, i + 1).should eq([{"SIMD.find_any_of", 16, "avx2"}])
        next unless limit = limits[i]
        event.call(limit, i + 1).should eq([{"SIMD.find_any_of", limit, "avx2"}])
        event.call(limit + 1, i + 1).should eq([{above[i][0], limit + 1, above[i][1]}])
      end
      event.call(5000, 4).should eq([{"SIMD.find_any_of", 5000, "avx2"}])
    end
  {% end %}

  it "runs the kernels find_any_of(haystack, needles) runs for the same distinct needles" do
    [1, 2, 3, 4, 5, 8, 9, 16, 17, 255].each do |count|
      needles = needle_bytes(count, 7 * count)
      set = SIMD::Byte::Set.new(needles)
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
