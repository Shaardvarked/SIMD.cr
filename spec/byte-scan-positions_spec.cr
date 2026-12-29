require "./spec-helper"
require "./support/mismatch-guards"

# One match at every position. The forward NEON searches, including the exact
# nibble lookup for six distinct needles, scan 64 bytes per full step and
# locate a match vector by vector. An overlapping 16-byte loop handles the
# remainder. The lengths include 0 to 192 and values around 1,024. The
# forward AVX-512 kernels (explicit AVX512) take 256 bytes per step, then up to three
# 64-byte blocks and the block ending at the input's end; the lengths around
# each multiple of 64 up to 576 cross those. The bytes around each slice
# match too, so a read past either end would answer.
describe "SIMD byte scans" do
  # From 512, 768, 1,024 or 2,048 bytes some loops start at a 16-, 32- or 64-byte boundary, after
  # one or two blocks at the input's own address.
  it "find a match from every address" do
    sets = [Bytes[0x22], Bytes[0x22, 0x5c], "\"\\\n".to_slice, "{}[]:,".to_slice].map { |bytes| SIMD::Byte::Set.new(bytes) }
    storage = Bytes.new(2300, 0x67_u8)
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      64.times do |start|
        {511, 512, 513, 575, 576, 577, 640, 703, 767, 768, 832, 1024, 1100, 2047, 2048, 2100}.each do |size|
          input = storage[64 + start, size]
          {0, 31, 32, 33, 63, 64, 65, 255, 256, 287, 319, 320, size - 65, size - 33, size - 1, size}.each do |position|
            storage.fill(0x22_u8)
            input.fill(0x67_u8)
            input[position] = 0x22_u8 if position < size
            # A later match, which only the searches for two or more bytes look for.
            input[position + 1] = 0x5c_u8 if position + 1 < size
            expected = position < size ? position : nil
            got = [SIMD.find_byte(input, 0x22_u8, backend: backend), SIMD.find_any2(input, 0x5c_u8, 0x22_u8, backend: backend)] +
                  sets.first(3).map { |set| SIMD.find_any_of(input, set, backend: backend) } +
                  [SIMD.find_any3(input, 0x5c_u8, 0x0a_u8, 0x22_u8, backend: backend), SIMD.find_any_of(input, "}\\{\"".to_slice, backend: backend),
                   SIMD.find_byte_range(input, 0x21_u8, 0x23_u8, backend: backend)]
            fail "start=#{start} size=#{size} position=#{position} backend=#{backend}: got #{got}" unless got.all?(expected)
            input[position] = 0x3a_u8 if position < size
            got = SIMD.find_any_of(input, sets[3], backend: backend)
            fail "set of 6 start=#{start} size=#{size} position=#{position} backend=#{backend}: got #{got}" unless got == expected
            input[position] = 0x20_u8 if position < size
            got = SIMD.find_byte_class(input, SIMD::Byte::Class::ASCIIWhitespace, backend: backend)
            fail "class start=#{start} size=#{size} position=#{position} backend=#{backend}: got #{got}" unless got == expected
          end
        end
      end
    end
  end

  # Another match soon after the first, in the same step but often in a vector or block
  # that the step tests later.
  it "find the first of several matches" do
    six = SIMD::Byte::Set.new("{}[]:,")
    two = SIMD::Byte::Set.new(":,")
    storage = Bytes.new(1400)
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      {0, 1, 33}.each do |start|
        {160, 511, 512, 1100}.each do |size|
          input = storage[64 + start, size]
          size.times do |position|
            {1, 32, 64, 96, 128, 192}.each do |gap|
              input.fill(0x67_u8)
              input[position] = 0x3a_u8
              input[position + gap] = 0x3a_u8 if position + gap < size
              got = {SIMD.find_byte(input, 0x3a_u8, backend: backend), SIMD.find_any_of(input, six, backend: backend),
                     SIMD.find_any2(input, 0x2c_u8, 0x3a_u8, backend: backend), SIMD.find_any_of(input, two, backend: backend)}
              next if got.all?(position)
              fail "start=#{start} size=#{size} position=#{position} gap=#{gap} backend=#{backend}: got #{got}"
            end
          end
        end
      end
    end
  end

  # The AVX-512 searches take 129 to 256 bytes as four blocks that overlap. An explicit
  # backend also takes `find_byte` there from 65 bytes, and `Auto` searches those in the caller.
  it "find one byte, two or six at every position of 1 to 260 bytes, alone and before others" do
    storage = Bytes.new(324)
    {1, 2, 6}.each do |count|
      members = Bytes[0x22, 0x5c, 0x0a, 0x7b, 0x2c, 0xe9][0, count]
      set = SIMD::Byte::Set.new(members)
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        search = ->(input : Bytes) do
          found = SIMD.find_any_of(input, set, backend: backend)
          direct = case count
                   when 1 then SIMD.find_byte(input, members[0], backend: backend)
                   when 2 then SIMD.find_any2(input, members[0], members[1], backend: backend)
                   else        found
                   end
          {direct, found}
        end
        (1..260).each do |size|
          input = storage[32, size]
          {0x67_u8, members[count - 1]}.each do |after|
            # The bytes outside match, so a read past either end would answer.
            storage.fill(members[0])
            input.fill(0x67_u8)
            search.call(input).should eq({nil, nil})
            (size - 1).downto(0) do |position|
              input[position] = members[position % count]
              got = search.call(input)
              fail "#{count} members, size=#{size} position=#{position} backend=#{backend}: got #{got}" unless got == {position, position}
              input[position] = after
            end
          end
        end
      end
    end
  end

  # The NEON searches for two or more bytes take larger steps after the first 2 KiB, and from
  # 8 KiB some AVX-512 kernels do after the first 4 KiB. The sizes leave different numbers of
  # bytes after them.
  it "find one byte, two or six at every position of about 2 KiB and of 8 KiB and more, alone and before others" do
    six = SIMD::Byte::Set.new(Bytes[0x22, 0x5c, 0x0a, 0x7b, 0x2c, 0xe9])
    storage = Bytes.new(8600)
    ([SIMD::Backend::Auto] + explicit_backends).reject(&.scalar?).each do |backend|
      ((2033..2190).step(5).to_a + [2047, 2049, 2111, 2112, 8191] + (8192..8460).step(19).to_a).each do |size|
        input = storage[32 + size * 5 % 64, size]
        {0x67_u8, 0x22_u8}.each do |after|
          # The bytes outside match, so a read past either end would answer.
          storage.fill(0x22_u8)
          input.fill(0x67_u8)
          search = -> do
            {SIMD.find_byte(input, 0x22_u8, backend: backend), SIMD.find_any2(input, 0x5c_u8, 0x22_u8, backend: backend),
             SIMD.find_any_of(input, six, backend: backend)}
          end
          search.call.should eq({nil, nil, nil})
          (size - 1).downto(0) do |position|
            input[position] = 0x22_u8
            got = search.call
            fail "size=#{size} position=#{position} backend=#{backend}: got #{got}" unless got.all?(position)
            input[position] = after
          end
        end
      end
    end
  end

  # Past the length limits of its tables `Auto` hands each member of a small set to another search.
  it "find every member of a set of 1 to 5 around the limits of its searches" do
    storage = Bytes.new(2200)
    (1..5).each do |count|
      members = Bytes.new(count) { |i| "\"\\\n{,".to_slice[i] }
      set = SIMD::Byte::Set.new(members)
      {127, 128, 129, 256, 257, 512, 513, 600, 2100}.each do |size|
        input = storage[32, size]
        members.each_with_index do |member, k|
          storage.fill(member)
          input.fill(0x67_u8)
          SIMD.find_any_of(input, set).should be_nil
          {size - 1, size // 2, 33, 0}.each do |position|
            input[position] = member
            got = {SIMD.find_any_of(input, set), SIMD.find_any_of(input, members)}
            fail "member #{k} of #{count}, size=#{size} position=#{position}: got #{got}" unless got == {position, position}
          end
        end
      end
    end
  end

  # Over 256 bytes `Auto` compares with both members of a set of two if the CPU has AVX-512, as
  # `find_any2` does. These lengths leave every number of bytes after the loop, which from
  # 512 bytes follows blocks tested before it, and the start moves in its line.
  it "find two bytes at every position of 257 to 600 and 1025 to 1345 bytes, alone and before others" do
    members = Bytes[0x22, 0x5c]
    set = SIMD::Byte::Set.new(members)
    storage = Bytes.new(1500)
    ((257..600).to_a + (1025..1345).to_a).each do |size|
      input = storage[32 + size * 5 % 64, size]
      {0x67_u8, members[1]}.each do |after|
        # The bytes outside match, so a read past either end would answer.
        storage.fill(members[0])
        input.fill(0x67_u8)
        SIMD.find_any_of(input, set).should be_nil
        SIMD.find_any2(input, members[0], members[1]).should be_nil
        (size - 1).downto(0) do |position|
          input[position] = members[position % 2]
          got = {SIMD.find_any_of(input, set), SIMD.find_any2(input, members[0], members[1])}
          fail "size=#{size} position=#{position}: got #{got}" unless got == {position, position}
          input[position] = after
        end
      end
    end
  end

  it "return the first match at every position and length, alone and before other matches" do
    filler = 0x67_u8
    two = Bytes[0x22, 0x5c]
    three = Bytes[0x22, 0x5c, 0x0a]
    four = "\"\\\n\r".to_slice
    six = "{}[]:,".to_slice
    spaces = Bytes[0x20, 0x09, 0x0a, 0x0d]
    prepared4 = SIMD::Byte::Set.new(four)
    prepared6 = SIMD::Byte::Set.new(six)
    twelve = "{}[]:,|`#*\n\t".to_slice
    prepared12 = SIMD::Byte::Set.new(twelve)
    sizes = (0..192).to_a + (4..9).flat_map { |k| [64 * k - 1, 64 * k, 64 * k + 1] } + [1023, 1024, 1025]
    ops = {
      "find_byte"       => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_byte(input, 0x22_u8, backend: b) },
      "first_non_ascii" => ->(input : Bytes, b : SIMD::Backend) { SIMD.first_non_ascii(input, backend: b) },
      "find_any2"       => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_any2(input, two[0], two[1], backend: b) },
      "find_any3"       => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_any3(input, three[0], three[1], three[2], backend: b) },
      "find_any_of 4"   => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_any_of(input, four, backend: b) },
      "find_any_of 6"   => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_any_of(input, six, backend: b) },
      "prepared set 4"  => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_any_of(input, prepared4, backend: b) },
      "prepared set 6"  => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_any_of(input, prepared6, backend: b) },
      "prepared set 12" => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_any_of(input, prepared12, backend: b) },
      "find_byte_range" => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_byte_range(input, 0x30_u8, 0x39_u8, backend: b) },
      "find_byte_class" => ->(input : Bytes, b : SIMD::Backend) { SIMD.find_byte_class(input, SIMD::Byte::Class::ASCIIWhitespace, backend: b) },
    }
    hit = ->(name : String, position : Int32) do
      case name
      when "find_byte"       then 0x22_u8
      when "first_non_ascii" then 0x80_u8 | position.to_u8!
      when "find_any2"       then two[position % 2]
      when "find_any3"       then three[position % 3]
      when "find_any_of 4", "prepared set 4"
        four[position % 4]
      when "find_any_of 6", "prepared set 6"
        six[position % 6]
      when "prepared set 12" then twelve[position % 12]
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
          # Now every byte after the position matches too.
          (size - 1).downto(0) do |position|
            input[position] = hit.call(name, position)
            got = op.call(input, backend)
            fail "#{name} size=#{size} matches from #{position} on, backend=#{backend}: got #{got.inspect}" unless got == position
          end
        end

        left = Bytes.new(size + 48, filler)
        right = Bytes.new(size + 48, 0x68_u8)
        right[16, size].copy_from(left[16, size])
        a = left[16, size]
        b = right[16, size]
        SIMD.first_mismatch(a, b, backend: backend).should be_nil
        SIMD.last_mismatch(a, b, backend: backend).should be_nil
        size.times do |position|
          b[position] = 0x41_u8
          got = SIMD.first_mismatch(a, b, backend: backend)
          fail "first_mismatch size=#{size} position=#{position} backend=#{backend}: got #{got.inspect}" unless got == position
          last = SIMD.last_mismatch(a, b, backend: backend)
          fail "last_mismatch size=#{size} position=#{position} backend=#{backend}: got #{last.inspect}" unless last == position
          b[position] = filler
        end
        (size - 1).downto(0) do |position|
          b[position] = 0x41_u8
          got = SIMD.first_mismatch(a, b, backend: backend)
          fail "first_mismatch size=#{size} mismatches from #{position} on, backend=#{backend}: got #{got.inspect}" unless got == position
        end
        b.fill(filler)
        size.times do |position|
          b[position] = 0x41_u8
          last = SIMD.last_mismatch(a, b, backend: backend)
          fail "last_mismatch size=#{size} mismatches up to #{position}, backend=#{backend}: got #{last.inspect}" unless last == position
        end
      end
    end
  end

  # NEON compares two 64-byte steps per iteration and finishes with an
  # overlapping pair or step. Lengths up to 330 leave every remainder after one
  # and two iterations. A second difference after the first must not win, in
  # the same vector or in a later one that overlaps it.
  it "return the first of two differences at every length up to 330" do
    rng = Random.new(77)
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      (1..330).each do |size|
        left = Bytes.new(size + 5) { rng.rand(256).to_u8 }
        right = Bytes.new(size + 9)
        a = left[5, size]
        b = right[9, size]
        b.copy_from(a)
        SIMD.first_mismatch(a, b, backend: backend).should be_nil
        SIMD.equal_bytes?(a, b, backend: backend).should be_true
        size.times do |first|
          {first + 1, first + 16, first + rng.rand(size), size - 1}.each do |second|
            b[first] = a[first] ^ 0x01_u8
            b[second] = a[second] ^ 0x80_u8 if first < second < size
            got = SIMD.first_mismatch(a, b, backend: backend)
            fail "size=#{size} first=#{first} second=#{second} backend=#{backend}: got #{got.inspect}" unless got == first
            b[second] = a[second] if second < size
            b[first] = a[first]
          end
        end
      end
    end
  end

  it "returns the greatest differing byte even across blocks and long equal suffixes" do
    rng = Random.new(123)
    {16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513, 8193}.each do |n|
      a = Bytes.new(n + 1) { rng.rand(0..255).to_u8 }[1, n]
      b = Bytes.new(n + 3)[3, n]
      b.copy_from(a)
      # Aligned and unaligned differences, including embedded NULs.
      a[2] = 0_u8
      b[2] = 1_u8
      {11, 15, 16, 31, 32, 63, 64, 255, 256, 511, 512, n - 1}.each do |i|
        next if i >= n
        b[i] = a[i] ^ 0x80_u8
        expected = (n - 1).downto(0).find { |j| a[j] != b[j] }
        ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
          SIMD.last_mismatch(a, b, backend: backend).should eq(expected)
          SIMD.last_mismatch(b, a, backend: backend).should eq(expected)
          SIMD.last_mismatch(a, a, backend: backend).should be_nil
        end
      end
    end
  end

  # The AVX-512 job runs this spec under SDE on hosts where the external
  # byte guard suite can only exercise the narrower kernels.
  it "keeps both reverse scan inputs in bounds at independent guards and readable page crossings" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      Test::Support::MismatchGuards.check(backend).should be > 0
    end
  end

  it "validates both byte lengths and explicit backends before reporting a route" do
    SIMD::Backend.each do |backend|
      events = SIMD::CPU.capture_dispatch do
        if SIMD::CPU.supported?(backend)
          expect_raises(ArgumentError, /length mismatch/) { SIMD.last_mismatch(Bytes.empty, Bytes[1], backend: backend) }
          expect_raises(ArgumentError, /length mismatch/) { SIMD.last_mismatch("é", "a", backend: backend) }
        else
          expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.last_mismatch(Bytes.empty, Bytes.empty, backend: backend) }
          expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.last_mismatch("", "x", backend: backend) }
        end
      end
      events.should be_empty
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

  # Bytes next to both limits of the range, with and without the highest bit.
  it "counts ranges with any limits" do
    random = Random::PCG32.new(11_u64)
    limits = [0, 1, 0x2f, 0x7e, 0x7f, 0x80, 0x81, 0xc0, 0xfe, 0xff].map(&.to_u8)
    limits.each do |low|
      limits.each do |high|
        next if low > high
        bytes = [low, low &- 1, low &+ 1, high, high &- 1, high &+ 1, low ^ 0x80, high ^ 0x80, 0_u8, 0xff_u8]
        input = Bytes.new(80) { bytes.sample(random) }
        ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
          (0..80).each do |size|
            got = SIMD.count_byte_range(input[0, size], low, high, backend: backend)
            expected = SIMD::Scalar.count_byte_range(input[0, size], low, high)
            fail "size=#{size} range=#{low}..#{high} backend=#{backend}: got #{got}, expected #{expected}" unless got == expected
          end
        end
      end
    end
  end

  # The three counters beside inaccessible pages. When every byte matches, a byte lane counts to its limit (NEON adds
  # the lanes up after 254 steps of 64 bytes), so the last lengths go past that.
  it "counts bytes, ranges and classes at every length without reading outside the input" do
    random = Random::PCG32.new(7_u64)
    text = Bytes.new(600) { " \t\n09aAfFzZ_\u{0}\u{7f}".to_slice.sample(random) }
    classes = SIMD::Byte::Class.values
    check = ->(input : Bytes, place : String) do
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        got = [SIMD.count_byte(input, 0x20_u8, backend: backend), SIMD.count_byte(input, 0_u8, backend: backend),
               SIMD.count_byte_range(input, 0x30_u8, 0x41_u8, backend: backend)] +
              classes.map { |byte_class| SIMD.count_byte_class(input, byte_class, backend: backend) }
        expected = [SIMD::Scalar.count_byte(input, 0x20_u8), SIMD::Scalar.count_byte(input, 0_u8),
                    SIMD::Scalar.count_byte_range(input, 0x30_u8, 0x41_u8)] +
                   classes.map { |byte_class| SIMD::Scalar.count_byte_class(input, byte_class) }
        fail "size=#{input.size} #{place} backend=#{backend}: got #{got}, expected #{expected}" unless got == expected
      end
    end
    (0..600).each do |size|
      Test::Support.with_guarded_end { |stop| (stop - size).copy_from(text.to_unsafe, size); check.call(Bytes.new(stop - size, size), "before a page") }
      Test::Support.with_guarded_start { |start| start.copy_from(text.to_unsafe, size); check.call(Bytes.new(start, size), "after a page") }
    end
    {0x20_u8, 0x30_u8, 0x41_u8}.each do |byte|
      full = Bytes.new(33_000, byte)
      {16_255, 16_256, 16_257, 16_319, 16_320, 16_321, 16_384, 32_512, 32_513, 32_577, 33_000}.each { |size| check.call(full[0, size], "all #{byte}") }
    end
  end
end
