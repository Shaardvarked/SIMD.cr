require "./spec-helper"
require "./support/guard-page"

# `masked_load`, `masked_store`, and `gather` and `scatter` with a mask. x86-64
# runs AVX2 or AVX512 kernels, AArch64 NEON or SVE ones, and the rest is plain
# Crystal. `tools/AVX-512-specs.mjs` finds this file by the word AVX512.
private alias Words = Slice(UInt32)
private alias Places = Slice(Int32)

private UNSET   = 0x5A5A5A5A_u32
private FILL    = 0xA1B2C3D4_u32
private LENGTHS = (0..70).to_a + [127, 128, 129, 1000]
private INDEXED = 301 # elements in the slice that indices point into

module Test::MaskedAccess
  enum Call
    Load
    Store
    Gather
    Scatter

    def indexed? : Bool
      gather? || scatter?
    end

    # The name in the errors that this call raises.
    def label : String
      indexed? ? to_s.downcase : "masked_#{to_s.downcase}"
    end

    # The slice that the indices point into, in errors.
    def slice : String
      gather? ? "source" : "destination"
    end
  end
end

{% if flag?(:x86_64) %}
  module SIMD::CPU
    # :nodoc:
    def self._masked_spec_vpmaskmov_stores(features : Feature, hardware : Feature, amd : Bool) : Bool
      vpmaskmov_stores?(features, hardware, amd)
    end

    # :nodoc:
    def self._masked_spec_amd : Bool
      amd?
    end

    # :nodoc:
    def self._masked_spec_vendor : String
      _, b, c, d = cpuid(0_u32, 0_u32)
      String.build { |name| {b, d, c}.each { |part| name.write_bytes(part, IO::ByteFormat::LittleEndian) } }
    end
  end
{% end %}

private alias Call = Test::MaskedAccess::Call

# One way to run a call: through a backend, or straight to a kernel that `Auto`
# does not pick on this machine. `min` is the fewest lanes it takes.
private record Way, name : String, min : Int32, run : Proc(Words, Words, Places, Bytes, UInt32, Nil)

private WAYS = Call.values.to_h do |call|
  ways = ([SIMD::Backend::Auto] + explicit_backends).map do |backend|
    run = case call
          in .load?    then ->(d : Words, s : Words, x : Places, m : Bytes, f : UInt32) { SIMD.masked_load(d, s, mask: m, fill: f, backend: backend) }
          in .store?   then ->(d : Words, s : Words, x : Places, m : Bytes, f : UInt32) { SIMD.masked_store(d, s, mask: m, backend: backend) }
          in .gather?  then ->(d : Words, s : Words, x : Places, m : Bytes, f : UInt32) { SIMD.gather(d, s, x, mask: m, fill: f, backend: backend) }
          in .scatter? then ->(d : Words, s : Words, x : Places, m : Bytes, f : UInt32) { SIMD.scatter(d, s, x, mask: m, backend: backend) }
          end
    Way.new(backend.to_s, 0, run)
  end
  {% if flag?(:x86_64) %}
    # An AVX2 store runs one of these two, by the CPU and the switch.
    if call.store?
      if SIMD::CPU.vpmaskmov?
        ways << Way.new("vpmaskmovd", 8, ->(d : Words, s : Words, x : Places, m : Bytes, f : UInt32) { SIMD::X86::AVX2.masked_store(d, s, m) })
      end
      ways << Way.new("cmov", 16, ->(d : Words, s : Words, x : Places, m : Bytes, f : UInt32) { SIMD::X86::AVX2.masked_store_cmov(d, s, m) })
    end
  {% end %}
  {call, ways}
end

private def each_way(call : Call, n : Int32, & : Way ->) : Nil
  WAYS[call].each { |way| yield way if n >= way.min }
end

# `count` elements of type T that start `odd` bytes into their own memory.
private def shifted(count : Int32, odd : Int32, _type : T.class) : Slice(T) forall T
  Slice(T).new((Bytes.new(count * sizeof(T) + 8).to_unsafe + odd).as(Pointer(T)), count)
end

private def values(count : Int32, odd = 0) : Words
  slice = shifted(count, odd, UInt32)
  count.times { |i| slice[i] = i.to_u32 &* 2_654_435_761_u32 &+ 17 }
  slice
end

private def on?(mask : Bytes, i : Int32) : Bool
  mask[i // 8].bit(i % 8) == 1
end

private def mask_of(n : Int32, & : Int32 -> Bool) : Bytes
  mask = Bytes.new((n + 7) // 8)
  n.times { |i| mask[i // 8] |= 1_u8 << (i % 8) if yield i }
  mask
end

private def masks(n : Int32, random : Random) : Array(Bytes)
  one = n > 0 ? random.rand(n) : 0
  [
    mask_of(n) { false }, mask_of(n) { true }, mask_of(n, &.odd?), mask_of(n) { |i| i // 5 % 2 == 0 },
    mask_of(n) { |i| i == one }, mask_of(n) { |i| i != one }, mask_of(n) { random.next_bool },
  ]
end

# What `dst` must hold after the call, one lane at a time.
private def expected(call : Call, dst : Words, src : Words, indices : Places, mask : Bytes) : Words
  result = dst.dup
  (call.scatter? ? src.size : dst.size).times do |i|
    if on?(mask, i)
      case call
      in .load?, .store? then result[i] = src[i]
      in .gather?        then result[i] = src[indices[i]]
      in .scatter?       then result[indices[i]] = src[i]
      end
    elsif call.load? || call.gather?
      result[i] = FILL
    end
  end
  result
end

private BAD = {-1, INDEXED, Int32::MIN, Int32::MAX}

describe "masked access" do
  Call.each do |call|
    describe call.label do
      it "matches one lane at a time at every length, byte offset and mask" do
        random = Random.new(call.value)
        LENGTHS.each do |n|
          {0, 1, 2, 7}.each do |odd|
            src = values(call.gather? ? INDEXED : n, odd)
            size = call.scatter? ? INDEXED : n
            masks(n, random).each do |plain|
              mask = shifted(plain.size, odd, UInt8)
              mask.copy_from(plain)
              indices = shifted(n, odd, Int32)
              n.times { |i| indices[i] = on?(mask, i) ? random.rand(INDEXED) : BAD.sample(random) }
              before = {src.dup, indices.dup, mask.dup}
              wanted = expected(call, Words.new(size, UNSET), src, indices, mask)
              each_way(call, n) do |way|
                room = shifted(size + 32, odd, UInt32)
                room.fill(UNSET)
                way.run.call(room[16, size], src, indices, mask, FILL)
                fail "#{way.name} n=#{n} odd=#{odd} mask=#{mask}" unless room[16, size] == wanted
                fail "#{way.name} n=#{n} odd=#{odd} wrote outside" unless room[0, 16].all?(UNSET) && room[16 + size, 16].all?(UNSET)
              end
              fail "n=#{n} changed an input" unless {src, indices, mask} == before
            end
          end
        end
      end

      it "gives the same result when inputs overlap each other" do
        # Values that are also valid indices and, as bytes, any mask.
        memory = Words.new(80) { |i| (i * 7 % 40).to_u32 }
        {5, 16, 33, 40}.each do |n|
          mask = Slice(UInt8).new(memory.to_unsafe.as(UInt8*), (n + 7) // 8).dup
          mask[-1] &= 0xff_u8 >> (8 - n % 8) if n % 8 != 0
          Slice.new(memory.to_unsafe.as(UInt8*), mask.size).copy_from(mask)
          next unless (0...n).all? { |i| memory[i] < 40 || !on?(mask, i) }
          inputs = memory[0, 40]
          indices = Slice.new(memory.to_unsafe.as(Int32*), n)
          shared = Slice.new(memory.to_unsafe.as(UInt8*), mask.size)
          src = call.gather? ? inputs : inputs[0, n]
          dst = Words.new(call.scatter? ? 40 : n, UNSET)
          wanted = expected(call, dst, src.dup, indices.dup, mask)
          each_way(call, n) do |way|
            dst.fill(UNSET)
            way.run.call(dst, src, indices, shared, FILL)
            fail "#{way.name} n=#{n}" unless dst == wanted
          end
        end
      end

      it "rejects a wrong length, a wrong mask and a destination that overlaps an input" do
        n = 40
        words = Words.new(400, UNSET)
        dst, src = words[0, n], values(n)
        indices = Places.new(n) { |i| i }
        mask = Bytes.new(5, 0xff_u8)
        WAYS[call].each do |way|
          next if way.min > 0 # a kernel, which checks nothing
          run = ->(d : Words, s : Words, x : Places, m : Bytes) { way.run.call(d, s, x, m, FILL) }
          case call
          when .load?, .store?
            expect_raises(ArgumentError, "length mismatch") { run.call(dst, src[0, n - 1], indices, mask) }
          when .gather?
            expect_raises(ArgumentError, "length mismatch") { run.call(dst, src, indices[0, n - 1], mask) }
          else
            expect_raises(ArgumentError, "length mismatch") { run.call(dst, src[0, n - 1], indices, mask) }
          end
          expect_raises(ArgumentError, "packed mask length mismatch") { run.call(dst, src, indices, mask[0, 4]) }
          expect_raises(ArgumentError, "packed mask length mismatch") { run.call(dst, src, indices, Bytes.new(6)) }
          expect_raises(ArgumentError, "nonzero packed mask padding") { run.call(dst[0, 9], src[0, 9], indices[0, 9], Bytes[0x01, 0x81]) }

          # Even with the mask all off.
          off = Bytes.new(5)
          {-39, -1, 0, 1, 39}.each do |by|
            near = words[100 + by, n]
            unless call.load? && by == 0
              expect_raises(ArgumentError, "#{call.label} destination overlaps source") { run.call(near, words[100, n], indices, off) }
            end
            if call.indexed?
              expect_raises(ArgumentError, "#{call.label} destination overlaps indices") do
                run.call(near, src, Slice.new((words.to_unsafe + 100).as(Int32*), n), off)
              end
            end
          end
          {0, 1, 155, 159}.each do |at|
            expect_raises(ArgumentError, "#{call.label} destination overlaps mask") do
              run.call(dst, src, indices, Slice.new(words.to_unsafe.as(UInt8*) + at, 5).tap(&.fill(0_u8)))
            end
            words.fill(UNSET)
          end
        end
        words.all?(UNSET).should be_true
      end

      it "raises the error that comes first in the contract" do
        n = 16
        words = Words.new(200, UNSET)
        dst = words[0, n]
        locked = Slice.new(dst.to_unsafe, n, read_only: true)
        negative = Slice(UInt32).new(words.to_unsafe, -1)
        indices = Places.new(n, 99)
        good, bad_mask = Bytes.new(2, 0xff_u8), Bytes.new(3)
        over_mask = Slice.new(words.to_unsafe.as(UInt8*), 2)
        # Each call has the error it names and every later one that fits.
        shorter = call.gather? ? indices[0, 3] : indices
        src = call.gather? ? dst : dst[0, 3]
        WAYS[call].each do |way|
          next if way.min > 0
          expect_raises(ArgumentError, "length mismatch") { way.run.call(locked, src, shorter, bad_mask, FILL) }
          if call.gather?
            expect_raises(ArgumentError, "non-negative") { way.run.call(locked, negative, indices, bad_mask, FILL) }
          elsif call.scatter?
            expect_raises(ArgumentError, "non-negative") { way.run.call(negative, dst, indices, bad_mask, FILL) }
          end
          expect_raises(ArgumentError, "read-only") { way.run.call(locked, dst, indices, bad_mask, FILL) }
          expect_raises(ArgumentError, "packed mask length mismatch") { way.run.call(dst, words[1, n], indices, bad_mask, FILL) }
          expect_raises(ArgumentError, "overlaps source") { way.run.call(dst, words[1, n], indices, over_mask, FILL) }
          if call.indexed?
            as_indices = Slice.new(dst.to_unsafe.as(Int32*), n)
            expect_raises(ArgumentError, "overlaps indices") { way.run.call(dst, words[50, n], as_indices, over_mask, FILL) }
          end
          expect_raises(ArgumentError, "overlaps mask") { way.run.call(dst, words[50, n], indices, over_mask, FILL) }
          if call.indexed?
            expect_raises(ArgumentError, "index 99 at position 0") { way.run.call(dst, words[50, n], indices, good, FILL) }
          end
        end
        unsupported = SIMD::Backend.values.find { |backend| !SIMD::CPU.supported?(backend) }.not_nil!
        expect_raises(ArgumentError, "unsupported SIMD backend") do
          case call
          in .load?    then SIMD.masked_load(locked, src, mask: bad_mask, backend: unsupported)
          in .store?   then SIMD.masked_store(locked, src, mask: bad_mask, backend: unsupported)
          in .gather?  then SIMD.gather(locked, src, shorter, mask: bad_mask, backend: unsupported)
          in .scatter? then SIMD.scatter(locked, src, shorter, mask: bad_mask, backend: unsupported)
          end
        end
        words.all?(UNSET).should be_true
      end

      it "stays inside every slice, next to unreadable pages" do
        ((0..70).to_a + [129, 257]).each do |n|
          Test::Support.with_four_guards do |p1, p2, p3, p4, at_end|
            place = ->(pointer : UInt8*, bytes : Int32) { at_end ? pointer - bytes : pointer }
            dst = Slice.new(place.call(p1, n * 4).as(UInt32*), n)
            src = Slice.new(place.call(p2, n * 4).as(UInt32*), n)
            indices = Slice.new(place.call(p3, n * 4).as(Int32*), n)
            mask = Slice.new(place.call(p4, (n + 7) // 8), (n + 7) // 8)
            src.copy_from(values(n))
            {mask_of(n) { true }, mask_of(n) { |i| i % 3 != 1 }}.each do |lanes|
              mask.copy_from(lanes)
              # An index that is off names the unreadable page before or after.
              n.times { |i| indices[i] = on?(mask, i) ? n - 1 - i : (at_end ? n : -1) }
              wanted = expected(call, Words.new(n, UNSET), src, indices, mask)
              each_way(call, n) do |way|
                dst.fill(UNSET)
                way.run.call(dst, src, indices, mask, FILL)
                fail "#{way.name} n=#{n} at_end=#{at_end}" unless dst == wanted
              end
            end
          end
        end
      end

      # The elements that no active lane uses are on an unreadable page, inside the
      # slice: `src` of a load or gather, `dst` of a store or scatter.
      it "never touches an element that is off, at any place in a block" do
        random = Random.new(call.value + 9)
        reads = call.load? || call.gather?
        {true, false}.each do |at_end|
          run = ->(edge_of_page : UInt8*) do
            (1..70).each do |n|
              other = Words.new(n)
              (0..{n, 33}.min).each do |kept|
                # `kept` elements are readable, at the start or at the end.
                first = at_end ? edge_of_page - kept * 4 : edge_of_page - (n - kept) * 4
                split = Slice.new(first.as(UInt32*), n)
                readable = at_end ? (0...kept) : (n - kept...n)
                {mask_of(n) { |i| readable.includes?(i) }, mask_of(n) { |i| readable.includes?(i) && random.next_bool }}.each do |mask|
                  indices = Places.new(n) { |i| i }
                  each_way(call, n) do |way|
                    if reads
                      readable.each { |i| split[i] = i.to_u32 + 7 }
                      other.fill(UNSET)
                      way.run.call(other, split, indices, mask, FILL)
                      fail "#{way.name} n=#{n} kept=#{kept}" unless (0...n).all? { |i| other[i] == (on?(mask, i) ? i.to_u32 + 7 : FILL) }
                    else
                      readable.each { |i| split[i] = UNSET }
                      n.times { |i| other[i] = i.to_u32 + 7 }
                      way.run.call(split, other, indices, mask, FILL)
                      fail "#{way.name} n=#{n} kept=#{kept}" unless readable.all? { |i| split[i] == (on?(mask, i) ? i.to_u32 + 7 : UNSET) }
                    end
                  end
                end
              end
            end
          end
          at_end ? Test::Support.with_guarded_end { |edge| run.call(edge) } : Test::Support.with_guarded_start { |edge| run.call(edge) }
        end
      end
    end
  end

  describe "masked_load" do
    it "fills 0 by default" do
      dst = Words.new(3, UNSET)
      SIMD.masked_load(dst, Slice[1_u32, 2_u32, 3_u32], mask: Bytes[0b101])
      dst.should eq(Slice[1_u32, 0_u32, 3_u32])
    end

    it "gives the same result onto its own source" do
      random = Random.new(3)
      (0..70).each do |n|
        {0, 1, 2, 7}.each do |odd|
          masks(n, random).each do |mask|
            wanted = expected(Call::Load, Words.new(n), values(n), Places.new(0), mask)
            each_way(Call::Load, n) do |way|
              both = values(n, odd)
              way.run.call(both, both, Places.new(0), mask, FILL)
              fail "#{way.name} n=#{n} odd=#{odd} mask=#{mask}" unless both == wanted
            end
          end
        end
      end
    end
  end

  describe "gather" do
    it "ignores the index of a lane that is off" do
      dst = Words.new(3, UNSET)
      SIMD.gather(dst, Slice[10_u32, 20_u32, 30_u32], Slice[2, -1, 0], mask: Bytes[0b101])
      dst.should eq(Slice[30_u32, 0_u32, 10_u32])
    end
  end

  describe "scatter" do
    it "keeps the last active value where an index repeats" do
      # Side by side, in one block, in two blocks, and where the last block
      # overlaps the one before it.
      { {2, 0, 1}, {16, 2, 9}, {40, 3, 30}, {40, 21, 27}, {20, 5, 17}, {9, 1, 8} }.each do |n, first, second|
        src = Words.new(n) { |i| 100_u32 + i }
        indices = Places.new(n) { |i| i == first || i == second ? 3 : 4 + i }
        {true, false}.each do |both|
          mask = mask_of(n) { |i| both || i != second }
          each_way(Call::Scatter, n) do |way|
            dst = Words.new(n + 4, UNSET)
            way.run.call(dst, src, indices, mask, FILL)
            fail "#{way.name} n=#{n} #{first} #{second}" unless dst[3] == src[both ? second : first]
          end
        end
      end
    end
  end

  {Call::Gather, Call::Scatter}.each do |call|
    describe call.label do
      it "checks every active index before the first write, and only those" do
        random = Random.new(4)
        ((1..40).to_a + [64, 65, 100, 129]).each do |n|
          size = call.scatter? ? 50 : n
          src = values(call.gather? ? 50 : n)
          {mask_of(n) { true }, mask_of(n, &.even?), mask_of(n, &.odd?), mask_of(n) { random.next_bool }}.each do |mask|
            indices = Places.new(n) { |i| i * 7 % 50 }
            each_way(call, n) do |way|
              dst = Words.new(size, UNSET)
              n.times do |i|
                kept = indices[i]
                {-1, 50, Int32::MIN, Int32::MAX}.each do |bad|
                  indices[i] = bad
                  if on?(mask, i)
                    error = expect_raises(ArgumentError) { way.run.call(dst, src, indices, mask, FILL) }
                    error.message.should eq("index #{bad} at position #{i} is outside the #{call.slice} of 50 elements")
                  else
                    way.run.call(dst, src, indices, mask, FILL)
                    dst.fill(UNSET)
                  end
                end
                indices[i] = kept
              end
              fail "#{way.name} n=#{n} wrote before it raised" unless dst.all?(UNSET)
            end
          end
        end
      end

      it "names the first bad index that is on" do
        {5, 12, 40}.each do |n|
          indices = Places.new(n) { |i| {1, 3, 4}.includes?(i) ? -i : 0 }
          mask = mask_of(n) { |i| i != 1 }
          each_way(call, n) do |way|
            expect_raises(ArgumentError, "index -3 at position 3 is outside the #{call.slice} of #{n} elements") do
              way.run.call(Words.new(n), Words.new(n), indices, mask, FILL)
            end
          end
        end
      end

      it "accepts an empty indexed slice when every lane is off" do
        none = Words.new(0)
        {0, 1, 7, 8, 9, 16, 40, 100}.each do |n|
          each_way(call, n) do |way|
            other = Words.new(n, UNSET)
            dst, src = call.gather? ? {other, none} : {none, other}
            indices = Places.new(n)
            way.run.call(dst, src, indices, Bytes.new((n + 7) // 8), FILL)
            other.all?(call.gather? ? FILL : UNSET).should be_true
            n.times do |i|
              other.fill(UNSET)
              expect_raises(ArgumentError, "index 0 at position #{i} is outside the #{call.slice} of 0 elements") do
                way.run.call(dst, src, indices, mask_of(n) { |lane| lane == i }, FILL)
              end
              other.all?(UNSET).should be_true
            end
          end
        end
      end

      {% unless flag?(:win32) || flag?(:bits32) %}
        it "reaches elements past 2 and 4 GiB" do
          places = Test::Support::FAR_PLACES
          Test::Support.with_far_memory do |far|
            {7, 8, 21}.each do |n|
              7.times do |turn|
                indices = Places.new(n) { |i| places[(i + turn) % 7] }
                mask = mask_of(n) { |i| i % 3 != 1 }
                each_way(call, n) do |way|
                  places.each_with_index { |at, i| far[at] = 100_u32 + i }
                  if call.gather?
                    dst = Words.new(n)
                    way.run.call(dst, far, indices, mask, FILL)
                    fail "#{way.name} n=#{n}" unless (0...n).all? { |i| dst[i] == (on?(mask, i) ? 100_u32 + (i + turn) % 7 : FILL) }
                  else
                    wanted = places.to_h { |at| {at, far[at]} }
                    n.times { |i| wanted[indices[i]] = 500_u32 + i if on?(mask, i) }
                    way.run.call(far, Words.new(n) { |i| 500_u32 + i }, indices, mask, FILL)
                    fail "#{way.name} n=#{n}" unless places.all? { |at| far[at] == wanted[at] }
                  end
                end
              end
            end
          end
        end
      {% end %}
    end
  end

  {% if flag?(:x86_64) %}
    it "follows the switch for vpmaskmovd" do
      SIMD::CPU.vpmaskmov?.should eq(SIMD::CPU.features.vpmaskmov? && SIMD::CPU.features.avx2?)
      SIMD::CPU.hardware_features.vpmaskmov?.should eq(SIMD::CPU.hardware_features.avx2?)
      if SIMD::CPU.supported?(SIMD::Backend::AVX2)
        {8, 15, 16, 40}.each do |n|
          words, mask = Words.new(n), mask_of(n) { true }
          load = SIMD::CPU.capture_dispatch { SIMD.masked_load(Words.new(n), words, mask: mask, backend: SIMD::Backend::AVX2) }
          store = SIMD::CPU.capture_dispatch { SIMD.masked_store(Words.new(n), words, mask: mask, backend: SIMD::Backend::AVX2) }
          load.map(&.ran).should eq([SIMD::CPU.vpmaskmov? ? "avx2" : "scalar"])
          store.map(&.ran).should eq([SIMD::CPU.vpmaskmov_stores? || n >= 16 ? "avx2" : "scalar"])
        end
      end
    end

    it "stores without vpmaskmovd on AMD CPUs that have no AVX-512" do
      avx2 = SIMD::CPU::Feature::AVX2 | SIMD::CPU::Feature::VPMASKMOV
      avx512 = avx2 | SIMD::CPU::Feature::AVX512
      stores = ->(features : SIMD::CPU::Feature, hardware : SIMD::CPU::Feature, amd : Bool) do
        SIMD::CPU._masked_spec_vpmaskmov_stores(features, hardware, amd)
      end
      stores.call(avx2, avx2, false).should be_true
      stores.call(avx2, avx2, true).should be_false
      # Turning AVX-512 off does not make the CPU another one.
      stores.call(avx2, avx512, true).should be_true
      {true, false}.each do |amd|
        stores.call(SIMD::CPU::Feature::AVX2, avx512, amd).should be_false
        stores.call(SIMD::CPU::Feature::VPMASKMOV, avx512, amd).should be_false
      end
      # Not from /proc/cpuinfo, which names the real CPU even under Intel SDE.
      SIMD::CPU._masked_spec_amd.should eq(SIMD::CPU._masked_spec_vendor == "AuthenticAMD")
      SIMD::CPU.vpmaskmov_stores?.should eq(stores.call(SIMD::CPU.features, SIMD::CPU.hardware_features, SIMD::CPU._masked_spec_amd))
    end
  {% end %}
end
