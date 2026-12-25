require "./spec-helper"
{% unless flag?(:win32) %}
  require "c/sys/mman"
{% end %}

private BACKENDS = [SIMD::Backend::Auto] + explicit_backends
private UNSET    = 0x5A5A5A5A_u32

# `count` elements of type T that start `odd` bytes into their own memory.
private def shifted(count : Int32, odd : Int32, _type : T.class) : Slice(T) forall T
  Slice(T).new((Bytes.new(count * sizeof(T) + 8).to_unsafe + odd).as(Pointer(T)), count)
end

private def values(count : Int32, odd = 0) : Slice(UInt32)
  slice = shifted(count, odd, UInt32)
  count.times { |i| slice[i] = i.to_u32 &* 2_654_435_761_u32 &+ 17 }
  slice
end

{% unless flag?(:win32) || flag?(:bits32) %}
  # Element 2**29 is byte 2**31 and element 2**30 is byte 2**32, so an offset
  # scaled in 32 bits would reach the wrong place. The mapping is longer than
  # that, but only the pages a test touches take memory.
  private FAR_COUNT  = (1 << 30) + 16
  private FAR_PLACES = [0, 1 << 29, (1 << 29) + 1, (1 << 29) - 1, 1 << 30, FAR_COUNT - 1, 5]

  private def with_far_memory(& : Slice(UInt32) ->)
    flags = LibC::MAP_PRIVATE | LibC::MAP_ANON {% if flag?(:linux) %} | 0x4000 {% end %} # MAP_NORESERVE
    map = LibC.mmap(nil, LibC::SizeT.new(FAR_COUNT) * 4, LibC::PROT_READ | LibC::PROT_WRITE, flags, -1, 0)
    raise "mmap failed" if map == LibC::MAP_FAILED
    begin
      yield Slice(UInt32).new(map.as(UInt32*), FAR_COUNT)
    ensure
      LibC.munmap(map, LibC::SizeT.new(FAR_COUNT) * 4)
    end
  end
{% end %}

describe "SIMD.gather" do
  it "copies each indexed element at every length, order and byte offset" do
    random = Random.new(5)
    orders = {
      ->(i : Int32) { random.rand(301) },
      ->(i : Int32) { i % 301 },
      ->(i : Int32) { 300 - i % 301 },
      ->(i : Int32) { i // 9 % 2 * 300 },
    }
    ((0..70).to_a + [127, 128, 129, 1000]).each do |n|
      {0, 1, 2, 7}.each do |odd|
        source = values(301, odd)
        indices = shifted(n, odd, Int32)
        orders.each do |order|
          n.times { |i| indices[i] = order.call(i) }
          before = {source.dup, indices.dup}
          BACKENDS.each do |backend|
            room = shifted(n + 32, odd, UInt32)
            room.fill(UNSET)
            SIMD.gather(room[16, n], source, indices, backend: backend)
            n.times { |i| fail "#{backend} n=#{n} odd=#{odd} i=#{i}" unless room[16 + i] == source[indices[i]] }
            room[0, 16].all?(UNSET).should be_true
            room[16 + n, 16].all?(UNSET).should be_true
          end
          {source, indices}.should eq(before)
        end
      end
    end
  end

  it "names the first bad index and leaves the output unchanged" do
    source = values(50)
    ((1..40).to_a + [64, 65, 100]).each do |n|
      indices = Slice(Int32).new(n) { |i| i * 7 % 50 }
      dst = Slice(UInt32).new(n, UNSET)
      BACKENDS.each do |backend|
        n.times do |i|
          kept = indices[i]
          {-1, 50, Int32::MIN, Int32::MAX}.each do |bad|
            indices[i] = bad
            error = expect_raises(ArgumentError) { SIMD.gather(dst, source, indices, backend: backend) }
            error.message.should eq("index #{bad} at position #{i} is outside the source of 50 elements")
          end
          # A later bad index does not hide the first.
          indices[n - 1] = -9
          expect_raises(ArgumentError, "position #{i} ") { SIMD.gather(dst, source, indices, backend: backend) }
          indices[n - 1] = (n - 1) * 7 % 50
          indices[i] = kept
        end
        dst.all?(UNSET).should be_true
      end
    end
  end

  it "accepts empty input, and rejects every index into an empty source" do
    none = Slice(UInt32).new(0)
    BACKENDS.each do |backend|
      SIMD.gather(none, none, Slice(Int32).new(0), backend: backend)
      SIMD.gather(none, values(3), Slice(Int32).new(0), backend: backend)
      {1, 9, 40}.each do |n|
        expect_raises(ArgumentError, "index 0 at position 0 is outside the source of 0 elements") do
          SIMD.gather(Slice(UInt32).new(n), none, Slice(Int32).new(n), backend: backend)
        end
      end
    end
  end

  it "rejects a length mismatch and any overlap with the output, but not between inputs" do
    memory = Slice(UInt32).new(80) { |i| (i % 16).to_u32 }
    before = memory.dup
    as_indices = ->(from : Int32, n : Int32) { Slice(Int32).new((memory.to_unsafe + from).as(Int32*), n) }
    other = Slice(Int32).new(16) { |i| i }
    BACKENDS.each do |backend|
      expect_raises(ArgumentError, "length mismatch") { SIMD.gather(memory[0, 15], memory[20, 16], other, backend: backend) }
      {0, 1, 15}.each do |by|
        expect_raises(ArgumentError, "overlaps source") { SIMD.gather(memory[by, 16], memory[0, 16], other, backend: backend) }
        expect_raises(ArgumentError, "overlaps source") { SIMD.gather(memory[0, 16], memory[by, 16], other, backend: backend) }
        expect_raises(ArgumentError, "overlaps indices") { SIMD.gather(memory[by, 16], memory[40, 16], as_indices.call(0, 16), backend: backend) }
        expect_raises(ArgumentError, "overlaps indices") { SIMD.gather(memory[0, 16], memory[40, 16], as_indices.call(by, 16), backend: backend) }
      end
      memory.should eq(before)

      dst = Slice(UInt32).new(16)
      SIMD.gather(dst, memory[0, 16], as_indices.call(0, 16), backend: backend)
      dst.should eq(before[0, 16])
      # Neighbours touch without overlapping.
      SIMD.gather(memory[16, 16], memory[0, 16], as_indices.call(32, 16), backend: backend)
      memory.should eq(before)
    end
  end

  {% unless flag?(:win32) || flag?(:bits32) %}
    it "reaches elements past 2 and 4 GiB" do
      with_far_memory do |source|
        FAR_PLACES.each_with_index { |at, i| source[at] = 100_u32 + i }
        # Seven turns bring each place to each position in a block of eight.
        {7, 8, 21}.each do |n|
          7.times do |turn|
            indices = Slice(Int32).new(n) { |i| FAR_PLACES[(i + turn) % 7] }
            BACKENDS.each do |backend|
              dst = Slice(UInt32).new(n)
              SIMD.gather(dst, source, indices, backend: backend)
              dst.should eq(Slice(UInt32).new(n) { |i| 100_u32 + (i + turn) % 7 })
            end
          end
        end
      end
    end
  {% end %}
end

describe "SIMD.scatter" do
  it "writes in index order at every length, order and byte offset" do
    random = Random.new(6)
    orders = {
      ->(i : Int32) { random.rand(301) },
      ->(i : Int32) { i % 301 },
      ->(i : Int32) { 300 - i % 301 },
      # Repeats next to each other, inside a block of eight and across blocks.
      ->(i : Int32) { i // 2 % 301 },
      ->(i : Int32) { i % 3 * 150 },
      ->(i : Int32) { i % 9 * 37 },
      ->(i : Int32) { random.rand(5) },
      ->(i : Int32) { 300 },
    }
    ((0..70).to_a + [127, 128, 129, 1000]).each do |n|
      {0, 1, 2, 7}.each do |odd|
        source = values(n, odd)
        indices = shifted(n, odd, Int32)
        orders.each do |order|
          n.times { |i| indices[i] = order.call(i) }
          before = {source.dup, indices.dup}
          # Elements that no index names keep their value.
          expected = Slice(UInt32).new(301 + 32, UNSET)
          n.times { |i| expected[16 + indices[i]] = source[i] }
          BACKENDS.each do |backend|
            room = shifted(301 + 32, odd, UInt32)
            room.fill(UNSET)
            SIMD.scatter(room[16, 301], source, indices, backend: backend)
            fail "#{backend} n=#{n} odd=#{odd}" unless room == expected
          end
          {source, indices}.should eq(before)
        end
      end
    end
  end

  it "keeps the last value where an index repeats" do
    BACKENDS.each do |backend|
      dst = Slice(UInt32).new(4, UNSET)
      SIMD.scatter(dst, Slice[2_u32, 5_u32], Slice[3, 3], backend: backend)
      dst.should eq(Slice[UNSET, UNSET, UNSET, 5_u32])
    end
  end

  it "names the first bad index and leaves the output unchanged" do
    ((1..40).to_a + [64, 65, 100]).each do |n|
      source = values(n)
      indices = Slice(Int32).new(n) { |i| i * 7 % 50 }
      dst = Slice(UInt32).new(50, UNSET)
      BACKENDS.each do |backend|
        n.times do |i|
          kept = indices[i]
          {-1, 50, Int32::MIN, Int32::MAX}.each do |bad|
            indices[i] = bad
            error = expect_raises(ArgumentError) { SIMD.scatter(dst, source, indices, backend: backend) }
            error.message.should eq("index #{bad} at position #{i} is outside the destination of 50 elements")
          end
          # A later bad index does not hide the first.
          indices[n - 1] = -9
          expect_raises(ArgumentError, "position #{i} ") { SIMD.scatter(dst, source, indices, backend: backend) }
          indices[n - 1] = (n - 1) * 7 % 50
          indices[i] = kept
        end
        dst.all?(UNSET).should be_true
      end
    end
  end

  it "accepts empty input, and rejects every index into an empty destination" do
    none = Slice(UInt32).new(0)
    BACKENDS.each do |backend|
      SIMD.scatter(none, none, Slice(Int32).new(0), backend: backend)
      kept = values(3)
      SIMD.scatter(kept, none, Slice(Int32).new(0), backend: backend)
      kept.should eq(values(3))
      {1, 9, 40}.each do |n|
        expect_raises(ArgumentError, "index 0 at position 0 is outside the destination of 0 elements") do
          SIMD.scatter(none, Slice(UInt32).new(n), Slice(Int32).new(n), backend: backend)
        end
      end
    end
  end

  it "rejects a length mismatch and any overlap with the output, but not between inputs" do
    memory = Slice(UInt32).new(80) { |i| (i % 16).to_u32 }
    before = memory.dup
    as_indices = ->(from : Int32, n : Int32) { Slice(Int32).new((memory.to_unsafe + from).as(Int32*), n) }
    other = Slice(Int32).new(16) { |i| i }
    BACKENDS.each do |backend|
      expect_raises(ArgumentError, "length mismatch") { SIMD.scatter(memory[0, 16], memory[20, 15], other, backend: backend) }
      {0, 1, 15}.each do |by|
        expect_raises(ArgumentError, "overlaps source") { SIMD.scatter(memory[by, 16], memory[0, 16], other, backend: backend) }
        expect_raises(ArgumentError, "overlaps source") { SIMD.scatter(memory[0, 16], memory[by, 16], other, backend: backend) }
        expect_raises(ArgumentError, "overlaps indices") { SIMD.scatter(memory[by, 16], memory[40, 16], as_indices.call(0, 16), backend: backend) }
        expect_raises(ArgumentError, "overlaps indices") { SIMD.scatter(memory[0, 16], memory[40, 16], as_indices.call(by, 16), backend: backend) }
      end
      memory.should eq(before)

      dst = Slice(UInt32).new(16)
      SIMD.scatter(dst, memory[0, 16], as_indices.call(0, 16), backend: backend)
      dst.should eq(before[0, 16])
      # Neighbours touch without overlapping.
      SIMD.scatter(memory[16, 16], memory[0, 16], as_indices.call(32, 16), backend: backend)
      memory.should eq(before)
    end
  end

  {% unless flag?(:win32) || flag?(:bits32) %}
    it "reaches elements past 2 and 4 GiB" do
      with_far_memory do |dst|
        {7, 8, 21}.each do |n|
          source = values(n)
          7.times do |turn|
            indices = Slice(Int32).new(n) { |i| FAR_PLACES[(i + turn) % 7] }
            BACKENDS.each do |backend|
              FAR_PLACES.each { |at| dst[at] = 0_u32 }
              SIMD.scatter(dst, source, indices, backend: backend)
              # The last seven elements name each place once.
              (n - 7...n).each { |i| dst[indices[i]].should eq(source[i]) }
            end
          end
        end
      end
    end
  {% end %}
end
