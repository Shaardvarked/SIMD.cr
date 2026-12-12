require "./spec_helper"
require "./support/guard_page"
require "../tools/elementwise/comparison"

private module DirectElementwise
  # Storage group 0 is the destination. Each new source may share any
  # previous group or start a new one. A negative group shifts the source
  # one lane into an earlier input, leaving the destination disjoint.
  BINARY       = [[0, 0], [0, 1], [1, 0], [1, 1], [1, 2]]
  TERNARY      = BINARY.flat_map { |pair| (0..pair.max + 1).map { |id| pair + [id] } }
  BINARY_CASES = BINARY + [[1, -1]]
  CLAMP_CASES  = TERNARY + [[1, -1, 2], [1, 2, -1], [1, 2, -2]]
  LENGTHS      = (0..80).to_a + [95, 96, 97, 127, 128, 129, 159, 160, 161, 191, 192, 193, 255, 256, 257, 4099]
  FLOATS       = {0.0_f32, -0.0_f32, Float32::INFINITY, -Float32::INFINITY,
                  0x7f80_002a_u32.unsafe_as(Float32), 0xffc0_0041_u32.unsafe_as(Float32),
                  1_u32.unsafe_as(Float32), 0x8000_0001_u32.unsafe_as(Float32)}

  def self.value(type : T.class, i, slot, layout, bits) : T forall T
    {% if T == Float32 %}
      return FLOATS[(i + slot) % FLOATS.size] if i % 19 < FLOATS.size
      bits.unsafe_as(Float32)
    {% else %}
      {% if T == Int32 || T == UInt32 %}
        if layout.size == 2
          edge = {0_u32, UInt32::MAX, 1_u32, 0x8000_0000_u32, 0x7fff_ffff_u32}
          return T.new!(i < edge.size ? edge[(i + slot) % edge.size] : bits)
        end
      {% end %}
      # Equal or overlapping bounds use a non-decreasing sequence.
      lo, hi = layout[1].abs, layout[2].abs
      return T.new(Math.min(i, 127)) if lo == hi && slot == lo
      return i.even? ? T::MIN : T.new(i % 37) if slot == lo
      return i % 3 == 0 ? T::MAX : T.new(37 + i % 71) if slot == hi
      return {T::MIN, T::MAX, T.zero, T.new(7), T.new(31)}[i] if i < 5
      T.new!(bits)
    {% end %}
  end

  # Reuse separate mappings for each operand. At the right edge even an
  # empty slice points to inaccessible storage, catching any stray access.
  def self.with_guards(count, &)
    starts = [] of UInt8*
    ends = [] of UInt8*
    begin
      count.times do
        starts << SIMDTestSupport.guarded_start
        ends << SIMDTestSupport.guarded_end
      end
      yield({starts, ends})
    ensure
      starts.each { |p| SIMDTestSupport.release_guarded_start(p) }
      ends.each { |p| SIMDTestSupport.release_guarded_end(p) }
    end
  end

  def self.each_edge(type : T.class, guards, n, &) forall T
    return if n * sizeof(T) > SIMDTestSupport.guarded_bytes
    guards.each_with_index do |pointers, side|
      yield pointers.map { |p| Slice(T).new(p.as(T*) - side * n, n) }
    end
  end

  # Hand kernels use the aligned Scalar result. Scalar itself has an
  # independent checked oracle which never calls the byte access helpers.
  def self.reference(type : T.class, impl, refs, n) forall T
    expected = Slice(T).new(n)
    {% if T == Float32 %}
      return Slice(T).new(n) { |i| refs[0][i] + refs[1][i] } if impl == :scalar
      SIMD::Scalar.add(expected, refs[0], refs[1])
    {% else %}
      {% if T == Int32 || T == UInt32 %}
        if refs.size == 2
          if impl == :scalar
            # Widen both bit patterns so even the largest product fits.
            return Slice(T).new(n) { |i| T.new!(refs[0][i].to_u32!.to_u64 * refs[1][i].to_u32!.to_u64) }
          end
          SIMD::Scalar.mul(expected, refs[0], refs[1])
          return expected
        end
      {% end %}
      return Slice(T).new(n) { |i| refs[0][i].clamp(refs[1][i], refs[2][i]) } if impl == :scalar
      SIMD::Scalar.clamp(expected, refs[0], refs[1], refs[2])
    {% end %}
    expected
  end

  def self.check(type : T.class, op, impl, &run : Slice(T), Array(Slice(T)) ->) forall T
    layouts = op == :clamp ? CLAMP_CASES : BINARY_CASES
    rng = Random.new(0x516d)
    with_guards(op == :clamp ? 4 : 3) do |guards|
      LENGTHS.each do |n|
        stride = n * sizeof(T) + 144
        layouts.each do |layout|
          groups = Array.new(layout.max + 1) do |slot|
            Slice(T).new(n + 1) { |i| value(T, i, slot, layout, rng.rand(UInt32)) }
          end
          refs = layout.map { |id| groups[id.abs][id < 0 ? 1 : 0, n] }
          expected = reference(T, impl, refs, n)
          {0, 1, 3, 7}.each do |off|
            arena = Bytes.new((layout.max + 1) * stride, 0x5b_u8)
            start = 64 + off
            dst = Slice(T).new((arena.to_unsafe + start).as(Pointer(T)), n)
            inputs = layout.map_with_index do |id, j|
              pos = start + id.abs * stride + (id < 0 ? sizeof(T) : 0)
              arena[pos, expected.bytesize].copy_from(refs[j].to_unsafe_bytes)
              Slice(T).new((arena.to_unsafe + pos).as(Pointer(T)), n, read_only: true)
            end
            before = arena.dup
            run.call(dst, inputs)
            label = "#{impl}.#{op} n=#{n} off=#{off} layout=#{layout}"
            ElementwiseComparison.same_slice?(op, dst, expected).should be_true, label
            tail = start + expected.bytesize
            arena[0, start].should eq(before[0, start]), label
            arena[tail..].should eq(before[tail..]), label
          end

          # Place every distinct operand against its own guard. Shifted
          # sources cannot both abut the page on the same side.
          next if layout.any?(&.negative?)
          each_edge(T, guards, n) do |slots|
            slots[0].to_unsafe_bytes.fill(0x5b_u8)
            inputs = layout.map_with_index do |id, j|
              slots[id].to_unsafe_bytes.copy_from(refs[j].to_unsafe_bytes)
              Slice(T).new(slots[id].to_unsafe, n, read_only: true)
            end
            run.call(slots[0], inputs)
            label = "guarded #{impl}.#{op} n=#{n} layout=#{layout}"
            ElementwiseComparison.same_slice?(op, slots[0], expected).should be_true, label
            layout.each_with_index do |id, j|
              inputs[j].to_unsafe_bytes.should eq(refs[j].to_unsafe_bytes), label unless id == 0
            end
          end
        end
      end
    end
  end

  def self.check_scan(lo : Slice(T), hi : Slice(T), first) forall T
    SIMD::Scalar.first_invalid_clamp_bound(lo, hi).should eq(first)
    {% if flag?(:x86_64) %}
      {% if T == UInt8 || T == Int16 %}
        SIMD::X86::SSE2.first_invalid_clamp_bound(lo, hi).should eq(first) if SIMD::CPU.features.sse2?
      {% end %}
      SIMD::X86::AVX2.first_invalid_clamp_bound(lo, hi).should eq(first) if SIMD::CPU.features.avx2?
    {% elsif flag?(:aarch64) %}
      SIMD::ARM::NEON.first_invalid_clamp_bound(lo, hi).should eq(first) if SIMD::CPU.features.neon?
    {% end %}
  end

  def self.clamp_route(type : T.class, backend, n) forall T
    f = SIMD::CPU.features
    bytes = n * sizeof(T)
    return "avx2" if backend.avx2? || backend.avx512? || (backend.auto? && f.avx2? && bytes >= 32)
    return "neon" if backend.neon? || backend.sve? || (backend.auto? && f.neon? && bytes >= 16)
    {% if T == UInt8 || T == Int16 %}
      return "sse2" if backend.sse2? || backend.sse41? || (backend.auto? && f.sse2? && bytes >= 16)
    {% end %}
    "scalar"
  end

  def self.check_bounds(type : T.class) forall T
    step = 16 // sizeof(T)
    with_guards(2) do |guards|
      [0, 1, step - 1, step, step + 1, 2 * step - 1, 2 * step, 2 * step + 1, 4 * step + 1, 65].uniq.each do |n|
        (0..n).each do |bad|
          low = Slice(T).new(n) do |i|
            if i == bad || (bad < n && i == n - 1)
              i.even? ? T::MAX : T.new(2)
            else
              i.even? ? T::MIN : T.new(1)
            end
          end
          high = Slice(T).new(n) { |i| i.even? ? T.new(3) : T.new(1) }
          first = (0...n).find { |i| low[i] > high[i] }
          arena = Bytes.new(2 * low.bytesize + 192, 0x9b_u8)
          off = 64 + {1, 3, 7}[(n + bad) % 3]
          pos = off + low.bytesize + 32
          arena[off, low.bytesize].copy_from(low.to_unsafe_bytes)
          arena[pos, high.bytesize].copy_from(high.to_unsafe_bytes)
          before = arena.dup
          lo = Slice(T).new((arena.to_unsafe + off).as(Pointer(T)), n)
          hi = Slice(T).new((arena.to_unsafe + pos).as(Pointer(T)), n)
          check_scan(lo, hi, first)
          arena.should eq(before)
          each_edge(T, guards, n) do |slots|
            slots[0].copy_from(low)
            slots[1].copy_from(high)
            check_scan(slots[0], slots[1], first)
            slots[0].should eq(low)
            slots[1].should eq(high)
          end
          next unless first
          ([nil, SIMD::Backend::Auto] + explicit_backends).each do |backend|
            { {lo, hi}, {hi, lo} }.each do |(dst, values)|
              events = SIMD::CPU.capture_dispatch do
                error = expect_raises(ArgumentError) do
                  backend ? SIMD.clamp(dst, values, lo, hi, backend: backend) : SIMD.clamp(dst, values, lo, hi)
                end
                error.message.should eq("lower bound exceeds upper bound at element #{first}")
              end
              requested = backend || SIMD::Backend::Auto
              ran = clamp_route(T, requested, n)
              events.should eq([SIMD::CPU::DispatchEvent.new("SIMD.clamp", n, requested, ran, nil)])
              arena.should eq(before)
            end
          end
        end
      end
    end
  end
end

describe "direct elementwise implementations" do
  it "covers every exact alias partition" do
    DirectElementwise::BINARY.uniq.size.should eq(5)
    DirectElementwise::TERNARY.uniq.size.should eq(15)
  end

  it "checks Float32 add with odd-address aliases, overlapping sources and guard-page tails" do
    DirectElementwise.check(Float32, :add, :scalar) { |d, s| SIMD::Scalar.add(d, s[0], s[1]) }
    {% if flag?(:x86_64) %}
      if SIMD::CPU.features.sse2?
        DirectElementwise.check(Float32, :add, :sse2) { |d, s| SIMD::X86::SSE2.add(d, s[0], s[1]) }
      end
      if SIMD::CPU.features.avx2?
        DirectElementwise.check(Float32, :add, :avx2) { |d, s| SIMD::X86::AVX2.add(d, s[0], s[1]) }
      end
      if SIMD::CPU.avx512_scans?
        DirectElementwise.check(Float32, :add, :avx512) { |d, s| SIMD::X86::AVX512.add(d, s[0], s[1]) }
      end
    {% elsif flag?(:aarch64) %}
      if SIMD::CPU.features.neon?
        DirectElementwise.check(Float32, :add, :neon) { |d, s| SIMD::ARM::NEON.add(d, s[0], s[1]) }
      end
    {% end %}
  end

  {% for type in [Int32, UInt32] %}
    it "checks {{type}} multiplication with aliases and guarded tails" do
      DirectElementwise.check({{type}}, :mul, :scalar) { |d, s| SIMD::Scalar.mul(d, s[0], s[1]) }
      {% if flag?(:x86_64) %}
        if SIMD::CPU.features.sse2?
          DirectElementwise.check({{type}}, :mul, :sse2) { |d, s| SIMD::X86::SSE2.mul(d, s[0], s[1]) }
        end
        if SIMD::CPU.sse41?
          DirectElementwise.check({{type}}, :mul, :sse41) { |d, s| SIMD::X86::SSE41.mul(d, s[0], s[1]) }
        end
        if SIMD::CPU.features.avx2?
          DirectElementwise.check({{type}}, :mul, :avx2) { |d, s| SIMD::X86::AVX2.mul(d, s[0], s[1]) }
        end
      {% end %}
    end
  {% end %}

  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
    it "checks {{type}} clamp with aliases and guarded tails" do
      DirectElementwise.check({{type}}, :clamp, :scalar) { |d, s| SIMD::Scalar.clamp(d, s[0], s[1], s[2]) }
      {% if flag?(:x86_64) %}
        {% if type == UInt8 || type == Int16 %}
          if SIMD::CPU.features.sse2?
            DirectElementwise.check({{type}}, :clamp, :sse2) { |d, s| SIMD::X86::SSE2.clamp(d, s[0], s[1], s[2]) }
          end
        {% end %}
        if SIMD::CPU.features.avx2?
          DirectElementwise.check({{type}}, :clamp, :avx2) { |d, s| SIMD::X86::AVX2.clamp(d, s[0], s[1], s[2]) }
        end
      {% elsif flag?(:aarch64) %}
        if SIMD::CPU.features.neon?
          DirectElementwise.check({{type}}, :clamp, :neon) { |d, s| SIMD::ARM::NEON.clamp(d, s[0], s[1], s[2]) }
        end
      {% end %}
    end

    it "finds the first invalid {{type}} lane before any write when dst aliases either bound" do
      DirectElementwise.check_bounds({{type}})
    end
  {% end %}
end
