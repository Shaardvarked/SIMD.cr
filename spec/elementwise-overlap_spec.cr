require "./spec-helper"
require "../tools/elementwise/comparison"

# The NEON kernels (`neon_loops`, backends/ARM/NEON.cr) cover inputs of 16 to
# 64 bytes with vectors that overlap, and longer ones with a last vector that
# overlaps the one before it: each was loaded before anything was stored. This
# checks every length from 0 to 100 against `Scalar` on each backend, with
# distinct values, on a fresh destination and on an exact alias of each input,
# and checks that the elements after the destination stay as they were.
module Test::Elementwise::Overlap
  GUARD = 8

  def self.value(type : T.class, i : Int32, n : Int32, salt : Int32) : T forall T
    x = (i &* 37 &+ n &* 11 &+ salt &* 101) % 251
    {% if T == Float32 || T == Float64 %}
      case x % 23
      when 0 then T::NAN
      when 1 then T.new(-0.0)
      when 2 then T.new(0.0)
      else        T.new(x) * T.new(0.75) - T.new(90)
      end
    {% else %}
      T.new!(x &* 0x01010101_u32 &+ salt)
    {% end %}
  end

  def self.inputs(type : T.class, n : Int32, salt : Int32) : Slice(T) forall T
    Slice(T).new(n) { |i| value(T, i, n, salt) }
  end

  # A destination of n elements with GUARD more after it.
  def self.guarded(type : T.class, n : Int32) : {Slice(T), Slice(T)} forall T
    buffer = Slice(T).new(n + GUARD) { |i| value(T, i, n, 7) }
    {buffer, buffer[n, GUARD].dup}
  end

  def self.check(op, label, n, backend, got, want, buffer, guard)
    ::Elementwise::Comparison.same_slice?(op, got, want).should be_true, "#{label} n=#{n} backend=#{backend}"
    buffer[n, GUARD].to_unsafe_bytes.should eq(guard.to_unsafe_bytes), "#{label} n=#{n} backend=#{backend}: wrote past the end"
  end
end

macro overlap_binary(call, type)
  it "{{call.id}} {{type}}" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      (0..100).each do |n|
        a = Test::Elementwise::Overlap.inputs({{type}}, n, 1)
        b = Test::Elementwise::Overlap.inputs({{type}}, n, 2)
        want = Slice({{type}}).new(n)
        SIMD.{{call.id}}(want, a, b, backend: SIMD::Backend::Scalar)
        buffer, guard = Test::Elementwise::Overlap.guarded({{type}}, n)
        SIMD.{{call.id}}(buffer[0, n], a, b, backend: backend)
        Test::Elementwise::Overlap.check(:{{call.id}}, "{{call.id}}", n, backend, buffer[0, n], want, buffer, guard)
        buffer, guard = Test::Elementwise::Overlap.guarded({{type}}, n)
        a.copy_to(buffer[0, n])
        SIMD.{{call.id}}(buffer[0, n], buffer[0, n], b, backend: backend)
        Test::Elementwise::Overlap.check(:{{call.id}}, "{{call.id}} dst == a", n, backend, buffer[0, n], want, buffer, guard)
        buffer, guard = Test::Elementwise::Overlap.guarded({{type}}, n)
        b.copy_to(buffer[0, n])
        SIMD.{{call.id}}(buffer[0, n], a, buffer[0, n], backend: backend)
        Test::Elementwise::Overlap.check(:{{call.id}}, "{{call.id}} dst == b", n, backend, buffer[0, n], want, buffer, guard)
      end
    end
  end
end

macro overlap_unary(call, type)
  it "{{call.id}} {{type}}" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      (0..100).each do |n|
        a = Test::Elementwise::Overlap.inputs({{type}}, n, 3)
        want = Slice({{type}}).new(n)
        SIMD.{{call.id}}(want, a, backend: SIMD::Backend::Scalar)
        buffer, guard = Test::Elementwise::Overlap.guarded({{type}}, n)
        SIMD.{{call.id}}(buffer[0, n], a, backend: backend)
        Test::Elementwise::Overlap.check(:{{call.id}}, "{{call.id}}", n, backend, buffer[0, n], want, buffer, guard)
        buffer, guard = Test::Elementwise::Overlap.guarded({{type}}, n)
        a.copy_to(buffer[0, n])
        SIMD.{{call.id}}(buffer[0, n], buffer[0, n], backend: backend)
        Test::Elementwise::Overlap.check(:{{call.id}}, "{{call.id}} dst == src", n, backend, buffer[0, n], want, buffer, guard)
      end
    end
  end
end

describe "Elementwise kernels at every length from 0 to 100" do
  overlap_binary add, Float32
  overlap_binary add, UInt8
  overlap_binary sub, Int64
  overlap_binary mul, Int16
  overlap_binary div, Float64
  overlap_binary add_saturating, Int8
  overlap_binary min, UInt32
  overlap_binary bit_xor, UInt16
  overlap_binary bit_andnot, UInt64
  overlap_binary equal_mask, UInt16
  overlap_binary not_equal_mask, Int32
  overlap_binary less_equal_mask, UInt8
  overlap_binary average_ceil, UInt16
  overlap_binary abs_diff, UInt8
  overlap_binary min_num, Float32
  overlap_binary max_num, Float64
  overlap_unary bit_not, Int8
  overlap_unary negate_wrapping, Int32
  overlap_unary abs_wrapping, Int16

  it "clamp Int16, with each bound and the values as the destination" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      (0..100).each do |n|
        x = Test::Elementwise::Overlap.inputs(Int16, n, 4)
        low = Slice(Int16).new(n) { |i| Test::Elementwise::Overlap.value(Int16, i, n, 5) // 2 }
        high = Slice(Int16).new(n) { |i| low[i] &+ (i % 7).to_i16 * 900 }
        want = Slice(Int16).new(n)
        SIMD.clamp(want, x, low, high, backend: SIMD::Backend::Scalar)
        buffer, guard = Test::Elementwise::Overlap.guarded(Int16, n)
        SIMD.clamp(buffer[0, n], x, low, high, backend: backend)
        Test::Elementwise::Overlap.check(:clamp, "clamp", n, backend, buffer[0, n], want, buffer, guard)
        {x, low, high}.each_with_index do |input, index|
          buffer, guard = Test::Elementwise::Overlap.guarded(Int16, n)
          view = buffer[0, n]
          input.copy_to(view)
          SIMD.clamp(view, index == 0 ? view : x, index == 1 ? view : low, index == 2 ? view : high, backend: backend)
          Test::Elementwise::Overlap.check(:clamp, "clamp dst == input #{index}", n, backend, view, want, buffer, guard)
        end
      end
    end
  end

  it "select_bits UInt32, with the mask and each input as the destination" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      (0..100).each do |n|
        m = Test::Elementwise::Overlap.inputs(UInt32, n, 6)
        a = Test::Elementwise::Overlap.inputs(UInt32, n, 7)
        b = Test::Elementwise::Overlap.inputs(UInt32, n, 8)
        want = Slice(UInt32).new(n)
        SIMD.select_bits(want, m, a, b, backend: SIMD::Backend::Scalar)
        {% for which in [:fresh, :mask, :a, :b] %}
          buffer, guard = Test::Elementwise::Overlap.guarded(UInt32, n)
          view = buffer[0, n]
          {% if which == :fresh %}
            SIMD.select_bits(view, m, a, b, backend: backend)
          {% elsif which == :mask %}
            m.copy_to(view)
            SIMD.select_bits(view, view, a, b, backend: backend)
          {% elsif which == :a %}
            a.copy_to(view)
            SIMD.select_bits(view, m, view, b, backend: backend)
          {% else %}
            b.copy_to(view)
            SIMD.select_bits(view, m, a, view, backend: backend)
          {% end %}
          Test::Elementwise::Overlap.check(:select_bits, "select_bits {{which.id}}", n, backend, view, want, buffer, guard)
        {% end %}
      end
    end
  end

  it "lookup16_zero and xor!, in place" do
    table = Bytes.new(16) { |i| ((i * 29 + 3) % 256).to_u8 }
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      (0..100).each do |n|
        idx = Bytes.new(n) { |i| ((i * 7 + n) % 20).to_u8 }
        want = Bytes.new(n)
        SIMD.lookup16_zero(want, table, idx, backend: SIMD::Backend::Scalar)
        buffer, guard = Test::Elementwise::Overlap.guarded(UInt8, n)
        idx.copy_to(buffer[0, n])
        SIMD.lookup16_zero(buffer[0, n], table, buffer[0, n], backend: backend)
        Test::Elementwise::Overlap.check(:lookup16_zero, "lookup16_zero dst == indices", n, backend, buffer[0, n], want, buffer, guard)

        buffer, guard = Test::Elementwise::Overlap.guarded(UInt8, n)
        want = buffer[0, n].dup
        SIMD.xor!(want, 0x5a_u8, backend: SIMD::Backend::Scalar)
        SIMD.xor!(buffer[0, n], 0x5a_u8, backend: backend)
        Test::Elementwise::Overlap.check(:xor!, "xor!", n, backend, buffer[0, n], want, buffer, guard)
      end
    end
  end
end
