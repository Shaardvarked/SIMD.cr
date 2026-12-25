require "./guard-page"
require "../../tools/elementwise/comparison"

module Test::Elementwise::Guard
  # The destination is always group zero. Each source either shares an
  # existing group or starts the next one. Unused sources have index zero.
  IN_PLACE = [{0, 0, 0}]
  UNARY    = IN_PLACE + [{1, 0, 0}]
  BINARY   = UNARY + [{0, 1, 0}, {1, 1, 0}, {1, 2, 0}]
  TERNARY  = BINARY.flat_map { |i, j, _| (0..Math.max(i, j) + 1).map { |k| {i, j, k} } }
  COUNTS   = [0_u32, 1_u32, 31_u32, 32_u32, 33_u32, 63_u32, UInt32::MAX]

  def self.with_pages(&)
    starts, ends = [] of UInt8*, [] of UInt8*
    begin
      4.times do
        starts << Test::Support.guarded_start
        ends << Test::Support.guarded_end
      end
      yield({starts, ends})
    ensure
      starts.each { |p| Test::Support.release_guarded_start(p) }
      ends.each { |p| Test::Support.release_guarded_end(p) }
    end
  end

  # Compare non-NaNs using unsigned keys that order -0 before +0. Classify
  # NaNs by their encoding so the reference cannot quiet a signaling payload.
  def self.extremum(op, x : T, y : T) : T forall T
    sign = (-T.zero).unsafe_as({{T == Float32 ? UInt32 : UInt64}})
    inf = T::INFINITY.unsafe_as(typeof(sign))
    a, b = x.unsafe_as(typeof(sign)), y.unsafe_as(typeof(sign))
    return x if (b & ~sign) > inf
    return y if (a & ~sign) > inf
    u = a >= sign ? ~a : a ^ sign
    v = b >= sign ? ~b : b ^ sign
    (op == :min_num ? u < v : u > v) ? x : y
  end

  # Keep the expected values independent of all SIMD implementations,
  # including Scalar. Only the original, aligned input snapshots are read.
  def self.lane(op, x : T, y : T, z : T, count : UInt32) : T forall T
    {% if T == Float32 || T == Float64 %}
      {% bits = T == Float32 ? UInt32 : UInt64 %}
      sign = (-T.zero).unsafe_as({{bits}})
      a, b = x.unsafe_as({{bits}}), y.unsafe_as({{bits}})
      case op
      when :add then x + y
      when :sub then x - y
      when :mul then x * y
      when :div then x / y
      when :sqrt then Math.sqrt(x)
      when :min_num, :max_num then extremum(op, x, y)
      when :abs_bits then (a & ~sign).unsafe_as(T)
      when :negate_bits then (a ^ sign).unsafe_as(T)
      when :copy_sign_bits then ((a & ~sign) | (b & sign)).unsafe_as(T)
      else raise "missing floating reference for #{op}"
      end
    {% else %}
      # Widen before arithmetic. Multiplication uses at most 32-bit lanes.
      a, b = x.to_i128, y.to_i128
      on = ~T.zero
      case op
      when :xor!                                 then x ^ T.new!(0x9d)
      when :add                                  then T.new!(a + b)
      when :sub                                  then T.new!(a - b)
      when :mul                                  then T.new!(a * b)
      when :mul_high                             then T.new!((a * b) >> 16)
      when :add_saturating                       then T.new((a + b).clamp(T::MIN.to_i128, T::MAX.to_i128))
      when :sub_saturating                       then T.new((a - b).clamp(T::MIN.to_i128, T::MAX.to_i128))
      when :abs_diff                             then T.new((a - b).abs)
      when :abs_wrapping                         then T.new!(a.abs)
      when :negate_wrapping                      then T.new!(-a)
      when :average_floor                        then T.new((a + b) >> 1)
      when :average_ceil                         then T.new((a + b + 1) >> 1)
      when :min                                  then Math.min(x, y)
      when :max                                  then Math.max(x, y)
      when :clamp                                then x.clamp(y, z)
      when :bit_and                              then x & y
      when :bit_andnot                           then x & ~y
      when :bit_or                               then x | y
      when :bit_xor                              then x ^ y
      when :bit_not                              then ~x
      when :select_bits                          then z ^ ((y ^ z) & x)
      when :equal_mask                           then x == y ? on : T.zero
      when :not_equal_mask                       then x != y ? on : T.zero
      when :greater_mask                         then x > y ? on : T.zero
      when :greater_equal_mask                   then x >= y ? on : T.zero
      when :less_mask                            then x < y ? on : T.zero
      when :less_equal_mask                      then x <= y ? on : T.zero
      when :rotate_left                          then x.rotate_left(count % 32)
      when :rotate_right                         then x.rotate_right(count % 32)
      when :shift_left                           then T.new!(a << Math.min(count, 32_u32))
      when :shift_right, :shift_right_arithmetic then T.new!(a >> Math.min(count, 32_u32))
      else                                            raise "missing integer reference for #{op}"
      end
    {% end %}
  end

  def self.edge_values(type : T.class) forall T
    {% if T == Float32 || T == Float64 %}
      {% bits = T == Float32 ? UInt32 : UInt64 %}
      inf = T::INFINITY.unsafe_as({{bits}})
      [T.zero, -T.zero, T::INFINITY, -T::INFINITY, T::NAN,
       (inf | {{bits}}.new(42)).unsafe_as(T), {{bits}}.new(1).unsafe_as(T)]
    {% else %}
      [T.zero, T::MIN, T::MAX, T.new(1), ~T.zero, T.new!(0x80)]
    {% end %}
  end

  def self.each_case(type : T.class, op, shape, n, rng, &) forall T
    layouts = case shape
              when :mask          then IN_PLACE
              when :unary, :count then UNARY
              when :ternary       then TERNARY
              else                     BINARY
              end
    edges = edge_values(T)
    originals = StaticArray(Slice(T), 4).new do |slot|
      input = Slice(T).new(n)
      rng.random_bytes(input.to_unsafe_bytes)
      Math.min(n, edges.size).times { |i| input[i] = edges[(i + slot + n) % edges.size] }
      # Exercise special values after the last full vector as well.
      input[n - 1] = edges[(n - 1 + slot) % edges.size] if n > edges.size
      input
    end
    expected = Slice(T).new(n)
    amounts = shape == :count ? COUNTS : [1_u32]
    layouts.each do |i, j, k|
      rows = originals
      if shape == :counts
        # Data and counts can share storage, even for signed shift data.
        rows[j] = Slice(T).new(n) { |idx| T.new!(COUNTS[idx % COUNTS.size]) }
      elsif op == :clamp && j != k
        rows[j] = Slice(T).new(n) { |idx| Math.min(originals[j][idx], originals[k][idx]) }
        rows[k] = Slice(T).new(n) { |idx| Math.max(originals[j][idx], originals[k][idx]) }
      end
      # Only poison a disjoint output. Exact aliases need the original input.
      aliases = i == 0 || (j == 0 && !{:unary, :count}.includes?(shape)) || (k == 0 && shape == :ternary)
      unless aliases
        rows[0] = Slice(T).new(n)
        rows[0].to_unsafe_bytes.fill(0xa7_u8)
      end
      amounts.each do |count|
        n.times do |idx|
          shift = shape == :counts ? COUNTS[idx % COUNTS.size] : count
          expected[idx] = lane(op, rows[i][idx], rows[j][idx], rows[k][idx], shift)
        end
        yield rows, i, j, k, count, expected
      end
    end
  end

  def self.check(pages, type : T.class, op, shape, tier, &kernel : Slice(T), Slice(T), Slice(T), Slice(T), UInt32 ->) forall T
    rng = Random.new(97)
    # Cover every partial vector, half-width cleanup and unroll boundary.
    w = 64 // sizeof(T)
    ((0..w + 1).to_a + [2*w - 1, 2*w, 2*w + 1, 4*w - 1, 4*w, 4*w + 1]).each do |n|
      each_case(T, op, shape, n, rng) do |rows, i, j, k, count, expected|
        pages.each_with_index do |pointers, edge|
          slots = StaticArray(Slice(T), 4).new { |id| Slice(T).new(pointers[id].as(T*) - edge * n, n) }
          slots.each_with_index { |slot, id| slot.copy_from(rows[id]) }
          kernel.call(slots[0], slots[i], slots[j], slots[k], count)
          unless ::Elementwise::Comparison.same_slice?(op, slots[0], expected) &&
                 (1..3).all? { |id| slots[id].to_unsafe_bytes == rows[id].to_unsafe_bytes }
            fail "#{tier}.#{op}/#{T} n=#{n} edge=#{edge} groups=#{i},#{j},#{k} count=#{count}"
          end
        end
      end
    end
  end
end

# The inventory determines the operation and argument types. Only generate
# direct calls for overloads present on this target and gate them at runtime.
macro invoke_guarded_elementwise(tier, name, shape)
  {% if tier.stringify != "SIMD::Scalar" && %w(bit_not bit_andnot select_bits).includes?(name) %}
    {{tier}}.{{name.id}}_bytes(d.to_unsafe.as(UInt8*), a.to_unsafe.as(UInt8*),
      {% unless shape == "unary" %} b.to_unsafe.as(UInt8*), {% end %}
      {% if shape == "ternary" %} c.to_unsafe.as(UInt8*), {% end %}
      d.bytesize.to_i64)
  {% elsif tier.stringify == "SIMD::Scalar" && (name == "not_equal_mask" || name == "less_equal_mask") %}
    SIMD::Scalar.{{name == "not_equal_mask" ? "equal_mask".id : "greater_mask".id}}(d, a, b)
    SIMD::Scalar.bit_not(d, d)
  {% elsif shape == "mask" %}
    {{tier}}.xor!(d, 0x9d_u8)
  {% elsif shape == "counts" %}
    {{tier}}.{{name.id}}(d, a, Slice(UInt32).new(b.to_unsafe.as(UInt32*), d.size))
  {% elsif shape == "count" %}
    {{tier}}.{{name.id}}(d, a, count)
  {% elsif shape == "unary" %}
    {{tier}}.{{name.id}}(d, a)
  {% elsif shape == "binary" %}
    {{tier}}.{{name.id}}(d, a, b)
  {% else %}
    {{tier}}.{{name.id}}(d, a, b, c)
  {% end %}
end

macro check_guarded_elementwise(name, lane, shape, dispatcher, swap)
  # Swapped delegates have no additional kernels. The direct spec already
  # guards clamp (including its scans), Float32 add and 32-bit integer mul.
  {% unless swap || name == "clamp" || (name == "add" && lane.stringify == "Float32") || (name == "mul" && %w(Int32 UInt32).includes?(lane.stringify)) %}
    %scalar = ->(d : Slice({{lane}}), a : Slice({{lane}}), b : Slice({{lane}}), c : Slice({{lane}}), count : UInt32) {
      invoke_guarded_elementwise(SIMD::Scalar, {{name}}, {{shape}})
    }
    Test::Elementwise::Guard.check(pages, {{lane}}, :{{name.id}}, :{{shape.id}}, :scalar, &%scalar)
    {% if flag?(:x86_64) %}
      {% tiers = {
           SIMD::X86::SSE2   => "features.sse2?",
           SIMD::X86::SSSE3  => "ssse3?",
           SIMD::X86::SSE41  => "sse41?",
           SIMD::X86::AVX2   => "features.avx2?",
           SIMD::X86::AVX512 => "avx512_scans?",
         } %}
    {% elsif flag?(:aarch64) %}
      {% tiers = {SIMD::ARM::NEON => "features.neon?"} %}
    {% else %}
      {% tiers = {} of String => String %}
    {% end %}
    {% bytes = %w(bit_not bit_andnot select_bits).includes?(name) %}
    {% op = bytes ? name + "_bytes" : name %}
    {% for tier, available in tiers %}
      {% candidates = tier.resolve.class.methods.select { |m| m.name.stringify == op } %}
      {% unless bytes || shape == "mask" %}
        {% candidates = candidates.select { |m| m.args.first.restriction.type_vars.first.stringify == lane.stringify } %}
        {% candidates = candidates.select { |m| (m.args.last.restriction.stringify == "UInt32") == (shape == "count") } %}
      {% end %}
      {% unless candidates.empty? %}
        if SIMD::CPU.{{available.id}}
          Test::Elementwise::Guard.check(pages, {{lane}}, :{{name.id}}, :{{shape.id}}, {{tier.stringify}}) do |d, a, b, c, count|
            invoke_guarded_elementwise({{tier}}, {{name}}, {{shape}})
          end
        end
      {% end %}
    {% end %}
  {% end %}
end
