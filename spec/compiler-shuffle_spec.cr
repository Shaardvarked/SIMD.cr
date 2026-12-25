require "./spec-helper"
require "../src/SIMD/compiler"

# byte_swap (UInt16, Int16, UInt32, Int32) and 16-entry byte table
# lookups (lookup16: table[v & 15], lookup16_high: table[v >> 4]) as graph
# operations. Check Scalar, Auto and supported SSE2 and AVX2 backends
# against a local oracle. On x86-64, also call selected _sse2, _sse41
# and _avx2 kernels directly when supported. A lookup graph's _sse2 entry
# is its scalar projection.
macro shuffle_swap_families(t, st, suffix)
  module SIMD::X86::Family::Generated
    SIMD::Kernel::Compiler.compile_family :shuffle_swap_{{suffix.id}},
      params: {dst: {{st}}, input: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      a = byte_swap(x)
      store(:dst, a)
    end

    # x and d stay live past their swaps (no reuse); byte_swap(byte_swap(c))
    # is c; h dies at its swap (reuse).
    SIMD::Kernel::Compiler.compile_family :shuffle_mix_{{suffix.id}},
      params: {dst: {{st}}, input: {{st}}, src_b: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      a = byte_swap(x)
      c = add_wrap(a, y)
      d = byte_swap(c)
      e = byte_swap(d)
      f = bit_xor(e, a)
      g = bit_xor(f, x)
      h = sub_wrap(d, y)
      k = byte_swap(h)
      m = add_wrap(g, k)
      store(:dst, m)
    end

    SIMD::Kernel::Compiler.compile_family :shuffle_swapmax_{{suffix.id}},
      params: {input: {{st}}}, element_type: {{t}} do
      x = load(:input)
      a = byte_swap(x)
      max_reduce(a)
    end

    SIMD::Kernel::Compiler.compile_family :shuffle_swapsum_{{suffix.id}},
      params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      a = byte_swap(x)
      b = bit_xor(a, y)
      sum_widen(b)
    end
  end
end

shuffle_swap_families(UInt16, Slice(UInt16), u16)
shuffle_swap_families(Int16, Slice(Int16), i16)
shuffle_swap_families(UInt32, Slice(UInt32), u32)
shuffle_swap_families(Int32, Slice(Int32), i32)

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :shuffle_pop, params: {dst: Bytes, input: Bytes}, private_kernels: false do
    x = load(:input)
    lo = lookup16(x, [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4])
    hi = lookup16_high(x, [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4])
    s = add_wrap(lo, hi)
    store(:dst, s)
  end

  # Hex digit of the high nibble; the table is written in hex literals and
  # shared with an unused low-nibble lookup (dead code).
  SIMD::Kernel::Compiler.compile_family :shuffle_hex, params: {dst: Bytes, input: Bytes}, private_kernels: false do
    x = load(:input)
    h = lookup16_high(x, [0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66])
    l = lookup16(x, [0x30_u8, 0x31_u8, 0x32_u8, 0x33_u8, 0x34_u8, 0x35_u8, 0x36_u8, 0x37_u8, 0x38_u8, 0x39_u8, 0x61_u8, 0x62_u8, 0x63_u8, 0x64_u8, 0x65_u8, 0x66_u8])
    store(:dst, h)
  end

  # Five tables plus the shared nibble mask use all six distinct shuffle
  # constants allowed here. A repeated lookup shares one value, while
  # lookup16 and lookup16_high on one table produce two values. The last
  # lookup consumes the remaining input.
  SIMD::Kernel::Compiler.compile_family :shuffle_tables, params: {dst: Bytes, input: Bytes, src_b: Bytes}, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    a = lookup16(x, [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3])
    b = lookup16(x, [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3])
    c = lookup16_high(x, [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3])
    d = lookup16(y, [255, 128, 64, 32, 16, 8, 4, 2, 1, 0, 17, 34, 51, 68, 85, 102])
    e = lookup16_high(y, [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160])
    f = add_wrap(a, b)
    g = bit_xor(f, c)
    h = add_wrap(g, d)
    k = bit_xor(h, e)
    m = add_wrap(k, x)
    n = lookup16(m, [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31])
    p = lookup16_high(y, [200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215])
    q = add_wrap(n, p)
    store(:dst, q)
  end

  # Byte classification (two nibble tables ANDed), reduced to a count and a
  # widened sum.
  SIMD::Kernel::Compiler.compile_family :shuffle_class_sum, params: {input: Bytes}, private_kernels: false do
    x = load(:input)
    lo = lookup16(x, [16, 0, 0, 0, 0, 0, 0, 0, 0, 8, 10, 4, 1, 12, 0, 0])
    hi = lookup16_high(x, [8, 0, 17, 2, 0, 4, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0])
    c = bit_and(lo, hi)
    sum_widen(c)
  end

  SIMD::Kernel::Compiler.compile_family :shuffle_class_count, params: {input: Bytes, src_b: Bytes}, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    lo = lookup16(x, [16, 0, 0, 0, 0, 0, 0, 0, 0, 8, 10, 4, 1, 12, 0, 0])
    hi = lookup16_high(x, [8, 0, 17, 2, 0, 4, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0])
    c = bit_and(lo, hi)
    m = cmp_eq(c, y)
    count_match(m)
  end
end

SHUFFLE_LENGTHS  = (0..70).to_a + [127, 128, 129, 255, 256, 257, 1023, 1025, 4097, 65537]
SHUFFLE_BACKENDS = {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}
SHUFFLE_POP      = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4].map(&.to_u8)
SHUFFLE_HEX      = "0123456789abcdef".bytes
SHUFFLE_PI       = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3].map(&.to_u8)
SHUFFLE_T2       = [255, 128, 64, 32, 16, 8, 4, 2, 1, 0, 17, 34, 51, 68, 85, 102].map(&.to_u8)
SHUFFLE_T3       = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160].map(&.to_u8)
SHUFFLE_T4       = (0...16).map { |i| (2 * i + 1).to_u8 }
SHUFFLE_T5       = (0...16).map { |i| (200 + i).to_u8 }
SHUFFLE_CLASS_LO = [16, 0, 0, 0, 0, 0, 0, 0, 0, 8, 10, 4, 1, 12, 0, 0].map(&.to_u8)
SHUFFLE_CLASS_HI = [8, 0, 17, 2, 0, 4, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0].map(&.to_u8)

def shuffle_backends
  SHUFFLE_BACKENDS.select { |b| b.scalar? || b.auto? || SIMD::CPU.supported?(b) }
end

def shuffle_patterns(type : T.class, n : Int32, seed : Int32) forall T
  rng = Random.new(seed)
  extremes = [T::MIN, T::MAX, T.zero, T.new(1), T::MAX - T.new(1), T::MIN + T.new(1), T::MAX // T.new(2), T::MIN // T.new(2)]
  [
    Slice(T).new(n) { rng.rand(T::MIN..T::MAX) },
    Slice(T).new(n) { |i| extremes[(i * 5 + seed) % extremes.size] },
    Slice(T).new(n) { |i| T.new!((i &* 0x01030507) &+ seed) },
    Slice(T).new(n) { |i| T.new((i * 7 + seed) % 13) },
  ]
end

macro shuffle_swap_checks(t, suffix)
  describe "byte_swap on {{t}}" do
    it "matches the oracle through family dispatch and direct x86 kernels when available" do
      SHUFFLE_LENGTHS.each do |n|
        xs = shuffle_patterns({{t}}, n, 1)
        ys = shuffle_patterns({{t}}, n, 2)
        xs.each_with_index do |x, k|
          y = ys[(k + 1) % ys.size]
          want = Slice({{t}}).new(n) { |i| x[i].byte_swap }
          want_mix = Slice({{t}}).new(n) do |i|
            a = x[i].byte_swap
            c = a &+ y[i]
            ((c ^ a) ^ x[i]) &+ (c.byte_swap &- y[i]).byte_swap
          end
          want_max = n == 0 ? nil : (0...n).max_of { |i| x[i].byte_swap }
          want_sum = (0...n).sum(0_i128) { |i| (x[i].byte_swap ^ y[i]).to_i128 }
          shuffle_backends.each do |backend|
            got = Slice({{t}}).new(n, {{t}}.new(7))
            SIMD::X86::Family::Generated.shuffle_swap_{{suffix.id}}(got, x, backend: backend)
            got.should eq(want)
            SIMD::X86::Family::Generated.shuffle_mix_{{suffix.id}}(got, x, y, backend: backend)
            got.should eq(want_mix)
            SIMD::X86::Family::Generated.shuffle_swapmax_{{suffix.id}}(x, backend: backend).should eq(want_max)
            SIMD::X86::Family::Generated.shuffle_swapsum_{{suffix.id}}(x, y, backend: backend).to_i128.should eq(want_sum)
          end
          {% if flag?(:x86_64) %}
            got = Slice({{t}}).new(n, {{t}}.new(7))
            SIMD::X86::Family::Generated.shuffle_mix_{{suffix.id}}_sse2(got, x, y)
            got.should eq(want_mix)
            if SIMD::CPU.sse41?
              SIMD::X86::Family::Generated.shuffle_swap_{{suffix.id}}_sse41(got, x)
              got.should eq(want)
              SIMD::X86::Family::Generated.shuffle_mix_{{suffix.id}}_sse41(got, x, y)
              got.should eq(want_mix)
              SIMD::X86::Family::Generated.shuffle_swapsum_{{suffix.id}}_sse41(x, y).to_i128.should eq(want_sum)
            end
            if SIMD::CPU.supported?(SIMD::Backend::AVX2)
              SIMD::X86::Family::Generated.shuffle_mix_{{suffix.id}}_avx2(got, x, y)
              got.should eq(want_mix)
            end
          {% end %}
        end
      end
    end
  end
end

shuffle_swap_checks(UInt16, u16)
shuffle_swap_checks(Int16, i16)
shuffle_swap_checks(UInt32, u32)
shuffle_swap_checks(Int32, i32)

describe "byte table lookups" do
  it "matches the oracle through family dispatch and direct x86 kernels when available" do
    SHUFFLE_LENGTHS.each do |n|
      xs = shuffle_patterns(UInt8, n, 1) + [Bytes.new(n) { |i| i.to_u8! }]
      ys = shuffle_patterns(UInt8, n, 2) + [Bytes.new(n) { |i| (255 - i).to_u8! }]
      xs.each_with_index do |x, k|
        y = ys[(k + 1) % ys.size]
        want_pop = Bytes.new(n) { |i| x[i].popcount.to_u8 }
        want_hex = Bytes.new(n) { |i| SHUFFLE_HEX[x[i] >> 4] }
        want_tables = Bytes.new(n) do |i|
          a = SHUFFLE_PI[x[i] & 15]
          g = (a &+ a) ^ SHUFFLE_PI[x[i] >> 4]
          m = ((g &+ SHUFFLE_T2[y[i] & 15]) ^ SHUFFLE_T3[y[i] >> 4]) &+ x[i]
          SHUFFLE_T4[m & 15] &+ SHUFFLE_T5[y[i] >> 4]
        end
        classes = (0...n).map { |i| SHUFFLE_CLASS_LO[x[i] & 15] & SHUFFLE_CLASS_HI[x[i] >> 4] }
        want_sum = classes.sum(0_u64, &.to_u64)
        want_count = (0...n).count { |i| classes[i] == y[i] }
        shuffle_backends.each do |backend|
          got = Bytes.new(n, 7_u8)
          SIMD::X86::Family::Generated.shuffle_pop(got, x, backend: backend)
          got.should eq(want_pop)
          SIMD::X86::Family::Generated.shuffle_hex(got, x, backend: backend)
          got.should eq(want_hex)
          SIMD::X86::Family::Generated.shuffle_tables(got, x, y, backend: backend)
          got.should eq(want_tables)
          SIMD::X86::Family::Generated.shuffle_class_sum(x, backend: backend).should eq(want_sum)
          SIMD::X86::Family::Generated.shuffle_class_count(x, y, backend: backend).should eq(want_count)
        end
        {% if flag?(:x86_64) %}
          got = Bytes.new(n, 7_u8)
          SIMD::X86::Family::Generated.shuffle_tables_sse2(got, x, y)
          got.should eq(want_tables)
          if SIMD::CPU.sse41?
            SIMD::X86::Family::Generated.shuffle_pop_sse41(got, x)
            got.should eq(want_pop)
            SIMD::X86::Family::Generated.shuffle_tables_sse41(got, x, y)
            got.should eq(want_tables)
            SIMD::X86::Family::Generated.shuffle_class_count_sse41(x, y).should eq(want_count)
          end
          if SIMD::CPU.supported?(SIMD::Backend::AVX2)
            SIMD::X86::Family::Generated.shuffle_hex_avx2(got, x)
            got.should eq(want_hex)
            SIMD::X86::Family::Generated.shuffle_tables_avx2(got, x, y)
            got.should eq(want_tables)
            SIMD::X86::Family::Generated.shuffle_class_sum_avx2(x).should eq(want_sum)
          end
        {% end %}
      end
    end
  end
end
