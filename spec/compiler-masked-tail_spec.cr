require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"
require "./support/canary-buffers"
require "./support/guard-page"

# AVX-512 integer kernels finish the last partial vector with masked
# loads and stores instead of the scalar loop. The families below force the
# masked tail at every length (`masked_tail: 1`); the `_d` families keep the
# measured minimums and the `_n` families turn it off. Inputs and
# destinations are views into larger buffers whose elements past the end
# would change every result if a kernel read them (matches for count, any
# and first; misses for all; the type's maximum for sums) and whose
# destination bytes past the end must keep their pattern. A guard-page case
# ends inputs and destinations exactly at an inaccessible page, so a masked
# lane that were not fault-suppressed would crash the spec. Every `_avx512`
# kernel is called after zmm0-31, k1 and k2 are filled with all-ones and
# must match the family's Scalar projection exactly.
module SIMD::X86::Family::Generated
  macro masked_int(t, st, s)
    {% for v in [{"", 1}, {"_d", true}, {"_n", false}] %}
      {% sfx = v[0] %}{% mt = v[1] %}
      SIMD::Kernel::Compiler.compile_family :masked_count_{{s.id}}{{sfx.id}}, params: {input: {{st}}, lo: {{t}}, hi: {{t}}}, element_type: {{t}}, masked_tail: {{mt}}, private_kernels: false do
        x = load(:input)
        m = between(x, :lo, :hi)
        count_match(m)
      end
      SIMD::Kernel::Compiler.compile_family :masked_sum_{{s.id}}{{sfx.id}}, params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}}, masked_tail: {{mt}}, private_kernels: false do
        x = load(:input)
        y = load(:src_b)
        v = bit_xor(x, y)
        sum_widen(v)
      end
      SIMD::Kernel::Compiler.compile_family :masked_store_{{s.id}}{{sfx.id}}, params: {dst: {{st}}, input: {{st}}, src_b: {{st}}}, element_type: {{t}}, masked_tail: {{mt}}, private_kernels: false do
        x = load(:input)
        y = load(:src_b)
        a = add_wrap(x, y)
        store(:dst, a)
      end
    {% end %}
    {% for term in ["any_match", "all_match", "first_match"] %}
      SIMD::Kernel::Compiler.compile_family :masked_{{term.id}}_{{s.id}}, params: {input: {{st}}, lo: {{t}}, hi: {{t}}}, element_type: {{t}}, masked_tail: 1, private_kernels: false do
        x = load(:input)
        m = between(x, :lo, :hi)
        {{term.id}}(m)
      end
    {% end %}
    SIMD::Kernel::Compiler.compile_family :masked_wrap_{{s.id}}, params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}}, masked_tail: 1, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      v = add_wrap(x, y)
      sum_wrap(v)
    end
    SIMD::Kernel::Compiler.compile_family :masked_dot_{{s.id}}, params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}}, masked_tail: 1, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      dot_widen(x, y)
    end
    SIMD::Kernel::Compiler.compile_family :masked_dot1_{{s.id}}, params: {input: {{st}}}, element_type: {{t}}, masked_tail: 1, private_kernels: false do
      x = load(:input)
      dot_widen(x, x)
    end
    # Reduction inputs that are not zero where the loads are zero, so the
    # lanes past the end must be zeroed again before they are summed.
    SIMD::Kernel::Compiler.compile_family :masked_sumnot_{{s.id}}, params: {input: {{st}}}, element_type: {{t}}, masked_tail: 1, private_kernels: false do
      x = load(:input)
      v = bit_not(x)
      sum_widen(v)
    end
    SIMD::Kernel::Compiler.compile_family :masked_wrapnot_{{s.id}}, params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}}, masked_tail: 1, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      a = add_wrap(x, y)
      v = bit_not(a)
      sum_wrap(v)
    end
    SIMD::Kernel::Compiler.compile_family :masked_dotnot_{{s.id}}, params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}}, masked_tail: 1, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      u = bit_not(x)
      w = bit_not(y)
      dot_widen(u, w)
    end
    # A store and a count in one graph, choose from vectors and slices.
    SIMD::Kernel::Compiler.compile_family :masked_mixed_{{s.id}}, params: {dst: {{st}}, input: {{st}}, src_b: {{st}}, lo: {{t}}, hi: {{t}}, yes: {{st}}, no: {{st}}}, element_type: {{t}}, masked_tail: 1, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      bt = between(x, :lo, :hi)
      p = mul_wrap(x, y)
      c1 = choose(bt, p, :yes)
      c2 = choose(bt, :no, c1)
      store(:dst, c2)
      count_match(bt)
    end
  end

  masked_int UInt8, Bytes, u8
  masked_int UInt16, Slice(UInt16), u16
  masked_int Int16, Slice(Int16), i16
  masked_int UInt32, Slice(UInt32), u32
  masked_int Int32, Slice(Int32), i32

  # Byte-only operations: saturating math, averaging and a table lookup.
  SIMD::Kernel::Compiler.compile_family :masked_bytes_u8, params: {dst: Bytes, input: Bytes, src_b: Bytes}, masked_tail: 1, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    a = add_sat(x, y)
    b = lookup16(a, [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 97, 98, 99, 100, 101, 102])
    store(:dst, b)
  end
end

module Test::Masked
  PAD     = 80
  LENGTHS = (0..200).to_a + [255, 256, 257, 1023, 4097]

  def self.direct? : Bool
    SIMD::CPU.avx512? && SIMD::CPU.popcnt?
  end

  # kind 0: narrow values (many matches and equal elements); 1: full range;
  # 2: the type's edges.
  def self.value(t : T.class, kind : Int32, rng : Random) : T forall T
    edges = [T::MIN, T::MAX, T.zero, T.new(1), T::MIN &+ 1, T::MAX &- 1]
    case kind
    when 0 then T.new!(rng.rand(-3..3) &+ (T::MIN == T.zero ? 4 : 0))
    when 1 then rng.rand(T::MIN..T::MAX)
    else        edges[rng.rand(edges.size)]
    end
  end

  # A buffer of off + n + PAD elements: data at [off, off + n), `pad`
  # elsewhere. Returns the buffer and the n-element view.
  def self.view(t : T.class, off : Int32, n : Int32, kind : Int32, pad : T, rng : Random) : Tuple(Slice(T), Slice(T)) forall T
    buf = Slice(T).new(off + n + PAD) { |i| i >= off && i < off + n ? value(t, kind, rng) : pad }
    {buf, buf[off, n]}
  end

  # A narrow inclusive range, or the whole type for kind 2.
  def self.bounds(t : T.class, kind : Int32, rng : Random) : Tuple(T, T) forall T
    return {T::MIN, T::MAX} if kind == 2
    base = T::MIN == T.zero ? 2 : -3
    a = T.new!(rng.rand(0..6) &+ base)
    b = T.new!(rng.rand(0..6) &+ base)
    a <= b ? {a, b} : {b, a}
  end

  # Lengths x kinds x offsets 0 and 1 x two paddings: one that would match
  # the range (or be the low bound), one at the type's maximum.
  def self.each_case(t : T.class, &) forall T
    rng = Random.new(51)
    LENGTHS.each do |n|
      3.times do |kind|
        2.times do |off|
          lo, hi = bounds(t, kind, rng)
          [lo, T::MAX].each { |pad| yield n, kind, off, pad, lo, hi, rng }
        end
      end
    end
  end

  # Calls the family on Scalar for the reference, then each named
  # `_avx512` kernel after poison; result and destination must match and
  # the destination buffer outside the view must keep its pattern.
  macro check(t, off, n, names, *args)
    %ref_buf = Test::Support.padded_canary_buffer({{t}}, {{n}}, Test::Masked::PAD, {{off}})
    %want = SIMD::X86::Family::Generated.{{names[0].id}}(%ref_buf[{{off}}, {{n}}], {{args.splat}}, backend: SIMD::Backend::Scalar)
    {% if flag?(:x86_64) %}
      if Test::Masked.direct?
        {% for name in names %}
          %buf = Test::Support.padded_canary_buffer({{t}}, {{n}}, Test::Masked::PAD, {{off}})
          Test::Support.poison_zmm
          SIMD::X86::Family::Generated.{{(name.id.stringify + "_avx512").id}}(%buf[{{off}}, {{n}}], {{args.splat}}).should eq(%want)
          %buf.should eq(%ref_buf)
        {% end %}
      end
    {% end %}
  end

  macro check_red(names, *args)
    %want = SIMD::X86::Family::Generated.{{names[0].id}}({{args.splat}}, backend: SIMD::Backend::Scalar)
    {% if flag?(:x86_64) %}
      if Test::Masked.direct?
        {% for name in names %}
          Test::Support.poison_zmm
          SIMD::X86::Family::Generated.{{(name.id.stringify + "_avx512").id}}({{args.splat}}).should eq(%want)
        {% end %}
      end
    {% end %}
  end

  # Two pages of data followed by an inaccessible page; returns a pointer
  # to the first byte of the inaccessible page.
  def self.guarded : UInt8*
    Test::Support.guarded_end
  end
end

describe "AVX-512 masked tails" do
  {% for cfg in [{UInt8, "u8"}, {UInt16, "u16"}, {Int16, "i16"}, {UInt32, "u32"}, {Int32, "i32"}] %}
    {% t = cfg[0] %}{% s = cfg[1] %}
    it "counts, sums and stores without touching elements past the end ({{t.id}})" do
      Test::Masked.each_case({{t}}) do |n, kind, off, pad, lo, hi, rng|
        _, a = Test::Masked.view({{t}}, off, n, kind, pad, rng)
        _, b = Test::Masked.view({{t}}, off, n, (kind + 1) % 3, pad, rng)
        Test::Masked.check_red([masked_count_{{s.id}}, masked_count_{{s.id}}_d, masked_count_{{s.id}}_n], a, lo, hi)
        Test::Masked.check_red([masked_sum_{{s.id}}, masked_sum_{{s.id}}_d, masked_sum_{{s.id}}_n], a, b)
        Test::Masked.check({{t}}, off, n, [masked_store_{{s.id}}, masked_store_{{s.id}}_d, masked_store_{{s.id}}_n], a, b)
      end
    end

    it "answers any, all and first match from the elements in range only ({{t.id}})" do
      Test::Masked.each_case({{t}}) do |n, kind, off, pad, lo, hi, rng|
        _, a = Test::Masked.view({{t}}, off, n, kind, pad, rng)
        Test::Masked.check_red([masked_any_match_{{s.id}}], a, lo, hi)
        Test::Masked.check_red([masked_first_match_{{s.id}}], a, lo, hi)
        # For all_match, pad with a value outside the range when there is one.
        miss = hi == {{t}}::MAX ? (lo == {{t}}::MIN ? pad : lo &- 1) : hi &+ 1
        _, c = Test::Masked.view({{t}}, off, n, 0, miss, rng)
        c.map! { |e| e < lo || e > hi ? lo : e } if kind == 0
        Test::Masked.check_red([masked_all_match_{{s.id}}], c, lo, hi)
        Test::Masked.check_red([masked_all_match_{{s.id}}], a, lo, hi)
      end
    end

    it "computes wrapping sums, dots and a mixed store and count ({{t.id}})" do
      Test::Masked.each_case({{t}}) do |n, kind, off, pad, lo, hi, rng|
        _, a = Test::Masked.view({{t}}, off, n, kind, pad, rng)
        _, b = Test::Masked.view({{t}}, off, n, (kind + 1) % 3, pad, rng)
        _, y = Test::Masked.view({{t}}, off, n, 1, pad, rng)
        _, z = Test::Masked.view({{t}}, off, n, 2, pad, rng)
        Test::Masked.check_red([masked_wrap_{{s.id}}], a, b)
        Test::Masked.check_red([masked_dot_{{s.id}}], a, b)
        Test::Masked.check_red([masked_dot1_{{s.id}}], a)
        Test::Masked.check_red([masked_sumnot_{{s.id}}], a)
        Test::Masked.check_red([masked_wrapnot_{{s.id}}], a, b)
        Test::Masked.check_red([masked_dotnot_{{s.id}}], a, b)
        Test::Masked.check({{t}}, off, n, [masked_mixed_{{s.id}}], a, b, lo, hi, y, z)
      end
    end
  {% end %}

  it "applies saturating math and a lookup with a masked store" do
    Test::Masked.each_case(UInt8) do |n, kind, off, pad, lo, hi, rng|
      _, a = Test::Masked.view(UInt8, off, n, kind, pad, rng)
      _, b = Test::Masked.view(UInt8, off, n, 1, pad, rng)
      Test::Masked.check(UInt8, off, n, [masked_bytes_u8], a, b)
    end
  end

  {% if flag?(:x86_64) %}
    it "never faults on masked lanes beyond an inaccessible page" do
      next unless Test::Masked.direct?
      end_in = Test::Masked.guarded
      end_out = Test::Masked.guarded
      rng = Random.new(511)
      (1..200).each do |n|
        a = Bytes.new(end_in - n, n)
        a.map! { rng.rand(256).to_u8 }
        SIMD::X86::Family::Generated.masked_count_u8_avx512(a, 10_u8, 90_u8).should eq(SIMD::X86::Family::Generated.masked_count_u8(a, 10_u8, 90_u8, backend: SIMD::Backend::Scalar))
        SIMD::X86::Family::Generated.masked_first_match_u8_avx512(a, 0_u8, 0_u8).should eq(SIMD::X86::Family::Generated.masked_first_match_u8(a, 0_u8, 0_u8, backend: SIMD::Backend::Scalar))
        SIMD::X86::Family::Generated.masked_dot_u8_avx512(a, a).should eq(SIMD::X86::Family::Generated.masked_dot_u8(a, a, backend: SIMD::Backend::Scalar))
        d = Bytes.new(end_out - n, n)
        SIMD::X86::Family::Generated.masked_store_u8_avx512(d, a, a)
        d.each_with_index { |e, i| e.should eq(a[i] &+ a[i]) }
        w = Slice(UInt16).new((end_in - 2 * n).as(UInt16*), n)
        SIMD::X86::Family::Generated.masked_sum_u16_avx512(w, w).should eq(0)
        SIMD::X86::Family::Generated.masked_wrap_u16_avx512(w, w).should eq(SIMD::X86::Family::Generated.masked_wrap_u16(w, w, backend: SIMD::Backend::Scalar))
        q = Slice(Int32).new((end_in - 4 * n).as(Int32*), n)
        SIMD::X86::Family::Generated.masked_dot1_i32_avx512(q).should eq(SIMD::X86::Family::Generated.masked_dot1_i32(q, backend: SIMD::Backend::Scalar))
      end
    end
  {% end %}
end
