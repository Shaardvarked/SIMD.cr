require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"
require "./support/canary-buffers"

# AVX-512 kernels for integer graphs. Every family below also gets an
# `_avx512` kernel (the AVX2 lowering on zmm registers, with native opmask
# comparisons, `between`, counts, any/all/first and packed stores). The
# spec calls that kernel directly, after zmm0-31 and k1 are filled with
# all-ones, and requires the result and the destination to match the
# family's Scalar projection exactly, as must the family on SSE2, AVX2 and
# Auto. The Scalar projections are checked against independent oracles by
# the earlier integer graph specs.
module SIMD::X86::Family::Generated
  macro avx512_int_int(t, st, s, lt, gt, le, ge)
    # Arithmetic, bit logic, min/max/clamp, a store and a count.
    SIMD::Kernel::Compiler.compile_family :avx512_int_arith_{{s.id}}, params: {dst: {{st}}, input: {{st}}, src_b: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      a = add_wrap(x, y)
      b = sub_wrap(x, y)
      c = mul_wrap(a, b)
      d = bit_and(c, x)
      e = bit_or(d, y)
      f = bit_xor(e, a)
      g = bit_not(f)
      lo = min_value(x, y)
      hi = max_value(x, y)
      h = clamp_value(g, lo, hi)
      k = max_value(h, b)
      m = min_value(k, c)
      ne = cmp_ne(m, x)
      store(:dst, m)
      count_match(ne)
    end

    # Every comparison of the type, between, all mask operations and choose
    # from vectors and slices; a1 is used again after its first choose.
    SIMD::Kernel::Compiler.compile_family :avx512_int_masks_{{s.id}}, params: {dst: {{st}}, input: {{st}}, src_b: {{st}}, lo: {{t}}, hi: {{t}}, yes: {{st}}, no: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      m1 = {{lt.id}}(x, y)
      m2 = {{gt.id}}(x, y)
      m3 = {{le.id}}(x, y)
      m4 = {{ge.id}}(x, y)
      eq = cmp_eq(x, y)
      ne = cmp_ne(x, y)
      bt = between(x, :lo, :hi)
      a1 = mask_and(m1, bt)
      a2 = mask_or(m2, eq)
      a3 = mask_xor(m3, ne)
      a4 = mask_and_not(m4, bt)
      a5 = mask_not(a3)
      c1 = choose(a1, x, y)
      c2 = choose(a2, c1, :yes)
      c3 = choose(a4, :no, c2)
      c4 = choose(a5, c3, x)
      c5 = choose(a1, c4, c1)
      store(:dst, c5)
      first_match(a2)
    end

    # Masks that stay in k1: g is read back into k1 right after it is
    # expanded and read again later as a vector (by mask_or) and through k1
    # after other masks have passed through k1 (n, then e).
    SIMD::Kernel::Compiler.compile_family :avx512_int_kmask_{{s.id}}, params: {dst: {{st}}, input: {{st}}, src_b: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      e = cmp_eq(x, y)
      g = {{gt.id}}(x, y)
      c1 = choose(g, x, y)
      m = mask_or(g, e)
      n = mask_not(m)
      c2 = choose(n, c1, y)
      c3 = choose(e, c2, x)
      c4 = choose(g, c3, y)
      store(:dst, c4)
    end

    # The four mask terminals over the same predicate.
    {% for term in %w(count_match any_match all_match first_match) %}
      SIMD::Kernel::Compiler.compile_family :avx512_int_{{term.id}}_{{s.id}}, params: {input: {{st}}, src_b: {{st}}, lo: {{t}}, hi: {{t}}}, element_type: {{t}}, private_kernels: false do
        x = load(:input)
        y = load(:src_b)
        bt = between(x, :lo, :hi)
        ge = {{ge.id}}(x, y)
        m = mask_or(bt, ge)
        {{term.id}}(m)
      end
    {% end %}

    # Reductions.
    SIMD::Kernel::Compiler.compile_family :avx512_int_sum_{{s.id}}, params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      v = bit_xor(x, y)
      sum_widen(v)
    end
    SIMD::Kernel::Compiler.compile_family :avx512_int_wrap_{{s.id}}, params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      v = add_wrap(x, y)
      sum_wrap(v)
    end
    SIMD::Kernel::Compiler.compile_family :avx512_int_dot_{{s.id}}, params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      dot_widen(x, y)
    end
    SIMD::Kernel::Compiler.compile_family :avx512_int_min_{{s.id}}, params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      v = sub_wrap(x, y)
      min_reduce(v)
    end
    SIMD::Kernel::Compiler.compile_family :avx512_int_max_{{s.id}}, params: {input: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      max_reduce(x)
    end
  end

  avx512_int_int UInt8, Bytes, u8, cmp_lt_unsigned, cmp_gt_unsigned, cmp_le_unsigned, cmp_ge_unsigned
  avx512_int_int UInt16, Slice(UInt16), u16, cmp_lt_unsigned, cmp_gt_unsigned, cmp_le_unsigned, cmp_ge_unsigned
  avx512_int_int Int16, Slice(Int16), i16, cmp_lt_signed, cmp_gt_signed, cmp_le_signed, cmp_ge_signed
  avx512_int_int UInt32, Slice(UInt32), u32, cmp_lt_unsigned, cmp_gt_unsigned, cmp_le_unsigned, cmp_ge_unsigned
  avx512_int_int Int32, Slice(Int32), i32, cmp_lt_signed, cmp_gt_signed, cmp_le_signed, cmp_ge_signed

  # Saturating and rounding-average arithmetic.
  {% for cfg in [{UInt8, "Bytes", "u8", true}, {UInt16, "Slice(UInt16)", "u16", true}, {Int16, "Slice(Int16)", "i16", false}] %}
    SIMD::Kernel::Compiler.compile_family :avx512_int_sat_{{cfg[2].id}}, params: {dst: {{cfg[1].id}}, input: {{cfg[1].id}}, src_b: {{cfg[1].id}}}, element_type: {{cfg[0]}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      a = add_sat(x, y)
      b = sub_sat(x, y)
      {% if cfg[3] %}
        c = avg_round(a, b)
        d = sub_sat(c, y)
      {% else %}
        d = sub_sat(b, a)
      {% end %}
      e = add_sat(d, a)
      store(:dst, e)
    end
  {% end %}

  # Byte swaps and constant shifts.
  {% for cfg in [{UInt16, "Slice(UInt16)", "u16"}, {Int16, "Slice(Int16)", "i16"}, {UInt32, "Slice(UInt32)", "u32"}, {Int32, "Slice(Int32)", "i32"}] %}
    SIMD::Kernel::Compiler.compile_family :avx512_int_swap_{{cfg[2].id}}, params: {dst: {{cfg[1].id}}, input: {{cfg[1].id}}, src_b: {{cfg[1].id}}}, element_type: {{cfg[0]}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      a = byte_swap(x)
      b = add_wrap(a, y)
      c = byte_swap(b)
      store(:dst, c)
    end
  {% end %}
  SIMD::Kernel::Compiler.compile_family :avx512_int_shift_u32, params: {dst: Slice(UInt32), input: Slice(UInt32)}, element_type: UInt32, private_kernels: false do
    x = load(:input)
    a = shl_const(x, 7)
    b = shr_const(x, 25)
    c = bit_or(a, b)
    store(:dst, c)
  end
  SIMD::Kernel::Compiler.compile_family :avx512_int_sar_i32, params: {dst: Slice(Int32), input: Slice(Int32)}, element_type: Int32, private_kernels: false do
    x = load(:input)
    a = sar_const(x, 13)
    b = add_wrap(a, x)
    store(:dst, b)
  end

  # Table lookups (pshufb on zmm stays within each 128-bit lane).
  SIMD::Kernel::Compiler.compile_family :avx512_int_lut_u8, params: {dst: Bytes, input: Bytes}, private_kernels: false do
    x = load(:input)
    a = lookup16(x, [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 97, 98, 99, 100, 101, 102])
    b = lookup16_high(x, [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4])
    c = add_wrap(a, b)
    store(:dst, c)
  end

  {% if flag?(:x86_64) %}
    # Packed bit stores: 64 bytes (kmovq) and 32 words (kmovd) per chunk.
    SIMD::Kernel::Compiler.compile_family :avx512_int_packed_u8, params: {dst: Bytes, input: Bytes, lo: UInt8, hi: UInt8}, private_kernels: false do
      x = load(:input)
      m = between(x, :lo, :hi)
      store_packed(:dst, m)
    end
    SIMD::Kernel::Compiler.compile_family :avx512_int_packed_u16, params: {dst: Bytes, input: Slice(UInt16), src_b: Slice(UInt16)}, element_type: UInt16, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      m = cmp_lt_unsigned(x, y)
      n = cmp_eq(x, y)
      o = mask_or(m, n)
      store_packed(:dst, o)
    end
  {% end %}

  # The :minmax range lowering (UInt8 has it on every ISA).
  SIMD::Kernel::Compiler.compile_family :avx512_int_minmax_u8, params: {dst: Bytes, input: Bytes, lo: UInt8, hi: UInt8, yes: Bytes, no: Bytes}, range_lowering: :minmax, private_kernels: false do
    x = load(:input)
    m = between(x, :lo, :hi)
    c = choose(m, :yes, :no)
    store(:dst, c)
    count_match(m)
  end

  {% if flag?(:x86_64) %}
    # UInt16 and UInt32 :minmax need AVX2 or AVX-512 (SSE2 and SSE4.1 reject it), so these are
    # kernels, not families; the AVX-512 kernel is checked against the AVX2 kernel.
    {% for cfg in [{UInt16, "Slice(UInt16)", "u16"}, {UInt32, "Slice(UInt32)", "u32"}] %}
      {% for isa in [:avx2, :avx512] %}
        SIMD::Kernel::Compiler.compile :avx512_int_minmax_{{cfg[2].id}}_{{isa.id}}, {{isa}}, params: {dst: {{cfg[1].id}}, input: {{cfg[1].id}}, lo: {{cfg[0]}}, hi: {{cfg[0]}}, yes: {{cfg[1].id}}, no: {{cfg[1].id}}}, element_type: {{cfg[0]}}, range_lowering: :minmax do
          x = load(:input)
          m = between(x, :lo, :hi)
          c = choose(m, :yes, :no)
          store(:dst, c)
          first_match(m)
        end
      {% end %}
    {% end %}
  {% end %}

  # Register pressure on SSE2/AVX2: for 32-bit, the largest graphs that keep the vector sum and
  # the smallest that fall back to the per-block widening loop. The 16-bit pairs sit one graph
  # below their boundary, so both keep the vector sum; compiler-pair-bias_spec.cr tests that boundary.
  {% for cfg in [{UInt32, "u32", 14, 14, true}, {Int32, "i32", 12, 13, false}, {Int16, "i16", 11, 12, false}, {UInt16, "u16", 10, 11, false}] %}
    {% type = cfg[0] %}{% tag = cfg[1] %}
    {% for side in [{"fit", cfg[2], false}, {"edge", cfg[3], cfg[4]}] %}
      {% k = side[1] %}{% extra = side[2] %}
      SIMD::Kernel::Compiler.compile_family :avx512_int_{{side[0].id}}_sum_{{tag.id}},
        params: {input: Slice({{type}}), src_b: Slice({{type}})}, element_type: {{type}}, fold_linear: false, private_kernels: false do
        x = load(:input)
        y = load(:src_b)
        {% for i in 1..k %}
          v{{i}} = {{ (i % 2 == 0 ? "add_wrap" : "sub_wrap").id }}({{ (i == 1 ? "x" : "v#{i - 1}").id }}, {{ (i % 3 == 0 ? "x" : "y").id }})
        {% end %}
        {% for i in 1..k %}
          w{{i}} = add_wrap({{ (i == 1 ? "v#{k}" : "w#{i - 1}").id }}, v{{i}})
        {% end %}
        {% if extra %}
          z = add_wrap(w{{k}}, v1)
          sum_widen(z)
        {% else %}
          sum_widen(w{{k}})
        {% end %}
      end
    {% end %}
  {% end %}
end

module Test::AVX512::Integer
  LENGTHS  = (0..70).to_a + [127, 128, 129, 191, 192, 193, 255, 256, 257, 511, 512, 513, 1023, 1025, 4097, 8193]
  BACKENDS = [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto]

  def self.supported
    BACKENDS.select { |b| b.auto? || SIMD::CPU.supported?(b) }
  end

  def self.direct? : Bool
    SIMD::CPU.avx512? && SIMD::CPU.popcnt?
  end

  # kind 0: a narrow range (many equal values); 1: the full range;
  # 2: the type's edges.
  def self.ints(t : T.class, n : Int32, kind : Int32, rng : Random) : Slice(T) forall T
    edges = [T::MIN, T::MAX, T.zero, T.new(1), T::MIN &+ 1, T::MAX &- 1, T::MAX // 2, T::MIN // 2]
    Slice(T).new(n) do
      case kind
      when 0 then T.new!(rng.rand(-3..3) &+ (T::MIN == T.zero ? 4 : 0))
      when 1 then rng.rand(T::MIN..T::MAX)
      else        edges[rng.rand(edges.size)]
      end
    end
  end

  # An inclusive range; kind 2 is the whole type, so all_match can hold.
  def self.bounds(t : T.class, kind : Int32, rng : Random) : Tuple(T, T) forall T
    return {T::MIN, T::MAX} if kind == 2
    a = kind == 0 ? T.new!(rng.rand(0..6) &+ (T::MIN == T.zero ? 2 : -3)) : rng.rand(T::MIN..T::MAX)
    b = kind == 0 ? T.new!(rng.rand(0..6) &+ (T::MIN == T.zero ? 2 : -3)) : rng.rand(T::MIN..T::MAX)
    a <= b ? {a, b} : {b, a}
  end

  def self.each_case(&)
    rng = Random.new(50)
    LENGTHS.each do |n|
      3.times { |kind| yield n, kind, rng }
    end
  end

  # Runs a graph on Scalar (the reference), every supported backend and the
  # direct AVX-512 kernel. The block gets a destination prefilled with a
  # pattern, how to call (:family or :x512) and the backend, and returns the
  # call's result; both the result and the destination must match.
  def self.check(dst_type : D.class, dn : Int32, &) forall D
    want_d = Test::Support.canary_buffer(D, dn)
    want = yield want_d, :family, SIMD::Backend::Scalar
    supported.each do |b|
      got_d = Test::Support.canary_buffer(D, dn)
      got = yield got_d, :family, b
      got.should eq(want)
      got_d.should eq(want_d)
    end
    {% if flag?(:x86_64) %}
      if direct?
        got_d = Test::Support.canary_buffer(D, dn)
        got = yield got_d, :x512, SIMD::Backend::Auto
        got.should eq(want)
        got_d.should eq(want_d)
      end
    {% end %}
  end

  # Family call on a backend, or the family's _avx512 kernel after poison.
  macro run(name, how, be, *args)
    {% if flag?(:x86_64) %}
      ({{how}} == :x512 ? (Test::Support.poison_zmm; SIMD::X86::Family::Generated.{{(name.id.stringify + "_avx512").id}}({{args.splat}})) : SIMD::X86::Family::Generated.{{name.id}}({{args.splat}}, backend: {{be}}))
    {% else %}
      SIMD::X86::Family::Generated.{{name.id}}({{args.splat}}, backend: {{be}})
    {% end %}
  end
end

describe "AVX-512 integer kernels" do
  {% for cfg in [{UInt8, "u8"}, {UInt16, "u16"}, {Int16, "i16"}, {UInt32, "u32"}, {Int32, "i32"}] %}
    {% t = cfg[0] %}{% s = cfg[1] %}
    it "matches Scalar for arithmetic, logic, min/max and clamp ({{t.id}})" do
      Test::AVX512::Integer.each_case do |n, kind, rng|
        a = Test::AVX512::Integer.ints({{t}}, n, kind, rng)
        b = Test::AVX512::Integer.ints({{t}}, n, (kind + 1) % 3, rng)
        Test::AVX512::Integer.check({{t}}, n) { |d, how, be| Test::AVX512::Integer.run(avx512_int_arith_{{s.id}}, how, be, d, a, b) }
      end
    end

    it "matches Scalar for every comparison, mask operation and choose ({{t.id}})" do
      Test::AVX512::Integer.each_case do |n, kind, rng|
        a = Test::AVX512::Integer.ints({{t}}, n, kind, rng)
        b = Test::AVX512::Integer.ints({{t}}, n, kind, rng)
        yes = Test::AVX512::Integer.ints({{t}}, n, 1, rng)
        no = Test::AVX512::Integer.ints({{t}}, n, 2, rng)
        lo, hi = Test::AVX512::Integer.bounds({{t}}, kind, rng)
        Test::AVX512::Integer.check({{t}}, n) { |d, how, be| Test::AVX512::Integer.run(avx512_int_masks_{{s.id}}, how, be, d, a, b, lo, hi, yes, no) }
        Test::AVX512::Integer.check({{t}}, n) { |d, how, be| Test::AVX512::Integer.run(avx512_int_kmask_{{s.id}}, how, be, d, a, b) }
      end
    end

    it "matches Scalar for count, any, all and first ({{t.id}})" do
      Test::AVX512::Integer.each_case do |n, kind, rng|
        a = Test::AVX512::Integer.ints({{t}}, n, kind, rng)
        b = Test::AVX512::Integer.ints({{t}}, n, kind == 2 ? 1 : kind, rng)
        lo, hi = Test::AVX512::Integer.bounds({{t}}, kind, rng)
        {% for term in %w(count_match any_match all_match first_match) %}
          Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_{{term.id}}_{{s.id}}, how, be, a, b, lo, hi) }
        {% end %}
        # A single match placed at each position of the last chunk.
        if n > 0 && kind == 0
          z = Slice({{t}}).new(n, {{t}}::MAX // 2)
          top = Slice({{t}}).new(n, {{t}}::MAX)
          [0, n // 2, n - 1].each do |i|
            z.fill({{t}}::MAX // 2)
            z[i] = {{t}}.zero
            Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_first_match_{{s.id}}, how, be, z, top, {{t}}.zero, {{t}}.zero) }
            Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_count_match_{{s.id}}, how, be, z, top, {{t}}.zero, {{t}}.zero) }
          end
        end
      end
    end

    it "matches Scalar for sums, wrapping sums, dot products and min/max ({{t.id}})" do
      Test::AVX512::Integer.each_case do |n, kind, rng|
        a = Test::AVX512::Integer.ints({{t}}, n, kind, rng)
        b = Test::AVX512::Integer.ints({{t}}, n, kind, rng)
        Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_sum_{{s.id}}, how, be, a, b) }
        Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_wrap_{{s.id}}, how, be, a, b) }
        Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_dot_{{s.id}}, how, be, a, b) }
        Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_min_{{s.id}}, how, be, a, b) }
        Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_max_{{s.id}}, how, be, a) }
      end
    end
  {% end %}

  it "matches Scalar for saturating, averaging, byte-swap, shift and lookup graphs" do
    Test::AVX512::Integer.each_case do |n, kind, rng|
      {% for cfg in [{UInt8, "u8"}, {UInt16, "u16"}, {Int16, "i16"}] %}
        a = Test::AVX512::Integer.ints({{cfg[0]}}, n, kind, rng)
        b = Test::AVX512::Integer.ints({{cfg[0]}}, n, (kind + 2) % 3, rng)
        Test::AVX512::Integer.check({{cfg[0]}}, n) { |d, how, be| Test::AVX512::Integer.run(avx512_int_sat_{{cfg[1].id}}, how, be, d, a, b) }
      {% end %}
      {% for cfg in [{UInt16, "u16"}, {Int16, "i16"}, {UInt32, "u32"}, {Int32, "i32"}] %}
        a = Test::AVX512::Integer.ints({{cfg[0]}}, n, kind, rng)
        b = Test::AVX512::Integer.ints({{cfg[0]}}, n, 1, rng)
        Test::AVX512::Integer.check({{cfg[0]}}, n) { |d, how, be| Test::AVX512::Integer.run(avx512_int_swap_{{cfg[1].id}}, how, be, d, a, b) }
      {% end %}
      u = Test::AVX512::Integer.ints(UInt32, n, kind, rng)
      Test::AVX512::Integer.check(UInt32, n) { |d, how, be| Test::AVX512::Integer.run(avx512_int_shift_u32, how, be, d, u) }
      i = Test::AVX512::Integer.ints(Int32, n, kind, rng)
      Test::AVX512::Integer.check(Int32, n) { |d, how, be| Test::AVX512::Integer.run(avx512_int_sar_i32, how, be, d, i) }
      bytes = Test::AVX512::Integer.ints(UInt8, n, 1, rng)
      Test::AVX512::Integer.check(UInt8, n) { |d, how, be| Test::AVX512::Integer.run(avx512_int_lut_u8, how, be, d, bytes) }
    end
  end

  it "matches Scalar for packed bit stores and the :minmax range lowering" do
    Test::AVX512::Integer.each_case do |n, kind, rng|
      a = Test::AVX512::Integer.ints(UInt8, n, kind, rng)
      lo, hi = Test::AVX512::Integer.bounds(UInt8, kind, rng)
      {% if flag?(:x86_64) %}
        Test::AVX512::Integer.check(UInt8, (n + 7) // 8) { |d, how, be| Test::AVX512::Integer.run(avx512_int_packed_u8, how, be, d, a, lo, hi) }
        w = Test::AVX512::Integer.ints(UInt16, n, kind, rng)
        v = Test::AVX512::Integer.ints(UInt16, n, kind, rng)
        Test::AVX512::Integer.check(UInt8, (n + 7) // 8) { |d, how, be| Test::AVX512::Integer.run(avx512_int_packed_u16, how, be, d, w, v) }
      {% end %}
      yes = Test::AVX512::Integer.ints(UInt8, n, 1, rng)
      no = Test::AVX512::Integer.ints(UInt8, n, 1, rng)
      Test::AVX512::Integer.check(UInt8, n) { |d, how, be| Test::AVX512::Integer.run(avx512_int_minmax_u8, how, be, d, a, lo, hi, yes, no) }
      {% if flag?(:x86_64) %}
        if Test::AVX512::Integer.direct?
          {% for cfg in [{UInt16, "u16"}, {UInt32, "u32"}] %}
            x = Test::AVX512::Integer.ints({{cfg[0]}}, n, kind, rng)
            y = Test::AVX512::Integer.ints({{cfg[0]}}, n, 1, rng)
            z = Test::AVX512::Integer.ints({{cfg[0]}}, n, 2, rng)
            l, h = Test::AVX512::Integer.bounds({{cfg[0]}}, kind, rng)
            want = Slice({{cfg[0]}}).new(n, {{cfg[0]}}.zero)
            got = Slice({{cfg[0]}}).new(n, {{cfg[0]}}.zero)
            first = SIMD::X86::Family::Generated.avx512_int_minmax_{{cfg[1].id}}_avx2(want, x, l, h, y, z)
            Test::Support.poison_zmm
            SIMD::X86::Family::Generated.avx512_int_minmax_{{cfg[1].id}}_avx512(got, x, l, h, y, z).should eq(first)
            got.should eq(want)
          {% end %}
        end
      {% end %}
    end
  end

  it "keeps the vector sum and the per-block widening fallback under register pressure" do
    Test::AVX512::Integer.each_case do |n, kind, rng|
      {% for cfg in [{UInt32, "u32"}, {Int32, "i32"}, {Int16, "i16"}, {UInt16, "u16"}] %}
        a = Test::AVX512::Integer.ints({{cfg[0]}}, n, kind, rng)
        b = Test::AVX512::Integer.ints({{cfg[0]}}, n, 1, rng)
        Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_fit_sum_{{cfg[1].id}}, how, be, a, b) }
        Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_edge_sum_{{cfg[1].id}}, how, be, a, b) }
      {% end %}
    end
  end

  it "matches Scalar on long inputs, where Auto always uses AVX-512 for a reduction" do
    rng = Random.new(5050)
    [65_537, 300_001].each do |n|
      a = Test::AVX512::Integer.ints(UInt8, n, 1, rng)
      b = Test::AVX512::Integer.ints(UInt8, n, 0, rng)
      Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_count_match_u8, how, be, a, b, 10_u8, 200_u8) }
      Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_sum_u8, how, be, a, b) }
      Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_dot_u8, how, be, a, b) }
      w = Test::AVX512::Integer.ints(Int16, n, 1, rng)
      v = Test::AVX512::Integer.ints(Int16, n, 1, rng)
      Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_dot_i16, how, be, w, v) }
      Test::AVX512::Integer.check(UInt8, 0) { |_, how, be| Test::AVX512::Integer.run(avx512_int_edge_sum_i16, how, be, w, v) }
    end
  end

  it "matches Scalar on both sides of Auto's L1 threshold for a store" do
    rng = Random.new(5051)
    edge = SIMD::CPU.l1d_bytes // 3 # dst, input and src_b: 3 bytes per element
    [edge - 1, edge, edge + 1].each do |n|
      a = Test::AVX512::Integer.ints(UInt8, n, 1, rng)
      b = Test::AVX512::Integer.ints(UInt8, n, 0, rng)
      want = Bytes.new(n, 0_u8)
      got = Bytes.new(n, 0_u8)
      SIMD::X86::Family::Generated.avx512_int_arith_u8(want, a, b, backend: SIMD::Backend::Scalar).should eq(
        SIMD::X86::Family::Generated.avx512_int_arith_u8(got, a, b))
      got.should eq(want)
    end
  end

  it "runs an in-place AVX-512 store kernel" do
    rng = Random.new(5052)
    [64, 1000, 4097].each do |n|
      buf = Test::AVX512::Integer.ints(UInt16, n, 1, rng)
      other = Test::AVX512::Integer.ints(UInt16, n, 1, rng)
      want = Slice(UInt16).new(n, 0_u16)
      SIMD::X86::Family::Generated.avx512_int_sat_u16(want, buf, other, backend: SIMD::Backend::Scalar)
      copy = buf.dup
      SIMD::X86::Family::Generated.avx512_int_sat_u16(copy, copy, other)
      copy.should eq(want)
      {% if flag?(:x86_64) %}
        if Test::AVX512::Integer.direct?
          copy = buf.dup
          SIMD::X86::Family::Generated.avx512_int_sat_u16_avx512(copy, copy, other)
          copy.should eq(want)
        end
      {% end %}
    end
  end

  it "rejects inverted bounds (lo > hi) in compile_family range_lowering: :minmax" do
    x = Bytes.new(32) { |i| (i * 8).to_u8! }
    y = Bytes.new(32, 1_u8)
    z = Bytes.new(32, 2_u8)
    dst = Bytes.new(32, 0_u8)
    Test::AVX512::Integer.supported.each do |be|
      expect_raises(ArgumentError, "SIMD family: invalid inclusive range") do
        SIMD::X86::Family::Generated.avx512_int_minmax_u8(dst, x, 200_u8, 100_u8, y, z, backend: be)
      end
    end
  end
end
