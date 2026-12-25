require "./spec-helper"
require "../src/SIMD/compiler"

# Fixes found by a code smell pass.
#  - The linear fold (fold_linear) rebuilt every surviving node from a fixed
#    key list that predates mixed-width graphs, so a folded graph lost each
#    narrow load's :storage and read the narrow source at full width (wrong
#    results on every tier, and a read past the end of the source). Each
#    graph below folds (add_wrap then sub_wrap of the same value) over narrow
#    sources; every kernel, the scalar projection included, is checked
#    against a plain Crystal loop, with high padding past each source so a
#    read past the end shows up as a wrong value.
#  - Packed-store, plain-store and reduction families listed the slice types
#    they length-check by name and left out Slice(UInt8), which a 16- or
#    32-bit graph accepts as a narrow source; the packed overlap check also
#    sized every reader by the input's element type.
module Test::Regression::Kernels
  macro g(name, params, element_type, &block)
    {% for isa in [:sse2, :sse41, :avx2, :avx512] %}
      SIMD::Kernel::Compiler.compile :{{name.id}}_{{isa.id}}, {{isa}}, params: {{params}}, element_type: {{element_type}} do
        {{block.body}}
      end
    {% end %}
    SIMD::Kernel::Compiler.compile :{{name.id}}_avx512m, :avx512, masked_tail: 1, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
    SIMD::Kernel::Compiler.compile :{{name.id}}_ref, :sse2, scalar_only: true, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
  end

  {% if flag?(:x86_64) %}
    # (x + y) - y folds to x, a Bytes source in a UInt16 graph.
    g :f16, {dst: Slice(UInt16), input: Slice(UInt16), src_b: Bytes}, UInt16 do
      y = load(:input)
      x = load(:src_b)
      s = add_wrap(x, y)
      t = sub_wrap(s, y)
      u = mul_wrap(t, y)
      store(:dst, u)
    end

    # Two folds over an Int8 and a UInt16 source in an Int32 graph.
    g :f32, {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int8), src_c: Slice(UInt16)}, Int32 do
      y = load(:input)
      b = load(:src_b)
      c = load(:src_c)
      s = add_wrap(b, y)
      t = sub_wrap(s, y)
      v = add_wrap(c, y)
      w = sub_wrap(v, y)
      m = mul_wrap(t, w)
      store(:dst, m)
    end

    # A fold feeding a reduction: sum of (x + y) - y over a Bytes source.
    g :fsum, {input: Slice(UInt16), src_b: Bytes}, UInt16 do
      y = load(:input)
      x = load(:src_b)
      s = add_wrap(x, y)
      t = sub_wrap(s, y)
      sum_widen(t)
    end

    # UInt16 store_packed(m1) + first_match(m2) with m1 == m2.
    g :u16_packed_first_same, {dst: Bytes, input: Slice(UInt16), lo: UInt16, hi: UInt16}, UInt16 do
      x = load(:input)
      m1 = between(x, :lo, :hi)
      store_packed(:dst, m1)
      first_match(m1)
    end

    # UInt16 store_packed(m1) + first_match(m2) with m1 != m2.
    g :u16_packed_first_diff, {dst: Bytes, input: Slice(UInt16), lo1: UInt16, hi1: UInt16, lo2: UInt16, hi2: UInt16}, UInt16 do
      x = load(:input)
      m1 = between(x, :lo1, :hi1)
      m2 = between(x, :lo2, :hi2)
      store_packed(:dst, m1)
      first_match(m2)
    end
  {% end %}
end

module Test::Regression::Families
  {% if flag?(:x86_64) %}
    SIMD::Kernel::Compiler.compile_family :regress_packed_u8,
      params: {dst: Bytes, input: Slice(UInt16), src_b: Slice(UInt8)},
      element_type: UInt16 do
      a = load(:input)
      b = load(:src_b)
      m = cmp_lt_unsigned(b, a)
      store_packed(:dst, m)
    end
  {% end %}

  SIMD::Kernel::Compiler.compile_family :regress_store_u8,
    params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt8)},
    element_type: UInt16 do
    a = load(:input)
    b = load(:src_b)
    c = add_wrap(a, b)
    store(:dst, c)
  end

  SIMD::Kernel::Compiler.compile_family :regress_sum_u8,
    params: {input: Slice(UInt16), src_b: Slice(UInt8)},
    element_type: UInt16 do
    a = load(:input)
    b = load(:src_b)
    c = add_wrap(a, b)
    sum_widen(c)
  end

  {% if flag?(:x86_64) %}
    SIMD::Kernel::Compiler.compile_family :regress_u16_packed_first_same,
      params: {dst: Bytes, input: Slice(UInt16), lo: UInt16, hi: UInt16},
      element_type: UInt16 do
      x = load(:input)
      m1 = between(x, :lo, :hi)
      store_packed(:dst, m1)
      first_match(m1)
    end

    SIMD::Kernel::Compiler.compile_family :regress_u16_packed_first_diff,
      params: {dst: Bytes, input: Slice(UInt16), lo1: UInt16, hi1: UInt16, lo2: UInt16, hi2: UInt16},
      element_type: UInt16 do
      x = load(:input)
      m1 = between(x, :lo1, :hi1)
      m2 = between(x, :lo2, :hi2)
      store_packed(:dst, m1)
      first_match(m2)
    end
  {% end %}
end

module Test::Regression
  PAD     = 80
  LENGTHS = (0..140).to_a + [255, 256, 257, 511, 1023, 4097]

  def self.isas : Array(String)
    list = ["sse2", "ref"]
    list << "sse41" if SIMD::CPU.sse41?
    list << "avx2" if SIMD::CPU.supported?(SIMD::Backend::AVX2)
    list += ["avx512", "avx512m"] if SIMD::CPU.avx512?
    list
  end

  # n random elements at offset off, followed by PAD elements of T::MAX.
  def self.buf(t : T.class, n : Int32, off : Int32, rng : Random) : Slice(T) forall T
    b = Slice(T).new(off + n + PAD, T::MAX)
    n.times { |i| b[off + i] = T.new!(rng.rand(UInt64::MAX)) }
    b[off, n]
  end

  def self.backends : Array(SIMD::Backend)
    [SIMD::Backend::Auto, SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2].select { |b| b.auto? || SIMD::CPU.supported?(b) }
  end
end

{% if flag?(:x86_64) %}
  describe "linear fold keeps narrow loads narrow" do
    it "f16: (x + y - y) * y over a Bytes source matches a plain loop on every kernel" do
      rng = Random.new(69)
      Test::Regression::LENGTHS.each do |n|
        [0, 1, 3].each do |off|
          y = Test::Regression.buf(UInt16, n, off, rng)
          x = Test::Regression.buf(UInt8, n, off, rng)
          want = Slice(UInt16).new(n) { |i| x[i].to_u16 &* y[i] }
          Test::Regression.isas.each do |isa|
            store = Slice(UInt16).new(n + Test::Regression::PAD, 0xA5A5_u16)
            dst = store[0, n]
            case isa
            when "sse2"    then Test::Regression::Kernels.f16_sse2(dst, y, x)
            when "sse41"   then Test::Regression::Kernels.f16_sse41(dst, y, x)
            when "avx2"    then Test::Regression::Kernels.f16_avx2(dst, y, x)
            when "avx512"  then Test::Regression::Kernels.f16_avx512(dst, y, x)
            when "avx512m" then Test::Regression::Kernels.f16_avx512m(dst, y, x)
            else                Test::Regression::Kernels.f16_ref(dst, y, x)
            end
            dst.should eq(want), "#{isa} n=#{n} off=#{off}"
            store[n, Test::Regression::PAD].all? { |v| v == 0xA5A5_u16 }.should be_true, "#{isa} wrote past dst at n=#{n}"
          end
        end
      end
    end

    it "f32: two folds over Int8 and UInt16 sources in an Int32 graph match a plain loop" do
      rng = Random.new(6932)
      Test::Regression::LENGTHS.each do |n|
        [0, 2].each do |off|
          y = Test::Regression.buf(Int32, n, off, rng)
          b = Test::Regression.buf(Int8, n, off, rng)
          c = Test::Regression.buf(UInt16, n, off, rng)
          want = Slice(Int32).new(n) { |i| b[i].to_i32 &* c[i].to_i32 }
          Test::Regression.isas.each do |isa|
            dst = Slice(Int32).new(n)
            case isa
            when "sse2"    then Test::Regression::Kernels.f32_sse2(dst, y, b, c)
            when "sse41"   then Test::Regression::Kernels.f32_sse41(dst, y, b, c)
            when "avx2"    then Test::Regression::Kernels.f32_avx2(dst, y, b, c)
            when "avx512"  then Test::Regression::Kernels.f32_avx512(dst, y, b, c)
            when "avx512m" then Test::Regression::Kernels.f32_avx512m(dst, y, b, c)
            else                Test::Regression::Kernels.f32_ref(dst, y, b, c)
            end
            dst.should eq(want), "#{isa} n=#{n} off=#{off}"
          end
        end
      end
    end

    it "fsum: a folded narrow source feeding sum_widen matches a plain loop" do
      rng = Random.new(6933)
      Test::Regression::LENGTHS.each do |n|
        y = Test::Regression.buf(UInt16, n, 1, rng)
        x = Test::Regression.buf(UInt8, n, 1, rng)
        want = x.sum(0_u64) { |v| v.to_u64 }
        Test::Regression.isas.each do |isa|
          got = case isa
                when "sse2"    then Test::Regression::Kernels.fsum_sse2(y, x)
                when "sse41"   then Test::Regression::Kernels.fsum_sse41(y, x)
                when "avx2"    then Test::Regression::Kernels.fsum_avx2(y, x)
                when "avx512"  then Test::Regression::Kernels.fsum_avx512(y, x)
                when "avx512m" then Test::Regression::Kernels.fsum_avx512m(y, x)
                else                Test::Regression::Kernels.fsum_ref(y, x)
                end
          got.to_u64.should eq(want), "#{isa} n=#{n}"
        end
      end
    end
  end
{% end %}

describe "families length-check Slice(UInt8) sources" do
  it "rejects a short Slice(UInt8) source in packed, store and reduction families" do
    n = 64
    a = Slice(UInt16).new(n) { |i| i.to_u16 }
    short = Slice(UInt8).new(8, 1_u8)
    Test::Regression.backends.each do |backend|
      {% if flag?(:x86_64) %}
        expect_raises(ArgumentError, "source length mismatch") do
          Test::Regression::Families.regress_packed_u8(Bytes.new(8), a, short, backend: backend)
        end
      {% end %}
      expect_raises(ArgumentError, "source length mismatch") do
        Test::Regression::Families.regress_store_u8(Slice(UInt16).new(n), a, short, backend: backend)
      end
      expect_raises(ArgumentError, "source length mismatch") do
        Test::Regression::Families.regress_sum_u8(a, short, backend: backend)
      end
    end
  end

  {% if flag?(:x86_64) %}
    it "rejects a packed destination overlapping a Slice(UInt8) source, and accepts one just past it" do
      n = 64
      a = Slice(UInt16).new(n) { |i| i.to_u16 }
      backing = Bytes.new(n + 8)
      src = backing[0, n]
      expect_raises(ArgumentError, "overlaps") do
        Test::Regression::Families.regress_packed_u8(backing[n - 4, 8], a, src)
      end
      Test::Regression::Families.regress_packed_u8(backing[n, 8], a, src)
    end
  {% end %}

  it "packed, store and reduction families with a Slice(UInt8) source match a plain loop" do
    rng = Random.new(6934)
    [0, 1, 15, 16, 17, 63, 64, 65, 1000, 4097].each do |n|
      a = Slice(UInt16).new(n) { rng.rand(UInt16::MAX).to_u16 }
      b = Slice(UInt8).new(n) { rng.rand(UInt8::MAX).to_u8 }
      {% if flag?(:x86_64) %}
        bits = Bytes.new((n + 7) // 8)
        n.times { |i| bits[i // 8] |= (1_u8 << (i % 8)) if b[i].to_u16 < a[i] }
      {% end %}
      sums = Slice(UInt16).new(n) { |i| a[i] &+ b[i].to_u16 }
      total = sums.sum(0_u64) { |v| v.to_u64 }
      Test::Regression.backends.each do |backend|
        {% if flag?(:x86_64) %}
          packed = Bytes.new((n + 7) // 8)
          Test::Regression::Families.regress_packed_u8(packed, a, b, backend: backend)
          packed.should eq(bits), "#{backend} packed n=#{n}"
        {% end %}
        dst = Slice(UInt16).new(n)
        Test::Regression::Families.regress_store_u8(dst, a, b, backend: backend)
        dst.should eq(sums), "#{backend} store n=#{n}"
        Test::Regression::Families.regress_sum_u8(a, b, backend: backend).to_u64.should eq(total), "#{backend} sum n=#{n}"
      end
    end
  end
end

{% if flag?(:x86_64) %}
  describe "UInt16 store_packed(m1) + first_match(m2)" do
    it "matches scalar for m1 == m2 across lengths 0..131 and match indices 0..65" do
      lo = 100_u16
      hi = 200_u16
      # Sweep every length 0..131 with start, middle, tail, and no-match cases.
      (0..131).each do |n|
        packed_len = (n + 7) // 8
        positions = n == 0 ? [nil] : [nil, 0, n // 2, n - 1].uniq
        positions.each do |pos|
          input = Slice(UInt16).new(n, 50_u16)
          if pos
            input[pos] = 150_u16
            input[n - 1] = 175_u16 if pos + 7 < n
          end
          want_dst = Bytes.new(packed_len)
          want_idx = Test::Regression::Kernels.u16_packed_first_same_ref(want_dst, input, lo, hi)
          want_idx.should eq(pos)

          Test::Regression.isas.each do |isa|
            dst = Bytes.new(packed_len, 0xA5_u8)
            got_idx = case isa
                      when "sse2"    then Test::Regression::Kernels.u16_packed_first_same_sse2(dst, input, lo, hi)
                      when "sse41"   then Test::Regression::Kernels.u16_packed_first_same_sse41(dst, input, lo, hi)
                      when "avx2"    then Test::Regression::Kernels.u16_packed_first_same_avx2(dst, input, lo, hi)
                      when "avx512"  then Test::Regression::Kernels.u16_packed_first_same_avx512(dst, input, lo, hi)
                      when "avx512m" then Test::Regression::Kernels.u16_packed_first_same_avx512m(dst, input, lo, hi)
                      else                Test::Regression::Kernels.u16_packed_first_same_ref(dst, input, lo, hi)
                      end
            got_idx.should eq(want_idx), "same #{isa} n=#{n} pos=#{pos}"
            dst.should eq(want_dst), "same dst #{isa} n=#{n} pos=#{pos}"
          end

          Test::Regression.backends.each do |backend|
            dst = Bytes.new(packed_len, 0xA5_u8)
            got_idx = Test::Regression::Families.regress_u16_packed_first_same(dst, input, lo, hi, backend: backend)
            got_idx.should eq(want_idx), "same family #{backend} n=#{n} pos=#{pos}"
            dst.should eq(want_dst), "same family dst #{backend} n=#{n} pos=#{pos}"
          end
        end
      end

      # Exhaustive sweep of match indices 0..65 on both 66- and 131-element inputs.
      [66, 131].each do |n|
        packed_len = (n + 7) // 8
        (0..65).each do |idx|
          input = Slice(UInt16).new(n, 50_u16)
          input[idx] = 150_u16
          input[n - 1] = 180_u16 if idx + 5 < n
          want_dst = Bytes.new(packed_len)
          want_idx = Test::Regression::Kernels.u16_packed_first_same_ref(want_dst, input, lo, hi)
          want_idx.should eq(idx)

          Test::Regression.isas.each do |isa|
            dst = Bytes.new(packed_len, 0x5A_u8)
            got_idx = case isa
                      when "sse2"    then Test::Regression::Kernels.u16_packed_first_same_sse2(dst, input, lo, hi)
                      when "sse41"   then Test::Regression::Kernels.u16_packed_first_same_sse41(dst, input, lo, hi)
                      when "avx2"    then Test::Regression::Kernels.u16_packed_first_same_avx2(dst, input, lo, hi)
                      when "avx512"  then Test::Regression::Kernels.u16_packed_first_same_avx512(dst, input, lo, hi)
                      when "avx512m" then Test::Regression::Kernels.u16_packed_first_same_avx512m(dst, input, lo, hi)
                      else                Test::Regression::Kernels.u16_packed_first_same_ref(dst, input, lo, hi)
                      end
            got_idx.should eq(want_idx), "same #{isa} n=#{n} idx=#{idx}"
            dst.should eq(want_dst), "same dst #{isa} n=#{n} idx=#{idx}"
          end

          Test::Regression.backends.each do |backend|
            dst = Bytes.new(packed_len, 0x5A_u8)
            got_idx = Test::Regression::Families.regress_u16_packed_first_same(dst, input, lo, hi, backend: backend)
            got_idx.should eq(want_idx), "same family #{backend} n=#{n} idx=#{idx}"
            dst.should eq(want_dst), "same family dst #{backend} n=#{n} idx=#{idx}"
          end
        end
      end
    end

    it "matches scalar for m1 != m2 across lengths 0..131 and match indices 0..65" do
      lo1 = 100_u16
      hi1 = 200_u16
      lo2 = 500_u16
      hi2 = 600_u16
      # Sweep every length 0..131 with m1 populated independently of m2.
      (0..131).each do |n|
        packed_len = (n + 7) // 8
        positions = n == 0 ? [nil] : [nil, 0, n // 2, n - 1].uniq
        positions.each do |pos|
          input = Slice(UInt16).new(n) { |i| i % 3 == 0 ? 150_u16 : 50_u16 }
          if pos
            input[pos] = 550_u16
            input[n - 1] = 575_u16 if pos + 7 < n
          end
          want_dst = Bytes.new(packed_len)
          want_idx = Test::Regression::Kernels.u16_packed_first_diff_ref(want_dst, input, lo1, hi1, lo2, hi2)
          want_idx.should eq(pos)

          Test::Regression.isas.each do |isa|
            dst = Bytes.new(packed_len, 0xA5_u8)
            got_idx = case isa
                      when "sse2"    then Test::Regression::Kernels.u16_packed_first_diff_sse2(dst, input, lo1, hi1, lo2, hi2)
                      when "sse41"   then Test::Regression::Kernels.u16_packed_first_diff_sse41(dst, input, lo1, hi1, lo2, hi2)
                      when "avx2"    then Test::Regression::Kernels.u16_packed_first_diff_avx2(dst, input, lo1, hi1, lo2, hi2)
                      when "avx512"  then Test::Regression::Kernels.u16_packed_first_diff_avx512(dst, input, lo1, hi1, lo2, hi2)
                      when "avx512m" then Test::Regression::Kernels.u16_packed_first_diff_avx512m(dst, input, lo1, hi1, lo2, hi2)
                      else                Test::Regression::Kernels.u16_packed_first_diff_ref(dst, input, lo1, hi1, lo2, hi2)
                      end
            got_idx.should eq(want_idx), "diff #{isa} n=#{n} pos=#{pos}"
            dst.should eq(want_dst), "diff dst #{isa} n=#{n} pos=#{pos}"
          end

          Test::Regression.backends.each do |backend|
            dst = Bytes.new(packed_len, 0xA5_u8)
            got_idx = Test::Regression::Families.regress_u16_packed_first_diff(dst, input, lo1, hi1, lo2, hi2, backend: backend)
            got_idx.should eq(want_idx), "diff family #{backend} n=#{n} pos=#{pos}"
            dst.should eq(want_dst), "diff family dst #{backend} n=#{n} pos=#{pos}"
          end
        end
      end

      # Exhaustive sweep of match indices 0..65 on both 66- and 131-element inputs.
      [66, 131].each do |n|
        packed_len = (n + 7) // 8
        (0..65).each do |idx|
          input = Slice(UInt16).new(n) { |i| i % 2 == 0 ? 150_u16 : 50_u16 }
          input[idx] = 550_u16
          input[n - 1] = 580_u16 if idx + 5 < n
          want_dst = Bytes.new(packed_len)
          want_idx = Test::Regression::Kernels.u16_packed_first_diff_ref(want_dst, input, lo1, hi1, lo2, hi2)
          want_idx.should eq(idx)

          Test::Regression.isas.each do |isa|
            dst = Bytes.new(packed_len, 0x5A_u8)
            got_idx = case isa
                      when "sse2"    then Test::Regression::Kernels.u16_packed_first_diff_sse2(dst, input, lo1, hi1, lo2, hi2)
                      when "sse41"   then Test::Regression::Kernels.u16_packed_first_diff_sse41(dst, input, lo1, hi1, lo2, hi2)
                      when "avx2"    then Test::Regression::Kernels.u16_packed_first_diff_avx2(dst, input, lo1, hi1, lo2, hi2)
                      when "avx512"  then Test::Regression::Kernels.u16_packed_first_diff_avx512(dst, input, lo1, hi1, lo2, hi2)
                      when "avx512m" then Test::Regression::Kernels.u16_packed_first_diff_avx512m(dst, input, lo1, hi1, lo2, hi2)
                      else                Test::Regression::Kernels.u16_packed_first_diff_ref(dst, input, lo1, hi1, lo2, hi2)
                      end
            got_idx.should eq(want_idx), "diff #{isa} n=#{n} idx=#{idx}"
            dst.should eq(want_dst), "diff dst #{isa} n=#{n} idx=#{idx}"
          end

          Test::Regression.backends.each do |backend|
            dst = Bytes.new(packed_len, 0x5A_u8)
            got_idx = Test::Regression::Families.regress_u16_packed_first_diff(dst, input, lo1, hi1, lo2, hi2, backend: backend)
            got_idx.should eq(want_idx), "diff family #{backend} n=#{n} idx=#{idx}"
            dst.should eq(want_dst), "diff family dst #{backend} n=#{n} idx=#{idx}"
          end
        end
      end
    end
  end
{% end %}
