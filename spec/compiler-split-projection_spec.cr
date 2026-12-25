require "./spec-helper"
require "../src/SIMD/compiler"

# A scalar projection that stores two or more planes, reads only
# interleaved sources, and whose stores (and final reduction) read lanes no
# other pass reads, runs one pass per destination (and one for the
# reduction) over blocks of 4096 / element_bytes elements, for byte tuples
# and 32-bit tuples of 3 or 4. Every other projection keeps one loop. Each
# kernel below is the scalar projection (scalar_only), checked against a
# plain Crystal loop over plane lengths that start, end and cross block
# edges, and must not write past any destination. The families check the
# Scalar backend, the SSE2 backend and Auto the same way.
module Test::Split::Kernels
  macro k(name, params, element_type, &block)
    SIMD::Kernel::Compiler.compile {{name}}, :sse2, scalar_only: true, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
  end

  {% if flag?(:x86_64) %}
    # Split, four passes: RGBA bytes.
    k :rgba, {dst: Bytes, dst_g: Bytes, dst_b: Bytes, dst_a: Bytes, input: Bytes}, UInt8 do
      r = load_lane(:input, 0, 4)
      g = load_lane(:input, 1, 4)
      b = load_lane(:input, 2, 4)
      a = load_lane(:input, 3, 4)
      store(:dst, r)
      store(:dst_g, g)
      store(:dst_b, b)
      store(:dst_a, a)
    end
    # Split, three passes: RGB bytes, the blue plane inverted.
    k :rgb, {dst: Bytes, dst_g: Bytes, dst_b: Bytes, input: Bytes}, UInt8 do
      r = load_lane(:input, 0, 3)
      g = load_lane(:input, 1, 3)
      b = load_lane(:input, 2, 3)
      h = bit_not(b)
      store(:dst, r)
      store(:dst_g, g)
      store(:dst_b, h)
    end
    # Split, three passes: signed byte quads, two planes and a match count of
    # the other two lanes (the count is its own pass).
    k :cnt, {dst: Slice(Int8), dst_x: Slice(Int8), input: Slice(Int8)}, Int8 do
      a = load_lane(:input, 0, 4)
      b = load_lane(:input, 1, 4)
      c = load_lane(:input, 2, 4)
      d = load_lane(:input, 3, 4)
      m = cmp_gt_signed(c, d)
      store(:dst, a)
      store(:dst_x, b)
      count_match(m)
    end
    # Split, three passes, block 1024: UInt32 triples, one plane shifted and
    # truncated to bytes.
    k :tri32, {dst: Slice(UInt32), dst_g: Slice(UInt32), dst_b: Bytes, input: Slice(UInt32)}, UInt32 do
      r = load_lane(:input, 0, 3)
      g = load_lane(:input, 1, 3)
      b = load_lane(:input, 2, 3)
      h = shr_const(b, 3)
      store(:dst, r)
      store(:dst_g, g)
      store_trunc(:dst_b, h)
    end
    # Split, three passes: Int32 quads, two planes and the sum of the other
    # two lanes' products.
    k :quad32, {dst: Slice(Int32), dst_b: Slice(Int32), input: Slice(Int32)}, Int32 do
      a = load_lane(:input, 0, 4)
      b = load_lane(:input, 1, 4)
      c = load_lane(:input, 2, 4)
      d = load_lane(:input, 3, 4)
      e = mul_wrap(c, d)
      store(:dst, a)
      store(:dst_b, b)
      sum_wrap(e)
    end
    # One loop: Int16 I/Q pairs and their difference (16-bit, shared lanes).
    k :iq, {dst: Slice(Int16), dst_q: Slice(Int16), dst_d: Slice(Int16), input: Slice(Int16)}, Int16 do
      i = load_lane(:input, 0, 2)
      q = load_lane(:input, 1, 2)
      d = sub_wrap(i, q)
      store(:dst, i)
      store(:dst_q, q)
      store(:dst_d, d)
    end
    # One loop: a byte plane computed from both lanes of a pair.
    k :diff8, {dst: Bytes, dst_b: Bytes, dst_d: Bytes, input: Bytes}, UInt8 do
      a = load_lane(:input, 0, 2)
      b = load_lane(:input, 1, 2)
      d = sub_wrap(a, b)
      store(:dst, a)
      store(:dst_b, b)
      store(:dst_d, d)
    end
    # One loop: a plain source beside a lane source; :dst may alias :input in
    # place, and :dst_b must still read the old :input.
    k :inplace, {dst: Bytes, dst_b: Bytes, input: Bytes, src_b: Bytes}, UInt8 do
      x = load(:input)
      r = load_lane(:src_b, 0, 2)
      g = load_lane(:src_b, 1, 2)
      s = add_wrap(x, r)
      t = add_wrap(x, g)
      store(:dst, s)
      store(:dst_b, t)
    end
  {% end %}
end

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :split_rgba, params: {dst: Bytes, dst_g: Bytes, dst_b: Bytes, dst_a: Bytes, input: Bytes}, element_type: UInt8 do
    r = load_lane(:input, 0, 4)
    g = load_lane(:input, 1, 4)
    b = load_lane(:input, 2, 4)
    a = load_lane(:input, 3, 4)
    store(:dst, r)
    store(:dst_g, g)
    store(:dst_b, b)
    store(:dst_a, a)
  end
  SIMD::Kernel::Compiler.compile_family :split_quad32, params: {dst: Slice(Int32), dst_b: Slice(Int32), input: Slice(Int32)}, element_type: Int32 do
    a = load_lane(:input, 0, 4)
    b = load_lane(:input, 1, 4)
    c = load_lane(:input, 2, 4)
    d = load_lane(:input, 3, 4)
    e = mul_wrap(c, d)
    store(:dst, a)
    store(:dst_b, b)
    sum_wrap(e)
  end
end

module Test::Split
  SIZES = [0, 1, 7, 63, 1000, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097, 8192, 9001, 12289]
  PAD   = 32

  # A destination with PAD sentinel elements past its end.
  def self.dest(t : T.class, n : Int32) : Slice(T) forall T
    Slice(T).new(n + PAD) { T.new!(0x5a) }
  end

  def self.tail_intact?(s : Slice(T), n : Int32) : Bool forall T
    (n...(n + PAD)).all? { |i| s[i] == T.new!(0x5a) }
  end

  def self.backends : Array(SIMD::Backend)
    list = [SIMD::Backend::Scalar, SIMD::Backend::Auto]
    list << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
    list
  end
end

{% if flag?(:x86_64) %}
  describe "per-destination scalar projection" do
    it "splits RGBA bytes into four planes across block edges" do
      rng = Random.new(67)
      Test::Split::SIZES.each do |n|
        input = Bytes.new(4 * n) { rng.rand(256).to_u8 }
        d = Array.new(4) { Test::Split.dest(UInt8, n) }
        Test::Split::Kernels.rgba(d[0][0, n], d[1][0, n], d[2][0, n], d[3][0, n], input)
        4.times do |l|
          n.times { |i| d[l][i].should eq(input[i * 4 + l]) }
          Test::Split.tail_intact?(d[l], n).should be_true
        end
      end
    end

    it "splits RGB bytes with a computed plane" do
      rng = Random.new(670)
      Test::Split::SIZES.each do |n|
        input = Bytes.new(3 * n) { rng.rand(256).to_u8 }
        d = Array.new(3) { Test::Split.dest(UInt8, n) }
        Test::Split::Kernels.rgb(d[0][0, n], d[1][0, n], d[2][0, n], input)
        n.times do |i|
          d[0][i].should eq(input[3 * i])
          d[1][i].should eq(input[3 * i + 1])
          d[2][i].should eq(~input[3 * i + 2])
        end
        3.times { |l| Test::Split.tail_intact?(d[l], n).should be_true }
      end
    end

    it "returns a match count from its own pass (signed bytes)" do
      rng = Random.new(671)
      Test::Split::SIZES.each do |n|
        input = Slice(Int8).new(4 * n) { rng.rand(256).to_u8!.to_i8! }
        a = Test::Split.dest(Int8, n)
        b = Test::Split.dest(Int8, n)
        count = Test::Split::Kernels.cnt(a[0, n], b[0, n], input)
        want = 0
        n.times do |i|
          a[i].should eq(input[4 * i])
          b[i].should eq(input[4 * i + 1])
          want += 1 if input[4 * i + 2] > input[4 * i + 3]
        end
        count.should eq(want)
        Test::Split.tail_intact?(a, n).should be_true
        Test::Split.tail_intact?(b, n).should be_true
      end
    end

    it "splits 32-bit triples and quads, with a sum pass, in blocks of 1024" do
      rng = Random.new(672)
      Test::Split::SIZES.each do |n|
        t3 = Slice(UInt32).new(3 * n) { rng.rand(UInt32::MIN..UInt32::MAX) }
        d = Array.new(2) { Test::Split.dest(UInt32, n) }
        lo = Test::Split.dest(UInt8, n)
        Test::Split::Kernels.tri32(d[0][0, n], d[1][0, n], lo[0, n], t3)
        n.times do |i|
          d[0][i].should eq(t3[3 * i])
          d[1][i].should eq(t3[3 * i + 1])
          lo[i].should eq((t3[3 * i + 2] >> 3).to_u8!)
        end
        2.times { |l| Test::Split.tail_intact?(d[l], n).should be_true }
        Test::Split.tail_intact?(lo, n).should be_true

        q4 = Slice(Int32).new(4 * n) { rng.rand(Int32::MIN..Int32::MAX) }
        a = Test::Split.dest(Int32, n)
        b = Test::Split.dest(Int32, n)
        sum = Test::Split::Kernels.quad32(a[0, n], b[0, n], q4)
        want = 0_i32
        n.times do |i|
          a[i].should eq(q4[4 * i])
          b[i].should eq(q4[4 * i + 1])
          want = want &+ (q4[4 * i + 2] &* q4[4 * i + 3])
        end
        sum.should eq(want)
        Test::Split.tail_intact?(a, n).should be_true
        Test::Split.tail_intact?(b, n).should be_true
      end
    end
  end

  describe "projections that keep one loop" do
    it "computes planes from shared lanes (Int16 and bytes)" do
      rng = Random.new(673)
      Test::Split::SIZES.each do |n|
        i2 = Slice(Int16).new(2 * n) { rng.rand(65536).to_u16!.to_i16! }
        q = Array.new(3) { Test::Split.dest(Int16, n) }
        Test::Split::Kernels.iq(q[0][0, n], q[1][0, n], q[2][0, n], i2)
        n.times do |i|
          q[0][i].should eq(i2[2 * i])
          q[1][i].should eq(i2[2 * i + 1])
          q[2][i].should eq(i2[2 * i] &- i2[2 * i + 1])
        end
        3.times { |l| Test::Split.tail_intact?(q[l], n).should be_true }

        b2 = Bytes.new(2 * n) { rng.rand(256).to_u8 }
        d = Array.new(3) { Test::Split.dest(UInt8, n) }
        Test::Split::Kernels.diff8(d[0][0, n], d[1][0, n], d[2][0, n], b2)
        n.times do |i|
          d[0][i].should eq(b2[2 * i])
          d[1][i].should eq(b2[2 * i + 1])
          d[2][i].should eq(b2[2 * i] &- b2[2 * i + 1])
        end
        3.times { |l| Test::Split.tail_intact?(d[l], n).should be_true }
      end
    end

    it "writes over a plain source in place while another plane still reads it" do
      rng = Random.new(674)
      Test::Split::SIZES.each do |n|
        x = Bytes.new(n) { rng.rand(256).to_u8 }
        old = x.dup
        src = Bytes.new(2 * n) { rng.rand(256).to_u8 }
        other = Test::Split.dest(UInt8, n)
        Test::Split::Kernels.inplace(x, other[0, n], x, src)
        n.times do |i|
          x[i].should eq(old[i] &+ src[2 * i])
          other[i].should eq(old[i] &+ src[2 * i + 1])
        end
        Test::Split.tail_intact?(other, n).should be_true
      end
    end
  end
{% end %}

describe "split scalar projection families" do
  it "Scalar, SSE2 and Auto split RGBA bytes and Int32 quads exactly" do
    gen = SIMD::X86::Family::Generated
    rng = Random.new(675)
    Test::Split::SIZES.each do |n|
      b4 = Bytes.new(4 * n) { rng.rand(256).to_u8 }
      q4 = Slice(Int32).new(4 * n) { rng.rand(Int32::MIN..Int32::MAX) }
      want = 0_i32
      n.times { |i| want = want &+ (q4[4 * i + 2] &* q4[4 * i + 3]) }
      Test::Split.backends.each do |be|
        d = Array.new(4) { Test::Split.dest(UInt8, n) }
        gen.split_rgba(d[0][0, n], d[1][0, n], d[2][0, n], d[3][0, n], b4, backend: be)
        4.times do |l|
          n.times { |i| d[l][i].should eq(b4[i * 4 + l]) }
          Test::Split.tail_intact?(d[l], n).should be_true
        end
        a = Test::Split.dest(Int32, n)
        b = Test::Split.dest(Int32, n)
        gen.split_quad32(a[0, n], b[0, n], q4, backend: be).should eq(want)
        n.times do |i|
          a[i].should eq(q4[4 * i])
          b[i].should eq(q4[4 * i + 1])
        end
        Test::Split.tail_intact?(a, n).should be_true
        Test::Split.tail_intact?(b, n).should be_true
      end
    end
  end
end
