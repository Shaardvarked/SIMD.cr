require "./spec-helper"
require "../src/SIMD/compiler"

# Auto routes short integer inputs differently on AVX-512 hosts (match
# terminals to the masked AVX-512 kernel from 6 elements, byte reductions to
# SSE2 from 16 to 127 elements, byte dots up to 63 unless AVX512-VNNI runs
# them, u8 x i8 dots to AVX512-VNNI from 16; wider reductions run Scalar
# below one 16-byte vector, SSE2 below two and AVX-512 from there). Each
# family's Auto result must equal its Scalar backend at every length 0-300
# and around the route boundaries, at offsets 0-3 into buffers whose
# elements past the end match the search and are extreme values, so a read
# past the end changes the result. The release gate also runs this file
# with each SIMD_DISABLE_FEATURES mask, so every route's fallback is covered.
module Test::Routing::Families
  SIMD::Kernel::Compiler.compile_family :count_u8, params: {input: Bytes, lo: UInt8, hi: UInt8} do
    x = load(:input)
    m = between(x, :lo, :hi)
    count_match(m)
  end
  SIMD::Kernel::Compiler.compile_family :first_u8, params: {input: Bytes, lo: UInt8, hi: UInt8} do
    x = load(:input)
    m = between(x, :lo, :hi)
    first_match(m)
  end
  SIMD::Kernel::Compiler.compile_family :any_u8, params: {input: Bytes, lo: UInt8, hi: UInt8} do
    x = load(:input)
    m = between(x, :lo, :hi)
    any_match(m)
  end
  SIMD::Kernel::Compiler.compile_family :all_u8, params: {input: Bytes, lo: UInt8, hi: UInt8} do
    x = load(:input)
    m = between(x, :lo, :hi)
    all_match(m)
  end
  SIMD::Kernel::Compiler.compile_family :count_u16, params: {input: Slice(UInt16), lo: UInt16, hi: UInt16}, element_type: UInt16 do
    x = load(:input)
    m = between(x, :lo, :hi)
    count_match(m)
  end
  SIMD::Kernel::Compiler.compile_family :first_i32, params: {input: Slice(Int32), lo: Int32, hi: Int32}, element_type: Int32 do
    x = load(:input)
    m = between(x, :lo, :hi)
    first_match(m)
  end
  SIMD::Kernel::Compiler.compile_family :sum_u8, params: {input: Bytes} do
    x = load(:input)
    sum_widen(x)
  end
  SIMD::Kernel::Compiler.compile_family :sum_i8, params: {input: Slice(Int8)}, element_type: Int8 do
    x = load(:input)
    sum_widen(x)
  end
  SIMD::Kernel::Compiler.compile_family :min_u8, params: {input: Bytes} do
    x = load(:input)
    min_reduce(x)
  end
  SIMD::Kernel::Compiler.compile_family :max_i8, params: {input: Slice(Int8)}, element_type: Int8 do
    x = load(:input)
    max_reduce(x)
  end
  SIMD::Kernel::Compiler.compile_family :dot_u8, params: {input: Bytes, src_b: Bytes}, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    dot_widen(x, y)
  end
  SIMD::Kernel::Compiler.compile_family :dot_u8_plain, params: {input: Bytes, src_b: Bytes}, vnni: false do
    x = load(:input)
    y = load(:src_b)
    dot_widen(x, y)
  end
  SIMD::Kernel::Compiler.compile_family :dot_mixed, params: {input: Bytes, src_w: Slice(Int8)}, private_kernels: false do
    x = load(:input)
    y = load(:src_w)
    dot_widen(x, y)
  end
  SIMD::Kernel::Compiler.compile_family :sum_u16, params: {input: Slice(UInt16)}, element_type: UInt16 do
    x = load(:input)
    sum_widen(x)
  end
  SIMD::Kernel::Compiler.compile_family :max_u16, params: {input: Slice(UInt16)}, element_type: UInt16 do
    x = load(:input)
    max_reduce(x)
  end
  SIMD::Kernel::Compiler.compile_family :dot_i16, params: {input: Slice(Int16), src_b: Slice(Int16)}, element_type: Int16 do
    x = load(:input)
    y = load(:src_b)
    dot_widen(x, y)
  end
  SIMD::Kernel::Compiler.compile_family :sum_i32, params: {input: Slice(Int32)}, element_type: Int32 do
    x = load(:input)
    sum_wrap(x)
  end
  SIMD::Kernel::Compiler.compile_family :min_i32, params: {input: Slice(Int32)}, element_type: Int32 do
    x = load(:input)
    min_reduce(x)
  end
end

private ROUTING_LENGTHS = (0..300).to_a + [383, 384, 385, 511, 512, 513, 1023, 4097]

private def routing_bytes(n, off, seed, past : UInt8)
  rng = Random.new(seed)
  buf = Bytes.new(n + off + 64, past)
  n.times { |i| buf[off + i] = rng.rand(256).to_u8 }
  buf[off, n]
end

private def routing_slice(type : T.class, n, off, seed, past : T) forall T
  rng = Random.new(seed)
  buf = Slice(T).new(n + off + 32, past)
  n.times { |i| buf[off + i] = T.new!(rng.rand(UInt32::MAX).to_u32! &- (1_u32 << 31)) }
  buf[off, n]
end

private macro routing_check(call, *args)
  ({{call}}({{args.splat}})).should eq({{call}}({{args.splat}}, backend: SIMD::Backend::Scalar))
end

describe "Auto routing" do
  it "matches the Scalar backend for searches at every length" do
    ROUTING_LENGTHS.each do |n|
      4.times do |off|
        # The window 200-203 matches about 1 element in 64, the bytes past
        # the end always; a full-range window matches everything.
        b = routing_bytes(n, off, n * 4 + off, 201_u8)
        routing_check Test::Routing::Families.count_u8, b, 200_u8, 203_u8
        routing_check Test::Routing::Families.first_u8, b, 200_u8, 203_u8
        routing_check Test::Routing::Families.any_u8, b, 200_u8, 203_u8
        routing_check Test::Routing::Families.all_u8, b, 0_u8, 255_u8
        routing_check Test::Routing::Families.all_u8, b, 1_u8, 255_u8
        w = routing_slice(UInt16, n, off, n * 4 + off + 1, 40000_u16)
        routing_check Test::Routing::Families.count_u16, w, 39000_u16, 41000_u16
        d = routing_slice(Int32, n, off, n * 4 + off + 2, 7)
        routing_check Test::Routing::Families.first_i32, d, 0, 50_000_000
      end
    end
  end

  it "matches the Scalar backend for reductions and dots at every length" do
    ROUTING_LENGTHS.each do |n|
      4.times do |off|
        b = routing_bytes(n, off, n * 8 + off, 0_u8)
        c = routing_bytes(n, off, n * 8 + off + 3, 255_u8)
        s = Slice(Int8).new(c.to_unsafe.as(Int8*), n)
        routing_check Test::Routing::Families.sum_u8, c
        routing_check Test::Routing::Families.sum_i8, s
        routing_check Test::Routing::Families.min_u8, c
        routing_check Test::Routing::Families.max_i8, s
        routing_check Test::Routing::Families.dot_u8, b, c
        routing_check Test::Routing::Families.dot_u8_plain, c, c
        routing_check Test::Routing::Families.dot_mixed, c, s
        w = routing_slice(UInt16, n, off, n * 8 + off + 5, 0_u16)
        x = routing_slice(UInt16, n, off, n * 8 + off + 6, 65535_u16)
        routing_check Test::Routing::Families.sum_u16, x
        routing_check Test::Routing::Families.max_u16, w
        h = routing_slice(Int16, n, off, n * 8 + off + 7, Int16::MIN)
        routing_check Test::Routing::Families.dot_i16, h, h
        i = routing_slice(Int32, n, off, n * 8 + off + 9, Int32::MIN)
        routing_check Test::Routing::Families.sum_i32, i
        routing_check Test::Routing::Families.min_i32, i
      end
    end
  end
end
