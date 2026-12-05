module R44R72GuardKernels
  # R44 / R47: Float32 ops + comparison/choose, Float32 sum, Float64 dot.
  SIMD::KernelCompiler.compile_family :r47_f32_ops,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    a = abs_float(x)
    s = sqrt_float(a)
    q = div_float(s, y)
    m = min_float(y, x)
    n = neg_float(m)
    hi = max_float(n, q)
    lt = cmp_lt_float(x, y)
    r = choose(lt, hi, q)
    store(:dst, r)
  end

  SIMD::KernelCompiler.compile_family :r44_f32_sum,
    params: {input: Slice(Float32), src_b: Slice(Float32)}, element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    d = add_float(x, y)
    sum_float(d)
  end

  SIMD::KernelCompiler.compile_family :r44_f64_dot,
    params: {input: Slice(Float64), src_b: Slice(Float64)}, element_type: Float64 do
    x = load(:input)
    y = load(:src_b)
    d = sub_float(x, y)
    dot_float(d, d)
  end

  # R48: Converting loads (Bytes/Int16/UInt16/Int32 -> Float32) & store_sat / store_round.
  SIMD::KernelCompiler.compile_family :r48_pixel_sat,
    params: {dst: Bytes, input: Bytes, gain: Float32, bias: Float32}, element_type: Float32 do
    x = load(:input)
    y = mul_float(x, :gain)
    z = add_float(y, :bias)
    store_sat(:dst, z)
  end

  SIMD::KernelCompiler.compile_family :r48_conv_i16_sat,
    params: {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(UInt16)}, element_type: Float32 do
    a = load(:input)
    b = load(:src_b)
    s = sub_float(a, b)
    store_sat(:dst, s)
  end

  # R49 / R50 / R51 / R56: Direct AVX-512 masked_tail: 1 kernels (int & float).
  SIMD::KernelCompiler.compile :r51_i32_masked_avx512, :avx512, masked_tail: 1,
    params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32), lo: Int32, hi: Int32}, element_type: Int32 do
    x = load(:input)
    y = load(:src_b)
    s = add_wrap(x, y)
    m = between(x, :lo, :hi)
    r = choose(m, s, y)
    store(:dst, r)
    count_match(m)
  end

  SIMD::KernelCompiler.compile :r51_i32_masked_ref, :sse2, scalar_only: true,
    params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32), lo: Int32, hi: Int32}, element_type: Int32 do
    x = load(:input)
    y = load(:src_b)
    s = add_wrap(x, y)
    m = between(x, :lo, :hi)
    r = choose(m, s, y)
    store(:dst, r)
    count_match(m)
  end

  SIMD::KernelCompiler.compile :r56_f32_masked_avx512, :avx512, masked_tail: 1,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    p = mul_float(x, y)
    r = add_float(p, x)
    store(:dst, r)
  end

  SIMD::KernelCompiler.compile :r56_f32_masked_ref, :sse2, scalar_only: true,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    p = mul_float(x, y)
    r = add_float(p, x)
    store(:dst, r)
  end

  # R57: FMA (Float32 store + Float64 reduction).
  SIMD::KernelCompiler.compile_family :r57_fma_f32,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), a: Float32}, element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    r = mul_add_float(:a, x, y)
    store(:dst, r)
  end

  SIMD::KernelCompiler.compile_family :r57_fma_f64_sum,
    params: {input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)}, element_type: Float64 do
    x = load(:input)
    y = load(:src_b)
    z = load(:src_c)
    r = mul_add_float(x, y, z)
    sum_float(r)
  end

  # R58: Int8 & u8 x i8 VNNI dot + Int8 saturating store.
  SIMD::KernelCompiler.compile_family :r58_i8_dot,
    params: {input: Slice(Int8), src_b: Slice(Int8)}, element_type: Int8 do
    x = load(:input)
    y = load(:src_b)
    dot_widen(x, y)
  end

  SIMD::KernelCompiler.compile_family :r58_u8_i8_dot,
    params: {input: Bytes, src_w: Slice(Int8)}, element_type: UInt8 do
    x = load(:input)
    w = load(:src_w)
    dot_widen(x, w)
  end

  SIMD::KernelCompiler.compile_family :r58_i8_sat,
    params: {dst: Slice(Int8), input: Slice(Int8), src_b: Slice(Int8)}, element_type: Int8 do
    x = load(:input)
    y = load(:src_b)
    s = add_sat(x, y)
    m = min_value(s, y)
    store(:dst, m)
  end

  # R61: Mixed-width narrow loads & store_sat / store_trunc.
  SIMD::KernelCompiler.compile_family :r61_mix_sat,
    params: {dst: Bytes, input: Bytes, src_b: Slice(Int8)}, element_type: UInt16 do
    a = load(:input)
    b = load(:src_b)
    c = mul_wrap(a, b)
    d = shr_const(c, 4)
    store_sat(:dst, d)
  end

  SIMD::KernelCompiler.compile_family :r61_mix_trunc,
    params: {dst: Slice(Int16), input: Slice(Int16), src_b: Bytes, src_c: Slice(Int8)}, element_type: Int32 do
    a = load(:input)
    b = load(:src_b)
    c = load(:src_c)
    s = add_wrap(a, b)
    d = sub_wrap(s, c)
    store_trunc(:dst, d)
  end

  # R62: popcount, lookup64, float rounding.
  SIMD::KernelCompiler.compile_family :r62_popcount_u16,
    params: {dst: Slice(UInt16), input: Slice(UInt16)}, element_type: UInt16 do
    x = load(:input)
    y = popcount(x)
    store(:dst, y)
  end

  SIMD::KernelCompiler.compile_family :r62_lookup64,
    params: {dst: Bytes, input: Bytes}, element_type: UInt8 do
    x = load(:input)
    y = lookup64(x, [
      11, 48, 85, 122, 159, 196, 233, 14, 51, 88, 125, 162, 199, 236, 17, 54,
      91, 128, 165, 202, 239, 20, 57, 94, 131, 168, 205, 242, 23, 60, 97, 134,
      171, 208, 245, 26, 63, 100, 137, 174, 211, 248, 29, 66, 103, 140, 177, 214,
      251, 32, 69, 106, 143, 180, 217, 254, 35, 72, 109, 146, 183, 220, 1, 38,
    ])
    store(:dst, y)
  end

  SIMD::KernelCompiler.compile_family :r62_fround_f32,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    a = floor_float(x)
    b = ceil_float(x)
    c = round_float(y)
    d = trunc_float(y)
    ba = sub_float(b, a)
    cd = sub_float(c, d)
    s = add_float(ba, cd)
    store(:dst, s)
  end

  # R65: Multi-output stores (3 outputs with store + store_trunc + store_sat).
  SIMD::KernelCompiler.compile_family :r65_multi_out,
    params: {dst: Slice(UInt16), dst_lo: Bytes, dst_sat: Bytes, input: Bytes, src_b: Bytes}, element_type: UInt16 do
    a = load(:input)
    b = load(:src_b)
    c = mul_wrap(a, b)
    d = shr_const(c, 4)
    store(:dst, c)
    store_trunc(:dst_lo, c)
    store_sat(:dst_sat, d)
  end

  # R66: load_lane (2, 3, 4 planes).
  SIMD::KernelCompiler.compile_family :r66_load2,
    params: {dst: Slice(Int16), dst_q: Slice(Int16), input: Slice(Int16)}, element_type: Int16 do
    i = load_lane(:input, 0, 2)
    q = load_lane(:input, 1, 2)
    store(:dst, i)
    store(:dst_q, q)
  end

  SIMD::KernelCompiler.compile_family :r66_load3,
    params: {dst: Bytes, dst_g: Bytes, dst_b: Bytes, input: Bytes}, element_type: UInt8 do
    r = load_lane(:input, 0, 3)
    g = load_lane(:input, 1, 3)
    b = load_lane(:input, 2, 3)
    store(:dst, r)
    store(:dst_g, g)
    store(:dst_b, b)
  end

  SIMD::KernelCompiler.compile_family :r66_load4,
    params: {dst: Bytes, dst_g: Bytes, dst_b: Bytes, dst_a: Bytes, input: Bytes}, element_type: UInt8 do
    r = load_lane(:input, 0, 4)
    g = load_lane(:input, 1, 4)
    b = load_lane(:input, 2, 4)
    a = load_lane(:input, 3, 4)
    store(:dst, r)
    store(:dst_g, g)
    store(:dst_b, b)
    store(:dst_a, a)
  end

  # R68: store_lanes (2, 3, 4 planes).
  SIMD::KernelCompiler.compile_family :r68_store2,
    params: {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16)}, element_type: Int16 do
    a = load(:input)
    b = load(:src_b)
    store_lanes(:dst, a, b)
  end

  SIMD::KernelCompiler.compile_family :r68_store3,
    params: {dst: Bytes, input: Bytes, src_g: Bytes, src_b: Bytes}, element_type: UInt8 do
    r = load(:input)
    g = load(:src_g)
    b = load(:src_b)
    store_lanes(:dst, r, g, b)
  end

  SIMD::KernelCompiler.compile_family :r68_store4,
    params: {dst: Bytes, input: Bytes, src_g: Bytes, src_b: Bytes, src_a: Bytes}, element_type: UInt8 do
    r = load(:input)
    g = load(:src_g)
    b = load(:src_b)
    a = load(:src_a)
    store_lanes(:dst, r, g, b, a)
  end

  # R72: rsqrt_float (Float32 store + Float64 sum).
  SIMD::KernelCompiler.compile_family :r72_rsqrt_f32,
    params: {dst: Slice(Float32), input: Slice(Float32)}, element_type: Float32 do
    x = load(:input)
    y = rsqrt_float(x)
    store(:dst, y)
  end

  SIMD::KernelCompiler.compile_family :r72_rsqrt_f64_sum,
    params: {input: Slice(Float64)}, element_type: Float64 do
    x = load(:input)
    a = abs_float(x)
    y = rsqrt_float(a)
    sum_float(y)
  end

  # RT2-16: Float64 store + Float64 narrowing store_round (Float32) & store_trunc (Int32).
  SIMD::KernelCompiler.compile_family :r44_f64_store,
    params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64)}, element_type: Float64 do
    x = load(:input)
    y = load(:src_b)
    p = mul_float(x, y)
    r = add_float(p, x)
    store(:dst, r)
  end

  SIMD::KernelCompiler.compile_family :r48_f64_store_round_f32,
    params: {dst: Slice(Float32), input: Slice(Float64), src_b: Slice(Float64)}, element_type: Float64 do
    x = load(:input)
    y = load(:src_b)
    s = add_float(x, y)
    store_round(:dst, s)
  end

  SIMD::KernelCompiler.compile_family :r48_f64_store_trunc_i32,
    params: {dst: Slice(Int32), input: Slice(Float64), src_b: Slice(Float64)}, element_type: Float64 do
    x = load(:input)
    y = load(:src_b)
    s = add_float(x, y)
    store_trunc(:dst, s)
  end

  # RT2-16: Multi-output with AVX-512 masked_tail: 1.
  SIMD::KernelCompiler.compile :r65_multi_masked_avx512, :avx512, masked_tail: 1,
    params: {dst: Slice(UInt16), dst_hi: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)}, element_type: UInt16 do
    x = load(:input)
    y = load(:src_b)
    s = add_wrap(x, y)
    d = sub_wrap(x, y)
    store(:dst, s)
    store(:dst_hi, d)
  end

  SIMD::KernelCompiler.compile :r65_multi_masked_ref, :sse2, scalar_only: true,
    params: {dst: Slice(UInt16), dst_hi: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)}, element_type: UInt16 do
    x = load(:input)
    y = load(:src_b)
    s = add_wrap(x, y)
    d = sub_wrap(x, y)
    store(:dst, s)
    store(:dst_hi, d)
  end

  # RT2-16: avg_round + between + store_packed (dst byte count = (n + 7) // 8).
  SIMD::KernelCompiler.compile_family :r45_store_packed_avg,
    params: {dst: Bytes, input: Bytes, src_b: Bytes, lo: UInt8, hi: UInt8}, element_type: UInt8 do
    x = load(:input)
    y = load(:src_b)
    a = avg_round(x, y)
    m = between(a, :lo, :hi)
    store_packed(:dst, m)
  end

  # RT2-16: byte_swap on UInt16 + lookup16 on UInt8.
  SIMD::KernelCompiler.compile_family :r46_bswap_u16,
    params: {dst: Slice(UInt16), input: Slice(UInt16)}, element_type: UInt16 do
    x = load(:input)
    y = byte_swap(x)
    store(:dst, y)
  end

  SIMD::KernelCompiler.compile_family :r46_lookup16_u8,
    params: {dst: Bytes, input: Bytes}, element_type: UInt8 do
    x = load(:input)
    y = lookup16(x, [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0])
    store(:dst, y)
  end

  # RT2-16: UInt8 x UInt8 VNNI dot (0x80-biased vpdpbusd path).
  SIMD::KernelCompiler.compile_family :r52_u8_u8_vnni_dot,
    params: {input: Bytes, src_b: Bytes}, element_type: UInt8 do
    x = load(:input)
    y = load(:src_b)
    dot_widen(x, y)
  end

  # RT2-16: R53 high-register (>16 live vectors) AVX-512 UInt8 graph exercising zmm16..zmm31.
  SIMD::KernelCompiler.compile :r53_high_reg_avx512, :avx512, masked_tail: 1,
    params: {dst: Bytes, input: Bytes, src_b: Bytes, src_c: Bytes}, element_type: UInt8 do
    x = load(:input)
    y = load(:src_b)
    z = load(:src_c)
    t0 = add_wrap(x, y)
    t1 = sub_wrap(x, y)
    t2 = bit_xor(x, z)
    t3 = add_wrap(y, z)
    t4 = sub_wrap(y, z)
    t5 = bit_xor(t0, z)
    t6 = add_wrap(t0, t1)
    t7 = sub_wrap(t1, t2)
    t8 = bit_xor(t2, t3)
    t9 = add_wrap(t3, t4)
    t10 = sub_wrap(t4, t5)
    t11 = bit_xor(t5, x)
    t12 = add_wrap(t6, y)
    t13 = sub_wrap(t7, z)
    t14 = bit_xor(t8, t0)
    t15 = add_wrap(t9, t1)
    t16 = sub_wrap(t10, t2)
    t17 = bit_xor(t11, t3)
    s0 = add_wrap(t0, t1)
    s1 = add_wrap(t2, t3)
    s2 = add_wrap(t4, t5)
    s3 = add_wrap(t6, t7)
    s4 = add_wrap(t8, t9)
    s5 = add_wrap(t10, t11)
    s6 = add_wrap(t12, t13)
    s7 = add_wrap(t14, t15)
    s8 = add_wrap(t16, t17)
    u0 = add_wrap(s0, s1)
    u1 = add_wrap(s2, s3)
    u2 = add_wrap(s4, s5)
    u3 = add_wrap(s6, s7)
    v0 = add_wrap(u0, u1)
    v1 = add_wrap(u2, u3)
    v2 = add_wrap(v0, v1)
    res = add_wrap(v2, s8)
    store(:dst, res)
  end

  SIMD::KernelCompiler.compile :r53_high_reg_ref, :sse2, scalar_only: true,
    params: {dst: Bytes, input: Bytes, src_b: Bytes, src_c: Bytes}, element_type: UInt8 do
    x = load(:input)
    y = load(:src_b)
    z = load(:src_c)
    t0 = add_wrap(x, y)
    t1 = sub_wrap(x, y)
    t2 = bit_xor(x, z)
    t3 = add_wrap(y, z)
    t4 = sub_wrap(y, z)
    t5 = bit_xor(t0, z)
    t6 = add_wrap(t0, t1)
    t7 = sub_wrap(t1, t2)
    t8 = bit_xor(t2, t3)
    t9 = add_wrap(t3, t4)
    t10 = sub_wrap(t4, t5)
    t11 = bit_xor(t5, x)
    t12 = add_wrap(t6, y)
    t13 = sub_wrap(t7, z)
    t14 = bit_xor(t8, t0)
    t15 = add_wrap(t9, t1)
    t16 = sub_wrap(t10, t2)
    t17 = bit_xor(t11, t3)
    s0 = add_wrap(t0, t1)
    s1 = add_wrap(t2, t3)
    s2 = add_wrap(t4, t5)
    s3 = add_wrap(t6, t7)
    s4 = add_wrap(t8, t9)
    s5 = add_wrap(t10, t11)
    s6 = add_wrap(t12, t13)
    s7 = add_wrap(t14, t15)
    s8 = add_wrap(t16, t17)
    u0 = add_wrap(s0, s1)
    u1 = add_wrap(s2, s3)
    u2 = add_wrap(s4, s5)
    u3 = add_wrap(s6, s7)
    v0 = add_wrap(u0, u1)
    v1 = add_wrap(u2, u3)
    v2 = add_wrap(v0, v1)
    res = add_wrap(v2, s8)
    store(:dst, res)
  end

  # R75-R76: Int32 runtime scalars + inline literals + bit_and_not + neg_wrap + abs_wrap + clamp
  SIMD::KernelCompiler.compile_family :r75_r76_i32_scalars_abs_andnot,
    params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32), lo: Int32, hi: Int32}, element_type: Int32 do
    x = load(:input)
    y = load(:src_b)
    a = abs_wrap(x)
    b = neg_wrap(add_wrap(y, -7))
    c = bit_and_not(a, bit_xor(b, 0x55))
    d = clamp(c, :lo, :hi)
    store(:dst, d)
  end

  # R77: UInt8 expression sugar + a & ~b + multi-output + count_match
  SIMD::KernelCompiler.compile_family :r77_u8_sugar_multi_out,
    params: {dst: Bytes, dst_b: Bytes, input: Bytes, src_b: Bytes, mask: UInt8}, element_type: UInt8 do
    a = load(:input)
    b = load(:src_b)
    r1 = (a & ~b) &+ (:mask & ~a)
    store(:dst, r1)
    store(:dst_b, choose((a >= '0') & (b <= 200), a &+ b, b &- a))
    count_match((r1 > 64) & (b < 192))
  end

  # R78: Float32/Float64 early-exit reductions (any_match, first_match, all_match)
  SIMD::KernelCompiler.compile_family :r78_f32_any_match,
    params: {input: Slice(Float32), thresh: Float32}, element_type: Float32,
    private_kernels: false do
    x = load(:input)
    any_match(x > :thresh)
  end

  SIMD::KernelCompiler.compile_family :r78_f32_first_match,
    params: {input: Slice(Float32), src_b: Slice(Float32), thresh: Float32}, element_type: Float32,
    private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    first_match((x > :thresh) & (y <= 10.0_f32))
  end

  SIMD::KernelCompiler.compile_family :r78_f64_all_match,
    params: {input: Slice(Float64), lo: Float64}, element_type: Float64,
    private_kernels: false do
    x = load(:input)
    all_match((x == x) & (x >= :lo))
  end

  SIMD::KernelCompiler.compile :r78_f32_first_match_avx512, :avx512, masked_tail: 1,
    params: {input: Slice(Float32), src_b: Slice(Float32), thresh: Float32}, element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    first_match((x > :thresh) & (y <= 10.0_f32))
  end

  SIMD::KernelCompiler.compile :r78_f32_first_match_ref, :sse2, scalar_only: true,
    params: {input: Slice(Float32), src_b: Slice(Float32), thresh: Float32}, element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    first_match((x > :thresh) & (y <= 10.0_f32))
  end

  SIMD::KernelCompiler.compile :r78_f64_all_match_avx512, :avx512, masked_tail: 1,
    params: {input: Slice(Float64), lo: Float64}, element_type: Float64 do
    x = load(:input)
    all_match((x == x) & (x >= :lo))
  end

  SIMD::KernelCompiler.compile :r78_f64_all_match_ref, :sse2, scalar_only: true,
    params: {input: Slice(Float64), lo: Float64}, element_type: Float64 do
    x = load(:input)
    all_match((x == x) & (x >= :lo))
  end

  SIMD::KernelCompiler.compile :r78_f32_any_match_avx512, :avx512, masked_tail: 1,
    params: {input: Slice(Float32), thresh: Float32}, element_type: Float32 do
    x = load(:input)
    any_match(x > :thresh)
  end

  SIMD::KernelCompiler.compile :r78_f32_any_match_ref, :sse2, scalar_only: true,
    params: {input: Slice(Float32), thresh: Float32}, element_type: Float32 do
    x = load(:input)
    any_match(x > :thresh)
  end

  # RT4-03: Float32 mask_xor + choose guard kernels
  SIMD::KernelCompiler.compile_family :r78_f32_mask_xor,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), thresh: Float32}, element_type: Float32,
    private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    m = mask_xor(x > :thresh, y <= 10.0_f32)
    store(:dst, choose(m, x, y))
  end

  SIMD::KernelCompiler.compile :r78_f32_mask_xor_avx512, :avx512, masked_tail: 1,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), thresh: Float32}, element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    m = mask_xor(x > :thresh, y <= 10.0_f32)
    store(:dst, choose(m, x, y))
  end

  SIMD::KernelCompiler.compile :r78_f32_mask_xor_ref, :sse2, scalar_only: true,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), thresh: Float32}, element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    m = mask_xor(x > :thresh, y <= 10.0_f32)
    store(:dst, choose(m, x, y))
  end

  # R78: Float32 clamp + opt-in fuse_fma: true
  SIMD::KernelCompiler.compile_family :r78_f32_clamp_fuse_fma,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)},
    element_type: Float32, fuse_fma: true,
    private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    z = load(:src_c)
    p1 = (x * y) - z
    p2 = z - (x * y)
    r = clamp(p1 - p2, -25.0_f32, 25.0_f32)
    store(:dst, r)
  end

  SIMD::KernelCompiler.compile :r78_f32_clamp_fuse_fma_avx512, :avx512, masked_tail: 1,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)},
    element_type: Float32, fuse_fma: true do
    x = load(:input)
    y = load(:src_b)
    z = load(:src_c)
    p1 = (x * y) - z
    p2 = z - (x * y)
    r = clamp(p1 - p2, -25.0_f32, 25.0_f32)
    store(:dst, r)
  end

  SIMD::KernelCompiler.compile :r78_f32_clamp_fuse_fma_ref, :sse2, scalar_only: true,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)},
    element_type: Float32, fuse_fma: true do
    x = load(:input)
    y = load(:src_b)
    z = load(:src_c)
    p1 = (x * y) - z
    p2 = z - (x * y)
    r = clamp(p1 - p2, -25.0_f32, 25.0_f32)
    store(:dst, r)
  end

  # Wave 2: previously unguarded integer DSL ops (UInt16).
  SIMD::KernelCompiler.compile_family :cov_int_ops_u16,
    params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)}, element_type: UInt16 do
    x = load(:input)
    y = load(:src_b)
    mh = mul_high(x, y)
    ss = sub_sat(x, y)
    ba = bit_and(mh, y)
    bo = bit_or(ss, ba)
    bn = bit_not(bo)
    mx = max_value(bn, x)
    sh = shl_const(mx, 2)
    m1 = cmp_eq(x, y)
    m2 = cmp_ne(sh, y)
    mn = mask_not(m1)
    m = mask_and(mn, m2)
    r = choose(m, sh, mx)
    store(:dst, r)
  end

  # Wave 2: previously unguarded signed integer DSL ops (Int16).
  SIMD::KernelCompiler.compile_family :cov_int_signed_i16,
    params: {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16)}, element_type: Int16 do
    x = load(:input)
    y = load(:src_b)
    s = sar_const(x, 3)
    m_le = cmp_le_signed(s, y)
    m_ge = cmp_ge_signed(x, y)
    m_lt = cmp_lt_signed(x, s)
    m_gt = cmp_gt_signed(y, s)
    m1 = mask_or(m_le, m_lt)
    m2 = mask_and(m_ge, mask_not(m_gt))
    m = mask_xor(m1, m2)
    r = choose(m, s, y)
    store(:dst, r)
  end

  # Wave 2: lookup16_high + range_lowering: :minmax (UInt8).
  SIMD::KernelCompiler.compile_family :cov_u8_lookup16_high_minmax,
    params: {dst: Bytes, input: Bytes, lo: UInt8, hi: UInt8}, element_type: UInt8, range_lowering: :minmax do
    x = load(:input)
    h = lookup16_high(x, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
    m = between(x, :lo, :hi)
    r = choose(m, h, x)
    store(:dst, r)
  end

  # Wave 2: Float32 & Float64 cmp_ne_float + mask_not.
  SIMD::KernelCompiler.compile_family :cov_f32_cmp_ne_not,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    m = mask_not(cmp_ne_float(x, y))
    store(:dst, choose(m, x, y))
  end

  SIMD::KernelCompiler.compile_family :cov_f64_cmp_ne_not,
    params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64)}, element_type: Float64 do
    x = load(:input)
    y = load(:src_b)
    m = mask_not(cmp_ne_float(x, y))
    store(:dst, choose(m, x, y))
  end

  # Wave 2: AVX-512 masked_tail: 2 (integer & float).
  SIMD::KernelCompiler.compile :cov_i32_mt2_avx512, :avx512, masked_tail: 2,
    params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32), lo: Int32, hi: Int32}, element_type: Int32 do
    x = load(:input)
    y = load(:src_b)
    s = add_wrap(x, y)
    m = between(x, :lo, :hi)
    r = choose(m, s, y)
    store(:dst, r)
    count_match(m)
  end

  SIMD::KernelCompiler.compile :cov_i32_mt2_ref, :sse2, scalar_only: true,
    params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32), lo: Int32, hi: Int32}, element_type: Int32 do
    x = load(:input)
    y = load(:src_b)
    s = add_wrap(x, y)
    m = between(x, :lo, :hi)
    r = choose(m, s, y)
    store(:dst, r)
    count_match(m)
  end

  SIMD::KernelCompiler.compile :cov_f32_mt2_avx512, :avx512, masked_tail: 2,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    r = add_float(x, y)
    store(:dst, r)
  end

  SIMD::KernelCompiler.compile :cov_f32_mt2_ref, :sse2, scalar_only: true,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    r = add_float(x, y)
    store(:dst, r)
  end
end
