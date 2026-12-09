module FuzzMacroGraphs
  module Kernels
    macro fuzz_graph(name, params, element_type = UInt8, fold_linear = true, direct_sse41 = true, direct_avx512 = true, fuse_fma = false, range_lowering = :saturating, masked_tail = 1, &block)
      SIMD::KernelCompiler.compile_family :{{name.id}},
        params: {{params}}, element_type: {{element_type}}, fold_linear: {{fold_linear}}, fuse_fma: {{fuse_fma}}, range_lowering: {{range_lowering}}, masked_tail: {{masked_tail}} do
        {{block.body}}
      end
      {% if direct_sse41 %}
        SIMD::KernelCompiler.compile :{{name.id}}_direct_sse41, :sse41,
          params: {{params}}, element_type: {{element_type}}, fold_linear: {{fold_linear}}, fuse_fma: {{fuse_fma}}, range_lowering: {{range_lowering}} do
          {{block.body}}
        end
      {% end %}
      {% if direct_avx512 %}
        SIMD::KernelCompiler.compile :{{name.id}}_direct_avx512, :avx512, masked_tail: {{masked_tail}},
          params: {{params}}, element_type: {{element_type}}, fold_linear: {{fold_linear}}, fuse_fma: {{fuse_fma}}, range_lowering: {{range_lowering}} do
          {{block.body}}
        end
      {% end %}
    end

    # --- Integer graphs (36 DAGs) ---

    # 1. UInt8 CSE diamond
    fuzz_graph :g01_u8_arith_cse, {dst: Bytes, input: Bytes, src_b: Bytes}, UInt8 do
      x = load(:input)
      y = load(:src_b)
      a = add_wrap(x, y)
      b = add_wrap(y, x)
      c = bit_xor(a, y)
      d = sub_wrap(b, x)
      e = add_wrap(c, d)
      store(:dst, e)
    end

    # 2. UInt8 saturating and avg_round
    fuzz_graph :g02_u8_sat_avg, {dst: Bytes, input: Bytes, src_b: Bytes, src_c: Bytes}, UInt8 do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      a = add_sat(x, y)
      b = sub_sat(a, z)
      c = avg_round(b, x)
      lo = min_value(c, y)
      hi = max_value(lo, z)
      store(:dst, hi)
    end

    # 3. UInt8 predicates + choose + count_match
    fuzz_graph :g03_u8_pred_choose, {dst: Bytes, input: Bytes, src_b: Bytes, lo: UInt8, hi: UInt8}, UInt8 do
      x = load(:input)
      y = load(:src_b)
      m1 = cmp_eq(x, y)
      m2 = between(x, :lo, :hi)
      m3 = mask_or(m1, m2)
      m4 = mask_not(m3)
      r = choose(m4, x, y)
      store(:dst, r)
      count_match(m3)
    end

    # 4. UInt8 first_match
    fuzz_graph :g04_u8_first, {input: Bytes, lo: UInt8, hi: UInt8}, UInt8 do
      x = load(:input)
      m = between(x, :lo, :hi)
      first_match(m)
    end

    # 5. UInt8 any_match
    fuzz_graph :g05_u8_any, {input: Bytes, src_b: Bytes}, UInt8 do
      x = load(:input)
      y = load(:src_b)
      m = cmp_gt_unsigned(x, y)
      any_match(m)
    end

    # 6. UInt8 lookup64 + lookup16 + popcount
    fuzz_graph :g06_u8_lookup_pop, {dst: Bytes, input: Bytes, src_b: Bytes}, UInt8 do
      x = load(:input)
      y = load(:src_b)
      a = lookup64(x, [
        11, 48, 85, 122, 159, 196, 233, 14, 51, 88, 125, 162, 199, 236, 17, 54,
        91, 128, 165, 202, 239, 20, 57, 94, 131, 168, 205, 242, 23, 60, 97, 134,
        171, 208, 245, 26, 63, 100, 137, 174, 211, 248, 29, 66, 103, 140, 177, 214,
        251, 32, 69, 106, 143, 180, 217, 254, 35, 72, 109, 146, 183, 220, 1, 38,
      ])
      b = lookup16(a, [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0])
      c = popcount(y)
      d = add_wrap(b, c)
      store(:dst, d)
    end

    # 7. UInt8 dot_widen on computed operands
    fuzz_graph :g07_u8_dot, {input: Bytes, src_b: Bytes}, UInt8 do
      x = load(:input)
      y = load(:src_b)
      a = add_wrap(x, y)
      b = bit_xor(x, y)
      dot_widen(a, b)
    end

    # 8. UInt8 linear-fold add/sub chain (fold_linear: true)
    fuzz_graph :g08_u8_linear_fold, {input: Bytes, src_b: Bytes, src_c: Bytes}, UInt8, fold_linear: true do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      t1 = add_wrap(x, y)
      t2 = sub_wrap(t1, z)
      t3 = add_wrap(t2, x)
      t4 = add_wrap(t3, y)
      t5 = sub_wrap(t4, x)
      t6 = add_wrap(t5, z)
      t7 = sub_wrap(t6, y)
      t8 = add_wrap(t7, x)
      sum_widen(t8)
    end

    # 9. UInt8 linear chain without folding (fold_linear: false)
    fuzz_graph :g09_u8_linear_nofold, {input: Bytes, src_b: Bytes, src_c: Bytes}, UInt8, fold_linear: false do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      t1 = add_wrap(x, y)
      t2 = sub_wrap(t1, z)
      t3 = add_wrap(t2, x)
      t4 = sub_wrap(t3, y)
      t5 = add_wrap(t4, z)
      sum_wrap(t5)
    end

    # 10. Int8 dot_widen
    fuzz_graph :g10_i8_dot, {input: Slice(Int8), src_b: Slice(Int8)}, Int8 do
      x = load(:input)
      y = load(:src_b)
      dot_widen(x, y)
    end

    # 11. u8 x i8 VNNI dot_widen
    fuzz_graph :g11_u8_i8_dot, {input: Bytes, src_w: Slice(Int8)}, UInt8 do
      x = load(:input)
      w = load(:src_w)
      dot_widen(x, w)
    end

    # 12. Int8 sat + choose + min_reduce
    fuzz_graph :g12_i8_sat_min, {dst: Slice(Int8), input: Slice(Int8), src_b: Slice(Int8)}, Int8 do
      x = load(:input)
      y = load(:src_b)
      a = add_sat(x, y)
      b = sub_sat(x, y)
      m = cmp_gt_signed(a, b)
      r = choose(m, a, b)
      store(:dst, r)
      min_reduce(r)
    end

    # 13. Int8 popcount + sum_widen
    fuzz_graph :g13_i8_pop_sum, {input: Slice(Int8), src_b: Slice(Int8)}, Int8 do
      x = load(:input)
      y = load(:src_b)
      p = popcount(x)
      q = bit_xor(p, y)
      sum_widen(q)
    end

    # 14. UInt16 mul_wrap + mul_high + shifts + byte_swap
    fuzz_graph :g14_u16_mul_shift, {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)}, UInt16 do
      x = load(:input)
      y = load(:src_b)
      a = mul_wrap(x, y)
      b = mul_high(x, y)
      c = shl_const(a, 3)
      d = shr_const(b, 2)
      cd = bit_xor(c, d)
      e = byte_swap(cd)
      store(:dst, e)
    end

    # 15. UInt16 CSE diamond + dot_widen
    fuzz_graph :g15_u16_dot_cse, {input: Slice(UInt16), src_b: Slice(UInt16)}, UInt16 do
      x = load(:input)
      y = load(:src_b)
      a = mul_wrap(x, y)
      b = mul_wrap(y, x)
      c = add_wrap(a, x)
      d = sub_wrap(b, y)
      dot_widen(c, d)
    end

    # 16. Int16 sat + clamp + sar_const + max_reduce
    fuzz_graph :g16_i16_sat_clamp, {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16), src_c: Slice(Int16)}, Int16 do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      a = add_sat(x, y)
      b = sar_const(a, 2)
      lo = min_value(y, z)
      hi = max_value(y, z)
      r = clamp_value(b, lo, hi)
      store(:dst, r)
      max_reduce(r)
    end

    # 17. Int16 mul_high + popcount + count_match
    fuzz_graph :g17_i16_mulhigh_pop, {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16)}, Int16 do
      x = load(:input)
      y = load(:src_b)
      a = mul_high(x, y)
      b = popcount(a)
      m = cmp_gt_signed(b, x)
      r = choose(m, a, b)
      store(:dst, r)
      count_match(m)
    end

    # 18. Int16 linear-fold chain + sum_widen
    fuzz_graph :g18_i16_linear_fold, {input: Slice(Int16), src_b: Slice(Int16)}, Int16, fold_linear: true do
      x = load(:input)
      y = load(:src_b)
      a = add_wrap(x, y)
      b = sub_wrap(a, x)
      c = add_wrap(b, y)
      d = add_wrap(c, x)
      e = sub_wrap(d, y)
      f = add_wrap(e, x)
      g = sub_wrap(f, x)
      h = add_wrap(g, y)
      sum_widen(h)
    end

    # 19. UInt32 CSE + bitwise + byte_swap
    fuzz_graph :g19_u32_arith_cse, {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32)}, UInt32 do
      x = load(:input)
      y = load(:src_b)
      a = add_wrap(x, y)
      b = add_wrap(y, x)
      c = mul_wrap(a, b)
      cx = bit_and(c, x)
      d = bit_or(cx, y)
      e = byte_swap(d)
      store(:dst, e)
    end

    # 20. UInt32 dot_widen
    fuzz_graph :g20_u32_dot, {input: Slice(UInt32), src_b: Slice(UInt32)}, UInt32 do
      x = load(:input)
      y = load(:src_b)
      d = sub_wrap(x, y)
      dot_widen(d, x)
    end

    # 21. UInt32 shifts + popcount + min_reduce
    fuzz_graph :g21_u32_shift_pop, {input: Slice(UInt32), src_b: Slice(UInt32)}, UInt32 do
      x = load(:input)
      y = load(:src_b)
      a = shl_const(x, 5)
      b = shr_const(y, 3)
      ab = bit_xor(a, b)
      c = popcount(ab)
      min_reduce(c)
    end

    # 22. Int32 clamp + predicates + choose + count_match
    fuzz_graph :g22_i32_clamp_pred, {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32), lo: Int32, hi: Int32}, Int32 do
      x = load(:input)
      y = load(:src_b)
      lo = min_value(x, y)
      hi = max_value(x, y)
      xy = add_wrap(x, y)
      c = clamp_value(xy, lo, hi)
      m1 = cmp_lt_signed(x, y)
      m2 = between(c, :lo, :hi)
      m3 = mask_not(m2)
      m = mask_and(m1, m3)
      r = choose(m, c, x)
      store(:dst, r)
      count_match(m)
    end

    # 23. Int32 linear-fold + dot_widen
    fuzz_graph :g23_i32_dot_linear, {input: Slice(Int32), src_b: Slice(Int32)}, Int32, fold_linear: true do
      x = load(:input)
      y = load(:src_b)
      a = add_wrap(x, y)
      b = sub_wrap(a, y)
      c = add_wrap(b, x)
      d = sub_wrap(c, y)
      dot_widen(d, y)
    end

    # 24. Int32 high register pressure (16 live intermediates)
    fuzz_graph :g24_i32_high_pressure, {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)}, Int32, fold_linear: false do
      x = load(:input)
      y = load(:src_b)
      v1 = add_wrap(x, y)
      v2 = sub_wrap(v1, y)
      v3 = add_wrap(v2, x)
      v4 = bit_xor(v3, y)
      v5 = add_wrap(v4, x)
      v6 = sub_wrap(v5, y)
      v7 = bit_xor(v6, x)
      v8 = add_wrap(v7, y)
      v9 = sub_wrap(v8, x)
      v10 = add_wrap(v9, y)
      v11 = bit_xor(v10, x)
      v12 = sub_wrap(v11, y)
      w1 = add_wrap(v12, v1)
      w2 = add_wrap(w1, v2)
      w3 = add_wrap(w2, v3)
      w4 = add_wrap(w3, v4)
      w5 = add_wrap(w4, v5)
      w6 = add_wrap(w5, v6)
      w7 = add_wrap(w6, v7)
      w8 = add_wrap(w7, v8)
      w9 = add_wrap(w8, v9)
      w10 = add_wrap(w9, v10)
      w11 = add_wrap(w10, v11)
      store(:dst, w11)
      sum_wrap(w11)
    end

    # 25. UInt8 high register pressure (12 live intermediates)
    fuzz_graph :g25_u8_high_pressure, {dst: Bytes, input: Bytes, src_b: Bytes}, UInt8, fold_linear: false do
      x = load(:input)
      y = load(:src_b)
      v1 = add_wrap(x, y)
      v2 = bit_xor(v1, x)
      v3 = sub_wrap(v2, y)
      v4 = add_wrap(v3, x)
      v5 = bit_xor(v4, y)
      v6 = sub_wrap(v5, x)
      v7 = add_wrap(v6, y)
      v8 = bit_xor(v7, x)
      v9 = sub_wrap(v8, y)
      v10 = add_wrap(v9, x)
      w1 = add_wrap(v10, v1)
      w2 = bit_xor(w1, v2)
      w3 = add_wrap(w2, v3)
      w4 = bit_xor(w3, v4)
      w5 = add_wrap(w4, v5)
      w6 = bit_xor(w5, v6)
      w7 = add_wrap(w6, v7)
      w8 = bit_xor(w7, v8)
      w9 = add_wrap(w8, v9)
      store(:dst, w9)
      sum_widen(w9)
    end

    # 26. Mixed-width UInt16 narrow loads -> store_sat Bytes
    fuzz_graph :g26_mix_u16_sat, {dst: Bytes, input: Bytes, src_b: Slice(Int8)}, UInt16 do
      a = load(:input)
      b = load(:src_b)
      c = mul_wrap(a, b)
      d = shr_const(c, 5)
      store_sat(:dst, d)
    end

    # 27. Mixed-width Int32 narrow loads -> store_trunc Int16
    fuzz_graph :g27_mix_i32_trunc, {dst: Slice(Int16), input: Slice(Int16), src_b: Bytes, src_c: Slice(Int8), src_d: Slice(UInt16)}, Int32 do
      a = load(:input)
      b = load(:src_b)
      c = load(:src_c)
      d = load(:src_d)
      e = add_wrap(a, b)
      f = sub_wrap(c, d)
      h = mul_wrap(e, f)
      store_trunc(:dst, h)
    end

    # 28. Mixed-width Int32 -> sar_const -> store_sat Int8
    fuzz_graph :g28_mix_i32_sat_i8, {dst: Slice(Int8), input: Slice(Int16), src_b: Slice(Int8)}, Int32 do
      a = load(:input)
      b = load(:src_b)
      s = sub_wrap(a, b)
      t = sar_const(s, 3)
      store_sat(:dst, t)
    end

    # 29. Multi-output (2 outputs UInt16)
    fuzz_graph :g29_multi_out_2, {dst: Slice(UInt16), dst_diff: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)}, UInt16 do
      a = load(:input)
      b = load(:src_b)
      s = add_wrap(a, b)
      d = sub_wrap(a, b)
      store(:dst, s)
      store(:dst_diff, d)
    end

    # 30. Multi-output (3 mixed narrow outputs)
    fuzz_graph :g30_multi_out_3_mix, {dst: Slice(UInt16), dst_lo: Bytes, dst_sat: Bytes, input: Bytes, src_b: Bytes}, UInt16 do
      a = load(:input)
      b = load(:src_b)
      c = mul_wrap(a, b)
      d = shr_const(c, 4)
      store(:dst, c)
      store_trunc(:dst_lo, c)
      store_sat(:dst_sat, d)
    end

    # 31. Multi-output (4 outputs + sum_wrap)
    fuzz_graph :g31_multi_out_4_sum, {dst: Slice(Int32), dst_d: Slice(Int32), dst_m: Slice(Int32), dst_s: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)}, Int32 do
      a = load(:input)
      b = load(:src_b)
      s = add_wrap(a, b)
      d = sub_wrap(a, b)
      m = max_value(s, d)
      store(:dst, s)
      store(:dst_d, d)
      store(:dst_m, m)
      store(:dst_s, s)
      sum_wrap(m)
    end

    # 32. load_lane 2 planes Int16
    fuzz_graph :g32_load_lane_2_i16, {dst: Slice(Int16), dst_q: Slice(Int16), dst_d: Slice(Int16), input: Slice(Int16)}, Int16 do
      i = load_lane(:input, 0, 2)
      q = load_lane(:input, 1, 2)
      d = sub_wrap(i, q)
      store(:dst, i)
      store(:dst_q, q)
      store(:dst_d, d)
    end

    # 33. load_lane 3 planes UInt8
    fuzz_graph :g33_load_lane_3_u8, {dst: Bytes, dst_g: Bytes, dst_b: Bytes, input: Bytes}, UInt8 do
      r = load_lane(:input, 0, 3)
      g = load_lane(:input, 1, 3)
      b = load_lane(:input, 2, 3)
      rg = add_sat(r, g)
      store(:dst, rg)
      store(:dst_g, g)
      store(:dst_b, b)
    end

    # 34. load_lane + store_lanes 4 planes RGBA->BGRA
    fuzz_graph :g34_store_lanes_swap, {dst: Bytes, input: Bytes}, UInt8 do
      r = load_lane(:input, 0, 4)
      g = load_lane(:input, 1, 4)
      b = load_lane(:input, 2, 4)
      a = load_lane(:input, 3, 4)
      store_lanes(:dst, b, g, r, a)
    end

    # 35. store_lanes 3 planes UInt8 with computed lanes
    fuzz_graph :g35_store_lanes_3_u8, {dst: Bytes, input: Bytes, src_g: Bytes, src_b: Bytes, src_a: Bytes}, UInt8 do
      r = load(:input)
      g = load(:src_g)
      b = load(:src_b)
      a = load(:src_a)
      pr = min_value(r, a)
      pg = min_value(g, a)
      pb = min_value(b, a)
      store_lanes(:dst, pr, pg, pb)
    end

    # 36. store_lanes 2 planes Int16
    fuzz_graph :g36_store_lanes_2_i16, {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16)}, Int16 do
      i = load(:input)
      q = load(:src_b)
      d = sub_wrap(i, q)
      store_lanes(:dst, i, d)
    end

    # --- Unsigned/signed comparison, mask and lookup16_high integer graphs (g51..g55) ---

    # 51. UInt8 all_match + mask_xor + mask_and_not + bit_not + cmp_ne
    fuzz_graph :g51_u8_all_match_masks, {input: Bytes, src_b: Bytes}, UInt8 do
      x = load(:input)
      y = load(:src_b)
      nx = bit_not(x)
      m1 = cmp_ne(nx, y)
      m2 = cmp_eq(x, y)
      m3 = mask_xor(m1, m2)
      m4 = mask_and_not(m3, m2)
      all_match(m4)
    end

    # 52. UInt8 lookup16_high + cmp_le_unsigned + cmp_ge_unsigned + store_packed
    fuzz_graph :g52_u8_store_packed_lookup16hi, {dst: Bytes, input: Bytes, src_b: Bytes}, UInt8, direct_avx512: true do
      x = load(:input)
      y = load(:src_b)
      h = lookup16_high(x, [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0])
      m1 = cmp_le_unsigned(h, y)
      m2 = cmp_ge_unsigned(x, h)
      m = mask_and(m1, m2)
      store_packed(:dst, m)
    end

    # 53. UInt16 cmp_lt_unsigned + cmp_le_unsigned + cmp_ge_unsigned + mask_xor + choose + store
    fuzz_graph :g53_u16_cmp_unsigned, {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)}, UInt16 do
      x = load(:input)
      y = load(:src_b)
      m1 = cmp_lt_unsigned(x, y)
      m2 = cmp_le_unsigned(y, x)
      m3 = cmp_ge_unsigned(x, y)
      m23 = mask_and(m2, m3)
      m = mask_xor(m1, m23)
      r = choose(m, x, y)
      store(:dst, r)
    end

    # 54. Int16 cmp_le_signed + cmp_ge_signed + mask_and_not + bit_not + choose + store
    fuzz_graph :g54_i16_cmp_signed, {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16)}, Int16 do
      x = load(:input)
      y = load(:src_b)
      nx = bit_not(x)
      m1 = cmp_le_signed(x, y)
      m2 = cmp_ge_signed(nx, y)
      m = mask_and_not(m1, m2)
      r = choose(m, nx, y)
      store(:dst, r)
    end

    # 55. Int32 cmp_ne + cmp_le_signed + cmp_ge_signed + all_match
    fuzz_graph :g55_i32_cmp_all_match, {input: Slice(Int32), src_b: Slice(Int32)}, Int32 do
      x = load(:input)
      y = load(:src_b)
      m1 = cmp_ne(x, 0)
      m2 = cmp_le_signed(x, y)
      m3 = cmp_ge_signed(y, -1000000)
      m23 = mask_and(m2, m3)
      m = mask_or(m1, m23)
      all_match(m)
    end

    # --- Runtime scalars, literals, wrapping ops, expression sugar (g62, g63, g65, g66, g68) ---

    # 62. UInt8 runtime scalars + inline integer/char literals + choose + store
    fuzz_graph :g62_u8_r75_scalars_lits, {dst: Bytes, input: Bytes, bias: UInt8, mask: UInt8}, UInt8 do
      x = load(:input)
      lo = cmp_ge_unsigned(x, 'a')
      hi = cmp_le_unsigned(x, 122)
      is_lower = mask_and(lo, hi)
      shifted = add_wrap(sub_wrap(x, 'a'), 26)
      masked = bit_and(add_wrap(x, :bias), 0x1F)
      alt = bit_xor(masked, :mask)
      r = choose(is_lower, shifted, alt)
      store(:dst, r)
    end

    # 63. Int16 signed runtime scalars + negative inline literals + min/max + sum_widen
    fuzz_graph :g63_i16_r75_signed_lits, {input: Slice(Int16), lo: Int16, hi: Int16}, Int16 do
      x = load(:input)
      a = add_sat(x, -100)
      b = sub_sat(a, 42)
      c = max_value(b, :lo)
      d = min_value(c, :hi)
      sum_widen(d)
    end

    # 65. UInt32 bit_and_not + neg_wrap + clamp + store
    fuzz_graph :g65_u32_r76_andnot_neg, {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32), lo: UInt32, hi: UInt32}, UInt32 do
      x = load(:input)
      y = load(:src_b)
      a = bit_and_not(x, y)
      b = neg_wrap(a)
      c = clamp(b, :lo, :hi)
      store(:dst, c)
    end

    # 66. Int32 abs_wrap (including Int32::MIN) + neg_wrap + bit_and_not + store
    fuzz_graph :g66_i32_r76_abs_neg_andnot, {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)}, Int32 do
      x = load(:input)
      y = load(:src_b)
      a = abs_wrap(x)
      b = neg_wrap(y)
      c = bit_and_not(a, b)
      store(:dst, c)
    end

    # 68. UInt16 expression sugar + a & ~b auto-fusion + multi-output post-store sugar + count_match
    fuzz_graph :g68_u16_r77_sugar_multi_out, {dst: Slice(UInt16), dst_hi: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)}, UInt16 do
      a = load(:input)
      b = load(:src_b)
      r1 = (a & ~b) &+ (~b & a)
      r2 = ((a &+ 7) << 2) &- ((b >> 3) &* 3)
      store(:dst, r1)
      store(:dst_hi, choose((a < b) | (r2 >= 1000), r2, a &+ b))
      count_match((r1 >= 500) & (r2 < 40000))
    end

    # --- Int8 comparisons and :minmax range lowering (g73..g76) ---

    # 73. Int8 cmp_ne + mask_xor + store_packed
    fuzz_graph :g73_i8_store_packed_matches, {dst: Bytes, input: Slice(Int8), src_b: Slice(Int8)}, Int8 do
      x = load(:input)
      y = load(:src_b)
      m1 = cmp_ne(x, y)
      m2 = cmp_lt_signed(x, 0)
      m = mask_xor(m1, m2)
      store_packed(:dst, m)
    end

    # 74. Int8 cmp_le_signed + any_match
    fuzz_graph :g74_i8_any_match, {input: Slice(Int8), src_b: Slice(Int8)}, Int8 do
      x = load(:input)
      y = load(:src_b)
      m = cmp_le_signed(x, y)
      any_match(m)
    end

    # 75. Int8 cmp_ge_signed + all_match
    fuzz_graph :g75_i8_all_match, {input: Slice(Int8), src_b: Slice(Int8)}, Int8 do
      x = load(:input)
      y = load(:src_b)
      m = cmp_ge_signed(x, y)
      all_match(m)
    end

    # 76. UInt8 between with range_lowering: :minmax, fold_linear: false, masked_tail: false
    fuzz_graph :g76_u8_minmax_nofold_nomask, {dst: Bytes, input: Bytes, src_b: Bytes, lo: UInt8, hi: UInt8}, UInt8, fold_linear: false, range_lowering: :minmax, masked_tail: false do
      x = load(:input)
      y = load(:src_b)
      m = between(x, :lo, :hi)
      r = choose(m, x, y)
      store(:dst, r)
      count_match(m)
    end
  end
end
