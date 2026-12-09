module FuzzMacroGraphs
  module Kernels
    # --- Float graphs (14 DAGs) ---

    # 37. Float32 CSE diamond
    fuzz_graph :g37_f32_arith_cse, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, Float32 do
      x = load(:input)
      y = load(:src_b)
      p = mul_float(x, y)
      q = mul_float(y, x)
      d = sub_float(p, q)
      xy = add_float(x, y)
      a = abs_float(xy)
      n = neg_float(d)
      r = add_float(a, n)
      store(:dst, r)
    end

    # 38. Float32 div + sqrt + min + max
    fuzz_graph :g38_f32_div_sqrt, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, Float32 do
      x = load(:input)
      y = load(:src_b)
      a = abs_float(x)
      s = sqrt_float(a)
      q = div_float(s, y)
      lo = min_float(x, y)
      hi = max_float(lo, q)
      store(:dst, hi)
    end

    # 39. Float32 comparisons + choose
    fuzz_graph :g39_f32_cmp_choose, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, Float32 do
      x = load(:input)
      y = load(:src_b)
      m1 = cmp_lt_float(x, y)
      m2 = cmp_ge_float(x, y)
      m3 = mask_not(m2)
      m = mask_and(m1, m3)
      sm = add_float(x, y)
      df = sub_float(x, y)
      r = choose(m, sm, df)
      store(:dst, r)
    end

    # 40. Float32 comparisons + count_match
    fuzz_graph :g40_f32_cmp_count, {input: Slice(Float32), src_b: Slice(Float32)}, Float32 do
      x = load(:input)
      y = load(:src_b)
      m1 = cmp_gt_float(x, y)
      m2 = cmp_eq_float(x, y)
      m = mask_or(m1, m2)
      count_match(m)
    end

    # 41. Float32 FMA chain (no :sse41 direct kernel because FMA requires FMA3)
    fuzz_graph :g41_f32_fma_chain, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), a: Float32}, Float32, direct_sse41: false do
      x = load(:input)
      y = load(:src_b)
      t = sub_float(x, y)
      r = mul_add_float(x, t, y)
      q = mul_add_float(:a, r, x)
      store(:dst, q)
    end

    # 42. Float32 FMA + sum_float
    fuzz_graph :g42_f32_fma_sum, {input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)}, Float32, direct_sse41: false do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      r = mul_add_float(x, y, z)
      sum_float(r)
    end

    # 43. Float32 rounding (floor, ceil, round, trunc)
    fuzz_graph :g43_f32_round_all, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, Float32 do
      x = load(:input)
      y = load(:src_b)
      a = floor_float(x)
      b = ceil_float(x)
      c = round_float(y)
      d = trunc_float(y)
      ba = sub_float(b, a)
      cd = mul_float(c, d)
      s = add_float(ba, cd)
      store(:dst, s)
    end

    # 44. Float32 converting loads + store_sat Bytes
    fuzz_graph :g44_f32_conv_pixel, {dst: Bytes, input: Bytes, src_b: Slice(Int16), gain: Float32}, Float32 do
      a = load(:input)
      b = load(:src_b)
      ag = mul_float(a, :gain)
      s = add_float(ag, b)
      store_sat(:dst, s)
    end

    # 45. Float32 store_round to Int32
    fuzz_graph :g45_f32_conv_round_i32, {dst: Slice(Int32), input: Slice(Float32), src_b: Slice(Float32)}, Float32 do
      x = load(:input)
      y = load(:src_b)
      s = add_float(x, y)
      store_round(:dst, s)
    end

    # 46. Float32 rsqrt_float + sqrt_float + choose
    fuzz_graph :g46_f32_rsqrt_norm, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, Float32 do
      x = load(:input)
      y = load(:src_b)
      a = rsqrt_float(x)
      b = sqrt_float(x)
      c = mul_float(a, b)
      m = cmp_lt_float(x, y)
      r = choose(m, c, a)
      store(:dst, r)
    end

    # 47. Float32 high register pressure + rsqrt_float
    fuzz_graph :g47_f32_high_pressure, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)}, Float32 do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      a = add_float(x, y)
      b = add_float(y, z)
      c = add_float(x, z)
      d = mul_float(x, y)
      e = mul_float(y, z)
      f = mul_float(x, z)
      g = sub_float(a, b)
      h = sub_float(b, c)
      ax = abs_float(x)
      ay = abs_float(y)
      r1 = rsqrt_float(ax)
      r2 = rsqrt_float(ay)
      ab = add_float(a, b)
      cd = add_float(c, d)
      ef = add_float(e, f)
      gh = add_float(g, h)
      s1 = add_float(ab, cd)
      s2 = add_float(ef, gh)
      rr = mul_float(r1, r2)
      s12 = add_float(s1, s2)
      s3 = add_float(rr, s12)
      store(:dst, s3)
    end

    # 48. Float64 CSE + dot_float
    fuzz_graph :g48_f64_dot_cse, {input: Slice(Float64), src_b: Slice(Float64)}, Float64 do
      x = load(:input)
      y = load(:src_b)
      a = sub_float(x, y)
      b = mul_float(x, y)
      c = mul_float(y, x)
      bc = sub_float(b, c)
      d = add_float(a, bc)
      dot_float(d, a)
    end

    # 49. Float64 FMA + abs/neg + choose
    fuzz_graph :g49_f64_fma_choose, {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), a: Float64}, Float64, direct_sse41: false do
      x = load(:input)
      y = load(:src_b)
      f = mul_add_float(:a, x, y)
      af = abs_float(f)
      nf = neg_float(f)
      m = cmp_lt_float(x, y)
      r = choose(m, af, nf)
      store(:dst, r)
    end

    # 50. Float64 rsqrt_float + sum_float
    fuzz_graph :g50_f64_rsqrt_sum, {input: Slice(Float64)}, Float64 do
      x = load(:input)
      a = abs_float(x)
      y = rsqrt_float(a)
      sum_float(y)
    end

    # --- Float comparison, conversion, store_trunc/store_round and sqrt/rsqrt graphs (g56..g61) ---

    # 56. Float32 cmp_le_float + cmp_ne_float + mask_or + mask_not + choose + store
    fuzz_graph :g56_f32_cmp_le_ne, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, Float32 do
      x = load(:input)
      y = load(:src_b)
      ax = abs_float(x)
      m1 = cmp_le_float(x, y)
      m2 = cmp_ne_float(x, ax)
      m12 = mask_or(m1, m2)
      m = mask_not(m12)
      r = choose(m, x, y)
      store(:dst, r)
    end

    # 57. Float32 add_float + store_trunc into Slice(Int32)
    fuzz_graph :g57_f32_store_trunc_i32, {dst: Slice(Int32), input: Slice(Float32), src_b: Slice(Float32)}, Float32 do
      x = load(:input)
      y = load(:src_b)
      s = add_float(x, y)
      store_trunc(:dst, s)
    end

    # 58. Float64 converting loads (Float32 + Int32) + store_round into Slice(Float32)
    fuzz_graph :g58_f64_conv_loads_store_f32, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Int32)}, Float64 do
      x = load(:input)
      y = load(:src_b)
      s = add_float(x, y)
      store_round(:dst, s)
    end

    # 59. Float64 store_trunc into Slice(Int32)
    fuzz_graph :g59_f64_store_trunc_i32, {dst: Slice(Int32), input: Slice(Float64)}, Float64 do
      x = load(:input)
      store_trunc(:dst, x)
    end

    # 60. Float32 edge sqrt_float + rsqrt_float + div_float
    fuzz_graph :g60_f32_edge_sqrt_rsqrt_div, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)}, Float32 do
      x = load(:input)
      y = load(:src_b)
      a = sqrt_float(x)
      b = rsqrt_float(x)
      c = div_float(a, y)
      r = add_float(b, c)
      store(:dst, r)
    end

    # 61. Float64 edge sqrt_float + rsqrt_float + div_float
    fuzz_graph :g61_f64_edge_sqrt_rsqrt_div, {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64)}, Float64 do
      x = load(:input)
      y = load(:src_b)
      a = sqrt_float(x)
      b = rsqrt_float(x)
      c = div_float(a, y)
      r = add_float(b, c)
      store(:dst, r)
    end

    # --- Float literals, mask_xor, early-exit reductions and opt-in FMA (g64, g67, g69..g72) ---

    # 64. Float32 inline float literals (including -0.0_f32) + runtime scalar + store
    fuzz_graph :g64_f32_r75_lits_neg_zero, {dst: Slice(Float32), input: Slice(Float32), scale: Float32}, Float32 do
      x = load(:input)
      a = mul_float(x, :scale)
      b = add_float(a, 0.5_f32)
      c = add_float(b, -0.0_f32)
      d = max_float(c, -2.5_f32)
      store(:dst, d)
    end

    # 67. Float64 float mask_xor + choose + store
    fuzz_graph :g67_f64_r76_mask_xor, {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64)}, Float64 do
      x = load(:input)
      y = load(:src_b)
      m1 = cmp_gt_float(x, y)
      m2 = cmp_lt_float(x, 0.0)
      m = mask_xor(m1, m2)
      r = choose(m, x, y)
      store(:dst, r)
    end

    # 69. Float32 float first_match early-exit reduction
    fuzz_graph :g69_f32_r78_first_match, {input: Slice(Float32), src_b: Slice(Float32), thresh: Float32}, Float32 do
      x = load(:input)
      y = load(:src_b)
      first_match((x > :thresh) & (y <= 10.0_f32))
    end

    # 70. Float64 float all_match early-exit reduction (covers n == 0 -> true and NaN)
    fuzz_graph :g70_f64_r78_all_match, {input: Slice(Float64), src_b: Slice(Float64)}, Float64 do
      x = load(:input)
      y = load(:src_b)
      all_match((x == x) | (y >= -1000.0))
    end

    # 71. Float32 clamp sugar + any_match early-exit reduction
    fuzz_graph :g71_f32_r78_clamp_any, {input: Slice(Float32), gain: Float32, bias: Float32}, Float32 do
      x = load(:input)
      c = clamp(x * :gain + :bias, -10.0_f32, 10.0_f32)
      any_match(c >= 9.5_f32)
    end

    # 72. Float32 opt-in fuse_fma: true across all 4 FMA patterns + clamp + store
    fuzz_graph :g72_f32_r78_fuse_fma, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)}, Float32, direct_sse41: false, fuse_fma: true do
      a = load(:input)
      b = load(:src_b)
      c = load(:src_c)
      p1 = (a * b) + c
      p2 = c + (a * b)
      p3 = (a * b) - c
      p4 = c - (a * b)
      s = (p1 + p2) + (p3 - p4)
      r = clamp(s, -50.0_f32, 50.0_f32)
      store(:dst, r)
    end

    # --- Negated FMA, min/max, mask_and and unmasked-tail float graphs (g77..g80) ---

    # 77. Float64 neg_mul_add_float + mul_sub_float
    fuzz_graph :g77_f64_neg_mul_add_mul_sub, {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)}, Float64, direct_sse41: false do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      a = neg_mul_add_float(x, y, z)
      b = mul_sub_float(a, y, x)
      store(:dst, b)
    end

    # 78. Float64 mask_and(cmp_le_float, cmp_ne_float) + any_match (direct_k1 == false)
    fuzz_graph :g78_f64_any_match_direct_k1_false, {input: Slice(Float64), src_b: Slice(Float64)}, Float64 do
      x = load(:input)
      y = load(:src_b)
      m1 = cmp_le_float(x, y)
      m2 = cmp_ne_float(x, 0.0_f64)
      m = mask_and(m1, m2)
      any_match(m)
    end

    # 79. Float64 min_float / max_float + cmp_ne_float + first_match
    fuzz_graph :g79_f64_first_match_min_max, {input: Slice(Float64), src_b: Slice(Float64)}, Float64 do
      x = load(:input)
      y = load(:src_b)
      lo = min_float(x, y)
      hi = max_float(x, y)
      m = cmp_ne_float(lo, hi)
      first_match(m)
    end

    # 80. Float32 mul_add_float + store with masked_tail: false
    fuzz_graph :g80_f32_masked_tail_false, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)}, Float32, direct_sse41: false, masked_tail: false do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      r = mul_add_float(x, y, z)
      store(:dst, r)
    end
  end
end
