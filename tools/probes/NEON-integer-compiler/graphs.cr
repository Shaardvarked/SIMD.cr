# Generated NEON families for UInt8, UInt16, Int16, UInt32 and Int32.
# Element-wise graphs cover wrapping and saturating arithmetic, min/max/clamp,
# avg_round, comparisons, choose, bit ops and byte_swap. The reduction and
# match families include dot_widen only for UInt8, UInt16 and Int16.
# On AArch64 each family has a `_neon` kernel and a plain-Crystal `_scalar`
# projection. Auto selects NEON when enabled and the input fills a vector.
# On an x86 host this file is only cross-compiled (codegen proof).
require "../../../src/SIMD/compiler"

module NEON::Integer::Graphs
  macro terminals(tag, type, slice, signed, dot)
      SIMD::Kernel::Compiler.compile_family :count_{{tag.id}}, params: {input: {{slice}}, src_b: {{slice}}}, element_type: {{type}} do
        x = load(:input)
        y = load(:src_b)
        m = {{(signed ? "cmp_lt_signed" : "cmp_lt_unsigned").id}}(x, y)
        count_match(m)
      end
      SIMD::Kernel::Compiler.compile_family :any_{{tag.id}}, params: {input: {{slice}}, src_b: {{slice}}}, element_type: {{type}} do
        x = load(:input)
        y = load(:src_b)
        m = cmp_eq(x, y)
        any_match(m)
      end
      SIMD::Kernel::Compiler.compile_family :all_{{tag.id}}, params: {input: {{slice}}, src_b: {{slice}}}, element_type: {{type}} do
        x = load(:input)
        y = load(:src_b)
        m = cmp_ne(x, y)
        all_match(m)
      end
      SIMD::Kernel::Compiler.compile_family :first_{{tag.id}}, params: {input: {{slice}}, lo: {{type}}, hi: {{type}}}, element_type: {{type}} do
        x = load(:input)
        m = between(x, :lo, :hi)
        first_match(m)
      end
      SIMD::Kernel::Compiler.compile_family :wrap_{{tag.id}}, params: {input: {{slice}}, src_b: {{slice}}}, element_type: {{type}} do
        x = load(:input)
        y = load(:src_b)
        d = sub_wrap(x, y)
        sum_wrap(d)
      end
      SIMD::Kernel::Compiler.compile_family :widen_{{tag.id}}, params: {input: {{slice}}}, element_type: {{type}} do
        x = load(:input)
        sum_widen(x)
      end
      SIMD::Kernel::Compiler.compile_family :min_{{tag.id}}, params: {input: {{slice}}, src_b: {{slice}}}, element_type: {{type}} do
        x = load(:input)
        y = load(:src_b)
        d = add_wrap(x, y)
        min_reduce(d)
      end
      SIMD::Kernel::Compiler.compile_family :max_{{tag.id}}, params: {input: {{slice}}}, element_type: {{type}} do
        x = load(:input)
        max_reduce(x)
      end
      {% if dot %}
        SIMD::Kernel::Compiler.compile_family :dot_{{tag.id}}, params: {input: {{slice}}, src_b: {{slice}}}, element_type: {{type}} do
          x = load(:input)
          y = load(:src_b)
          dot_widen(x, y)
        end
      {% end %}
    end

  {% if flag?(:aarch64) %}
    terminals u8, UInt8, Bytes, false, true
    terminals u16, UInt16, Slice(UInt16), false, true
    terminals i16, Int16, Slice(Int16), true, true
    terminals u32, UInt32, Slice(UInt32), false, false
    terminals i32, Int32, Slice(Int32), true, false

    SIMD::Kernel::Compiler.compile_family :ops_u8, params: {dst: Bytes, input: Bytes, src_b: Bytes, lo: UInt8, hi: UInt8} do
      x = load(:input)
      y = load(:src_b)
      s = add_sat(x, y)
      d = sub_sat(x, y)
      g = avg_round(s, d)
      m = mul_wrap(g, y)
      n = min_value(m, x)
      k = max_value(n, d)
      t = lookup16(k, [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3])
      h = lookup16_high(x, [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4])
      th = add_wrap(t, h)
      xr = bit_xor(th, x)
      c = clamp_value(xr, d, s)
      inv = bit_not(c)
      ne = cmp_ne(x, y)
      le = cmp_le_unsigned(x, y)
      keep = mask_or(ne, le)
      ge = cmp_ge_unsigned(k, d)
      sel = mask_and(keep, ge)
      res = choose(sel, inv, c)
      store(:dst, res)
    end

    SIMD::Kernel::Compiler.compile_family :ops_u16, params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)}, element_type: UInt16 do
      x = load(:input)
      y = load(:src_b)
      s = add_sat(x, y)
      d = sub_sat(x, y)
      g = avg_round(s, d)
      m = mul_wrap(g, y)
      n = min_value(m, x)
      k = max_value(n, d)
      w = byte_swap(k)
      orv = bit_or(w, x)
      c = clamp_value(orv, d, s)
      ge = cmp_ge_unsigned(c, y)
      inv = bit_not(c)
      res = choose(ge, inv, c)
      store(:dst, res)
    end

    SIMD::Kernel::Compiler.compile_family :ops_i16, params: {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16), lo: Int16, hi: Int16}, element_type: Int16 do
      x = load(:input)
      y = load(:src_b)
      s = add_sat(x, y)
      d = sub_sat(x, y)
      m = mul_wrap(s, d)
      n = min_value(m, x)
      k = max_value(n, y)
      sa = bit_xor(k, x)
      an = bit_and(sa, y)
      c = clamp_value(an, d, s)
      inside = between(x, :lo, :hi)
      le = cmp_le_signed(x, y)
      ge = cmp_ge_signed(c, k)
      xm = mask_xor(le, ge)
      sel = mask_or(inside, xm)
      res = choose(sel, c, sa)
      store(:dst, res)
    end

    SIMD::Kernel::Compiler.compile_family :ops_u32, params: {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32), lo: UInt32, hi: UInt32}, element_type: UInt32 do
      x = load(:input)
      y = load(:src_b)
      m = mul_wrap(x, y)
      n = min_value(m, x)
      k = max_value(n, y)
      w = byte_swap(k)
      sh = shl_const(w, 9)
      sr = shr_const(x, 21)
      xr = bit_xor(sh, sr)
      c = clamp_value(xr, n, k)
      inside = between(x, :lo, :hi)
      lt = cmp_lt_unsigned(c, y)
      sel = mask_and_not(lt, inside)
      inv = bit_not(c)
      df = sub_wrap(c, x)
      res = choose(sel, inv, df)
      store(:dst, res)
    end

    SIMD::Kernel::Compiler.compile_family :ops_i32, params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32), lo: Int32, hi: Int32}, element_type: Int32 do
      x = load(:input)
      y = load(:src_b)
      m = mul_wrap(x, y)
      n = min_value(m, x)
      k = max_value(n, y)
      sa = sar_const(k, 7)
      sh = add_wrap(x, x)
      ad = add_wrap(sa, sh)
      c = clamp_value(ad, n, k)
      inside = between(x, :lo, :hi)
      gt = cmp_gt_signed(c, y)
      sel = mask_or(inside, gt)
      res = choose(sel, c, sa)
      store(:dst, res)
    end
  {% end %}
end
