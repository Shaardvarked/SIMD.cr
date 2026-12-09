require "file_utils"
require "./spec_helper"
require "../src/simd/compiler"

private module CompilerMatrixKernels
  # =========================================================================
  # Section 1A: integer op x type x ISA cells with no other coverage
  # =========================================================================

  # 1A.1: Int8 full coverage
  {% if flag?(:x86_64) %}
    SIMD::KernelCompiler.compile_family :i8_store_packed,
      params: {dst: Bytes, input: Slice(Int8), src_b: Slice(Int8)},
      element_type: Int8 do
      x = load(:input)
      y = load(:src_b)
      m = cmp_ne(x, y)
      store_packed(:dst, m)
    end
  {% end %}

  SIMD::KernelCompiler.compile_family :i8_store_lanes_2,
    params: {dst: Slice(Int8), input: Slice(Int8), src_b: Slice(Int8)},
    element_type: Int8 do
    x = load(:input)
    y = load(:src_b)
    store_lanes(:dst, x, y)
  end

  SIMD::KernelCompiler.compile_family :i8_load_lane_2,
    params: {dst: Slice(Int8), dst_b: Slice(Int8), input: Slice(Int8)},
    element_type: Int8 do
    a = load_lane(:input, 0, 2)
    b = load_lane(:input, 1, 2)
    store(:dst, a)
    store(:dst_b, b)
  end

  SIMD::KernelCompiler.compile_family :i8_bit_mask_ops,
    params: {dst: Slice(Int8), input: Slice(Int8), src_b: Slice(Int8)},
    element_type: Int8 do
    x = load(:input)
    y = load(:src_b)
    ba = bit_and(x, y)
    bo = bit_or(x, y)
    bn = bit_not(x)
    m1 = cmp_ne(x, y)
    m2 = cmp_le_signed(x, y)
    m3 = cmp_ge_signed(x, y)
    ma = mask_and(m1, m2)
    mx = mask_xor(ma, m3)
    mn = mask_not(mx)
    man = mask_and_not(mn, m1)
    c1 = choose(man, ba, bo)
    c2 = choose(m2, c1, bn)
    store(:dst, c2)
  end

  SIMD::KernelCompiler.compile_family :i8_any_match,
    params: {input: Slice(Int8), src_b: Slice(Int8)},
    element_type: Int8 do
    x = load(:input)
    y = load(:src_b)
    any_match(cmp_le_signed(x, y))
  end

  SIMD::KernelCompiler.compile_family :i8_all_match,
    params: {input: Slice(Int8), src_b: Slice(Int8)},
    element_type: Int8 do
    x = load(:input)
    y = load(:src_b)
    all_match(cmp_ge_signed(x, y))
  end

  # 1A.2: Int16 narrowing stores (store_sat, store_trunc)
  SIMD::KernelCompiler.compile_family :i16_store_sat_i8,
    params: {dst: Slice(Int8), input: Slice(Int16), src_b: Slice(Int16)},
    element_type: Int16 do
    x = load(:input)
    y = load(:src_b)
    store_sat(:dst, add_wrap(x, y))
  end

  SIMD::KernelCompiler.compile_family :i16_store_trunc_i8,
    params: {dst: Slice(Int8), input: Slice(Int16)},
    element_type: Int16 do
    x = load(:input)
    store_trunc(:dst, x)
  end

  SIMD::KernelCompiler.compile_family :i16_store_sat_u8,
    params: {dst: Bytes, input: Slice(Int16)},
    element_type: Int16 do
    x = load(:input)
    store_sat(:dst, x)
  end

  # 1A.3: UInt16 saturating and rounding average
  SIMD::KernelCompiler.compile_family :u16_sat_avg,
    params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16), src_c: Slice(UInt16)},
    element_type: UInt16 do
    x = load(:input)
    y = load(:src_b)
    z = load(:src_c)
    a = add_sat(x, y)
    b = sub_sat(a, z)
    c = avg_round(b, x)
    store(:dst, c)
  end

  # 1A.4: Int16 and Int32 byte_swap
  SIMD::KernelCompiler.compile_family :i16_bswap,
    params: {dst: Slice(Int16), input: Slice(Int16)},
    element_type: Int16 do
    x = load(:input)
    store(:dst, byte_swap(x))
  end

  SIMD::KernelCompiler.compile_family :i32_bswap,
    params: {dst: Slice(Int32), input: Slice(Int32)},
    element_type: Int32 do
    x = load(:input)
    store(:dst, byte_swap(x))
  end

  # 1B.1: Float64 neg_mul_add_float family
  SIMD::KernelCompiler.compile_family :f64_neg_mul_add,
    params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)},
    element_type: Float64 do
    x = load(:input)
    y = load(:src_b)
    z = load(:src_c)
    store(:dst, neg_mul_add_float(x, y, z))
  end

  # =========================================================================
  # Direct x86-64 kernels (:sse2, :sse41, :avx2, :avx512)
  # =========================================================================
  {% if flag?(:x86_64) %}
    # 1A.1 direct Int8 kernels
    {% for tier in [{:sse41, "sse41"}, {:avx512, "avx512"}] %}
      SIMD::KernelCompiler.compile :direct_i8_store_packed_{{tier[1].id}}, {{tier[0]}},
        params: {dst: Bytes, input: Slice(Int8), src_b: Slice(Int8)},
        element_type: Int8 do
        x = load(:input)
        y = load(:src_b)
        m = cmp_ne(x, y)
        store_packed(:dst, m)
      end

      SIMD::KernelCompiler.compile :direct_i8_bit_mask_ops_{{tier[1].id}}, {{tier[0]}},
        params: {dst: Slice(Int8), input: Slice(Int8), src_b: Slice(Int8)},
        element_type: Int8, masked_tail: 1 do
        x = load(:input)
        y = load(:src_b)
        ba = bit_and(x, y)
        bo = bit_or(x, y)
        bn = bit_not(x)
        m1 = cmp_ne(x, y)
        m2 = cmp_le_signed(x, y)
        m3 = cmp_ge_signed(x, y)
        ma = mask_and(m1, m2)
        mx = mask_xor(ma, m3)
        mn = mask_not(mx)
        man = mask_and_not(mn, m1)
        c1 = choose(man, ba, bo)
        c2 = choose(m2, c1, bn)
        store(:dst, c2)
      end

      SIMD::KernelCompiler.compile :direct_i8_any_match_{{tier[1].id}}, {{tier[0]}},
        params: {input: Slice(Int8), src_b: Slice(Int8)},
        element_type: Int8, masked_tail: 1 do
        x = load(:input)
        y = load(:src_b)
        any_match(cmp_le_signed(x, y))
      end

      SIMD::KernelCompiler.compile :direct_i8_all_match_{{tier[1].id}}, {{tier[0]}},
        params: {input: Slice(Int8), src_b: Slice(Int8)},
        element_type: Int8, masked_tail: 1 do
        x = load(:input)
        y = load(:src_b)
        all_match(cmp_ge_signed(x, y))
      end
    {% end %}

    {% for tier in [{:sse41, "sse41"}, {:avx2, "avx2"}, {:avx512, "avx512"}] %}
      SIMD::KernelCompiler.compile :direct_i8_store_lanes_2_{{tier[1].id}}, {{tier[0]}},
        params: {dst: Slice(Int8), input: Slice(Int8), src_b: Slice(Int8)},
        element_type: Int8 do
        x = load(:input)
        y = load(:src_b)
        store_lanes(:dst, x, y)
      end

      SIMD::KernelCompiler.compile :direct_i8_load_lane_2_{{tier[1].id}}, {{tier[0]}},
        params: {dst: Slice(Int8), dst_b: Slice(Int8), input: Slice(Int8)},
        element_type: Int8 do
        a = load_lane(:input, 0, 2)
        b = load_lane(:input, 1, 2)
        store(:dst, a)
        store(:dst_b, b)
      end
    {% end %}

    # 1A.2 direct Int16 narrowing stores (scalar_only, :sse2, :sse41, :avx2, :avx512)
    SIMD::KernelCompiler.compile :direct_i16_store_sat_i8_ref, :sse2,
      params: {dst: Slice(Int8), input: Slice(Int16), src_b: Slice(Int16)},
      element_type: Int16, scalar_only: true do
      x = load(:input)
      y = load(:src_b)
      store_sat(:dst, add_wrap(x, y))
    end

    SIMD::KernelCompiler.compile :direct_i16_store_trunc_i8_ref, :sse2,
      params: {dst: Slice(Int8), input: Slice(Int16)},
      element_type: Int16, scalar_only: true do
      x = load(:input)
      store_trunc(:dst, x)
    end

    SIMD::KernelCompiler.compile :direct_i16_store_sat_u8_ref, :sse2,
      params: {dst: Bytes, input: Slice(Int16)},
      element_type: Int16, scalar_only: true do
      x = load(:input)
      store_sat(:dst, x)
    end

    {% for tier in [{:sse2, "sse2"}, {:sse41, "sse41"}, {:avx2, "avx2"}, {:avx512, "avx512"}] %}
      SIMD::KernelCompiler.compile :direct_i16_store_sat_i8_{{tier[1].id}}, {{tier[0]}},
        params: {dst: Slice(Int8), input: Slice(Int16), src_b: Slice(Int16)},
        element_type: Int16, masked_tail: 1 do
        x = load(:input)
        y = load(:src_b)
        store_sat(:dst, add_wrap(x, y))
      end

      SIMD::KernelCompiler.compile :direct_i16_store_trunc_i8_{{tier[1].id}}, {{tier[0]}},
        params: {dst: Slice(Int8), input: Slice(Int16)},
        element_type: Int16, masked_tail: 1 do
        x = load(:input)
        store_trunc(:dst, x)
      end

      SIMD::KernelCompiler.compile :direct_i16_store_sat_u8_{{tier[1].id}}, {{tier[0]}},
        params: {dst: Bytes, input: Slice(Int16)},
        element_type: Int16, masked_tail: 1 do
        x = load(:input)
        store_sat(:dst, x)
      end
    {% end %}

    # 1A.3 direct UInt16 sat/avg on :sse41 and :avx512
    {% for tier in [{:sse41, "sse41"}, {:avx512, "avx512"}] %}
      SIMD::KernelCompiler.compile :direct_u16_sat_avg_{{tier[1].id}}, {{tier[0]}},
        params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16), src_c: Slice(UInt16)},
        element_type: UInt16, masked_tail: 1 do
        x = load(:input)
        y = load(:src_b)
        z = load(:src_c)
        a = add_sat(x, y)
        b = sub_sat(a, z)
        c = avg_round(b, x)
        store(:dst, c)
      end
    {% end %}

    # 1A.4 Int16 and Int32 byte_swap on :avx512
    SIMD::KernelCompiler.compile :direct_i16_bswap_avx512, :avx512,
      params: {dst: Slice(Int16), input: Slice(Int16)},
      element_type: Int16, masked_tail: 1 do
      x = load(:input)
      store(:dst, byte_swap(x))
    end

    SIMD::KernelCompiler.compile :direct_i32_bswap_avx512, :avx512,
      params: {dst: Slice(Int32), input: Slice(Int32)},
      element_type: Int32, masked_tail: 1 do
      x = load(:input)
      store(:dst, byte_swap(x))
    end

    # 1A.5 Direct :sse41 runtime sweep (integer and float)
    {% for mode in [{true, "ref", :sse2}, {false, "sse41", :sse41}] %}
      SIMD::KernelCompiler.compile :sse41_i32_any_{{mode[1].id}}, {{mode[2]}},
        params: {input: Slice(Int32), src_b: Slice(Int32), lo: Int32, hi: Int32},
        element_type: Int32, scalar_only: {{mode[0]}} do
        x = load(:input)
        y = load(:src_b)
        m1 = cmp_eq(x, y)
        m2 = cmp_ne(x, y)
        m3 = between(x, :lo, :hi)
        ma = mask_and(m2, m3)
        mo = mask_or(ma, m1)
        mx = mask_xor(mo, m3)
        mn = mask_not(mx)
        man = mask_and_not(mn, m2)
        any_match(man)
      end

      SIMD::KernelCompiler.compile :sse41_i32_all_{{mode[1].id}}, {{mode[2]}},
        params: {input: Slice(Int32), src_b: Slice(Int32), lo: Int32, hi: Int32},
        element_type: Int32, scalar_only: {{mode[0]}} do
        x = load(:input)
        y = load(:src_b)
        m1 = cmp_ne(x, y)
        m2 = between(x, :lo, :hi)
        all_match(mask_or(m1, m2))
      end

      SIMD::KernelCompiler.compile :sse41_i32_first_{{mode[1].id}}, {{mode[2]}},
        params: {input: Slice(Int32), src_b: Slice(Int32), lo: Int32, hi: Int32},
        element_type: Int32, scalar_only: {{mode[0]}} do
        x = load(:input)
        y = load(:src_b)
        m1 = cmp_eq(x, y)
        m2 = between(x, :lo, :hi)
        first_match(mask_and(m1, m2))
      end

      SIMD::KernelCompiler.compile :sse41_i32_arith_bit_{{mode[1].id}}, {{mode[2]}},
        params: {input: Slice(Int32), src_b: Slice(Int32)},
        element_type: Int32, scalar_only: {{mode[0]}} do
        x = load(:input)
        y = load(:src_b)
        p = mul_wrap(x, y)
        n = neg_wrap(p)
        ba = bit_and(n, x)
        bo = bit_or(ba, y)
        bx = bit_xor(bo, p)
        bn = bit_not(bx)
        ban = bit_and_not(bn, y)
        sum_wrap(ban)
      end

      SIMD::KernelCompiler.compile_float :sse41_f32_dot_{{mode[1].id}}, {{mode[2]}},
        params: {input: Slice(Float32), src_b: Slice(Float32)},
        element_type: Float32, scalar_only: {{mode[0]}} do
        x = load(:input)
        y = load(:src_b)
        dot_float(x, y)
      end

      SIMD::KernelCompiler.compile_float :sse41_f32_all_{{mode[1].id}}, {{mode[2]}},
        params: {input: Slice(Float32), src_b: Slice(Float32)},
        element_type: Float32, scalar_only: {{mode[0]}} do
        x = load(:input)
        y = load(:src_b)
        m1 = cmp_lt_float(x, y)
        m2 = cmp_ne_float(x, y)
        all_match(mask_xor(m1, m2))
      end

      SIMD::KernelCompiler.compile_float :sse41_f64_any_{{mode[1].id}}, {{mode[2]}},
        params: {input: Slice(Float64), src_b: Slice(Float64)},
        element_type: Float64, scalar_only: {{mode[0]}} do
        x = load(:input)
        y = load(:src_b)
        lo = min_float(x, y)
        hi = max_float(x, y)
        m1 = cmp_le_float(lo, x)
        m2 = cmp_ne_float(hi, y)
        any_match(mask_and(m1, mask_not(m2)))
      end

      SIMD::KernelCompiler.compile_float :sse41_f64_first_{{mode[1].id}}, {{mode[2]}},
        params: {input: Slice(Float64), src_b: Slice(Float64)},
        element_type: Float64, scalar_only: {{mode[0]}} do
        x = load(:input)
        y = load(:src_b)
        m1 = cmp_le_float(x, y)
        m2 = cmp_ne_float(x, y)
        first_match(mask_xor(m1, m2))
      end

      SIMD::KernelCompiler.compile_float :sse41_f64_count_{{mode[1].id}}, {{mode[2]}},
        params: {input: Slice(Float64), src_b: Slice(Float64)},
        element_type: Float64, scalar_only: {{mode[0]}} do
        x = load(:input)
        y = load(:src_b)
        lo = min_float(x, y)
        hi = max_float(x, y)
        m1 = cmp_le_float(lo, hi)
        m2 = cmp_ne_float(x, y)
        count_match(mask_or(m1, m2))
      end
    {% end %}

    # 1B.1: Float FMA matrix
    SIMD::KernelCompiler.compile_float :direct_f64_neg_mul_add_ref, :sse2,
      params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)},
      element_type: Float64, scalar_only: true do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      store(:dst, neg_mul_add_float(x, y, z))
    end

    SIMD::KernelCompiler.compile_float :direct_f64_neg_mul_add_avx2, :avx2,
      params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)},
      element_type: Float64 do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      store(:dst, neg_mul_add_float(x, y, z))
    end

    SIMD::KernelCompiler.compile_float :direct_f64_neg_mul_add_avx512, :avx512,
      params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)},
      element_type: Float64, masked_tail: 1 do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      store(:dst, neg_mul_add_float(x, y, z))
    end

    SIMD::KernelCompiler.compile_float :f32_neg_mul_add_ref, :sse2,
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)},
      element_type: Float32, scalar_only: true do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      store(:dst, neg_mul_add_float(x, y, z))
    end

    SIMD::KernelCompiler.compile_float :f32_neg_mul_add_avx512, :avx512,
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)},
      element_type: Float32, masked_tail: 1 do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      store(:dst, neg_mul_add_float(x, y, z))
    end

    SIMD::KernelCompiler.compile_float :f64_mul_sub_ref, :sse2,
      params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)},
      element_type: Float64, scalar_only: true do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      store(:dst, mul_sub_float(x, y, z))
    end

    SIMD::KernelCompiler.compile_float :f64_mul_sub_avx512, :avx512,
      params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)},
      element_type: Float64, masked_tail: 1 do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      store(:dst, mul_sub_float(x, y, z))
    end

    # 1B.2: Float direct_k1 == false on :avx512
    {% for ft in [{Float32, "f32"}, {Float64, "f64"}] %}
      {% for term in ["any_match", "all_match", "first_match"] %}
        SIMD::KernelCompiler.compile_float :dk1_false_{{ft[1].id}}_{{term.id}}_ref, :sse2,
          params: {input: Slice({{ft[0]}}), src_b: Slice({{ft[0]}}), lo: {{ft[0]}}},
          element_type: {{ft[0]}}, scalar_only: true do
          x = load(:input)
          y = load(:src_b)
          m = mask_and(cmp_lt_float(x, y), cmp_gt_float(x, :lo))
          {{term.id}}(m)
        end

        SIMD::KernelCompiler.compile_float :dk1_false_{{ft[1].id}}_{{term.id}}_avx512, :avx512,
          params: {input: Slice({{ft[0]}}), src_b: Slice({{ft[0]}}), lo: {{ft[0]}}},
          element_type: {{ft[0]}}, masked_tail: 1 do
          x = load(:input)
          y = load(:src_b)
          m = mask_and(cmp_lt_float(x, y), cmp_gt_float(x, :lo))
          {{term.id}}(m)
        end
      {% end %}
    {% end %}

    # 1C.1: masked_tail: 2 and masked_tail: 3 (int and float)
    SIMD::KernelCompiler.compile :mt2_i32_ref, :sse2,
      params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)},
      element_type: Int32, scalar_only: true do
      x = load(:input)
      y = load(:src_b)
      store(:dst, add_wrap(x, y))
    end

    SIMD::KernelCompiler.compile :mt2_i32_avx512, :avx512,
      params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)},
      element_type: Int32, masked_tail: 2 do
      x = load(:input)
      y = load(:src_b)
      store(:dst, add_wrap(x, y))
    end

    SIMD::KernelCompiler.compile :mt3_i32_ref, :sse2,
      params: {input: Slice(Int32), lo: Int32, hi: Int32},
      element_type: Int32, scalar_only: true do
      x = load(:input)
      count_match(between(x, :lo, :hi))
    end

    SIMD::KernelCompiler.compile :mt3_i32_avx512, :avx512,
      params: {input: Slice(Int32), lo: Int32, hi: Int32},
      element_type: Int32, masked_tail: 3 do
      x = load(:input)
      count_match(between(x, :lo, :hi))
    end

    SIMD::KernelCompiler.compile_float :mt2_f32_ref, :sse2,
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)},
      element_type: Float32, scalar_only: true do
      x = load(:input)
      y = load(:src_b)
      store(:dst, add_float(x, y))
    end

    SIMD::KernelCompiler.compile_float :mt2_f32_avx512, :avx512,
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)},
      element_type: Float32, masked_tail: 2 do
      x = load(:input)
      y = load(:src_b)
      store(:dst, add_float(x, y))
    end

    SIMD::KernelCompiler.compile_float :mt3_f64_ref, :sse2,
      params: {input: Slice(Float64)},
      element_type: Float64, scalar_only: true do
      x = load(:input)
      sum_float(x)
    end

    SIMD::KernelCompiler.compile_float :mt3_f64_avx512, :avx512,
      params: {input: Slice(Float64)},
      element_type: Float64, masked_tail: 3 do
      x = load(:input)
      sum_float(x)
    end

    # 1C.2: dot_bias_vec = false (10 hoisted Int16 scalar params + 4 live sources)
    {% for mode in [{true, "ref", :sse2}, {false, "avx2", :avx2}] %}
      SIMD::KernelCompiler.compile :dot_bias_false_{{mode[1].id}}, {{mode[2]}},
        params: {
          input: Slice(Int16), src_b: Slice(Int16), src_c: Slice(Int16), src_d: Slice(Int16),
          p0: Int16, p1: Int16, p2: Int16, p3: Int16, p4: Int16,
          p5: Int16, p6: Int16, p7: Int16, p8: Int16, p9: Int16,
        },
        element_type: Int16, scalar_only: {{mode[0]}} do
        a = load(:input)
        b = load(:src_b)
        c = load(:src_c)
        d = load(:src_d)
        u0 = add_wrap(a, :p0)
        u1 = add_wrap(u0, :p1)
        u2 = add_wrap(u1, :p2)
        u3 = add_wrap(u2, :p3)
        u4 = add_wrap(u3, :p4)
        v0 = add_wrap(b, :p5)
        v1 = add_wrap(v0, :p6)
        v2 = add_wrap(v1, :p7)
        v3 = add_wrap(v2, :p8)
        v4 = add_wrap(v3, :p9)
        p = add_wrap(u4, c)
        q = add_wrap(v4, d)
        dot_widen(p, q)
      end
    {% end %}

    # 1C.3: Dynamic unroll = 2 and unroll = 1 (sum_wrap and VNNI dot_widen)
    {% for mode in [{true, "ref", :sse2}, {false, "avx2", :avx2}] %}
      # sum_wrap unroll = 2: 10 hoisted + 1 sum_acc + 2 body live = 13 -> spare.size = 3 -> unroll 2
      SIMD::KernelCompiler.compile :sum_unroll2_{{mode[1].id}}, {{mode[2]}},
        params: {
          input: Slice(UInt32), src_b: Slice(UInt32),
          p0: UInt32, p1: UInt32, p2: UInt32, p3: UInt32, p4: UInt32,
          p5: UInt32, p6: UInt32, p7: UInt32, p8: UInt32, p9: UInt32,
        },
        element_type: UInt32, scalar_only: {{mode[0]}} do
        a = load(:input)
        b = load(:src_b)
        t0 = add_wrap(a, b)
        t1 = add_wrap(t0, :p0)
        t2 = add_wrap(t1, :p1)
        t3 = add_wrap(t2, :p2)
        t4 = add_wrap(t3, :p3)
        t5 = add_wrap(t4, :p4)
        t6 = add_wrap(t5, :p5)
        t7 = add_wrap(t6, :p6)
        t8 = add_wrap(t7, :p7)
        t9 = add_wrap(t8, :p8)
        t10 = add_wrap(t9, :p9)
        sum_wrap(t10)
      end

      # sum_wrap unroll = 1: 10 hoisted + 1 sum_acc + 4 body live = 15 -> spare.size = 1 -> unroll 1
      SIMD::KernelCompiler.compile :sum_unroll1_{{mode[1].id}}, {{mode[2]}},
        params: {
          input: Slice(UInt32), src_b: Slice(UInt32), src_c: Slice(UInt32), src_d: Slice(UInt32),
          p0: UInt32, p1: UInt32, p2: UInt32, p3: UInt32, p4: UInt32,
          p5: UInt32, p6: UInt32, p7: UInt32, p8: UInt32, p9: UInt32,
        },
        element_type: UInt32, scalar_only: {{mode[0]}} do
        a = load(:input)
        b = load(:src_b)
        c = load(:src_c)
        d = load(:src_d)
        t0 = add_wrap(a, :p0)
        t1 = add_wrap(t0, :p1)
        t2 = add_wrap(t1, :p2)
        t3 = add_wrap(t2, :p3)
        t4 = add_wrap(t3, :p4)
        t5 = add_wrap(t4, :p5)
        t6 = add_wrap(t5, :p6)
        t7 = add_wrap(t6, :p7)
        t8 = add_wrap(t7, :p8)
        t9 = add_wrap(t8, :p9)
        s1 = add_wrap(t9, b)
        s2 = add_wrap(s1, c)
        s3 = add_wrap(s2, d)
        sum_wrap(s3)
      end

      # VNNI dot_widen (mixed UInt8 x Int8): unroll = 2
      SIMD::KernelCompiler.compile :vnni_unroll2_{{mode[1].id}}, {{mode[2]}},
        params: {
          input: Bytes, src_b: Slice(Int8),
          p0: UInt8, p1: UInt8, p2: UInt8, p3: UInt8, p4: UInt8,
          p5: UInt8, p6: UInt8, p7: UInt8, p8: UInt8,
        },
        element_type: UInt8, vnni: {{!mode[0]}}, scalar_only: {{mode[0]}} do
        a = load(:input)
        b = load(:src_b)
        u0 = add_wrap(a, :p0)
        u1 = add_wrap(u0, :p1)
        u2 = add_wrap(u1, :p2)
        u3 = add_wrap(u2, :p3)
        u4 = add_wrap(u3, :p4)
        u5 = add_wrap(u4, :p5)
        u6 = add_wrap(u5, :p6)
        u7 = add_wrap(u6, :p7)
        u8 = add_wrap(u7, :p8)
        dot_widen(u8, b)
      end

      # VNNI dot_widen (mixed UInt8 x Int8): unroll = 1
      SIMD::KernelCompiler.compile :vnni_unroll1_{{mode[1].id}}, {{mode[2]}},
        params: {
          input: Bytes, src_b: Slice(Int8), src_c: Bytes,
          p0: UInt8, p1: UInt8, p2: UInt8, p3: UInt8, p4: UInt8,
          p5: UInt8, p6: UInt8, p7: UInt8, p8: UInt8, p9: UInt8,
        },
        element_type: UInt8, vnni: {{!mode[0]}}, scalar_only: {{mode[0]}} do
        a = load(:input)
        b = load(:src_b)
        c = load(:src_c)
        u0 = add_wrap(a, :p0)
        u1 = add_wrap(u0, :p1)
        u2 = add_wrap(u1, :p2)
        u3 = add_wrap(u2, :p3)
        u4 = add_wrap(u3, :p4)
        u5 = add_wrap(u4, :p5)
        u6 = add_wrap(u5, :p6)
        u7 = add_wrap(u6, :p7)
        u8 = add_wrap(u7, :p8)
        u9 = add_wrap(u8, :p9)
        u10 = add_wrap(u9, c)
        dot_widen(u10, b)
      end
    {% end %}
  {% end %}
end

private module MatrixHelpers
  SWEEP_LENGTHS = (0..65).to_a + [127, 128, 129, 131]

  def self.same_bits?(a : Float32, b : Float32) : Bool
    (a.nan? && b.nan?) || a.unsafe_as(UInt32) == b.unsafe_as(UInt32)
  end

  def self.same_bits?(a : Float64, b : Float64) : Bool
    (a.nan? && b.nan?) || a.unsafe_as(UInt64) == b.unsafe_as(UInt64)
  end

  def self.same_slice?(a : Slice(Float32), b : Slice(Float32)) : Bool
    return false unless a.size == b.size
    a.size.times { |i| return false unless same_bits?(a[i], b[i]) }
    true
  end

  def self.same_slice?(a : Slice(Float64), b : Slice(Float64)) : Bool
    return false unless a.size == b.size
    a.size.times { |i| return false unless same_bits?(a[i], b[i]) }
    true
  end

  def self.supported_family_backends : Array(SIMD::Backend)
    backends = [SIMD::Backend::Auto, SIMD::Backend::Scalar]
    [SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::NEON].each do |bk|
      backends << bk if SIMD::CPU.supported?(bk)
    end
    backends
  end

  def self.gen_i8(n : Int32, seed : Int32 = 0) : Slice(Int8)
    edges = Int8[-128_i8, -127_i8, -1_i8, 0_i8, 1_i8, 63_i8, 126_i8, 127_i8]
    Slice(Int8).new(n) do |i|
      if i < edges.size
        edges[(i + seed) % edges.size]
      else
        (((i * 73 + seed * 31) & 0xFF) - 128).to_i8!
      end
    end
  end

  def self.gen_u8(n : Int32, seed : Int32 = 0) : Bytes
    edges = UInt8[0_u8, 1_u8, 127_u8, 128_u8, 254_u8, 255_u8]
    Bytes.new(n) do |i|
      if i < edges.size
        edges[(i + seed) % edges.size]
      else
        ((i * 59 + seed * 17) & 0xFF).to_u8
      end
    end
  end

  def self.gen_i16(n : Int32, seed : Int32 = 0) : Slice(Int16)
    edges = Int16[
      Int16::MIN, -200_i16, -129_i16, -128_i16, -1_i16, 0_i16,
      1_i16, 127_i16, 128_i16, 255_i16, 256_i16, Int16::MAX,
    ]
    Slice(Int16).new(n) do |i|
      if i < edges.size
        edges[(i + seed) % edges.size]
      else
        (((i * 997 + seed * 131) & 0xFFFF) - 32768).to_i16!
      end
    end
  end

  def self.gen_u16(n : Int32, seed : Int32 = 0) : Slice(UInt16)
    edges = UInt16[0_u16, 1_u16, 255_u16, 256_u16, 32767_u16, 32768_u16, 65534_u16, 65535_u16]
    Slice(UInt16).new(n) do |i|
      if i < edges.size
        edges[(i + seed) % edges.size]
      else
        ((i * 1009 + seed * 257) & 0xFFFF).to_u16
      end
    end
  end

  def self.gen_i32(n : Int32, seed : Int32 = 0) : Slice(Int32)
    edges = Int32[Int32::MIN, -100000, -1, 0, 1, 100000, Int32::MAX]
    Slice(Int32).new(n) do |i|
      if i < edges.size
        edges[(i + seed) % edges.size]
      else
        (i &* 2654435761_u32 &+ seed.to_u32 &* 40503_u32).to_i32!
      end
    end
  end

  def self.gen_u32(n : Int32, seed : Int32 = 0) : Slice(UInt32)
    edges = UInt32[0_u32, 1_u32, 0x7FFF_FFFF_u32, 0x8000_0000_u32, UInt32::MAX]
    Slice(UInt32).new(n) do |i|
      if i < edges.size
        edges[(i + seed) % edges.size]
      else
        (i.to_u32 &* 2654435761_u32 &+ seed.to_u32 &* 40503_u32)
      end
    end
  end

  def self.gen_f32(n : Int32, seed : Int32 = 0, include_specials : Bool = true) : Slice(Float32)
    edges = if include_specials
              Float32[-0.0_f32, 0.0_f32, 1.0_f32, -1.0_f32, Float32::NAN, Float32::INFINITY, -Float32::INFINITY, 1.0e-40_f32, 1.0e20_f32, -3.5_f32]
            else
              Float32[-0.0_f32, 0.0_f32, 1.0_f32, -1.0_f32, 2.5_f32, -3.5_f32, 0.125_f32, 10.0_f32]
            end
    Slice(Float32).new(n) do |i|
      if i < edges.size
        edges[(i + seed) % edges.size]
      else
        (((i * 19 + seed * 7) % 41) - 20).to_f32 * 0.25_f32
      end
    end
  end

  def self.gen_f64(n : Int32, seed : Int32 = 0, include_specials : Bool = true) : Slice(Float64)
    edges = if include_specials
              Float64[-0.0_f64, 0.0_f64, 1.0_f64, -1.0_f64, Float64::NAN, Float64::INFINITY, -Float64::INFINITY, 1.0e-310_f64, 1.0e100_f64, -3.5_f64]
            else
              Float64[-0.0_f64, 0.0_f64, 1.0_f64, -1.0_f64, 2.5_f64, -3.5_f64, 0.125_f64, 10.0_f64]
            end
    Slice(Float64).new(n) do |i|
      if i < edges.size
        edges[(i + seed) % edges.size]
      else
        (((i * 23 + seed * 11) % 43) - 21).to_f64 * 0.125_f64
      end
    end
  end
end

private module MatrixTraceProbe
  REPO_ROOT  = File.expand_path("..", __DIR__)
  SRC_PATH   = File.join(REPO_ROOT, "src")
  BASE_CPATH = `crystal env CRYSTAL_PATH`.strip
  PROBE_SEQ  = Atomic(Int32).new(0)
  CACHE_DIR  = File.join(ENV["TMPDIR"]? || Dir.tempdir, "matrix_probe_cache_#{Process.pid}")

  def self.build_env(extra_env : Hash(String, String)? = nil) : Hash(String, String)
    FileUtils.mkdir_p(CACHE_DIR)
    env = {
      "CRYSTAL_PATH"      => "#{SRC_PATH}#{Process::PATH_DELIMITER}#{BASE_CPATH}",
      "CRYSTAL_CACHE_DIR" => CACHE_DIR,
    }
    extra_env.try(&.each { |k, v| env[k] = v })
    env
  end

  def self.run_trace(tag : String, body : String, extra_env : Hash(String, String)? = nil) : {Int32, String, String}
    seq = PROBE_SEQ.add(1)
    base = ENV["TMPDIR"]? || Dir.tempdir
    dir = File.join(base, "matrix_trace_#{Process.pid}_#{seq}_#{tag}")
    FileUtils.mkdir_p(dir)
    src = File.join(dir, "#{tag}.cr")
    out_bin = File.join(dir, "#{tag}.bin")
    File.write(src, "require \"simd/compiler\"\n#{body}\n")
    stdout = IO::Memory.new
    stderr = IO::Memory.new
    status = Process.run("crystal", ["build", "--no-codegen", "-o", out_bin, src], env: build_env(extra_env), output: stdout, error: stderr)
    {status.exit_code, stdout.to_s, stderr.to_s}
  ensure
    FileUtils.rm_rf(dir) if dir
  end

  def self.run_emit_asm(tag : String, body : String, extra_env : Hash(String, String)? = nil) : {Int32, String, String, String}
    seq = PROBE_SEQ.add(1)
    base = ENV["TMPDIR"]? || Dir.tempdir
    dir = File.join(base, "matrix_asm_#{Process.pid}_#{seq}_#{tag}")
    FileUtils.mkdir_p(dir)
    src = File.join(dir, "#{tag}.cr")
    out_bin = File.join(dir, tag)
    File.write(src, "require \"simd/compiler\"\n#{body}\n")
    stdout = IO::Memory.new
    stderr = IO::Memory.new
    status = Process.run("crystal", ["build", "--emit", "asm", "-o", out_bin, src], env: build_env(extra_env), chdir: dir, output: stdout, error: stderr)
    asm_path = File.join(dir, "#{tag}.s")
    asm_text = File.exists?(asm_path) ? File.read(asm_path) : ""
    {status.exit_code, asm_text, stdout.to_s, stderr.to_s}
  ensure
    FileUtils.rm_rf(dir) if dir
  end

  def self.run_binary(tag : String, body : String, extra_env : Hash(String, String)? = nil) : {Int32, String, String, Int32, String}
    seq = PROBE_SEQ.add(1)
    base = ENV["TMPDIR"]? || Dir.tempdir
    dir = File.join(base, "matrix_bin_#{Process.pid}_#{seq}_#{tag}")
    FileUtils.mkdir_p(dir)
    src = File.join(dir, "#{tag}.cr")
    out_bin = File.join(dir, "#{tag}.bin")
    File.write(src, "require \"simd/compiler\"\n#{body}\n")
    b_out = IO::Memory.new
    b_err = IO::Memory.new
    b_status = Process.run("crystal", ["build", "-o", out_bin, src], env: build_env(extra_env), output: b_out, error: b_err)
    return {b_status.exit_code, b_out.to_s, b_err.to_s, -1, ""} unless b_status.success?
    r_out = IO::Memory.new
    r_err = IO::Memory.new
    r_status = Process.run(out_bin, output: r_out, error: r_err)
    {b_status.exit_code, b_out.to_s, b_err.to_s, r_status.exit_code, "#{r_out}#{r_err}"}
  ensure
    FileUtils.rm_rf(dir) if dir
  end
end

Spec.after_suite { FileUtils.rm_rf(MatrixTraceProbe::CACHE_DIR) }

describe "Compiler matrix & lowering branch coverage" do
  describe "Section 1A: Integer Op x Type x ISA zero-coverage cells" do
    it "covers Int8 store_packed, store_lanes, load_lane, bit/mask ops, any_match, and all_match" do
      backends = MatrixHelpers.supported_family_backends

      MatrixHelpers::SWEEP_LENGTHS.each do |n|
        a = MatrixHelpers.gen_i8(n, 0)
        b = MatrixHelpers.gen_i8(n, 3)

        # store_packed
        {% if flag?(:x86_64) %}
          pbytes = (n + 7) // 8
          ref_packed = Bytes.new(pbytes)
          CompilerMatrixKernels.i8_store_packed(ref_packed, a, b, backend: SIMD::Backend::Scalar)
          backends.each do |bk|
            dst_buf = Bytes.new(pbytes, 0xA5_u8)
            CompilerMatrixKernels.i8_store_packed(dst_buf, a, b, backend: bk)
            dst_buf.should eq(ref_packed)
          end
          if SIMD::CPU.sse41?
            dst_buf = Bytes.new(pbytes, 0xA5_u8)
            CompilerMatrixKernels.direct_i8_store_packed_sse41(dst_buf, a, b)
            dst_buf.should eq(ref_packed)
          end
          if SIMD::CPU.avx512?
            dst_buf = Bytes.new(pbytes, 0xA5_u8)
            CompilerMatrixKernels.direct_i8_store_packed_avx512(dst_buf, a, b)
            dst_buf.should eq(ref_packed)
          end
        {% end %}

        # store_lanes (2 planes)
        ref_lanes = Slice(Int8).new(n * 2)
        CompilerMatrixKernels.i8_store_lanes_2(ref_lanes, a, b, backend: SIMD::Backend::Scalar)
        backends.each do |bk|
          dst_buf = Slice(Int8).new(n * 2, 0x5A_i8)
          CompilerMatrixKernels.i8_store_lanes_2(dst_buf, a, b, backend: bk)
          dst_buf.should eq(ref_lanes)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.sse41?
            dst_buf = Slice(Int8).new(n * 2, 0x5A_i8)
            CompilerMatrixKernels.direct_i8_store_lanes_2_sse41(dst_buf, a, b)
            dst_buf.should eq(ref_lanes)
          end
          if SIMD::CPU.supported?(SIMD::Backend::AVX2)
            dst_buf = Slice(Int8).new(n * 2, 0x5A_i8)
            CompilerMatrixKernels.direct_i8_store_lanes_2_avx2(dst_buf, a, b)
            dst_buf.should eq(ref_lanes)
          end
          if SIMD::CPU.avx512?
            dst_buf = Slice(Int8).new(n * 2, 0x5A_i8)
            CompilerMatrixKernels.direct_i8_store_lanes_2_avx512(dst_buf, a, b)
            dst_buf.should eq(ref_lanes)
          end
        {% end %}

        # load_lane (2 planes)
        interleaved = MatrixHelpers.gen_i8(n * 2, 5)
        ref_da = Slice(Int8).new(n)
        ref_db = Slice(Int8).new(n)
        CompilerMatrixKernels.i8_load_lane_2(ref_da, ref_db, interleaved, backend: SIMD::Backend::Scalar)
        backends.each do |bk|
          da = Slice(Int8).new(n, 0x33_i8)
          db = Slice(Int8).new(n, 0x44_i8)
          CompilerMatrixKernels.i8_load_lane_2(da, db, interleaved, backend: bk)
          da.should eq(ref_da)
          db.should eq(ref_db)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.sse41?
            da = Slice(Int8).new(n, 0x33_i8)
            db = Slice(Int8).new(n, 0x44_i8)
            CompilerMatrixKernels.direct_i8_load_lane_2_sse41(da, db, interleaved)
            da.should eq(ref_da)
            db.should eq(ref_db)
          end
          if SIMD::CPU.supported?(SIMD::Backend::AVX2)
            da = Slice(Int8).new(n, 0x33_i8)
            db = Slice(Int8).new(n, 0x44_i8)
            CompilerMatrixKernels.direct_i8_load_lane_2_avx2(da, db, interleaved)
            da.should eq(ref_da)
            db.should eq(ref_db)
          end
          if SIMD::CPU.avx512?
            da = Slice(Int8).new(n, 0x33_i8)
            db = Slice(Int8).new(n, 0x44_i8)
            CompilerMatrixKernels.direct_i8_load_lane_2_avx512(da, db, interleaved)
            da.should eq(ref_da)
            db.should eq(ref_db)
          end
        {% end %}

        # bit and mask ops
        ref_bm = Slice(Int8).new(n)
        CompilerMatrixKernels.i8_bit_mask_ops(ref_bm, a, b, backend: SIMD::Backend::Scalar)
        backends.each do |bk|
          dst_buf = Slice(Int8).new(n, 0x77_i8)
          CompilerMatrixKernels.i8_bit_mask_ops(dst_buf, a, b, backend: bk)
          dst_buf.should eq(ref_bm)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.sse41?
            dst_buf = Slice(Int8).new(n, 0x77_i8)
            CompilerMatrixKernels.direct_i8_bit_mask_ops_sse41(dst_buf, a, b)
            dst_buf.should eq(ref_bm)
          end
          if SIMD::CPU.avx512?
            dst_buf = Slice(Int8).new(n, 0x77_i8)
            CompilerMatrixKernels.direct_i8_bit_mask_ops_avx512(dst_buf, a, b)
            dst_buf.should eq(ref_bm)
          end
        {% end %}

        # any_match and all_match across all-false, single-hit (0, mid, n-1), and all-true patterns
        patterns = [{a, b}]
        if n > 0
          all_hi = Slice(Int8).new(n, 100_i8)
          all_lo = Slice(Int8).new(n, -100_i8)
          patterns << {all_hi, all_lo} # all-false for <=, all-true for >=
          patterns << {all_lo, all_hi} # all-true for <=, all-false for >=
          [0, n // 2, n - 1].uniq.each do |pos|
            p_x = Slice(Int8).new(n, 100_i8)
            p_y = Slice(Int8).new(n, -100_i8)
            p_x[pos] = -128_i8
            patterns << {p_x, p_y}
          end
        end

        patterns.each do |(px, py)|
          ref_any = CompilerMatrixKernels.i8_any_match(px, py, backend: SIMD::Backend::Scalar)
          ref_all = CompilerMatrixKernels.i8_all_match(px, py, backend: SIMD::Backend::Scalar)
          backends.each do |bk|
            CompilerMatrixKernels.i8_any_match(px, py, backend: bk).should eq(ref_any)
            CompilerMatrixKernels.i8_all_match(px, py, backend: bk).should eq(ref_all)
          end
          {% if flag?(:x86_64) %}
            if SIMD::CPU.sse41?
              CompilerMatrixKernels.direct_i8_any_match_sse41(px, py).should eq(ref_any)
              CompilerMatrixKernels.direct_i8_all_match_sse41(px, py).should eq(ref_all)
            end
            if SIMD::CPU.avx512?
              CompilerMatrixKernels.direct_i8_any_match_avx512(px, py).should eq(ref_any)
              CompilerMatrixKernels.direct_i8_all_match_avx512(px, py).should eq(ref_all)
            end
          {% end %}
        end
      end
    end

    it "covers Int16 narrowing stores (store_sat to Int8/UInt8 and store_trunc to Int8)" do
      backends = MatrixHelpers.supported_family_backends

      MatrixHelpers::SWEEP_LENGTHS.each do |n|
        a = MatrixHelpers.gen_i16(n, 0)
        b = MatrixHelpers.gen_i16(n, 4)

        ref_sat_i8 = Slice(Int8).new(n)
        ref_trunc_i8 = Slice(Int8).new(n)
        ref_sat_u8 = Bytes.new(n)
        CompilerMatrixKernels.i16_store_sat_i8(ref_sat_i8, a, b, backend: SIMD::Backend::Scalar)
        CompilerMatrixKernels.i16_store_trunc_i8(ref_trunc_i8, a, backend: SIMD::Backend::Scalar)
        CompilerMatrixKernels.i16_store_sat_u8(ref_sat_u8, a, backend: SIMD::Backend::Scalar)

        backends.each do |bk|
          o1 = Slice(Int8).new(n)
          o2 = Slice(Int8).new(n)
          o3 = Bytes.new(n)
          CompilerMatrixKernels.i16_store_sat_i8(o1, a, b, backend: bk)
          CompilerMatrixKernels.i16_store_trunc_i8(o2, a, backend: bk)
          CompilerMatrixKernels.i16_store_sat_u8(o3, a, backend: bk)
          o1.should eq(ref_sat_i8)
          o2.should eq(ref_trunc_i8)
          o3.should eq(ref_sat_u8)
        end

        {% if flag?(:x86_64) %}
          o1 = Slice(Int8).new(n)
          o2 = Slice(Int8).new(n)
          o3 = Bytes.new(n)
          CompilerMatrixKernels.direct_i16_store_sat_i8_ref(o1, a, b)
          CompilerMatrixKernels.direct_i16_store_trunc_i8_ref(o2, a)
          CompilerMatrixKernels.direct_i16_store_sat_u8_ref(o3, a)
          o1.should eq(ref_sat_i8)
          o2.should eq(ref_trunc_i8)
          o3.should eq(ref_sat_u8)

          if SIMD::CPU.supported?(SIMD::Backend::SSE2)
            CompilerMatrixKernels.direct_i16_store_sat_i8_sse2(o1, a, b)
            CompilerMatrixKernels.direct_i16_store_trunc_i8_sse2(o2, a)
            CompilerMatrixKernels.direct_i16_store_sat_u8_sse2(o3, a)
            o1.should eq(ref_sat_i8)
            o2.should eq(ref_trunc_i8)
            o3.should eq(ref_sat_u8)
          end
          if SIMD::CPU.sse41?
            CompilerMatrixKernels.direct_i16_store_sat_i8_sse41(o1, a, b)
            CompilerMatrixKernels.direct_i16_store_trunc_i8_sse41(o2, a)
            CompilerMatrixKernels.direct_i16_store_sat_u8_sse41(o3, a)
            o1.should eq(ref_sat_i8)
            o2.should eq(ref_trunc_i8)
            o3.should eq(ref_sat_u8)
          end
          if SIMD::CPU.supported?(SIMD::Backend::AVX2)
            CompilerMatrixKernels.direct_i16_store_sat_i8_avx2(o1, a, b)
            CompilerMatrixKernels.direct_i16_store_trunc_i8_avx2(o2, a)
            CompilerMatrixKernels.direct_i16_store_sat_u8_avx2(o3, a)
            o1.should eq(ref_sat_i8)
            o2.should eq(ref_trunc_i8)
            o3.should eq(ref_sat_u8)
          end
          if SIMD::CPU.avx512?
            CompilerMatrixKernels.direct_i16_store_sat_i8_avx512(o1, a, b)
            CompilerMatrixKernels.direct_i16_store_trunc_i8_avx512(o2, a)
            CompilerMatrixKernels.direct_i16_store_sat_u8_avx512(o3, a)
            o1.should eq(ref_sat_i8)
            o2.should eq(ref_trunc_i8)
            o3.should eq(ref_sat_u8)
          end
        {% end %}
      end
    end

    it "covers UInt16 add_sat/sub_sat/avg_round and Int16/Int32 byte_swap on :sse41 and :avx512" do
      backends = MatrixHelpers.supported_family_backends

      MatrixHelpers::SWEEP_LENGTHS.each do |n|
        u1 = MatrixHelpers.gen_u16(n, 0)
        u2 = MatrixHelpers.gen_u16(n, 2)
        u3 = MatrixHelpers.gen_u16(n, 5)
        ref_u16 = Slice(UInt16).new(n)
        CompilerMatrixKernels.u16_sat_avg(ref_u16, u1, u2, u3, backend: SIMD::Backend::Scalar)
        backends.each do |bk|
          dst_buf = Slice(UInt16).new(n)
          CompilerMatrixKernels.u16_sat_avg(dst_buf, u1, u2, u3, backend: bk)
          dst_buf.should eq(ref_u16)
        end

        s16 = MatrixHelpers.gen_i16(n, 1)
        ref_s16 = Slice(Int16).new(n)
        CompilerMatrixKernels.i16_bswap(ref_s16, s16, backend: SIMD::Backend::Scalar)

        s32 = MatrixHelpers.gen_i32(n, 2)
        ref_s32 = Slice(Int32).new(n)
        CompilerMatrixKernels.i32_bswap(ref_s32, s32, backend: SIMD::Backend::Scalar)

        {% if flag?(:x86_64) %}
          if SIMD::CPU.sse41?
            dst_buf = Slice(UInt16).new(n)
            CompilerMatrixKernels.direct_u16_sat_avg_sse41(dst_buf, u1, u2, u3)
            dst_buf.should eq(ref_u16)
          end
          if SIMD::CPU.avx512?
            out_u = Slice(UInt16).new(n)
            CompilerMatrixKernels.direct_u16_sat_avg_avx512(out_u, u1, u2, u3)
            out_u.should eq(ref_u16)

            out_16 = Slice(Int16).new(n)
            CompilerMatrixKernels.direct_i16_bswap_avx512(out_16, s16)
            out_16.should eq(ref_s16)

            out_32 = Slice(Int32).new(n)
            CompilerMatrixKernels.direct_i32_bswap_avx512(out_32, s32)
            out_32.should eq(ref_s32)
          end
        {% end %}
      end
    end

    {% if flag?(:x86_64) %}
      it "covers direct :sse41 integer and float runtime sweep" do
        next unless SIMD::CPU.sse41?

        MatrixHelpers::SWEEP_LENGTHS.each do |n|
          i1 = MatrixHelpers.gen_i32(n, 0)
          i2 = MatrixHelpers.gen_i32(n, 3)
          CompilerMatrixKernels.sse41_i32_any_sse41(i1, i2, -50000, 50000).should eq(
            CompilerMatrixKernels.sse41_i32_any_ref(i1, i2, -50000, 50000)
          )
          CompilerMatrixKernels.sse41_i32_all_sse41(i1, i2, -50000, 50000).should eq(
            CompilerMatrixKernels.sse41_i32_all_ref(i1, i2, -50000, 50000)
          )
          CompilerMatrixKernels.sse41_i32_first_sse41(i1, i2, -50000, 50000).should eq(
            CompilerMatrixKernels.sse41_i32_first_ref(i1, i2, -50000, 50000)
          )
          CompilerMatrixKernels.sse41_i32_arith_bit_sse41(i1, i2).should eq(
            CompilerMatrixKernels.sse41_i32_arith_bit_ref(i1, i2)
          )

          f32a = MatrixHelpers.gen_f32(n, 0, include_specials: false)
          f32b = MatrixHelpers.gen_f32(n, 2, include_specials: false)
          MatrixHelpers.same_bits?(
            CompilerMatrixKernels.sse41_f32_dot_sse41(f32a, f32b),
            CompilerMatrixKernels.sse41_f32_dot_ref(f32a, f32b)
          ).should be_true
          CompilerMatrixKernels.sse41_f32_all_sse41(f32a, f32b).should eq(
            CompilerMatrixKernels.sse41_f32_all_ref(f32a, f32b)
          )

          f64a = MatrixHelpers.gen_f64(n, 0)
          f64b = MatrixHelpers.gen_f64(n, 4)
          CompilerMatrixKernels.sse41_f64_any_sse41(f64a, f64b).should eq(
            CompilerMatrixKernels.sse41_f64_any_ref(f64a, f64b)
          )
          CompilerMatrixKernels.sse41_f64_first_sse41(f64a, f64b).should eq(
            CompilerMatrixKernels.sse41_f64_first_ref(f64a, f64b)
          )
          CompilerMatrixKernels.sse41_f64_count_sse41(f64a, f64b).should eq(
            CompilerMatrixKernels.sse41_f64_count_ref(f64a, f64b)
          )
        end
      end
    {% end %}
  end

  describe "Section 1B: Float FMA & AVX-512 opmask reload (direct_k1 == false)" do
    it "covers Float64 neg_mul_add_float, Float32 neg_mul_add_float, and Float64 mul_sub_float with FMA gates" do
      backends = MatrixHelpers.supported_family_backends

      MatrixHelpers::SWEEP_LENGTHS.each do |n|
        x64 = MatrixHelpers.gen_f64(n, 0)
        y64 = MatrixHelpers.gen_f64(n, 2)
        z64 = MatrixHelpers.gen_f64(n, 5)

        ref64 = Slice(Float64).new(n)
        CompilerMatrixKernels.f64_neg_mul_add(ref64, x64, y64, z64, backend: SIMD::Backend::Scalar)
        backends.each do |bk|
          dst_buf = Slice(Float64).new(n)
          CompilerMatrixKernels.f64_neg_mul_add(dst_buf, x64, y64, z64, backend: bk)
          MatrixHelpers.same_slice?(dst_buf, ref64).should be_true
        end

        {% if flag?(:x86_64) %}
          ref_direct = Slice(Float64).new(n)
          CompilerMatrixKernels.direct_f64_neg_mul_add_ref(ref_direct, x64, y64, z64)
          MatrixHelpers.same_slice?(ref_direct, ref64).should be_true

          if SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma?
            dst_buf = Slice(Float64).new(n)
            CompilerMatrixKernels.direct_f64_neg_mul_add_avx2(dst_buf, x64, y64, z64)
            MatrixHelpers.same_slice?(dst_buf, ref64).should be_true
          end

          if SIMD::CPU.avx512? && SIMD::CPU.fma?
            out64 = Slice(Float64).new(n)
            CompilerMatrixKernels.direct_f64_neg_mul_add_avx512(out64, x64, y64, z64)
            MatrixHelpers.same_slice?(out64, ref64).should be_true

            x32 = MatrixHelpers.gen_f32(n, 0)
            y32 = MatrixHelpers.gen_f32(n, 2)
            z32 = MatrixHelpers.gen_f32(n, 5)
            ref32 = Slice(Float32).new(n)
            out32 = Slice(Float32).new(n)
            CompilerMatrixKernels.f32_neg_mul_add_ref(ref32, x32, y32, z32)
            CompilerMatrixKernels.f32_neg_mul_add_avx512(out32, x32, y32, z32)
            MatrixHelpers.same_slice?(out32, ref32).should be_true

            ref_ms = Slice(Float64).new(n)
            out_ms = Slice(Float64).new(n)
            CompilerMatrixKernels.f64_mul_sub_ref(ref_ms, x64, y64, z64)
            CompilerMatrixKernels.f64_mul_sub_avx512(out_ms, x64, y64, z64)
            MatrixHelpers.same_slice?(out_ms, ref_ms).should be_true
          end
        {% end %}
      end
    end

    {% if flag?(:x86_64) %}
      it "verifies Float32 and Float64 direct_k1 == false runtime parity on AVX-512" do
        next unless SIMD::CPU.avx512?

        MatrixHelpers::SWEEP_LENGTHS.each do |n|
          # Float32: mixed, all-false, first-lane, last-lane (in the tail when n is not a block multiple)
          f32_cases = [{MatrixHelpers.gen_f32(n, 0), MatrixHelpers.gen_f32(n, 3)}]
          if n > 0
            f32_cases << {Slice(Float32).new(n, 5.0_f32), Slice(Float32).new(n, 1.0_f32)}
            [0, n - 1].uniq.each do |pos|
              xs = Slice(Float32).new(n, 5.0_f32)
              ys = Slice(Float32).new(n, 1.0_f32)
              xs[pos] = 0.5_f32
              ys[pos] = 2.0_f32
              f32_cases << {xs, ys}
            end
          end

          f32_cases.each do |(xs, ys)|
            CompilerMatrixKernels.dk1_false_f32_any_match_avx512(xs, ys, 0.0_f32).should eq(
              CompilerMatrixKernels.dk1_false_f32_any_match_ref(xs, ys, 0.0_f32)
            )
            CompilerMatrixKernels.dk1_false_f32_all_match_avx512(xs, ys, 0.0_f32).should eq(
              CompilerMatrixKernels.dk1_false_f32_all_match_ref(xs, ys, 0.0_f32)
            )
            CompilerMatrixKernels.dk1_false_f32_first_match_avx512(xs, ys, 0.0_f32).should eq(
              CompilerMatrixKernels.dk1_false_f32_first_match_ref(xs, ys, 0.0_f32)
            )
          end

          # Float64: mixed, all-false, first-lane, last-lane
          f64_cases = [{MatrixHelpers.gen_f64(n, 0), MatrixHelpers.gen_f64(n, 3)}]
          if n > 0
            f64_cases << {Slice(Float64).new(n, 5.0_f64), Slice(Float64).new(n, 1.0_f64)}
            [0, n - 1].uniq.each do |pos|
              xs = Slice(Float64).new(n, 5.0_f64)
              ys = Slice(Float64).new(n, 1.0_f64)
              xs[pos] = 0.5_f64
              ys[pos] = 2.0_f64
              f64_cases << {xs, ys}
            end
          end

          f64_cases.each do |(xs, ys)|
            CompilerMatrixKernels.dk1_false_f64_any_match_avx512(xs, ys, 0.0_f64).should eq(
              CompilerMatrixKernels.dk1_false_f64_any_match_ref(xs, ys, 0.0_f64)
            )
            CompilerMatrixKernels.dk1_false_f64_all_match_avx512(xs, ys, 0.0_f64).should eq(
              CompilerMatrixKernels.dk1_false_f64_all_match_ref(xs, ys, 0.0_f64)
            )
            CompilerMatrixKernels.dk1_false_f64_first_match_avx512(xs, ys, 0.0_f64).should eq(
              CompilerMatrixKernels.dk1_false_f64_first_match_ref(xs, ys, 0.0_f64)
            )
          end
        end
      end

      if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
        it "emits vpmovd2m and vpmovq2m for Float32/Float64 direct_k1 == false via --emit asm" do
          code, asm_text, _, stderr = MatrixTraceProbe.run_emit_asm("direct_k1_false", <<-CR)
            module DirectK1Probe
              SIMD::KernelCompiler.compile_float :probe_f32, :avx512,
                params: {input: Slice(Float32), src_b: Slice(Float32), lo: Float32},
                element_type: Float32, masked_tail: 1 do
                x = load(:input)
                y = load(:src_b)
                any_match(mask_and(cmp_lt_float(x, y), cmp_gt_float(x, :lo)))
              end

              SIMD::KernelCompiler.compile_float :probe_f64, :avx512,
                params: {input: Slice(Float64), src_b: Slice(Float64), lo: Float64},
                element_type: Float64, masked_tail: 1 do
                x = load(:input)
                y = load(:src_b)
                any_match(mask_and(cmp_lt_float(x, y), cmp_gt_float(x, :lo)))
              end
            end

            a32 = Slice(Float32).new(16, 1.0_f32)
            b32 = Slice(Float32).new(16, 2.0_f32)
            a64 = Slice(Float64).new(8, 1.0_f64)
            b64 = Slice(Float64).new(8, 2.0_f64)
            puts DirectK1Probe.probe_f32(a32, b32, 0.0_f32)
            puts DirectK1Probe.probe_f64(a64, b64, 0.0_f64)
          CR
          code.should eq(0), "emit asm failed: #{stderr}"
          asm_text.should match(/vpmovd2m/)
          asm_text.should match(/vpmovq2m/)
        end
      end
    {% end %}
  end

  describe "Section 1C: Zero-coverage lowering branches" do
    {% if flag?(:x86_64) %}
      it "verifies masked_tail: 2 and masked_tail: 3 across lengths 0..65 (int & float)" do
        next unless SIMD::CPU.avx512?

        (0..65).each do |n|
          i1 = MatrixHelpers.gen_i32(n, 0)
          i2 = MatrixHelpers.gen_i32(n, 3)
          ref_i = Slice(Int32).new(n)
          out_i = Slice(Int32).new(n)
          CompilerMatrixKernels.mt2_i32_ref(ref_i, i1, i2)
          CompilerMatrixKernels.mt2_i32_avx512(out_i, i1, i2)
          out_i.should eq(ref_i)

          CompilerMatrixKernels.mt3_i32_avx512(i1, -100000, 100000).should eq(
            CompilerMatrixKernels.mt3_i32_ref(i1, -100000, 100000)
          )

          f1 = MatrixHelpers.gen_f32(n, 0)
          f2 = MatrixHelpers.gen_f32(n, 2)
          ref_f = Slice(Float32).new(n)
          out_f = Slice(Float32).new(n)
          CompilerMatrixKernels.mt2_f32_ref(ref_f, f1, f2)
          CompilerMatrixKernels.mt2_f32_avx512(out_f, f1, f2)
          MatrixHelpers.same_slice?(out_f, ref_f).should be_true

          d1 = MatrixHelpers.gen_f64(n, 0, include_specials: false)
          MatrixHelpers.same_bits?(
            CompilerMatrixKernels.mt3_f64_avx512(d1),
            CompilerMatrixKernels.mt3_f64_ref(d1)
          ).should be_true
        end
      end

      it "verifies dot_bias_vec = false runtime parity on AVX2" do
        next unless SIMD::CPU.supported?(SIMD::Backend::AVX2)

        (0..65).each do |n|
          a = MatrixHelpers.gen_i16(n, 0)
          b = MatrixHelpers.gen_i16(n, 1)
          c = MatrixHelpers.gen_i16(n, 2)
          d = MatrixHelpers.gen_i16(n, 3)
          got = CompilerMatrixKernels.dot_bias_false_avx2(a, b, c, d, 1_i16, -2_i16, 3_i16, -4_i16, 5_i16, -6_i16, 7_i16, -8_i16, 9_i16, -10_i16)
          ref = CompilerMatrixKernels.dot_bias_false_ref(a, b, c, d, 1_i16, -2_i16, 3_i16, -4_i16, 5_i16, -6_i16, 7_i16, -8_i16, 9_i16, -10_i16)
          got.should eq(ref)
        end
      end

      it "verifies dynamic unroll = 2 and unroll = 1 runtime parity (sum_wrap and VNNI)" do
        if SIMD::CPU.supported?(SIMD::Backend::AVX2)
          (0..131).each do |n|
            a = MatrixHelpers.gen_u32(n, 0)
            b = MatrixHelpers.gen_u32(n, 1)
            c = MatrixHelpers.gen_u32(n, 2)
            d = MatrixHelpers.gen_u32(n, 3)

            CompilerMatrixKernels.sum_unroll2_avx2(a, b, 1_u32, 2_u32, 3_u32, 4_u32, 5_u32, 6_u32, 7_u32, 8_u32, 9_u32, 10_u32).should eq(
              CompilerMatrixKernels.sum_unroll2_ref(a, b, 1_u32, 2_u32, 3_u32, 4_u32, 5_u32, 6_u32, 7_u32, 8_u32, 9_u32, 10_u32)
            )
            CompilerMatrixKernels.sum_unroll1_avx2(a, b, c, d, 1_u32, 2_u32, 3_u32, 4_u32, 5_u32, 6_u32, 7_u32, 8_u32, 9_u32, 10_u32).should eq(
              CompilerMatrixKernels.sum_unroll1_ref(a, b, c, d, 1_u32, 2_u32, 3_u32, 4_u32, 5_u32, 6_u32, 7_u32, 8_u32, 9_u32, 10_u32)
            )
          end
        end

        if SIMD::CPU.avx_vnni?
          (0..131).each do |n|
            a = MatrixHelpers.gen_u8(n, 0)
            b = MatrixHelpers.gen_i8(n, 1)
            c = MatrixHelpers.gen_u8(n, 2)

            CompilerMatrixKernels.vnni_unroll2_avx2(a, b, 1_u8, 2_u8, 3_u8, 4_u8, 5_u8, 6_u8, 7_u8, 8_u8, 9_u8).should eq(
              CompilerMatrixKernels.vnni_unroll2_ref(a, b, 1_u8, 2_u8, 3_u8, 4_u8, 5_u8, 6_u8, 7_u8, 8_u8, 9_u8)
            )
            CompilerMatrixKernels.vnni_unroll1_avx2(a, b, c, 1_u8, 2_u8, 3_u8, 4_u8, 5_u8, 6_u8, 7_u8, 8_u8, 9_u8, 10_u8).should eq(
              CompilerMatrixKernels.vnni_unroll1_ref(a, b, c, 1_u8, 2_u8, 3_u8, 4_u8, 5_u8, 6_u8, 7_u8, 8_u8, 9_u8, 10_u8)
            )
          end
        end
      end

      if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
        it "verifies dot_bias_vec = false, dynamic unroll 2/1, and baseline 32-reg AVX-512 traces in one batched probe" do
          code, stdout, stderr = MatrixTraceProbe.run_trace("batched_positive_traces", <<-CR)
            module BatchedTraceKernels
              SIMD::KernelCompiler.compile :tr_dot_bias_false, :avx2, trace: true,
                params: {
                  input: Slice(Int16), src_b: Slice(Int16), src_c: Slice(Int16), src_d: Slice(Int16),
                  p0: Int16, p1: Int16, p2: Int16, p3: Int16, p4: Int16,
                  p5: Int16, p6: Int16, p7: Int16, p8: Int16, p9: Int16,
                }, element_type: Int16 do
                a = load(:input)
                b = load(:src_b)
                c = load(:src_c)
                d = load(:src_d)
                u0 = add_wrap(a, :p0)
                u1 = add_wrap(u0, :p1)
                u2 = add_wrap(u1, :p2)
                u3 = add_wrap(u2, :p3)
                u4 = add_wrap(u3, :p4)
                v0 = add_wrap(b, :p5)
                v1 = add_wrap(v0, :p6)
                v2 = add_wrap(v1, :p7)
                v3 = add_wrap(v2, :p8)
                v4 = add_wrap(v3, :p9)
                p = add_wrap(u4, c)
                q = add_wrap(v4, d)
                dot_widen(p, q)
              end

              SIMD::KernelCompiler.compile :tr_sum_unroll2, :avx2, trace: true,
                params: {
                  input: Slice(UInt32), src_b: Slice(UInt32),
                  p0: UInt32, p1: UInt32, p2: UInt32, p3: UInt32, p4: UInt32,
                  p5: UInt32, p6: UInt32, p7: UInt32, p8: UInt32, p9: UInt32,
                }, element_type: UInt32 do
                a = load(:input)
                b = load(:src_b)
                t0 = add_wrap(a, b)
                t1 = add_wrap(t0, :p0)
                t2 = add_wrap(t1, :p1)
                t3 = add_wrap(t2, :p2)
                t4 = add_wrap(t3, :p3)
                t5 = add_wrap(t4, :p4)
                t6 = add_wrap(t5, :p5)
                t7 = add_wrap(t6, :p6)
                t8 = add_wrap(t7, :p7)
                t9 = add_wrap(t8, :p8)
                t10 = add_wrap(t9, :p9)
                sum_wrap(t10)
              end

              SIMD::KernelCompiler.compile :tr_sum_unroll1, :avx2, trace: true,
                params: {
                  input: Slice(UInt32), src_b: Slice(UInt32), src_c: Slice(UInt32), src_d: Slice(UInt32),
                  p0: UInt32, p1: UInt32, p2: UInt32, p3: UInt32, p4: UInt32,
                  p5: UInt32, p6: UInt32, p7: UInt32, p8: UInt32, p9: UInt32,
                }, element_type: UInt32 do
                a = load(:input)
                b = load(:src_b)
                c = load(:src_c)
                d = load(:src_d)
                t0 = add_wrap(a, :p0)
                t1 = add_wrap(t0, :p1)
                t2 = add_wrap(t1, :p2)
                t3 = add_wrap(t2, :p3)
                t4 = add_wrap(t3, :p4)
                t5 = add_wrap(t4, :p5)
                t6 = add_wrap(t5, :p6)
                t7 = add_wrap(t6, :p7)
                t8 = add_wrap(t7, :p8)
                t9 = add_wrap(t8, :p9)
                s1 = add_wrap(t9, b)
                s2 = add_wrap(s1, c)
                s3 = add_wrap(s2, d)
                sum_wrap(s3)
              end

              SIMD::KernelCompiler.compile :tr_vnni_unroll2, :avx2, vnni: true, trace: true,
                params: {
                  input: Bytes, src_b: Slice(Int8),
                  p0: UInt8, p1: UInt8, p2: UInt8, p3: UInt8, p4: UInt8,
                  p5: UInt8, p6: UInt8, p7: UInt8, p8: UInt8,
                }, element_type: UInt8 do
                a = load(:input)
                b = load(:src_b)
                u0 = add_wrap(a, :p0)
                u1 = add_wrap(u0, :p1)
                u2 = add_wrap(u1, :p2)
                u3 = add_wrap(u2, :p3)
                u4 = add_wrap(u3, :p4)
                u5 = add_wrap(u4, :p5)
                u6 = add_wrap(u5, :p6)
                u7 = add_wrap(u6, :p7)
                u8 = add_wrap(u7, :p8)
                dot_widen(u8, b)
              end

              SIMD::KernelCompiler.compile :tr_vnni_unroll1, :avx2, vnni: true, trace: true,
                params: {
                  input: Bytes, src_b: Slice(Int8), src_c: Bytes,
                  p0: UInt8, p1: UInt8, p2: UInt8, p3: UInt8, p4: UInt8,
                  p5: UInt8, p6: UInt8, p7: UInt8, p8: UInt8, p9: UInt8,
                }, element_type: UInt8 do
                a = load(:input)
                b = load(:src_b)
                c = load(:src_c)
                u0 = add_wrap(a, :p0)
                u1 = add_wrap(u0, :p1)
                u2 = add_wrap(u1, :p2)
                u3 = add_wrap(u2, :p3)
                u4 = add_wrap(u3, :p4)
                u5 = add_wrap(u4, :p5)
                u6 = add_wrap(u5, :p6)
                u7 = add_wrap(u6, :p7)
                u8 = add_wrap(u7, :p8)
                u9 = add_wrap(u8, :p9)
                u10 = add_wrap(u9, c)
                dot_widen(u10, b)
              end

              # Baseline 32-reg high-pressure integer :avx512 kernel (succeeds without SIMD_TEST_AVX512_REGISTERS=16)
              SIMD::KernelCompiler.compile :tr_avx512_high_reg, :avx512, trace: true,
                params: {
                  dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32), src_c: Slice(UInt32), src_d: Slice(UInt32),
                  p0: UInt32, p1: UInt32, p2: UInt32, p3: UInt32, p4: UInt32, p5: UInt32, p6: UInt32,
                  p7: UInt32, p8: UInt32, p9: UInt32, p10: UInt32, p11: UInt32, p12: UInt32, p13: UInt32,
                }, element_type: UInt32 do
                a = load(:input)
                b = load(:src_b)
                c = load(:src_c)
                d = load(:src_d)
                t0 = add_wrap(a, :p0)
                t1 = add_wrap(t0, :p1)
                t2 = add_wrap(t1, :p2)
                t3 = add_wrap(t2, :p3)
                t4 = add_wrap(t3, :p4)
                t5 = add_wrap(t4, :p5)
                t6 = add_wrap(t5, :p6)
                t7 = add_wrap(t6, :p7)
                t8 = add_wrap(t7, :p8)
                t9 = add_wrap(t8, :p9)
                t10 = add_wrap(t9, :p10)
                t11 = add_wrap(t10, :p11)
                t12 = add_wrap(t11, :p12)
                t13 = add_wrap(t12, :p13)
                s1 = add_wrap(t13, b)
                s2 = add_wrap(s1, c)
                s3 = add_wrap(s2, d)
                store(:dst, s3)
              end
            end
          CR
          code.should eq(0), "batched trace probe failed:\n#{stderr}"
          combined = "#{stdout}\n#{stderr}"
          combined.should contain("dot_widen sign-fix lowering")
          combined.should contain("unroll 2 sum accumulators")
          combined.should contain("unroll 1 sum accumulators")
          combined.should contain("unroll 2 vnni dword accumulators")
          combined.should contain("unroll 1 vnni dword accumulators")
          combined.should match(/(%?)zmm(1[6-9]|2\d|3[01])\b/)
        end

        it "enforces SIMD_TEST_AVX512_REGISTERS=16 register cap on integer :avx512 kernels" do
          # Exact 16-register boundary kernel: 14 hoisted scalar params + 2 live vector inputs = 16 vector regs (%zmm0..%zmm15)
          med_src = <<-CR
            module Avx512Reg16Med
              SIMD::KernelCompiler.compile :med_avx512, :avx512, trace: true,
                params: {
                  dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32),
                  p0: UInt32, p1: UInt32, p2: UInt32, p3: UInt32, p4: UInt32, p5: UInt32, p6: UInt32,
                  p7: UInt32, p8: UInt32, p9: UInt32, p10: UInt32, p11: UInt32, p12: UInt32, p13: UInt32,
                }, element_type: UInt32, masked_tail: 1 do
                a = load(:input)
                b = load(:src_b)
                t0 = add_wrap(a, :p0)
                t1 = add_wrap(t0, :p1)
                t2 = add_wrap(t1, :p2)
                t3 = add_wrap(t2, :p3)
                t4 = add_wrap(t3, :p4)
                t5 = add_wrap(t4, :p5)
                t6 = add_wrap(t5, :p6)
                t7 = add_wrap(t6, :p7)
                t8 = add_wrap(t7, :p8)
                t9 = add_wrap(t8, :p9)
                t10 = add_wrap(t9, :p10)
                t11 = add_wrap(t10, :p11)
                t12 = add_wrap(t11, :p12)
                t13 = add_wrap(t12, :p13)
                store(:dst, add_wrap(t13, b))
              end

              SIMD::KernelCompiler.compile :med_ref, :sse2, scalar_only: true,
                params: {
                  dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32),
                  p0: UInt32, p1: UInt32, p2: UInt32, p3: UInt32, p4: UInt32, p5: UInt32, p6: UInt32,
                  p7: UInt32, p8: UInt32, p9: UInt32, p10: UInt32, p11: UInt32, p12: UInt32, p13: UInt32,
                }, element_type: UInt32 do
                a = load(:input)
                b = load(:src_b)
                t0 = add_wrap(a, :p0)
                t1 = add_wrap(t0, :p1)
                t2 = add_wrap(t1, :p2)
                t3 = add_wrap(t2, :p3)
                t4 = add_wrap(t3, :p4)
                t5 = add_wrap(t4, :p5)
                t6 = add_wrap(t5, :p6)
                t7 = add_wrap(t6, :p7)
                t8 = add_wrap(t7, :p8)
                t9 = add_wrap(t8, :p9)
                t10 = add_wrap(t9, :p10)
                t11 = add_wrap(t10, :p11)
                t12 = add_wrap(t11, :p12)
                t13 = add_wrap(t12, :p13)
                store(:dst, add_wrap(t13, b))
              end
            end

            (0..65).each do |n|
              a = Slice(UInt32).new(n) { |i| (i * 17 + 3).to_u32 }
              b = Slice(UInt32).new(n) { |i| (i * 31 + 7).to_u32 }
              got = Slice(UInt32).new(n)
              ref = Slice(UInt32).new(n)
              Avx512Reg16Med.med_avx512(got, a, b, 1_u32, 2_u32, 3_u32, 4_u32, 5_u32, 6_u32, 7_u32, 8_u32, 9_u32, 10_u32, 11_u32, 12_u32, 13_u32, 14_u32)
              Avx512Reg16Med.med_ref(ref, a, b, 1_u32, 2_u32, 3_u32, 4_u32, 5_u32, 6_u32, 7_u32, 8_u32, 9_u32, 10_u32, 11_u32, 12_u32, 13_u32, 14_u32)
              raise "mismatch at n=\#{n}" unless got == ref
            end
          CR

          if SIMD::CPU.avx512?
            b_code, b_out, b_err, r_code, r_out = MatrixTraceProbe.run_binary(
              "avx512_reg16_med",
              med_src,
              {"SIMD_TEST_AVX512_REGISTERS" => "16"}
            )
            b_code.should eq(0), "med reg16 build failed: #{b_err}"
            med_trace = "#{b_out}\n#{b_err}"
            med_trace.should contain("%zmm15")
            med_trace.should_not match(/(%?)zmm(1[6-9]|2\d|3[01])\b/)
            r_code.should eq(0), "med reg16 runtime failed: #{r_out}"
          else
            c1, o1, e1 = MatrixTraceProbe.run_trace(
              "avx512_reg16_med",
              med_src,
              {"SIMD_TEST_AVX512_REGISTERS" => "16"}
            )
            c1.should eq(0), "med reg16 trace failed: #{e1}"
            med_trace = "#{o1}\n#{e1}"
            med_trace.should contain("%zmm15")
            med_trace.should_not match(/(%?)zmm(1[6-9]|2\d|3[01])\b/)
          end

          # High-pressure kernel (>16 regs) fails with unsupported register pressure under SIMD_TEST_AVX512_REGISTERS=16
          c2, _, e2 = MatrixTraceProbe.run_trace(
            "avx512_reg16_high_fail",
            <<-CR,
              module Avx512Reg16High
                SIMD::KernelCompiler.compile :high_avx512, :avx512,
                  params: {
                    dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32), src_c: Slice(UInt32), src_d: Slice(UInt32),
                    p0: UInt32, p1: UInt32, p2: UInt32, p3: UInt32, p4: UInt32, p5: UInt32, p6: UInt32,
                    p7: UInt32, p8: UInt32, p9: UInt32, p10: UInt32, p11: UInt32, p12: UInt32, p13: UInt32,
                  }, element_type: UInt32 do
                  a = load(:input)
                  b = load(:src_b)
                  c = load(:src_c)
                  d = load(:src_d)
                  t0 = add_wrap(a, :p0)
                  t1 = add_wrap(t0, :p1)
                  t2 = add_wrap(t1, :p2)
                  t3 = add_wrap(t2, :p3)
                  t4 = add_wrap(t3, :p4)
                  t5 = add_wrap(t4, :p5)
                  t6 = add_wrap(t5, :p6)
                  t7 = add_wrap(t6, :p7)
                  t8 = add_wrap(t7, :p8)
                  t9 = add_wrap(t8, :p9)
                  t10 = add_wrap(t9, :p10)
                  t11 = add_wrap(t10, :p11)
                  t12 = add_wrap(t11, :p12)
                  t13 = add_wrap(t12, :p13)
                  s1 = add_wrap(t13, b)
                  s2 = add_wrap(s1, c)
                  s3 = add_wrap(s2, d)
                  store(:dst, s3)
                end
              end
            CR
            {"SIMD_TEST_AVX512_REGISTERS" => "16"}
          )
          c2.should_not eq(0)
          e2.should contain("unsupported register pressure")
        end
      end
    {% end %}
  end
end
