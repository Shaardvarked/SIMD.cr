require "./spec-helper"
require "../src/SIMD/compiler"

module Test::ARM64::NEON::Kernels
  macro define_suite(isa_mode, is_scalar, suffix)
    # 1. Arithmetic, abs, neg, scalar params, and float literals
    SIMD::Kernel::Compiler.compile_float :arith_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), scale: Float32},
      element_type: Float32 do
      a = load(:input)
      b = load(:src_b)
      s = add_float(a, b)
      d = sub_float(a, b)
      p = mul_float(s, :scale)
      q = div_float(p, add_float(abs_float(d), 1.5_f32))
      r = neg_float(q)
      store(:dst, r)
    end

    SIMD::Kernel::Compiler.compile_float :arith_f64_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), scale: Float64},
      element_type: Float64 do
      a = load(:input)
      b = load(:src_b)
      s = add_float(a, b)
      d = sub_float(a, b)
      p = mul_float(s, :scale)
      q = div_float(p, add_float(abs_float(d), 1.5_f64))
      r = neg_float(q)
      store(:dst, r)
    end

    # 2. FMA (mul_add_float, mul_sub_float, neg_mul_add_float) + aliased operands
    SIMD::Kernel::Compiler.compile_float :fma_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)},
      element_type: Float32 do
      a = load(:input)
      b = load(:src_b)
      c = load(:src_c)
      t1 = mul_add_float(a, b, c)
      t2 = mul_sub_float(a, b, a)
      t3 = neg_mul_add_float(t1, b, t2)
      store(:dst, t3)
    end

    SIMD::Kernel::Compiler.compile_float :fma_f64_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)},
      element_type: Float64 do
      a = load(:input)
      b = load(:src_b)
      c = load(:src_c)
      t1 = mul_add_float(a, b, c)
      t2 = mul_sub_float(a, b, a)
      t3 = neg_mul_add_float(t1, b, t2)
      store(:dst, t3)
    end

    # 3. min_float / max_float (bit-exact NaN and signed-zero semantics)
    SIMD::Kernel::Compiler.compile_float :min_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)},
      element_type: Float32 do
      a = load(:input)
      b = load(:src_b)
      store(:dst, min_float(a, b))
    end

    SIMD::Kernel::Compiler.compile_float :max_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)},
      element_type: Float32 do
      a = load(:input)
      b = load(:src_b)
      store(:dst, max_float(a, b))
    end

    SIMD::Kernel::Compiler.compile_float :min_f64_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64)},
      element_type: Float64 do
      a = load(:input)
      b = load(:src_b)
      store(:dst, min_float(a, b))
    end

    SIMD::Kernel::Compiler.compile_float :max_f64_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64)},
      element_type: Float64 do
      a = load(:input)
      b = load(:src_b)
      store(:dst, max_float(a, b))
    end

    # 4. sqrt_float and rsqrt_float
    SIMD::Kernel::Compiler.compile_float :sqrt_rsqrt_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float32), input: Slice(Float32)},
      element_type: Float32 do
      a = load(:input)
      s = sqrt_float(a)
      r = rsqrt_float(a)
      store(:dst, add_float(s, r))
    end

    SIMD::Kernel::Compiler.compile_float :sqrt_rsqrt_f64_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float64), input: Slice(Float64)},
      element_type: Float64 do
      a = load(:input)
      s = sqrt_float(a)
      r = rsqrt_float(a)
      store(:dst, add_float(s, r))
    end

    # 5. Rounding ops (round, floor, ceil, trunc)
    SIMD::Kernel::Compiler.compile_float :round_ops_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float32), input: Slice(Float32)},
      element_type: Float32 do
      a = load(:input)
      r1 = round_float(a)
      r2 = floor_float(a)
      r3 = ceil_float(a)
      r4 = trunc_float(a)
      store(:dst, add_float(add_float(r1, r2), add_float(r3, r4)))
    end

    SIMD::Kernel::Compiler.compile_float :round_ops_f64_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float64), input: Slice(Float64)},
      element_type: Float64 do
      a = load(:input)
      r1 = round_float(a)
      r2 = floor_float(a)
      r3 = ceil_float(a)
      r4 = trunc_float(a)
      store(:dst, add_float(add_float(r1, r2), add_float(r3, r4)))
    end

    # 6. Comparisons, mask ops, and choose
    SIMD::Kernel::Compiler.compile_float :cmp_choose_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)},
      element_type: Float32 do
      a = load(:input)
      b = load(:src_b)
      m1 = cmp_lt_float(a, b)
      m2 = cmp_ge_float(a, 0.0_f32)
      m3 = cmp_ne_float(a, b)
      m4 = cmp_eq_float(b, 0.0_f32)
      comb = mask_xor(mask_and(m1, m2), mask_or(m3, mask_not(m4)))
      store(:dst, choose(comb, a, b))
    end

    SIMD::Kernel::Compiler.compile_float :cmp_choose_f64_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64)},
      element_type: Float64 do
      a = load(:input)
      b = load(:src_b)
      m1 = cmp_le_float(a, b)
      m2 = cmp_gt_float(a, 0.0_f64)
      m3 = cmp_ne_float(a, b)
      comb = mask_or(mask_and(m1, m2), mask_not(m3))
      store(:dst, choose(comb, a, b))
    end

    # 7. Converting loads (Int32, Int16, UInt16, UInt8 -> Float32; Float32, Int32 -> Float64)
    SIMD::Kernel::Compiler.compile_float :cvt_loads_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float32), input: Slice(Int32), src_i16: Slice(Int16), src_u16: Slice(UInt16), src_u8: Bytes},
      element_type: Float32 do
      a = load(:input)
      b = load(:src_i16)
      c = load(:src_u16)
      d = load(:src_u8)
      store(:dst, add_float(add_float(a, b), add_float(c, d)))
    end

    SIMD::Kernel::Compiler.compile_float :cvt_loads_f64_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float64), input: Slice(Float32), src_i32: Slice(Int32)},
      element_type: Float64 do
      a = load(:input)
      b = load(:src_i32)
      store(:dst, add_float(a, b))
    end

    # 8. Converting stores (store_trunc, store_round, store_sat; including zero-user-param Float64 -> Int32)
    SIMD::Kernel::Compiler.compile_float :store_trunc_f32_i32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Int32), input: Slice(Float32)},
      element_type: Float32 do
      a = load(:input)
      store_trunc(:dst, a)
    end

    SIMD::Kernel::Compiler.compile_float :store_round_f32_i32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Int32), input: Slice(Float32)},
      element_type: Float32 do
      a = load(:input)
      store_round(:dst, a)
    end

    SIMD::Kernel::Compiler.compile_float :store_trunc_f64_i32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Int32), input: Slice(Float64)},
      element_type: Float64 do
      a = load(:input)
      store_trunc(:dst, a)
    end

    SIMD::Kernel::Compiler.compile_float :store_round_f64_i32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Int32), input: Slice(Float64)},
      element_type: Float64 do
      a = load(:input)
      store_round(:dst, a)
    end

    SIMD::Kernel::Compiler.compile_float :store_round_f64_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Float32), input: Slice(Float64)},
      element_type: Float64 do
      a = load(:input)
      store_round(:dst, a)
    end

    SIMD::Kernel::Compiler.compile_float :store_sat_u8_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Bytes, input: Slice(Float32)},
      element_type: Float32 do
      a = load(:input)
      store_sat(:dst, a)
    end

    SIMD::Kernel::Compiler.compile_float :store_sat_i16_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Int16), input: Slice(Float32)},
      element_type: Float32 do
      a = load(:input)
      store_sat(:dst, a)
    end

    # Direct :param converting stores (store_trunc, store_round, store_sat)
    SIMD::Kernel::Compiler.compile_float :store_trunc_param_f32_i32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Int32), input: Slice(Float32), scale: Float32},
      element_type: Float32 do
      store_trunc(:dst, :scale)
    end

    SIMD::Kernel::Compiler.compile_float :store_round_param_f32_i32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Int32), input: Slice(Float32), scale: Float32},
      element_type: Float32 do
      store_round(:dst, :scale)
    end

    SIMD::Kernel::Compiler.compile_float :store_sat_param_u8_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Bytes, input: Slice(Float32), scale: Float32},
      element_type: Float32 do
      store_sat(:dst, :scale)
    end

    SIMD::Kernel::Compiler.compile_float :store_sat_param_i16_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {dst: Slice(Int16), input: Slice(Float32), scale: Float32},
      element_type: Float32 do
      store_sat(:dst, :scale)
    end

    # 9. 128-byte deterministic sum_float and dot_float
    SIMD::Kernel::Compiler.compile_float :sum_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {input: Slice(Float32)},
      element_type: Float32 do
      x = load(:input)
      sum_float(x)
    end

    SIMD::Kernel::Compiler.compile_float :dot_f64_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {input: Slice(Float64), src_b: Slice(Float64)},
      element_type: Float64 do
      x = load(:input)
      dot_float(x, :src_b)
    end

    # Memory-accumulator (acc_mode == "memory") sum_float kernel:
    # 16 hoisted params + >8 live values exceed 32 - 8 = 24 regs in register-acc mode.
    SIMD::Kernel::Compiler.compile_float :sum_mem_acc_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {
        input: Slice(Float32),
        src_b: Slice(Float32),
        src_c: Slice(Float32),
        p0: Float32, p1: Float32, p2: Float32, p3: Float32,
        p4: Float32, p5: Float32, p6: Float32, p7: Float32,
        p8: Float32, p9: Float32, p10: Float32, p11: Float32,
        p12: Float32, p13: Float32, p14: Float32, p15: Float32,
      },
      element_type: Float32 do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      v0 = mul_add_float(x, :p0, :p1)
      v1 = mul_add_float(y, :p2, :p3)
      v2 = mul_add_float(z, :p4, :p5)
      v3 = add_float(mul_float(x, :p6), mul_float(y, :p7))
      v4 = sub_float(mul_float(y, :p8), mul_float(z, :p9))
      v5 = add_float(mul_float(z, :p10), mul_float(x, :p11))
      v6 = min_float(v0, v1)
      v7 = max_float(v2, v3)
      v8 = mul_add_float(v4, :p12, v5)
      v9 = mul_sub_float(v6, :p13, v7)
      v10 = neg_mul_add_float(v8, :p14, v9)
      v11 = add_float(add_float(v0, v1), add_float(v2, v3))
      v12 = add_float(add_float(v4, v5), add_float(v10, :p15))
      sum_float(add_float(v11, v12))
    end

    # 10. Early-exit and count reductions (any_match, all_match, first_match, count_match)
    SIMD::Kernel::Compiler.compile_float :any_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {input: Slice(Float32), limit: Float32},
      element_type: Float32 do
      x = load(:input)
      any_match(cmp_gt_float(x, :limit))
    end

    SIMD::Kernel::Compiler.compile_float :all_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {input: Slice(Float32), limit: Float32},
      element_type: Float32 do
      x = load(:input)
      all_match(cmp_ge_float(x, :limit))
    end

    SIMD::Kernel::Compiler.compile_float :first_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {input: Slice(Float32), limit: Float32},
      element_type: Float32 do
      x = load(:input)
      first_match(cmp_gt_float(x, :limit))
    end

    SIMD::Kernel::Compiler.compile_float :count_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {input: Slice(Float32), limit: Float32},
      element_type: Float32 do
      x = load(:input)
      count_match(cmp_gt_float(x, :limit))
    end

    SIMD::Kernel::Compiler.compile_float :first_f64_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {input: Slice(Float64), limit: Float64},
      element_type: Float64 do
      x = load(:input)
      first_match(cmp_gt_float(x, :limit))
    end

    SIMD::Kernel::Compiler.compile_float :any_f64_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {input: Slice(Float64), limit: Float64},
      element_type: Float64 do
      x = load(:input)
      any_match(cmp_gt_float(x, :limit))
    end

    SIMD::Kernel::Compiler.compile_float :all_f64_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {input: Slice(Float64), limit: Float64},
      element_type: Float64 do
      x = load(:input)
      all_match(cmp_ge_float(x, :limit))
    end

    SIMD::Kernel::Compiler.compile_float :count_f64_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {input: Slice(Float64), limit: Float64},
      element_type: Float64 do
      x = load(:input)
      count_match(cmp_gt_float(x, :limit))
    end

    # 11. High-pressure (>24 live registers) graph triggering v8..v15 callee-saved clobbers
    SIMD::Kernel::Compiler.compile_float :high_pressure_f32_{{suffix.id}}, isa: {{isa_mode}}, scalar_only: {{is_scalar}},
      params: {
        dst: Slice(Float32),
        input: Slice(Float32),
        src_b: Slice(Float32),
        src_c: Slice(Float32),
        p0: Float32, p1: Float32, p2: Float32, p3: Float32,
        p4: Float32, p5: Float32, p6: Float32, p7: Float32,
        p8: Float32, p9: Float32, p10: Float32, p11: Float32,
        p12: Float32, p13: Float32, p14: Float32, p15: Float32,
      },
      element_type: Float32 do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      v0 = mul_add_float(x, :p0, :p1)
      v1 = mul_add_float(y, :p2, :p3)
      v2 = mul_add_float(z, :p4, :p5)
      v3 = add_float(mul_float(x, :p6), mul_float(y, :p7))
      v4 = sub_float(mul_float(y, :p8), mul_float(z, :p9))
      v5 = add_float(mul_float(z, :p10), mul_float(x, :p11))
      v6 = min_float(v0, v1)
      v7 = max_float(v2, v3)
      v8 = mul_add_float(v4, :p12, v5)
      v9 = mul_sub_float(v6, :p13, v7)
      v10 = neg_mul_add_float(v8, :p14, v9)
      v11 = add_float(add_float(v0, v1), add_float(v2, v3))
      v12 = add_float(add_float(v4, v5), add_float(v10, :p15))
      store(:dst, add_float(v11, v12))
    end
  end

  define_suite(:neon, true, :scalar)
  {% if flag?(:aarch64) %}
    define_suite(:neon, false, :neon)
  {% end %}
end

private def float_bits_eq?(a : Float32, b : Float32) : Bool
  return true if a.nan? && b.nan?
  a.unsafe_as(UInt32) == b.unsafe_as(UInt32)
end

private def float_bits_eq?(a : Float64, b : Float64) : Bool
  return true if a.nan? && b.nan?
  a.unsafe_as(UInt64) == b.unsafe_as(UInt64)
end

describe "ARM64 NEON float kernel compiler" do
  {% if flag?(:aarch64) %}
    it "matches scalar bit-for-bit on Float32 & Float64 arithmetic, FMA, sqrt/rsqrt, rounding, and cmp/choose" do
      [0, 1, 7, 16, 31, 32, 33, 64, 71].each do |n|
        a32 = Slice(Float32).new(n) { |i| (i % 9 == 0) ? -(i.to_f32 * 0.375_f32) : (i.to_f32 * 0.25_f32 + 0.5_f32) }
        b32 = Slice(Float32).new(n) { |i| (i % 5 == 0) ? 0.0_f32 : (i.to_f32 * 0.5_f32 - 3.25_f32) }
        c32 = Slice(Float32).new(n) { |i| (i.to_f32 - 10.0_f32) * 0.125_f32 }
        pos32 = Slice(Float32).new(n) { |i| (i + 1).to_f32 * 0.75_f32 }

        d_neon = Slice(Float32).new(n, 0.0_f32)
        d_scal = Slice(Float32).new(n, 0.0_f32)

        Test::ARM64::NEON::Kernels.arith_f32_neon(d_neon, a32, b32, 2.25_f32)
        Test::ARM64::NEON::Kernels.arith_f32_scalar(d_scal, a32, b32, 2.25_f32)
        n.times { |i| float_bits_eq?(d_neon[i], d_scal[i]).should be_true }

        Test::ARM64::NEON::Kernels.fma_f32_neon(d_neon, a32, b32, c32)
        Test::ARM64::NEON::Kernels.fma_f32_scalar(d_scal, a32, b32, c32)
        n.times { |i| float_bits_eq?(d_neon[i], d_scal[i]).should be_true }

        Test::ARM64::NEON::Kernels.sqrt_rsqrt_f32_neon(d_neon, pos32)
        Test::ARM64::NEON::Kernels.sqrt_rsqrt_f32_scalar(d_scal, pos32)
        n.times { |i| float_bits_eq?(d_neon[i], d_scal[i]).should be_true }

        Test::ARM64::NEON::Kernels.round_ops_f32_neon(d_neon, a32)
        Test::ARM64::NEON::Kernels.round_ops_f32_scalar(d_scal, a32)
        n.times { |i| float_bits_eq?(d_neon[i], d_scal[i]).should be_true }

        Test::ARM64::NEON::Kernels.cmp_choose_f32_neon(d_neon, a32, b32)
        Test::ARM64::NEON::Kernels.cmp_choose_f32_scalar(d_scal, a32, b32)
        n.times { |i| float_bits_eq?(d_neon[i], d_scal[i]).should be_true }

        a64 = Slice(Float64).new(n) { |i| (i % 7 == 0) ? -(i.to_f64 * 0.375) : (i.to_f64 * 0.25 + 0.5) }
        b64 = Slice(Float64).new(n) { |i| (i % 4 == 0) ? 0.0 : (i.to_f64 * 0.5 - 3.25) }
        c64 = Slice(Float64).new(n) { |i| (i.to_f64 - 10.0) * 0.125 }
        pos64 = Slice(Float64).new(n) { |i| (i + 1).to_f64 * 0.75 }

        d64_neon = Slice(Float64).new(n, 0.0)
        d64_scal = Slice(Float64).new(n, 0.0)

        Test::ARM64::NEON::Kernels.arith_f64_neon(d64_neon, a64, b64, 2.25)
        Test::ARM64::NEON::Kernels.arith_f64_scalar(d64_scal, a64, b64, 2.25)
        n.times { |i| float_bits_eq?(d64_neon[i], d64_scal[i]).should be_true }

        Test::ARM64::NEON::Kernels.fma_f64_neon(d64_neon, a64, b64, c64)
        Test::ARM64::NEON::Kernels.fma_f64_scalar(d64_scal, a64, b64, c64)
        n.times { |i| float_bits_eq?(d64_neon[i], d64_scal[i]).should be_true }

        Test::ARM64::NEON::Kernels.sqrt_rsqrt_f64_neon(d64_neon, pos64)
        Test::ARM64::NEON::Kernels.sqrt_rsqrt_f64_scalar(d64_scal, pos64)
        n.times { |i| float_bits_eq?(d64_neon[i], d64_scal[i]).should be_true }

        Test::ARM64::NEON::Kernels.round_ops_f64_neon(d64_neon, a64)
        Test::ARM64::NEON::Kernels.round_ops_f64_scalar(d64_scal, a64)
        n.times { |i| float_bits_eq?(d64_neon[i], d64_scal[i]).should be_true }

        Test::ARM64::NEON::Kernels.cmp_choose_f64_neon(d64_neon, a64, b64)
        Test::ARM64::NEON::Kernels.cmp_choose_f64_scalar(d64_scal, a64, b64)
        n.times { |i| float_bits_eq?(d64_neon[i], d64_scal[i]).should be_true }
      end
    end

    it "matches scalar min_float / max_float on NaN and signed-zero pairs" do
      n = 67
      specials32 = [0.0_f32, -0.0_f32, Float32::NAN, 1.0_f32, -1.0_f32, Float32::INFINITY, -Float32::INFINITY]
      a32 = Slice(Float32).new(n) { |i| specials32[i % specials32.size] }
      b32 = Slice(Float32).new(n) { |i| specials32[(i // specials32.size + i) % specials32.size] }
      dn = Slice(Float32).new(n, 0.0_f32)
      ds = Slice(Float32).new(n, 0.0_f32)

      Test::ARM64::NEON::Kernels.min_f32_neon(dn, a32, b32)
      Test::ARM64::NEON::Kernels.min_f32_scalar(ds, a32, b32)
      n.times { |i| float_bits_eq?(dn[i], ds[i]).should be_true }

      Test::ARM64::NEON::Kernels.max_f32_neon(dn, a32, b32)
      Test::ARM64::NEON::Kernels.max_f32_scalar(ds, a32, b32)
      n.times { |i| float_bits_eq?(dn[i], ds[i]).should be_true }

      specials64 = [0.0, -0.0, Float64::NAN, 1.0, -1.0, Float64::INFINITY, -Float64::INFINITY]
      a64 = Slice(Float64).new(n) { |i| specials64[i % specials64.size] }
      b64 = Slice(Float64).new(n) { |i| specials64[(i // specials64.size + i) % specials64.size] }
      dn64 = Slice(Float64).new(n, 0.0)
      ds64 = Slice(Float64).new(n, 0.0)

      Test::ARM64::NEON::Kernels.min_f64_neon(dn64, a64, b64)
      Test::ARM64::NEON::Kernels.min_f64_scalar(ds64, a64, b64)
      n.times { |i| float_bits_eq?(dn64[i], ds64[i]).should be_true }

      Test::ARM64::NEON::Kernels.max_f64_neon(dn64, a64, b64)
      Test::ARM64::NEON::Kernels.max_f64_scalar(ds64, a64, b64)
      n.times { |i| float_bits_eq?(dn64[i], ds64[i]).should be_true }
    end

    it "matches scalar on converting loads and store_trunc / store_round / store_sat" do
      n = 71
      i32s = Slice(Int32).new(n) { |i| (i - 35) * 1000 }
      i16s = Slice(Int16).new(n) { |i| ((i - 35) * 200).to_i16 }
      u16s = Slice(UInt16).new(n) { |i| (i * 900).to_u16 }
      u8s = Bytes.new(n) { |i| ((i * 7) & 0xff).to_u8 }
      f32_out_n = Slice(Float32).new(n, 0.0_f32)
      f32_out_s = Slice(Float32).new(n, 0.0_f32)

      Test::ARM64::NEON::Kernels.cvt_loads_f32_neon(f32_out_n, i32s, i16s, u16s, u8s)
      Test::ARM64::NEON::Kernels.cvt_loads_f32_scalar(f32_out_s, i32s, i16s, u16s, u8s)
      n.times { |i| float_bits_eq?(f32_out_n[i], f32_out_s[i]).should be_true }

      f32_src = Slice(Float32).new(n) { |i| (i - 30).to_f32 * 1.5_f32 }
      f64_out_n = Slice(Float64).new(n, 0.0)
      f64_out_s = Slice(Float64).new(n, 0.0)
      Test::ARM64::NEON::Kernels.cvt_loads_f64_neon(f64_out_n, f32_src, i32s)
      Test::ARM64::NEON::Kernels.cvt_loads_f64_scalar(f64_out_s, f32_src, i32s)
      n.times { |i| float_bits_eq?(f64_out_n[i], f64_out_s[i]).should be_true }

      edge32 = [0.0_f32, -0.0_f32, 2.5_f32, 3.5_f32, -2.5_f32, -3.5_f32, 255.4_f32, 300.0_f32, -10.0_f32,
                32767.0_f32, -32768.0_f32, 40000.0_f32, -40000.0_f32, -2147483648.0_f32, 2147483648.0_f32,
                Float32::NAN, Float32::INFINITY, -Float32::INFINITY]
      in32 = Slice(Float32).new(n) { |i| edge32[i % edge32.size] }
      i32_n = Slice(Int32).new(n, 0)
      i32_s = Slice(Int32).new(n, 0)

      Test::ARM64::NEON::Kernels.store_trunc_f32_i32_neon(i32_n, in32)
      Test::ARM64::NEON::Kernels.store_trunc_f32_i32_scalar(i32_s, in32)
      i32_n.should eq(i32_s)

      Test::ARM64::NEON::Kernels.store_round_f32_i32_neon(i32_n, in32)
      Test::ARM64::NEON::Kernels.store_round_f32_i32_scalar(i32_s, in32)
      i32_n.should eq(i32_s)

      u8_n = Bytes.new(n, 0_u8)
      u8_s = Bytes.new(n, 0_u8)
      Test::ARM64::NEON::Kernels.store_sat_u8_neon(u8_n, in32)
      Test::ARM64::NEON::Kernels.store_sat_u8_scalar(u8_s, in32)
      u8_n.should eq(u8_s)

      i16_n = Slice(Int16).new(n, 0_i16)
      i16_s = Slice(Int16).new(n, 0_i16)
      Test::ARM64::NEON::Kernels.store_sat_i16_neon(i16_n, in32)
      Test::ARM64::NEON::Kernels.store_sat_i16_scalar(i16_s, in32)
      i16_n.should eq(i16_s)

      edge64 = [0.0, -0.0, 2.5, 3.5, -2.5, -3.5, -2147483648.0, -2147483648.9, -2147483649.0,
                2147483647.0, 2147483647.4, 2147483647.6, 2147483648.0, Float64::NAN, Float64::INFINITY]
      in64 = Slice(Float64).new(n) { |i| edge64[i % edge64.size] }

      Test::ARM64::NEON::Kernels.store_trunc_f64_i32_neon(i32_n, in64)
      Test::ARM64::NEON::Kernels.store_trunc_f64_i32_scalar(i32_s, in64)
      i32_n.should eq(i32_s)

      Test::ARM64::NEON::Kernels.store_round_f64_i32_neon(i32_n, in64)
      Test::ARM64::NEON::Kernels.store_round_f64_i32_scalar(i32_s, in64)
      i32_n.should eq(i32_s)

      Test::ARM64::NEON::Kernels.store_round_f64_f32_neon(f32_out_n, in64)
      Test::ARM64::NEON::Kernels.store_round_f64_f32_scalar(f32_out_s, in64)
      n.times { |i| float_bits_eq?(f32_out_n[i], f32_out_s[i]).should be_true }

      # Direct :param converting stores
      [2.5_f32, 3.5_f32, -2.5_f32, 300.0_f32, Float32::NAN].each do |scale|
        Test::ARM64::NEON::Kernels.store_trunc_param_f32_i32_neon(i32_n, in32, scale)
        Test::ARM64::NEON::Kernels.store_trunc_param_f32_i32_scalar(i32_s, in32, scale)
        i32_n.should eq(i32_s)

        Test::ARM64::NEON::Kernels.store_round_param_f32_i32_neon(i32_n, in32, scale)
        Test::ARM64::NEON::Kernels.store_round_param_f32_i32_scalar(i32_s, in32, scale)
        i32_n.should eq(i32_s)

        Test::ARM64::NEON::Kernels.store_sat_param_u8_neon(u8_n, in32, scale)
        Test::ARM64::NEON::Kernels.store_sat_param_u8_scalar(u8_s, in32, scale)
        u8_n.should eq(u8_s)

        Test::ARM64::NEON::Kernels.store_sat_param_i16_neon(i16_n, in32, scale)
        Test::ARM64::NEON::Kernels.store_sat_param_i16_scalar(i16_s, in32, scale)
        i16_n.should eq(i16_s)
      end
    end

    it "returns the first matching index in every vector, later block and scalar tail" do
      x32 = Slice(Float32).new(73, 0.0_f32)
      x64 = Slice(Float64).new(73, 0.0)
      Test::ARM64::NEON::Kernels.first_f32_neon(x32, 0.0_f32).should be_nil
      Test::ARM64::NEON::Kernels.first_f64_neon(x64, 0.0).should be_nil

      # Leave later matches in place so the first matching lane must win.
      (x32.size - 1).downto(0) do |i|
        x32[i] = 1.0_f32
        x64[i] = 1.0
        Test::ARM64::NEON::Kernels.first_f32_neon(x32, 0.0_f32).should eq(i)
        Test::ARM64::NEON::Kernels.first_f64_neon(x64, 0.0).should eq(i)
      end
    end

    it "advances aliased sources and destination independently across blocks and a tail" do
      data = Slice(Float32).new(73) { |i| i.to_f32 - 31.0_f32 }
      expected = Slice(Float32).new(data.size)
      Test::ARM64::NEON::Kernels.arith_f32_scalar(expected, data, data, 0.75_f32)
      Test::ARM64::NEON::Kernels.arith_f32_neon(data, data, data, 0.75_f32)
      data.should eq(expected)
    end

    it "matches scalar on 128-byte sum_float/dot_float, reductions, and high-pressure >24-reg graphs" do
      n = 73
      a32 = Slice(Float32).new(n) { |i| (i - 20).to_f32 * 0.5_f32 }
      b32 = Slice(Float32).new(n) { |i| (i % 11).to_f32 - 5.0_f32 }
      c32 = Slice(Float32).new(n) { |i| (i % 7).to_f32 * 0.25_f32 }
      a64 = Slice(Float64).new(n) { |i| (i - 20).to_f64 * 0.5 }
      b64 = Slice(Float64).new(n) { |i| (i % 11).to_f64 - 5.0 }

      float_bits_eq?(
        Test::ARM64::NEON::Kernels.sum_f32_neon(a32),
        Test::ARM64::NEON::Kernels.sum_f32_scalar(a32)
      ).should be_true

      float_bits_eq?(
        Test::ARM64::NEON::Kernels.dot_f64_neon(a64, b64),
        Test::ARM64::NEON::Kernels.dot_f64_scalar(a64, b64)
      ).should be_true

      Test::ARM64::NEON::Kernels.any_f32_neon(a32, 10.0_f32).should eq(Test::ARM64::NEON::Kernels.any_f32_scalar(a32, 10.0_f32))
      Test::ARM64::NEON::Kernels.any_f32_neon(a32, 1000.0_f32).should eq(Test::ARM64::NEON::Kernels.any_f32_scalar(a32, 1000.0_f32))
      Test::ARM64::NEON::Kernels.all_f32_neon(a32, -100.0_f32).should eq(Test::ARM64::NEON::Kernels.all_f32_scalar(a32, -100.0_f32))
      Test::ARM64::NEON::Kernels.all_f32_neon(a32, 0.0_f32).should eq(Test::ARM64::NEON::Kernels.all_f32_scalar(a32, 0.0_f32))
      Test::ARM64::NEON::Kernels.first_f32_neon(a32, 5.0_f32).should eq(Test::ARM64::NEON::Kernels.first_f32_scalar(a32, 5.0_f32))
      Test::ARM64::NEON::Kernels.first_f32_neon(a32, 1000.0_f32).should eq(Test::ARM64::NEON::Kernels.first_f32_scalar(a32, 1000.0_f32))
      Test::ARM64::NEON::Kernels.count_f32_neon(a32, 0.0_f32).should eq(Test::ARM64::NEON::Kernels.count_f32_scalar(a32, 0.0_f32))
      Test::ARM64::NEON::Kernels.any_f64_neon(a64, 10.0).should eq(Test::ARM64::NEON::Kernels.any_f64_scalar(a64, 10.0))
      Test::ARM64::NEON::Kernels.any_f64_neon(a64, 1000.0).should eq(Test::ARM64::NEON::Kernels.any_f64_scalar(a64, 1000.0))
      Test::ARM64::NEON::Kernels.all_f64_neon(a64, -100.0).should eq(Test::ARM64::NEON::Kernels.all_f64_scalar(a64, -100.0))
      Test::ARM64::NEON::Kernels.all_f64_neon(a64, 0.0).should eq(Test::ARM64::NEON::Kernels.all_f64_scalar(a64, 0.0))
      Test::ARM64::NEON::Kernels.first_f64_neon(a64, 5.0).should eq(Test::ARM64::NEON::Kernels.first_f64_scalar(a64, 5.0))
      Test::ARM64::NEON::Kernels.count_f64_neon(a64, 0.0).should eq(Test::ARM64::NEON::Kernels.count_f64_scalar(a64, 0.0))

      float_bits_eq?(
        Test::ARM64::NEON::Kernels.sum_mem_acc_f32_neon(
          a32, b32, c32,
          1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32,
          5.0_f32, 6.0_f32, 7.0_f32, 8.0_f32,
          9.0_f32, 10.0_f32, 11.0_f32, 12.0_f32,
          13.0_f32, 14.0_f32, 15.0_f32, 16.0_f32
        ),
        Test::ARM64::NEON::Kernels.sum_mem_acc_f32_scalar(
          a32, b32, c32,
          1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32,
          5.0_f32, 6.0_f32, 7.0_f32, 8.0_f32,
          9.0_f32, 10.0_f32, 11.0_f32, 12.0_f32,
          13.0_f32, 14.0_f32, 15.0_f32, 16.0_f32
        )
      ).should be_true

      dn = Slice(Float32).new(n, 0.0_f32)
      ds = Slice(Float32).new(n, 0.0_f32)
      Test::ARM64::NEON::Kernels.high_pressure_f32_neon(
        dn, a32, b32, c32,
        1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32,
        5.0_f32, 6.0_f32, 7.0_f32, 8.0_f32,
        9.0_f32, 10.0_f32, 11.0_f32, 12.0_f32,
        13.0_f32, 14.0_f32, 15.0_f32, 16.0_f32
      )
      Test::ARM64::NEON::Kernels.high_pressure_f32_scalar(
        ds, a32, b32, c32,
        1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32,
        5.0_f32, 6.0_f32, 7.0_f32, 8.0_f32,
        9.0_f32, 10.0_f32, 11.0_f32, 12.0_f32,
        13.0_f32, 14.0_f32, 15.0_f32, 16.0_f32
      )
      n.times { |i| float_bits_eq?(dn[i], ds[i]).should be_true }
    end
  {% else %}
    it "runs the :neon scalar_only projection on non-AArch64 hosts" do
      n = 37
      a32 = Slice(Float32).new(n) { |i| (i - 10).to_f32 * 0.5_f32 }
      b32 = Slice(Float32).new(n) { |i| (i % 7).to_f32 - 3.0_f32 }
      c32 = Slice(Float32).new(n) { |i| i.to_f32 * 0.25_f32 }
      dst = Slice(Float32).new(n, 0.0_f32)

      Test::ARM64::NEON::Kernels.arith_f32_scalar(dst, a32, b32, 2.0_f32)
      Test::ARM64::NEON::Kernels.fma_f32_scalar(dst, a32, b32, c32)
      Test::ARM64::NEON::Kernels.sum_f32_scalar(a32).should be_close(a32.sum, 1e-4_f32)
      Test::ARM64::NEON::Kernels.any_f32_scalar(a32, 5.0_f32).should be_true
      Test::ARM64::NEON::Kernels.all_f32_scalar(a32, -100.0_f32).should be_true
      Test::ARM64::NEON::Kernels.first_f32_scalar(a32, 5.0_f32).should eq(21)
      Test::ARM64::NEON::Kernels.count_f32_scalar(a32, 0.0_f32).should eq(26)

      i32_dst = Slice(Int32).new(n, 0)
      in64 = Slice(Float64).new(n) { |i| i == 0 ? Float64::NAN : (i - 5).to_f64 * 1.5 }
      Test::ARM64::NEON::Kernels.store_trunc_f64_i32_scalar(i32_dst, in64)
      i32_dst[0].should eq(Int32::MIN)
      i32_dst[1].should eq(-6)

      a64 = Slice(Float64).new(n) { |i| (i - 10).to_f64 * 0.5 }
      Test::ARM64::NEON::Kernels.any_f64_scalar(a64, 5.0).should be_true
      Test::ARM64::NEON::Kernels.all_f64_scalar(a64, -100.0).should be_true

      Test::ARM64::NEON::Kernels.store_trunc_param_f32_i32_scalar(i32_dst, a32, 3.75_f32)
      i32_dst[0].should eq(3)
      Test::ARM64::NEON::Kernels.store_round_param_f32_i32_scalar(i32_dst, a32, 2.5_f32)
      i32_dst[0].should eq(2)
      u8_dst = Bytes.new(n, 0_u8)
      Test::ARM64::NEON::Kernels.store_sat_param_u8_scalar(u8_dst, a32, 300.0_f32)
      u8_dst[0].should eq(255_u8)
      i16_dst = Slice(Int16).new(n, 0_i16)
      Test::ARM64::NEON::Kernels.store_sat_param_i16_scalar(i16_dst, a32, -40000.0_f32)
      i16_dst[0].should eq(Int16::MIN)

      mem_sum = Test::ARM64::NEON::Kernels.sum_mem_acc_f32_scalar(
        a32, b32, c32,
        1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32,
        5.0_f32, 6.0_f32, 7.0_f32, 8.0_f32,
        9.0_f32, 10.0_f32, 11.0_f32, 12.0_f32,
        13.0_f32, 14.0_f32, 15.0_f32, 16.0_f32
      )
      mem_sum.finite?.should be_true
    end
  {% end %}
end
