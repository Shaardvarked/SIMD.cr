require "./spec-helper"
require "../src/SIMD/compiler"
require "file_utils"

module Test::Signed64::Probe
  REPO_ROOT  = File.expand_path("..", __DIR__)
  SRC_PATH   = File.join(REPO_ROOT, "src")
  BASE_CPATH = `crystal env CRYSTAL_PATH`.strip

  def self.compile_fail(tag : String, body : String) : {Int32, String}
    tmp = ENV["TMPDIR"]? || Dir.tempdir
    FileUtils.mkdir_p(tmp)
    path = File.join(tmp, "bit_ops_i64_probe_#{tag}_#{Process.pid}_#{Random.rand(100_000)}.cr")
    out_bin = "#{path}.bin"
    File.write(path, "require \"SIMD/compiler\"\n#{body}\n")
    env = {
      "CRYSTAL_PATH" => "#{SRC_PATH}#{Process::PATH_DELIMITER}#{BASE_CPATH}",
    }
    stderr = IO::Memory.new
    stdout = IO::Memory.new
    status = Process.run("crystal", ["build", "--no-codegen", "-o", out_bin, path], env: env, output: stdout, error: stderr)
    {status.exit_code, stderr.to_s + stdout.to_s}
  ensure
    File.delete?(path) if path
    File.delete?(out_bin) if out_bin
    File.delete?("#{out_bin}.exe") if out_bin
  end
end

module Test::Signed64::Kernels
  # ---- Families (with inferred and explicit element_type) ----

  # Int64 arithmetic + bitwise + literals + scalar params (inferred element_type)
  SIMD::Kernel::Compiler.compile_family :i64_arith_bit,
    params: {dst: Slice(Int64), input: Slice(Int64), src_b: Slice(Int64), k: Int64} do
    a = load(:input)
    b = load(:src_b)
    s = add_wrap(a, b)
    d = sub_wrap(s, :k)
    n = neg_wrap(d)
    ab = abs_wrap(n)
    x = bit_xor(bit_and(ab, 9223372036854775807_i64), bit_or(bit_not(a), bit_and_not(b, -1_i64)))
    store(:dst, x)
  end

  # UInt64 arithmetic + bitwise + literals + scalar params (inferred element_type)
  SIMD::Kernel::Compiler.compile_family :u64_arith_bit,
    params: {dst: Slice(UInt64), input: Slice(UInt64), src_b: Slice(UInt64), k: UInt64} do
    a = load(:input)
    b = load(:src_b)
    s = add_wrap(a, b)
    d = sub_wrap(s, :k)
    n = neg_wrap(d)
    x = bit_xor(bit_and(n, 18446744073709551615_u64), bit_or(bit_not(a), bit_and_not(b, 0_u64)))
    store(:dst, x)
  end

  # Int64 mul_wrap (both plain and dead-b reuse order)
  SIMD::Kernel::Compiler.compile_family :i64_mul,
    params: {dst: Slice(Int64), input: Slice(Int64), src_b: Slice(Int64)},
    element_type: Int64 do
    a = load(:input)
    b = load(:src_b)
    store(:dst, mul_wrap(a, b))
  end

  SIMD::Kernel::Compiler.compile_family :i64_mul_reuse_b,
    params: {dst: Slice(Int64), input: Slice(Int64), src_b: Slice(Int64)},
    element_type: Int64 do
    a = load(:input)
    b = load(:src_b)
    # Keep a live past mul_wrap so b dies first (tests SSE2 register reuse: [0])
    p = mul_wrap(a, b)
    store(:dst, add_wrap(p, a))
  end

  # UInt64 mul_wrap
  SIMD::Kernel::Compiler.compile_family :u64_mul,
    params: {dst: Slice(UInt64), input: Slice(UInt64), src_b: Slice(UInt64)},
    element_type: UInt64 do
    a = load(:input)
    b = load(:src_b)
    store(:dst, mul_wrap(a, b))
  end

  # Shifts: shl_const, shr_const (UInt64), sar_const (Int64)
  SIMD::Kernel::Compiler.compile_family :i64_shifts,
    params: {dst: Slice(Int64), input: Slice(Int64)},
    element_type: Int64 do
    a = load(:input)
    x = shl_const(a, 5)
    y = sar_const(a, 1)
    z = sar_const(a, 32)
    w = sar_const(a, 63)
    q = sar_const(a, 64)
    store(:dst, bit_xor(add_wrap(x, y), add_wrap(z, add_wrap(w, q))))
  end

  SIMD::Kernel::Compiler.compile_family :u64_shifts,
    params: {dst: Slice(UInt64), input: Slice(UInt64)},
    element_type: UInt64 do
    a = load(:input)
    x = shl_const(a, 7)
    y = shr_const(a, 1)
    z = shr_const(a, 32)
    w = shr_const(a, 63)
    q = shr_const(a, 64)
    store(:dst, bit_xor(add_wrap(x, y), add_wrap(z, add_wrap(w, q))))
  end

  # byte_swap and popcount
  SIMD::Kernel::Compiler.compile_family :i64_swap_pop,
    params: {dst: Slice(Int64), input: Slice(Int64)},
    element_type: Int64 do
    a = load(:input)
    store(:dst, add_wrap(byte_swap(a), popcount(a)))
  end

  SIMD::Kernel::Compiler.compile_family :u64_swap_pop,
    params: {dst: Slice(UInt64), input: Slice(UInt64)},
    element_type: UInt64 do
    a = load(:input)
    store(:dst, add_wrap(byte_swap(a), popcount(a)))
  end

  # Comparisons + choose: cmp_eq, cmp_gt_signed, cmp_lt_signed
  SIMD::Kernel::Compiler.compile_family :i64_cmp_choose,
    params: {dst: Slice(Int64), input: Slice(Int64), src_b: Slice(Int64), yes: Slice(Int64), no: Slice(Int64)},
    element_type: Int64 do
    a = load(:input)
    b = load(:src_b)
    m_eq = cmp_eq(a, b)
    m_gt = cmp_gt_signed(a, b)
    m_lt = cmp_lt_signed(a, b)
    m = mask_or(m_eq, mask_xor(m_gt, m_lt))
    # Also verify m_lt alone via choose
    r1 = choose(m_lt, :yes, :no)
    r2 = choose(m, r1, a)
    store(:dst, r2)
  end

  # Unsigned comparisons + choose (a stays live past cmp_lt_unsigned; see u64_cmp_lt_reuse_a)
  SIMD::Kernel::Compiler.compile_family :u64_cmp_choose,
    params: {dst: Slice(UInt64), input: Slice(UInt64), src_b: Slice(UInt64), yes: Slice(UInt64), no: Slice(UInt64)},
    element_type: UInt64 do
    a = load(:input)
    b = load(:src_b)
    m_eq = cmp_eq(a, b)
    m_lt = cmp_lt_unsigned(a, b)
    m_gt = cmp_gt_unsigned(a, b)
    r1 = choose(m_lt, :yes, :no)
    r2 = choose(mask_or(m_eq, m_gt), r1, b)
    store(:dst, r2)
  end

  # cmp_lt_unsigned where a dies at cmp_lt_unsigned and b stays live
  SIMD::Kernel::Compiler.compile_family :u64_cmp_lt_reuse_a,
    params: {dst: Slice(UInt64), input: Slice(UInt64), src_b: Slice(UInt64)},
    element_type: UInt64 do
    a = load(:input)
    b = load(:src_b)
    m = cmp_lt_unsigned(a, b)
    store(:dst, choose(m, b, 0_u64))
  end

  # Self-aliased UInt64 unsigned comparisons where x dies at the compare (d == x == y)
  SIMD::Kernel::Compiler.compile_family :u64_self_cmp_lt,
    params: {dst: Slice(UInt64), input: Slice(UInt64)},
    element_type: UInt64 do
    x = load(:input)
    store(:dst, choose(cmp_lt_unsigned(x, x), 1_u64, 0_u64))
  end

  SIMD::Kernel::Compiler.compile_family :u64_self_cmp_gt,
    params: {dst: Slice(UInt64), input: Slice(UInt64)},
    element_type: UInt64 do
    x = load(:input)
    store(:dst, choose(cmp_gt_unsigned(x, x), 1_u64, 0_u64))
  end

  SIMD::Kernel::Compiler.compile_family :u64_self_cmp_le,
    params: {dst: Slice(UInt64), input: Slice(UInt64)},
    element_type: UInt64 do
    x = load(:input)
    store(:dst, choose(cmp_le_unsigned(x, x), 1_u64, 0_u64))
  end

  SIMD::Kernel::Compiler.compile_family :u64_self_cmp_ge,
    params: {dst: Slice(UInt64), input: Slice(UInt64)},
    element_type: UInt64 do
    x = load(:input)
    store(:dst, choose(cmp_ge_unsigned(x, x), 1_u64, 0_u64))
  end

  # min_value, max_value, clamp_value
  SIMD::Kernel::Compiler.compile_family :i64_minmax_clamp,
    params: {dst: Slice(Int64), input: Slice(Int64), src_b: Slice(Int64), lo: Int64, hi: Int64},
    element_type: Int64 do
    a = load(:input)
    b = load(:src_b)
    mn = min_value(a, b)
    mx = max_value(a, b)
    cl = clamp_value(sub_wrap(mx, mn), :lo, :hi)
    store(:dst, cl)
  end

  SIMD::Kernel::Compiler.compile_family :u64_minmax_clamp,
    params: {dst: Slice(UInt64), input: Slice(UInt64), src_b: Slice(UInt64), lo: UInt64, hi: UInt64},
    element_type: UInt64 do
    a = load(:input)
    b = load(:src_b)
    mn = min_value(a, b)
    mx = max_value(a, b)
    cl = clamp_value(sub_wrap(mx, mn), :lo, :hi)
    store(:dst, cl)
  end

  # between + choose + match terminals (Int64 and UInt64)
  SIMD::Kernel::Compiler.compile_family :i64_between_count,
    params: {input: Slice(Int64), lo: Int64, hi: Int64},
    element_type: Int64 do
    a = load(:input)
    count_match(between(a, :lo, :hi))
  end

  SIMD::Kernel::Compiler.compile_family :u64_between_count,
    params: {input: Slice(UInt64), lo: UInt64, hi: UInt64},
    element_type: UInt64 do
    a = load(:input)
    count_match(between(a, :lo, :hi))
  end

  # UInt64 between where a bound is also used as a scalar param (tests the u32_u64_biased_bound split)
  SIMD::Kernel::Compiler.compile_family :u64_between_and_param,
    params: {dst: Slice(UInt64), input: Slice(UInt64), lo: UInt64, hi: UInt64},
    element_type: UInt64 do
    a = load(:input)
    m = between(a, :lo, :hi)
    store(:dst, choose(m, add_wrap(a, :lo), :hi))
  end

  SIMD::Kernel::Compiler.compile_family :i64_first_match,
    params: {input: Slice(Int64), lo: Int64, hi: Int64},
    element_type: Int64 do
    first_match(between(load(:input), :lo, :hi))
  end

  SIMD::Kernel::Compiler.compile_family :u64_any_match,
    params: {input: Slice(UInt64), lo: UInt64, hi: UInt64},
    element_type: UInt64 do
    any_match(between(load(:input), :lo, :hi))
  end

  SIMD::Kernel::Compiler.compile_family :i64_all_match,
    params: {input: Slice(Int64), lo: Int64, hi: Int64},
    element_type: Int64 do
    all_match(between(load(:input), :lo, :hi))
  end

  # Reductions: sum_wrap, min_reduce, max_reduce (Int64 and UInt64)
  SIMD::Kernel::Compiler.compile_family :i64_sum_wrap,
    params: {input: Slice(Int64)},
    element_type: Int64 do
    sum_wrap(load(:input))
  end

  SIMD::Kernel::Compiler.compile_family :u64_sum_wrap,
    params: {input: Slice(UInt64)},
    element_type: UInt64 do
    sum_wrap(load(:input))
  end

  SIMD::Kernel::Compiler.compile_family :i64_min_reduce,
    params: {input: Slice(Int64)},
    element_type: Int64 do
    min_reduce(load(:input))
  end

  SIMD::Kernel::Compiler.compile_family :i64_max_reduce,
    params: {input: Slice(Int64)},
    element_type: Int64 do
    max_reduce(load(:input))
  end

  SIMD::Kernel::Compiler.compile_family :u64_min_reduce,
    params: {input: Slice(UInt64)},
    element_type: UInt64 do
    min_reduce(load(:input))
  end

  SIMD::Kernel::Compiler.compile_family :u64_max_reduce,
    params: {input: Slice(UInt64)},
    element_type: UInt64 do
    max_reduce(load(:input))
  end

  # min_reduce on a runtime scalar param (invariant register must not be mutated)
  SIMD::Kernel::Compiler.compile_family :u64_min_reduce_param,
    params: {input: Slice(UInt64), k: UInt64},
    element_type: UInt64 do
    min_reduce(:k)
  end

  # ---- Direct ISA compile tests (x86-64 only) ----
  {% if flag?(:x86_64) %}
    {% for isa in [:sse2, :sse41, :avx2, :avx512] %}
      SIMD::Kernel::Compiler.compile :direct_i64_all_{{isa.id}}, {{isa}},
        params: {dst: Slice(Int64), input: Slice(Int64), src_b: Slice(Int64), lo: Int64, hi: Int64},
        element_type: Int64 do
        a = load(:input)
        b = load(:src_b)
        p = mul_wrap(add_wrap(a, b), sub_wrap(a, b))
        q = abs_wrap(sar_const(p, 3))
        m = between(a, :lo, :hi)
        r = choose(m, byte_swap(q), popcount(a))
        store(:dst, r)
      end

      SIMD::Kernel::Compiler.compile :direct_u64_all_{{isa.id}}, {{isa}},
        params: {dst: Slice(UInt64), input: Slice(UInt64), src_b: Slice(UInt64), lo: UInt64, hi: UInt64},
        element_type: UInt64 do
        a = load(:input)
        b = load(:src_b)
        p = mul_wrap(add_wrap(a, b), sub_wrap(a, b))
        q = shr_const(shl_const(p, 4), 5)
        m = between(a, :lo, :hi)
        r = choose(m, byte_swap(q), popcount(a))
        store(:dst, r)
      end

      SIMD::Kernel::Compiler.compile :direct_u64_min_{{isa.id}}, {{isa}},
        params: {input: Slice(UInt64)},
        element_type: UInt64 do
        min_reduce(load(:input))
      end

      SIMD::Kernel::Compiler.compile :direct_i64_max_{{isa.id}}, {{isa}},
        params: {input: Slice(Int64)},
        element_type: Int64 do
        max_reduce(load(:input))
      end

      SIMD::Kernel::Compiler.compile :direct_u64_self_cmp_lt_{{isa.id}}, {{isa}},
        params: {dst: Slice(UInt64), input: Slice(UInt64)},
        element_type: UInt64 do
        x = load(:input)
        store(:dst, choose(cmp_lt_unsigned(x, x), 1_u64, 0_u64))
      end

      SIMD::Kernel::Compiler.compile :direct_u64_self_cmp_gt_{{isa.id}}, {{isa}},
        params: {dst: Slice(UInt64), input: Slice(UInt64)},
        element_type: UInt64 do
        x = load(:input)
        store(:dst, choose(cmp_gt_unsigned(x, x), 1_u64, 0_u64))
      end

      SIMD::Kernel::Compiler.compile :direct_u64_self_cmp_le_{{isa.id}}, {{isa}},
        params: {dst: Slice(UInt64), input: Slice(UInt64)},
        element_type: UInt64 do
        x = load(:input)
        store(:dst, choose(cmp_le_unsigned(x, x), 1_u64, 0_u64))
      end

      SIMD::Kernel::Compiler.compile :direct_u64_self_cmp_ge_{{isa.id}}, {{isa}},
        params: {dst: Slice(UInt64), input: Slice(UInt64)},
        element_type: UInt64 do
        x = load(:input)
        store(:dst, choose(cmp_ge_unsigned(x, x), 1_u64, 0_u64))
      end
    {% end %}

    SIMD::Kernel::Compiler.compile :direct_u64_vpopcnt_avx512, :avx512,
      params: {dst: Slice(UInt64), input: Slice(UInt64)},
      element_type: UInt64,
      vpopcnt: true do
      store(:dst, popcount(load(:input)))
    end
  {% end %}
end

private EDGE_I64 = [
  Int64::MIN,
  Int64::MIN &+ 1_i64,
  -4294967296_i64,
  -2147483649_i64,
  -2147483648_i64,
  -2147483647_i64,
  -1_i64,
  0_i64,
  1_i64,
  2147483647_i64,
  2147483648_i64,
  4294967295_i64,
  4294967296_i64,
  Int64::MAX &- 1_i64,
  Int64::MAX,
]

private EDGE_U64 = [
  0_u64,
  1_u64,
  0x7FFF_FFFF_u64,
  0x8000_0000_u64,
  0xFFFF_FFFF_u64,
  0x1_0000_0000_u64,
  0x7FFF_FFFF_FFFF_FFFF_u64,
  0x8000_0000_0000_0000_u64,
  0x8000_0000_0000_0001_u64,
  0xFFFF_FFFF_0000_0000_u64,
  0xFFFF_FFFF_FFFF_FFFE_u64,
  UInt64::MAX,
]

private def make_i64(n : Int32, seed : UInt64 = 0x9E3779B97F4A7C15_u64) : Slice(Int64)
  s = seed
  Slice(Int64).new(n) do |i|
    if i < EDGE_I64.size
      EDGE_I64[i]
    else
      s = s &* 6364136223846793005_u64 &+ 1442695040888963407_u64
      s.to_i64!
    end
  end
end

private def make_u64(n : Int32, seed : UInt64 = 0xD1B54A32D192ED03_u64) : Slice(UInt64)
  s = seed
  Slice(UInt64).new(n) do |i|
    if i < EDGE_U64.size
      EDGE_U64[i]
    else
      s = s &* 6364136223846793005_u64 &+ 1442695040888963407_u64
      s
    end
  end
end

private def available_backends : Array(SIMD::Backend)
  list = [SIMD::Backend::Auto, SIMD::Backend::Scalar]
  {% if flag?(:x86_64) %}
    list << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
    list << SIMD::Backend::AVX2 if SIMD::CPU.supported?(SIMD::Backend::AVX2)
  {% elsif flag?(:aarch64) %}
    list << SIMD::Backend::NEON if SIMD::CPU.supported?(SIMD::Backend::NEON)
  {% end %}
  list
end

describe "Int64 / UInt64 kernel compiler and family lanes" do
  it "matches Scalar across lengths 0..131 for Int64/UInt64 arithmetic, bitwise, mul_wrap, shifts, byte_swap, and popcount" do
    backends = available_backends
    (0..131).each do |n|
      a_i = make_i64(n, 0x1111_2222_3333_4444_u64)
      b_i = make_i64(n, 0x5555_6666_7777_8888_u64)
      a_u = make_u64(n, 0xAAAA_BBBB_CCCC_DDDD_u64)
      b_u = make_u64(n, 0x1234_5678_9ABC_DEF0_u64)
      k_i = -0x1234_5678_9ABC_DEF_i64
      k_u = 0x8000_0000_0000_0005_u64

      ref_i = Slice(Int64).new(n)
      ref_u = Slice(UInt64).new(n)
      ref_mul_i = Slice(Int64).new(n)
      ref_mul_rb = Slice(Int64).new(n)
      ref_mul_u = Slice(UInt64).new(n)
      ref_sh_i = Slice(Int64).new(n)
      ref_sh_u = Slice(UInt64).new(n)
      ref_sp_i = Slice(Int64).new(n)
      ref_sp_u = Slice(UInt64).new(n)

      Test::Signed64::Kernels.i64_arith_bit(ref_i, a_i, b_i, k_i, backend: SIMD::Backend::Scalar)
      Test::Signed64::Kernels.u64_arith_bit(ref_u, a_u, b_u, k_u, backend: SIMD::Backend::Scalar)
      Test::Signed64::Kernels.i64_mul(ref_mul_i, a_i, b_i, backend: SIMD::Backend::Scalar)
      Test::Signed64::Kernels.i64_mul_reuse_b(ref_mul_rb, a_i, b_i, backend: SIMD::Backend::Scalar)
      Test::Signed64::Kernels.u64_mul(ref_mul_u, a_u, b_u, backend: SIMD::Backend::Scalar)
      Test::Signed64::Kernels.i64_shifts(ref_sh_i, a_i, backend: SIMD::Backend::Scalar)
      Test::Signed64::Kernels.u64_shifts(ref_sh_u, a_u, backend: SIMD::Backend::Scalar)
      Test::Signed64::Kernels.i64_swap_pop(ref_sp_i, a_i, backend: SIMD::Backend::Scalar)
      Test::Signed64::Kernels.u64_swap_pop(ref_sp_u, a_u, backend: SIMD::Backend::Scalar)

      backends.each do |be|
        next if be.scalar?
        dst_i = Slice(Int64).new(n)
        dst_u = Slice(UInt64).new(n)

        Test::Signed64::Kernels.i64_arith_bit(dst_i, a_i, b_i, k_i, backend: be)
        dst_i.should eq(ref_i)

        Test::Signed64::Kernels.u64_arith_bit(dst_u, a_u, b_u, k_u, backend: be)
        dst_u.should eq(ref_u)

        Test::Signed64::Kernels.i64_mul(dst_i, a_i, b_i, backend: be)
        dst_i.should eq(ref_mul_i)

        Test::Signed64::Kernels.i64_mul_reuse_b(dst_i, a_i, b_i, backend: be)
        dst_i.should eq(ref_mul_rb)

        Test::Signed64::Kernels.u64_mul(dst_u, a_u, b_u, backend: be)
        dst_u.should eq(ref_mul_u)

        Test::Signed64::Kernels.i64_shifts(dst_i, a_i, backend: be)
        dst_i.should eq(ref_sh_i)

        Test::Signed64::Kernels.u64_shifts(dst_u, a_u, backend: be)
        dst_u.should eq(ref_sh_u)

        Test::Signed64::Kernels.i64_swap_pop(dst_i, a_i, backend: be)
        dst_i.should eq(ref_sp_i)

        Test::Signed64::Kernels.u64_swap_pop(dst_u, a_u, backend: be)
        dst_u.should eq(ref_sp_u)
      end
    end
  end

  it "matches Scalar across lengths 0..131 for Int64/UInt64 comparisons, between, choose, min/max/clamp" do
    backends = available_backends
    (0..131).each do |n|
      a_i = make_i64(n, 0x0123_4567_89AB_CDEF_u64)
      b_i = make_i64(n, 0xFEDC_BA98_7654_3210_u64)
      yes_i = make_i64(n, 0x1010_2020_3030_4040_u64)
      no_i = make_i64(n, 0x9090_8080_7070_6060_u64)

      a_u = make_u64(n, 0x0F0E_0D0C_0B0A_0908_u64)
      b_u = make_u64(n, 0x8081_8283_8485_8687_u64)
      yes_u = make_u64(n, 0xCAFE_BABE_DEAD_BEEF_u64)
      no_u = make_u64(n, 0xFEED_FACE_1234_5678_u64)

      # Inject equal-high-dword pairs to stress SSE2 32-bit split compares
      if n >= 4
        b_i[0] = a_i[0]
        b_i[1] = a_i[1] &+ 1_i64
        b_i[2] = a_i[2] &- 1_i64
        b_u[0] = a_u[0]
        b_u[1] = a_u[1] &+ 1_u64
        b_u[2] = a_u[2] &- 1_u64
      end

      lo_i = -4294967296_i64
      hi_i = 4294967296_i64
      lo_u = 0x0000_0000_8000_0000_u64
      hi_u = 0x8000_0000_0000_0001_u64

      ref_cmp_i = Slice(Int64).new(n)
      ref_cmp_u = Slice(UInt64).new(n)
      ref_lt_ra = Slice(UInt64).new(n)
      ref_mm_i = Slice(Int64).new(n)
      ref_mm_u = Slice(UInt64).new(n)
      ref_bp_u = Slice(UInt64).new(n)

      Test::Signed64::Kernels.i64_cmp_choose(ref_cmp_i, a_i, b_i, yes_i, no_i, backend: SIMD::Backend::Scalar)
      Test::Signed64::Kernels.u64_cmp_choose(ref_cmp_u, a_u, b_u, yes_u, no_u, backend: SIMD::Backend::Scalar)
      Test::Signed64::Kernels.u64_cmp_lt_reuse_a(ref_lt_ra, a_u, b_u, backend: SIMD::Backend::Scalar)
      Test::Signed64::Kernels.i64_minmax_clamp(ref_mm_i, a_i, b_i, lo_i, hi_i, backend: SIMD::Backend::Scalar)
      Test::Signed64::Kernels.u64_minmax_clamp(ref_mm_u, a_u, b_u, lo_u, hi_u, backend: SIMD::Backend::Scalar)
      Test::Signed64::Kernels.u64_between_and_param(ref_bp_u, a_u, lo_u, hi_u, backend: SIMD::Backend::Scalar)

      backends.each do |be|
        next if be.scalar?
        dst_i = Slice(Int64).new(n)
        dst_u = Slice(UInt64).new(n)

        Test::Signed64::Kernels.i64_cmp_choose(dst_i, a_i, b_i, yes_i, no_i, backend: be)
        dst_i.should eq(ref_cmp_i)

        Test::Signed64::Kernels.u64_cmp_choose(dst_u, a_u, b_u, yes_u, no_u, backend: be)
        dst_u.should eq(ref_cmp_u)

        Test::Signed64::Kernels.u64_cmp_lt_reuse_a(dst_u, a_u, b_u, backend: be)
        dst_u.should eq(ref_lt_ra)

        Test::Signed64::Kernels.i64_minmax_clamp(dst_i, a_i, b_i, lo_i, hi_i, backend: be)
        dst_i.should eq(ref_mm_i)

        Test::Signed64::Kernels.u64_minmax_clamp(dst_u, a_u, b_u, lo_u, hi_u, backend: be)
        dst_u.should eq(ref_mm_u)

        Test::Signed64::Kernels.u64_between_and_param(dst_u, a_u, lo_u, hi_u, backend: be)
        dst_u.should eq(ref_bp_u)
      end
    end
  end

  it "matches Scalar across lengths 0..131 for Int64/UInt64 reductions and match terminals" do
    backends = available_backends
    (0..131).each do |n|
      a_i = make_i64(n, 0x3333_4444_5555_6666_u64)
      a_u = make_u64(n, 0x7777_8888_9999_AAAA_u64)
      lo_i = -2147483648_i64
      hi_i = 4294967296_i64
      lo_u = 0x8000_0000_u64
      hi_u = 0x8000_0000_0000_0001_u64

      ref_cnt_i = Test::Signed64::Kernels.i64_between_count(a_i, lo_i, hi_i, backend: SIMD::Backend::Scalar)
      ref_cnt_u = Test::Signed64::Kernels.u64_between_count(a_u, lo_u, hi_u, backend: SIMD::Backend::Scalar)
      ref_first_i = Test::Signed64::Kernels.i64_first_match(a_i, lo_i, hi_i, backend: SIMD::Backend::Scalar)
      ref_any_u = Test::Signed64::Kernels.u64_any_match(a_u, lo_u, hi_u, backend: SIMD::Backend::Scalar)
      ref_all_i = Test::Signed64::Kernels.i64_all_match(a_i, Int64::MIN, Int64::MAX, backend: SIMD::Backend::Scalar)
      ref_all_i_f = Test::Signed64::Kernels.i64_all_match(a_i, lo_i, hi_i, backend: SIMD::Backend::Scalar)
      ref_sum_i = Test::Signed64::Kernels.i64_sum_wrap(a_i, backend: SIMD::Backend::Scalar)
      ref_sum_u = Test::Signed64::Kernels.u64_sum_wrap(a_u, backend: SIMD::Backend::Scalar)
      ref_min_i = Test::Signed64::Kernels.i64_min_reduce(a_i, backend: SIMD::Backend::Scalar)
      ref_max_i = Test::Signed64::Kernels.i64_max_reduce(a_i, backend: SIMD::Backend::Scalar)
      ref_min_u = Test::Signed64::Kernels.u64_min_reduce(a_u, backend: SIMD::Backend::Scalar)
      ref_max_u = Test::Signed64::Kernels.u64_max_reduce(a_u, backend: SIMD::Backend::Scalar)
      ref_min_p = Test::Signed64::Kernels.u64_min_reduce_param(a_u, 0x8000_0000_0000_0007_u64, backend: SIMD::Backend::Scalar)

      backends.each do |be|
        next if be.scalar?
        Test::Signed64::Kernels.i64_between_count(a_i, lo_i, hi_i, backend: be).should eq(ref_cnt_i)
        Test::Signed64::Kernels.u64_between_count(a_u, lo_u, hi_u, backend: be).should eq(ref_cnt_u)
        Test::Signed64::Kernels.i64_first_match(a_i, lo_i, hi_i, backend: be).should eq(ref_first_i)
        Test::Signed64::Kernels.u64_any_match(a_u, lo_u, hi_u, backend: be).should eq(ref_any_u)
        Test::Signed64::Kernels.i64_all_match(a_i, Int64::MIN, Int64::MAX, backend: be).should eq(ref_all_i)
        Test::Signed64::Kernels.i64_all_match(a_i, lo_i, hi_i, backend: be).should eq(ref_all_i_f)
        Test::Signed64::Kernels.i64_sum_wrap(a_i, backend: be).should eq(ref_sum_i)
        Test::Signed64::Kernels.u64_sum_wrap(a_u, backend: be).should eq(ref_sum_u)
        Test::Signed64::Kernels.i64_min_reduce(a_i, backend: be).should eq(ref_min_i)
        Test::Signed64::Kernels.i64_max_reduce(a_i, backend: be).should eq(ref_max_i)
        Test::Signed64::Kernels.u64_min_reduce(a_u, backend: be).should eq(ref_min_u)
        Test::Signed64::Kernels.u64_max_reduce(a_u, backend: be).should eq(ref_max_u)
        Test::Signed64::Kernels.u64_min_reduce_param(a_u, 0x8000_0000_0000_0007_u64, backend: be).should eq(ref_min_p)
      end
    end
  end

  {% if flag?(:x86_64) %}
    it "executes direct :sse2, :sse41, :avx2, :avx512 and vpopcnt 64-bit kernels identically" do
      [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33, 65, 131].each do |n|
        a_i = make_i64(n, 0x2468_ACE0_1357_9BDF_u64)
        b_i = make_i64(n, 0x1357_9BDF_2468_ACE0_u64)
        a_u = make_u64(n, 0xAAAA_5555_FFFF_0000_u64)
        b_u = make_u64(n, 0x0000_FFFF_5555_AAAA_u64)
        lo_i = -4294967296_i64
        hi_i = 4294967296_i64
        lo_u = 0x8000_0000_u64
        hi_u = 0x8000_0000_0000_0001_u64

        ref_i = Slice(Int64).new(n) do |i|
          a = a_i[i]
          b = b_i[i]
          p = (a &+ b) &* (a &- b)
          q = p >> 3
          q = q < 0 ? (0_i64 &- q) : q
          (a >= lo_i && a <= hi_i) ? q.byte_swap : a.popcount.to_i64!
        end
        ref_u = Slice(UInt64).new(n) do |i|
          a = a_u[i]
          b = b_u[i]
          p = (a &+ b) &* (a &- b)
          q = (p << 4) >> 5
          (a >= lo_u && a <= hi_u) ? q.byte_swap : a.popcount.to_u64!
        end
        ref_min_u = n == 0 ? nil : a_u.min
        ref_max_i = n == 0 ? nil : a_i.max

        if SIMD::CPU.supported?(SIMD::Backend::SSE2)
          dst_i = Slice(Int64).new(n)
          dst_u = Slice(UInt64).new(n)
          Test::Signed64::Kernels.direct_i64_all_sse2(dst_i, a_i, b_i, lo_i, hi_i)
          dst_i.should eq(ref_i)
          Test::Signed64::Kernels.direct_u64_all_sse2(dst_u, a_u, b_u, lo_u, hi_u)
          dst_u.should eq(ref_u)
          Test::Signed64::Kernels.direct_u64_min_sse2(a_u).should eq(ref_min_u)
          Test::Signed64::Kernels.direct_i64_max_sse2(a_i).should eq(ref_max_i)
        end

        if SIMD::CPU.sse41?
          dst_i = Slice(Int64).new(n)
          dst_u = Slice(UInt64).new(n)
          Test::Signed64::Kernels.direct_i64_all_sse41(dst_i, a_i, b_i, lo_i, hi_i)
          dst_i.should eq(ref_i)
          Test::Signed64::Kernels.direct_u64_all_sse41(dst_u, a_u, b_u, lo_u, hi_u)
          dst_u.should eq(ref_u)
          Test::Signed64::Kernels.direct_u64_min_sse41(a_u).should eq(ref_min_u)
          Test::Signed64::Kernels.direct_i64_max_sse41(a_i).should eq(ref_max_i)
        end

        if SIMD::CPU.supported?(SIMD::Backend::AVX2)
          dst_i = Slice(Int64).new(n)
          dst_u = Slice(UInt64).new(n)
          Test::Signed64::Kernels.direct_i64_all_avx2(dst_i, a_i, b_i, lo_i, hi_i)
          dst_i.should eq(ref_i)
          Test::Signed64::Kernels.direct_u64_all_avx2(dst_u, a_u, b_u, lo_u, hi_u)
          dst_u.should eq(ref_u)
          Test::Signed64::Kernels.direct_u64_min_avx2(a_u).should eq(ref_min_u)
          Test::Signed64::Kernels.direct_i64_max_avx2(a_i).should eq(ref_max_i)
        end

        if SIMD::CPU.avx512?
          dst_i = Slice(Int64).new(n)
          dst_u = Slice(UInt64).new(n)
          Test::Signed64::Kernels.direct_i64_all_avx512(dst_i, a_i, b_i, lo_i, hi_i)
          dst_i.should eq(ref_i)
          Test::Signed64::Kernels.direct_u64_all_avx512(dst_u, a_u, b_u, lo_u, hi_u)
          dst_u.should eq(ref_u)
          Test::Signed64::Kernels.direct_u64_min_avx512(a_u).should eq(ref_min_u)
          Test::Signed64::Kernels.direct_i64_max_avx512(a_i).should eq(ref_max_i)

          if SIMD::CPU.avx512_popcnt?
            dst_p = Slice(UInt64).new(n)
            Test::Signed64::Kernels.direct_u64_vpopcnt_avx512(dst_p, a_u)
            dst_p.should eq(Slice(UInt64).new(n) { |i| a_u[i].popcount.to_u64! })
          end
        end
      end
    end
  {% end %}

  it "handles self-aliased UInt64 unsigned comparisons across compile_family and direct ISAs" do
    edges = [0_u64, 0x7FFF_FFFF_FFFF_FFFF_u64, 0x8000_0000_0000_0000_u64, UInt64::MAX]
    backends = available_backends

    [1, 2, 4, 8, 9, 17].each do |n|
      input = Slice(UInt64).new(n) { |i| edges[i % edges.size] }
      zeros = Slice(UInt64).new(n, 0_u64)
      ones = Slice(UInt64).new(n, 1_u64)
      dst = Slice(UInt64).new(n, 0xDEAD_u64)

      backends.each do |be|
        dst.fill(0xDEAD_u64)
        Test::Signed64::Kernels.u64_self_cmp_lt(dst, input, backend: be)
        dst.should eq(zeros)

        dst.fill(0xDEAD_u64)
        Test::Signed64::Kernels.u64_self_cmp_gt(dst, input, backend: be)
        dst.should eq(zeros)

        dst.fill(0xDEAD_u64)
        Test::Signed64::Kernels.u64_self_cmp_le(dst, input, backend: be)
        dst.should eq(ones)

        dst.fill(0xDEAD_u64)
        Test::Signed64::Kernels.u64_self_cmp_ge(dst, input, backend: be)
        dst.should eq(ones)
      end

      {% if flag?(:x86_64) %}
        if SIMD::CPU.supported?(SIMD::Backend::SSE2)
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_lt_sse2(dst, input)
          dst.should eq(zeros)
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_gt_sse2(dst, input)
          dst.should eq(zeros)
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_le_sse2(dst, input)
          dst.should eq(ones)
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_ge_sse2(dst, input)
          dst.should eq(ones)
        end

        if SIMD::CPU.sse41?
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_lt_sse41(dst, input)
          dst.should eq(zeros)
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_gt_sse41(dst, input)
          dst.should eq(zeros)
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_le_sse41(dst, input)
          dst.should eq(ones)
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_ge_sse41(dst, input)
          dst.should eq(ones)
        end

        if SIMD::CPU.supported?(SIMD::Backend::AVX2)
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_lt_avx2(dst, input)
          dst.should eq(zeros)
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_gt_avx2(dst, input)
          dst.should eq(zeros)
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_le_avx2(dst, input)
          dst.should eq(ones)
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_ge_avx2(dst, input)
          dst.should eq(ones)
        end

        if SIMD::CPU.avx512?
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_lt_avx512(dst, input)
          dst.should eq(zeros)
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_gt_avx512(dst, input)
          dst.should eq(zeros)
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_le_avx512(dst, input)
          dst.should eq(ones)
          dst.fill(0xDEAD_u64)
          Test::Signed64::Kernels.direct_u64_self_cmp_ge_avx512(dst, input)
          dst.should eq(ones)
        end
      {% end %}
    end
  end

  if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
    it "rejects unsupported 64-bit operations at compile time" do
      isa_sym = {% if flag?(:aarch64) %}":neon"{% else %}":sse2"{% end %}
      cases = [
        {"add_sat", "Slice(Int64)", "Int64", "store(:dst, add_sat(load(:input), load(:input)))", "x86 has no 32- or 64-bit saturating add/sub"},
        {"sub_sat", "Slice(UInt64)", "UInt64", "store(:dst, sub_sat(load(:input), load(:input)))", "x86 has no 32- or 64-bit saturating add/sub"},
        {"avg_round", "Slice(UInt64)", "UInt64", "store(:dst, avg_round(load(:input), load(:input)))", "avg_round requires UInt8 or UInt16 element_type"},
        {"mul_high", "Slice(Int64)", "Int64", "store(:dst, mul_high(load(:input), load(:input)))", "mul_high requires UInt16 or Int16 element_type"},
        {"dot_widen", "Slice(Int64)", "Int64", "dot_widen(load(:input), load(:input))", "dot_widen requires 8-, 16-, or 32-bit element_type"},
        {"sum_widen", "Slice(UInt64)", "UInt64", "sum_widen(load(:input))", "sum_widen is unsupported for 64-bit lanes"},
        {"store_packed", "Bytes", "UInt64", "store_packed(:dst, cmp_eq(load(:input), load(:input)))", "UInt64 store_packed unsupported"},
        {"store_lanes", "Slice(Int64)", "Int64", "store_lanes(:dst, load(:input), load(:input))", "store_lanes is unsupported for 64-bit lanes"},
        {"lookup16", "Slice(UInt64)", "UInt64", "store(:dst, lookup16(load(:input), [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]))", "lookup16 requires UInt8 element_type"},
        {"lookup64", "Slice(UInt64)", "UInt64", "store(:dst, lookup64(load(:input), [#{(0..63).join(",")}]))", "lookup64 requires UInt8 element_type"},
      ]

      cases.each do |tag, dst_t, elem_t, body_expr, expected_err|
        params_decl = (tag == "dot_widen" || tag == "sum_widen") ? "{input: Slice(#{elem_t})}" : "{dst: #{dst_t}, input: Slice(#{elem_t})}"
        code, err = Test::Signed64::Probe.compile_fail(tag, <<-CR)
          module Invalid::Operation
            SIMD::Kernel::Compiler.compile :k, #{isa_sym},
              params: #{params_decl},
              element_type: #{elem_t} do
              #{body_expr}
            end
          end
        CR
        code.should_not eq(0), "Expected #{tag} to fail compilation, got exit 0"
        err.should contain(expected_err)
      end
    end
  end
end
