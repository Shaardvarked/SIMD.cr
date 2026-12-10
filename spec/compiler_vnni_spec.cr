require "./spec_helper"
require "../src/simd/compiler"
require "./support/register_poison"
require "./support/guard_page"

# UInt8 dot products on vpdpbusd (AVX512-VNNI on zmm, AVX-VNNI on
# ymm). vpdpbusd multiplies unsigned bytes by signed bytes, so the kernels
# feed it b - 128 and add 128 * sum(a) back; the dword accumulators are
# folded into a qword sum every 8192 blocks. Inputs here cover the extremes
# of that bias (255 * 255, 255 * 0, 0 * 255, 128 * 127), lengths across the
# masked tail and across several chunk folds, offsets 0-3 into buffers whose
# bytes past the end are 255 (any read past the end changes the result), and
# a guard page. Each _vnni kernel runs after zmm0-31, k1 and k2 are set to
# all-ones and must match the family's Scalar result exactly; Auto must too,
# and so must every explicit backend, which runs the AVX512-VNNI (AVX512),
# AVX-VNNI (AVX2) or DotProd (NEON, SVE) kernel at every length where the
# CPU has it (docs/PLAN.md D4).
module SIMD::X86::GeneratedFamily
  {% for v in [{"", true}, {"_t1", 1}, {"_n", false}] %}
    SIMD::KernelCompiler.compile_family :vnni_dot{{v[0].id}}, params: {input: Bytes, src_b: Bytes}, masked_tail: {{v[1]}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      dot_widen(x, y)
    end
  {% end %}
  SIMD::KernelCompiler.compile_family :vnni_self, params: {input: Bytes}, private_kernels: false do
    x = load(:input)
    dot_widen(x, x)
  end
  # Computed operands: the masked tail must zero both past the end.
  SIMD::KernelCompiler.compile_family :vnni_dotnot, params: {input: Bytes, src_b: Bytes}, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    u = bit_not(x)
    w = add_wrap(y, x)
    dot_widen(u, w)
  end
end

module VNNISpec
  PAD = 80
  # One AVX-512 chunk fold is 8192 blocks of 64 bytes; AVX2's is 8192 of 32.
  CHUNK   = 8192 * 64
  LENGTHS = (0..300).to_a + [511, 512, 513, 1023, 4097, 8192 * 32 - 1, 8192 * 32 + 33, CHUNK - 1, CHUNK, CHUNK + 65, 3 * CHUNK + 17]
  KINDS   = 7

  def self.avx512? : Bool
    SIMD::CPU.avx512_vnni?
  end

  def self.avx2? : Bool
    SIMD::CPU.avx_vnni?
  end

  # 0 random, 1 a = b = 255, 2 a = 255 b = 0, 3 a = 0 b = 255,
  # 4 a = 128 b = 127, 5 alternating 255 / 0, 6 small values.
  def self.pair(kind : Int32, i : Int32, rng : Random) : Tuple(UInt8, UInt8)
    case kind
    when 0 then {rng.rand(256).to_u8, rng.rand(256).to_u8}
    when 1 then {255_u8, 255_u8}
    when 2 then {255_u8, 0_u8}
    when 3 then {0_u8, 255_u8}
    when 4 then {128_u8, 127_u8}
    when 5 then i.even? ? {255_u8, 0_u8} : {0_u8, 255_u8}
    else        {rng.rand(4).to_u8, rng.rand(4).to_u8}
    end
  end

  def self.views(n : Int32, kind : Int32, off : Int32, rng : Random) : Tuple(Bytes, Bytes)
    a = Bytes.new(off + n + PAD, 255_u8)
    b = Bytes.new(off + n + PAD, 255_u8)
    n.times do |i|
      a[off + i], b[off + i] = pair(kind, i, rng)
    end
    {a[off, n], b[off, n]}
  end

  macro check(name, *args)
    %want = SIMD::X86::GeneratedFamily.{{name.id}}({{args.splat}}, backend: SIMD::Backend::Scalar)
    SIMD::X86::GeneratedFamily.{{name.id}}({{args.splat}}).should eq(%want)
    explicit_backends.each do |%backend|
      SIMD::X86::GeneratedFamily.{{name.id}}({{args.splat}}, backend: %backend).should eq(%want)
    end
    {% if flag?(:x86_64) %}
      if VNNISpec.avx512?
        SIMDTestSupport.poison_for_cpu
        SIMD::X86::GeneratedFamily.{{(name.id.stringify + "_avx512_vnni").id}}({{args.splat}}).should eq(%want)
      end
      if VNNISpec.avx2?
        SIMDTestSupport.poison_for_cpu
        SIMD::X86::GeneratedFamily.{{(name.id.stringify + "_avx2_vnni").id}}({{args.splat}}).should eq(%want)
      end
    {% end %}
  end

  def self.guarded : UInt8*
    SIMDTestSupport.guarded_end
  end
end

describe "VNNI byte dot products" do
  it "matches Scalar for every length, distribution and offset" do
    rng = Random.new(52)
    VNNISpec::LENGTHS.each do |n|
      big = n > 5000
      VNNISpec::KINDS.times do |kind|
        (big ? 1 : 4).times do |off|
          a, b = VNNISpec.views(n, kind, off, rng)
          VNNISpec.check(vnni_dot, a, b)
          VNNISpec.check(vnni_self, a)
          VNNISpec.check(vnni_dotnot, a, b)
          next if big
          VNNISpec.check(vnni_dot_t1, a, b)
          VNNISpec.check(vnni_dot_n, a, b)
        end
      end
    end
  end

  it "reaches the exact maximum and minimum of the bias correction" do
    n = 3 * VNNISpec::CHUNK + 17
    a = Bytes.new(n, 255_u8)
    SIMD::X86::GeneratedFamily.vnni_self(a).should eq(255_u64 * 255 * n)
    {% if flag?(:x86_64) %}
      if VNNISpec.avx512?
        SIMD::X86::GeneratedFamily.vnni_self_avx512_vnni(a).should eq(255_u64 * 255 * n)
      end
      if VNNISpec.avx2?
        SIMD::X86::GeneratedFamily.vnni_self_avx2_vnni(a).should eq(255_u64 * 255 * n)
      end
    {% end %}
    z = Bytes.new(n, 0_u8)
    SIMD::X86::GeneratedFamily.vnni_dot(a, z).should eq(0)
    SIMD::X86::GeneratedFamily.vnni_dot(z, a).should eq(0)
  end

  it "never faults on masked lanes or tails beyond an inaccessible page" do
    end_a = VNNISpec.guarded
    end_b = VNNISpec.guarded
    rng = Random.new(521)
    (1..300).each do |n|
      a = Bytes.new(end_a - n, n)
      b = Bytes.new(end_b - n, n)
      a.map! { rng.rand(256).to_u8 }
      b.map! { rng.rand(256).to_u8 }
      VNNISpec.check(vnni_dot, a, b)
      VNNISpec.check(vnni_dot_t1, a, b)
      VNNISpec.check(vnni_dotnot, a, b)
      VNNISpec.check(vnni_self, a)
    end
  end
end
