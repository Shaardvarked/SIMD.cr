require "./spec_helper"
require "../src/simd/compiler"

private module TierSelectionKernels
  SIMD::KernelCompiler.compile_family :bump_u8,
    params: {dst: Bytes, input: Bytes} do
    x = load(:input)
    store(:dst, x &+ 1_u8)
  end
end

private module TierSelection
  # Every explicit backend of the architecture this spec was built for, in
  # tier order.
  def self.explicit_tiers : Array(SIMD::Backend)
    {% if flag?(:x86_64) %}
      [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::SSE41, SIMD::Backend::AVX2, SIMD::Backend::AVX512]
    {% elsif flag?(:aarch64) %}
      [SIMD::Backend::Scalar, SIMD::Backend::NEON, SIMD::Backend::SVE]
    {% else %}
      [SIMD::Backend::Scalar]
    {% end %}
  end

  def self.unsupported : Array(SIMD::Backend)
    SIMD::Backend.values.reject { |backend| SIMD::CPU.supported?(backend) }
  end
end

# The explicit-backend contract (docs/PLAN.md D4, docs/API.md section 1):
# every backend has a tier, an explicit backend caps every operation at it,
# `SIMD.supported_backends` lists every explicit backend the CPU accepts, and
# `CPU.resolve` gives the dispatchers that branch on a kernel family that
# family. spec/explicit_tier_spec.cr checks which kernel each call runs.
describe "SIMD backend tiers" do
  it "places every backend at its tier" do
    SIMD::CPU.tier(SIMD::Backend::Scalar).should eq(0)
    SIMD::CPU.tier(SIMD::Backend::SSE2).should eq(1)
    SIMD::CPU.tier(SIMD::Backend::SSE41).should eq(2)
    SIMD::CPU.tier(SIMD::Backend::AVX2).should eq(3)
    SIMD::CPU.tier(SIMD::Backend::AVX512).should eq(4)
    SIMD::CPU.tier(SIMD::Backend::NEON).should eq(1)
    SIMD::CPU.tier(SIMD::Backend::SVE).should eq(2)
    # Auto is the architecture's top tier.
    SIMD::CPU.tier(SIMD::Backend::Auto).should eq(SIMD::CPU.tier(TierSelection.explicit_tiers.last))
  end

  it "maps every backend onto the family that holds its kernels" do
    families = {
      SIMD::Backend::Auto   => SIMD::Backend::Auto,
      SIMD::Backend::Scalar => SIMD::Backend::Scalar,
      SIMD::Backend::SSE2   => SIMD::Backend::SSE2,
      SIMD::Backend::SSE41  => SIMD::Backend::SSE2,
      SIMD::Backend::AVX2   => SIMD::Backend::AVX2,
      SIMD::Backend::AVX512 => SIMD::Backend::AVX2,
      SIMD::Backend::NEON   => SIMD::Backend::NEON,
      SIMD::Backend::SVE    => SIMD::Backend::NEON,
    }
    families.keys.sort.should eq(SIMD::Backend.values.sort)
    families.each do |backend, family|
      backend.family.should eq(family)
      family.family.should eq(family)
      SIMD::CPU.tier(family).should be <= SIMD::CPU.tier(backend) unless backend.auto?
    end
  end

  it "lists every supported explicit backend in SIMD.supported_backends, in tier order" do
    listed = SIMD.supported_backends
    listed.should eq(TierSelection.explicit_tiers.select { |backend| SIMD::CPU.supported?(backend) })
    listed.sort.should eq(SIMD::Backend.values.select { |backend| !backend.auto? && SIMD::CPU.supported?(backend) }.sort)
    listed.first.should eq(SIMD::Backend::Scalar)
    listed.map { |backend| SIMD::CPU.tier(backend) }.each_cons_pair { |lower, higher| lower.should be < higher }
    explicit_backends.should eq(listed)
  end

  it "accepts each tier where its CPU features are present" do
    SIMD::CPU.supported?(SIMD::Backend::SSE41).should eq(SIMD::CPU.sse41?)
    SIMD::CPU.supported?(SIMD::Backend::AVX512).should eq(SIMD::CPU.avx512?)
    SIMD::CPU.supported?(SIMD::Backend::SVE).should eq(SIMD::CPU.sve?)
  end

  it "resolves an explicit backend to its family at every length" do
    SIMD.supported_backends.each do |backend|
      [0, 1, 3, 4, 7, 8, 64, 4096].each do |length|
        SIMD::CPU.resolve(backend, length, 4).should eq(backend.family)
        SIMD::CPU.resolve(backend, length, 0).should eq(backend.family)
      end
    end
  end

  it "resolves Auto by its length policy, to a family" do
    vector = if SIMD::CPU.supported?(SIMD::Backend::SSE2)
               SIMD::Backend::SSE2
             elsif SIMD::CPU.supported?(SIMD::Backend::NEON)
               SIMD::Backend::NEON
             else
               SIMD::Backend::Scalar
             end
    wide = SIMD::CPU.supported?(SIMD::Backend::AVX2) ? SIMD::Backend::AVX2 : vector

    # Scalar below `minimum`, one 128-bit vector from it, AVX2 from twice it.
    {0 => SIMD::Backend::Scalar, 3 => SIMD::Backend::Scalar, 4 => vector, 7 => vector, 8 => wide, 4096 => wide}.each do |length, family|
      SIMD::CPU.resolve(SIMD::Backend::Auto, length, 4).should eq(family)
    end
  end

  it "rejects negative lengths and minimums, and backends the CPU lacks" do
    expect_raises(ArgumentError, /length must be non-negative/) { SIMD::CPU.resolve(SIMD::Backend::Auto, -1, 4) }
    expect_raises(ArgumentError, /minimum must be non-negative/) { SIMD::CPU.resolve(SIMD::Backend::Scalar, 4, -1) }
    TierSelection.unsupported.should_not be_empty
    TierSelection.unsupported.each do |backend|
      expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::CPU.resolve(backend, 64, 4) }
    end
  end

  it "runs ready-made and generated operations at every supported backend" do
    input = Bytes[10_u8, 200_u8, 255_u8, 0_u8, 7_u8, 129_u8, 42_u8, 98_u8]
    expected = Bytes[11_u8, 201_u8, 0_u8, 1_u8, 8_u8, 130_u8, 43_u8, 99_u8]

    ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
      SIMD.find_byte(input, 0x62_u8, backend: backend).should eq(7)
      dst = Bytes.new(input.size)
      TierSelectionKernels.bump_u8(dst, input, backend: backend)
      dst.should eq(expected)
    end
  end

  it "rejects every backend the CPU lacks in ready-made and generated operations" do
    TierSelection.unsupported.each do |backend|
      expect_raises(ArgumentError, /unsupported SIMD backend/) do
        SIMD.find_byte(Bytes.new(8), 0_u8, backend: backend)
      end
      expect_raises(ArgumentError, /unsupported SIMD backend/) do
        TierSelectionKernels.bump_u8(Bytes.new(8), Bytes.new(8), backend: backend)
      end
    end
  end
end
