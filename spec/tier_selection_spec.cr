require "./spec_helper"
require "../src/simd/compiler"

private module TierPinKernels
  SIMD::KernelCompiler.compile_family :bump_u8,
    params: {dst: Bytes, input: Bytes} do
    x = load(:input)
    store(:dst, x &+ 1_u8)
  end
end

describe "SIMD exact-tier backend requests" do
  it "maps SSE41 and AVX512 onto their dispatch family" do
    SIMD::Backend::SSE41.family.should eq(SIMD::Backend::SSE2)
    SIMD::Backend::AVX512.family.should eq(SIMD::Backend::AVX2)
  end

  it "leaves every family backend unchanged" do
    SIMD::Backend::Auto.family.should eq(SIMD::Backend::Auto)
    SIMD::Backend::Scalar.family.should eq(SIMD::Backend::Scalar)
    SIMD::Backend::SSE2.family.should eq(SIMD::Backend::SSE2)
    SIMD::Backend::AVX2.family.should eq(SIMD::Backend::AVX2)
    SIMD::Backend::NEON.family.should eq(SIMD::Backend::NEON)
  end

  it "lists exactly the supported dispatch families in SIMD.supported_backends, never exact tiers" do
    families = [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::NEON]
    SIMD.supported_backends.should eq(families.select { |b| SIMD::CPU.supported?(b) })
    # Exact tiers stay out even where supported? accepts them: ready-made ops run
    # them on their family's kernels, so listing them would only repeat a family.
    SIMD.supported_backends.should_not contain(SIMD::Backend::SSE41)
    SIMD.supported_backends.should_not contain(SIMD::Backend::AVX512)
    SIMD.supported_backends.should_not contain(SIMD::Backend::Auto)
  end

  it "reports exact-tier support from the CPU feature predicates" do
    SIMD::CPU.supported?(SIMD::Backend::SSE41).should eq(SIMD::CPU.sse41?)
    SIMD::CPU.supported?(SIMD::Backend::AVX512).should eq(SIMD::CPU.avx512?)
  end

  it "reduces an exact-tier request to its family unless exact is requested" do
    avx512_case = SIMD::CPU.avx512?
    if avx512_case
      SIMD::CPU.resolve(SIMD::Backend::AVX512, 64, 4).should eq(SIMD::Backend::AVX2)
      SIMD::CPU.resolve(SIMD::Backend::AVX512, 64, 4, exact: true).should eq(SIMD::Backend::AVX512)
    else
      expect_raises(ArgumentError) { SIMD::CPU.resolve(SIMD::Backend::AVX512, 64, 4) }
    end

    if SIMD::CPU.sse41?
      SIMD::CPU.resolve(SIMD::Backend::SSE41, 64, 4).should eq(SIMD::Backend::SSE2)
      SIMD::CPU.resolve(SIMD::Backend::SSE41, 64, 4, exact: true).should eq(SIMD::Backend::SSE41)
    else
      expect_raises(ArgumentError) { SIMD::CPU.resolve(SIMD::Backend::SSE41, 64, 4) }
    end
  end

  it "keeps ready-made operations on the family kernel" do
    input = "abc".to_slice
    if SIMD::CPU.sse41?
      SIMD.find_byte(input, 0x62_u8, backend: SIMD::Backend::SSE41).should eq(1)
    else
      expect_raises(ArgumentError) { SIMD.find_byte(input, 0x62_u8, backend: SIMD::Backend::SSE41) }
    end
  end

  it "pins compiler-generated kernels to the requested tier" do
    input = Bytes[10_u8, 200_u8, 255_u8, 0_u8, 7_u8, 129_u8, 42_u8]
    expected = Bytes[11_u8, 201_u8, 0_u8, 1_u8, 8_u8, 130_u8, 43_u8]

    backends = [SIMD::Backend::Scalar]
    backends << SIMD::Backend::SSE41 if SIMD::CPU.sse41?
    backends << SIMD::Backend::AVX512 if SIMD::CPU.avx512?
    backends << SIMD::Backend::NEON if SIMD::CPU.supported?(SIMD::Backend::NEON)

    backends.each do |backend|
      dst = Bytes.new(input.size)
      TierPinKernels.bump_u8(dst, input, backend: backend)
      dst.should eq(expected)
    end
  end

  it "rejects exact tiers the CPU lacks" do
    unless SIMD::CPU.supported?(SIMD::Backend::AVX512)
      expect_raises(ArgumentError) do
        TierPinKernels.bump_u8(Bytes.new(8), Bytes.new(8), backend: SIMD::Backend::AVX512)
      end
    end
  end
end
