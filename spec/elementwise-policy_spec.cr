require "./spec-helper"

describe "elementwise dispatch policy" do
  it "preserves the length and minimum errors for valid requests" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      { {-1, -1, "SIMD length must be non-negative (got -1)"}, {0, -1, "SIMD minimum must be non-negative (got -1)"} }.each do |n, minimum, message|
        expect_raises(ArgumentError) { SIMD::CPU.resolve(backend, n, minimum) }.message.should eq(message)
        expect_raises(ArgumentError) { SIMD::CPU.resolve_half(backend, n, minimum) }.message.should eq(message)
        expect_raises(ArgumentError) { SIMD::CPU.resolve_wide(backend, n, minimum, 512) }.message.should eq(message)
        expect_raises(ArgumentError) { SIMD::CPU.resolve_wide_inline(backend, n, minimum, 64) }.message.should eq(message)
      end
    end
  end

  it "checks a wide threshold after backend, length and narrow minimum" do
    SIMD::Backend.values.each do |backend|
      expected = SIMD::CPU.supported?(backend) ? "SIMD wide minimum must be non-negative (got -1)" : "unsupported SIMD backend for this CPU/OS: #{backend}"
      expect_raises(ArgumentError) { SIMD::CPU.resolve_wide(backend, 0, 0, -1) }.message.should eq(expected)
      expect_raises(ArgumentError) { SIMD::CPU.resolve_wide_inline(backend, 0, 0, -1) }.message.should eq(expected)
      SIMD::CPU.wide_kernel?(backend, 0, -1, SIMD::CPU::Feature::All, true).should be_false
    end
    expect_raises(ArgumentError, "SIMD minimum must be non-negative (got -2)") do
      SIMD::CPU.resolve_wide_inline(SIMD::Backend::Auto, 0, -2, -1)
    end
  end

  it "rejects unsupported requests before a negative length or minimum" do
    SIMD::Backend.values.reject { |backend| SIMD::CPU.supported?(backend) }.each do |backend|
      {-1, Int32::MIN, 0}.each do |n|
        minimum = n.zero? ? -1 : 4
        expected = "unsupported SIMD backend for this CPU/OS: #{backend}"
        expect_raises(ArgumentError) { SIMD::CPU.resolve(backend, n, minimum) }.message.should eq(expected)
        expect_raises(ArgumentError) { SIMD::CPU.resolve_half(backend, n, minimum) }.message.should eq(expected)
        expect_raises(ArgumentError) { SIMD::CPU.resolve_wide(backend, n, minimum, 512) }.message.should eq(expected)
        expect_raises(ArgumentError) { SIMD::CPU.resolve_wide_inline(backend, n, minimum, 64) }.message.should eq(expected)
        if n < 0
          backing = Slice[1.0_f32]
          bad = Slice(Float32).new(backing.to_unsafe, n, read_only: true)
          events = SIMD::CPU.capture_dispatch do
            expect_raises(ArgumentError) { SIMD.add(bad, bad, bad, backend: backend) }.message.should eq(expected)
          end
          events.should be_empty
          backing[0].should eq(1.0_f32)
        end
      end
    end
  end
end

private alias Feature = SIMD::CPU::Feature
private alias Tier = SIMD::Backend

describe "AVX512 elementwise selection" do
  it "separates Auto policy from kernel prerequisites, even at the old sentinel" do
    required = Feature::AVX512 | Feature::AVX2 | Feature::BMI2 | Feature::POPCNT
    {1, 2, 4, 8}.each do |width|
      threshold = 256 // width
      legacy = Int32::MAX // width
      {Feature::None, Feature::AVXVNNI, Feature::AVX512FP16, Feature::AVXVNNI | Feature::AVX512FP16}.each do |policy|
        available = required | policy
        {0, threshold - 1, threshold, threshold + 1, legacy - 1, legacy, legacy &+ 1, Int32::MAX}.each do |n|
          next if n < 0
          expected = n.to_i64 * width >= 256 && policy != Feature::None
          SIMD::CPU.wide_kernel?(Tier::Auto, n, threshold, available, true).should eq(expected)
          SIMD::CPU.wide_kernel?(Tier::AVX512, n, threshold, available, true).should be_true
          SIMD::CPU.wide_kernel?(Tier::AVX2, n, threshold, available, true).should be_false
          {Feature::BMI2, Feature::POPCNT, Feature::AVX512, Feature::AVX2}.each do |missing|
            {Tier::AVX512, Tier::Auto}.each do |tier|
              SIMD::CPU.wide_kernel?(tier, n, threshold, available & ~missing, true).should be_false
            end
          end
          # Byte-search policy has no AVX-VNNI or FP16 condition.
          SIMD::CPU.wide_kernel?(Tier::Auto, n, 512, available, false).should eq(n >= 512)
        end
      end
      {threshold - 1, threshold, threshold + 1, legacy - 1, legacy, legacy &+ 1, Int32::MAX}.each do |n|
        next if n < 0
        got = SIMD::CPU.resolve_wide_inline(Tier::Auto, n, 16 // width, threshold)
        wide = n >= threshold && SIMD::CPU.avx512_scans? && (SIMD::CPU.avx_vnni? || SIMD::CPU.avx512_fp16?)
        got.should eq(wide ? Tier::AVX512 : SIMD::CPU.best)
      end
    end
  end

  it "reports the kernel used at the 256 byte boundary" do
    {63, 64, 65}.each do |n|
      dst = Slice(Float32).new(n, 0.0_f32)
      a = Slice(Float32).new(n, 2.0_f32)
      b = Slice(Float32).new(n, 3.0_f32)
      ([nil, Tier::Auto] + explicit_backends).each do |request|
        backend = request || Tier::Auto
        wide = SIMD::CPU.avx512_scans? && (backend.avx512? ||
                                           (backend.auto? && n >= 64 && (SIMD::CPU.avx_vnni? || SIMD::CPU.avx512_fp16?)))
        fallback = backend.auto? ? SIMD::CPU.best : backend.family
        ran = wide ? "avx512" : fallback.to_s.downcase
        events = SIMD::CPU.capture_dispatch do
          request ? SIMD.add(dst, a, b, backend: request) : SIMD.add(dst, a, b)
        end
        events.should eq([SIMD::CPU::Dispatch::Event.new("SIMD.add", n, backend, ran, nil)])
        dst.all?(&.==(5.0_f32)).should be_true
      end
    end
  end
end

describe "checked Scalar transforms" do
  it "rejects short unary or binary inputs without a partial write" do
    dst = Slice[4, 5]
    src = Slice[1, 2]
    short = src[0, 1]
    expect_raises(IndexError) { SIMD::Scalar.negate_wrapping(dst, short) }
    dst.should eq(Slice[4, 5])
    expect_raises(IndexError) { SIMD::Scalar.mul(dst, short, src) }
    dst.should eq(Slice[4, 5])
    expect_raises(IndexError) { SIMD::Scalar.mul(dst, src, short) }
    dst.should eq(Slice[4, 5])
  end

  it "checks unary and binary destinations once and allows empty views" do
    storage = Slice[4, 5]
    dst = Slice(Int32).new(storage.to_unsafe, storage.size, read_only: true)
    src = Slice[1, 2]
    expect_raises(Exception, "Can't write to read-only Slice") { SIMD::Scalar.negate_wrapping(dst, src) }
    expect_raises(Exception, "Can't write to read-only Slice") { SIMD::Scalar.mul(dst, src, src) }
    SIMD::Scalar.negate_wrapping(dst[0, 0], src)
    SIMD::Scalar.mul(dst[0, 0], src, src)
    storage.should eq(Slice[4, 5])
  end

  it "checks each input extent before writing a lane" do
    3.times do |short|
      inputs = Array.new(3) { Slice(UInt32).new(2, 1_u32) }
      inputs[short] = inputs[short][0, 1]
      dst = Slice[4_u32, 5_u32]
      expect_raises(IndexError) do
        SIMD::Scalar.select_bits(dst, inputs[0], inputs[1], inputs[2])
      end
      dst.should eq(Slice[4_u32, 5_u32])
    end
  end

  it "rejects read-only storage before the first store" do
    storage = Slice[4_u32, 5_u32]
    dst = Slice(UInt32).new(storage.to_unsafe, storage.size, read_only: true)
    src = Slice[1_u32, 2_u32]
    expect_raises(Exception, "Can't write to read-only Slice") do
      SIMD::Scalar.clamp(dst, src, src, src)
    end
    storage.should eq(Slice[4_u32, 5_u32])
  end
end

describe "checked Scalar clamp bound scan" do
  it "checks the high slice before a short scan can run off the end" do
    expect_raises(IndexError) { SIMD::Scalar.first_invalid_clamp_bound(Slice[0, 0], Slice[1]) }
    SIMD::Scalar.first_invalid_clamp_bound(Slice[1, 4, 9], Slice[1, 3, 2]).should eq(1)
  end
end
