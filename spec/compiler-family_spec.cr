require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/compiler-fixtures/family-graphs"

module Test::Family::Length::Probe
  SIMD::Kernel::Compiler.compile_family :rt4_01_any_zero_u8, params: {input: Bytes}, element_type: UInt8 do
    x = load(:input)
    hit = x == 0_u8
    any_match(hit)
  end
end

describe "checked generated SIMD families" do
  it "runs UInt8 and UInt16 graphs through checked scalar, native and automatic paths" do
    [0, 1, 15, 16, 17, 31, 32, 33, 1025].each do |n|
      input = Bytes.new(n) { |i| ((i * 107) & 255).to_u8 }
      yes = Bytes.new(n, 0xff_u8)
      no = Bytes.new(n, 0x55_u8)
      expected = Bytes.new(n) { |i| input[i] >= 40 && input[i] <= 170 ? yes[i] : no[i] }
      first = input.index { |v| v >= 40 && v <= 170 }
      [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto].each do |backend|
        next unless SIMD::CPU.supported?(backend)
        result = Bytes.new(n)
        SIMD::X86::Family::Generated.family_byte_union(result, input, 40_u8, 170_u8, yes, no, backend: backend).should eq(first)
        result.should eq(expected)
      end
      word = Slice(UInt16).new(n) { |i| ((i * 1009 + 65530) & 65535).to_u16 }
      y_word = Slice(UInt16).new(n, 11_u16)
      n_word = Slice(UInt16).new(n, 42_u16)
      expected_word = Slice(UInt16).new(n) { |i| v = ((word[i].to_u32 + 11) & 65535).to_u16; v >= 250 && v <= 34000 ? 11_u16 : 42_u16 }
      first_word = word.index { |v| result = ((v.to_u32 + 11) & 65535); result >= 250 && result <= 34000 }
      [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto].each do |backend|
        next unless SIMD::CPU.supported?(backend)
        result = Slice(UInt16).new(n)
        SIMD::X86::Family::Generated.family_word_arithmetic(result, word, 250_u16, 34000_u16, y_word, n_word, backend: backend).should eq(first_word)
        result.should eq(expected_word)
      end
    end
  end
  it "validates before writing and preserves exact aliases while allowing reader overlap" do
    input = Bytes.new(36) { |i| ((i * 71) & 255).to_u8 }
    yes = Bytes.new(36, 0xee_u8)
    no = Bytes.new(36, 0x11_u8)
    destination = Bytes.new(36, 0x77_u8)
    expect_raises(ArgumentError, /destination length/) do
      SIMD::X86::Family::Generated.family_byte_union(destination[0, 35], input, 10_u8, 200_u8, yes, no)
    end
    destination.all?(&.== 0x77_u8).should be_true
    expect_raises(ArgumentError, /source length/) do
      SIMD::X86::Family::Generated.family_byte_union(destination, input, 10_u8, 200_u8, yes[0, 35], no)
    end
    destination.all?(&.== 0x77_u8).should be_true
    expect_raises(ArgumentError, /invalid inclusive range/) do
      SIMD::X86::Family::Generated.family_byte_union(destination, input, 200_u8, 10_u8, yes, no)
    end
    destination.all?(&.== 0x77_u8).should be_true
    # NEON and the x86 tiers are mutually exclusive, so some tier is always unsupported.
    unsupported = SIMD::Backend.values.find { |b| !SIMD::CPU.supported?(b) }.not_nil!
    expect_raises(ArgumentError, /unsupported SIMD backend for this CPU/) do
      SIMD::X86::Family::Generated.family_byte_union(destination, input, 10_u8, 200_u8, yes, no, backend: unsupported)
    end
    destination.all?(&.== 0x77_u8).should be_true
    readonly = Slice(UInt8).new(destination.to_unsafe, destination.size, read_only: true)
    expect_raises(ArgumentError, /read-only/) do
      SIMD::X86::Family::Generated.family_byte_union(readonly, input, 10_u8, 200_u8, yes, no)
    end
    source = Bytes.new(37) { |i| ((i * 17) & 255).to_u8 }
    expect_raises(ArgumentError, /partial overlap/) do
      SIMD::X86::Family::Generated.family_byte_union(source[1, 36], source[0, 36], 10_u8, 200_u8, yes, no)
    end
    expected_alias = Bytes.new(36) { |i| input[i] >= 10 && input[i] <= 200 ? 0xee_u8 : 0x11_u8 }
    [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
      next unless SIMD::CPU.supported?(backend)
      aliased = input.dup
      SIMD::X86::Family::Generated.family_byte_union(aliased, aliased, 10_u8, 200_u8, yes, no, backend: backend)
      aliased.should eq(expected_alias)
    end
    shared = Bytes.new(37) { |i| ((i * 13) & 255).to_u8 }
    SIMD::X86::Family::Generated.family_byte_union(destination, input, 10_u8, 200_u8,
      shared[0, 36], shared[1, 36], backend: SIMD::Backend::Scalar)
  end

  it "treats empty interior subslices and adjacent slices as non-overlapping in SIMD::Validation" do
    buf = Bytes.new(16)
    empty_mid = buf[8, 0]
    SIMD::Validation.regions_overlap?(empty_mid, buf).should be_false
    SIMD::Validation.regions_overlap?(buf, empty_mid).should be_false
    SIMD::Validation.regions_overlap?(empty_mid, empty_mid).should be_false

    SIMD::Validation.regions_overlap?(buf[0, 8], buf[8, 8]).should be_false
    SIMD::Validation.regions_overlap?(buf[8, 8], buf[0, 8]).should be_false
    SIMD::Validation.regions_overlap?(buf[0, 9], buf[8, 8]).should be_true
  end

  it "validates 1-source family and packed family buffers without duplicate checks" do
    buf = Bytes.new(17)
    dst = Bytes.new(16)
    SIMD::Kernel::Compiler.validate_family_buffers!(dst, buf[0, 16])
    SIMD::Kernel::Compiler.validate_family_buffers!(buf[0, 16], buf[0, 16])
    expect_raises(ArgumentError, /read-only/) { SIMD::Kernel::Compiler.validate_family_buffers!(Slice(UInt8).new(buf.to_unsafe, 0, read_only: true), buf[8, 0]) }

    expect_raises(ArgumentError, /destination length mismatch/) do
      SIMD::Kernel::Compiler.validate_family_buffers!(dst[0, 15], buf[0, 16])
    end
    readonly_dst = Slice(UInt8).new(dst.to_unsafe, dst.size, read_only: true)
    expect_raises(ArgumentError, /read-only/) do
      SIMD::Kernel::Compiler.validate_family_buffers!(readonly_dst, buf[0, 16])
    end
    expect_raises(ArgumentError, /partial overlap with destination/) do
      SIMD::Kernel::Compiler.validate_family_buffers!(buf[1, 16], buf[0, 16])
    end

    packed = Bytes.new(2)
    SIMD::Kernel::Compiler.validate_packed_family_buffers!(packed, buf[0, 16])
    SIMD::Kernel::Compiler.validate_packed_family_buffers!(Bytes.new(0), Bytes.new(0))

    expect_raises(ArgumentError, /packed destination length mismatch/) do
      SIMD::Kernel::Compiler.validate_packed_family_buffers!(Bytes.new(1), buf[0, 16])
    end
    readonly_packed = Slice(UInt8).new(packed.to_unsafe, packed.size, read_only: true)
    expect_raises(ArgumentError, /read-only/) do
      SIMD::Kernel::Compiler.validate_packed_family_buffers!(readonly_packed, buf[0, 16])
    end
    expect_raises(ArgumentError, /packed output overlaps source/) do
      SIMD::Kernel::Compiler.validate_packed_family_buffers!(buf[0, 2], buf[0, 16])
    end
  end

  it "raises ArgumentError rather than OverflowError for large mismatched lane lengths" do
    huge = Bytes.new(Pointer(UInt8).new(0x1000_u64), 1_000_000_000)
    small = Bytes.new(16)

    expect_raises(ArgumentError, /source length mismatch/) do
      SIMD::Kernel::Compiler.validate_lanes_family_buffers!({small}, {huge, small}, {1, 3}, {1})
    end
    expect_raises(ArgumentError, /destination length mismatch/) do
      SIMD::Kernel::Compiler.validate_lanes_family_buffers!({small}, {huge}, {1}, {3})
    end
  end

  it "rejects negative and Int32::MIN slice lengths with ArgumentError across all family validators and SIMD::Validation" do
    valid_u8 = Bytes.new(8)
    valid_f32 = Slice(Float32).new(8)

    [-1, Int32::MIN].each do |neg_len|
      neg_u8 = Slice(UInt8).new(Pointer(UInt8).null, neg_len)
      neg_f32 = Slice(Float32).new(Pointer(Float32).null, neg_len)

      # 1-arg reduction family on Auto and Scalar
      [SIMD::Backend::Auto, SIMD::Backend::Scalar].each do |backend|
        expect_raises(ArgumentError, /negative slice length/) do
          Test::Family::Length::Probe.rt4_01_any_zero_u8(neg_u8, backend: backend)
        end
      end

      # Direct family_validation helpers
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_reduction_sources!(neg_u8)
      end
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_reduction_sources!(neg_f32)
      end
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_reduction_sources!(neg_u8, neg_u8)
      end
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_mixed_reduction_sources!(neg_u8, neg_f32)
      end
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_family_buffers!(neg_u8, neg_u8)
      end
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_family_buffers!(neg_u8, neg_u8, neg_u8)
      end
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_mixed_family_buffers!(neg_f32, neg_u8, neg_f32)
      end
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_multi_family_buffers!({neg_f32}, neg_u8, neg_f32)
      end
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_multi_family_buffers!(Tuple.new, neg_u8)
      end
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_lanes_family_buffers!({neg_u8}, {neg_u8}, {1})
      end
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_lanes_family_buffers!({neg_u8}, {neg_u8}, {2}, {1})
      end
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_packed_family_buffers!(valid_u8, neg_u8)
      end
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_packed_family_buffers!(neg_u8, valid_u8)
      end
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_packed_family_buffers!(valid_u8, neg_u8, neg_u8)
      end
      expect_raises(ArgumentError, /negative slice length/) do
        SIMD::Kernel::Compiler.validate_packed_family_buffers!(neg_u8, valid_u8, valid_u8)
      end

      # SIMD::Validation helpers (must raise ArgumentError, not OverflowError)
      expect_raises(ArgumentError, /non-negative/) do
        SIMD::Validation.bytesize_u64(neg_u8)
      end
      expect_raises(ArgumentError, /non-negative/) do
        SIMD::Validation.bytesize_u64(neg_f32)
      end
      expect_raises(ArgumentError, /non-negative/) do
        SIMD::Validation.regions_overlap?(neg_u8, valid_u8)
      end
      expect_raises(ArgumentError, /non-negative/) do
        SIMD::Validation.regions_overlap?(valid_u8, neg_u8)
      end
      expect_raises(ArgumentError, /non-negative/) do
        SIMD::Validation.regions_overlap?(neg_f32, valid_f32)
      end
    end
  end
end
