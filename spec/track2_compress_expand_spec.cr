require "./spec_helper"
require "./support/guard_page"

private def canonical_mask(len : Int32, &block : Int32 -> Bool) : Bytes
  bytes = Bytes.new((len + 7) // 8, 0_u8)
  len.times do |i|
    bytes[i >> 3] |= (1_u8 << (i & 7)) if yield i
  end
  bytes
end

private def mask_from_pattern(len : Int32, byte_val : UInt8) : Bytes
  nbytes = (len + 7) // 8
  bytes = Bytes.new(nbytes, byte_val)
  rem = len & 7
  if rem != 0 && nbytes > 0
    bytes[nbytes - 1] &= (0xff_u8 >> (8 - rem))
  end
  bytes
end

private def random_mask(len : Int32, seed : UInt64) : Bytes
  state = seed == 0_u64 ? 0x9e3779b97f4a7c15_u64 : seed
  nbytes = (len + 7) // 8
  bytes = Bytes.new(nbytes, 0_u8)
  nbytes.times do |i|
    state ^= state << 13
    state ^= state >> 7
    state ^= state << 17
    bytes[i] = (state & 0xff_u64).to_u8
  end
  rem = len & 7
  if rem != 0 && nbytes > 0
    bytes[nbytes - 1] &= (0xff_u8 >> (8 - rem))
  end
  bytes
end

private def ref_compress(src : Slice(T), mask : Bytes) : Array(T) forall T
  out = Array(T).new
  src.size.times do |i|
    out << src[i] if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
  end
  out
end

private def ref_expand(src : Slice(T), mask : Bytes, dst_len : Int32) : Array(T) forall T
  out = Array(T).new(dst_len, T.zero)
  s = 0
  dst_len.times do |i|
    if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
      out[i] = src[s]
      s += 1
    else
      out[i] = T.zero
    end
  end
  out
end

# Auto and every explicit backend this CPU accepts, SSE41, AVX512 and SVE
# included: an explicit backend runs the best kernel at or below its tier, at
# every length (docs/PLAN.md D4).
private def test_backends : Array(SIMD::Backend)
  [SIMD::Backend::Auto] + explicit_backends
end

# `n` elements of `T` ending at the guard page (`at_end`) or starting right
# after one.
private def guarded_slice(ptr : UInt8*, n : Int32, at_end : Bool, _type : T.class) : Slice(T) forall T
  base = at_end ? ptr - n * sizeof(T) : ptr
  Slice(T).new(base.as(Pointer(T)), n)
end

private def make_value(t : UInt8.class, i : Int32) : UInt8
  ((i * 37 + 13) & 0xff).to_u8
end

private def make_value(t : Int8.class, i : Int32) : Int8
  (((i * 37 + 13) & 0xff) - 128).to_i8
end

private def make_value(t : UInt16.class, i : Int32) : UInt16
  ((i * 1021 + 257) & 0xffff).to_u16
end

private def make_value(t : Int16.class, i : Int32) : Int16
  (((i * 1021 + 257) & 0xffff) - 32768).to_i16
end

private def make_value(t : UInt32.class, i : Int32) : UInt32
  (i.to_u32 &* 2654435761_u32) ^ 0x13579bdf_u32
end

private def make_value(t : Int32.class, i : Int32) : Int32
  ((i.to_u32 &* 2654435761_u32) ^ 0x13579bdf_u32).unsafe_as(Int32)
end

private def make_value(t : UInt64.class, i : Int32) : UInt64
  (i.to_u64 &* 0x9e3779b97f4a7c15_u64) ^ 0x0123456789abcdef_u64
end

private def make_value(t : Int64.class, i : Int32) : Int64
  ((i.to_u64 &* 0x9e3779b97f4a7c15_u64) ^ 0x0123456789abcdef_u64).unsafe_as(Int64)
end

private def make_value(t : Float32.class, i : Int32) : Float32
  ((i - 64) * 1.25_f32 + 0.125_f32)
end

private def make_value(t : Float64.class, i : Int32) : Float64
  ((i - 64) * 1.25_f64 + 0.0625_f64)
end

private def canary_value(t : UInt8.class) : UInt8
  0xa5_u8
end

private def canary_value(t : Int8.class) : Int8
  -91_i8
end

private def canary_value(t : UInt16.class) : UInt16
  0xa55a_u16
end

private def canary_value(t : Int16.class) : Int16
  -23206_i16
end

private def canary_value(t : UInt32.class) : UInt32
  0xdeadbeef_u32
end

private def canary_value(t : Int32.class) : Int32
  -559038737_i32
end

private def canary_value(t : UInt64.class) : UInt64
  0xdeadbeefcafebabe_u64
end

private def canary_value(t : Int64.class) : Int64
  -2401053088876216593_i64
end

private def canary_value(t : Float32.class) : Float32
  -12345.625_f32
end

private def canary_value(t : Float64.class) : Float64
  -987654321.125_f64
end

describe "SIMD.compress and SIMD.expand" do
  {% for elem_type in [UInt8, Int8, UInt16, Int16, UInt32, Int32, UInt64, Int64, Float32, Float64] %}
    describe "{{elem_type}}" do
      it "matches scalar reference across lengths 0..131 + 257 and all mask patterns" do
        lengths = (0..131).to_a << 257
        backends = test_backends
        canary = canary_value({{elem_type}})

        lengths.each do |len|
          src = Slice({{elem_type}}).new(len) { |i| make_value({{elem_type}}, i) }
          masks = [
            mask_from_pattern(len, 0x00_u8),
            mask_from_pattern(len, 0xff_u8),
            mask_from_pattern(len, 0xaa_u8),
            mask_from_pattern(len, 0x55_u8),
            mask_from_pattern(len, 0x02_u8),
            canonical_mask(len) { |i| i == 0 || i == len - 1 },
            canonical_mask(len) { |i| i == len - 1 },
            canonical_mask(len) { |i| i != len // 2 },
            random_mask(len, (len + 1).to_u64 &* 0x517cc1b727220a95_u64),
          ]

          masks.each do |mask|
            expected_comp = ref_compress(src, mask)
            selected = expected_comp.size
            comp_src = Slice({{elem_type}}).new(selected) { |i| expected_comp[i] }
            expected_exp = ref_expand(comp_src, mask, len)

            backends.each do |backend|
              # Tight-fit dst for compress
              tight_dst = Slice({{elem_type}}).new(selected, canary)
              written = SIMD.compress(tight_dst, src, mask, backend: backend)
              written.should eq(selected)
              tight_dst.to_a.should eq(expected_comp)

              # Over-sized dst with canary sentinel in dst[selected...]
              extra = 37
              wide_dst = Slice({{elem_type}}).new(selected + extra, canary)
              written2 = SIMD.compress(wide_dst, src, mask, backend: backend)
              written2.should eq(selected)
              wide_dst[0, selected].to_a.should eq(expected_comp)
              extra.times do |j|
                wide_dst[selected + j].should eq(canary)
              end

              # In-place compress (an exact alias is allowed: dst.to_unsafe == src.to_unsafe)
              inplace = Slice({{elem_type}}).new(len) { |i| src[i] }
              written3 = SIMD.compress(inplace, inplace, mask, backend: backend)
              written3.should eq(selected)
              inplace[0, selected].to_a.should eq(expected_comp)
              # Elements beyond selected must remain untouched in-place too
              (selected...len).each do |j|
                inplace[j].should eq(src[j])
              end

              # Tight-fit src for expand (no read past its end) with non-zero initial dst canary
              exp_dst = Slice({{elem_type}}).new(len, canary)
              consumed = SIMD.expand(exp_dst, comp_src, mask, backend: backend)
              consumed.should eq(selected)
              exp_dst.to_a.should eq(expected_exp)
            end
          end
        end
      end

      it "supports compress_copy and expand_copy" do
        backends = test_backends
        [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 131].each do |len|
          src = Slice({{elem_type}}).new(len) { |i| make_value({{elem_type}}, i) }
          mask = random_mask(len, (len + 77).to_u64)
          expected_comp = ref_compress(src, mask)
          comp_slice = Slice({{elem_type}}).new(expected_comp.size) { |i| expected_comp[i] }
          expected_exp = ref_expand(comp_slice, mask, len)

          backends.each do |backend|
            got_comp = SIMD.compress_copy(src, mask, backend: backend)
            got_comp.to_a.should eq(expected_comp)

            got_exp = SIMD.expand_copy(got_comp, mask, len, backend: backend)
            got_exp.to_a.should eq(expected_exp)

            if (len & 7) == 0
              got_exp_default = SIMD.expand_copy(got_comp, mask, backend: backend)
              got_exp_default.to_a.should eq(expected_exp)
            end
          end
        end
      end

      # The source, the destination and the mask each abut a PROT_NONE page,
      # on one side and then the other, at every backend: tight compress,
      # in-place compress and tight expand.
      it "stays within its slices next to guard pages at lengths 0..131 on every backend" do
        backends = test_backends
        [false, true].each do |at_end|
          run = ->(ps : UInt8*, pd : UInt8*, pm : UInt8*) do
            (0..131).each do |len|
              src = Slice({{elem_type}}).new(len) { |i| make_value({{elem_type}}, i) }
              [mask_from_pattern(len, 0xef_u8), mask_from_pattern(len, 0xff_u8), random_mask(len, (len + 3).to_u64)].each do |mask|
                expected_comp = ref_compress(src, mask)
                selected = expected_comp.size
                expected_exp = ref_expand(Slice({{elem_type}}).new(selected) { |i| expected_comp[i] }, mask, len)
                g_mask = guarded_slice(pm, mask.size, at_end, UInt8)
                g_mask.copy_from(mask)

                backends.each do |backend|
                  g_src = guarded_slice(ps, len, at_end, {{elem_type}})
                  g_src.copy_from(src)
                  g_dst = guarded_slice(pd, selected, at_end, {{elem_type}})
                  SIMD.compress(g_dst, g_src, g_mask, backend: backend).should eq(selected)
                  g_dst.to_a.should eq(expected_comp)

                  g_inplace = guarded_slice(pd, len, at_end, {{elem_type}})
                  g_inplace.copy_from(src)
                  SIMD.compress(g_inplace, g_inplace, g_mask, backend: backend).should eq(selected)
                  g_inplace[0, selected].to_a.should eq(expected_comp)
                  g_inplace[selected, len - selected].should eq(src[selected, len - selected])

                  g_esrc = guarded_slice(ps, selected, at_end, {{elem_type}})
                  selected.times { |i| g_esrc[i] = expected_comp[i] }
                  g_edst = guarded_slice(pd, len, at_end, {{elem_type}})
                  SIMD.expand(g_edst, g_esrc, g_mask, backend: backend).should eq(selected)
                  g_edst.to_a.should eq(expected_exp)
                end
              end
            end
          end

          if at_end
            SIMDTestSupport.with_guarded_end do |ps|
              SIMDTestSupport.with_guarded_end do |pd|
                SIMDTestSupport.with_guarded_end { |pm| run.call(ps, pd, pm) }
              end
            end
          else
            SIMDTestSupport.with_guarded_start do |ps|
              SIMDTestSupport.with_guarded_start do |pd|
                SIMDTestSupport.with_guarded_start { |pm| run.call(ps, pd, pm) }
              end
            end
          end
        end
      end
    end
  {% end %}

  describe "Float32 and Float64 NaN and negative-zero bit preservation" do
    it "preserves exact Float32 bit patterns (NaN payloads, -0.0, +0.0, +/-Inf, subnormals)" do
      raw_bits = [
        0x00000000_u32, # +0.0
        0x80000000_u32, # -0.0
        0x7fc00001_u32, # qNaN payload 1
        0x7fc12345_u32, # qNaN custom payload
        0xffc54321_u32, # negative qNaN custom payload
        0x7f800000_u32, # +Inf
        0xff800000_u32, # -Inf
        0x00000001_u32, # smallest positive subnormal
        0x80000001_u32, # smallest negative subnormal
      ]
      len = 73
      src = Slice(Float32).new(len) { |i| raw_bits[i % raw_bits.size].unsafe_as(Float32) }
      mask = random_mask(len, 0x123456789abcdef0_u64)

      expected_comp_bits = Array(UInt32).new
      len.times do |i|
        expected_comp_bits << src[i].unsafe_as(UInt32) if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
      end
      expected_exp_bits = Array(UInt32).new(len, 0_u32)
      s = 0
      len.times do |i|
        if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
          expected_exp_bits[i] = expected_comp_bits[s]
          s += 1
        end
      end

      test_backends.each do |backend|
        comp = SIMD.compress_copy(src, mask, backend: backend)
        comp.size.should eq(expected_comp_bits.size)
        comp.size.times do |i|
          comp[i].unsafe_as(UInt32).should eq(expected_comp_bits[i])
        end

        exp = SIMD.expand_copy(comp, mask, len, backend: backend)
        exp.size.should eq(len)
        len.times do |i|
          exp[i].unsafe_as(UInt32).should eq(expected_exp_bits[i])
        end
      end
    end

    it "preserves exact Float64 bit patterns (NaN payloads, -0.0, +0.0, +/-Inf, subnormals)" do
      raw_bits = [
        0x0000000000000000_u64, # +0.0
        0x8000000000000000_u64, # -0.0
        0x7ff8000000000001_u64, # qNaN payload 1
        0x7ff8123456789abc_u64, # qNaN custom payload
        0xfff8fedcba987654_u64, # negative qNaN custom payload
        0x7ff0000000000000_u64, # +Inf
        0xfff0000000000000_u64, # -Inf
        0x0000000000000001_u64, # smallest positive subnormal
        0x8000000000000001_u64, # smallest negative subnormal
      ]
      len = 73
      src = Slice(Float64).new(len) { |i| raw_bits[i % raw_bits.size].unsafe_as(Float64) }
      mask = random_mask(len, 0xfedcba9876543210_u64)

      expected_comp_bits = Array(UInt64).new
      len.times do |i|
        expected_comp_bits << src[i].unsafe_as(UInt64) if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
      end
      expected_exp_bits = Array(UInt64).new(len, 0_u64)
      s = 0
      len.times do |i|
        if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
          expected_exp_bits[i] = expected_comp_bits[s]
          s += 1
        end
      end

      test_backends.each do |backend|
        comp = SIMD.compress_copy(src, mask, backend: backend)
        comp.size.should eq(expected_comp_bits.size)
        comp.size.times do |i|
          comp[i].unsafe_as(UInt64).should eq(expected_comp_bits[i])
        end

        exp = SIMD.expand_copy(comp, mask, len, backend: backend)
        exp.size.should eq(len)
        len.times do |i|
          exp[i].unsafe_as(UInt64).should eq(expected_exp_bits[i])
        end
      end
    end
  end

  describe "validation and aliasing checks before any write" do
    it "rejects read-only non-empty destination" do
      src = Slice(UInt32).new(8) { |i| i.to_u32 }
      mask = mask_from_pattern(8, 0x00_u8)
      ro_dst = Slice(UInt32).new(8, 0_u32, read_only: true)
      expect_raises(ArgumentError, /read-only/) do
        SIMD.compress(ro_dst, src, mask)
      end
      expect_raises(ArgumentError, /read-only/) do
        SIMD.expand(ro_dst, src, mask)
      end
    end

    it "rejects invalid mask length and non-zero high padding bits before writing" do
      src = Slice(UInt32).new(10) { |i| i.to_u32 }
      dst = Slice(UInt32).new(10, 0xdeadbeef_u32)

      bad_len_mask = Bytes.new(1, 0xff_u8)
      expect_raises(ArgumentError, /mask length/) do
        SIMD.compress(dst, src, bad_len_mask)
      end
      dst.all? { |v| v == 0xdeadbeef_u32 }.should be_true

      bad_pad_mask = Bytes[0xff_u8, 0x04_u8] # bit 10 is out of range for len=10
      expect_raises(ArgumentError, /padding/) do
        SIMD.compress(dst, src, bad_pad_mask)
      end
      dst.all? { |v| v == 0xdeadbeef_u32 }.should be_true

      expect_raises(ArgumentError, /padding/) do
        SIMD.expand(dst, src, bad_pad_mask)
      end
      dst.all? { |v| v == 0xdeadbeef_u32 }.should be_true
    end

    it "rejects insufficient destination capacity in compress without writing" do
      src = Slice(UInt32).new(16) { |i| i.to_u32 }
      mask = mask_from_pattern(16, 0xff_u8) # 16 selected
      dst = Slice(UInt32).new(15, 0xcafebabe_u32)
      expect_raises(ArgumentError, /destination too small/) do
        SIMD.compress(dst, src, mask)
      end
      dst.all? { |v| v == 0xcafebabe_u32 }.should be_true
    end

    it "rejects insufficient source capacity in expand without writing" do
      src = Slice(UInt32).new(15) { |i| i.to_u32 }
      mask = mask_from_pattern(16, 0xff_u8) # 16 needed
      dst = Slice(UInt32).new(16, 0xcafebabe_u32)
      expect_raises(ArgumentError, /source too small/) do
        SIMD.expand(dst, src, mask)
      end
      dst.all? { |v| v == 0xcafebabe_u32 }.should be_true
    end

    it "rejects partial overlap in compress and any overlap in expand" do
      buf = Slice(UInt32).new(32) { |i| i.to_u32 }
      mask = mask_from_pattern(16, 0xaa_u8)

      # compress: partial overlap (dst > src)
      expect_raises(ArgumentError, /overlap/) do
        SIMD.compress(buf[1, 16], buf[0, 16], mask)
      end

      # compress: partial overlap (dst < src)
      expect_raises(ArgumentError, /overlap/) do
        SIMD.compress(buf[0, 16], buf[1, 16], mask)
      end

      # expand: exact in-place overlap must raise
      expect_raises(ArgumentError, /overlap/) do
        SIMD.expand(buf[0, 16], buf[0, 16], mask)
      end

      # expand: partial overlap must raise
      expect_raises(ArgumentError, /overlap/) do
        SIMD.expand(buf[0, 16], buf[4, 16], mask)
      end

      # dst overlapping mask must raise for both compress and expand
      byte_buf = Bytes.new(32, 0_u8)
      expect_raises(ArgumentError, /overlap/) do
        SIMD.compress(byte_buf[0, 16], byte_buf[16, 16], byte_buf[0, 2])
      end
      expect_raises(ArgumentError, /overlap/) do
        SIMD.expand(byte_buf[0, 16], byte_buf[16, 16], byte_buf[0, 2])
      end
    end

    it "validates unsupported explicit backend even on empty inputs" do
      empty = Slice(UInt32).empty
      empty_mask = Bytes.empty
      unsupported = [SIMD::Backend::SSE2, SIMD::Backend::SSE41, SIMD::Backend::AVX2, SIMD::Backend::AVX512, SIMD::Backend::NEON, SIMD::Backend::SVE].reject do |b|
        SIMD::CPU.supported?(b)
      end
      unsupported.each do |backend|
        expect_raises(ArgumentError, /unsupported SIMD backend/) do
          SIMD.compress(empty, empty, empty_mask, backend: backend)
        end
        expect_raises(ArgumentError, /unsupported SIMD backend/) do
          SIMD.expand(empty, empty, empty_mask, backend: backend)
        end
      end
    end

    # Each call also has a bad argument (a mask of the wrong length); the
    # backend is reported first.
    it "rejects every explicit backend this CPU lacks, before any argument check" do
      src = Slice(UInt32).new(10) { |i| i.to_u32 }
      dst = Slice(UInt32).new(10, 0_u32)
      bad_mask = Bytes.new(1, 0xff_u8)
      [SIMD::Backend::SSE2, SIMD::Backend::SSE41, SIMD::Backend::AVX2, SIMD::Backend::AVX512, SIMD::Backend::NEON, SIMD::Backend::SVE].each do |backend|
        next if SIMD::CPU.supported?(backend)
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.compress(dst, src, bad_mask, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.compress_copy(src, bad_mask, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.expand(dst, src, bad_mask, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.expand_copy(src, bad_mask, 10, backend: backend) }
      end
    end
  end
end
