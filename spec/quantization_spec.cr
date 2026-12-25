require "../src/SIMD/quantization"
require "./spec-helper"
require "./support/guard-page"

# Auto and every explicit backend this CPU accepts, SSE41, AVX512 and SVE
# included. On nonempty inputs explicit requests can use extensions within
# their tier (docs/PLAN.md D4), including AVX-VNNI for AVX2 and DotProd,
# I8MM and SME2 for NEON where eligible.
private def quant_active_backends : Array(SIMD::Backend)
  [SIMD::Backend::Auto] + explicit_backends
end

private def ref_dot_u8_i8(a : Slice(UInt8), b : Slice(Int8)) : Int32
  acc = 0_i32
  a.size.times do |i|
    acc = acc &+ (a[i].to_i32 &* b[i].to_i32)
  end
  acc
end

private def ref_dot_i8_i8(a : Slice(Int8), b : Slice(Int8)) : Int32
  acc = 0_i32
  a.size.times do |i|
    acc = acc &+ (a[i].to_i32 &* b[i].to_i32)
  end
  acc
end

private def make_u8_data(n : Int32, seed : UInt32) : Slice(UInt8)
  state = seed
  Slice(UInt8).new(n) do
    state = state &* 1664525_u32 &+ 1013904223_u32
    (state >> 24).to_u8
  end
end

private def make_i8_data(n : Int32, seed : UInt32) : Slice(Int8)
  state = seed
  Slice(Int8).new(n) do
    state = state &* 1664525_u32 &+ 1013904223_u32
    ((state >> 24).to_i32 - 128).to_i8
  end
end

# Lengths below, at and around every block size the NEON kernels use: the
# 16-byte vector, the DotProd/I8MM 64-byte main loop and its 16-byte remainder
# blocks, `Auto`'s 32-byte floor for those kernels, and the I8MM gemv 32-column
# loop, each with a tail. Then the SME2 dot products' eight-step main loop
# (512 bytes at a 128-bit streaming vector length, 2,048 at 512 bits, 8,192
# at 2,048 bits) and `Auto`'s 8,192-byte floor for them, and the floors of
# the x86 VNNI kernels' eight-accumulator loops (512 and 768 bytes for
# AVX-VNNI, 2,048 for AVX-512 VNNI).
private QUANT_DOT_LENGTHS = [
  0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 80, 81,
  95, 96, 97, 111, 112, 113, 127, 128, 129, 191, 192, 193, 255, 256, 257, 511,
  512, 513, 767, 768, 769, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097,
  8191, 8192, 8193, 10_001,
]

# Lengths with a non-empty scalar tail or a partial 64-byte block, for the
# extreme-value cases.
private QUANT_EXTREME_LENGTHS = [2, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 80, 112, 127, 128, 129, 193]

# Every remainder of a 16-byte block after one, two and three blocks, after
# the 32-byte widening loop and after the 64-byte DotProd/I8MM loop. The
# AArch64 dot kernels finish such a remainder with one overlapping block
# whose already-summed lanes are masked to zero, so each `len % 16` takes its
# own mask.
private QUANT_TAIL_LENGTHS = (16..160).to_a

# Cycles the UInt8 extremes 0 and 255 against the Int8 extremes -128 and 127
# with periods 3 and 5, so every lane of every block sees every pairing.
private def make_u8_extremes(n : Int32) : Slice(UInt8)
  Slice(UInt8).new(n) { |i| i % 3 == 0 ? 0_u8 : 255_u8 }
end

private def make_i8_extremes(n : Int32, phase : Int32) : Slice(Int8)
  Slice(Int8).new(n) { |i| (i + phase) % 5 < 2 ? -128_i8 : 127_i8 }
end

# Guard-page lengths (docs/PLAN.md D7): every tail of every vector width, and
# both sides of the 64- and 128-element blocks.
private QUANT_GUARD_LENGTHS = (0..68).to_a + [127, 128, 129, 257]

# The dot products' guard lengths add the SME2 kernels' eight-step main loop
# at 128- and 512-bit streaming vector lengths, with a predicated step
# after it; one-byte elements, so each fits the guarded region on any OS.
private QUANT_DOT_GUARD_LENGTHS = QUANT_GUARD_LENGTHS + [511, 512, 513, 2047, 2048, 2049, 4097]

# A slice of `n` elements against a PROT_NONE page: starting at `start`, the
# first byte after the page before it, or ending at `finish`, the first byte
# of the page after it.
private def quant_guarded(edge : Symbol, start : UInt8*, finish : UInt8*, n : Int32, type : T.class) : Slice(T) forall T
  ptr = edge == :start ? start : finish - n * sizeof(T)
  Slice(T).new(ptr.as(T*), n)
end

private def make_quant_f32_data(n : Int32, seed : Int32) : Slice(Float32)
  Slice(Float32).new(n) do |i|
    (((i * 37 + seed * 19) % 257) - 128).to_f32 * 0.03125_f32
  end
end

describe SIMD::Quantization do
  describe "backends" do
    # Each call also has a bad argument (a length mismatch or a negative
    # dimension); the backend is reported first.
    it "rejects every explicit backend this CPU lacks, before any argument check" do
      [SIMD::Backend::SSE2, SIMD::Backend::SSE41, SIMD::Backend::AVX2, SIMD::Backend::AVX512, SIMD::Backend::NEON, SIMD::Backend::SVE].each do |backend|
        next if SIMD::CPU.supported?(backend)
        u8 = Slice(UInt8).new(1, 0_u8)
        i8 = Slice(Int8).empty
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Quantization.dot_u8_i8(u8, i8, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Quantization.dot_i8_i8(Slice(Int8).new(1, 0_i8), i8, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Quantization.quantize_sym_f32_to_i8(Slice(Int8).new(1, 0_i8), Slice(Float32).empty, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Quantization.dequantize_sym_i8_to_f32(Slice(Float32).new(1, 0.0_f32), i8, 1.0_f32, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Quantization.gemv_u8_i8_i32(Slice(Int32).empty, Slice(UInt8).empty, i8, -1, 0, backend: backend) }
      end
    end
  end

  describe "dot_u8_i8" do
    it "matches exact reference across lengths and unaligned offsets on all backends" do
      QUANT_DOT_LENGTHS.each do |n|
        a_full = make_u8_data(n + 7, 0x1122_3344_u32 &+ n.to_u32)
        b_full = make_i8_data(n + 7, 0x5566_7788_u32 &+ n.to_u32)

        [0, 1, 3, 7].each do |off|
          a = a_full[off, n]
          b = b_full[off, n]
          expected = ref_dot_u8_i8(a, b)

          quant_active_backends.each do |backend|
            SIMD::Quantization.dot_u8_i8(a, b, backend: backend).should eq(expected)
          end
        end
      end
    end

    it "matches the reference at every remainder of a 16-byte block on all backends" do
      QUANT_TAIL_LENGTHS.each do |n|
        a = make_u8_data(n, 0x0BAD_F00D_u32 &+ n.to_u32)
        b = make_i8_data(n, 0x7E57_7A11_u32 &+ n.to_u32)
        expected = ref_dot_u8_i8(a, b)
        quant_active_backends.each do |backend|
          SIMD::Quantization.dot_u8_i8(a, b, backend: backend).should eq(expected)
        end
      end
    end

    it "has zero Int16 saturation bugs at extreme 255 * -128 and 255 * 127 pairs" do
      QUANT_EXTREME_LENGTHS.each do |n|
        a_max = Slice(UInt8).new(n, 255_u8)
        b_min = Slice(Int8).new(n, -128_i8)
        b_max = Slice(Int8).new(n, 127_i8)
        exp_neg = (n.to_i64 * 255_i64 * -128_i64).to_i32!
        exp_pos = (n.to_i64 * 255_i64 * 127_i64).to_i32!

        quant_active_backends.each do |backend|
          SIMD::Quantization.dot_u8_i8(a_max, b_min, backend: backend).should eq(exp_neg)
          SIMD::Quantization.dot_u8_i8(a_max, b_max, backend: backend).should eq(exp_pos)
        end
      end
    end

    it "matches the reference on mixed 0 / 255 x -128 / 127 extremes in every lane" do
      QUANT_EXTREME_LENGTHS.each do |n|
        a = make_u8_extremes(n)
        [0, 1, 2].each do |phase|
          b = make_i8_extremes(n, phase)
          expected = ref_dot_u8_i8(a, b)
          quant_active_backends.each do |backend|
            SIMD::Quantization.dot_u8_i8(a, b, backend: backend).should eq(expected)
          end
        end
      end
    end

    it "wraps Int32 identically across all backends on large accumulations" do
      n = 100_003
      a = Slice(UInt8).new(n, 255_u8)
      b = Slice(Int8).new(n, 127_i8)
      expected = ref_dot_u8_i8(a, b)
      expected.should be < 0 # confirms wrapping occurred

      quant_active_backends.each do |backend|
        SIMD::Quantization.dot_u8_i8(a, b, backend: backend).should eq(expected)
      end
    end

    it "wraps inside every 32-bit accumulator lane, not only in the final sum" do
      # 2^22 + 15 elements: each of the 16 usdot lanes collects n / 16
      # products of 255 * +-127/128, well past 2^32, plus a scalar tail.
      n = 4_194_319
      a = Slice(UInt8).new(n, 255_u8)
      [127_i8, -128_i8].each do |v|
        b = Slice(Int8).new(n, v)
        expected = (n.to_i64 * 255_i64 * v.to_i64).to_i32!
        quant_active_backends.each do |backend|
          SIMD::Quantization.dot_u8_i8(a, b, backend: backend).should eq(expected)
        end
      end
    end

    it "accepts read-only inputs and raises on length mismatch" do
      a = Slice(UInt8).new(Pointer(UInt8).malloc(16, 10_u8), 16, read_only: true)
      b = Slice(Int8).new(Pointer(Int8).malloc(16, -3_i8), 16, read_only: true)
      quant_active_backends.each do |backend|
        SIMD::Quantization.dot_u8_i8(a, b, backend: backend).should eq(-480_i32)
      end

      expect_raises(ArgumentError) do
        SIMD::Quantization.dot_u8_i8(Slice(UInt8).new(4, 1_u8), Slice(Int8).new(5, 1_i8))
      end
    end
  end

  describe "dot_i8_i8" do
    it "matches the reference at every remainder of a 16-byte block on all backends" do
      QUANT_TAIL_LENGTHS.each do |n|
        a = make_i8_data(n, 0x5EED_0001_u32 &+ n.to_u32)
        b = make_i8_data(n, 0x5EED_0002_u32 &+ n.to_u32)
        expected = ref_dot_i8_i8(a, b)
        quant_active_backends.each do |backend|
          SIMD::Quantization.dot_i8_i8(a, b, backend: backend).should eq(expected)
        end
      end
    end

    it "matches exact reference across lengths and unaligned offsets on all backends" do
      QUANT_DOT_LENGTHS.each do |n|
        a_full = make_i8_data(n + 7, 0xCAFE_BABE_u32 &+ n.to_u32)
        b_full = make_i8_data(n + 7, 0xDEAD_BEEF_u32 &+ n.to_u32)

        [0, 1, 3, 7].each do |off|
          a = a_full[off, n]
          b = b_full[off, n]
          expected = ref_dot_i8_i8(a, b)

          quant_active_backends.each do |backend|
            SIMD::Quantization.dot_i8_i8(a, b, backend: backend).should eq(expected)
          end
        end
      end
    end

    it "has zero saturation or bias bugs at -128 * -128, -128 * 127, and 127 * 127" do
      QUANT_EXTREME_LENGTHS.each do |n|
        v_min = Slice(Int8).new(n, -128_i8)
        v_max = Slice(Int8).new(n, 127_i8)

        exp_mm = (n.to_i64 * -128_i64 * -128_i64).to_i32!
        exp_mp = (n.to_i64 * -128_i64 * 127_i64).to_i32!
        exp_pp = (n.to_i64 * 127_i64 * 127_i64).to_i32!

        quant_active_backends.each do |backend|
          SIMD::Quantization.dot_i8_i8(v_min, v_min, backend: backend).should eq(exp_mm)
          SIMD::Quantization.dot_i8_i8(v_min, v_max, backend: backend).should eq(exp_mp)
          SIMD::Quantization.dot_i8_i8(v_max, v_min, backend: backend).should eq(exp_mp)
          SIMD::Quantization.dot_i8_i8(v_max, v_max, backend: backend).should eq(exp_pp)
        end
      end
    end

    it "wraps Int32 identically across all backends on large accumulations" do
      n = 200_005
      a = Slice(Int8).new(n, -128_i8)
      b = Slice(Int8).new(n, -128_i8)
      expected = ref_dot_i8_i8(a, b)
      expected.should be < 0 # confirms wrapping occurred

      quant_active_backends.each do |backend|
        SIMD::Quantization.dot_i8_i8(a, b, backend: backend).should eq(expected)
      end
    end

    it "matches the reference on mixed -128 / 127 extremes in every lane" do
      QUANT_EXTREME_LENGTHS.each do |n|
        a = make_i8_extremes(n, 0)
        [1, 2, 3].each do |phase|
          b = make_i8_extremes(n, phase)
          expected = ref_dot_i8_i8(a, b)
          quant_active_backends.each do |backend|
            SIMD::Quantization.dot_i8_i8(a, b, backend: backend).should eq(expected)
          end
        end
      end
    end

    it "wraps inside every 32-bit accumulator lane, not only in the final sum" do
      # 2^22 + 15 elements of -128 * -128: each of the 16 sdot lanes collects
      # n / 16 products of 16384, past 2^32, plus a scalar tail.
      n = 4_194_319
      a = Slice(Int8).new(n, -128_i8)
      expected = (n.to_i64 * 16_384_i64).to_i32!
      quant_active_backends.each do |backend|
        SIMD::Quantization.dot_i8_i8(a, a, backend: backend).should eq(expected)
      end
    end

    it "raises on length mismatch" do
      expect_raises(ArgumentError) do
        SIMD::Quantization.dot_i8_i8(Slice(Int8).new(3, 1_i8), Slice(Int8).new(4, 1_i8))
      end
    end
  end

  describe "quantize_sym_f32_to_i8" do
    it "matches scalar reference bit-for-bit across lengths with canary protection" do
      canary = 0x5A_i8
      lengths = [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129]

      lengths.each do |n|
        src = make_quant_f32_data(n, n + 7)
        ref_dst = Slice(Int8).new(n, 0_i8)
        ref_scale = SIMD::Quantization.quantize_sym_f32_to_i8(ref_dst, src, backend: SIMD::Backend::Scalar)

        quant_active_backends.each do |backend|
          buf = Slice(Int8).new(n + 1, canary)
          dst = buf[0, n]
          scale = SIMD::Quantization.quantize_sym_f32_to_i8(dst, src, backend: backend)
          buf[n].should eq(canary)
          scale.unsafe_as(UInt32).should eq(ref_scale.unsafe_as(UInt32))
          n.times do |i|
            dst[i].should eq(ref_dst[i])
            dst[i].should be >= -127_i8
            dst[i].should be <= 127_i8
          end
        end
      end
    end

    it "rounds exact ties to even across backends under default rounding" do
      # With max_abs = 127.0_f32, inv_scale = 1.0_f32 exactly, so half-way ties are exact.
      src = Slice(Float32).new(32, 0.0_f32)
      vals = [127.0_f32, -127.0_f32, 0.5_f32, 1.5_f32, 2.5_f32, 3.5_f32, -0.5_f32, -1.5_f32, -2.5_f32, -3.5_f32]
      vals.each_with_index { |v, i| src[i] = v }
      expected = [127_i8, -127_i8, 0_i8, 2_i8, 2_i8, 4_i8, 0_i8, -2_i8, -2_i8, -4_i8]

      quant_active_backends.each do |backend|
        dst = Slice(Int8).new(32, 99_i8)
        scale = SIMD::Quantization.quantize_sym_f32_to_i8(dst, src, backend: backend)
        scale.should eq(1.0_f32)
        expected.each_with_index do |exp, i|
          dst[i].should eq(exp)
        end
      end
    end

    it "handles all-zero and negative-zero inputs by filling dst with 0_i8 and returning 0.0_f32" do
      [1, 16, 33].each do |n|
        src = Slice(Float32).new(n) { |i| i.even? ? 0.0_f32 : -0.0_f32 }
        quant_active_backends.each do |backend|
          dst = Slice(Int8).new(n, 77_i8)
          scale = SIMD::Quantization.quantize_sym_f32_to_i8(dst, src, backend: backend)
          scale.should eq(0.0_f32)
          dst.each { |v| v.should eq(0_i8) }
        end
      end
    end

    it "handles subnormal inputs without overflowing inv_scale" do
      src = Slice(Float32).new(19, 1.0e-42_f32)
      src[0] = -1.0e-42_f32
      src[18] = 0.0_f32
      quant_active_backends.each do |backend|
        dst = Slice(Int8).new(19, 0_i8)
        scale = SIMD::Quantization.quantize_sym_f32_to_i8(dst, src, backend: backend)
        scale.finite?.should be_true
        dst[0].should eq(-127_i8)
        dst[1].should eq(127_i8)
        dst[18].should eq(0_i8)
      end
    end

    it "raises ArgumentError on NaN, +Inf, and -Inf at any lane position" do
      [Float32::NAN, Float32::INFINITY, -Float32::INFINITY].each do |bad|
        [0, 5, 15, 16, 33].each do |pos|
          src = Slice(Float32).new(35, 1.0_f32)
          src[pos] = bad
          dst = Slice(Int8).new(35, 0_i8)

          quant_active_backends.each do |backend|
            expect_raises(ArgumentError, /non-finite/) do
              SIMD::Quantization.quantize_sym_f32_to_i8(dst, src, backend: backend)
            end
          end
        end
      end
    end

    it "validates writable empty dst, length mismatch, and overlapping buffers" do
      ro_empty = Slice(Int8).new(Pointer(Int8).null, 0, read_only: true)
      empty_f32 = Slice(Float32).empty
      expect_raises(ArgumentError) { SIMD::Quantization.quantize_sym_f32_to_i8(ro_empty, empty_f32) }

      expect_raises(ArgumentError) do
        SIMD::Quantization.quantize_sym_f32_to_i8(Slice(Int8).new(4, 0_i8), Slice(Float32).new(5, 1.0_f32))
      end

      raw = Bytes.new(64, 0_u8)
      src = Slice(Float32).new(raw.to_unsafe.as(Pointer(Float32)), 16)
      dst_same = Slice(Int8).new(raw.to_unsafe.as(Pointer(Int8)), 16)
      dst_partial = Slice(Int8).new((raw.to_unsafe + 32).as(Pointer(Int8)), 16)
      expect_raises(ArgumentError) { SIMD::Quantization.quantize_sym_f32_to_i8(dst_same, src) }
      expect_raises(ArgumentError) { SIMD::Quantization.quantize_sym_f32_to_i8(dst_partial, src) }
    end
  end

  describe "dequantize_sym_i8_to_f32" do
    it "matches exact Float32 product across all 256 Int8 values and lengths with canary" do
      canary = 0x5A5A_5A5A_u32.unsafe_as(Float32)
      lengths = [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 256, 259]
      scales = [0.0_f32, 1.0_f32, -0.5_f32, 0.03125_f32, 1.0_f32 / 127.0_f32]

      lengths.each do |n|
        src = Slice(Int8).new(n) { |i| ((i % 256) - 128).to_i8 }
        scales.each do |scale|
          quant_active_backends.each do |backend|
            buf = Slice(Float32).new(n + 1, canary)
            dst = buf[0, n]
            SIMD::Quantization.dequantize_sym_i8_to_f32(dst, src, scale, backend: backend)
            buf[n].unsafe_as(UInt32).should eq(canary.unsafe_as(UInt32))
            n.times do |i|
              expected = src[i].to_f32 * scale
              dst[i].unsafe_as(UInt32).should eq(expected.unsafe_as(UInt32))
            end
          end
        end
      end
    end

    it "round-trips with quantize_sym_f32_to_i8 within half-step error" do
      n = 97
      src = make_quant_f32_data(n, 42)
      quant_active_backends.each do |backend|
        q = Slice(Int8).new(n, 0_i8)
        deq = Slice(Float32).new(n, 0.0_f32)
        scale = SIMD::Quantization.quantize_sym_f32_to_i8(q, src, backend: backend)
        SIMD::Quantization.dequantize_sym_i8_to_f32(deq, q, scale, backend: backend)
        bound = scale * 0.5_f32 + 1.0e-5_f32
        n.times do |i|
          (deq[i] - src[i]).abs.should be <= bound
        end
      end
    end

    it "validates writable empty dst, length mismatch, and overlapping buffers" do
      ro_empty = Slice(Float32).new(Pointer(Float32).null, 0, read_only: true)
      empty_i8 = Slice(Int8).empty
      expect_raises(ArgumentError) { SIMD::Quantization.dequantize_sym_i8_to_f32(ro_empty, empty_i8, 1.0_f32) }

      expect_raises(ArgumentError) do
        SIMD::Quantization.dequantize_sym_i8_to_f32(Slice(Float32).new(4, 0.0_f32), Slice(Int8).new(5, 0_i8), 1.0_f32)
      end

      raw = Bytes.new(64, 0_u8)
      dst = Slice(Float32).new(raw.to_unsafe.as(Pointer(Float32)), 16)
      src_overlap = Slice(Int8).new((raw.to_unsafe + 16).as(Pointer(Int8)), 16)
      expect_raises(ArgumentError) { SIMD::Quantization.dequantize_sym_i8_to_f32(dst, src_overlap, 1.0_f32) }
    end
  end

  describe "gemv_u8_i8_i32" do
    # Five rows exercise both AVX512-VNNI paths where eligible. The 4-row
    # kernel masks tails from 2 columns after a full 64-column block and
    # from 16 without one. The one-row path always needs 16 to mask a tail.
    # The sweep covers every remainder and up to two full blocks.
    it "matches row-wise dot_u8_i8 at every column count to 160 on all backends" do
      m = 5
      (1..160).each do |k|
        a = make_u8_data(m * k, 0x6E3F_0001_u32 &+ k.to_u32)
        x = make_i8_data(k, 0x6E3F_0002_u32 &+ k.to_u32)
        expected = Array(Int32).new(m) { |r| ref_dot_u8_i8(a[r * k, k], x) }
        quant_active_backends.each do |backend|
          y = Slice(Int32).new(m, 0_i32)
          SIMD::Quantization.gemv_u8_i8_i32(y, a, x, m, k, backend: backend)
          y.to_a.should eq(expected)
        end
      end
    end

    it "matches exact row-wise dot_u8_i8 across shapes with canary protection" do
      canary = 0x1357_2468_i32
      shapes = [
        {0, 0},
        {0, 17},
        {5, 0},
        {1, 1},
        {1, 65},
        {3, 33},
        {4, 7},
        {4, 8},
        {4, 15},
        {4, 16},
        {4, 17},
        {4, 31},
        {4, 32},
        {4, 33},
        {4, 47},
        {4, 48},
        {4, 49},
        {4, 64},
        {4, 65},
        {6, 80},
        {8, 96},
        {5, 112},
        {5, 129},
        {7, 130},
        {9, 63},
        {11, 255},
        {4, 256},
        {12, 193},
      ]

      shapes.each do |m, k|
        a = make_u8_data(m * k, 0xA5A5_0001_u32 &+ (m * 31 + k).to_u32)
        x = make_i8_data(k, 0x5A5A_0002_u32 &+ k.to_u32)
        expected = Array(Int32).new(m) do |r|
          k == 0 ? 0_i32 : ref_dot_u8_i8(a[r * k, k], x)
        end

        quant_active_backends.each do |backend|
          buf = Slice(Int32).new(m + 1, canary)
          y = buf[0, m]
          SIMD::Quantization.gemv_u8_i8_i32(y, a, x, m, k, backend: backend)
          buf[m].should eq(canary)
          m.times do |r|
            y[r].should eq(expected[r])
          end
        end
      end
    end

    it "has zero Int16 saturation bugs in 4-row micro-kernel and tail rows" do
      m = 7
      k = 131
      a = Slice(UInt8).new(m * k, 255_u8)
      x = Slice(Int8).new(k, -128_i8)
      expected = (k.to_i64 * 255_i64 * -128_i64).to_i32!

      quant_active_backends.each do |backend|
        y = Slice(Int32).new(m, 0_i32)
        SIMD::Quantization.gemv_u8_i8_i32(y, a, x, m, k, backend: backend)
        m.times { |r| y[r].should eq(expected) }
      end
    end

    it "matches row-wise references on mixed 0 / 255 x -128 / 127 extremes" do
      [{4, 16}, {4, 33}, {5, 48}, {7, 63}, {6, 97}, {9, 131}].each do |m, k|
        # Shift the UInt8 pattern per row so the rows differ.
        a = Slice(UInt8).new(m * k) { |i| (i // k + i % k) % 3 == 0 ? 0_u8 : 255_u8 }
        x = make_i8_extremes(k, m)
        expected = Array(Int32).new(m) { |r| ref_dot_u8_i8(a[r * k, k], x) }
        quant_active_backends.each do |backend|
          y = Slice(Int32).new(m, 0_i32)
          SIMD::Quantization.gemv_u8_i8_i32(y, a, x, m, k, backend: backend)
          m.times { |r| y[r].should eq(expected[r]) }
        end
      end
    end

    # Explicit NEON and SVE use SME2 wherever one pass fits. With a 64-byte
    # streaming vector, a pass covers 64 rows for k < 512 and m >= 64, and
    # 16 rows otherwise. Auto also checks the shape. The NEON set handles
    # leftover rows. Test both sides of the pass, step and layout boundaries.
    it "matches row-wise dot_u8_i8 around SME2's passes, steps and layout switch" do
      canary = 0x2468_1357_i32
      [15, 16, 17, 63, 64, 65, 128, 257].each do |m|
        [1, 63, 64, 65, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2049].each do |k|
          a = make_u8_data(m * k, 0x53E2_0001_u32 &+ (m * 4099 + k).to_u32)
          x = make_i8_data(k, 0x53E2_0002_u32 &+ k.to_u32)
          expected = Array(Int32).new(m) { |r| ref_dot_u8_i8(a[r * k, k], x) }
          quant_active_backends.each do |backend|
            buf = Slice(Int32).new(m + 1, canary)
            y = buf[0, m]
            SIMD::Quantization.gemv_u8_i8_i32(y, a, x, m, k, backend: backend)
            buf[m].should eq(canary)
            y.to_a.should eq(expected), "m=#{m} k=#{k} #{backend}"
          end
        end
      end
    end

    it "wraps the sums of SME2's passes and the NEON rows after them" do
      # 65 rows: whole passes at every streaming vector length to 2,048 bits
      # and at least one row after them; each row's total passes -2^31.
      m = 65
      k = 70_001
      a = Slice(UInt8).new(m * k, 255_u8)
      x = Slice(Int8).new(k, -128_i8)
      expected = (k.to_i64 * 255_i64 * -128_i64).to_i32!
      quant_active_backends.each do |backend|
        y = Slice(Int32).new(m, 0_i32)
        SIMD::Quantization.gemv_u8_i8_i32(y, a, x, m, k, backend: backend)
        m.times { |r| y[r].should eq(expected) }
      end
    end

    it "wraps inside every 32-bit accumulator lane of the micro-kernel and tail row" do
      # k = 2^20 + 15: each of a row's 8 usdot lanes collects k / 8 products
      # of 255 * -128, past -2^31. Row 4 takes the single-row tail path.
      m = 5
      k = 1_048_591
      a = Slice(UInt8).new(m * k, 255_u8)
      x = Slice(Int8).new(k, -128_i8)
      expected = (k.to_i64 * 255_i64 * -128_i64).to_i32!
      quant_active_backends.each do |backend|
        y = Slice(Int32).new(m, 0_i32)
        SIMD::Quantization.gemv_u8_i8_i32(y, a, x, m, k, backend: backend)
        m.times { |r| y[r].should eq(expected) }
      end
    end

    it "validates writable empty y, negative/overflow dimensions, and overlapping buffers" do
      ro_empty = Slice(Int32).new(Pointer(Int32).null, 0, read_only: true)
      expect_raises(ArgumentError) do
        SIMD::Quantization.gemv_u8_i8_i32(ro_empty, Slice(UInt8).empty, Slice(Int8).empty, 0, 0)
      end

      y = Slice(Int32).new(4, 0_i32)
      a = Slice(UInt8).new(16, 1_u8)
      x = Slice(Int8).new(4, 1_i8)

      expect_raises(ArgumentError) { SIMD::Quantization.gemv_u8_i8_i32(y, a, x, -1, 4) }
      expect_raises(ArgumentError) { SIMD::Quantization.gemv_u8_i8_i32(y, a, x, 4, -1) }
      expect_raises(ArgumentError) { SIMD::Quantization.gemv_u8_i8_i32(y, a, x, 4, 5) }
      expect_raises(ArgumentError) { SIMD::Quantization.gemv_u8_i8_i32(y, a, x, 3, 4) }

      # Int64-guarded dimension overflow (100_000 * 100_000 overflows Int32)
      expect_raises(ArgumentError) do
        SIMD::Quantization.gemv_u8_i8_i32(Slice(Int32).new(100_000, 0_i32), a, Slice(Int8).new(100_000, 0_i8), 100_000, 100_000)
      end

      # Overlap y with a and y with x
      raw = Bytes.new(64, 0_u8)
      y_ov = Slice(Int32).new(raw.to_unsafe.as(Pointer(Int32)), 4)
      a_ov = Slice(UInt8).new(raw.to_unsafe, 16)
      x_ov = Slice(Int8).new(raw.to_unsafe.as(Pointer(Int8)), 4)
      expect_raises(ArgumentError) { SIMD::Quantization.gemv_u8_i8_i32(y_ov, a_ov, x, 4, 4) }
      expect_raises(ArgumentError) { SIMD::Quantization.gemv_u8_i8_i32(y_ov, a, x_ov, 4, 4) }
    end
  end

  # Every operation at every backend, with each buffer against a PROT_NONE
  # page on one side and then the other, so a read or write outside it faults.
  describe "guard pages" do
    it "keeps dot_u8_i8 and dot_i8_i8 inside their inputs" do
      Test::Support.with_guarded_start do |a_start|
        Test::Support.with_guarded_end do |a_end|
          Test::Support.with_guarded_start do |b_start|
            Test::Support.with_guarded_end do |b_end|
              QUANT_DOT_GUARD_LENGTHS.each do |n|
                u8 = make_u8_data(n, 0x0D07_0001_u32 &+ n.to_u32)
                i8 = make_i8_data(n, 0x0D07_0002_u32 &+ n.to_u32)
                rhs = make_i8_data(n, 0x0D07_0003_u32 &+ n.to_u32)
                expected_u8 = ref_dot_u8_i8(u8, rhs)
                expected_i8 = ref_dot_i8_i8(i8, rhs)
                [:start, :end].each do |edge|
                  ga = quant_guarded(edge, a_start, a_end, n, UInt8)
                  gb = quant_guarded(edge, b_start, b_end, n, Int8)
                  u8.copy_to(ga)
                  rhs.copy_to(gb)
                  ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
                    SIMD::Quantization.dot_u8_i8(ga, gb, backend: backend).should eq(expected_u8)
                  end
                  gi = quant_guarded(edge, a_start, a_end, n, Int8)
                  i8.copy_to(gi)
                  ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
                    SIMD::Quantization.dot_i8_i8(gi, gb, backend: backend).should eq(expected_i8)
                  end
                end
              end
            end
          end
        end
      end
    end

    it "keeps quantize_sym_f32_to_i8 and dequantize_sym_i8_to_f32 inside their buffers" do
      Test::Support.with_guarded_start do |d_start|
        Test::Support.with_guarded_end do |d_end|
          Test::Support.with_guarded_start do |s_start|
            Test::Support.with_guarded_end do |s_end|
              QUANT_GUARD_LENGTHS.each do |n|
                src = make_quant_f32_data(n, n + 11)
                ref_q = Slice(Int8).new(n, 0_i8)
                ref_scale = SIMD::Quantization.quantize_sym_f32_to_i8(ref_q, src, backend: SIMD::Backend::Scalar)
                scale = 0.03125_f32
                [:start, :end].each do |edge|
                  gsrc = quant_guarded(edge, s_start, s_end, n, Float32)
                  gdst = quant_guarded(edge, d_start, d_end, n, Int8)
                  src.copy_to(gsrc)
                  ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
                    gdst.fill(0x5A_i8)
                    got = SIMD::Quantization.quantize_sym_f32_to_i8(gdst, gsrc, backend: backend)
                    got.unsafe_as(UInt32).should eq(ref_scale.unsafe_as(UInt32))
                    gdst.should eq(ref_q)
                  end

                  gq = quant_guarded(edge, s_start, s_end, n, Int8)
                  gf = quant_guarded(edge, d_start, d_end, n, Float32)
                  ref_q.copy_to(gq)
                  ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
                    gf.fill(-1.0_f32)
                    SIMD::Quantization.dequantize_sym_i8_to_f32(gf, gq, scale, backend: backend)
                    n.times do |i|
                      gf[i].unsafe_as(UInt32).should eq((ref_q[i].to_f32 * scale).unsafe_as(UInt32))
                    end
                  end
                end
              end
            end
          end
        end
      end
    end

    # SME2's passes, with the rows after them and the last step of k, against
    # both edges of each buffer: the shapes whose A fits before the guard page.
    it "keeps SME2's gemv_u8_i8_i32 inside y, A and x" do
      limit = Test::Support.guarded_bytes
      Test::Support.with_guarded_start do |y_start|
        Test::Support.with_guarded_end do |y_end|
          Test::Support.with_guarded_start do |a_start|
            Test::Support.with_guarded_end do |a_end|
              Test::Support.with_guarded_start do |x_start|
                Test::Support.with_guarded_end do |x_end|
                  [16, 17, 64, 65].each do |m|
                    [1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513].each do |k|
                      next if m * k > limit
                      a = make_u8_data(m * k, 0x53E2_0E01_u32 &+ (m * 4099 + k).to_u32)
                      x = make_i8_data(k, 0x53E2_0E02_u32 &+ k.to_u32)
                      expected = Array(Int32).new(m) { |r| ref_dot_u8_i8(a[r * k, k], x) }
                      [:start, :end].each do |edge|
                        gy = quant_guarded(edge, y_start, y_end, m, Int32)
                        ga = quant_guarded(edge, a_start, a_end, m * k, UInt8)
                        gx = quant_guarded(edge, x_start, x_end, k, Int8)
                        a.copy_to(ga)
                        x.copy_to(gx)
                        quant_active_backends.each do |backend|
                          gy.fill(0x1357_2468_i32)
                          SIMD::Quantization.gemv_u8_i8_i32(gy, ga, gx, m, k, backend: backend)
                          gy.to_a.should eq(expected)
                        end
                      end
                    end
                  end
                end
              end
            end
          end
        end
      end
    end

    it "keeps gemv_u8_i8_i32 inside y, A and x" do
      Test::Support.with_guarded_start do |y_start|
        Test::Support.with_guarded_end do |y_end|
          Test::Support.with_guarded_start do |a_start|
            Test::Support.with_guarded_end do |a_end|
              Test::Support.with_guarded_start do |x_start|
                Test::Support.with_guarded_end do |x_end|
                  # One row, the 4-row micro-kernel, and 4 rows plus one.
                  [1, 4, 5].each do |m|
                    QUANT_GUARD_LENGTHS.each do |k|
                      a = make_u8_data(m * k, 0x0E07_0001_u32 &+ (m * 31 + k).to_u32)
                      x = make_i8_data(k, 0x0E07_0002_u32 &+ k.to_u32)
                      expected = Array(Int32).new(m) { |r| k == 0 ? 0_i32 : ref_dot_u8_i8(a[r * k, k], x) }
                      [:start, :end].each do |edge|
                        gy = quant_guarded(edge, y_start, y_end, m, Int32)
                        ga = quant_guarded(edge, a_start, a_end, m * k, UInt8)
                        gx = quant_guarded(edge, x_start, x_end, k, Int8)
                        a.copy_to(ga)
                        x.copy_to(gx)
                        ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
                          gy.fill(0x1357_2468_i32)
                          SIMD::Quantization.gemv_u8_i8_i32(gy, ga, gx, m, k, backend: backend)
                          gy.to_a.should eq(expected)
                        end
                      end
                    end
                  end
                end
              end
            end
          end
        end
      end
    end
  end
end
