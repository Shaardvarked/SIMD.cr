require "./spec_helper"
require "./support/guard_page"

private module Track3CLMULOracle
  def self.clmul64(a : UInt64, b : UInt64) : {UInt64, UInt64}
    lo = 0_u64
    hi = 0_u64
    64.times do |i|
      if ((b >> i) & 1_u64) != 0_u64
        lo ^= (a << i)
        hi ^= (a >> (64 - i)) if i > 0
      end
    end
    {lo, hi}
  end

  def self.prefix_xor(mask : UInt64) : UInt64
    res = 0_u64
    parity = 0_u64
    64.times do |i|
      parity ^= ((mask >> i) & 1_u64)
      res |= (parity << i)
    end
    res
  end

  def self.crc32c(data : Bytes, init : UInt32 = 0_u32) : UInt32
    crc = init ^ 0xFFFF_FFFF_u32
    data.each do |byte|
      crc ^= byte.to_u32
      8.times do
        if (crc & 1_u32) != 0_u32
          crc = (crc >> 1) ^ 0x82F6_3B78_u32
        else
          crc >>= 1
        end
      end
    end
    crc ^ 0xFFFF_FFFF_u32
  end

  # Independent Intel SDM Vol. 2A GF2P8AFFINEQB reference:
  #   FOR b := 0 TO 7: retbyte.bit[b] := parity(x & matrix.byte[7 - b]) ^ imm8.bit[b]
  def self.gf2p8affine_byte(x : UInt8, matrix : UInt64, imm : UInt8) : UInt8
    out = 0_u8
    8.times do |b|
      row = ((matrix >> ((7 - b) * 8)) & 0xFF_u64).to_u8
      acc = 0_u8
      8.times do |k|
        acc ^= (((x & row) >> k) & 1_u8)
      end
      bit = acc ^ ((imm >> b) & 1_u8)
      out |= (bit << b)
    end
    out
  end

  def self.bit_reverse_byte(x : UInt8) : UInt8
    out = 0_u8
    8.times do |b|
      out |= (((x >> b) & 1_u8) << (7 - b))
    end
    out
  end

  # Auto and every explicit backend this CPU accepts, SSE41, AVX512 and SVE
  # included: an explicit backend runs the best kernel at or below its tier,
  # at every length (docs/PLAN.md D4).
  def self.test_backends : Array(SIMD::Backend)
    [SIMD::Backend::Auto] + explicit_backends
  end

  # Every explicit backend this CPU/OS rejects.
  def self.unsupported_backends : Array(SIMD::Backend)
    [
      SIMD::Backend::SSE2, SIMD::Backend::SSE41, SIMD::Backend::AVX2, SIMD::Backend::AVX512,
      SIMD::Backend::NEON, SIMD::Backend::SVE,
    ].reject { |backend| SIMD::CPU.supported?(backend) }
  end

  # `n` elements of `T` that start at `ptr` (a guarded start) or end at it
  # (a guarded end).
  def self.guarded(ptr : UInt8*, n : Int32, at_end : Bool, _type : T.class) : Slice(T) forall T
    bytes = n * sizeof(T)
    Slice(T).new((at_end ? ptr - bytes : ptr).as(Pointer(T)), n)
  end

  # Runs the block with two guarded regions, both at their start or both at
  # their end.
  def self.with_guarded_pair(at_end : Bool, & : UInt8*, UInt8* ->) : Nil
    if at_end
      SIMDTestSupport.with_guarded_end do |p1|
        SIMDTestSupport.with_guarded_end { |p2| yield p1, p2 }
      end
    else
      SIMDTestSupport.with_guarded_start do |p1|
        SIMDTestSupport.with_guarded_start { |p2| yield p1, p2 }
      end
    end
  end
end

describe "Track 3 Wave 2: CLMUL, Prefix XOR, CRC-32C & GFNI" do
  describe "SIMD.clmul64" do
    it "matches GF(2)[x] reference on edge cases and algebraic laws across all backends" do
      pairs = [
        {0_u64, 0_u64},
        {0_u64, UInt64::MAX},
        {UInt64::MAX, 0_u64},
        {1_u64, 0x0123_4567_89AB_CDEF_u64},
        {0x0123_4567_89AB_CDEF_u64, 1_u64},
        {1_u64 << 63, 1_u64 << 63},
        {UInt64::MAX, UInt64::MAX},
        {0xAAAA_AAAA_AAAA_AAAA_u64, 0x5555_5555_5555_5555_u64},
        {0xF0E1_D2C3_B4A5_9687_u64, 0x1357_9BDF_2468_ACE0_u64},
      ]

      Track3CLMULOracle.test_backends.each do |backend|
        pairs.each do |a, b|
          expected = Track3CLMULOracle.clmul64(a, b)
          got = SIMD.clmul64(a, b, backend: backend)
          got.should eq(expected)
          # Bit 127 (hi >> 63) is always 0 since deg(a) <= 63 and deg(b) <= 63.
          (got[1] >> 63).should eq(0_u64)
          # Commutativity
          SIMD.clmul64(b, a, backend: backend).should eq(got)
        end

        # Distributivity over XOR
        a = 0xDEADBEEF_CAFEBABE_u64
        b = 0x01234567_89ABCDEF_u64
        c = 0xFEDCBA98_76543210_u64
        ab = SIMD.clmul64(a, b, backend: backend)
        ac = SIMD.clmul64(a, c, backend: backend)
        abc = SIMD.clmul64(a, b ^ c, backend: backend)
        abc.should eq({ab[0] ^ ac[0], ab[1] ^ ac[1]})
      end
    end

    it "validates explicit backend unconditionally (R7)" do
      Track3CLMULOracle.unsupported_backends.each do |bad|
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.clmul64(1_u64, 2_u64, backend: bad) }
      end
    end
  end

  describe "SIMD.prefix_xor (scalar UInt64)" do
    it "matches inclusive prefix XOR and clmul64(mask, ~0)[0] across all backends" do
      masks = [
        0_u64,
        1_u64,
        1_u64 << 63,
        UInt64::MAX,
        0x0000_0000_0000_0022_u64,
        0x5555_5555_5555_5555_u64,
        0xAAAA_AAAA_AAAA_AAAA_u64,
        0x8000_0001_0001_0001_u64,
        0x1234_5678_9ABC_DEF0_u64,
      ]

      Track3CLMULOracle.test_backends.each do |backend|
        masks.each do |m|
          expected = Track3CLMULOracle.prefix_xor(m)
          got = SIMD.prefix_xor(m, backend: backend)
          got.should eq(expected)
          got.should eq(SIMD.clmul64(m, UInt64::MAX, backend: backend)[0])
        end
      end
    end

    it "validates explicit backend unconditionally (R7)" do
      Track3CLMULOracle.unsupported_backends.each do |bad|
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.prefix_xor(0_u64, backend: bad) }
      end
    end
  end

  describe "SIMD.prefix_xor (batch Slice(UInt64))" do
    it "matches scalar reference for lengths 0..67 across all backends (verifies R2 vpunpcklqdq lane merge)" do
      [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 67].each do |len|
        src = Slice(UInt64).new(len) do |i|
          ((i.to_u64 &+ 1_u64) &* 0x9E37_79B9_7F4A_7C15_u64) ^ (i.to_u64 << 32)
        end
        expected = Slice(UInt64).new(len) { |i| Track3CLMULOracle.prefix_xor(src[i]) }

        Track3CLMULOracle.test_backends.each do |backend|
          # Out-of-place with sentinel past end (R8)
          buf = Slice(UInt64).new(len + 2, 0xCAFE_BABE_DEAD_BEEF_u64)
          dst = buf[0, len]
          SIMD.prefix_xor(dst, src, backend: backend)
          dst.should eq(expected)
          buf[len].should eq(0xCAFE_BABE_DEAD_BEEF_u64)
          buf[len + 1].should eq(0xCAFE_BABE_DEAD_BEEF_u64)

          # Exact in-place (dst == src)
          inplace = Slice(UInt64).new(len) { |i| src[i] }
          SIMD.prefix_xor(inplace, inplace, backend: backend)
          inplace.should eq(expected)
        end
      end
    end

    it "enforces validation, read-only, length mismatch, overlap, and backend checks" do
      buf = Slice(UInt64).new(16) { |i| i.to_u64 }
      ro = Slice(UInt64).new(buf.to_unsafe, buf.size, read_only: true)
      expect_raises(ArgumentError) { SIMD.prefix_xor(ro, buf) }
      expect_raises(ArgumentError) { SIMD.prefix_xor(buf[0, 8], buf[0, 7]) }
      expect_raises(ArgumentError) { SIMD.prefix_xor(buf[1, 8], buf[0, 8]) }
      expect_raises(ArgumentError) { SIMD.prefix_xor(buf[0, 8], buf[1, 8]) }

      Track3CLMULOracle.unsupported_backends.each do |bad|
        empty = Slice(UInt64).empty
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.prefix_xor(empty, empty, backend: bad) }
        # The backend is reported before the arguments.
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.prefix_xor(ro, buf, backend: bad) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.prefix_xor(buf[0, 8], buf[0, 7], backend: bad) }
      end
    end
  end

  describe "SIMD.crc32c" do
    it "matches RFC 3720 standard test vectors across all backends" do
      zeros32 = Bytes.new(32, 0x00_u8)
      ones32 = Bytes.new(32, 0xFF_u8)
      inc32 = Bytes.new(32) { |i| i.to_u8 }
      dec32 = Bytes.new(32) { |i| (31 - i).to_u8 }

      Track3CLMULOracle.test_backends.each do |backend|
        SIMD.crc32c(Bytes.empty, backend: backend).should eq(0_u32)
        SIMD.crc32c(Bytes.empty, 0x1234_5678_u32, backend: backend).should eq(0x1234_5678_u32)
        SIMD.crc32c("123456789", backend: backend).should eq(0xE306_9283_u32)
        SIMD.crc32c("123456789".to_slice, backend: backend).should eq(0xE306_9283_u32)
        SIMD.crc32c(zeros32, backend: backend).should eq(0x8A91_36AA_u32)
        SIMD.crc32c(ones32, backend: backend).should eq(0x62A8_AB43_u32)
        SIMD.crc32c(inc32, backend: backend).should eq(0x46DD_794E_u32)
        SIMD.crc32c(dec32, backend: backend).should eq(0x113F_DB5C_u32)
      end
    end

    it "matches bit-by-bit reference across all lengths 0..515 and all backends" do
      full = Fixture.bytes(515, 0x2468_ACE1_u32)
      Track3CLMULOracle.test_backends.each do |backend|
        (0..515).each do |len|
          slice = full[0, len]
          expected = Track3CLMULOracle.crc32c(slice)
          SIMD.crc32c(slice, backend: backend).should eq(expected)
        end
      end
    end

    it "supports streaming incremental init chaining across arbitrary chunk splits" do
      data = Fixture.bytes(317, 0xA5A5_5A5A_u32)
      expected = Track3CLMULOracle.crc32c(data)

      Track3CLMULOracle.test_backends.each do |backend|
        [1, 7, 15, 16, 17, 63, 64, 65, 100].each do |chunk_size|
          crc = 0_u32
          pos = 0
          while pos < data.size
            n = Math.min(chunk_size, data.size - pos)
            crc = SIMD.crc32c(data[pos, n], crc, backend: backend)
            pos += n
          end
          crc.should eq(expected)
        end
      end
    end

    it "validates explicit backend unconditionally even on empty input (R7/R16)" do
      Track3CLMULOracle.unsupported_backends.each do |bad|
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.crc32c(Bytes.empty, backend: bad) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.crc32c("", backend: bad) }
        # The backend is reported before the length check.
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.crc32c(Bytes.new(Pointer(UInt8).null, -1), backend: bad) }
      end
    end

    it "rejects forged negative-length slices with ArgumentError (RT11-02)" do
      neg_slice = Bytes.new(Pointer(UInt8).null, -1)
      Track3CLMULOracle.test_backends.each do |backend|
        expect_raises(ArgumentError, "slice length must be non-negative") do
          SIMD.crc32c(neg_slice, backend: backend)
        end
      end
    end
  end

  describe "SIMD.gf2p8affine" do
    it "matches Intel SDM bit-row semantics for identity, bit-reverse, shift, and asymmetric matrices" do
      all_bytes = Bytes.new(256) { |i| i.to_u8 }
      cases = [
        # Identity matrix: byte[7]=0x01 (bit0<-bit0), ..., byte[0]=0x80 (bit7<-bit7)
        {0x0102_0408_1020_4080_u64, 0x00_u8},
        # Identity + non-zero imm8 (XOR constant)
        {0x0102_0408_1020_4080_u64, 0x5A_u8},
        {0x0102_0408_1020_4080_u64, 0xFF_u8},
        # Bit-reverse matrix: byte[7]=0x80 (bit0<-bit7), ..., byte[0]=0x01 (bit7<-bit0)
        {0x8040_2010_0804_0201_u64, 0x00_u8},
        # Logical shift left by 1 (bit0<-0, bit1<-bit0, ..., bit7<-bit6)
        {0x0001_0204_0810_2040_u64, 0x00_u8},
        # Logical shift right by 1 (bit0<-bit1, ..., bit6<-bit7, bit7<-0)
        {0x0204_0810_2040_8000_u64, 0x00_u8},
        # Asymmetric matrices with non-zero imm8 (catches operand-order or byte-order swaps)
        {0xF1E2_D3C4_B5A6_9788_u64, 0xA5_u8},
        {0x1357_9BDF_2468_ACE0_u64, 0x3C_u8},
        {0x0000_0000_0000_0000_u64, 0xC3_u8},
      ]

      Track3CLMULOracle.test_backends.each do |backend|
        cases.each do |matrix, imm|
          expected_all = Bytes.new(256) { |i| Track3CLMULOracle.gf2p8affine_byte(i.to_u8, matrix, imm) }

          [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256].each do |len|
            src = all_bytes[0, len]
            expected = expected_all[0, len]

            # Out-of-place with trailing sentinel bytes (R8)
            buf = Bytes.new(len + 4, 0xA5_u8)
            dst = buf[0, len]
            SIMD.gf2p8affine(dst, src, matrix, imm, backend: backend)
            dst.should eq(expected)
            buf[len, 4].each { |b| b.should eq(0xA5_u8) }

            # Exact in-place
            inplace = Bytes.new(len) { |i| src[i] }
            SIMD.gf2p8affine(inplace, inplace, matrix, imm, backend: backend)
            inplace.should eq(expected)
          end
        end
      end
    end

    it "enforces validation, read-only, length mismatch, overlap, and backend checks" do
      buf = Fixture.bytes(64)
      ro = Bytes.new(buf.to_unsafe, buf.size, read_only: true)
      expect_raises(ArgumentError) { SIMD.gf2p8affine(ro, buf, 0x0102_0408_1020_4080_u64) }
      expect_raises(ArgumentError) { SIMD.gf2p8affine(buf[0, 32], buf[0, 31], 0x0102_0408_1020_4080_u64) }
      expect_raises(ArgumentError) { SIMD.gf2p8affine(buf[1, 32], buf[0, 32], 0x0102_0408_1020_4080_u64) }
      expect_raises(ArgumentError) { SIMD.gf2p8affine(buf[0, 32], buf[1, 32], 0x0102_0408_1020_4080_u64) }

      Track3CLMULOracle.unsupported_backends.each do |bad|
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.gf2p8affine(Bytes.empty, Bytes.empty, 0_u64, backend: bad) }
        # The backend is reported before the arguments.
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.gf2p8affine(ro, buf, 0_u64, backend: bad) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.gf2p8affine(buf[0, 32], buf[0, 31], 0_u64, backend: bad) }
      end
    end
  end

  describe "SIMD.bit_reverse_bytes" do
    it "reverses all 8 bits per byte across lengths 0..259 and all backends" do
      src_full = Bytes.new(259) { |i| (i & 0xFF).to_u8 }
      exp_full = Bytes.new(259) { |i| Track3CLMULOracle.bit_reverse_byte(src_full[i]) }

      Track3CLMULOracle.test_backends.each do |backend|
        [0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 259].each do |len|
          src = src_full[0, len]
          expected = exp_full[0, len]

          buf = Bytes.new(len + 4, 0x5A_u8)
          dst = buf[0, len]
          SIMD.bit_reverse_bytes(dst, src, backend: backend)
          dst.should eq(expected)
          buf[len, 4].each { |b| b.should eq(0x5A_u8) }

          # Exact in-place and involution check
          SIMD.bit_reverse_bytes(dst, dst, backend: backend)
          dst.should eq(src)
        end
      end
    end

    it "enforces validation, read-only, length mismatch, overlap, and backend checks" do
      buf = Fixture.bytes(64)
      ro = Bytes.new(buf.to_unsafe, buf.size, read_only: true)
      expect_raises(ArgumentError) { SIMD.bit_reverse_bytes(ro, buf) }
      expect_raises(ArgumentError) { SIMD.bit_reverse_bytes(buf[0, 32], buf[0, 31]) }
      expect_raises(ArgumentError) { SIMD.bit_reverse_bytes(buf[1, 32], buf[0, 32]) }
      expect_raises(ArgumentError) { SIMD.bit_reverse_bytes(buf[0, 32], buf[1, 32]) }

      Track3CLMULOracle.unsupported_backends.each do |bad|
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.bit_reverse_bytes(Bytes.empty, Bytes.empty, backend: bad) }
        # The backend is reported before the arguments.
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.bit_reverse_bytes(ro, buf, backend: bad) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD.bit_reverse_bytes(buf[0, 32], buf[0, 31], backend: bad) }
      end
    end
  end

  # Every backend's kernels stay inside their slices: each region abuts an
  # inaccessible page at its start or at its end, out of place and in place.
  # Lengths cover two blocks of the widest kernel (64 bytes, 8 words) and
  # every tail.
  describe "guard pages" do
    it "never reads or writes past either end of prefix_xor, crc32c, gf2p8affine and bit_reverse_bytes slices" do
      matrix = 0xF1E2_D3C4_B5A6_9788_u64
      imm = 0xA5_u8
      [false, true].each do |at_end|
        Track3CLMULOracle.with_guarded_pair(at_end) do |p1, p2|
          (0..40).each do |n|
            src = Track3CLMULOracle.guarded(p1, n, at_end, UInt64)
            n.times { |i| src[i] = ((i.to_u64 &+ 1_u64) &* 0x9E37_79B9_7F4A_7C15_u64) ^ (i.to_u64 << 32) }
            expected = Slice(UInt64).new(n) { |i| Track3CLMULOracle.prefix_xor(src[i]) }
            Track3CLMULOracle.test_backends.each do |backend|
              dst = Track3CLMULOracle.guarded(p2, n, at_end, UInt64)
              dst.fill(0_u64)
              SIMD.prefix_xor(dst, src, backend: backend)
              dst.should eq(expected)
              dst.copy_from(src)
              SIMD.prefix_xor(dst, dst, backend: backend)
              dst.should eq(expected)
            end
          end

          (0..135).each do |n|
            src = Track3CLMULOracle.guarded(p1, n, at_end, UInt8)
            n.times { |i| src[i] = (i &* 37 &+ 11).to_u8! }
            crc = Track3CLMULOracle.crc32c(src, 0x1234_5678_u32)
            affine = Bytes.new(n) { |i| Track3CLMULOracle.gf2p8affine_byte(src[i], matrix, imm) }
            reversed = Bytes.new(n) { |i| Track3CLMULOracle.bit_reverse_byte(src[i]) }
            Track3CLMULOracle.test_backends.each do |backend|
              SIMD.crc32c(src, 0x1234_5678_u32, backend: backend).should eq(crc)

              dst = Track3CLMULOracle.guarded(p2, n, at_end, UInt8)
              SIMD.gf2p8affine(dst, src, matrix, imm, backend: backend)
              dst.should eq(affine)
              dst.copy_from(src)
              SIMD.gf2p8affine(dst, dst, matrix, imm, backend: backend)
              dst.should eq(affine)

              SIMD.bit_reverse_bytes(dst, src, backend: backend)
              dst.should eq(reversed)
              dst.copy_from(src)
              SIMD.bit_reverse_bytes(dst, dst, backend: backend)
              dst.should eq(reversed)
            end
          end
        end
      end
    end
  end
end
