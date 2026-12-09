require "./spec_helper"
require "./support/guard_page"

# P1-12: Guard-page boundary verification (guarded_start + guarded_end) across
# lengths 0..130 for Track 1-4 public APIs to guarantee zero under-read,
# under-write, over-read, or over-write past logical slice bounds.
private module Phase4GuardHelper
  def self.slice_at(ptr : UInt8*, n : Int32, at_end : Bool, _type : T.class) : Slice(T) forall T
    bytes = n * sizeof(T)
    base = at_end ? (ptr - bytes) : ptr
    Slice(T).new(base.as(Pointer(T)), n)
  end

  def self.with_both_guards(& : UInt8*, UInt8*, UInt8*, Bool ->)
    SIMDTestSupport.with_guarded_start do |p1|
      SIMDTestSupport.with_guarded_start do |p2|
        SIMDTestSupport.with_guarded_start do |p3|
          yield p1, p2, p3, false
        end
      end
    end
    SIMDTestSupport.with_guarded_end do |p1|
      SIMDTestSupport.with_guarded_end do |p2|
        SIMDTestSupport.with_guarded_end do |p3|
          yield p1, p2, p3, true
        end
      end
    end
  end
end

describe "P1-12: Guard-page boundary safety across lengths 0..130" do
  it "never over-reads or over-writes on Track 1 core byte search, packed masks, and numeric ops" do
    Phase4GuardHelper.with_both_guards do |p1, p2, p3, at_end|
      (0..130).each do |n|
        # Byte search
        hay = Phase4GuardHelper.slice_at(p1, n, at_end, UInt8)
        n.times { |i| hay[i] = ((i * 7 + 3) & 0x7F).to_u8 }
        hay[n - 1] = 0xFE_u8 if n > 0
        SIMD.find_byte(hay, 0xFE_u8).should eq(n > 0 ? n - 1 : nil)
        SIMD.count_byte(hay, 0xFE_u8).should eq(n > 0 ? 1 : 0)

        # Packed masks
        pbytes = (n + 7) // 8
        lanes = Phase4GuardHelper.slice_at(p1, n, at_end, UInt8)
        n.times { |i| lanes[i] = (i & 1) == 0 ? 0xFF_u8 : 0x00_u8 }
        packed = Phase4GuardHelper.slice_at(p2, pbytes, at_end, UInt8)
        unpacked = Phase4GuardHelper.slice_at(p3, n, at_end, UInt8)
        SIMD.pack_mask(packed, lanes)
        SIMD.unpack_mask(unpacked, packed)
        unpacked.should eq(lanes)
        SIMD.mask_and_packed(packed, packed, packed, n)

        # Numeric Float32 ops
        a = Phase4GuardHelper.slice_at(p1, n, at_end, Float32)
        b = Phase4GuardHelper.slice_at(p2, n, at_end, Float32)
        dst = Phase4GuardHelper.slice_at(p3, n, at_end, Float32)
        n.times do |i|
          a[i] = (i % 13 + 1).to_f32
          b[i] = (i % 7 + 2).to_f32
        end
        SIMD.add(dst, a, b)
        SIMD.sub(dst, a, b)
        SIMD.mul(dst, a, b)
        SIMD.min_num(dst, a, b)
        SIMD.max_num(dst, a, b)
        SIMD.sqrt(dst, a)
      end
    end
  end

  # The kernels explicit backends now reach at every length (docs/PLAN.md D4):
  # SSE41's SSSE3 and SSE4.1 kernels, find_any_of's nibble kernels, the SVE2
  # MATCH kernel of find_any2, find_any3 and find_any_of, and
  # count_byte_class's AVX2+POPCNT kernel, at every backend.
  it "never over-reads or over-writes on Track 1's SSE41-tier, nibble, MATCH and POPCNT kernels at every backend" do
    backends = [SIMD::Backend::Auto] + explicit_backends
    exact = Bytes[0x09, 0x30, 0x41, 0x5F, 0x7A, 0xFE]
    verified = Bytes.new(12) { |i| i == 11 ? 0xFE_u8 : (i &* 9 &+ 0x21).to_u8 }
    four = Bytes[0x80, 0x81, 0x82, 0xFE]
    Phase4GuardHelper.with_both_guards do |p1, p2, p3, at_end|
      (0..130).each do |n|
        hay = Phase4GuardHelper.slice_at(p1, n, at_end, UInt8)
        n.times { |i| hay[i] = ((i * 7 + 3) & 0x7F).to_u8 }
        hay[n - 1] = 0xFE_u8 if n > 0
        table = Phase4GuardHelper.slice_at(p2, 16, at_end, UInt8)
        16.times { |i| table[i] = (i * 13 + 1).to_u8 }
        lookup = Phase4GuardHelper.slice_at(p3, n, at_end, UInt8)
        expected_lookup = Bytes.new(n) { |i| hay[i] < 16 ? table[hay[i]] : 0_u8 }
        backends.each do |backend|
          SIMD.find_any_of(hay, exact, backend: backend).should eq(SIMD.find_any_of(hay, exact, backend: SIMD::Backend::Scalar))
          SIMD.find_any_of(hay, verified, backend: backend).should eq(SIMD.find_any_of(hay, verified, backend: SIMD::Backend::Scalar))
          SIMD.find_any_of(hay, four, backend: backend).should eq(n > 0 ? n - 1 : nil)
          SIMD.find_any2(hay, 0x80_u8, 0xFE_u8, backend: backend).should eq(n > 0 ? n - 1 : nil)
          SIMD.find_any3(hay, 0x80_u8, 0x81_u8, 0xFE_u8, backend: backend).should eq(n > 0 ? n - 1 : nil)
          SIMD::ByteClass.each do |byte_class|
            SIMD.count_byte_class(hay, byte_class, backend: backend).should eq(SIMD::Scalar.count_byte_class(hay, byte_class))
          end
          SIMD.lookup16_zero(lookup, table, hay, backend: backend)
          lookup.should eq(expected_lookup)
        end

        src16 = Phase4GuardHelper.slice_at(p1, n, at_end, Int16)
        n.times { |i| src16[i] = (i &* 4099 &- 30000).to_i16! }
        dst16 = Phase4GuardHelper.slice_at(p3, n, at_end, Int16)
        expected16 = Slice(Int16).new(n) { |i| src16[i] < 0 ? 0_i16 &- src16[i] : src16[i] }
        backends.each do |backend|
          SIMD.abs_wrapping(dst16, src16, backend: backend)
          dst16.should eq(expected16)
        end

        {% for type in [Int32, UInt32] %}
          a = Phase4GuardHelper.slice_at(p1, n, at_end, {{type}})
          b = Phase4GuardHelper.slice_at(p2, n, at_end, {{type}})
          dst = Phase4GuardHelper.slice_at(p3, n, at_end, {{type}})
          n.times do |i|
            a[i] = {{type}}.new!(i &* 2_654_435_761_u32 &+ 7)
            b[i] = {{type}}.new!(i &* 40_503_u32 &- 3)
          end
          {% for name in [:min, :max, :mul] %}
            expected = Slice({{type}}).new(n)
            SIMD::Scalar.{{name.id}}(expected, a, b)
            backends.each do |backend|
              SIMD.{{name.id}}(dst, a, b, backend: backend)
              dst.should eq(expected)
            end
          {% end %}
        {% end %}
      end
    end
  end

  it "never over-reads or over-writes on Track 2 UTF8, Base64, JSON, CLMUL, and compress/expand" do
    Phase4GuardHelper.with_both_guards do |p1, p2, p3, at_end|
      (0..130).each do |n|
        # UTF8
        u = Phase4GuardHelper.slice_at(p1, n, at_end, UInt8)
        n.times { |i| u[i] = (0x41 + (i % 26)).to_u8 }
        SIMD::UTF8.valid?(u).should be_true

        # Base64 encode & decode
        enc_len = SIMD::Base64.encoded_size(n)
        enc = Phase4GuardHelper.slice_at(p2, enc_len, at_end, UInt8)
        dec = Phase4GuardHelper.slice_at(p3, SIMD::Base64.max_decoded_size(enc_len), at_end, UInt8)
        written = SIMD::Base64.encode(enc, u)
        written.should eq(enc_len)
        decoded = SIMD::Base64.decode(dec, enc)
        decoded.should eq(n)
        dec[0, decoded].should eq(u)

        # JSON structural indexing
        js = Phase4GuardHelper.slice_at(p1, n, at_end, UInt8)
        pattern = "{[1,2]:3,4} "
        n.times { |i| js[i] = pattern.byte_at(i % pattern.bytesize) }
        idx_out = Phase4GuardHelper.slice_at(p2, n, at_end, UInt32)
        SIMD::JSON.index_structural(idx_out, js)

        # CLMUL: crc32c, gf2p8affine, bit_reverse_bytes, prefix_xor
        SIMD.crc32c(u)
        dst_b = Phase4GuardHelper.slice_at(p2, n, at_end, UInt8)
        SIMD.gf2p8affine(dst_b, u, 0x0102_0408_1020_4080_u64, 0_u8)
        SIMD.bit_reverse_bytes(dst_b, u)

        u64_src = Phase4GuardHelper.slice_at(p1, n, at_end, UInt64)
        u64_dst = Phase4GuardHelper.slice_at(p2, n, at_end, UInt64)
        n.times { |i| u64_src[i] = (i.to_u64 * 0x0101_0101_u64) ^ 0x55AA_u64 }
        SIMD.prefix_xor(u64_dst, u64_src)

        # Compress / Expand (UInt32)
        pbytes = (n + 7) // 8
        c_src = Phase4GuardHelper.slice_at(p1, n, at_end, UInt32)
        c_dst = Phase4GuardHelper.slice_at(p2, n, at_end, UInt32)
        c_mask = Phase4GuardHelper.slice_at(p3, pbytes, at_end, UInt8)
        n.times { |i| c_src[i] = (i + 1).to_u32 }
        pbytes.times { |i| c_mask[i] = 0x55_u8 }
        if pbytes > 0 && (n & 7) != 0
          c_mask[pbytes - 1] &= ((1_u8 << (n & 7)) - 1_u8)
        end
        kept = SIMD.compress(c_dst, c_src, c_mask)
        e_dst = Phase4GuardHelper.slice_at(p1, n, at_end, UInt32)
        SIMD.expand(e_dst, c_dst[0, kept], c_mask)
      end
    end
  end

  it "never over-reads or over-writes on Track 3 Distances and Track 4 FP16/BF16, Math, and Complex" do
    Phase4GuardHelper.with_both_guards do |p1, p2, p3, at_end|
      (0..130).each do |n|
        # Distances (Bytes)
        da = Phase4GuardHelper.slice_at(p1, n, at_end, UInt8)
        db = Phase4GuardHelper.slice_at(p2, n, at_end, UInt8)
        n.times do |i|
          da[i] = (i & 0xFF).to_u8
          db[i] = ((i ^ 0x3C) & 0xFF).to_u8
        end
        SIMD.hamming_bits(da, db)
        SIMD.hamming_bytes(da, db)
        SIMD.jaccard_bits(da, db)
        SIMD.tanimoto_distance_bits(da, db)

        # FP16 & BF16
        f_src = Phase4GuardHelper.slice_at(p1, n, at_end, Float32)
        h_buf = Phase4GuardHelper.slice_at(p2, n, at_end, UInt16)
        f_dst = Phase4GuardHelper.slice_at(p3, n, at_end, Float32)
        n.times { |i| f_src[i] = ((i % 19) - 9).to_f32 * 0.25_f32 }

        SIMD::FP16.from_f32(h_buf, f_src)
        SIMD::FP16.to_f32(f_dst, h_buf)
        SIMD::FP16.dot_f32(h_buf, h_buf)
        SIMD::FP16.l2_squared_f32(h_buf, h_buf)

        SIMD::BF16.from_f32(h_buf, f_src)
        SIMD::BF16.to_f32(f_dst, h_buf)
        SIMD::BF16.dot_f32(h_buf, h_buf)
        SIMD::BF16.l2_squared_f32(h_buf, h_buf)

        # Math (use positive values for log_f32 as well)
        m_src = Phase4GuardHelper.slice_at(p1, n, at_end, Float32)
        m_d1 = Phase4GuardHelper.slice_at(p2, n, at_end, Float32)
        m_d2 = Phase4GuardHelper.slice_at(p3, n, at_end, Float32)
        n.times { |i| m_src[i] = (i % 17 + 1).to_f32 * 0.25_f32 }
        SIMD::Math.exp_f32(m_d1, m_src)
        SIMD::Math.log_f32(m_d1, m_src)
        SIMD::Math.sin_f32(m_d1, m_src)
        SIMD::Math.cos_f32(m_d1, m_src)
        SIMD::Math.sincos_f32(m_d1, m_d2, m_src)
        SIMD::Math.tanh_f32(m_d1, m_src)
        SIMD::Math.sigmoid_f32(m_d1, m_src)

        # Complex (even element lengths = 2 * pairs; test pairs = n // 2 so lengths cover 0..130)
        even_n = n & ~1
        pairs = even_n // 2
        ca32 = Phase4GuardHelper.slice_at(p1, even_n, at_end, Float32)
        cb32 = Phase4GuardHelper.slice_at(p2, even_n, at_end, Float32)
        cd32 = Phase4GuardHelper.slice_at(p3, even_n, at_end, Float32)
        even_n.times do |i|
          ca32[i] = (i % 11 - 5).to_f32
          cb32[i] = (i % 7 - 3).to_f32
        end
        SIMD::Complex.mul_f32(cd32, ca32, cb32)
        SIMD::Complex.mul_conj_f32(cd32, ca32, cb32)
        cm32 = Phase4GuardHelper.slice_at(p3, pairs, at_end, Float32)
        SIMD::Complex.magnitude_sq_f32(cm32, ca32)

        ca64 = Phase4GuardHelper.slice_at(p1, even_n, at_end, Float64)
        cb64 = Phase4GuardHelper.slice_at(p2, even_n, at_end, Float64)
        cd64 = Phase4GuardHelper.slice_at(p3, even_n, at_end, Float64)
        even_n.times do |i|
          ca64[i] = (i % 11 - 5).to_f64
          cb64[i] = (i % 7 - 3).to_f64
        end
        SIMD::Complex.mul_f64(cd64, ca64, cb64)
        SIMD::Complex.mul_conj_f64(cd64, ca64, cb64)
        cm64 = Phase4GuardHelper.slice_at(p3, pairs, at_end, Float64)
        SIMD::Complex.magnitude_sq_f64(cm64, ca64)
      end
    end
  end
end
