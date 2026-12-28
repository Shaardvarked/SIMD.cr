require "./spec-helper"
require "./support/guard-page"

# Guard-page boundary checks (guarded_start and guarded_end) across lengths
# 0..130 for the public APIs each example names, so that any under-read,
# under-write, over-read or over-write past the slice bounds faults.
private module Guard
  def self.slice_at(ptr : UInt8*, n : Int32, at_end : Bool, _type : T.class) : Slice(T) forall T
    bytes = n * sizeof(T)
    base = at_end ? (ptr - bytes) : ptr
    Slice(T).new(base.as(Pointer(T)), n)
  end

  def self.with_both_guards(& : UInt8*, UInt8*, UInt8*, Bool ->)
    Test::Support.with_guarded_start do |p1|
      Test::Support.with_guarded_start do |p2|
        Test::Support.with_guarded_start do |p3|
          yield p1, p2, p3, false
        end
      end
    end
    Test::Support.with_guarded_end do |p1|
      Test::Support.with_guarded_end do |p2|
        Test::Support.with_guarded_end do |p3|
          yield p1, p2, p3, true
        end
      end
    end
  end
end

describe "guard-page boundary safety across lengths 0..130" do
  it "never over-reads or over-writes on core byte search, packed masks, and numeric ops" do
    Guard.with_both_guards do |p1, p2, p3, at_end|
      (0..130).each do |n|
        # Byte search
        hay = Guard.slice_at(p1, n, at_end, UInt8)
        n.times { |i| hay[i] = ((i * 7 + 3) & 0x7F).to_u8 }
        hay[n - 1] = 0xFE_u8 if n > 0
        SIMD.find_byte(hay, 0xFE_u8).should eq(n > 0 ? n - 1 : nil)
        SIMD.count_byte(hay, 0xFE_u8).should eq(n > 0 ? 1 : 0)

        # Packed masks
        pbytes = (n + 7) // 8
        lanes = Guard.slice_at(p1, n, at_end, UInt8)
        n.times { |i| lanes[i] = (i & 1) == 0 ? 0xFF_u8 : 0x00_u8 }
        packed = Guard.slice_at(p2, pbytes, at_end, UInt8)
        unpacked = Guard.slice_at(p3, n, at_end, UInt8)
        SIMD.pack_mask(packed, lanes)
        SIMD.unpack_mask(unpacked, packed)
        unpacked.should eq(lanes)
        SIMD.mask_and_packed(packed, packed, packed, n)

        # Numeric Float32 ops
        a = Guard.slice_at(p1, n, at_end, Float32)
        b = Guard.slice_at(p2, n, at_end, Float32)
        dst = Guard.slice_at(p3, n, at_end, Float32)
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

  {% if flag?(:x86_64) %}
    # `Auto` takes the first of these on most CPUs with AVX-512 and the second on Zen 5.
    it "keeps both AVX-512 comparisons in the caller within bounds at lengths 32..128" do
      next unless SIMD::CPU.avx512_scans?
      Guard.with_both_guards do |p1, p2, _, at_end|
        (32..128).each do |n|
          left = Guard.slice_at(p1, n, at_end, UInt8)
          right = Guard.slice_at(p2, n, at_end, UInt8)
          n.times { |i| left[i] = right[i] = (i &* 7 &+ 3).to_u8! }
          {2, 3}.each { |how| SIMD::X86::AVX512.direct_first_mismatch(left, right, how).should be_nil }
          right[n - 1] ^= 1
          {2, 3}.each { |how| SIMD::X86::AVX512.direct_first_mismatch(left, right, how).should eq(n - 1) }
          right[n - 1] ^= 1
        end
      end
    end
  {% end %}

  # Comparisons end with vectors that reach the last byte at each of these lengths. AVX-512
  # changes from two blocks to four at 129, to its loop at 257, and from two blocks after
  # the loop to four at 385.
  it "keeps comparisons within bounds at lengths 131..520" do
    backends = [SIMD::Backend::Auto] + explicit_backends
    Guard.with_both_guards do |p1, p2, _, at_end|
      (131..520).each do |n|
        left = Guard.slice_at(p1, n, at_end, UInt8)
        right = Guard.slice_at(p2, n, at_end, UInt8)
        n.times { |i| left[i] = right[i] = (i &* 7 &+ 3).to_u8! }
        backends.each do |backend|
          SIMD.first_mismatch(left, right, backend: backend).should be_nil
          SIMD.equal_bytes?(left, right, backend: backend).should be_true
          right[n - 1] ^= 1
          SIMD.first_mismatch(left, right, backend: backend).should eq(n - 1)
          right[n - 1] ^= 1
        end
      end
    end
  end

  # AVX-512 searches up to 256 bytes as four blocks, the last of which ends at the last byte. A
  # set of two has a search of its own from there, whose loop leaves every length after it.
  it "keeps byte searches within bounds at lengths 131..520 and 1025..1345" do
    backends = [SIMD::Backend::Auto] + explicit_backends
    sets = {Bytes[0xFE], Bytes[0x80, 0xFE], Bytes[0x80, 0x81, 0x82, 0xFE]}.map { |members| SIMD::Byte::Set.new(members) }
    Guard.with_both_guards do |p1, _, _, at_end|
      ((131..520).to_a + (1025..1345).to_a).each do |n|
        input = Guard.slice_at(p1, n, at_end, UInt8)
        input.fill(0x67_u8)
        {nil, n - 1}.each do |expected|
          input[n - 1] = 0xFE_u8 if expected
          backends.each do |backend|
            SIMD.find_byte(input, 0xFE_u8, backend: backend).should eq(expected)
            SIMD.find_any2(input, 0x80_u8, 0xFE_u8, backend: backend).should eq(expected)
            sets.each { |set| SIMD.find_any_of(input, set, backend: backend).should eq(expected) }
          end
        end
      end
    end
  end

  # Exercise SSSE3, SSE4.1, nibble lookup and SVE2 MATCH where available.
  # For count_byte_class, AVX2+POPCNT excludes ASCIIDigit. Its minimum is
  # 64 bytes for explicit requests in the AVX2 family and 4,096 for Auto.
  it "keeps byte searches, counts, lookups and integer operations within bounds at lengths 0..130" do
    backends = [SIMD::Backend::Auto] + explicit_backends
    exact = Bytes[0x09, 0x30, 0x41, 0x5F, 0x7A, 0xFE]
    verified = Bytes.new(12) { |i| i == 11 ? 0xFE_u8 : (i &* 9 &+ 0x21).to_u8 }
    four = Bytes[0x80, 0x81, 0x82, 0xFE]
    # Only the last byte is a member of these.
    prepared = {Bytes[0xFE], Bytes[0x80, 0xFE], four}.map { |needles| SIMD::Byte::Set.new(needles) }
    Guard.with_both_guards do |p1, p2, p3, at_end|
      (0..130).each do |n|
        hay = Guard.slice_at(p1, n, at_end, UInt8)
        n.times { |i| hay[i] = ((i * 7 + 3) & 0x7F).to_u8 }
        hay[n - 1] = 0xFE_u8 if n > 0
        table = Guard.slice_at(p2, 16, at_end, UInt8)
        16.times { |i| table[i] = (i * 13 + 1).to_u8 }
        lookup = Guard.slice_at(p3, n, at_end, UInt8)
        expected_lookup = Bytes.new(n) { |i| hay[i] < 16 ? table[hay[i]] : 0_u8 }
        backends.each do |backend|
          SIMD.find_any_of(hay, exact, backend: backend).should eq(SIMD.find_any_of(hay, exact, backend: SIMD::Backend::Scalar))
          SIMD.find_any_of(hay, verified, backend: backend).should eq(SIMD.find_any_of(hay, verified, backend: SIMD::Backend::Scalar))
          SIMD.find_any_of(hay, four, backend: backend).should eq(n > 0 ? n - 1 : nil)
          prepared.each { |set| SIMD.find_any_of(hay, set, backend: backend).should eq(n > 0 ? n - 1 : nil) }
          SIMD.find_any2(hay, 0x80_u8, 0xFE_u8, backend: backend).should eq(n > 0 ? n - 1 : nil)
          SIMD.find_any3(hay, 0x80_u8, 0x81_u8, 0xFE_u8, backend: backend).should eq(n > 0 ? n - 1 : nil)
          SIMD::Byte::Class.each do |byte_class|
            SIMD.count_byte_class(hay, byte_class, backend: backend).should eq(SIMD::Scalar.count_byte_class(hay, byte_class))
          end
          SIMD.lookup16_zero(lookup, table, hay, backend: backend)
          lookup.should eq(expected_lookup)
        end

        copy = Guard.slice_at(p2, n, at_end, UInt8)
        backends.each do |backend|
          copy.copy_from(hay)
          SIMD.first_mismatch(hay, copy, backend: backend).should be_nil
          SIMD.equal_bytes?(hay, copy, backend: backend).should be_true
          next if n == 0
          copy[n - 1] ^= 1
          SIMD.first_mismatch(hay, copy, backend: backend).should eq(n - 1)
          SIMD.equal_bytes?(hay, copy, backend: backend).should be_false
        end

        # The first and last elements of the source touch its guard pages too.
        source = Guard.slice_at(p1, n, at_end, UInt32)
        indices = Guard.slice_at(p2, n, at_end, Int32)
        gathered = Guard.slice_at(p3, n, at_end, UInt32)
        n.times do |i|
          source[i] = i.to_u32 &* 40_503
          indices[i] = n - 1 - i
        end
        backends.each do |backend|
          gathered.fill(1_u32)
          SIMD.gather(gathered, source, indices, backend: backend)
          n.times { |i| gathered[i].should eq((n - 1 - i).to_u32 &* 40_503) }
          gathered.fill(1_u32)
          SIMD.scatter(gathered, source, indices, backend: backend)
          n.times { |i| gathered[i].should eq((n - 1 - i).to_u32 &* 40_503) }
        end

        src16 = Guard.slice_at(p1, n, at_end, Int16)
        n.times { |i| src16[i] = (i &* 4099 &- 30000).to_i16! }
        dst16 = Guard.slice_at(p3, n, at_end, Int16)
        expected16 = Slice(Int16).new(n) { |i| src16[i] < 0 ? 0_i16 &- src16[i] : src16[i] }
        backends.each do |backend|
          SIMD.abs_wrapping(dst16, src16, backend: backend)
          dst16.should eq(expected16)
        end

        {% for type in [Int32, UInt32] %}
          a = Guard.slice_at(p1, n, at_end, {{type}})
          b = Guard.slice_at(p2, n, at_end, {{type}})
          dst = Guard.slice_at(p3, n, at_end, {{type}})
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

  it "never over-reads or over-writes on UTF8, Base64, JSON, CLMUL, and compress/expand" do
    Guard.with_both_guards do |p1, p2, p3, at_end|
      (0..130).each do |n|
        # UTF8
        u = Guard.slice_at(p1, n, at_end, UInt8)
        n.times { |i| u[i] = (0x41 + (i % 26)).to_u8 }
        SIMD::UTF8.valid?(u).should be_true

        # Base64 encode and decode
        enc_len = SIMD::Base64.encoded_size(n)
        enc = Guard.slice_at(p2, enc_len, at_end, UInt8)
        dec = Guard.slice_at(p3, SIMD::Base64.max_decoded_size(enc_len), at_end, UInt8)
        written = SIMD::Base64.encode(enc, u)
        written.should eq(enc_len)
        decoded = SIMD::Base64.decode(dec, enc)
        decoded.should eq(n)
        dec[0, decoded].should eq(u)

        # JSON structural indexing
        js = Guard.slice_at(p1, n, at_end, UInt8)
        pattern = "{[1,2]:3,4} "
        n.times { |i| js[i] = pattern.byte_at(i % pattern.bytesize) }
        idx_out = Guard.slice_at(p2, n, at_end, UInt32)
        SIMD::JSON.index_structural(idx_out, js)

        # CLMUL: crc32c, gf2p8affine, bit_reverse_bytes, prefix_xor
        SIMD.crc32c(u)
        dst_b = Guard.slice_at(p2, n, at_end, UInt8)
        SIMD.gf2p8affine(dst_b, u, 0x0102_0408_1020_4080_u64, 0_u8)
        SIMD.bit_reverse_bytes(dst_b, u)

        u64_src = Guard.slice_at(p1, n, at_end, UInt64)
        u64_dst = Guard.slice_at(p2, n, at_end, UInt64)
        n.times { |i| u64_src[i] = (i.to_u64 * 0x0101_0101_u64) ^ 0x55AA_u64 }
        SIMD.prefix_xor(u64_dst, u64_src)

        # Compress and expand (UInt32)
        pbytes = (n + 7) // 8
        c_src = Guard.slice_at(p1, n, at_end, UInt32)
        c_dst = Guard.slice_at(p2, n, at_end, UInt32)
        c_mask = Guard.slice_at(p3, pbytes, at_end, UInt8)
        n.times { |i| c_src[i] = (i + 1).to_u32 }
        pbytes.times { |i| c_mask[i] = 0x55_u8 }
        if pbytes > 0 && (n & 7) != 0
          c_mask[pbytes - 1] &= ((1_u8 << (n & 7)) - 1_u8)
        end
        kept = SIMD.compress(c_dst, c_src, c_mask)
        e_dst = Guard.slice_at(p1, n, at_end, UInt32)
        SIMD.expand(e_dst, c_dst[0, kept], c_mask)
      end
    end
  end

  it "never over-reads or over-writes on distances, FP16/BF16, Math, and Complex" do
    Guard.with_both_guards do |p1, p2, p3, at_end|
      (0..130).each do |n|
        # Distances (Bytes)
        da = Guard.slice_at(p1, n, at_end, UInt8)
        db = Guard.slice_at(p2, n, at_end, UInt8)
        n.times do |i|
          da[i] = (i & 0xFF).to_u8
          db[i] = ((i ^ 0x3C) & 0xFF).to_u8
        end
        SIMD.hamming_bits(da, db)
        SIMD.hamming_bytes(da, db)
        SIMD.jaccard_bits(da, db)
        SIMD.tanimoto_distance_bits(da, db)

        # FP16 and BF16
        f_src = Guard.slice_at(p1, n, at_end, Float32)
        h_buf = Guard.slice_at(p2, n, at_end, UInt16)
        f_dst = Guard.slice_at(p3, n, at_end, Float32)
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
        m_src = Guard.slice_at(p1, n, at_end, Float32)
        m_d1 = Guard.slice_at(p2, n, at_end, Float32)
        m_d2 = Guard.slice_at(p3, n, at_end, Float32)
        n.times { |i| m_src[i] = (i % 17 + 1).to_f32 * 0.25_f32 }
        SIMD::Mathematics.exp_f32(m_d1, m_src)
        SIMD::Mathematics.log_f32(m_d1, m_src)
        SIMD::Mathematics.sin_f32(m_d1, m_src)
        SIMD::Mathematics.cos_f32(m_d1, m_src)
        SIMD::Mathematics.sincos_f32(m_d1, m_d2, m_src)
        SIMD::Mathematics.tanh_f32(m_d1, m_src)
        SIMD::Mathematics.sigmoid_f32(m_d1, m_src)

        # Complex (even element lengths = 2 * pairs; test pairs = n // 2 so lengths cover 0..130)
        even_n = n & ~1
        pairs = even_n // 2
        ca32 = Guard.slice_at(p1, even_n, at_end, Float32)
        cb32 = Guard.slice_at(p2, even_n, at_end, Float32)
        cd32 = Guard.slice_at(p3, even_n, at_end, Float32)
        even_n.times do |i|
          ca32[i] = (i % 11 - 5).to_f32
          cb32[i] = (i % 7 - 3).to_f32
        end
        SIMD::Complex.mul_f32(cd32, ca32, cb32)
        SIMD::Complex.mul_conj_f32(cd32, ca32, cb32)
        cm32 = Guard.slice_at(p3, pairs, at_end, Float32)
        SIMD::Complex.magnitude_sq_f32(cm32, ca32)

        ca64 = Guard.slice_at(p1, even_n, at_end, Float64)
        cb64 = Guard.slice_at(p2, even_n, at_end, Float64)
        cd64 = Guard.slice_at(p3, even_n, at_end, Float64)
        even_n.times do |i|
          ca64[i] = (i % 11 - 5).to_f64
          cb64[i] = (i % 7 - 3).to_f64
        end
        SIMD::Complex.mul_f64(cd64, ca64, cb64)
        SIMD::Complex.mul_conj_f64(cd64, ca64, cb64)
        cm64 = Guard.slice_at(p3, pairs, at_end, Float64)
        SIMD::Complex.magnitude_sq_f64(cm64, ca64)
      end
    end
  end
end
