require "./spec-helper"
require "./support/guard-page"

# Auto and every explicit backend this CPU accepts. An explicit backend runs
# the best available kernel at or below its tier even on empty input
# (docs/PLAN.md D4), so short inputs exercise the selected kernel's tail.
private def utf8_available_backends : Array(SIMD::Backend)
  [SIMD::Backend::Auto] + explicit_backends
end

private def utf8_oracle(bytes : Bytes) : Bool
  String.new(bytes).valid_encoding?
end

private def assert_all_backends(bytes : Bytes, expected : Bool, label : String = "")
  utf8_available_backends.each do |backend|
    got = SIMD::UTF8.valid?(bytes, backend: backend)
    if got != expected
      fail "SIMD::UTF8.valid? mismatch for backend=#{backend} (#{label}, len=#{bytes.size}): got #{got}, expected #{expected}, bytes=#{bytes[0, Math.min(bytes.size, 80)].hexstring}"
    end
    got_alias = SIMD.valid_utf8?(bytes, backend: backend)
    got_alias.should eq(expected)
  end
end

describe "SIMD::UTF8.valid? / SIMD.valid_utf8?" do
  it "validates the backend first, empty input included" do
    empty = Bytes.empty
    utf8_available_backends.each do |backend|
      SIMD::UTF8.valid?(empty, backend: backend).should be_true
      SIMD.valid_utf8?(empty, backend: backend).should be_true
      SIMD::UTF8.valid?("", backend: backend).should be_true
      SIMD.valid_utf8?("", backend: backend).should be_true
    end

    [SIMD::Backend::SSE2, SIMD::Backend::SSE41, SIMD::Backend::AVX2, SIMD::Backend::AVX512, SIMD::Backend::NEON, SIMD::Backend::SVE].each do |backend|
      next if SIMD::CPU.supported?(backend)
      expect_raises(ArgumentError) { SIMD::UTF8.valid?(empty, backend: backend) }
      expect_raises(ArgumentError) { SIMD.valid_utf8?(empty, backend: backend) }
      expect_raises(ArgumentError) { SIMD::UTF8.valid?("", backend: backend) }
    end
  end

  it "rejects forged negative-length slices with ArgumentError" do
    neg_slice = Bytes.new(Pointer(UInt8).null, -1)
    utf8_available_backends.each do |backend|
      expect_raises(ArgumentError, "slice length must be non-negative") do
        SIMD::UTF8.valid?(neg_slice, backend: backend)
      end
      expect_raises(ArgumentError, "slice length must be non-negative") do
        SIMD.valid_utf8?(neg_slice, backend: backend)
      end
    end
  end

  it "accepts valid ASCII across lengths 0..300" do
    (0..300).each do |len|
      buf = Bytes.new(len) { |i| (i % 128).to_u8 }
      assert_all_backends(buf, true, "ascii len=#{len}")
    end
  end

  it "accepts valid 2-byte, 3-byte, and 4-byte UTF-8 across lengths and block boundaries" do
    samples = [
      "é",    # 2-byte (C3 A9)
      "€",    # 3-byte (E2 82 AC)
      "😀",    # 4-byte (F0 9F 98 80)
      "aé€😀", # mixed 1+2+3+4 bytes
      "\u{007F}\u{0080}\u{07FF}\u{0800}\u{D7FF}\u{E000}\u{FFFF}\u{10000}\u{10FFFF}",
    ]

    samples.each do |sample|
      base = sample.to_slice
      [1, 2, 5, 16, 32, 64, 90].each do |reps|
        buf = Bytes.new(base.size * reps)
        reps.times do |r|
          (buf.to_unsafe + r * base.size).copy_from(base.to_unsafe, base.size)
        end
        assert_all_backends(buf, true, "sample=#{sample.inspect} reps=#{reps}")
        SIMD::UTF8.valid?(String.new(buf)).should be_true
        SIMD.valid_utf8?(String.new(buf)).should be_true
      end
    end

    # Cross 16-, 32-, and 64-byte boundaries at every offset 0..64
    multibyte_seqs = [
      Bytes[0xC2_u8, 0x80_u8],
      Bytes[0xDF_u8, 0xBF_u8],
      Bytes[0xE0_u8, 0xA0_u8, 0x80_u8],
      Bytes[0xED_u8, 0x9F_u8, 0xBF_u8],          # U+D7FF (last valid before surrogates)
      Bytes[0xEE_u8, 0x80_u8, 0x80_u8],          # U+E000 (first valid after surrogates)
      Bytes[0xEF_u8, 0xBF_u8, 0xBF_u8],          # U+FFFF
      Bytes[0xF0_u8, 0x90_u8, 0x80_u8, 0x80_u8], # U+10000
      Bytes[0xF4_u8, 0x8F_u8, 0xBF_u8, 0xBF_u8], # U+10FFFF
    ]

    multibyte_seqs.each do |seq|
      (0..64).each do |offset|
        total_len = offset + seq.size + 64
        buf = Bytes.new(total_len, 'A'.ord.to_u8)
        (buf.to_unsafe + offset).copy_from(seq.to_unsafe, seq.size)
        assert_all_backends(buf, true, "valid boundary offset=#{offset} seq=#{seq.hexstring}")
      end
    end
  end

  it "accepts mixed ASCII-fast-path and non-ASCII blocks across >512 bytes" do
    # Alternate 64B ASCII blocks and 80B multibyte blocks (exercising fast-path transitions)
    mb_chunk = ("é€😀a" * 8).to_slice # 80 bytes
    ascii_chunk = Bytes.new(64, 'x'.ord.to_u8)
    parts = [ascii_chunk, mb_chunk, ascii_chunk, ascii_chunk, mb_chunk, ascii_chunk, mb_chunk, ascii_chunk]
    total = parts.sum(&.size)
    buf = Bytes.new(total)
    pos = 0
    parts.each do |p|
      (buf.to_unsafe + pos).copy_from(p.to_unsafe, p.size)
      pos += p.size
    end
    assert_all_backends(buf, true, "alternating ascii/multibyte")
  end

  it "rejects all RFC 3629 invalid categories standalone and across 16/32/64B boundaries" do
    invalid_cases = {
      # Overlong 2-byte
      "overlong_2_c0_80" => Bytes[0xC0_u8, 0x80_u8],
      "overlong_2_c0_af" => Bytes[0xC0_u8, 0xAF_u8],
      "overlong_2_c1_80" => Bytes[0xC1_u8, 0x80_u8],
      "overlong_2_c1_bf" => Bytes[0xC1_u8, 0xBF_u8],
      # Overlong 3-byte
      "overlong_3_e0_80_80" => Bytes[0xE0_u8, 0x80_u8, 0x80_u8],
      "overlong_3_e0_80_bf" => Bytes[0xE0_u8, 0x80_u8, 0xBF_u8],
      "overlong_3_e0_9f_80" => Bytes[0xE0_u8, 0x9F_u8, 0x80_u8],
      "overlong_3_e0_9f_bf" => Bytes[0xE0_u8, 0x9F_u8, 0xBF_u8],
      # Overlong 4-byte
      "overlong_4_f0_80_80_80" => Bytes[0xF0_u8, 0x80_u8, 0x80_u8, 0x80_u8],
      "overlong_4_f0_8f_bf_bf" => Bytes[0xF0_u8, 0x8F_u8, 0xBF_u8, 0xBF_u8],
      # UTF-16 surrogates (U+D800..U+DFFF)
      "surrogate_d800" => Bytes[0xED_u8, 0xA0_u8, 0x80_u8],
      "surrogate_db7f" => Bytes[0xED_u8, 0xAD_u8, 0xBF_u8],
      "surrogate_db80" => Bytes[0xED_u8, 0xAE_u8, 0x80_u8],
      "surrogate_dbff" => Bytes[0xED_u8, 0xAF_u8, 0xBF_u8],
      "surrogate_dc00" => Bytes[0xED_u8, 0xB0_u8, 0x80_u8],
      "surrogate_dfff" => Bytes[0xED_u8, 0xBF_u8, 0xBF_u8],
      # Above U+10FFFF
      "above_10ffff_f4_90" => Bytes[0xF4_u8, 0x90_u8, 0x80_u8, 0x80_u8],
      "above_10ffff_f4_bf" => Bytes[0xF4_u8, 0xBF_u8, 0xBF_u8, 0xBF_u8],
      "above_10ffff_f5"    => Bytes[0xF5_u8, 0x80_u8, 0x80_u8, 0x80_u8],
      "above_10ffff_f8"    => Bytes[0xF8_u8, 0x80_u8, 0x80_u8, 0x80_u8],
      "above_10ffff_fe"    => Bytes[0xFE_u8],
      "above_10ffff_ff"    => Bytes[0xFF_u8],
      # Unexpected continuation bytes
      "lone_cont_80"        => Bytes[0x80_u8],
      "lone_cont_90"        => Bytes[0x90_u8],
      "lone_cont_bf"        => Bytes[0xBF_u8],
      "extra_cont_after_2b" => Bytes[0xC2_u8, 0x80_u8, 0x80_u8],
      "extra_cont_after_3b" => Bytes[0xE2_u8, 0x82_u8, 0xAC_u8, 0x80_u8],
      "extra_cont_after_4b" => Bytes[0xF0_u8, 0x9F_u8, 0x98_u8, 0x80_u8, 0x80_u8],
      "ascii_then_cont"     => Bytes[0x41_u8, 0x80_u8],
      # Missing continuation bytes
      "missing_cont_2b"       => Bytes[0xC2_u8, 0x41_u8],
      "missing_cont_3b_1"     => Bytes[0xE2_u8, 0x41_u8, 0x41_u8],
      "missing_cont_3b_2"     => Bytes[0xE2_u8, 0x82_u8, 0x41_u8],
      "missing_cont_4b_1"     => Bytes[0xF0_u8, 0x41_u8, 0x41_u8, 0x41_u8],
      "missing_cont_4b_2"     => Bytes[0xF0_u8, 0x9F_u8, 0x41_u8, 0x41_u8],
      "missing_cont_4b_3"     => Bytes[0xF0_u8, 0x9F_u8, 0x98_u8, 0x41_u8],
      "lead_followed_by_lead" => Bytes[0xC2_u8, 0xC2_u8, 0x80_u8],
      "3b_lead_then_2b"       => Bytes[0xE2_u8, 0xC2_u8, 0x80_u8],
    }

    invalid_cases.each do |name, seq|
      utf8_oracle(seq).should be_false
      assert_all_backends(seq, false, "standalone #{name}")

      # At every offset 0..129 (each position in a 16-, 32- and 64-byte block,
      # in the first and second 64-byte block), then 64 ASCII bytes
      (0..129).each do |offset|
        buf = Bytes.new(offset + seq.size + 64, 'a'.ord.to_u8)
        (buf.to_unsafe + offset).copy_from(seq.to_unsafe, seq.size)
        assert_all_backends(buf, false, "embedded #{name} at offset=#{offset}")
      end
    end
  end

  it "rejects truncated 2/3/4-byte sequences at EOF across all lengths 1..132" do
    truncated_tails = [
      Bytes[0xC2_u8],
      Bytes[0xDF_u8],
      Bytes[0xE2_u8],
      Bytes[0xE2_u8, 0x82_u8],
      Bytes[0xF0_u8],
      Bytes[0xF0_u8, 0x9F_u8],
      Bytes[0xF0_u8, 0x9F_u8, 0x98_u8],
    ]

    truncated_tails.each do |tail|
      (0..130).each do |prefix_len|
        buf = Bytes.new(prefix_len + tail.size, 'z'.ord.to_u8)
        (buf.to_unsafe + prefix_len).copy_from(tail.to_unsafe, tail.size)
        assert_all_backends(buf, false, "truncated #{tail.hexstring} prefix=#{prefix_len}")
      end
    end
  end

  it "rejects ASCII block immediately following an incomplete multibyte sequence across 16/32/64B block boundaries" do
    # Exercises the prev_incomplete + ASCII fast-path guard.
    incomplete_endings = [
      Bytes[0xC2_u8],                   # 2-byte lead at block end (N-1)
      Bytes[0xE2_u8],                   # 3-byte lead at N-1
      Bytes[0xE2_u8, 0x82_u8],          # 3-byte lead + 1 cont at N-2..N-1
      Bytes[0xF0_u8],                   # 4-byte lead at N-1
      Bytes[0xF0_u8, 0x9F_u8],          # 4-byte lead + 1 cont at N-2..N-1
      Bytes[0xF0_u8, 0x9F_u8, 0x98_u8], # 4-byte lead + 2 conts at N-3..N-1
    ]

    [16, 32, 64, 128].each do |block_size|
      incomplete_endings.each do |ending|
        # Block 1 ends with `ending`, followed immediately by 128 bytes of pure ASCII
        buf = Bytes.new(block_size + 128, 'A'.ord.to_u8)
        start = block_size - ending.size
        (buf.to_unsafe + start).copy_from(ending.to_unsafe, ending.size)
        assert_all_backends(buf, false, "prev_incomplete block=#{block_size} ending=#{ending.hexstring}")
      end
    end
  end

  it "handles early-exit on invalid data followed by large valid ASCII payload" do
    buf = Bytes.new(1024, 'B'.ord.to_u8)
    buf[10] = 0xFF_u8
    assert_all_backends(buf, false, "early exit at byte 10")

    # Follow immediately with a valid call to verify clean vector state (vzeroupper)
    valid_buf = Bytes.new(1024, 'C'.ord.to_u8)
    assert_all_backends(valid_buf, true, "post-early-exit valid")
  end

  it "matches String#valid_encoding? exhaustively across all 65,536 2-byte pairs" do
    pair = Bytes.new(2)
    padded_64 = Bytes.new(64, 'a'.ord.to_u8)
    padded_128 = Bytes.new(128, 'a'.ord.to_u8)

    256.times do |b0|
      256.times do |b1|
        pair[0] = b0.to_u8
        pair[1] = b1.to_u8
        expected = utf8_oracle(pair)

        # Standalone 2-byte check: Auto and Scalar run the scalar path, each
        # explicit SIMD backend its kernel's zero-padded tail block.
        utf8_available_backends.each do |backend|
          got = SIMD::UTF8.valid?(pair, backend: backend)
          if got != expected
            fail "standalone 2-byte pair [0x#{b0.to_s(16)}, 0x#{b1.to_s(16)}] mismatch on #{backend}: got #{got}, expected #{expected}"
          end
        end

        # Embedded at offset 0 of 64B (tests AVX-512BW, AVX2, SSSE3, NEON)
        padded_64[0] = b0.to_u8
        padded_64[1] = b1.to_u8
        utf8_available_backends.each do |backend|
          got = SIMD::UTF8.valid?(padded_64, backend: backend)
          if got != expected
            fail "2-byte pair [0x#{b0.to_s(16)}, 0x#{b1.to_s(16)}] mismatch on #{backend}: got #{got}, expected #{expected}"
          end
        end

        # Cross 64-byte boundary (bytes 63 and 64 of 128B) for every lead/high byte
        if b0 >= 0x80 || b1 >= 0x80
          padded_128[63] = b0.to_u8
          padded_128[64] = b1.to_u8
          SIMD::UTF8.valid?(padded_128, backend: SIMD::Backend::Auto).should eq(expected)
        end
      end
    end
  end

  it "matches String#valid_encoding? across critical 3-byte and 4-byte boundary sweeps" do
    buf = Bytes.new(70, 'a'.ord.to_u8)

    # 3-byte critical lead bytes: E0 (overlong boundary), E1, ED (surrogate boundary), EE, EF
    [0xE0_u8, 0xE1_u8, 0xED_u8, 0xEE_u8, 0xEF_u8].each do |b0|
      256.times do |b1|
        [0x7F_u8, 0x80_u8, 0xBF_u8, 0xC0_u8].each do |b2|
          seq = Bytes[b0, b1.to_u8, b2]
          expected = utf8_oracle(seq)
          buf[63] = b0
          buf[64] = b1.to_u8
          buf[65] = b2
          assert_all_backends(buf, expected, "3b [#{b0.to_s(16)}, #{b1.to_s(16)}, #{b2.to_s(16)}]")
        end
      end
    end

    # 4-byte critical lead bytes: F0 (overlong boundary), F1, F4 (U+10FFFF boundary), F5
    [0xF0_u8, 0xF1_u8, 0xF4_u8, 0xF5_u8].each do |b0|
      256.times do |b1|
        [0x80_u8, 0xBF_u8, 0x41_u8].each do |b2|
          seq = Bytes[b0, b1.to_u8, b2, 0x80_u8]
          expected = utf8_oracle(seq)
          buf[62] = b0
          buf[63] = b1.to_u8
          buf[64] = b2
          buf[65] = 0x80_u8
          assert_all_backends(buf, expected, "4b [#{b0.to_s(16)}, #{b1.to_s(16)}, #{b2.to_s(16)}, 80]")
        end
      end
    end
  end

  # Each kernel has its own code for several ranges of lengths, and most of it uses overlapping vectors.
  it "matches String#valid_encoding? at every length, next to a guard page before or after the input" do
    random = Random::PCG32.new(8_u64)
    samples = ["a", "z", " ", "é", "\u{80}", "\u{7FF}", "漢", "\u{800}", "\u{D7FF}", "\u{E000}", "\u{FFFF}", "🌍", "\u{10000}", "\u{10FFFF}"]
    # Bytes at the limits of what may start or continue a character
    limits = [0x00, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC1, 0xC2, 0xDF, 0xE0, 0xED, 0xEF, 0xF0, 0xF4, 0xF5, 0xFF]
    texts = [0, 150, 20, 2, 1].map do |spacing|
      String.build do |io|
        while io.bytesize < 8192
          io << (spacing > 0 && random.rand(spacing) == 0 ? samples.sample(random) : "a")
        end
      end.to_slice
    end
    guards = [] of Tuple(Pointer(UInt8), Bool)
    guards << {Test::Support.guarded_end, true}
    guards << {Test::Support.guarded_start, false}
    begin
      ((0..600).to_a + Array.new(100) { random.rand(601..4096) }).each do |n|
        texts.each do |text|
          # Starts and ends anywhere, so about half of these are cut inside a character.
          input = text[random.rand(text.size - n), n].dup
          3.times do |broken|
            input[random.rand(n)] = (random.rand(4) == 0 ? random.rand(256) : limits.sample(random)).to_u8 if broken > 0 && n > 0
            expected = utf8_oracle(input)
            guards.each do |address, at_end|
              copy = Bytes.new(at_end ? address - n : address, n)
              copy.copy_from(input)
              utf8_available_backends.each do |backend|
                next if SIMD::UTF8.valid?(copy, backend: backend) == expected
                fail "SIMD::UTF8.valid? mismatch for backend=#{backend} (len=#{n}, guard #{at_end ? "after" : "before"}): expected #{expected}, bytes=#{input.hexstring}"
              end
            end
          end
        end
      end
    ensure
      Test::Support.release_guarded_end(guards[0][0])
      Test::Support.release_guarded_start(guards[1][0])
    end
  end

  # The rest of the input is ASCII, or has an "é" every so many bytes.
  it "finds one bad character at every position" do
    character = "🌍".to_slice
    [0, 100, 12].each do |spacing|
      clean = Bytes.new(300, 'a'.ord.to_u8)
      (spacing == 0 ? 0 : clean.size // spacing).times { |i| (clean + (i * spacing + 5)).copy_from("é".to_slice) }
      input = clean.dup
      (1..input.size).each do |n|
        n.times do |at|
          size = Math.min(4, n - at)
          # The first bytes of the character, all of them where they fit, and a byte that continues nothing
          {character[0, size], character[0, Math.min(3, size)], character[3, 1]}.each do |bytes|
            (input + at).copy_from(bytes)
            expected = utf8_oracle(input[0, n])
            utf8_available_backends.each do |backend|
              next if SIMD::UTF8.valid?(input[0, n], backend: backend) == expected
              fail "SIMD::UTF8.valid? mismatch for backend=#{backend} (len=#{n}, #{bytes.hexstring} at #{at}, spacing #{spacing}): expected #{expected}"
            end
            (input + at).copy_from(clean[at, bytes.size])
          end
        end
      end
    end
  end
end
