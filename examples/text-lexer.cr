require "../src/SIMD"
require "../src/SIMD/compiler"

# Cookbook example: ASCII text lexer primitives built with `compile_family`.
# Demonstrates `between`, `lookup16`/`lookup16_high`, `lookup64`,
# `store_packed`, `first_match`, and `count_match`.
module Text::Lexer
  # Packs a 1-bit-per-byte mask for bytes in [low, high] and returns the first match index.
  SIMD::Kernel::Compiler.compile_family :scan_range_packed,
    params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8},
    element_type: UInt8 do
    x = load(:input)
    m = between(x, :low, :high)
    store_packed(:dst, m)
    first_match(m)
  end

  # The nibble tables match JSON delimiter bytes (comma, colon, brackets
  # and braces) even when they occur inside a quoted string.
  # Low nibble table:  0xA(:)->1, 0xB([,{)->2, 0xC(,)->4, 0xD(],})->8
  # High nibble table: 0x2(,)->4, 0x3(:)->1, 0x5([,])->10, 0x7({,})->10
  SIMD::Kernel::Compiler.compile_family :count_json_delims,
    params: {dst: Bytes, input: Bytes},
    element_type: UInt8 do
    x = load(:input)
    lo = lookup16(x, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 8, 0, 0])
    hi = lookup16_high(x, [0, 0, 4, 1, 0, 10, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0])
    bits = bit_and(lo, hi)
    zero = sub_wrap(x, x)
    m = cmp_ne(bits, zero)
    store_packed(:dst, m)
    count_match(m)
  end

  # 64-entry LUT classifying ASCII bytes 0..63 into token classes:
  # 0 = other, 1 = whitespace (\t, \n, \r, space), 2 = digit ('0'..'9'), 3 = punctuation
  SIMD::Kernel::Compiler.compile_family :classify_low64,
    params: {dst: Bytes, input: Bytes},
    element_type: UInt8 do
    x = load(:input)
    cls = lookup64(x, [
      0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
      2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
    ])
    store(:dst, cls)
  end
end

payload = %({"id": 42, "tags": ["simd", "avx2"], "scores": [98, 100, 77]}\n) * 9
input = payload.to_slice
packed_size = (input.size + 7) // 8

digit_mask = Bytes.new(packed_size)
first_digit = Text::Lexer.scan_range_packed(digit_mask, input, '0'.ord.to_u8, '9'.ord.to_u8)

delim_mask = Bytes.new(packed_size)
delim_count = Text::Lexer.count_json_delims(delim_mask, input)

# `lookup64` indexes by low 6 bits (0..63); test on ASCII 0..63 slice.
low64_input = Bytes.new(257) { |i| (i % 64).to_u8 }
low64_classes = Bytes.new(low64_input.size)
Text::Lexer.classify_low64(low64_classes, low64_input)

# Independent scalar verification.
expected_digit_mask = Bytes.new(packed_size, 0_u8)
expected_first_digit = nil.as(Int32?)
expected_delim_mask = Bytes.new(packed_size, 0_u8)
expected_delim_count = 0
delims = {',', ':', '[', ']', '{', '}'}.map(&.ord.to_u8)

input.each_with_index do |b, i|
  if b >= '0'.ord.to_u8 && b <= '9'.ord.to_u8
    expected_digit_mask[i // 8] |= 1_u8 << (i % 8)
    expected_first_digit ||= i
  end
  if delims.includes?(b)
    expected_delim_mask[i // 8] |= 1_u8 << (i % 8)
    expected_delim_count += 1
  end
end

raise "first_digit mismatch" unless first_digit == expected_first_digit
raise "digit_mask mismatch" unless digit_mask == expected_digit_mask
raise "delim_count mismatch" unless delim_count == expected_delim_count
raise "delim_mask mismatch" unless delim_mask == expected_delim_mask

low64_input.each_with_index do |b, i|
  expected_cls = case b
                 when 9_u8, 10_u8, 13_u8, 32_u8  then 1_u8
                 when 48_u8..57_u8               then 2_u8
                 when 33_u8..47_u8, 58_u8..63_u8 then 3_u8
                 else                                 0_u8
                 end
  raise "lookup64 mismatch at #{i}" unless low64_classes[i] == expected_cls
end

puts "text_lexer: OK (backend=#{SIMD.backend}, bytes=#{input.size}, first_digit=#{first_digit}, json_delims=#{delim_count}, low64_checked=#{low64_classes.size})"
