require "SIMD"
require "SIMD/compiler"

module Consumer::Generated
  SIMD::Kernel::Compiler.compile_family :byte_filter,
    params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8, yes: Bytes, no: Bytes} do
    x = load(:input)
    m = between(x, :low, :high)
    selected = choose(m, :yes, :no)
    store(:dst, selected)
    first_match(m)
  end

  SIMD::Kernel::Compiler.compile_family :word_filter,
    params: {dst: Slice(UInt16), input: Slice(UInt16), src_extra: Slice(UInt16), yes: Slice(UInt16), no: Slice(UInt16)}, element_type: UInt16 do
    x = load(:input)
    y = load(:src_extra)
    z = sub_wrap(x, y)
    m = cmp_lt_unsigned(z, x)
    selected = choose(m, :yes, :no)
    store(:dst, selected)
    first_match(m)
  end

  SIMD::Kernel::Compiler.compile_family :signed_filter,
    params: {dst: Slice(Int16), input: Slice(Int16), low: Int16, high: Int16, yes: Slice(Int16), no: Slice(Int16)}, element_type: Int16 do
    x = load(:input)
    m = between(x, :low, :high)
    selected = choose(m, :yes, :no)
    store(:dst, selected)
    first_match(m)
  end
end

input = Bytes.new(133) { |i| ((i * 131 + 17) & 255).to_u8 }
yes = Bytes.new(input.size, 11_u8)
no = Bytes.new(input.size, 29_u8)
word = Slice(UInt16).new(133) { |i| ((i * 5297 + 65530) & 0xffff).to_u16 }
extra = Slice(UInt16).new(word.size) { |i| ((i * 101 + 31) & 65535).to_u16 }
yword = Slice(UInt16).new(word.size, 102_u16)
nword = Slice(UInt16).new(word.size, 204_u16)
signed = Slice(Int16).new(word.size) { |i| ((i * 3311 + 0x8000) & 0xffff).to_u16.unsafe_as(Int16) }
ys = Slice(Int16).new(word.size, 13_i16)
ns = Slice(Int16).new(word.size, -13_i16)
expected_first_byte = input.index { |v| v >= 30 && v <= 170 }
expected_first_word = word.size.times.find { |i| ((word[i].to_i32 - extra[i].to_i32) & 65535) < word[i] }
expected_first_signed = signed.index { |v| v >= -12000 && v <= 16000 }
[SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto].each do |backend|
  next unless backend.auto? || SIMD::CPU.supported?(backend)
  output = Bytes.new(input.size)
  index = Consumer::Generated.byte_filter(output, input, 30_u8, 170_u8, yes, no, backend: backend)
  raise "byte index mismatch" unless index == expected_first_byte
  raise "byte result mismatch" unless input.size.times.all? { |i| output[i] == (input[i] >= 30 && input[i] <= 170 ? 11_u8 : 29_u8) }

  wout = Slice(UInt16).new(word.size)
  index = Consumer::Generated.word_filter(wout, word, extra, yword, nword, backend: backend)
  raise "word index mismatch" unless index == expected_first_word
  raise "word result mismatch" unless word.size.times.all? { |i| wout[i] == (((word[i].to_i32 - extra[i].to_i32) & 65535) < word[i] ? 102_u16 : 204_u16) }

  sout = Slice(Int16).new(signed.size)
  index = Consumer::Generated.signed_filter(sout, signed, -12000_i16, 16000_i16, ys, ns, backend: backend)
  raise "signed index mismatch" unless index == expected_first_signed
  raise "signed result mismatch" unless signed.size.times.all? { |i| sout[i] == (signed[i] >= -12000 && signed[i] <= 16000 ? 13_i16 : -13_i16) }
end
puts "GENERATED CONSUMER PASS"
