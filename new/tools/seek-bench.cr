# Times searches for several bytes, without a match and in new text, beside the memchr crate.
require "../src/SIMD"
{% begin %}
@[Link(ldflags: {{env("LIBS")}})]
lib Other
  fun rust_memchr(p : UInt8*, n : LibC::SizeT, a : UInt8) : LibC::SSizeT
  fun rust_memchr2(p : UInt8*, n : LibC::SizeT, a : UInt8, b : UInt8) : LibC::SSizeT
  fun rust_memchr3(p : UInt8*, n : LibC::SizeT, a : UInt8, b : UInt8, c : UInt8) : LibC::SSizeT
end
{% end %}
R    = Random::PCG32.new(5_u64)
SRC  = Bytes.new(2 << 20) { (97 + R.rand(26)).to_u8 }
SET3 = SIMD::Byte::Set.new("\",\n".to_slice)
SET6 = SIMD::Byte::Set.new("{}[]:,".to_slice)
RAW4 = "\",\n;".to_slice
SUM  = Pointer(Int64).malloc(1)
{% begin %}
{% ops = {
     one:     "SIMD.find_byte(s, 0x2c_u8) || -1",
     memchr:  "Other.rust_memchr(s.to_unsafe, s.size, 0x2c_u8).to_i32!",
     any2:    "SIMD.find_any2(s, 0x22_u8, 0x2c_u8) || -1",
     memchr2: "Other.rust_memchr2(s.to_unsafe, s.size, 0x22_u8, 0x2c_u8).to_i32!",
     set3:    "SIMD.find_any_of(s, SET3) || -1",
     any3:    "SIMD.find_any3(s, 0x22_u8, 0x2c_u8, 0x0a_u8) || -1",
     memchr3: "Other.rust_memchr3(s.to_unsafe, s.size, 0x22_u8, 0x2c_u8, 0x0a_u8).to_i32!",
     raw4:    "SIMD.find_any_of(s, RAW4) || -1",
     set6:    "SIMD.find_any_of(s, SET6) || -1",
     range:   "SIMD.find_byte_range(s, 0x20_u8, 0x2f_u8) || -1",
     klass:   "SIMD.find_byte_class(s, SIMD::Byte::Class::ASCIIWhitespace) || -1",
   } %}
{% for op, code in ops %}
  @[NoInline]
  def one_{{op.id}}(s : Bytes) : Int32
    {{code.id}}
  end

  def run_{{op.id}}(inputs, rounds)
    rounds.times { inputs.each { |s| SUM.value &+= one_{{op.id}}(s) } }
  end

  def text_{{op.id}}(text : Bytes) : Int32
    found = 0
    while (at = one_{{op.id}}(text)) >= 0
      found += 1
      text += at + 1
    end
    found
  end
{% end %}

def time(name, lengths : Array(Int32))
  inputs = lengths.map { |n| SRC[R.rand(4096), n] }
  total = lengths.sum(&.to_i64)
  rounds = Math.max(1, (1_200_000 // (total // 24 + lengths.size * 10)).to_i)
  v = StaticArray(Array(Float64), 11).new { [] of Float64 }
  7.times do
    {% for op, code in ops %}
      t = Time.instant
      run_{{op.id}}(inputs, rounds)
      v[INDEX[:{{op.id}}]] << (Time.instant - t).total_nanoseconds / (rounds * lengths.size)
    {% end %}
  end
  puts "CNT #{name} #{v.map { |x| x.sort[2].round(2) }.join(" ")}"
end

INDEX = {one: 0, memchr: 1, any2: 2, memchr2: 3, set3: 4, any3: 5, memchr3: 6, raw4: 7, set6: 8, range: 9, klass: 10}

def new_text(gap)
  String.build(1 << 16) do |io|
    while io.bytesize < (1 << 16) - 700
      (gap == 0 ? (R.rand(6) == 0 ? R.rand(120) : R.rand(14)) : 1 + R.rand(gap)).times { io << (97 + R.rand(26)).unsafe_chr }
      io << (R.rand(12) == 0 ? '\n' : R.rand(8) == 0 ? '"' : ',')
    end
  end.to_slice
end

def time_text(gap)
  v = StaticArray(Array(Float64), 11).new { [] of Float64 }
  9.times do
    {% for op, code in ops %}
      text = new_text(gap)
      t = Time.instant
      n = text_{{op.id}}(text)
      v[INDEX[:{{op.id}}]] << (Time.instant - t).total_nanoseconds / Math.max(n, 1)
    {% end %}
  end
  puts "CNT text:#{gap} #{v.map { |x| x.sort[4].round(2) }.join(" ")}"
end

{% end %}

[64, 128, 200, 400, 512, 600, 800, 1024, 1500, 2048, 3000, 4096, 16384, 65536].each { |n| time(n.to_s, Array.new(Math.max(4, Math.min(256, (128 << 10) // n)), n)) }
{ {65, 512}, {256, 1024}, {512, 2048}, {1024, 8192} }.each { |a, b| time("#{a}-#{b}", Array.new(1024) { R.rand(a..b) }) }
[16, 32, 64, 100, 200, 600, 0].each { |g| time_text(g) }
puts "OPS #{INDEX.keys.join(" ")}"
