# Finds every match in real text, and in text whose gaps are spread as in real text, once each, so that the CPU
# has not seen it. text-bench NAME=FILE...; prints ns per match.
require "../src/SIMD"
SET3 = SIMD::Byte::Set.new("\",\n".to_slice)
SET6 = SIMD::Byte::Set.new("{}[]:,".to_slice)
R    = Random::PCG32.new((ENV["SEED"]? || "5").to_u64)
SRC  = Bytes.new(1 << 20) { (97 + R.rand(26)).to_u8 }

{% for op, code in {comma: "SIMD.find_byte(s, 0x2c_u8) || -1", line: "SIMD.find_byte(s, 0x0a_u8) || -1", quote: "SIMD.find_any2(s, 0x22_u8, 0x5c_u8) || -1",
                    three: "SIMD.find_any_of(s, SET3) || -1", six: "SIMD.find_any_of(s, SET6) || -1", low: "SIMD.find_byte_range(s, 0x00_u8, 0x1f_u8) || -1",
                    space: "SIMD.find_byte_class(s, SIMD::Byte::Class::ASCIIWhitespace) || -1", digit: "SIMD.find_byte_class(s, SIMD::Byte::Class::ASCIIDigit) || -1", ident: "SIMD.find_byte_class(s, SIMD::Byte::Class::ASCIIIdentifierStart) || -1", any3: "SIMD.find_any3(s, 0x22_u8, 0x2c_u8, 0x0a_u8) || -1"} %}
  @[NoInline]
  def one_{{op.id}}(s : Bytes) : Int32
    {{code.id}}
  end

  def pass_{{op.id}}(name : String, text : Bytes) : Nil
    t = Time.instant
    found = 0
    rest = text
    while (at = one_{{op.id}}(rest)) >= 0
      found += 1
      rest += at + 1
    end
    ns = (Time.instant - t).total_nanoseconds
    puts "CNT #{name}:{{op.id}} #{(ns / Math.max(found, 1)).round(3)} #{text.size // Math.max(found, 1)}" if found > 100
  end
{% end %}

ARGV.each do |arg|
  name, _, file = arg.partition('=')
  text = File.read(file).to_slice
  pass_comma(name, text)
  pass_line(name, text)
  pass_quote(name, text)
  pass_three(name, text)
  pass_six(name, text)
  pass_low(name, text)
  pass_space(name, text)
  pass_digit(name, text)
  pass_ident(name, text)
  pass_any3(name, text)
end

def spread(mean : Int32, members : String) : Bytes
  text = Bytes.new(1 << 20)
  SRC.copy_to(text)
  at = 0
  loop do
    at += (-Math.log(1.0 - R.next_float) * mean).to_i
    break if at >= text.size - 600
    text[at] = members.to_slice[R.rand(members.bytesize)]
    at += 1
  end
  text
end

{8, 16, 32, 64, 128, 256, 512}.each do |mean|
  pass_comma("spread#{mean}", spread(mean, ","))
  pass_quote("spread#{mean}", spread(mean, "\"\\"))
  pass_three("spread#{mean}", spread(mean, "\",\n"))
  pass_six("spread#{mean}", spread(mean, "{}[]:,"))
end
