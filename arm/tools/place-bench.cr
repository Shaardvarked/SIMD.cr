# Times searches without a match, by where the data is: L1, L2 or beyond. Prints the fastest samples in ns.
require "../src/SIMD"
R   = Random::PCG32.new(5_u64)
SRC = Bytes.new(9 << 20) { (97 + R.rand(26)).to_u8 }
SET = SIMD::Byte::Set.new("{}[]:,".to_slice)
SUM = Pointer(Int64).malloc(1)
{% begin %}
{% ops = {
     one:  "SIMD.find_byte(s, 0x22_u8) || -1",
     two:  "SIMD.find_any2(s, 0x22_u8, 0x2c_u8) || -1",
     six:  "SIMD.find_any_of(s, SET) || -1",
     kind: "SIMD.find_byte_class(s, SIMD::Byte::Class::ASCIIWhitespace) || -1",
   } %}
{% for op, code in ops %}
  @[NoInline]
  def one_{{op.id}}(s : Bytes) : Int32
    {{code.id}}
  end

  def run_{{op.id}}(inputs, rounds)
    rounds.times { inputs.each { |s| SUM.value &+= one_{{op.id}}(s) } }
  end
{% end %}

def time(name, size, total)
  inputs = Array.new(Math.max(1, total // size)) { |i| SRC[i * (size + 64) + R.rand(64), size] }
  bytes = size.to_i64 * inputs.size
  rounds = Math.max(1, (4_000_000 // (bytes + inputs.size * 100)).to_i)
  best = [Float64::MAX] * 4
  9.times do
    {% k = 0 %}
    {% for op in ops.keys %}
      t = Time.instant
      run_{{op.id}}(inputs, rounds)
      best[{{k}}] = Math.min(best[{{k}}], (Time.instant - t).total_nanoseconds / (rounds * inputs.size))
      {% k += 1 %}
    {% end %}
  end
  puts "CNT #{name} #{best.map(&.round(2)).join(" ")}"
end
{% end %}

{48, 64, 100, 200, 256, 512, 1024, 4096, 16384}.each { |n| time("L1:#{n}", n, 16384) }
{1024, 4096, 16384}.each { |n| time("L2:#{n}", n, 256 << 10) }
time("1M", 1 << 20, 1 << 20)
time("8M", 8 << 20, 8 << 20)
