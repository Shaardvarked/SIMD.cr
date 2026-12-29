# Times SIMD.cr against the memchr crate and simdutf, and checks that they agree.
# Both libraries are called through C functions, as another language has to.
# Prints "GROUP CASE SIMD.cr-ns other-ns". tools/benchmark-versus-libraries.sh
# builds the libraries and runs this.
require "../src/SIMD"

{% if flag?(:darwin) %}
  @[Link(ldflags: "{{env("LIBS").id}} -lc++")]
{% else %}
  @[Link(ldflags: "{{env("LIBS").id}} -lstdc++ -lgcc_s")]
{% end %}
lib Other
  struct Result
    error : Int32
    count : LibC::SizeT
  end

  fun rust_memchr(p : UInt8*, n : LibC::SizeT, a : UInt8) : LibC::SSizeT
  fun rust_memchr2(p : UInt8*, n : LibC::SizeT, a : UInt8, b : UInt8) : LibC::SSizeT
  fun rust_memchr3(p : UInt8*, n : LibC::SizeT, a : UInt8, b : UInt8, c : UInt8) : LibC::SSizeT
  fun rust_count(p : UInt8*, n : LibC::SizeT, a : UInt8) : LibC::SSizeT
  fun simdutf_validate_utf8(p : UInt8*, n : LibC::SizeT) : Bool
  fun simdutf_binary_to_base64(p : UInt8*, n : LibC::SizeT, dst : UInt8*, options : Int32) : LibC::SizeT
  fun simdutf_base64_to_binary(p : UInt8*, n : LibC::SizeT, dst : UInt8*, options : Int32, last : Int32) : Result
end

module Run
  class_property sink = 0_i64
  class_getter dst = Bytes.new(2 << 20)
  class_getter set = SIMD::Byte::Set.new(",\n\"".to_slice)
end

A = ','.ord.to_u8
B = '\n'.ord.to_u8
C = '"'.ord.to_u8

{% begin %}
{% ops = {
     find1:  ["SIMD.find_byte(z, A) || -1", "Other.rust_memchr(z.to_unsafe, z.size, A)"],
     find2:  ["SIMD.find_any2(z, A, B) || -1", "Other.rust_memchr2(z.to_unsafe, z.size, A, B)"],
     find3:  ["SIMD.find_any_of(z, set) || -1", "Other.rust_memchr3(z.to_unsafe, z.size, A, B, C)"],
     count:  ["SIMD.count_byte(z, A)", "Other.rust_count(z.to_unsafe, z.size, A)"],
     utf8:   ["(SIMD::UTF8.valid?(z) ? 1 : 0)", "(Other.simdutf_validate_utf8(z.to_unsafe, z.size) ? 1 : 0)"],
     encode: ["SIMD::Base64.encode(dst, z)", "Other.simdutf_binary_to_base64(z.to_unsafe, z.size, dst, 0)"],
     decode: ["SIMD::Base64.decode(dst, z)", "Other.simdutf_base64_to_binary(z.to_unsafe, z.size, dst, 0, 1).count"],
   } %}
{% for op, codes in ops %}
  {% for code, side in codes %}
    @[NoInline]
    def {{op.id}}_{{side}}(list : Slice(Bytes)) : Int64
      set, dst = Run.set, Run.dst
      r = 0_i64
      list.each { |z| r &+= {{code.id}} }
      r
    end

    # Every match in a text, each search starting after the last one.
    {% if op.starts_with?("find") %}
      @[NoInline]
      def {{op.id}}_text_{{side}}(text : Bytes) : Int64
        set, dst = Run.set, Run.dst
        r = 0_i64
        z = text
        while (i = {{code.id}}) >= 0
          r &+= 1
          z = z[(i &+ 1)..]
        end
        r
      end
    {% end %}
  {% end %}

  def time_{{op.id}}(label, list : Slice(Bytes))
    best = StaticArray(Array(Float64), 2).new { [] of Float64 }
    passes = Math.max(1, 20_000 // (list.sum(0) { |z| 30 + z.size // 16 }))
    ROUNDS.times do |round|
      2.times do |k|
        side = (k + round) % 2
        sum = 0_i64
        t = Time.instant
        passes.times { sum &+= side == 0 ? {{op.id}}_0(list) : {{op.id}}_1(list) }
        best[side] << (Time.instant - t).total_nanoseconds / passes / list.size
        Run.sink ^= sum
      end
    end
    abort "{{op.id}} #{label}: results differ" if {{op.id}}_0(list) != {{op.id}}_1(list)
    puts "{{op.id}} #{label} #{best.map { |x| x.sort[x.size // 2].round(2) }.join(" ")}"
  end
{% end %}
{% end %}

ROUNDS = 31
random = Random::PCG32.new(11_u64)
clean = Bytes.new(3 << 20) { (97 + random.rand(26)).to_u8 }

def pieces(random, data, n, count = 128)
  count = Math.max(1, Math.min(count, (256 << 10) // n))
  Slice(Bytes).new(count) { data[random.rand(data.size - n), n] }
end

SIZES = [1, 4, 8, 15, 16, 24, 32, 48, 64, 100, 128, 200, 256, 512, 1024, 4096, 16384, 65536, 1048576]
{% for op in %w(find1 find2 find3 count) %}
  SIZES.each { |n| time_{{op.id}}("none:#{n}", pieces(random, clean, n)) }
  { {1, 15}, {16, 64}, {65, 512} }.each do |lo, hi|
    list = Slice(Bytes).new(8192) { clean[random.rand(clean.size - hi), random.rand(lo..hi)] }
    time_{{op.id}}("lengths:#{lo}-#{hi}", list)
  end
{% end %}

# New text for every sample: words, fields and quotes at uneven distances.
def text(random, size, gap)
  String.build(size + 64) do |io|
    while io.bytesize < size
      (1 + random.rand(gap)).times { io << (97 + random.rand(26)).unsafe_chr }
      io << (random.rand(12) == 0 ? '\n' : random.rand(8) == 0 ? '"' : ',')
    end
  end.to_slice
end

{% for op in %w(find1 find2 find3) %}
  { {16, 65536}, {64, 65536}, {600, 262144} }.each do |gap, size|
    times = StaticArray(Array(Float64), 2).new { [] of Float64 }
    ROUNDS.times do |round|
      counts = StaticArray(Int64, 2).new(0_i64)
      seed = random.next_u.to_u64
      2.times do |k|
        side = (k + round) % 2
        z = text(Random::PCG32.new(seed &+ side), size, gap)
        t = Time.instant
        n = side == 0 ? {{op.id}}_text_0(z) : {{op.id}}_text_1(z)
        times[side] << (Time.instant - t).total_nanoseconds / n
        abort "{{op.id}} text: results differ" if {{op.id}}_text_0(z) != {{op.id}}_text_1(z)
      end
    end
    puts "{{op.id}} text:#{gap} #{times.map { |x| x.sort[x.size // 2].round(2) }.join(" ")}"
  end
{% end %}

{ascii: "plain words only ", latin: "naïve café déjà vu, größer ", cjk: "漢字かな交じり文、日本語 ", emoji: "ok 🌍 yes 🚀 fine ",
 rare: "mostly plain words with one accent in a hundred and fifty bytes, as in English text with a name in it now and then: Zoë and so on. "}.each do |name, sample|
  data = (sample * ((3 << 20) // sample.bytesize)).to_slice
  piece = ->(n : Int32) do
    from = random.rand(data.size - n - 8)
    while data[from] & 0xC0 == 0x80
      from += 1
    end
    to = from + n
    while data[to] & 0xC0 == 0x80
      to -= 1
    end
    data[from, to - from]
  end
  [8, 16, 32, 64, 128, 256, 1024, 4096, 16384, 65536, 1048576].each do |n|
    time_utf8("#{name}:#{n}", Slice(Bytes).new(Math.max(1, Math.min(64, (256 << 10) // n))) { piece.call(n) })
  end
  { {1, 15}, {16, 64}, {65, 512} }.each do |lo, hi|
    time_utf8("#{name}:#{lo}-#{hi}", Slice(Bytes).new(8192) { piece.call(random.rand(lo..hi)) })
  end
end

noise = Bytes.new(3 << 20) { random.rand(256).to_u8 }
[3, 12, 24, 48, 96, 192, 768, 3072, 12288, 49152, 786432].each do |n|
  raw = pieces(random, noise, n, 64)
  time_encode("bytes:#{n}", raw)
  time_decode("chars:#{n // 3 * 4}", raw.map { |z| b = Bytes.new(n // 3 * 4); SIMD::Base64.encode(b, z); b })
end
{ {1, 47}, {48, 512} }.each do |lo, hi|
  raw = Slice(Bytes).new(4096) { noise[random.rand(noise.size - hi), random.rand(lo..hi)] }
  time_encode("lengths:#{lo}-#{hi}", raw)
  time_decode("lengths:#{lo}-#{hi}", raw.map { |z| SIMD::Base64.encode_to_string(z).to_slice })
end
STDERR.puts Run.sink
