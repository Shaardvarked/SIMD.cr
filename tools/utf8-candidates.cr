# Times UTF-8 candidates: the kernel in SIMD.cr, new ones, and simdutf. Each sample gets its own random text, because
# CPUs learn where the accents are in a repeated one.
require "../src/SIMD"
{% if flag?(:x86_64) %} require "../spec/utf-x86" {% else %}
  require "../spec/utf-neon"
  require "../spec/utf-neon32"
{% end %}

{% begin %}
@[Link(ldflags: "{{env("LIBS").id}} {{flag?(:darwin) ? "-lc++".id : "-lstdc++".id}}")]
lib Other
  fun simdutf_validate_utf8(buf : UInt8*, len : LibC::SizeT) : Bool
end
{% end %}

module Text
  RANDOM = Random::PCG32.new(11_u64)
  SIZE   = 8 << 20

  # `share` of the words have an accent.
  def self.words(share : Float64) : Bytes
    accents = "éàüößñçêøåžšğ".chars
    String.build(SIZE + 64) do |io|
      while io.bytesize < SIZE
        size = RANDOM.rand(1..10)
        at = RANDOM.next_float < share ? RANDOM.rand(size) : -1
        size.times { |i| io << (i == at ? accents.sample(RANDOM) : 'a' + RANDOM.rand(26)) }
        io << ' '
      end
    end.to_slice
  end

  def self.characters(& : -> Char) : Bytes
    String.build(SIZE + 64) do |io|
      while io.bytesize < SIZE
        io << yield
      end
    end.to_slice
  end
end

{% begin %}
{% for body, i in ["SIMD::UTF8.valid?(z)", flag?(:x86_64) ? "SIMD::X86::NewUTF8.valid_avx2(z.to_unsafe, z.size)" : "SIMD::ARM::NEON::UTF8.valid2(z.to_unsafe, z.size)", flag?(:x86_64) ? "SIMD::X86::NewUTF8.valid_avx512(z.to_unsafe, z.size)" : "SIMD::ARM::NEON::UTF8Stop32.valid2(z.to_unsafe, z.size)", "Other.simdutf_validate_utf8(z.to_unsafe, z.size)"] %}
@[NoInline]
def run_{{i}}(list : Slice(Bytes)) : Int32
  r = 0
  list.each { |z| r &+= 1 if {{body.id}} }
  r
end
{% end %}
{% end %}

SIDES = {% if flag?(:x86_64) %} SIMD::CPU.avx512_vbmi? ? [0, 1, 2, 3] : [0, 1, 3] {% else %} [0, 1, 2, 3] {% end %}

def time(label, text, sizes)
  times = StaticArray(Array(Float64), 4).new { [] of Float64 }
  random = Text::RANDOM
  buffer = Bytes.new(sizes.sum(0) { |n| n + 64 })
  list = Slice(Bytes).new(sizes.size, Bytes.empty)
  71.times do |round|
    at = 0
    sizes.each_with_index do |n, i|
      from = random.rand(text.size - n - 8)
      while text[from] & 0xC0 == 0x80
        from += 1
      end
      to = from + n
      while text[to] & 0xC0 == 0x80
        to -= 1
      end
      list[i] = buffer[at + random.rand(64), to - from]
      list[i].copy_from(text[from, to - from])
      at += n + 64
    end
    SIDES.size.times do |k|
      side = SIDES[(k + round) % SIDES.size]
      t = Time.instant
      r = case side
          when 0 then run_0(list)
          when 1 then run_1(list)
          when 2 then run_2(list)
          else        run_3(list)
          end
      times[side] << (Time.instant - t).total_nanoseconds / list.size
      abort "wrong #{label} #{side}" if r != list.size
    end
  end
  puts "UTF #{label} #{times.map { |x| x.empty? ? 0 : x.sort[x.size // 2].round(2) }.join(" ")}"
end

every = ["a", "é", "漢", "🌍"].map(&.[0])
{ {"ascii", Text.words(0.0)}, {"rare", Text.words(0.04)}, {"latin", Text.words(0.35)}, {"cjk", Text.characters { '\u4e00' + Text::RANDOM.rand(20000) }}, {"mixed", Text.characters { every.sample(Text::RANDOM) }} }.each do |name, text|
  [4, 8, 16, 24, 32, 48, 64, 72, 100, 128, 200, 256, 512, 1024, 4096, 65536, 1048576].each { |n| time("#{name}:#{n}", text, Array.new((262144 // (n + 64)).clamp(1, 2048), n)) }
  { {1, 15}, {1, 64}, {16, 64}, {65, 256}, {65, 1024}, {256, 4096} }.each { |lo, hi| time("#{name}:#{lo}-#{hi}", text, Array.new((524288 // (hi + lo)).clamp(1, 2048)) { Text::RANDOM.rand(lo..hi) }) }
end
