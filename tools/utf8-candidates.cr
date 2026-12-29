# Times UTF-8 candidates: the kernel in SIMD.cr, new ones, and simdutf.
require "../src/SIMD"
require "../spec/utf-x86"
{% begin %}
@[Link(ldflags: "{{env("LIBS").id}} -lstdc++")]
{% end %}
lib Other
  fun simdutf_validate_utf8(p : UInt8*, n : LibC::SizeT) : Bool
end

{% for code, side in ["SIMD::UTF8.valid?(z)", "SIMD::X86::UTF8.valid2(z.to_unsafe, z.size, Int32::MAX)", "SIMD::X86::UTF8.valid2(z.to_unsafe, z.size, 80)", "SIMD::X86::UTF8.valid2(z.to_unsafe, z.size, 256)", "Other.simdutf_validate_utf8(z.to_unsafe, z.size)"] %}
  @[NoInline]
  def run_{{side}}(list : Slice(Bytes)) : Int64
    r = 0_i64
    list.each { |z| r &+= {{code.id}} ? 1 : 0 }
    r
  end
{% end %}
AVX512 = SIMD::CPU.supported?(SIMD::Backend::AVX512)

def time(label, list)
  times = StaticArray(Array(Float64), 5).new { [] of Float64 }
  passes = Math.max(1, 30_000 // (list.sum(0) { |z| 30 + z.size // 16 }))
  31.times do |round|
    5.times do |k|
      side = (k + round) % 5
      # Without AVX-512 the versions with it are the AVX2 one.
      run = !AVX512 && (side == 2 || side == 3) ? 1 : side
      t = Time.instant
      r = 0_i64
      {% begin %}
      case run
      {% for i in 0..4 %} when {{i}} then passes.times { r &+= run_{{i}}(list) } {% end %}
      end
      {% end %}
      times[side] << (Time.instant - t).total_nanoseconds / passes / list.size
      abort "wrong #{label} #{side}" if r != passes * list.size
    end
  end
  puts "UTF #{label} #{times.map { |x| x.sort[x.size // 2].round(2) }.join(" ")}"
end

random = Random::PCG32.new(11_u64)
{ascii: "plain words only ", latin: "naïve café déjà vu, größer ", rare: "mostly plain words with one accent in a hundred and fifty bytes or so, which is what a page of English text with a name in it looks like: Zoë and so on. ", cjk: "漢字かな交じり文、日本語 "}.each do |name, sample|
  data = (sample * ((3 << 20) // sample.bytesize)).to_slice
  sizes = [8, 16, 24, 32, 48, 64, 72, 100, 128, 200, 256, 1024, 4096, 65536, 1048576]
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
  sizes.each { |n| time("#{name}:#{n}", Slice(Bytes).new(Math.max(1, Math.min(64, (256 << 10) // n))) { piece.call(n) }) }
  { {1, 15}, {16, 64}, {65, 512} }.each { |lo, hi| time("#{name}:#{lo}-#{hi}", Slice(Bytes).new(4096) { piece.call(random.rand(lo..hi)) }) }
end
