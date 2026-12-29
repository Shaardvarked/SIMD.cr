# Times Base64 encoding in SIMD.cr and simdutf at one length and at lengths that change.
require "../spec/base64-old"

{% begin %}
@[Link(ldflags: "{{env("LIBS").id}} {{flag?(:darwin) ? "-lc++".id : "-lstdc++".id}}")]
lib Other
  fun simdutf_binary_to_base64(input : UInt8*, length : LibC::SizeT, output : UInt8*, options : UInt64) : LibC::SizeT
end
{% end %}

R   = Random::PCG32.new(3_u64)
SRC = R.random_bytes(1 << 20)
DST = Bytes.new(2 << 20)

# One tier below on x86-64, and the loop with table lookups in place of `st4` on Arm
BELOW = {% if flag?(:x86_64) %} SIMD::CPU.avx512_vbmi? ? SIMD::Backend::AVX2 : SIMD::Backend::SSE41 {% else %} SIMD::Backend::Auto {% end %}

@[NoInline]
def side0(d : Bytes, s : Bytes) : Int32
  SIMD::OldBase64.encode(d, s)
end

@[NoInline]
def side1(d : Bytes, s : Bytes) : Int32
  SIMD::Base64.encode(d, s)
end

@[NoInline]
def side2(d : Bytes, s : Bytes) : Int32
  {% if flag?(:x86_64) %}
    SIMD::Base64.encode(d, s, backend: BELOW)
  {% else %}
    size = SIMD::Base64.encoded_size(s.size)
    SIMD::ARM::NEON::TblBase64.encode(d.to_unsafe, s.to_unsafe, s.size.to_u64!, size.to_u64!, false)
    size
  {% end %}
end

@[NoInline]
def side3(d : Bytes, s : Bytes) : Int32
  Other.simdutf_binary_to_base64(s.to_unsafe, s.size, d.to_unsafe, 0_u64).to_i32!
end

def pass(side, lengths, offset)
  lengths.each do |n|
    s = Bytes.new(SRC.to_unsafe + offset, n)
    case side
    when 0 then side0(DST, s)
    when 1 then side1(DST, s)
    when 2 then side2(DST, s)
    else        side3(DST, s)
    end
  end
end

def time(name, lengths : Array(Int32))
  total = lengths.sum(&.to_i64)
  rounds = Math.max(1, (3_000_000 // (total + lengths.size * 40)).to_i)
  times = StaticArray(Array(Float64), 4).new { [] of Float64 }
  12.times do |k|
    offset = R.rand(64)
    4.times do |j|
      side = (j + k) % 4
      t = Time.instant
      rounds.times { pass(side, lengths, offset) }
      times[side] << (Time.instant - t).total_nanoseconds / (rounds * lengths.size)
    end
  end
  puts "B64 #{name} #{times.map { |v| v.sort[v.size // 2].round(2) }.join(" ")}"
end

[1, 3, 8, 11, 12, 16, 24, 25, 32, 48, 49, 64, 96, 100, 192, 384, 768, 3072, 12288, 49152, 786432].each { |n| time(n.to_s, Array.new(n < 4096 ? 256 : 1, n)) }
{ {1, 11}, {1, 47}, {12, 47}, {48, 512}, {512, 4096} }.each { |a, b| time("#{a}-#{b}", Array.new(4096) { R.rand(a..b) }) }
