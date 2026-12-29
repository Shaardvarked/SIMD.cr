# Times Base64 in SIMD.cr (before, now, another version) and simdutf at one length and at lengths that change.
require "../spec/base64-old"
{% if flag?(:x86_64) %} require "../spec/base64-run2" {% end %}
require "base64"

{% begin %}
@[Link(ldflags: "{{env("LIBS").id}} {{flag?(:darwin) ? "-lc++".id : "-lstdc++".id}}")]
lib Other
  fun simdutf_binary_to_base64(input : UInt8*, length : LibC::SizeT, output : UInt8*, options : Int32) : LibC::SizeT
  struct Result
    error : Int32
    count : LibC::SizeT
  end

  fun simdutf_base64_to_binary(input : UInt8*, length : LibC::SizeT, output : UInt8*, options : Int32, last : Int32) : Result
end
{% end %}

R   = Random::PCG32.new(3_u64)
SRC = R.random_bytes(1 << 20)
DST = Bytes.new(2 << 20)

# With AVX-512 the AVX2 kernels, and without it the versions of the last run
WIDE = {% if flag?(:x86_64) %} SIMD::CPU.avx512_vbmi? {% else %} false {% end %}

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
    WIDE ? SIMD::Base64.encode(d, s, backend: SIMD::Backend::AVX2) : SIMD::Run2Base64.encode(d, s)
  {% else %}
    size = SIMD::Base64.encoded_size(s.size)
    SIMD::ARM::NEON::TblBase64.encode(d.to_unsafe, s.to_unsafe, s.size.to_u64!, size.to_u64!, false)
    size
  {% end %}
end

@[NoInline]
def side3(d : Bytes, s : Bytes) : Int32
  Other.simdutf_binary_to_base64(s.to_unsafe, s.size, d.to_unsafe, 0).to_i32!
end

# Decoding
@[NoInline]
def side4(d : Bytes, s : Bytes) : Int32
  SIMD::OldBase64.decode(d, s)
end

@[NoInline]
def side5(d : Bytes, s : Bytes) : Int32
  SIMD::Base64.decode(d, s)
end

@[NoInline]
def side6(d : Bytes, s : Bytes) : Int32
  {% if flag?(:x86_64) %}
    WIDE ? SIMD::Base64.decode(d, s, backend: SIMD::Backend::AVX2) : SIMD::Run2Base64.decode(d, s)
  {% else %}
    SIMD::Base64.decode(d, s)
  {% end %}
end

@[NoInline]
def side7(d : Bytes, s : Bytes) : Int32
  Other.simdutf_base64_to_binary(s.to_unsafe, s.size, d.to_unsafe, 0, 1).count.to_i32!
end

def pass(side, inputs : Array(Bytes))
  case side
  when 0 then inputs.each { |s| side0(DST, s) }
  when 1 then inputs.each { |s| side1(DST, s) }
  when 2 then inputs.each { |s| side2(DST, s) }
  when 3 then inputs.each { |s| side3(DST, s) }
  when 4 then inputs.each { |s| side4(DST, s) }
  when 5 then inputs.each { |s| side5(DST, s) }
  when 6 then inputs.each { |s| side6(DST, s) }
  when 7 then inputs.each { |s| side7(DST, s) }
  end
end

def time(name, lengths : Array(Int32), first = 0)
  total = lengths.sum(&.to_i64)
  rounds = Math.max(1, (2_500_000 // (total + lengths.size * 40)).to_i)
  times = StaticArray(Array(Float64), 4).new { [] of Float64 }
  12.times do |k|
    offset = R.rand(64)
    # Characters without padding, and no bits left over
    inputs = lengths.map do |n|
      first == 0 ? Bytes.new(SRC.to_unsafe + offset, n) : Base64.strict_encode(Bytes.new(SRC.to_unsafe + offset, n * 3 // 4)).to_slice[0, n]
    end
    4.times do |j|
      side = (j + k) % 4
      t = Time.instant
      rounds.times { pass(side + first, inputs) }
      times[side] << (Time.instant - t).total_nanoseconds / (rounds * lengths.size)
    end
  end
  puts "#{first == 0 ? "B64" : "D64"} #{name} #{times.map { |v| v.sort[v.size // 2].round(2) }.join(" ")}"
end

[1, 3, 8, 11, 12, 16, 24, 25, 32, 48, 49, 64, 96, 100, 192, 384, 768, 3072, 12288, 49152, 786432].each { |n| time(n.to_s, Array.new(n < 4096 ? 256 : 1, n)) }
{ {1, 11}, {1, 47}, {12, 47}, {48, 512}, {512, 4096} }.each { |a, b| time("#{a}-#{b}", Array.new(4096) { R.rand(a..b) }) }

# Characters. Texts of a length that is no multiple of 4 have no padding.
[2, 4, 8, 12, 16, 20, 24, 32, 36, 44, 64, 66, 88, 128, 132, 256, 512, 1024, 4096, 16_384, 65_536, 1 << 20].each { |n| time(n.to_s, Array.new(n < 4096 ? 256 : 1, n), 4) }
{ {2, 15}, {2, 64}, {16, 64}, {64, 684}, {684, 5464} }.each do |low, high|
  time("#{low}-#{high}", Array.new(512) { n = R.rand(low..high); n % 4 == 1 ? n + 1 : n }, 4)
end
