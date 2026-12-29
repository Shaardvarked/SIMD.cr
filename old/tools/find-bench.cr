# Times `find_byte` without a match, at one length and at lengths that change, beside the memchr crate.
require "../src/SIMD"
{% begin %}
@[Link(ldflags: {{env("LIBS")}})]
lib Other
  fun rust_memchr(p : UInt8*, n : LibC::SizeT, b : UInt8) : LibC::SSizeT
  fun rust_memchr2(p : UInt8*, n : LibC::SizeT, a : UInt8, b : UInt8) : LibC::SSizeT
end
{% end %}
R   = Random::PCG32.new(5_u64)
SRC = Bytes.new(3 << 20) { "etaoin shrdlu\n0123"[R.rand(18)].ord.to_u8 }
SET = SIMD::Byte::Set.new("\",;".to_slice)
@[NoInline]
def one(s : Bytes) : Int32
  SIMD.find_byte(s, 0x22_u8) || -1
end
@[NoInline]
def two(s : Bytes) : Int32
  SIMD.find_any2(s, 0x22_u8, 0x2c_u8) || -1
end
@[NoInline]
def set(s : Bytes) : Int32
  SIMD.find_any_of(s, SET) || -1
end
@[NoInline]
def other(s : Bytes) : Int32
  Other.rust_memchr(s.to_unsafe, s.size, 0x22_u8).to_i32!
end
@[NoInline]
def other2(s : Bytes) : Int32
  Other.rust_memchr2(s.to_unsafe, s.size, 0x22_u8, 0x2c_u8).to_i32!
end
SUM = Pointer(Int64).malloc(1)
def time(name, lengths : Array(Int32), off = nil)
  inputs = lengths.map { |n| SRC[off || R.rand(4096), n] }
  total = lengths.sum(&.to_i64)
  rounds = Math.max(1, (2_500_000 // (total // 24 + lengths.size * 10)).to_i)
  v = StaticArray(Array(Float64), 5).new { [] of Float64 }
  11.times do |k|
    5.times do |j|
      side = (j + k) % 5
      t = Time.instant
      rounds.times do
        case side
        when 0 then inputs.each { |s| SUM.value &+= one(s) }
        when 1 then inputs.each { |s| SUM.value &+= two(s) }
        when 2 then inputs.each { |s| SUM.value &+= set(s) }
        when 3 then inputs.each { |s| SUM.value &+= other(s) }
        else        inputs.each { |s| SUM.value &+= other2(s) }
        end
      end
      v[side] << (Time.instant - t).total_nanoseconds / (rounds * lengths.size)
    end
  end
  puts "CNT #{name} #{v.map { |x| x.min.round(2) }.join(" ")}"
end
[16, 32, 64, 100, 128, 200, 256, 400, 500, 512, 600, 800, 1024, 1500, 2048, 4096, 16384, 65536].each { |n| time(n.to_s, Array.new(Math.max(4, Math.min(256, (128 << 10) // n)), n)) }
time("1M", [1 << 20])
[0, 1, 8, 16, 32, 40].each { |o| time("4096+#{o}", Array.new(16, 4096), o) }
{ {16, 64}, {65, 512}, {256, 1024}, {512, 2048}, {1024, 8192} }.each { |a, b| time("#{a}-#{b}", Array.new(1024) { R.rand(a..b) }) }
