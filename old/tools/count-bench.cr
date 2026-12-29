# SIDE=new|old is chosen by the tree this is built in.
require "../src/SIMD"
{% begin %}
@[Link(ldflags: {{env("LIBS")}})]
lib Other
  fun rust_count(p : UInt8*, n : LibC::SizeT, b : UInt8) : LibC::SizeT
end
{% end %}
R   = Random::PCG32.new(5_u64)
SRC = Bytes.new(1 << 16) { "etaoin shrdlu\n0123"[R.rand(18)].ord.to_u8 }

@[NoInline]
def count(s : Bytes) : Int32
  SIMD.count_byte(s, 'e'.ord.to_u8)
end
@[NoInline]
def range(s : Bytes) : Int32
  SIMD.count_byte_range(s, '0'.ord.to_u8, '9'.ord.to_u8)
end
@[NoInline]
def klass(s : Bytes) : Int32
  SIMD.count_byte_class(s, SIMD::Byte::Class::ASCIIWhitespace)
end
@[NoInline]
def other(s : Bytes) : Int32
  Other.rust_count(s.to_unsafe, s.size, 'e'.ord.to_u8).to_i32!
end
SUM = Pointer(Int64).malloc(1)
def time(name, lengths : Array(Int32))
  inputs = lengths.map { |n| SRC[R.rand(4096), n] }
  total = lengths.sum(&.to_i64)
  rounds = Math.max(1, (2_000_000 // (total // 8 + lengths.size * 20)).to_i)
  line = [:count, :range, :klass, :other].map do |side|
    v = Array.new(11) do
      t = Time.instant
      rounds.times do
        case side
        when :count then inputs.each { |s| SUM.value &+= count(s) }
        when :range then inputs.each { |s| SUM.value &+= range(s) }
        when :klass then inputs.each { |s| SUM.value &+= klass(s) }
        else             inputs.each { |s| SUM.value &+= other(s) }
        end
      end
      (Time.instant - t).total_nanoseconds / (rounds * lengths.size)
    end
    v.sort[5].round(2)
  end
  puts "CNT #{name} #{line.join(" ")}"
end
[1, 2, 3, 4, 7, 8, 12, 15, 16, 20, 31, 32, 33, 48, 63, 64, 65, 100, 127, 128, 200, 255, 256, 1000, 4096, 16384, 40000].each { |n| time(n.to_s, Array.new(256, n)) }
{ {1, 15}, {1, 64}, {16, 64}, {16, 256}, {256, 4096} }.each { |a, b| time("#{a}-#{b}", Array.new(2048) { R.rand(a..b) }) }
