# X11.14, the review's probe: one NEON add kernel at n = 16, dst == a, over
# rings of 256 to 1,048,576 slots (16 KiB to 64 MiB), reset outside the
# timed block. Native M5: crystal build --release ring_r14.cr && ./ring_r14

require "../../src/simd"

@[NoInline]
def direct(dst : Float32*, a : Float32*, b : Float32*, n : Int32) : Nil
  SIMD::ARM::NEON.add_neon(dst, a, b, n)
end

def trial(p : Pointer(Float32), b : Pointer(Float32), k : Int32) : Float64
  n = 16
  blocks = 1048576 // k
  duration = 0.0
  (blocks + 1).times do |iter|
    LibIntrinsics.memset(p.as(Void*), 0_u8, k.to_u64! * 64_u64, false)
    start = Time.instant
    i = 0
    while i < k
      q = p + (i &* 16)
      direct(q, q, b, n)
      i &+= 1
    end
    dt = (Time.instant - start).total_nanoseconds
    abort "wrong result" unless p[0] == 1.0_f32 && p[k*16-1] == 1.0_f32
    duration += dt unless iter == 0
  end
  duration / (blocks * k)
end

sizes=[256,4096,65536,262144,524288,1048576]
p=Pointer(Float32).malloc(sizes.max * 16)
b=Pointer(Float32).malloc(16,1.0_f32)
samples = sizes.to_h { |k| {k, [] of Float64} }
9.times { |r| sizes.rotate(r).each { |k| samples[k] << trial(p,b,k) } }
sizes.each { |k| puts "calls=#{k} KiB=#{k*64//1024} median ns/call=#{samples[k].sort[4].round(3)} [#{samples[k].min.round(3)} .. #{samples[k].max.round(3)}]" }
