# X11.4, X11.5, X11.26, the review's probe: error order and explicit NEON at
# n = 0-4, then a debug build's plain loop and D7 primitive loop against Auto.
# Native M5, debug: crystal build dbg_r14.cr && ./dbg_r14

macro ld(p, t)
  begin
    %x = uninitialized {{t}}
    LibIntrinsics.memcpy(pointerof(%x).as(Void*), ({{p}}).as(Void*), sizeof({{t}}).to_u64!, false)
    %x
  end
end

macro st(p, t, v)
  begin
    %y = ({{v}}).as({{t}})
    LibIntrinsics.memcpy(({{p}}).as(Void*), pointerof(%y).as(Void*), sizeof({{t}}).to_u64!, false)
  end
end

require "../../src/simd"
@[NoInline]
def plain(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
  i = 0
  while i < n
    d[i] = a[i] + b[i]
    i &+= 1
  end
end
@[NoInline]
def primitive(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
  loop_impl(d,a,b,n)
end
@[AlwaysInline]
def loop_impl(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
  i = 0_i64
  while i < n
    x = ld(a+i, Float32)
    y = ld(b+i, Float32)
    st(d+i, Float32, x + y)
    i &+= 1
  end
end
@[NoInline]
def direct(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
  SIMD::ARM::NEON.add_neon(d, a, b, n)
end

def measured(n, &) : Float64
  reps = Math.max(1_000_000 // n, 128)
  yield
  t = Time.instant
  reps.times { yield }
  (Time.instant - t).total_nanoseconds / reps
end

neg = Slice(Float32).new(Pointer(Float32).null,-1)
begin
  SIMD.add(neg,neg,neg,backend: SIMD::Backend::AVX2)
rescue ex
  puts "#{ex.class} #{ex.message}"
end
[0,1,3,4].each do |n|
  s=Slice(Float32).new(n, 1.0_f32)
  puts "#{n} "+SIMD::CPU.capture_dispatch{ SIMD.add(s,s,s,backend: SIMD::Backend::NEON) }.map(&.ran).to_s
end
[256,4096,16384].each do |n|
  a=Slice(Float32).new(n){ |i| i * 0.5_f32 }
  b=Slice(Float32).new(n){ |i| i * 0.25_f32 }
  d=Slice(Float32).new(n)
  plain(d.to_unsafe,a.to_unsafe,b.to_unsafe,n)
  e=d.dup
  d.fill(0.0_f32)
  primitive(d.to_unsafe,a.to_unsafe,b.to_unsafe,n)
  abort "bad primitive" unless e == d
  data = Array.new(4){ [] of Float64 }
  9.times do |k|
    [0,1,2,3].rotate(k).each do |v|
      case v
      when 0
        data[0] << measured(n){ SIMD.add(d,a,b) }
      when 1
        data[1] << measured(n){ direct(d.to_unsafe,a.to_unsafe,b.to_unsafe,n) }
      when 2
        data[2] << measured(n){ plain(d.to_unsafe,a.to_unsafe,b.to_unsafe,n) }
      when 3
        data[3] << measured(n){ primitive(d.to_unsafe,a.to_unsafe,b.to_unsafe,n) }
      end
    end
  end
  m = data.map { |x| x.sort[4] }
  puts "#{n} auto, direct, plain, primitive = #{m.map(&.round(2))}. plain / Auto = #{(m[2]/m[0]).round(2)} primitive / Auto = #{(m[3]/m[0]).round(2)}"
  abort "bad result" unless e == d
end
