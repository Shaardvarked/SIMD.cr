# X11.3: a --release --debug build sets flag?(:release) and compiles every
# function optnone. Native M5: build with --release, then --release --debug,
# and compare the flags, the time per call, and the IR's vector types.
@[NoInline]
def loop_add(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int64) : Nil
  i = 0_i64
  while i < n
    (d + i).value = (a + i).value + (b + i).value
    i &+= 1
  end
end
puts "release=#{ {{ flag?(:release) }} } debug=#{ {{ flag?(:debug) }} }"
n = 16384
a = Slice(Float32).new(n) { |i| i.to_f32 }
b = Slice(Float32).new(n) { |i| (2*i).to_f32 }
d = Slice(Float32).new(n)
loop_add(d.to_unsafe, a.to_unsafe, b.to_unsafe, n.to_i64)
t = Time.instant
1000.times { loop_add(d.to_unsafe, a.to_unsafe, b.to_unsafe, n.to_i64) }
puts "ns/call #{(Time.instant - t).total_nanoseconds / 1000}"
