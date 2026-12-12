# Round 15 re-check (X15.3, X15.6): what a call traces under a feature mask,
# and at n = 0. Build in release under Rosetta (see README) and run it with
# SIMD_DISABLE_FEATURES unset, =all and =avx2.
require "simd"

def show(label, &block : ->)
  events = SIMD::CPU.capture_dispatch { block.call }
  ran = events.map { |e| "#{e.op.lchop("SIMD.")}:#{e.ran}" }
  puts "#{label}: #{ran.empty? ? "(no event)" : ran.join(" ")}"
end

[4, 64].each do |n|
  d = Slice(UInt32).new(n); s = Slice(UInt32).new(n) { |i| i.to_u32 }
  c = Slice(UInt32).new(n) { |i| (i % 40).to_u32 }
  show("per-lane shift_left(UInt32) n=#{n}") { SIMD.shift_left(d, s, c) }
end

e32 = Slice(UInt32).new(0); ei = Slice(Int32).new(0); e8 = Bytes.new(0)
[0_u32, 1_u32, 32_u32].each do |k|
  show("n=0 shift_left count=#{k}") { SIMD.shift_left(e32, e32, k) }
  show("n=0 shift_right_arithmetic count=#{k}") { SIMD.shift_right_arithmetic(ei, ei, k) }
  show("n=0 rotate_left count=#{k}") { SIMD.rotate_left(e32, e32, k) }
end
show("n=0 add(UInt8)") { SIMD.add(e8, e8, e8) }
show("n=0 per-lane shift_left(UInt32)") { SIMD.shift_left(e32, e32, e32) }
show("n=0 clamp(Int32)") { SIMD.clamp(ei, ei, ei, ei) }
