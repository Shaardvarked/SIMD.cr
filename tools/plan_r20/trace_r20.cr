# Round 16 re-check (X16.2, X16.4, X16.7): ordered trace events. Build in
# release natively on the M5 Pro and under Rosetta (see README); on x86 run
# it unmasked and with SIMD_DISABLE_FEATURES=avx2.
require "simd"

def show(label, &block : ->)
  events = SIMD::CPU.capture_dispatch { block.call }
  ran = events.map { |e| "#{e.op.lchop("SIMD.")}:#{e.ran}" }
  puts "#{label}: #{ran.empty? ? "(no event)" : ran.join(" ")}"
end

[0, 4, 64, 1024].each do |n|
  d = Slice(Int32).new(n); v = Slice(Int32).new(n) { |i| i }
  lo = Slice(Int32).new(n, -5); hi = Slice(Int32).new(n, 5)
  show("clamp(Int32) n=#{n}") { SIMD.clamp(d, v, lo, hi) }
end
[1, 4, 8, 64, 1024].each do |n|
  d = Slice(UInt32).new(n); a = Slice(UInt32).new(n) { |i| i.to_u32 }
  show("mul(UInt32) n=#{n}") { SIMD.mul(d, a, a) }
end
e8 = Bytes.new(0); e32 = Slice(UInt32).new(0)
backends = {% if flag?(:x86_64) %} [SIMD::Backend::Auto, SIMD::Backend::SSE2, SIMD::Backend::SSE41, SIMD::Backend::AVX2] {% else %} [SIMD::Backend::Auto, SIMD::Backend::NEON] {% end %}
backends.each do |b|
  show("n=0 add(UInt8) #{b}") { SIMD.add(e8, e8, e8, backend: b) }
  show("n=0 not_equal_mask(UInt32) #{b}") { SIMD.not_equal_mask(e32, e32, e32, backend: b) }
end
