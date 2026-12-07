# Reproducer for tools/rosetta_known.txt entry N4: Rosetta 2 translates the
# AVX2 variable shifts vpsrlvq and vpsllvq using only the low 32 bits of each
# 64-bit count. x86 semantics: any count above 63 shifts every bit out.
#
#   tools/rosetta_x86.sh crystal run tools/probes/rosetta/variable_shift.cr
#
# Exits 0 when the results match x86 semantics (native x86-64 with AVX2), and
# 1 when they show the defect. Needs AVX2; standalone (no `require "simd"`).
{% unless flag?(:x86_64) %}
  {% raise "x86-64 only; on an Apple-silicon Mac run it through tools/rosetta_x86.sh" %}
{% end %}

@[TargetFeature("+avx2")]
def variable_shifts(counts : StaticArray(UInt64, 4)) : {StaticArray(UInt64, 4), StaticArray(UInt64, 4)}
  values = StaticArray(UInt64, 4).new(0xF0F0_F0F0_F0F0_F0F0_u64)
  right = StaticArray(UInt64, 4).new(0_u64)
  left = StaticArray(UInt64, 4).new(0_u64)
  asm("vmovdqu ($0), %ymm0
       vmovdqu ($1), %ymm1
       vpsrlvq %ymm1, %ymm0, %ymm2
       vpsllvq %ymm1, %ymm0, %ymm3
       vmovdqu %ymm2, ($2)
       vmovdqu %ymm3, ($3)
       vzeroupper" :: "r"(values.to_unsafe), "r"(counts.to_unsafe), "r"(right.to_unsafe), "r"(left.to_unsafe) : "xmm0", "xmm1", "xmm2", "xmm3", "memory" : "volatile")
  {right, left}
end

counts = StaticArray[4_u64, 64_u64, 0x1_0000_0000_u64, 0x100_u64]
right, left = variable_shifts(counts)
wrong = 0
counts.each_with_index do |count, i|
  value = 0xF0F0_F0F0_F0F0_F0F0_u64
  want_right = count > 63 ? 0_u64 : value >> count
  want_left = count > 63 ? 0_u64 : value << count
  ok = right[i] == want_right && left[i] == want_left
  wrong += 1 unless ok
  puts "count=0x#{count.to_s(16)} vpsrlvq=0x#{right[i].to_s(16)} vpsllvq=0x#{left[i].to_s(16)} #{ok ? "ok" : "WRONG (x86: 0x#{want_right.to_s(16)}, 0x#{want_left.to_s(16)})"}"
end
if wrong > 0
  puts "variable_shift: #{wrong} wrong lane(s): the Rosetta defect (N4) reproduces"
  exit 1
end
puts "variable_shift: x86 semantics"
