# Masked loads and stores with AVX-512, whose masked moves never touch an element
# that is off. The indexed calls use the AVX2 kernels at this level too: the
# AVX-512 gather and scatter were slower than those on Zen 4 and Zen 5.
module SIMD::X86::AVX512
  @[AlwaysInline]
  def self.masked_load(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes, fill : UInt32) : Nil
    masked_load_avx512(dst.to_unsafe, src.to_unsafe, mask.to_unsafe, dst.size.to_i64, fill)
  end

  @[AlwaysInline]
  def self.masked_store(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes) : Nil
    masked_store_avx512(dst.to_unsafe, src.to_unsafe, mask.to_unsafe, dst.size.to_i64, 0_u32)
  end

  # 64 lanes a step, then 16, then the 0 to 15 that are left, under a mask. Takes
  # any number of lanes.
  {% for op in %w(load store) %}
    @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl", cpu: "x86-64")]
    def self.masked_{{op.id}}_avx512(to : UInt32*, from : UInt32*, mask : UInt8*, n : Int64, fill : UInt32) : Nil
      rest = n & 15
      lanes = (1_u32 << rest) &- 1
      tail = 0_u32
      if rest != 0
        # One or two bytes, the first at a multiple of 16 lanes.
        first = mask + ((n &- rest) >> 3)
        tail = first[0].to_u32!
        tail |= first[1].to_u32! << 8 if rest > 8
      end
      asm("{% if op == "load" %}
             vpbroadcastd ${6:k}, %zmm12
           {% end %}
           {% for step in [64, 16, 0] %}
             {% if step == 64 %}
               subq $$64, $3
               jb 2f
               1:
             {% elsif step == 16 %}
               2:
               addq $$48, $3
               js 4f
               3:
             {% else %}
               4:
               testl ${5:k}, ${5:k}
               je 5f
               kmovw ${4:k}, %k1
               kmovw ${5:k}, %k2
             {% end %}
             {% for g in 0...(step == 64 ? 4 : 1) %}
               {% unless step == 0 %}
                 kmovw {{2 * g}}($2), %k1
               {% end %}
               {% if op == "load" %}
                 vmovdqa64 %zmm12, %zmm1
                 vmovdqu32 {{64 * g}}($1), %zmm1{{"{%k1}".id}}
                 vmovdqu32 %zmm1, {{64 * g}}($0){{(step == 0 ? "{%k2}" : "").id}}
               {% else %}
                 vmovdqu32 {{64 * g}}($1), %zmm1{{(step == 0 ? "{%k2}{z}" : "").id}}
                 vmovdqu32 %zmm1, {{64 * g}}($0){{"{%k1}".id}}
               {% end %}
             {% end %}
             {% if step > 0 %}
               addq $${{step // 8}}, $2
               addq $${{4 * step}}, $0
               addq $${{4 * step}}, $1
               subq $${{step}}, $3
               {{(step == 64 ? "jae 1b" : "jns 3b").id}}
             {% end %}
           {% end %}
           5:
           vzeroupper"
              : "=&r"(to), "=&r"(from), "=&r"(mask), "=&r"(n)
              : "r"(tail), "r"(lanes), "r"(fill), "0"(to), "1"(from), "2"(mask), "3"(n)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
    end
  {% end %}
end
