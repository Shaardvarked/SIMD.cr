# AVX2 and AVX-512 candidates for the masked calls. They and the base C need AVX2.
#
# AVX2: 32 lanes a step, then 8, then the last 8 again if lanes are left. A shift
# puts the bit of each lane in its sign bit, the only one that `vpmaskmovd`,
# `vpgatherdd` and `vblendvps` look at.
#
# `cmov`: 16 lanes a step, then the last 16 again if lanes are left. An inactive
# lane gets the place of a local variable, as in `plain blocks`. LLVM makes twice
# the instructions of that on x86-64: it tests some of the mask bits in vectors
# and shifts each index by itself.
#
# AVX-512: 64 lanes a step, or 16 for the indexed calls, then 16, then the lanes
# that are left under a mask. So these take any length.
abort "needs a CPU with AVX2" unless SIMD::CPU.features.avx2?

module Kernels
  # What moves mask bit `k` to bit 31, for 32 lanes.
  SHIFTS = Slice(UInt32).new(32) { |k| 31_u32 - k }

  # `op` is "load", "store", "gather" or "max", which returns the largest active
  # index. Needs 8 lanes, and the bits of the last 8 in `tail`.
  macro avx2(op, to, from, idx, mask, n, fill, tail)
    {% begin %}
      {% indexed = op == "gather" || op == "max" %}
      {% fills = op == "load" || op == "gather" %}
      %to, %base, %mask, %n = {{to}}, {{from}}, {{mask}}, {{n}}
      %from = {{(indexed ? "#{idx}.as(UInt32*)" : from).id}}
      %shifts = SHIFTS.to_unsafe
      asm("vmovdqu ($5), %ymm8
           vmovdqu 32($5), %ymm9
           vmovdqu 64($5), %ymm10
           vmovdqu 96($5), %ymm11
           {% if fills %}
             vmovd ${7:k}, %xmm12
             vpbroadcastd %xmm12, %ymm12
           {% elsif op == "max" %}
             {% for g in 4..7 %}
               vpxor %xmm{{g}}, %xmm{{g}}, %xmm{{g}}
             {% end %}
           {% end %}
           subq $$32, $3
           jb 2f
           1:
           vpbroadcastd ($2), %ymm0
           {% for step in [32, 8, 0] %}
             {% if step == 8 %}
               2:
               addq $$24, $3
               js 4f
               3:
               vpbroadcastb ($2), %ymm0
             {% elsif step == 0 %}
               4:
               addq $$8, $3
               je 5f
               leaq -32($0,$3,4), $0
               leaq -32($1,$3,4), $1
               vmovd ${4:k}, %xmm0
               vpbroadcastd %xmm0, %ymm0
             {% end %}
             {% for g in 0...(step == 32 ? 4 : 1) %}
               vpsllvd %ymm{{8 + g}}, %ymm0, %ymm1
               {% if op == "load" %}
                 vpmaskmovd {{32 * g}}($1), %ymm1, %ymm2
                 vblendvps %ymm1, %ymm2, %ymm12, %ymm2
                 vmovdqu %ymm2, {{32 * g}}($0)
               {% elsif op == "store" %}
                 vmovdqu {{32 * g}}($1), %ymm2
                 vpmaskmovd %ymm2, %ymm1, {{32 * g}}($0)
               {% elsif op == "gather" %}
                 vmovdqu {{32 * g}}($1), %ymm3
                 vmovdqa %ymm12, %ymm2
                 vpgatherdd %ymm1, ($6,%ymm3,4), %ymm2
                 vmovdqu %ymm2, {{32 * g}}($0)
               {% else %}
                 vpmaskmovd {{32 * g}}($1), %ymm1, %ymm1
                 vpmaxud %ymm1, %ymm{{4 + g}}, %ymm{{4 + g}}
               {% end %}
             {% end %}
             {% if step > 0 %}
               addq $${{step // 8}}, $2
               addq $${{4 * step}}, $0
               addq $${{4 * step}}, $1
               subq $${{step}}, $3
               {{(step == 32 ? "jae 1b" : "jns 3b").id}}
             {% end %}
           {% end %}
           5:
           {% if op == "max" %}
             vpmaxud %ymm5, %ymm4, %ymm4
             vpmaxud %ymm7, %ymm6, %ymm6
             vpmaxud %ymm6, %ymm4, %ymm4
             vextracti128 $$1, %ymm4, %xmm5
             vpmaxud %xmm5, %xmm4, %xmm4
             vpshufd $$0x4E, %xmm4, %xmm5
             vpmaxud %xmm5, %xmm4, %xmm4
             vpshufd $$0xB1, %xmm4, %xmm5
             vpmaxud %xmm5, %xmm4, %xmm4
             vmovd %xmm4, ${0:k}
           {% end %}
           vzeroupper"
              : "=&r"(%to), "=&r"(%from), "=&r"(%mask), "=&r"(%n)
              : "r"({{tail}}), "r"(%shifts), "r"(%base), "r"({{fill}}), "0"(%to), "1"(%from), "2"(%mask), "3"(%n)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      %to.address.to_u32!
    {% end %}
  end

  # `op` is "store", "gather" or "scatter". Needs 16 lanes, and the bits of the last
  # 16 in `tail`.
  macro cmov(op, to, from, idx, mask, n, fill, tail)
    {% begin %}
      {% indexed = op != "store" %}
      {% reads = op == "gather" %}
      %mask, %left = {{mask}}, {{n}} &- 16
      # The cursors: results or indices, and values or indices.
      %to = {{(op == "scatter" ? "#{idx}.as(UInt32*)" : to).id}}
      %from = {{(reads ? "#{idx}.as(UInt32*)" : from).id}}
      %base = {{(reads ? from : to).id}}
      {% if indexed %}
        %room = uninitialized UInt8[8]
        %aside = beside(%room.to_unsafe, %base)
        {% if reads %}
          SIMD::Unaligned.store(%aside, UInt32, {{fill}})
        {% end %}
        %other = %aside.address &- %base.address
        %other = (%other.to_i64! >> 2).to_u64!
      {% else %}
        %room = uninitialized UInt32[16]
        %other = %room.to_unsafe.address
      {% end %}
      asm("testq $3, $3
           je 2f
           1:
           movzwl ($2), %eax
           {% for last in [false, true] %}
             {% if last %}
               2:
               leaq ($0,$3,4), $0
               leaq ($1,$3,4), $1
               movl ${4:k}, %eax
             {% end %}
             {% for four in [0, 4, 8, 12] %}
               {% for j in 0...4 %}
                 {{(indexed ? "movl #{4 * (four + j)}(#{(reads ? "$1" : "$0").id}), %r#{8 + j}d" : "movq $0, %r#{8 + j}").id}}
                 btl $${{four + j}}, %eax
                 cmovncq $5, %r{{8 + j}}
               {% end %}
               {% if reads %}
                 vmovd ($6,%r8,4), %xmm0
                 vpinsrd $$1, ($6,%r9,4), %xmm0, %xmm0
                 vpinsrd $$2, ($6,%r10,4), %xmm0, %xmm0
                 vpinsrd $$3, ($6,%r11,4), %xmm0, %xmm0
                 vmovdqu %xmm0, {{4 * four}}($0)
               {% else %}
                 {% for j in 0...4 %}
                   movl {{4 * (four + j)}}($1), %ecx
                   movl %ecx, {{(indexed ? "($6,%r#{8 + j},4)" : "#{4 * (four + j)}(%r#{8 + j})").id}}
                 {% end %}
               {% end %}
             {% end %}
             {% unless last %}
               addq $$2, $2
               addq $$64, $0
               addq $$64, $1
               subq $$16, $3
               ja 1b
             {% end %}
           {% end %}"
              : "=&r"(%to), "=&r"(%from), "=&r"(%mask), "=&r"(%left)
              : "r"({{tail}}), "r"(%other), "r"(%base), "0"(%to), "1"(%from), "2"(%mask), "3"(%left)
              : "rax", "rcx", "r8", "r9", "r10", "r11", "xmm0", "cc", "memory" : "volatile")
    {% end %}
  end

  # Gathers with plain loads. Inactive lanes read `src[top]`, where `top` is an
  # active index, and get `fill` after. Needs 8 lanes and an active one.
  macro gather_loads(to, from, idx, mask, n, fill, tail, top)
    %to, %at, %mask, %left, %from = {{to}}, {{idx}}, {{mask}}, {{n}} &- 8, {{from}}
    %room = uninitialized UInt32[8]
    %indices = %room.to_unsafe
    %shifts = SHIFTS.to_unsafe
    asm("vmovdqu ($7), %ymm8
         vmovd ${8:k}, %xmm12
         vpbroadcastd %xmm12, %ymm12
         vmovd ${9:k}, %xmm13
         vpbroadcastd %xmm13, %ymm13
         testq $3, $3
         je 2f
         1:
         vpbroadcastb ($2), %ymm0
         {% for last in [false, true] %}
           {% if last %}
             2:
             leaq ($0,$3,4), $0
             leaq ($1,$3,4), $1
             vmovd ${4:k}, %xmm0
             vpbroadcastd %xmm0, %ymm0
           {% end %}
           vpsllvd %ymm8, %ymm0, %ymm1
           vblendvps %ymm1, ($1), %ymm13, %ymm3
           vmovdqu %ymm3, ($6)
           {% for half in [0, 1] %}
             movl {{16 * half}}($6), %r8d
             movl {{16 * half + 4}}($6), %r9d
             movl {{16 * half + 8}}($6), %r10d
             movl {{16 * half + 12}}($6), %r11d
             vmovd ($5,%r8,4), %xmm{{4 + half}}
             vpinsrd $$1, ($5,%r9,4), %xmm{{4 + half}}, %xmm{{4 + half}}
             vpinsrd $$2, ($5,%r10,4), %xmm{{4 + half}}, %xmm{{4 + half}}
             vpinsrd $$3, ($5,%r11,4), %xmm{{4 + half}}, %xmm{{4 + half}}
           {% end %}
           vinserti128 $$1, %xmm5, %ymm4, %ymm4
           vblendvps %ymm1, %ymm4, %ymm12, %ymm4
           vmovdqu %ymm4, ($0)
           {% unless last %}
             addq $$1, $2
             addq $$32, $0
             addq $$32, $1
             subq $$8, $3
             ja 1b
           {% end %}
         {% end %}
         vzeroupper"
            : "=&r"(%to), "=&r"(%at), "=&r"(%mask), "=&r"(%left)
            : "r"({{tail}}), "r"(%from), "r"(%indices), "r"(%shifts), "r"({{fill}}), "r"({{top}}), "0"(%to), "1"(%at), "2"(%mask), "3"(%left)
            : "r8", "r9", "r10", "r11", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
  end

  # The same as `avx2` with "scatter" too, for any length. `tail` has the mask bits of the last
  # n % 16 lanes, and `lanes` a bit for each of those lanes.
  macro avx512(op, to, from, idx, mask, n, fill, tail, lanes)
    {% begin %}
      {% fills = op == "load" || op == "gather" %}
      {% wide = op == "gather" || op == "scatter" ? 1 : 4 %}
      %mask, %n = {{mask}}, {{n}}
      # The cursors: results or indices, and values or indices.
      %to = {{(op == "scatter" ? "#{idx}.as(UInt32*)" : to).id}}
      %from = {{(op == "gather" || op == "max" ? "#{idx}.as(UInt32*)" : from).id}}
      %base = {{(op == "scatter" ? to : from).id}}
      asm("{% if fills %}
             vpbroadcastd ${7:k}, %zmm12
           {% elsif op == "max" %}
             {% for g in 4..7 %}
               vpxor %xmm{{g}}, %xmm{{g}}, %xmm{{g}}
             {% end %}
           {% end %}
           {% for step in (wide == 4 ? [64, 16, 0] : [16, 0]) %}
             {% if step == 64 %}
               subq $$64, $3
               jb 2f
               1:
             {% elsif step == 16 %}
               {% if wide == 4 %}
                 2:
                 addq $$48, $3
               {% else %}
                 subq $$16, $3
               {% end %}
               js 4f
               3:
             {% else %}
               4:
               testl ${5:k}, ${5:k}
               je 5f
               kmovw ${4:k}, %k1
               kmovw ${5:k}, %k2
             {% end %}
             {% below = step == 0 ? "{%k2}" : "" %}
             {% zeroed = step == 0 ? "{%k2}{z}" : "" %}
             {% for g in 0...(step == 64 ? 4 : 1) %}
               {% unless step == 0 %}
                 kmovw {{2 * g}}($2), %k1
               {% end %}
               {% if op == "load" %}
                 vmovdqa64 %zmm12, %zmm1
                 vmovdqu32 {{64 * g}}($1), %zmm1{{"{%k1}".id}}
                 vmovdqu32 %zmm1, {{64 * g}}($0){{below.id}}
               {% elsif op == "store" %}
                 vmovdqu32 {{64 * g}}($1), %zmm1{{zeroed.id}}
                 vmovdqu32 %zmm1, {{64 * g}}($0){{"{%k1}".id}}
               {% elsif op == "gather" %}
                 vmovdqu32 ($1), %zmm3{{zeroed.id}}
                 vmovdqa64 %zmm12, %zmm2
                 vpgatherdd ($6,%zmm3,4), %zmm2{{"{%k1}".id}}
                 vmovdqu32 %zmm2, ($0){{below.id}}
               {% elsif op == "scatter" %}
                 vmovdqu32 ($0), %zmm3{{zeroed.id}}
                 vmovdqu32 ($1), %zmm2{{zeroed.id}}
                 vpscatterdd %zmm2, ($6,%zmm3,4){{"{%k1}".id}}
               {% else %}
                 vpmaxud {{64 * g}}($1), %zmm{{4 + g}}, %zmm{{4 + g}}{{"{%k1}".id}}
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
           {% if op == "max" %}
             vpmaxud %zmm5, %zmm4, %zmm4
             vpmaxud %zmm7, %zmm6, %zmm6
             vpmaxud %zmm6, %zmm4, %zmm4
             vextracti64x4 $$1, %zmm4, %ymm5
             vpmaxud %ymm5, %ymm4, %ymm4
             vextracti128 $$1, %ymm4, %xmm5
             vpmaxud %xmm5, %xmm4, %xmm4
             vpshufd $$0x4E, %xmm4, %xmm5
             vpmaxud %xmm5, %xmm4, %xmm4
             vpshufd $$0xB1, %xmm4, %xmm5
             vpmaxud %xmm5, %xmm4, %xmm4
             vmovd %xmm4, ${0:k}
           {% end %}
           vzeroupper"
              : "=&r"(%to), "=&r"(%from), "=&r"(%mask), "=&r"(%n)
              : "r"({{tail}}), "r"({{lanes}}), "r"(%base), "r"({{fill}}), "0"(%to), "1"(%from), "2"(%mask), "3"(%n)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
      %to.address.to_u32!
    {% end %}
  end

  {% for op in %w(load store max) %}
    @[TargetFeature("+avx2", cpu: "x86-64")]
    def self.{{op.id}}_avx2(to : UInt32*, from : UInt32*, idx : Int32*, mask : UInt8*, n : Int64, fill : UInt32) : UInt32
      tail = bits(mask, n &- 8, 8_i64)
      avx2({{op}}, to, from, idx, mask, n, fill, tail)
    end
  {% end %}

  # The indexed ones check first, as the library would. They return false for an
  # index that is not below `size`, which must not be 0.
  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.gather_avx2(to : UInt32*, from : UInt32*, idx : Int32*, mask : UInt8*, n : Int64, fill : UInt32, size : UInt32) : Bool
    tail = bits(mask, n &- 8, 8_i64)
    top = avx2("max", to, from, idx, mask, n, fill, tail)
    return false if top >= size
    avx2("gather", to, from, idx, mask, n, fill, tail)
    true
  end

  # `cmov` in all three needs 16 lanes.
  def self.store_cmov(to : UInt32*, from : UInt32*, mask : UInt8*, n : Int64) : Nil
    tail = bits(mask, n &- 16, 16_i64)
    cmov("store", to, from, to, mask, n, 0_u32, tail)
  end

  {% for op in %w(gather scatter) %}
    @[TargetFeature("+avx2", cpu: "x86-64")]
    def self.{{op.id}}_cmov(to : UInt32*, from : UInt32*, idx : Int32*, mask : UInt8*, n : Int64, fill : UInt32, size : UInt32) : Bool
      tail = bits(mask, n &- 16, 16_i64)
      end_bits = tail >> 8
      top = avx2("max", to, from, idx, mask, n, fill, end_bits)
      return false if top >= size
      cmov({{op}}, to, from, idx, mask, n, fill, tail)
      true
    end
  {% end %}

  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.gather_plain_loads(to : UInt32*, from : UInt32*, idx : Int32*, mask : UInt8*, n : Int64, fill : UInt32, size : UInt32) : Bool
    tail = bits(mask, n &- 8, 8_i64)
    top = avx2("max", to, from, idx, mask, n, fill, tail)
    return false if top >= size
    if top == 0
      # Index 0 is the only one in use, or no lane is active.
      Plain.each(mask, n) { |i, on| Plain.put(to + i, on ? Plain.get(from) : fill) }
    else
      gather_loads(to, from, idx, mask, n, fill, tail, top)
    end
    true
  end

  {% for op in %w(load store) %}
    @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl", cpu: "x86-64")]
    def self.{{op.id}}_avx512(to : UInt32*, from : UInt32*, idx : Int32*, mask : UInt8*, n : Int64, fill : UInt32) : Nil
      rest = n & 15
      tail = rest == 0 ? 0_u32 : bits(mask, n &- rest, rest)
      lanes = (1_u32 << rest) &- 1
      avx512({{op}}, to, from, idx, mask, n, fill, tail, lanes)
    end
  {% end %}

  {% for op in %w(gather scatter) %}
    @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl", cpu: "x86-64")]
    def self.{{op.id}}_avx512(to : UInt32*, from : UInt32*, idx : Int32*, mask : UInt8*, n : Int64, fill : UInt32, size : UInt32) : Bool
      rest = n & 15
      tail = rest == 0 ? 0_u32 : bits(mask, n &- rest, rest)
      lanes = (1_u32 << rest) &- 1
      top = avx512("max", to, from, idx, mask, n, fill, tail, lanes)
      return false if top >= size
      avx512({{op}}, to, from, idx, mask, n, fill, tail, lanes)
      true
    end
  {% end %}
end

module Sides
  {% for again in ["", " again"] %}
    side("load", "avx2 maskmov{{again.id}}") do
      return load_plain_short(dst, src, idx, mask) if n < 8
      Kernels.load_avx2(d, s, x, m, n, fill)
    end
  {% end %}
  side("store", "avx2 maskmov") do
    return store_plain_bits(dst, src, idx, mask) if n < 8
    Kernels.store_avx2(d, s, x, m, n, fill)
  end
  side("gather", "avx2 gather") do
    return gather_plain_bits(dst, src, idx, mask) if n < 8 || src.empty?
    return Kernels.gather_avx2(d, s, x, m, n, fill, src.size.to_u32!)
  end

  side("gather", "avx2 loads") do
    return gather_plain_bits(dst, src, idx, mask) if n < 8 || src.empty?
    return Kernels.gather_plain_loads(d, s, x, m, n, fill, src.size.to_u32!)
  end
  side("store", "avx2 cmov") do
    return store_plain_bits(dst, src, idx, mask) if n < 16
    Kernels.store_cmov(d, s, m, n)
  end
  {% for op in %w(gather scatter) %}
    side({{op}}, "avx2 cmov") do
      slice = {{(op == "gather" ? "src" : "dst").id}}
      return {{op.id}}_plain_bits(dst, src, idx, mask) if n < 16 || slice.empty?
      return Kernels.{{op.id}}_cmov(d, s, x, m, n, fill, slice.size.to_u32!)
    end
  {% end %}

  # The index check of the library's `gather` and `scatter` with a mask, then the
  # copy of `plain blocks`.
  {% for op in %w(gather scatter) %}
    side({{op}}, "avx2 check") do
      return {{op.id}}_plain_bits(dst, src, idx, mask) if n < 16
      reject(Kernels.max_avx2(d, s, x, m, n, fill), {{(op == "gather" ? "src" : "dst").id}}.size)
      {{op.id}}_checked_blocks(d, s, x, m, n, fill)
    end
  {% end %}

  {% for op in %w(load store gather scatter) %}
    side({{op}}, "avx512 masked", SIMD::CPU.avx512?) do
      {% if op == "load" || op == "store" %}
        Kernels.{{op.id}}_avx512(d, s, x, m, n, fill)
      {% else %}
        slice = {{(op == "gather" ? "src" : "dst").id}}
        return {{op.id}}_plain_bits(dst, src, idx, mask) if slice.empty?
        return Kernels.{{op.id}}_avx512(d, s, x, m, n, fill, slice.size.to_u32!)
      {% end %}
    end
    c_side({{op}}, "c512 if", c512_{{op.id}}_if, SIMD::CPU.avx512?)
    c_side({{op}}, "c512 hand", c512_{{op.id}}_hand, SIMD::CPU.avx512?)
  {% end %}
  {% for op in %w(load store gather) %}
    c_side({{op}}, "c hand", c_{{op.id}}_hand)
  {% end %}
end
