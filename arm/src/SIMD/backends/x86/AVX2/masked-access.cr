# Masked access. `vpmaskmovd` loads and stores only the lanes whose sign bit is
# on. It is the fastest way on most CPUs, and `CPU.vpmaskmov?` can turn it off.
# Stores also go without it on AMD CPUs that have no AVX-512, where `cmov` wins.
#
# AVX2 has a masked gather too, but it was slower than plain loads on some CPUs
# and three times as slow on Ice Lake. So the indexed kernels use `cmov`: an
# inactive lane gets the place of a local variable. LLVM needs twice the
# instructions for the same choice in plain Crystal.
module SIMD::X86::AVX2
  # Shifts that move mask bit k to the sign bit of lane k, for 32 lanes.
  private MASK_SHIFTS = StaticArray(UInt32, 32).new { |k| 31_u32 &- k }

  # As `Scalar.masked_load`. Needs 8 lanes.
  @[AlwaysInline]
  def self.masked_load(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes, fill : UInt32) : Nil
    masked_load_avx2(dst.to_unsafe, src.to_unsafe, mask.to_unsafe, dst.size.to_i64, fill)
  end

  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.masked_load_avx2(to : UInt32*, from : UInt32*, mask : UInt8*, n : Int64, fill : UInt32) : Nil
    tail = Scalar.mask_bits(mask, n &- 8, 8_i64)
    masked_vectors("load", to, from, mask, n, fill, tail)
    SIMD::X86.finish_win64_avx
  end

  # As `Scalar.masked_store`. Needs 8 lanes.
  @[AlwaysInline]
  def self.masked_store(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes) : Nil
    masked_store_avx2(dst.to_unsafe, src.to_unsafe, mask.to_unsafe, dst.size.to_i64)
  end

  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.masked_store_avx2(to : UInt32*, from : UInt32*, mask : UInt8*, n : Int64) : Nil
    tail = Scalar.mask_bits(mask, n &- 8, 8_i64)
    masked_vectors("store", to, from, mask, n, 0_u32, tail)
    SIMD::X86.finish_win64_avx
  end

  # As `masked_store` without `vpmaskmovd`. Needs 16 lanes, but not AVX2.
  @[NoInline]
  def self.masked_store_cmov(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes) : Nil
    to, from, bits, n = dst.to_unsafe, src.to_unsafe, mask.to_unsafe, dst.size.to_i64
    tail = Scalar.mask_bits(bits, n &- 16, 16_i64)
    masked_cmov("store", to, from, to, bits, n, 0_u32, tail)
  end

  # 32 lanes a step, then 8, then the last 8 again if lanes are left. `op` is
  # "load", "store" or "max", which returns the largest active index in `from`.
  # Needs 8 lanes, and the mask bits of the last 8 in `tail`.
  private macro masked_vectors(op, to, from, mask, n, fill, tail)
    {% begin %}
      %to, %from, %mask, %n = {{to}}, {{from}}, {{mask}}, {{n}}
      %shifts = MASK_SHIFTS.to_unsafe
      asm("vmovdqu ($5), %ymm8
           vmovdqu 32($5), %ymm9
           vmovdqu 64($5), %ymm10
           vmovdqu 96($5), %ymm11
           {% if op == "load" %}
             vmovd ${6:k}, %xmm12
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
               {% else %}
                 vpsrad $$31, %ymm1, %ymm1
                 vpand {{32 * g}}($1), %ymm1, %ymm1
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
              : "r"({{tail}}), "r"(%shifts), "r"({{fill}}), "0"(%to), "1"(%from), "2"(%mask), "3"(%n)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      %to.address.to_u32!
    {% end %}
  end

  # 16 lanes a step, then the last 16 again if lanes are left. `op` is "store",
  # "gather" or "scatter". Needs 16 lanes, and the mask bits of the last 16 in
  # `tail`. The indexed ones need every active index checked.
  private macro masked_cmov(op, to, from, idx, mask, n, fill, tail)
    {% begin %}
      {% indexed = op != "store" %}
      {% reads = op == "gather" %}
      %mask, %left = {{mask}}, {{n}} &- 16
      # The cursors: results or indices, and values or indices.
      %to = {{(op == "scatter" ? "#{idx}.as(UInt32*)" : to).id}}
      %from = {{(reads ? "#{idx}.as(UInt32*)" : from).id}}
      %base = {{(reads ? from : to).id}}
      {% if indexed %}
        # The place of the local, in elements from the indexed slice.
        %room = uninitialized UInt8[8]
        %aside = Scalar.beside(%room.to_unsafe, %base)
        {% if reads %}
          Unaligned.store(%aside, UInt32, {{fill}})
        {% end %}
        %away = %aside.address &- %base.address
        %other = (%away.to_i64! >> 2).to_u64!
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

  # The masked `gather` and `scatter` for 16 lanes or more. They raise here for an
  # active index outside the indexed slice, which must not be empty.
  @[AlwaysInline]
  def self.gather(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), mask : Bytes, fill : UInt32) : Nil
    masked_gather_avx2(dst.to_unsafe, src.to_unsafe, indices.to_unsafe, mask.to_unsafe, indices.size, fill, src.size)
  end

  @[AlwaysInline]
  def self.scatter(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), mask : Bytes) : Nil
    masked_scatter_avx2(dst.to_unsafe, src.to_unsafe, indices.to_unsafe, mask.to_unsafe, indices.size, 0_u32, dst.size)
  end

  {% for op, indexed in {"gather" => "source", "scatter" => "destination"} %}
    @[TargetFeature("+avx2", cpu: "x86-64")]
    def self.masked_{{op.id}}_avx2(to : UInt32*, from : UInt32*, at : Int32*, mask : UInt8*, count : Int32, fill : UInt32, size : Int32) : Nil
      n = count.to_i64
      tail = Scalar.mask_bits(mask, n &- 16, 16_i64)
      tail_8 = tail >> 8
      first = at.as(UInt32*)
      largest = masked_vectors("max", first, first, mask, n, 0_u32, tail_8)
      if largest >= size.to_u32!
        SIMD.reject_active_index(Slice.new(at, count), size, Bytes.new(mask, (count + 7) >> 3), {{indexed}})
      end
      masked_cmov({{op}}, to, from, at, mask, n, fill, tail)
      SIMD::X86.finish_win64_avx
    end
  {% end %}
end
