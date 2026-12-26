# SVE candidates for the masked calls, at any vector length and any count.
#
# A step is four vectors, so that `ldr` reads exactly the mask bytes of one step
# into a predicate. Two rounds of unpacking make a predicate for each vector.
# The last step loads a copy of the bytes that are left, with zeros after them,
# and `whilelo` ends its writes.
module Kernels
  # `op` is "load", "store", "gather", "scatter" or "max", which returns the
  # largest active index. `rest` has room for 32 bytes, all 0.
  macro sve(op, to, from, idx, mask, n, fill, rest)
    {% begin %}
      {% fills = op == "load" || op == "gather" %}
      %mask, %n = {{mask}}, {{n}}
      # The cursors: results or indices, and values or indices.
      %to = {{(op == "scatter" ? "#{idx}.as(UInt32*)" : to).id}}
      %from = {{(op == "gather" || op == "max" ? "#{idx}.as(UInt32*)" : from).id}}
      %base = {{(op == "scatter" ? to : from).id}}
      asm("cntb x9
           ptrue p7.s
           {% if fills %}
             dup z0.s, ${6:w}
           {% elsif op == "max" %}
             {% for g in 16..19 %}
               dup z{{g}}.s, #0
             {% end %}
           {% end %}
           subs $3, $3, x9
           b.lo 2f
           1:
           ldr p0, [$2]
           {% for last in [false, true] %}
             {% if last %}
               2:
               adds $3, $3, x9
               b.eq 5f
               add x10, $3, #7
               lsr x10, x10, #3
               3:
               subs x10, x10, #1
               ldrb w11, [$2, x10]
               strb w11, [$4, x10]
               b.ne 3b
               ldr p0, [$4]
               cntw x11
             {% end %}
             punpklo p5.h, p0.b
             punpkhi p6.h, p0.b
             punpklo p1.h, p5.b
             punpkhi p2.h, p5.b
             punpklo p3.h, p6.b
             punpkhi p4.h, p6.b
             {% for g in 0...4 %}
               {% p = "p#{g + 1}".id %}
               {% if last && fills %}
                 whilelo p7.s, x10, $3
                 add x10, x10, x11
               {% end %}
               {% if op == "load" || op == "store" %}
                 ld1w {z1.s}, {{p}}/z, [$1, {{g}}, mul vl]
               {% else %}
                 ld1w {z2.s}, {{p}}/z, [{{(op == "scatter" ? "$0" : "$1").id}}, {{g}}, mul vl]
               {% end %}
               {% if op == "gather" %}
                 ld1w {z1.s}, {{p}}/z, [$5, z2.s, uxtw #2]
               {% elsif op == "scatter" %}
                 ld1w {z1.s}, {{p}}/z, [$1, {{g}}, mul vl]
                 st1w {z1.s}, {{p}}, [$5, z2.s, uxtw #2]
               {% elsif op == "store" %}
                 st1w {z1.s}, {{p}}, [$0, {{g}}, mul vl]
               {% elsif op == "max" %}
                 umax z{{16 + g}}.s, {{p}}/m, z{{16 + g}}.s, z2.s
               {% end %}
               {% if fills %}
                 sel z1.s, {{p}}, z1.s, z0.s
                 st1w {z1.s}, p7, [$0, {{g}}, mul vl]
               {% end %}
             {% end %}
             {% unless last %}
               addpl $2, $2, #1
               addvl $0, $0, #4
               addvl $1, $1, #4
               subs $3, $3, x9
               b.hs 1b
             {% end %}
           {% end %}
           5:
           {% if op == "max" %}
             umax z16.s, p7/m, z16.s, z17.s
             umax z18.s, p7/m, z18.s, z19.s
             umax z16.s, p7/m, z16.s, z18.s
             umaxv s16, p7, z16.s
             fmov ${0:w}, s16
           {% end %}"
              : "=&r"(%to), "=&r"(%from), "=&r"(%mask), "=&r"(%n)
              : "r"({{rest}}), "r"(%base), "r"({{fill}}), "0"(%to), "1"(%from), "2"(%mask), "3"(%n)
              : "x9", "x10", "x11", "z0", "z1", "z2", "z16", "z17", "z18", "z19", "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "cc", "memory" : "volatile")
      %to.address.to_u32!
    {% end %}
  end

  {% for op in %w(load store) %}
    @[TargetFeature("+sve")]
    def self.{{op.id}}_sve(to : UInt32*, from : UInt32*, idx : Int32*, mask : UInt8*, n : Int64, fill : UInt32) : Nil
      room = StaticArray(UInt64, 4).new(0_u64)
      rest = room.to_unsafe
      sve({{op}}, to, from, idx, mask, n, fill, rest)
    end
  {% end %}

  # These check first, as the library would. They return false for an index that
  # is not below `size`, which must not be 0.
  {% for op in %w(gather scatter) %}
    @[TargetFeature("+sve")]
    def self.{{op.id}}_sve(to : UInt32*, from : UInt32*, idx : Int32*, mask : UInt8*, n : Int64, fill : UInt32, size : UInt32) : Bool
      room = StaticArray(UInt64, 4).new(0_u64)
      rest = room.to_unsafe
      top = sve("max", to, from, idx, mask, n, fill, rest)
      return false if top >= size
      sve({{op}}, to, from, idx, mask, n, fill, rest)
      true
    end
  {% end %}

  @[TargetFeature("+sve")]
  def self.sve_bits : Int64
    bytes = 0_i64
    asm("cntb $0" : "=r"(bytes) ::: "volatile")
    bytes * 8
  end
end

module Sides
  {% for op in %w(load store gather scatter) %}
    side({{op}}, "sve", SIMD::CPU.sve?) do
      {% if op == "load" || op == "store" %}
        Kernels.{{op.id}}_sve(d, s, x, m, n, fill)
      {% else %}
        slice = {{(op == "gather" ? "src" : "dst").id}}
        return {{op.id}}_plain_bits(dst, src, idx, mask) if slice.empty?
        return Kernels.{{op.id}}_sve(d, s, x, m, n, fill, slice.size.to_u32!)
      {% end %}
    end
    c_side({{op}}, "csve if", csve_{{op.id}}_if, SIMD::CPU.sve?)
    c_side({{op}}, "csve hand", csve_{{op.id}}_hand, SIMD::CPU.sve?)
  {% end %}
end
