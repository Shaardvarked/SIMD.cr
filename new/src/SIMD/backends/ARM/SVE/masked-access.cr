# Masked loads and stores with SVE, whose predicated accesses never touch an
# element that is off. They took half the time of NEON on Neoverse N2 and V3. The
# SVE gather and scatter were slower than NEON there, so those have no kernel.
module SIMD::ARM::SVE
  @[AlwaysInline]
  def self.masked_load(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes, fill : UInt32) : Nil
    masked_load_sve(dst.to_unsafe, src.to_unsafe, mask.to_unsafe, dst.size.to_i64, fill)
  end

  @[AlwaysInline]
  def self.masked_store(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes) : Nil
    masked_store_sve(dst.to_unsafe, src.to_unsafe, mask.to_unsafe, dst.size.to_i64, 0_u32)
  end

  # Any vector length and any number of lanes. A step is four vectors, so `ldr`
  # reads exactly the mask bytes of one step into a predicate. Two rounds of
  # unpacking make a predicate for each vector. The last step loads a copy of the
  # bytes that are left, with zeros after them, and `whilelo` ends its writes.
  {% for op in %w(load store) %}
    @[TargetFeature("+sve")]
    def self.masked_{{op.id}}_sve(to : UInt32*, from : UInt32*, mask : UInt8*, n : Int64, fill : UInt32) : Nil
      # The mask bytes of one step at the longest vector length, 2,048 bits.
      room = StaticArray(UInt64, 4).new(0_u64)
      rest = room.to_unsafe
      asm("cntb x9
           ptrue p7.s
           {% if op == "load" %}
             dup z0.s, ${5:w}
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
               ld1w {z1.s}, {{p}}/z, [$1, {{g}}, mul vl]
               {% if op == "store" %}
                 st1w {z1.s}, {{p}}, [$0, {{g}}, mul vl]
               {% else %}
                 {% if last %}
                   whilelo p7.s, x10, $3
                   add x10, x10, x11
                 {% end %}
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
           5:"
              : "=&r"(to), "=&r"(from), "=&r"(mask), "=&r"(n)
              : "r"(rest), "r"(fill), "0"(to), "1"(from), "2"(mask), "3"(n)
              : "x9", "x10", "x11", "z0", "z1", "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "cc", "memory" : "volatile")
    end
  {% end %}
end
