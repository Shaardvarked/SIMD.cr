# Arm candidates for benchmark-scatter-candidates.cr.
module Kernels
  # Two indices and two values to a general register, eight elements a step.
  def self.copy_pairs(to : Pointer(UInt32), from : Pointer(UInt32), at : Pointer(Int32), n : Int64) : Nil
    left = n &- 8
    {% begin %}
      asm("cbz $2, 2f
           1:
           {% for last in [false, true] %}
             {% if last %}
               add $0, $0, $2, lsl #2
               add $1, $1, $2, lsl #2
               2:
             {% end %}
             ldp x8, x9, [$1]
             ldp x10, x11, [$1, #16]
             ldp x12, x13, [$0]
             ldp x14, x15, [$0, #16]
             {% for k in 0..3 %}
               str w{{12 + k}}, [$3, w{{8 + k}}, uxtw #2]
               lsr x{{8 + k}}, x{{8 + k}}, #32
               lsr x{{12 + k}}, x{{12 + k}}, #32
               str w{{12 + k}}, [$3, x{{8 + k}}, lsl #2]
             {% end %}
             {% unless last %}
               add $0, $0, #32
               add $1, $1, #32
               subs $2, $2, #8
               b.hi 1b
             {% end %}
           {% end %}"
              : "=&r"(from), "=&r"(at), "=&r"(left)
              : "r"(to), "0"(from), "1"(at), "2"(left)
              : "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "cc", "memory" : "volatile")
    {% end %}
  end

  # The SVE scatter instruction, one vector a step.
  @[TargetFeature("+sve2")]
  def self.copy_sve(to : Pointer(UInt32), from : Pointer(UInt32), at : Pointer(Int32), n : Int64) : Nil
    i = 0_i64
    asm("mov $0, #0
         whilelt p0.s, $0, $4
         1:
         ld1w {z1.s}, p0/z, [$3, $0, lsl #2]
         ld1w {z0.s}, p0/z, [$2, $0, lsl #2]
         st1w {z0.s}, p0, [$1, z1.s, uxtw #2]
         incw $0
         whilelt p0.s, $0, $4
         b.first 1b"
            : "=&r"(i)
            : "r"(to), "r"(from), "r"(at), "r"(n)
            : "z0", "z1", "p0", "cc", "memory" : "volatile")
  end
end
