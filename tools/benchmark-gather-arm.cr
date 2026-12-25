# SVE candidates for benchmark-gather-candidates.cr.
module Kernels
  @[TargetFeature("+sve2")]
  def self.max_sve(at : Pointer(Int32), n : Int64) : UInt32
    max = 0_u32
    i = 0_i64
    asm("mov $1, #0
       dup z0.s, #0
       ptrue p1.s
       whilelt p0.s, $1, $3
       1:
       ld1w {z1.s}, p0/z, [$2, $1, lsl #2]
       umax z0.s, p0/m, z0.s, z1.s
       incw $1
       whilelt p0.s, $1, $3
       b.first 1b
       umaxv s0, p1, z0.s
       fmov ${0:w}, s0"
            : "=r"(max), "=&r"(i)
            : "r"(at), "r"(n)
            : "z0", "z1", "p0", "p1", "cc", "memory" : "volatile")
    max
  end

  @[TargetFeature("+sve2")]
  def self.copy_sve(to : Pointer(UInt32), from : Pointer(UInt32), at : Pointer(Int32), n : Int64) : Nil
    i = 0_i64
    asm("mov $0, #0
       whilelt p0.s, $0, $4
       1:
       ld1w {z0.s}, p0/z, [$3, $0, lsl #2]
       ld1w {z0.s}, p0/z, [$2, z0.s, uxtw #2]
       st1w {z0.s}, p0, [$1, $0, lsl #2]
       incw $0
       whilelt p0.s, $0, $4
       b.first 1b"
            : "=&r"(i)
            : "r"(to), "r"(from), "r"(at), "r"(n)
            : "z0", "p0", "cc", "memory" : "volatile")
  end

  # Two vectors a step while two fit.
  @[TargetFeature("+sve2")]
  def self.copy_sve_two(to : Pointer(UInt32), from : Pointer(UInt32), at : Pointer(Int32), n : Int64) : Nil
    i = 0_i64
    stop = 0_i64
    asm("mov $0, #0
       cntw $1, all, mul #2
       subs $1, $5, $1
       b.lt 2f
       ptrue p1.s
       1:
       add x9, $4, $0, lsl #2
       add x10, $2, $0, lsl #2
       ld1w {z0.s}, p1/z, [x9]
       ld1w {z1.s}, p1/z, [x9, #1, mul vl]
       ld1w {z0.s}, p1/z, [$3, z0.s, uxtw #2]
       ld1w {z1.s}, p1/z, [$3, z1.s, uxtw #2]
       st1w {z0.s}, p1, [x10]
       st1w {z1.s}, p1, [x10, #1, mul vl]
       incw $0, all, mul #2
       cmp $0, $1
       b.le 1b
       2:
       whilelt p0.s, $0, $5
       b.none 4f
       3:
       ld1w {z0.s}, p0/z, [$4, $0, lsl #2]
       ld1w {z0.s}, p0/z, [$3, z0.s, uxtw #2]
       st1w {z0.s}, p0, [$2, $0, lsl #2]
       incw $0
       whilelt p0.s, $0, $5
       b.first 3b
       4:"
            : "=&r"(i), "=&r"(stop)
            : "r"(to), "r"(from), "r"(at), "r"(n)
            : "x9", "x10", "z0", "z1", "p0", "p1", "cc", "memory" : "volatile")
  end
end
