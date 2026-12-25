# Spike (docs/TRIAGE.md P2-B2, remaining candidates): `Quantization.gemv_u8_i8_i32` on
# SME, measured against the library's NEON kernel (`Auto`, which runs I8MM's
# `usdot` on the M5 Pro).
#
# Not part of the library. It needs FEAT_SME2 and LLVM 16 or later to assemble
# SME2; on this Mac that is Homebrew's Crystal (LLVM 23):
#
#   SIMD_DISABLE_FEATURES=sme2 MACOSX_DEPLOYMENT_TARGET=26.0 /opt/homebrew/bin/crystal run --release tools/probes/SME/GEMV-uint8-int8-spike.cr
#
# The library now runs gemv on SME2 itself
# (`src/SIMD/backends/ARM/SME/quantization.cr`, timed by
# `tools/benchmark-GEMV-SME2.cr`), so `Auto` takes SME2 at most of these shapes:
# mask it, as above, to compare the spike's kernels with NEON's. The
# library's kernels sum ZA's slices four at a time and ran faster than `za64`
# and `za16x4` (docs/BENCHMARKS.md).
#
# gemv reads each byte of A once, so its speed is bounded by how fast A can be
# loaded. NEON's kernel already reads A as fast as `SIMD.count_byte` scans it;
# streaming-mode loads, issued by the SME unit, read several times faster (the
# `read` column). The question is which streaming kernel turns that into a
# faster gemv. Four kernels, each checked against the library's result first:
#
# - `read`: streaming `ld1b` over A, four vectors a step, no arithmetic.
# - `ssve`: streaming SVE `sdot` on four rows at a time, with each UInt8
#   biased by `^ 0x80` (the library's DotProd trick) and `128 * sum(x)` added
#   after. Needs m % 4 == 0 and k % 128 == 0.
# - `za64`: SME2 `usdot za.s[w, i, vgx4], {zn - zn+3}, zx`: four rows against
#   one 64-byte chunk of x per instruction, 64 rows a pass. Row 16t + s of a
#   pass accumulates in horizontal slice s of 32-bit tile t, so the sum of tile
#   t's 16 vertical slices is y[16t, 16], one store. Needs m % 64 == 0 and
#   k % 64 == 0.
# - `za16x4`: SME2 four-vector loads (256 contiguous bytes of one row) and
#   `usdot za.s[w, i, vgx4], {zn - zn+3}, {x0 - x3}`, 16 rows a pass; each row's
#   sums land in four slices of one tile and are folded after the vertical
#   sum. Needs m % 16 == 0 and k % 256 == 0.
#
# The SME2 kernels assume a 64-byte streaming vector length (the M5 Pro's).
# `smstart` and `smstop` zero every Z and P register, so each block clobbers
# all of them (see GEMM-float32-spike.cr).
require "../../../src/SIMD/quantization"

lib LibC
  fun sysctlbyname(name : UInt8*, oldp : Void*, oldlenp : LibC::SizeT*, newp : Void*, newlen : LibC::SizeT) : Int32
end

module Probe::GEMV
  def self.sysctl(name : String) : Int64
    value = 0_i64
    len = LibC::SizeT.new(8)
    LibC.sysctlbyname(name, pointerof(value).as(Void*), pointerof(len), Pointer(Void).null, 0) == 0 ? value : -1_i64
  end

  @[TargetFeature("+sme")]
  def self.svl : Int64
    bytes = 0_i64
    asm("rdsvl $0, #1" : "=r"(bytes))
    bytes
  end

  @[TargetFeature("+sme")]
  def self.read(p : Pointer(UInt8), len : Int64) : Nil
    asm("smstart sm
         ptrue p0.b
         mov x9, $0
         mov x10, $1
         1:
         ld1b {z0.b}, p0/z, [x9]
         ld1b {z1.b}, p0/z, [x9, #1, mul vl]
         ld1b {z2.b}, p0/z, [x9, #2, mul vl]
         ld1b {z3.b}, p0/z, [x9, #3, mul vl]
         addvl x9, x9, #4
         subs x10, x10, #1
         b.ne 1b
         smstop sm"
            :: "r"(p), "r"(len // (svl * 4))
            : "x9", "x10", "memory", "cc",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
              "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15", "ffr"
            : "volatile")
  end

  @[TargetFeature("+sme")]
  def self.ssve(y : Pointer(Int32), a : Pointer(UInt8), x : Pointer(Int8), m : Int64, k : Int64) : Nil
    asm("smstart sm
         ptrue p0.b
         ptrue p1.s
         mov x9, $1
         mov x10, $3           // groups left
         mov x15, $0           // y
         10:
         mov x11, x9           // a0
         add x12, x11, $4      // a1
         add x13, x12, $4      // a2
         add x14, x13, $4      // a3
         mov x16, $2           // x
         mov x17, $5           // chunk pairs left
         mov z16.s, #0
         mov z17.s, #0
         mov z18.s, #0
         mov z19.s, #0
         mov z20.s, #0
         mov z21.s, #0
         mov z22.s, #0
         mov z23.s, #0
         20:
         ld1b {z4.b}, p0/z, [x16]
         ld1b {z5.b}, p0/z, [x16, #1, mul vl]
         ld1b {z0.b}, p0/z, [x11]
         ld1b {z1.b}, p0/z, [x12]
         ld1b {z2.b}, p0/z, [x13]
         ld1b {z3.b}, p0/z, [x14]
         ld1b {z8.b}, p0/z, [x11, #1, mul vl]
         ld1b {z9.b}, p0/z, [x12, #1, mul vl]
         ld1b {z10.b}, p0/z, [x13, #1, mul vl]
         ld1b {z11.b}, p0/z, [x14, #1, mul vl]
         eor z0.b, z0.b, #0x80
         eor z1.b, z1.b, #0x80
         eor z2.b, z2.b, #0x80
         eor z3.b, z3.b, #0x80
         eor z8.b, z8.b, #0x80
         eor z9.b, z9.b, #0x80
         eor z10.b, z10.b, #0x80
         eor z11.b, z11.b, #0x80
         sdot z16.s, z0.b, z4.b
         sdot z17.s, z1.b, z4.b
         sdot z18.s, z2.b, z4.b
         sdot z19.s, z3.b, z4.b
         sdot z20.s, z8.b, z5.b
         sdot z21.s, z9.b, z5.b
         sdot z22.s, z10.b, z5.b
         sdot z23.s, z11.b, z5.b
         addvl x11, x11, #2
         addvl x12, x12, #2
         addvl x13, x13, #2
         addvl x14, x14, #2
         addvl x16, x16, #2
         subs x17, x17, #1
         b.ne 20b
         add z16.s, z16.s, z20.s
         add z17.s, z17.s, z21.s
         add z18.s, z18.s, z22.s
         add z19.s, z19.s, z23.s
         saddv d24, p1, z16.s
         saddv d25, p1, z17.s
         saddv d26, p1, z18.s
         saddv d27, p1, z19.s
         fmov x20, d24
         str w20, [x15]
         fmov x20, d25
         str w20, [x15, #4]
         fmov x20, d26
         str w20, [x15, #8]
         fmov x20, d27
         str w20, [x15, #12]
         add x15, x15, #16
         mov x9, x14           // a3 advanced k bytes: the next group's first row
         subs x10, x10, #1
         b.ne 10b
         smstop sm"
            :: "r"(y), "r"(a), "r"(x), "r"(m // 4), "r"(k), "r"(k // (svl * 2))
            : "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x20", "memory", "cc",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
              "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15", "ffr"
            : "volatile")
  end

  # The SME2 kernels' code is built by macros: 16 groups of four rows,
  # unrolled. Arguments go through memory (y, a, x, passes, k, steps): the
  # kernels use 27 general registers, one per group plus scalars. Group g
  # accumulates in ZA vectors g + 16i (i = 0..3), selected by w8 + g for
  # g < 8 and w9 + g - 8 above. Vector v is horizontal slice v / 4 of 32-bit
  # tile v % 4, so group g's vectors are slices g / 4 + 4i of tile g % 4.
  # After the k loop each tile's 16 vertical slices are summed (z28): lane s
  # is the sum of horizontal slice s.
  GROUP_REGS = %w(x11 x12 x13 x14 x16 x17 x19 x20 x23 x24 x27 x28 x0 x1 x2 x3)

  # 64 rows a pass, one 64-byte chunk of each row a step. Group g holds rows
  # 16(g % 4) + g / 4 + 4i, so slice s of tile t is row 16t + s and tile t's
  # sum is y[16t, 16].
  @[TargetFeature("+sme2")]
  def self.za64(y : Pointer(Int32), a : Pointer(UInt8), x : Pointer(Int8), m : Int64, k : Int64) : Nil
    args = StaticArray[y.address.to_i64, a.address.to_i64, x.address.to_i64, m // 64, k, k // 64]
    argp = args.to_unsafe
    {% begin %}
      {% code = "ldr x10, [$0, #24]\nldr x15, [$0]\nldr x25, [$0, #32]\nsmstart\nptrue p0.b\n" %}
      {% code += "lsl x5, x25, #2\nlsl x6, x25, #3\nadd x7, x5, x6\nmov w8, #0\n10:\nzero {za}\nldr x4, [$0, #8]\n" %}
      {% for r, g in GROUP_REGS %}{% code += "mov x9, ##{16 * (g % 4) + g // 4}\nmadd #{r.id}, x9, x25, x4\n" %}{% end %}
      {% code += "add x4, x4, x25, lsl #6\nstr x4, [$0, #8]\nmov w9, #8\nldr x21, [$0, #16]\nldr x22, [$0, #40]\n20:\nld1b {z7.b}, p0/z, [x21]\n" %}
      {% for r, g in GROUP_REGS %}
        {% b = [0, 8, 12, 16][g % 4] %}
        {% code += "ld1b {z#{b}.b}, p0/z, [#{r.id}]\nld1b {z#{b + 1}.b}, p0/z, [#{r.id}, x5]\n" %}
        {% code += "ld1b {z#{b + 2}.b}, p0/z, [#{r.id}, x6]\nld1b {z#{b + 3}.b}, p0/z, [#{r.id}, x7]\n" %}
        {% code += "usdot za.s[#{g < 8 ? "w8".id : "w9".id}, #{g % 8}, vgx4], {z#{b}.b - z#{b + 3}.b}, z7.b\nincb #{r.id}\n" %}
      {% end %}
      {% code += "incb x21\nsubs x22, x22, #1\nb.ne 20b\n" %}
      {% for t in 0..3 %}
        {% code += "mov z28.s, #0\nmov w12, #0\n" %}
        {% for step in 0..3 %}
          {% for o in 0..3 %}{% code += "mova z#{o}.s, p0/m, za#{t}v.s[w12, #{o}]\nadd z28.s, z28.s, z#{o}.s\n" %}{% end %}
          {% code += "add w12, w12, #4\n" %}
        {% end %}
        {% code += "st1w {z28.s}, p0, [x15, ##{t}, mul vl]\n" %}
      {% end %}
      {% code += "add x15, x15, #256\nsubs x10, x10, #1\nb.ne 10b\nsmstop" %}
      asm({{code}}
          :: "r"(argp)
          : {{GROUP_REGS.map(&.stringify).join(", ").id}}, "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x12", "x15", "x21", "x22", "x25", "memory", "cc",
            {{(0..31).map { |i| "\"v#{i}\"" }.join(", ").id}},
            {{(0..15).map { |i| "\"p#{i}\"" }.join(", ").id}}, "ffr"
          : "volatile")
    {% end %}
  end

  # 16 rows a pass, 256 contiguous bytes of each row a step (one four-vector
  # load) against 256 bytes of x. Group g holds one row, 4(g % 4) + g / 4,
  # whose four partial vectors land in slices g / 4 + 4i of tile g % 4; lanes
  # q, q + 4, q + 8 and q + 12 of tile t's sum add up to row 4t + q, folded
  # with two rotations and stored as four outputs.
  @[TargetFeature("+sme2")]
  def self.za16x4(y : Pointer(Int32), a : Pointer(UInt8), x : Pointer(Int8), m : Int64, k : Int64) : Nil
    args = StaticArray[y.address.to_i64, a.address.to_i64, x.address.to_i64, m // 16, k, k // 256]
    argp = args.to_unsafe
    {% begin %}
      {% code = "ldr x10, [$0, #24]\nldr x15, [$0]\nldr x25, [$0, #32]\nsmstart\nptrue p0.b\nptrue pn8.b\nptrue p1.s, vl4\nmov w8, #0\n" %}
      {% code += "10:\nzero {za}\nldr x4, [$0, #8]\n" %}
      {% for r, g in GROUP_REGS %}{% code += "mov x9, ##{4 * (g % 4) + g // 4}\nmadd #{r.id}, x9, x25, x4\n" %}{% end %}
      {% code += "add x4, x4, x25, lsl #4\nstr x4, [$0, #8]\nmov w9, #8\nldr x21, [$0, #16]\nldr x22, [$0, #40]\n20:\nld1b {z4.b - z7.b}, pn8/z, [x21]\n" %}
      {% for r, g in GROUP_REGS %}
        {% b = [0, 8, 12, 16, 20, 24][g % 6] %}
        {% code += "ld1b {z#{b}.b - z#{b + 3}.b}, pn8/z, [#{r.id}]\n" %}
        {% code += "usdot za.s[#{g < 8 ? "w8".id : "w9".id}, #{g % 8}, vgx4], {z#{b}.b - z#{b + 3}.b}, {z4.b - z7.b}\naddvl #{r.id}, #{r.id}, #4\n" %}
      {% end %}
      {% code += "addvl x21, x21, #4\nsubs x22, x22, #1\nb.ne 20b\n" %}
      {% for t in 0..3 %}
        {% code += "mov z28.s, #0\nmov w12, #0\n" %}
        {% for step in 0..3 %}
          {% for o in 0..3 %}{% code += "mova z#{o}.s, p0/m, za#{t}v.s[w12, #{o}]\nadd z28.s, z28.s, z#{o}.s\n" %}{% end %}
          {% code += "add w12, w12, #4\n" %}
        {% end %}
        {% code += "mov z29.d, z28.d\next z29.b, z29.b, z29.b, #32\nadd z28.s, z28.s, z29.s\n" %}
        {% code += "mov z29.d, z28.d\next z29.b, z29.b, z29.b, #16\nadd z28.s, z28.s, z29.s\n" %}
        {% code += "st1w {z28.s}, p1, [x15]\nadd x15, x15, #16\n" %}
      {% end %}
      {% code += "subs x10, x10, #1\nb.ne 10b\nsmstop" %}
      asm({{code}}
          :: "r"(argp)
          : {{GROUP_REGS.map(&.stringify).join(", ").id}}, "x4", "x8", "x9", "x10", "x12", "x15", "x21", "x22", "x25", "memory", "cc",
            {{(0..31).map { |i| "\"v#{i}\"" }.join(", ").id}},
            {{(0..15).map { |i| "\"p#{i}\"" }.join(", ").id}}, "ffr"
          : "volatile")
    {% end %}
  end

  def self.ssve_gemv(y : Slice(Int32), a : Bytes, x : Slice(Int8), m : Int32, k : Int32) : Nil
    ssve(y.to_unsafe, a.to_unsafe, x.to_unsafe, m.to_i64, k.to_i64)
    bias = 0
    x.each { |v| bias &+= v.to_i32 }
    bias = bias &* 128
    m.times { |r| y[r] = y[r] &+ bias }
  end

  # Best of five, each `iters` calls, in ns per call.
  def self.time(iters : Int32, & : ->) : Float64
    best = Float64::MAX
    5.times do
      start = Time.instant
      iters.times { yield }
      best = Math.min(best, (Time.instant - start).total_nanoseconds / iters)
    end
    best
  end
end

abort "needs FEAT_SME2 (hw.optional.arm.FEAT_SME2)" unless Probe::GEMV.sysctl("hw.optional.arm.FEAT_SME2") == 1
abort "the SME2 kernels assume a 64-byte streaming vector length (this CPU: #{Probe::GEMV.svl})" unless Probe::GEMV.svl == 64

SINK = [0_i64]
puts "| m | k | A, KiB | NEON GB/s | read GB/s | ssve | za64 | za16x4 |"
puts "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
[{16, 1024}, {64, 1024}, {256, 256}, {1024, 256}, {256, 1024}, {1024, 1024}, {4096, 1024}, {16384, 1024},
 {65536, 1024}, {16384, 512}, {1024, 2048}, {256, 4096}, {4096, 4096}].each do |(m, k)|
  bytes = m * k
  a = Bytes.new(bytes) { |i| (i &* 7 &+ i // 977).to_u8! }
  a[0] = a[bytes - 1] = 255_u8
  x = Slice(Int8).new(k) { |i| (i &* 3 &- 50).to_i8! }
  x[0] = x[k - 1] = -128_i8
  want = Slice(Int32).new(m)
  got = Slice(Int32).new(m)
  SIMD::Quantization.gemv_u8_i8_i32(want, a, x, m, k)
  iters = Math.max(3, 200_000_000 // bytes)
  neon = Probe::GEMV.time(iters) { SIMD::Quantization.gemv_u8_i8_i32(want, a, x, m, k); SINK[0] &+= want[0] }
  read = Probe::GEMV.time(iters) { Probe::GEMV.read(a.to_unsafe, bytes.to_i64) }
  cells = [] of String
  {% for kernel in [:ssve, :za64, :za16x4] %}
    {% fits = kernel == :ssve ? "m % 4 == 0 && k % 128 == 0" : (kernel == :za64 ? "m % 64 == 0 && k % 64 == 0" : "m % 16 == 0 && k % 256 == 0") %}
    if {{fits.id}}
      got.fill(0)
      {% if kernel == :ssve %}
        Probe::GEMV.ssve_gemv(got, a, x, m, k)
      {% else %}
        Probe::GEMV.{{kernel.id}}(got.to_unsafe, a.to_unsafe, x.to_unsafe, m.to_i64, k.to_i64)
      {% end %}
      raise "{{kernel.id}} differs from the library at m=#{m} k=#{k}" unless got == want
      t = Probe::GEMV.time(iters) do
        {% if kernel == :ssve %}
          Probe::GEMV.ssve_gemv(got, a, x, m, k)
        {% else %}
          Probe::GEMV.{{kernel.id}}(got.to_unsafe, a.to_unsafe, x.to_unsafe, m.to_i64, k.to_i64)
        {% end %}
        SINK[0] &+= got[0]
      end
      cells << "%.2f" % (neon / t)
    else
      cells << "-"
    end
  {% end %}
  puts "| #{m} | #{k} | #{bytes // 1024} | #{"%.0f" % (bytes / neon)} | #{"%.0f" % (bytes / read)} | #{cells.join(" | ")} |"
end
puts "(kernel columns: NEON time / kernel time; above 1 is faster than NEON)"
STDERR.puts SINK[0] & 1
