# UTF-8 validation with NEON: the algorithm with three lookup tables by John Keiser and Daniel Lemire.
#
# A byte is judged by itself and the 3 bytes before it, so any order of overlapping vectors gives the same answer.
# Nothing outside the input is read, and nothing is copied to the stack.
module SIMD::ARM::NEON::UTF8
  private TABLES = StaticArray[
    # Offset 0: BYTE_1_HIGH
    0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8,
    0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x21_u8, 0x01_u8, 0x15_u8, 0x49_u8,
    # Offset 16: BYTE_1_LOW
    0xe7_u8, 0xa3_u8, 0x83_u8, 0x83_u8, 0x8b_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8,
    0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xdb_u8, 0xcb_u8, 0xcb_u8,
    # Offset 32: BYTE_2_HIGH
    0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8,
    0xe6_u8, 0xae_u8, 0xba_u8, 0xba_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8,
    # Offset 48: a byte above its limit starts a character that the vector cuts off. Three times, for the first
    # three vectors of a block, and then no limits, for the last one.
    0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8,
    0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xef_u8, 0xdf_u8, 0xbf_u8,
    0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8,
    0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xef_u8, 0xdf_u8, 0xbf_u8,
    0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8,
    0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xef_u8, 0xdf_u8, 0xbf_u8,
    0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8,
    0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8,
    # Offset 112: `tbl` indexes that move the end of a vector to its start. From 16 up they give 0.
    0_u8, 1_u8, 2_u8, 3_u8, 4_u8, 5_u8, 6_u8, 7_u8, 8_u8, 9_u8, 10_u8, 11_u8, 12_u8, 13_u8, 14_u8, 15_u8,
    16_u8, 17_u8, 18_u8, 19_u8, 20_u8, 21_u8, 22_u8, 23_u8, 24_u8, 25_u8, 26_u8, 27_u8, 28_u8, 29_u8, 30_u8, 31_u8,
  ]

  private SETUP = "
    ldp q16, q17, [LUT]
    ldp q18, q23, [LUT, #32]
    movi v19.16b, #0x0f
    movi v20.16b, #0x60
    movi v21.16b, #0x70
    movi v22.16b, #0x80
    movi v27.16b, #0"

  # Checks the vector IN. The bytes 1, 2 and 3 places before it are in v24, v25 and v26.
  private CHECK = "
    ushr v4.16b, v24.16b, #4
    and v24.16b, v24.16b, v19.16b
    tbl v4.16b, {v16.16b}, v4.16b
    tbl v24.16b, {v17.16b}, v24.16b
    ushr v5.16b, IN.16b, #4
    and v4.16b, v4.16b, v24.16b
    tbl v5.16b, {v18.16b}, v5.16b
    uqsub v25.16b, v25.16b, v20.16b
    uqsub v26.16b, v26.16b, v21.16b
    and v4.16b, v4.16b, v5.16b
    orr v25.16b, v25.16b, v26.16b
    and v25.16b, v25.16b, v22.16b
    eor v4.16b, v4.16b, v25.16b
    orr v27.16b, v27.16b, v4.16b"

  # The bytes before v0, from the vector before it in v1.
  private BEFORE = "
    ext v24.16b, v1.16b, v0.16b, #15
    ext v25.16b, v1.16b, v0.16b, #14
    ext v26.16b, v1.16b, v0.16b, #13"

  def self.valid_neon(ptr : Pointer(UInt8), len : Int32) : Bool
    n = len.to_u64!
    high = 0x8080808080808080_u64
    if len < 16
      # The input, followed by zeros, in two registers.
      upper = 0_u64
      if len >= 8
        lower = word(ptr, UInt64)
        upper = word(ptr + n - 8, UInt64).unsafe_shr((16_u64 &- n) &* 8)
      elsif len >= 4
        lower = word(ptr, UInt32).to_u64! | word(ptr + n - 4, UInt32).to_u64!.unsafe_shl((n &- 4) &* 8)
      elsif len > 0
        middle = n.unsafe_shr(1)
        lower = ptr[0].to_u64! | ptr[middle].to_u64!.unsafe_shl(middle &* 8) | ptr[n &- 1].to_u64!.unsafe_shl((n &- 1) &* 8)
      else
        return true
      end
      return (lower | upper) & high == 0 || valid_under_16(lower, upper)
    end
    if len <= 128
      # Four loads cover 16 to 64 bytes, and four pairs of them 65 to 128.
      bits = 0_u64
      last = ptr + n - 16
      if len <= 64
        step = n > 32 ? 16_u64 : 0_u64
        asm("ldr q0, [$1]
             ldr q1, [$1, $2]
             ldr q2, [$3]
             ldr q3, [$4]
             orr v0.16b, v0.16b, v1.16b
             orr v2.16b, v2.16b, v3.16b
             orr v0.16b, v0.16b, v2.16b
             umaxp v0.16b, v0.16b, v0.16b
             fmov $0, d0"
                : "=r"(bits) : "r"(ptr), "r"(step), "r"(last), "r"(last - step) : "v0", "v1", "v2", "v3", "memory" : "volatile")
      else
        asm("ldp q0, q1, [$1]
             ldp q2, q3, [$1, #32]
             ldp q4, q5, [$2, #-48]
             ldp q6, q7, [$2, #-16]
             orr v0.16b, v0.16b, v1.16b
             orr v2.16b, v2.16b, v3.16b
             orr v4.16b, v4.16b, v5.16b
             orr v6.16b, v6.16b, v7.16b
             orr v0.16b, v0.16b, v2.16b
             orr v4.16b, v4.16b, v6.16b
             orr v0.16b, v0.16b, v4.16b
             umaxp v0.16b, v0.16b, v0.16b
             fmov $0, d0"
                : "=r"(bits) : "r"(ptr), "r"(last) : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory" : "volatile")
      end
      return true if bits & high == 0
      return valid_short(ptr, n) if len < 80
    end
    n < 131 ? valid_blocks(ptr, n) : valid_long(ptr, n)
  end

  # Reads a word at any address.
  private macro word(address, type)
    begin
      %value = uninitialized {{type}}
      pointerof(%value).as(UInt8*).copy_from({{address}}, sizeof({{type}}))
      %value
    end
  end

  @[NoInline]
  def self.valid_under_16(lower : UInt64, upper : UInt64) : Bool
    error = 0_u64
    {% begin %}
      asm({{(SETUP.gsub(/LUT/, "$3") + "
           fmov d0, $1
           mov v0.d[1], $2
           movi v1.16b, #0" + BEFORE + CHECK.gsub(/IN/, "v0") + "
           umaxp v27.16b, v27.16b, v27.16b
           fmov $0, d27").split("\n").map(&.strip).join("\n")}}
              : "=r"(error) : "r"(lower), "r"(upper), "r"(TABLES.to_unsafe)
              : "v0", "v1", "v4", "v5", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "memory" : "volatile")
    {% end %}
    error == 0
  end

  # 16 bytes at a time. `n` is at least 16.
  @[NoInline]
  def self.valid_short(ptr : Pointer(UInt8), n : UInt64) : Bool
    error = 0_u64
    rest = n & 15
    {% begin %}
      asm({{(SETUP.gsub(/LUT/, "$7") + "
           movi v1.16b, #0
           1:
           ldr q0, [$1], #16" + BEFORE + CHECK.gsub(/IN/, "v0") + "
           mov v1.16b, v0.16b
           subs $2, $2, #1
           b.ne 1b
           cbz $3, 2f
           ldr q0, [$5]
           ldr q2, [$6]
           tbl v0.16b, {v0.16b}, v2.16b" + BEFORE + CHECK.gsub(/IN/, "v0") + "
           mov v1.16b, v0.16b
           2:
           uqsub v1.16b, v1.16b, v23.16b
           orr v27.16b, v27.16b, v1.16b
           umaxp v27.16b, v27.16b, v27.16b
           fmov $0, d27").split("\n").map(&.strip).join("\n")}}
              : "=&r"(error), "=&r"(ptr), "=&r"(n)
              : "r"(rest), "1"(ptr), "r"(ptr + n - 16), "r"(TABLES.to_unsafe + 128 - rest), "r"(TABLES.to_unsafe), "2"(n >> 4)
              : "v0", "v1", "v2", "v4", "v5", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
    {% end %}
    error == 0
  end

  # 64 bytes at a time, without a test for ASCII: for 80 to 130 bytes, checking all of them costs less than a mispredicted
  # branch. `n` is at least 67: the last 64 bytes then have 3 before them.
  @[NoInline]
  def self.valid_blocks(ptr : Pointer(UInt8), n : UInt64) : Bool
    bits = 0_u64
    left = 0_u64
    {% begin %}
      {% at = "
           ldur q24, [$1, #OFF-1]
           ldur q25, [$1, #OFF-2]
           ldur q26, [$1, #OFF-3]
           ldur q0, [$1, #OFF]" + CHECK.gsub(/IN/, "v0") %}
      asm({{(SETUP.gsub(/LUT/, "$4") + "
           movi v4.16b, #0
           ldr q0, [$1]
           ext v24.16b, v4.16b, v0.16b, #15
           ext v25.16b, v4.16b, v0.16b, #14
           ext v26.16b, v4.16b, v0.16b, #13" + CHECK.gsub(/IN/, "v0") + "
           b 3f
           1:
           cmp $2, #64
           b.hs 2f
           sub $1, $3, #64
           mov $2, #64
           2:" + at.gsub(/OFF/, "0") + "
           3:" + at.gsub(/OFF/, "16") + at.gsub(/OFF/, "32") + at.gsub(/OFF/, "48") + "
           add $1, $1, #64
           subs $2, $2, #64
           b.ne 1b
           ldur q4, [$3, #-16]
           uqsub v4.16b, v4.16b, v23.16b
           orr v27.16b, v27.16b, v4.16b
           umaxp v27.16b, v27.16b, v27.16b
           fmov $0, d27").split("\n").map(&.strip).join("\n")}}
              : "=&r"(bits), "=&r"(ptr), "=&r"(left)
              : "r"(ptr + n), "r"(TABLES.to_unsafe), "1"(ptr), "2"(n)
              : "v0", "v4", "v5", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
    {% end %}
    bits == 0
  end

  # `n` is at least 131: the last 128 bytes then have 3 before them. Three loops, for three kinds of text:
  #
  # - Only ASCII: it looks at 128 bytes at a time.
  # - An accent here and there: it looks at 64 bytes and checks 16 of them, the first vector that is not ASCII. A branch on
  #   whether there is one would often be mispredicted. About every 512 bytes it returns to the first loop if all of them
  #   were ASCII.
  # - Three or more vectors that are not ASCII in 128 bytes, or two in 64: it checks 256, 128 or 64 bytes.
  #
  # The last two go back 1 byte after a check. When the checked bytes end inside a character, that byte is not ASCII, and
  # the next check includes it.
  @[NoInline]
  def self.valid_long(ptr : Pointer(UInt8), n : UInt64) : Bool
    bits = 0_u64
    left = 0_u64
    count = 0_u64
    seen = 0_u64
    {% begin %}
      {% at = "
           ldur q24, [$1, #OFF-1]
           ldur q25, [$1, #OFF-2]
           ldur q26, [$1, #OFF-3]
           ldur q0, [$1, #OFF]" + CHECK.gsub(/IN/, "v0") %}
      {% first = "
           movi v4.16b, #0
           ldr q0, [$1]
           ext v24.16b, v4.16b, v0.16b, #15
           ext v25.16b, v4.16b, v0.16b, #14
           ext v26.16b, v4.16b, v0.16b, #13" + CHECK.gsub(/IN/, "v0") %}
      {% look = "
           ldp q0, q1, [$1]
           ldp q2, q3, [$1, #32]
           ldp q4, q5, [$1, #64]
           ldp q6, q7, [$1, #96]
           umaxp v0.16b, v0.16b, v1.16b
           umaxp v2.16b, v2.16b, v3.16b
           umaxp v4.16b, v4.16b, v5.16b
           umaxp v6.16b, v6.16b, v7.16b
           umaxp v0.16b, v0.16b, v2.16b
           umaxp v4.16b, v4.16b, v6.16b
           umaxp v0.16b, v0.16b, v4.16b
           umaxp v0.16b, v0.16b, v0.16b
           fmov $0, d0
           ands $0, $0, #0x8080808080808080" %}
      asm({{(SETUP.gsub(/LUT/, "$6") + "
           1:" + look + "
           b.ne 4f
           add $1, $1, #128
           sub $2, $2, #128
           2:
           cmp $2, #128
           b.hs 1b
           3:
           cbz $2, 9f
           sub $1, $5, #128" + look + "
           mov $3, #128
           sub $3, $3, $2
           lsr $3, $3, #4
           lsl $3, $3, #3
           lsr $0, $0, $3
           cbz $0, 9f
           cmp $2, #64
           mov $3, #1
           cinc $3, $3, hi
           sub $1, $5, $3, lsl #6
           b 8f
           4:
           sub $3, $0, #1
           and $3, $3, $0
           sub $4, $3, #1
           tst $4, $3
           b.ne 6f
           mov $4, $0
           cmp $1, $7
           b.ne 53f" + first + at.gsub(/OFF/, "16") + at.gsub(/OFF/, "32") + at.gsub(/OFF/, "48") + "
           add $1, $1, #63
           sub $2, $2, #63
           b 53f
           51:
           cmp $2, #64
           b.hs 53f
           52:
           sub $1, $5, #64
           mov $2, #64
           53:
           ldp q0, q1, [$1]
           ldp q2, q3, [$1, #32]
           umaxp v0.16b, v0.16b, v1.16b
           umaxp v2.16b, v2.16b, v3.16b
           umaxp v0.16b, v0.16b, v2.16b
           umaxp v0.16b, v0.16b, v0.16b
           fmov $0, d0
           and $0, $0, #0x8080808080808080
           rbit $3, $0
           clz $3, $3
           and $3, $3, #0x30
           orr $4, $4, $0
           lsr $0, $0, $3
           lsr $0, $0, #16
           cbnz $0, 7f
           add $0, $1, $3
           add $3, $6, $3
           ldur q24, [$0, #-1]
           ldur q25, [$0, #-2]
           ldur q26, [$0, #-3]
           ldr q0, [$0]
           ldr q1, [$3, #48]" + CHECK.gsub(/IN/, "v0") + "
           uqsub v0.16b, v0.16b, v1.16b
           orr v27.16b, v27.16b, v0.16b
           subs $2, $2, #64
           b.eq 9f
           add $1, $1, #63
           add $2, $2, #1
           tst $1, #0x1c0
           b.eq 54f
           cmp $2, #64
           b.hs 53b
           b 52b
           54:
           umaxp v4.16b, v27.16b, v27.16b
           fmov $0, d4
           cbnz $0, 10f
           cbz $4, 2b
           mov $4, #0
           b 51b
           6:
           cmp $2, #256
           mov $3, #2
           b.lo 61f
           mov $3, #4
           61:
           cmp $1, $7
           b.ne 8f" + first + "
           b 81f
           7:
           mov $3, #1
           8:" + at.gsub(/OFF/, "0") + "
           81:" + at.gsub(/OFF/, "16") + at.gsub(/OFF/, "32") + at.gsub(/OFF/, "48") + "
           add $1, $1, #64
           subs $3, $3, #1
           b.ne 8b
           subs $2, $5, $1
           b.eq 9f
           umaxp v4.16b, v27.16b, v27.16b
           fmov $0, d4
           cbnz $0, 10f
           sub $1, $1, #1
           add $2, $2, #1
           b 2b
           9:
           ldur q4, [$5, #-16]
           uqsub v4.16b, v4.16b, v23.16b
           orr v27.16b, v27.16b, v4.16b
           10:
           umaxp v27.16b, v27.16b, v27.16b
           fmov $0, d27").split("\n").map(&.strip).join("\n")}}
              : "=&r"(bits), "=&r"(ptr), "=&r"(left), "=&r"(count), "=&r"(seen)
              : "r"(ptr + n), "r"(TABLES.to_unsafe), "r"(ptr), "1"(ptr), "2"(n)
              : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
    {% end %}
    bits == 0
  end
end
