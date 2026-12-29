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
    # Offset 48: a byte above its limit starts a character that the vector cuts off
    0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8,
    0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xef_u8, 0xdf_u8, 0xbf_u8,
    # Offset 64: `tbl` indexes that move the end of a vector to its start. From 16 up they give 0.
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

  def self.valid2(ptr : Pointer(UInt8), len : Int32) : Bool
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
    if len < 128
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
    n < 131 ? valid_long(ptr, n) : valid_sparse(ptr, n)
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
              : "r"(rest), "1"(ptr), "r"(ptr + n - 16), "r"(TABLES.to_unsafe + 80 - rest), "r"(TABLES.to_unsafe), "2"(n >> 4)
              : "v0", "v1", "v2", "v4", "v5", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
    {% end %}
    error == 0
  end

  # `n` is at least 80: the last 64 bytes then have 16 before them.
  @[NoInline]
  def self.valid_long(ptr : Pointer(UInt8), n : UInt64) : Bool
    error = 0_u64
    left = 0_u64
    {% begin %}
      asm({{(SETUP.gsub(/LUT/, "$4") + "
           1:
           sub $2, $3, $1
           cmp $2, #128
           b.lo 3f
           2:
           ldp q0, q1, [$1]
           ldp q2, q3, [$1, #32]
           ldp q4, q5, [$1, #64]
           ldp q6, q7, [$1, #96]
           orr v0.16b, v0.16b, v1.16b
           orr v2.16b, v2.16b, v3.16b
           orr v4.16b, v4.16b, v5.16b
           orr v6.16b, v6.16b, v7.16b
           orr v0.16b, v0.16b, v2.16b
           orr v4.16b, v4.16b, v6.16b
           orr v0.16b, v0.16b, v4.16b
           umaxp v0.16b, v0.16b, v0.16b
           fmov $0, d0
           tst $0, #0x8080808080808080
           b.ne 4f
           add $1, $1, #128
           sub $2, $2, #128
           cmp $2, #128
           b.hs 2b
           3:
           cmp $2, #64
           b.hs 4f
           cbz $2, 8f
           sub $1, $3, #64
           mov $2, #64
           4:
           ldp q0, q1, [$1]
           ldp q2, q3, [$1, #32]
           orr v4.16b, v0.16b, v1.16b
           orr v5.16b, v2.16b, v3.16b
           orr v4.16b, v4.16b, v5.16b
           umaxp v4.16b, v4.16b, v4.16b
           fmov $0, d4
           tst $0, #0x8080808080808080
           b.eq 7f
           cmp $1, $5
           b.eq 6f
           ldur q24, [$1, #-1]
           ldur q25, [$1, #-2]
           ldur q26, [$1, #-3]
           5:" + CHECK.gsub(/IN/, "v0") + "
           ldur q24, [$1, #15]
           ldur q25, [$1, #14]
           ldur q26, [$1, #13]" + CHECK.gsub(/IN/, "v1") + "
           ldur q24, [$1, #31]
           ldur q25, [$1, #30]
           ldur q26, [$1, #29]" + CHECK.gsub(/IN/, "v2") + "
           ldur q24, [$1, #47]
           ldur q25, [$1, #46]
           ldur q26, [$1, #45]" + CHECK.gsub(/IN/, "v3") + "
           add $1, $1, #64
           subs $2, $2, #64
           b.eq 8f
           cmp $2, #64
           b.lo 3b
           tst $2, #0x3c0
           b.ne 4b
           umaxp v4.16b, v27.16b, v27.16b
           fmov $0, d4
           cbz $0, 4b
           b 9f
           6:
           movi v4.16b, #0
           ext v24.16b, v4.16b, v0.16b, #15
           ext v25.16b, v4.16b, v0.16b, #14
           ext v26.16b, v4.16b, v0.16b, #13
           b 5b
           7:
           cmp $1, $5
           b.eq 72f
           ldur q4, [$1, #-16]
           uqsub v4.16b, v4.16b, v23.16b
           orr v27.16b, v27.16b, v4.16b
           72:
           add $1, $1, #64
           subs $2, $2, #64
           b.ne 1b
           8:
           ldur q4, [$3, #-16]
           uqsub v4.16b, v4.16b, v23.16b
           orr v27.16b, v27.16b, v4.16b
           9:
           umaxp v27.16b, v27.16b, v27.16b
           fmov $0, d27").split("\n").map(&.strip).join("\n")}}
              : "=&r"(error), "=&r"(ptr), "=&r"(left)
              : "r"(ptr + n), "r"(TABLES.to_unsafe), "r"(ptr), "1"(ptr)
              : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
    {% end %}
    error == 0
  end

  # Looks at 128 bytes at a time. In text with an accent here and there it goes to the first vector that is not ASCII, or
  # 128 bytes on when all are, and checks 64 bytes there in both cases: a branch would often be mispredicted. It returns to
  # the plain loop when 256 bytes were ASCII. Where 3 or more of the 8 vectors are not ASCII, it checks 128 or 256 bytes.
  # `n` is at least 131: the last 128 bytes then have 3 before them.
  #
  # After a check it goes back 3 bytes. A character that the checked bytes cut off is in those 3, so they are not ASCII
  # and the next check starts there.
  @[NoInline]
  def self.valid_sparse(ptr : Pointer(UInt8), n : UInt64) : Bool
    bits = 0_u64
    left = 0_u64
    more = 0_u64
    before = 0_u64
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
           2:
           add $1, $1, #128
           sub $2, $2, #128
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
           b 7f
           4:
           sub $3, $0, #1
           and $3, $3, $0
           sub $4, $3, #1
           tst $4, $3
           b.ne 6f
           mov $4, $0
           rbit $0, $0
           clz $0, $0
           lsr $0, $0, #3
           add $1, $1, $0, lsl #4
           sub $3, $5, #64
           cmp $1, $3
           csel $1, $1, $3, lo
           cmp $1, $7
           b.eq 5f" + at.gsub(/OFF/, "0") + "
           41:" + at.gsub(/OFF/, "16") + at.gsub(/OFF/, "32") + at.gsub(/OFF/, "48") + "
           add $1, $1, #64
           subs $2, $5, $1
           b.eq 9f
           sub $1, $1, #3
           add $2, $2, #3
           cmp $2, #128
           b.lo 3b" + look + "
           orr $3, $0, $4
           cbnz $3, 4b
           b 2b
           5:" + first + "
           b 41b
           6:
           cmp $2, #256
           mov $3, #2
           b.lo 61f
           mov $3, #4
           61:
           cmp $1, $7
           b.ne 7f" + first + "
           b 71f
           7:" + at.gsub(/OFF/, "0") + "
           71:" + at.gsub(/OFF/, "16") + at.gsub(/OFF/, "32") + at.gsub(/OFF/, "48") + "
           add $1, $1, #64
           subs $3, $3, #1
           b.ne 7b
           subs $2, $5, $1
           b.eq 9f
           umaxp v4.16b, v27.16b, v27.16b
           fmov $0, d4
           cbnz $0, 10f
           sub $1, $1, #3
           add $2, $2, #3
           cmp $2, #128
           b.hs 1b
           b 3b
           9:
           ldur q4, [$5, #-16]
           uqsub v4.16b, v4.16b, v23.16b
           orr v27.16b, v27.16b, v4.16b
           10:
           umaxp v27.16b, v27.16b, v27.16b
           fmov $0, d27").split("\n").map(&.strip).join("\n")}}
              : "=&r"(bits), "=&r"(ptr), "=&r"(left), "=&r"(more), "=&r"(before)
              : "r"(ptr + n), "r"(TABLES.to_unsafe), "r"(ptr), "1"(ptr), "2"(n)
              : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
    {% end %}
    bits == 0
  end
end
