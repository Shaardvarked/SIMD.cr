# Carry-less multiply (`SIMD.clmul64`), inclusive prefix XOR (`SIMD.prefix_xor`),
# CRC-32C (`SIMD.crc32c`), the GF(2^8) affine transform (`SIMD.gf2p8affine`) and
# per-byte bit reversal (`SIMD.bit_reverse_bytes`).
#
# - Every public function calls `CPU.validate!(backend)` on entry, the scalar
#   `clmul64` and `prefix_xor` included; an explicit `backend:` runs no kernel above
#   that tier.
# - Slice transforms check writability, equal lengths and overlap before
#   writing or returning early. Empty inputs skip dispatch and tracing,
#   including `crc32c`, which returns `init`.
# - CRC-32C and bit reversal use fixed lookup tables where needed. The
#   table-based affine kernels build two local 16-byte `StaticArray` tables
#   from `matrix` and `imm` on each call.
require "./core"

{% if flag?(:x86_64) %}
  require "./backends/x86/CLMUL"
  require "./backends/x86/SSE2/CLMUL"
  require "./backends/x86/AVX2/CLMUL"
  require "./backends/x86/AVX-512/CLMUL"
{% elsif flag?(:aarch64) %}
  require "./backends/ARM/NEON/CLMUL"
{% end %}

module SIMD::Scalar
  # Compile-time 256-entry Castagnoli CRC-32C table (reflected polynomial 0x82F63B78).
  private LUT_CRC32C = StaticArray[
    0x00000000_u32, 0xf26b8303_u32, 0xe13b70f7_u32, 0x1350f3f4_u32, 0xc79a971f_u32, 0x35f1141c_u32, 0x26a1e7e8_u32, 0xd4ca64eb_u32,
    0x8ad958cf_u32, 0x78b2dbcc_u32, 0x6be22838_u32, 0x9989ab3b_u32, 0x4d43cfd0_u32, 0xbf284cd3_u32, 0xac78bf27_u32, 0x5e133c24_u32,
    0x105ec76f_u32, 0xe235446c_u32, 0xf165b798_u32, 0x030e349b_u32, 0xd7c45070_u32, 0x25afd373_u32, 0x36ff2087_u32, 0xc494a384_u32,
    0x9a879fa0_u32, 0x68ec1ca3_u32, 0x7bbcef57_u32, 0x89d76c54_u32, 0x5d1d08bf_u32, 0xaf768bbc_u32, 0xbc267848_u32, 0x4e4dfb4b_u32,
    0x20bd8ede_u32, 0xd2d60ddd_u32, 0xc186fe29_u32, 0x33ed7d2a_u32, 0xe72719c1_u32, 0x154c9ac2_u32, 0x061c6936_u32, 0xf477ea35_u32,
    0xaa64d611_u32, 0x580f5512_u32, 0x4b5fa6e6_u32, 0xb93425e5_u32, 0x6dfe410e_u32, 0x9f95c20d_u32, 0x8cc531f9_u32, 0x7eaeb2fa_u32,
    0x30e349b1_u32, 0xc288cab2_u32, 0xd1d83946_u32, 0x23b3ba45_u32, 0xf779deae_u32, 0x05125dad_u32, 0x1642ae59_u32, 0xe4292d5a_u32,
    0xba3a117e_u32, 0x4851927d_u32, 0x5b016189_u32, 0xa96ae28a_u32, 0x7da08661_u32, 0x8fcb0562_u32, 0x9c9bf696_u32, 0x6ef07595_u32,
    0x417b1dbc_u32, 0xb3109ebf_u32, 0xa0406d4b_u32, 0x522bee48_u32, 0x86e18aa3_u32, 0x748a09a0_u32, 0x67dafa54_u32, 0x95b17957_u32,
    0xcba24573_u32, 0x39c9c670_u32, 0x2a993584_u32, 0xd8f2b687_u32, 0x0c38d26c_u32, 0xfe53516f_u32, 0xed03a29b_u32, 0x1f682198_u32,
    0x5125dad3_u32, 0xa34e59d0_u32, 0xb01eaa24_u32, 0x42752927_u32, 0x96bf4dcc_u32, 0x64d4cecf_u32, 0x77843d3b_u32, 0x85efbe38_u32,
    0xdbfc821c_u32, 0x2997011f_u32, 0x3ac7f2eb_u32, 0xc8ac71e8_u32, 0x1c661503_u32, 0xee0d9600_u32, 0xfd5d65f4_u32, 0x0f36e6f7_u32,
    0x61c69362_u32, 0x93ad1061_u32, 0x80fde395_u32, 0x72966096_u32, 0xa65c047d_u32, 0x5437877e_u32, 0x4767748a_u32, 0xb50cf789_u32,
    0xeb1fcbad_u32, 0x197448ae_u32, 0x0a24bb5a_u32, 0xf84f3859_u32, 0x2c855cb2_u32, 0xdeeedfb1_u32, 0xcdbe2c45_u32, 0x3fd5af46_u32,
    0x7198540d_u32, 0x83f3d70e_u32, 0x90a324fa_u32, 0x62c8a7f9_u32, 0xb602c312_u32, 0x44694011_u32, 0x5739b3e5_u32, 0xa55230e6_u32,
    0xfb410cc2_u32, 0x092a8fc1_u32, 0x1a7a7c35_u32, 0xe811ff36_u32, 0x3cdb9bdd_u32, 0xceb018de_u32, 0xdde0eb2a_u32, 0x2f8b6829_u32,
    0x82f63b78_u32, 0x709db87b_u32, 0x63cd4b8f_u32, 0x91a6c88c_u32, 0x456cac67_u32, 0xb7072f64_u32, 0xa457dc90_u32, 0x563c5f93_u32,
    0x082f63b7_u32, 0xfa44e0b4_u32, 0xe9141340_u32, 0x1b7f9043_u32, 0xcfb5f4a8_u32, 0x3dde77ab_u32, 0x2e8e845f_u32, 0xdce5075c_u32,
    0x92a8fc17_u32, 0x60c37f14_u32, 0x73938ce0_u32, 0x81f80fe3_u32, 0x55326b08_u32, 0xa759e80b_u32, 0xb4091bff_u32, 0x466298fc_u32,
    0x1871a4d8_u32, 0xea1a27db_u32, 0xf94ad42f_u32, 0x0b21572c_u32, 0xdfeb33c7_u32, 0x2d80b0c4_u32, 0x3ed04330_u32, 0xccbbc033_u32,
    0xa24bb5a6_u32, 0x502036a5_u32, 0x4370c551_u32, 0xb11b4652_u32, 0x65d122b9_u32, 0x97baa1ba_u32, 0x84ea524e_u32, 0x7681d14d_u32,
    0x2892ed69_u32, 0xdaf96e6a_u32, 0xc9a99d9e_u32, 0x3bc21e9d_u32, 0xef087a76_u32, 0x1d63f975_u32, 0x0e330a81_u32, 0xfc588982_u32,
    0xb21572c9_u32, 0x407ef1ca_u32, 0x532e023e_u32, 0xa145813d_u32, 0x758fe5d6_u32, 0x87e466d5_u32, 0x94b49521_u32, 0x66df1622_u32,
    0x38cc2a06_u32, 0xcaa7a905_u32, 0xd9f75af1_u32, 0x2b9cd9f2_u32, 0xff56bd19_u32, 0x0d3d3e1a_u32, 0x1e6dcdee_u32, 0xec064eed_u32,
    0xc38d26c4_u32, 0x31e6a5c7_u32, 0x22b65633_u32, 0xd0ddd530_u32, 0x0417b1db_u32, 0xf67c32d8_u32, 0xe52cc12c_u32, 0x1747422f_u32,
    0x49547e0b_u32, 0xbb3ffd08_u32, 0xa86f0efc_u32, 0x5a048dff_u32, 0x8ecee914_u32, 0x7ca56a17_u32, 0x6ff599e3_u32, 0x9d9e1ae0_u32,
    0xd3d3e1ab_u32, 0x21b862a8_u32, 0x32e8915c_u32, 0xc083125f_u32, 0x144976b4_u32, 0xe622f5b7_u32, 0xf5720643_u32, 0x07198540_u32,
    0x590ab964_u32, 0xab613a67_u32, 0xb831c993_u32, 0x4a5a4a90_u32, 0x9e902e7b_u32, 0x6cfbad78_u32, 0x7fab5e8c_u32, 0x8dc0dd8f_u32,
    0xe330a81a_u32, 0x115b2b19_u32, 0x020bd8ed_u32, 0xf0605bee_u32, 0x24aa3f05_u32, 0xd6c1bc06_u32, 0xc5914ff2_u32, 0x37faccf1_u32,
    0x69e9f0d5_u32, 0x9b8273d6_u32, 0x88d28022_u32, 0x7ab90321_u32, 0xae7367ca_u32, 0x5c18e4c9_u32, 0x4f48173d_u32, 0xbd23943e_u32,
    0xf36e6f75_u32, 0x0105ec76_u32, 0x12551f82_u32, 0xe03e9c81_u32, 0x34f4f86a_u32, 0xc69f7b69_u32, 0xd5cf889d_u32, 0x27a40b9e_u32,
    0x79b737ba_u32, 0x8bdcb4b9_u32, 0x988c474d_u32, 0x6ae7c44e_u32, 0xbe2da0a5_u32, 0x4c4623a6_u32, 0x5f16d052_u32, 0xad7d5351_u32,
  ]

  private LUT_BITREV_LO = StaticArray[
    0x00_u8, 0x80_u8, 0x40_u8, 0xc0_u8, 0x20_u8, 0xa0_u8, 0x60_u8, 0xe0_u8,
    0x10_u8, 0x90_u8, 0x50_u8, 0xd0_u8, 0x30_u8, 0xb0_u8, 0x70_u8, 0xf0_u8,
  ]

  private LUT_BITREV_HI = StaticArray[
    0x00_u8, 0x08_u8, 0x04_u8, 0x0c_u8, 0x02_u8, 0x0a_u8, 0x06_u8, 0x0e_u8,
    0x01_u8, 0x09_u8, 0x05_u8, 0x0d_u8, 0x03_u8, 0x0b_u8, 0x07_u8, 0x0f_u8,
  ]

  def self.clmul64(a : UInt64, b : UInt64) : {UInt64, UInt64}
    lo = (b & 1_u64) != 0_u64 ? a : 0_u64
    hi = 0_u64
    i = 1
    while i < 64
      if ((b >> i) & 1_u64) != 0_u64
        lo ^= (a << i)
        hi ^= (a >> (64 - i))
      end
      i += 1
    end
    {lo, hi}
  end

  def self.prefix_xor(mask : UInt64) : UInt64
    x = mask
    x ^= x << 1
    x ^= x << 2
    x ^= x << 4
    x ^= x << 8
    x ^= x << 16
    x ^= x << 32
    x
  end

  def self.prefix_xor_raw(dst : Pointer(UInt64), src : Pointer(UInt64), len : Int32) : Nil
    i = 0
    while i < len
      dst[i] = prefix_xor(src[i])
      i += 1
    end
  end

  def self.crc32c_raw(data : Pointer(UInt8), len : Int32, init : UInt32 = 0_u32) : UInt32
    crc = init ^ 0xFFFF_FFFF_u32
    lut = LUT_CRC32C.to_unsafe
    i = 0
    while i < len
      crc = (crc >> 8) ^ lut[(crc ^ data[i].to_u32) & 0xFF_u32]
      i += 1
    end
    crc ^ 0xFFFF_FFFF_u32
  end

  # Intel SDM Vol. 2A GF2P8AFFINEQB semantics:
  #   FOR b := 0 TO 7: retbyte.bit[b] := parity(x & matrix.byte[7 - b]) ^ imm8.bit[b]
  def self.gf2p8affine_byte(x : UInt8, matrix : UInt64, imm : UInt8) : UInt8
    res = 0_u8
    b = 0
    while b < 8
      row = ((matrix >> ((7 - b) * 8)) & 0xFF_u64).to_u8
      parity = ((x & row).popcount & 1).to_u8
      bit = parity ^ ((imm >> b) & 1_u8)
      res |= (bit << b)
      b += 1
    end
    res
  end

  def self.gf2p8affine_raw(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32, matrix : UInt64, imm : UInt8) : Nil
    lo_lut = uninitialized StaticArray(UInt8, 16)
    hi_lut = uninitialized StaticArray(UInt8, 16)
    i = 0
    while i < 16
      lo_lut.to_unsafe[i] = gf2p8affine_byte(i.to_u8, matrix, imm)
      hi_lut.to_unsafe[i] = gf2p8affine_byte((i << 4).to_u8, matrix, 0_u8)
      i += 1
    end
    lo_ptr = lo_lut.to_unsafe
    hi_ptr = hi_lut.to_unsafe
    j = 0
    while j < len
      b = src[j]
      dst[j] = lo_ptr[b & 0x0f_u8] ^ hi_ptr[b >> 4]
      j += 1
    end
  end

  def self.bit_reverse_byte(x : UInt8) : UInt8
    LUT_BITREV_LO.to_unsafe[x & 0x0f_u8] ^ LUT_BITREV_HI.to_unsafe[x >> 4]
  end

  def self.bit_reverse_bytes_raw(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32) : Nil
    lo_ptr = LUT_BITREV_LO.to_unsafe
    hi_ptr = LUT_BITREV_HI.to_unsafe
    i = 0
    while i < len
      b = src[i]
      dst[i] = lo_ptr[b & 0x0f_u8] ^ hi_ptr[b >> 4]
      i += 1
    end
  end
end

module SIMD
  # Intel SDM GF2P8AFFINEQB bit-reversal matrix:
  #   b = 0 -> matrix.byte[7] = 0x80 -> out.bit[0] = x.bit[7]
  #   b = 7 -> matrix.byte[0] = 0x01 -> out.bit[7] = x.bit[0]
  private GFNI_BITREV_MATRIX = 0x8040_2010_0804_0201_u64

  # `Auto` selects the first supported kernel, subject to length thresholds
  # for `crc32c` only. Explicit backends cap the tier and ignore those thresholds
  # (docs/PLAN.md D4). Legacy PCLMULQDQ, legacy GFNI and SSSE3 tables start at
  # `SSE41`, so explicit `SSE2` runs Scalar. VEX forms and AVX2 tables start
  # at `AVX2`, EVEX forms at `AVX512` and PMULL at `NEON`. Both VPCLMULQDQ
  # paths also require PCLMULQDQ.
  #
  # Each `_by_tier` ladder yields the selected hardware kernel's suffix.
  # The caller passes an empty block or uses an out-of-line `_traced` helper
  # to report the selection (docs/PLAN.md D8). One-word `prefix_xor` uses
  # `prefix_xor_word_kernel` so block loops can reuse a selection. No kernel
  # returns a processed count, so no event carries `done`.
  #
  # Choices inside kernels emit no event, because each reaches only its own
  # tier or a lower one. `crc32c_avx512` and `crc32c_avx2` delegate 16–63
  # bytes to `crc32c_pclmul`. Every accelerated CRC kernel sends inputs below
  # 16 bytes directly to Scalar. `prefix_xor_avx512` and `prefix_xor_avx2` finish
  # their tails with `prefix_xor_u64_pclmul`, and `gf2p8affine_avx2` with
  # `gf2p8affine_sse_gfni`.

  # Computes the 128-bit carry-less (polynomial) product `a * b` in GF(2)[x],
  # returning `{lo, hi}` where bit 127 (`hi >> 63`) is always 0.
  def self.clmul64(a : UInt64, b : UInt64, *, backend : Backend = Backend::Auto) : {UInt64, UInt64}
    CPU.validate!(backend)
    return clmul64_traced(a, b, backend) if CPU.trace?
    clmul64_by_tier(a, b, backend) { }
  end

  # `clmul64_by_tier` while a dispatch sink is installed. The event's `n` is
  # 1: one pair of 64-bit operands.
  @[NoInline]
  private def self.clmul64_traced(a : UInt64, b : UInt64, backend : Backend) : {UInt64, UInt64}
    ran = "scalar"
    product = clmul64_by_tier(a, b, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("SIMD.clmul64", 1, backend, ran)
    product
  end

  private def self.clmul64_by_tier(a : UInt64, b : UInt64, backend : Backend, &) : {UInt64, UInt64}
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 2 && CPU.pclmulqdq?
        yield "pclmul"
        X86::CLMUL.clmul64_pclmul(a, b)
      else
        Scalar.clmul64(a, b)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.pmull?
        yield "pmull"
        ARM::NEON::CLMUL.clmul64_pmull(a, b)
      else
        Scalar.clmul64(a, b)
      end
    {% else %}
      Scalar.clmul64(a, b)
    {% end %}
  end

  # Computes the inclusive carry-less prefix XOR of a 64-bit bitmask:
  # bit `i` of the result equals `XOR_{k=0..i} bit_k(mask)`.
  def self.prefix_xor(mask : UInt64, *, backend : Backend = Backend::Auto) : UInt64
    CPU.validate!(backend)
    return prefix_xor_word_traced(mask, backend) if CPU.trace?
    prefix_xor_word(prefix_xor_word_kernel(backend), mask)
  end

  # `prefix_xor(mask)` while a dispatch sink is installed. The event's `n`
  # is 1: one 64-bit mask.
  @[NoInline]
  private def self.prefix_xor_word_traced(mask : UInt64, backend : Backend) : UInt64
    prefix_xor_word(prefix_xor_word_kernel_traced(1, backend), mask)
  end

  # :nodoc:
  # The kernels of the one-word `prefix_xor`.
  module XOR
    module Prefix
      enum Kernel
        Scalar
        PCLMUL
        PMULL

        # The suffix its dispatch events name (docs/PLAN.md D8).
        def suffix : String
          case self
          in .scalar? then "scalar"
          in .pclmul? then "pclmul"
          in .pmull?  then "pmull"
          end
        end
      end
    end
  end

  # :nodoc:
  # The one-word `prefix_xor`'s ladder: the best kernel at or below
  # `backend`'s tier whose features hold (docs/PLAN.md D4). `prefix_xor(mask)`
  # selects with it on every call. For nonempty input that passes preflight,
  # `JSON.index_structural` selects once before its loop, then runs each
  # block's mask through `prefix_xor_word`. With a dispatch sink installed,
  # both use `prefix_xor_word_kernel_traced`. `backend` must already be validated.
  @[AlwaysInline]
  def self.prefix_xor_word_kernel(backend : Backend) : XOR::Prefix::Kernel
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      t >= 2 && CPU.pclmulqdq? ? XOR::Prefix::Kernel::PCLMUL : XOR::Prefix::Kernel::Scalar
    {% elsif flag?(:aarch64) %}
      t >= 1 && CPU.pmull? ? XOR::Prefix::Kernel::PMULL : XOR::Prefix::Kernel::Scalar
    {% else %}
      XOR::Prefix::Kernel::Scalar
    {% end %}
  end

  # :nodoc:
  # `prefix_xor_word_kernel` while a dispatch sink is installed: reports one
  # `SIMD.prefix_xor` event. Its `n` counts input masks even if indexing
  # later stops on an error.
  @[NoInline]
  def self.prefix_xor_word_kernel_traced(words : Int32, backend : Backend) : XOR::Prefix::Kernel
    kernel = prefix_xor_word_kernel(backend)
    CPU.trace_dispatch("SIMD.prefix_xor", words, backend, kernel.suffix)
    kernel
  end

  # :nodoc:
  # Runs `kernel`, from `prefix_xor_word_kernel`, on one mask: no CPU
  # predicate, no validation and no trace check.
  @[AlwaysInline]
  def self.prefix_xor_word(kernel : XOR::Prefix::Kernel, mask : UInt64) : UInt64
    {% if flag?(:x86_64) %}
      kernel.pclmul? ? X86::CLMUL.prefix_xor_u64_pclmul(mask) : Scalar.prefix_xor(mask)
    {% elsif flag?(:aarch64) %}
      kernel.pmull? ? ARM::NEON::CLMUL.prefix_xor_u64_pmull(mask) : Scalar.prefix_xor(mask)
    {% else %}
      Scalar.prefix_xor(mask)
    {% end %}
  end

  # Batch lane-wise inclusive carry-less prefix XOR over `src` into `dst`.
  # Exact in-place (`dst.to_unsafe == src.to_unsafe`) is supported; partial overlap raises.
  def self.prefix_xor(dst : Slice(UInt64), src : Slice(UInt64), *, backend : Backend = Backend::Auto) : Nil
    CPU.validate!(backend)
    SIMD::Validation.validate_writable!(dst)
    raise ArgumentError.new("destination and source slices must have the same length") if dst.size != src.size
    if dst.to_unsafe != src.to_unsafe && SIMD::Validation.regions_overlap?(dst, src)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
    return if src.empty?

    return prefix_xor_traced(dst.to_unsafe, src.to_unsafe, src.size, backend) if CPU.trace?
    prefix_xor_by_tier(dst.to_unsafe, src.to_unsafe, src.size, backend) { }
  end

  # `prefix_xor_by_tier` while a dispatch sink is installed.
  @[NoInline]
  private def self.prefix_xor_traced(dst_ptr : Pointer(UInt64), src_ptr : Pointer(UInt64), len : Int32, backend : Backend) : Nil
    ran = "scalar"
    prefix_xor_by_tier(dst_ptr, src_ptr, len, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("SIMD.prefix_xor", len, backend, ran)
  end

  private def self.prefix_xor_by_tier(dst_ptr : Pointer(UInt64), src_ptr : Pointer(UInt64), len : Int32, backend : Backend, &) : Nil
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.vpclmulqdq_avx512?
        yield "avx512"
        X86::CLMUL.prefix_xor_avx512(dst_ptr, src_ptr, len)
      elsif t >= 3 && CPU.vpclmulqdq?
        yield "avx2"
        X86::CLMUL.prefix_xor_avx2(dst_ptr, src_ptr, len)
      elsif t >= 2 && CPU.pclmulqdq?
        yield "pclmul"
        X86::CLMUL.prefix_xor_pclmul(dst_ptr, src_ptr, len)
      else
        Scalar.prefix_xor_raw(dst_ptr, src_ptr, len)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.pmull?
        yield "pmull"
        ARM::NEON::CLMUL.prefix_xor_pmull(dst_ptr, src_ptr, len)
      else
        Scalar.prefix_xor_raw(dst_ptr, src_ptr, len)
      end
    {% else %}
      Scalar.prefix_xor_raw(dst_ptr, src_ptr, len)
    {% end %}
  end

  # Computes Castagnoli CRC-32C (RFC 3720, reflected polynomial `0x82F63B78`)
  # with standard pre/post-inversion and streaming `init` chaining.
  def self.crc32c(data : Bytes, init : UInt32 = 0_u32, *, backend : Backend = Backend::Auto) : UInt32
    CPU.validate!(backend)
    raise ArgumentError.new("slice length must be non-negative") if data.size < 0
    return init if data.empty?

    return crc32c_traced(data.to_unsafe, data.size, init, backend) if CPU.trace?
    crc32c_by_tier(data.to_unsafe, data.size, init, backend) { }
  end

  # Computes Castagnoli CRC-32C over `data`'s raw UTF-8 bytes (`String#to_slice`).
  def self.crc32c(data : String, init : UInt32 = 0_u32, *, backend : Backend = Backend::Auto) : UInt32
    crc32c(data.to_slice, init, backend: backend)
  end

  # `crc32c_by_tier` while a dispatch sink is installed.
  @[NoInline]
  private def self.crc32c_traced(ptr : Pointer(UInt8), len : Int32, init : UInt32, backend : Backend) : UInt32
    ran = "scalar"
    crc = crc32c_by_tier(ptr, len, init, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("SIMD.crc32c", len, backend, ran)
    crc
  end

  # `Auto` takes VPCLMULQDQ from 64 bytes and PCLMULQDQ and PMULL from 16.
  # An explicit backend selects its kernel for any nonempty input. Short
  # inputs can still take the internal fallbacks listed above.
  private def self.crc32c_by_tier(ptr : Pointer(UInt8), len : Int32, init : UInt32, backend : Backend, &) : UInt32
    t = CPU.tier(backend)
    exact = !backend.auto?
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.vpclmulqdq_avx512? && (exact || len >= 64)
        yield "avx512"
        X86::CLMUL.crc32c_avx512(ptr, len, init)
      elsif t >= 3 && CPU.vpclmulqdq? && (exact || len >= 64)
        yield "avx2"
        X86::CLMUL.crc32c_avx2(ptr, len, init)
      elsif t >= 2 && CPU.pclmulqdq? && (exact || len >= 16)
        yield "pclmul"
        X86::CLMUL.crc32c_pclmul(ptr, len, init)
      else
        Scalar.crc32c_raw(ptr, len, init)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.pmull? && (exact || len >= 16)
        yield "pmull"
        ARM::NEON::CLMUL.crc32c_pmull(ptr, len, init)
      else
        Scalar.crc32c_raw(ptr, len, init)
      end
    {% else %}
      Scalar.crc32c_raw(ptr, len, init)
    {% end %}
  end

  # Applies an 8x8 GF(2) affine bit-matrix transformation to each byte of `src`
  # following Intel SDM `GF2P8AFFINEQB` bit-row indexing:
  #   `retbyte.bit[b] = parity(x & matrix.byte[7 - b]) ^ imm.bit[b]` for `b in 0..7`.
  # Exact in-place (`dst.to_unsafe == src.to_unsafe`) is supported; partial overlap raises.
  def self.gf2p8affine(dst : Bytes, src : Bytes, matrix : UInt64, imm : UInt8 = 0_u8, *, backend : Backend = Backend::Auto) : Nil
    CPU.validate!(backend)
    SIMD::Validation.validate_writable!(dst)
    raise ArgumentError.new("destination and source slices must have the same length") if dst.size != src.size
    if dst.to_unsafe != src.to_unsafe && SIMD::Validation.regions_overlap?(dst, src)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
    return if src.empty?

    return gf2p8affine_traced(dst.to_unsafe, src.to_unsafe, src.size, matrix, imm, backend) if CPU.trace?
    gf2p8affine_by_tier(dst.to_unsafe, src.to_unsafe, src.size, matrix, imm, backend) { }
  end

  # `gf2p8affine_by_tier` while a dispatch sink is installed.
  @[NoInline]
  private def self.gf2p8affine_traced(dst_ptr : Pointer(UInt8), src_ptr : Pointer(UInt8), len : Int32, matrix : UInt64, imm : UInt8, backend : Backend) : Nil
    ran = "scalar"
    gf2p8affine_by_tier(dst_ptr, src_ptr, len, matrix, imm, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("SIMD.gf2p8affine", len, backend, ran)
  end

  # GFNI first (EVEX, VEX, then legacy), then the nibble-table kernels.
  private def self.gf2p8affine_by_tier(dst_ptr : Pointer(UInt8), src_ptr : Pointer(UInt8), len : Int32, matrix : UInt64, imm : UInt8, backend : Backend, &) : Nil
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.gfni_avx512?
        yield "avx512"
        X86::CLMUL.gf2p8affine_avx512(dst_ptr, src_ptr, len, matrix, imm)
      elsif t >= 3 && CPU.gfni_avx2?
        yield "avx2"
        X86::CLMUL.gf2p8affine_avx2(dst_ptr, src_ptr, len, matrix, imm)
      elsif t >= 2 && CPU.gfni?
        yield "sse_gfni"
        X86::CLMUL.gf2p8affine_sse_gfni(dst_ptr, src_ptr, len, matrix, imm)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        yield "avx2_lut"
        X86::CLMUL.gf2p8affine_avx2_lut(dst_ptr, src_ptr, len, matrix, imm)
      elsif t >= 2 && CPU.ssse3?
        yield "ssse3_lut"
        X86::CLMUL.gf2p8affine_ssse3_lut(dst_ptr, src_ptr, len, matrix, imm)
      else
        Scalar.gf2p8affine_raw(dst_ptr, src_ptr, len, matrix, imm)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        yield "neon"
        ARM::NEON::CLMUL.gf2p8affine_neon(dst_ptr, src_ptr, len, matrix, imm)
      else
        Scalar.gf2p8affine_raw(dst_ptr, src_ptr, len, matrix, imm)
      end
    {% else %}
      Scalar.gf2p8affine_raw(dst_ptr, src_ptr, len, matrix, imm)
    {% end %}
  end

  # Reverses the 8 bits of each byte in `src` into `dst`.
  # Exact in-place (`dst.to_unsafe == src.to_unsafe`) is supported; partial overlap raises.
  def self.bit_reverse_bytes(dst : Bytes, src : Bytes, *, backend : Backend = Backend::Auto) : Nil
    CPU.validate!(backend)
    SIMD::Validation.validate_writable!(dst)
    raise ArgumentError.new("destination and source slices must have the same length") if dst.size != src.size
    if dst.to_unsafe != src.to_unsafe && SIMD::Validation.regions_overlap?(dst, src)
      raise ArgumentError.new("partial overlap with destination is not supported")
    end
    return if src.empty?

    return bit_reverse_bytes_traced(dst.to_unsafe, src.to_unsafe, src.size, backend) if CPU.trace?
    bit_reverse_bytes_by_tier(dst.to_unsafe, src.to_unsafe, src.size, backend) { }
  end

  # `bit_reverse_bytes_by_tier` while a dispatch sink is installed.
  @[NoInline]
  private def self.bit_reverse_bytes_traced(dst_ptr : Pointer(UInt8), src_ptr : Pointer(UInt8), len : Int32, backend : Backend) : Nil
    ran = "scalar"
    bit_reverse_bytes_by_tier(dst_ptr, src_ptr, len, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch("SIMD.bit_reverse_bytes", len, backend, ran)
  end

  # The GFNI kernels with the bit-reversal matrix first, then the
  # nibble-table kernels; AArch64 has `rbit`.
  private def self.bit_reverse_bytes_by_tier(dst_ptr : Pointer(UInt8), src_ptr : Pointer(UInt8), len : Int32, backend : Backend, &) : Nil
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.gfni_avx512?
        yield "avx512"
        X86::CLMUL.gf2p8affine_avx512(dst_ptr, src_ptr, len, GFNI_BITREV_MATRIX, 0_u8)
      elsif t >= 3 && CPU.gfni_avx2?
        yield "avx2"
        X86::CLMUL.gf2p8affine_avx2(dst_ptr, src_ptr, len, GFNI_BITREV_MATRIX, 0_u8)
      elsif t >= 2 && CPU.gfni?
        yield "sse_gfni"
        X86::CLMUL.gf2p8affine_sse_gfni(dst_ptr, src_ptr, len, GFNI_BITREV_MATRIX, 0_u8)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        yield "avx2_lut"
        X86::CLMUL.bit_reverse_bytes_avx2_lut(dst_ptr, src_ptr, len)
      elsif t >= 2 && CPU.ssse3?
        yield "ssse3_lut"
        X86::CLMUL.bit_reverse_bytes_ssse3_lut(dst_ptr, src_ptr, len)
      else
        Scalar.bit_reverse_bytes_raw(dst_ptr, src_ptr, len)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        yield "neon"
        ARM::NEON::CLMUL.bit_reverse_bytes_neon(dst_ptr, src_ptr, len)
      else
        Scalar.bit_reverse_bytes_raw(dst_ptr, src_ptr, len)
      end
    {% else %}
      Scalar.bit_reverse_bytes_raw(dst_ptr, src_ptr, len)
    {% end %}
  end
end
