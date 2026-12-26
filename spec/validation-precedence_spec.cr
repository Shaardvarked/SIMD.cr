require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/compiler-fixtures/family-graphs"

# Pins the precedence half of the shared error contract (docs/API.md section 2):
# an unsupported explicit backend raises before any argument is checked, while
# `Backend::Auto`, which never raises for that reason, still reports the
# argument error. There is one pair of examples per dispatch style, so a
# regression points at the style it is in:
#
#   A. macro-generated `SIMD` op       (`define_numeric_operation`)
#   B. hand-written `SIMD` op          (`abs_wrapping`)
#   C. domain module                   (`FP16.to_f32`)
#   D. generated `compile_family` dispatcher (`family_byte_union`)
private module Precedence
  # Some tier is always unsupported: the x86-64 tiers and the AArch64 tiers
  # (NEON, SVE) are mutually exclusive.
  def self.unsupported_backend : SIMD::Backend
    unsupported_backends.first
  end

  # Every backend this CPU/OS cannot run, `SSE41`, `AVX512` and `SVE`
  # included: each must be rejected before argument checks.
  def self.unsupported_backends : Array(SIMD::Backend)
    SIMD::Backend.values.reject { |b| SIMD::CPU.supported?(b) }
  end

  def self.readonly_view(slice : Slice(T)) : Slice(T) forall T
    Slice(T).new(slice.to_unsafe, slice.size, read_only: true)
  end
end

describe "validation precedence: unsupported backend before argument checks" do
  unsupported = Precedence.unsupported_backend

  it "selects a backend this CPU/OS really cannot run" do
    SIMD::CPU.supported?(unsupported).should be_false
    # The contract's other half: Auto is never rejected for this reason.
    SIMD::CPU.supported?(SIMD::Backend::Auto).should be_true
  end

  describe "style A: macro-generated SIMD op (SIMD.add)" do
    it "reports the unsupported backend instead of the length mismatch" do
      dst = Slice(Int32).new(4, 0)
      a = Slice(Int32).new(4, 0)
      b = Slice(Int32).new(3, 0)
      expect_raises(ArgumentError, /unsupported SIMD backend/) do
        SIMD.add(dst, a, b, backend: unsupported)
      end
      expect_raises(ArgumentError, /length mismatch/) do
        SIMD.add(dst, a, b, backend: SIMD::Backend::Auto)
      end
    end

    it "reports the unsupported backend instead of a read-only empty destination" do
      empty = Slice(Int32).new(0)
      read_only = Precedence.readonly_view(empty)
      expect_raises(ArgumentError, /unsupported SIMD backend/) do
        SIMD.add(read_only, empty, empty, backend: unsupported)
      end
      expect_raises(ArgumentError, /read-only/) do
        SIMD.add(read_only, empty, empty, backend: SIMD::Backend::Auto)
      end
    end
  end

  describe "style B: hand-written SIMD op (SIMD.abs_wrapping)" do
    it "reports the unsupported backend instead of the length mismatch" do
      dst = Slice(Int16).new(4, 0)
      src = Slice(Int16).new(3, 0)
      expect_raises(ArgumentError, /unsupported SIMD backend/) do
        SIMD.abs_wrapping(dst, src, backend: unsupported)
      end
      expect_raises(ArgumentError, /length mismatch/) do
        SIMD.abs_wrapping(dst, src, backend: SIMD::Backend::Auto)
      end
    end

    it "reports the unsupported backend instead of a read-only empty destination" do
      empty = Slice(Int16).new(0)
      read_only = Precedence.readonly_view(empty)
      expect_raises(ArgumentError, /unsupported SIMD backend/) do
        SIMD.abs_wrapping(read_only, empty, backend: unsupported)
      end
      expect_raises(ArgumentError, /read-only/) do
        SIMD.abs_wrapping(read_only, empty, backend: SIMD::Backend::Auto)
      end
    end
  end

  describe "style C: domain module (SIMD::FP16.to_f32)" do
    it "reports the unsupported backend instead of the length mismatch" do
      dst = Slice(Float32).new(4, 0.0_f32)
      src = Slice(UInt16).new(3, 0_u16)
      expect_raises(ArgumentError, /unsupported SIMD backend/) do
        SIMD::FP16.to_f32(dst, src, backend: unsupported)
      end
      expect_raises(ArgumentError, /length mismatch/) do
        SIMD::FP16.to_f32(dst, src, backend: SIMD::Backend::Auto)
      end
    end

    it "reports the unsupported backend instead of a read-only empty destination" do
      empty = Slice(Float32).new(0)
      read_only = Precedence.readonly_view(empty)
      expect_raises(ArgumentError, /unsupported SIMD backend/) do
        SIMD::FP16.to_f32(read_only, Slice(UInt16).new(0), backend: unsupported)
      end
      expect_raises(ArgumentError, /read-only/) do
        SIMD::FP16.to_f32(read_only, Slice(UInt16).new(0), backend: SIMD::Backend::Auto)
      end
    end
  end

  describe "style D: generated compile_family dispatcher (family_byte_union)" do
    it "reports the unsupported backend instead of the destination length mismatch" do
      input = Bytes.new(36, 0x41_u8)
      dst = Bytes.new(35, 0x77_u8)
      yes = Bytes.new(36, 0xee_u8)
      no = Bytes.new(36, 0x11_u8)
      expect_raises(ArgumentError, /unsupported SIMD backend/) do
        SIMD::X86::Family::Generated.family_byte_union(dst, input, 10_u8, 200_u8, yes, no, backend: unsupported)
      end
      dst.all?(&.== 0x77_u8).should be_true
      expect_raises(ArgumentError, /destination length/) do
        SIMD::X86::Family::Generated.family_byte_union(dst, input, 10_u8, 200_u8, yes, no, backend: SIMD::Backend::Auto)
      end
      dst.all?(&.== 0x77_u8).should be_true
    end

    it "reports the unsupported backend instead of a read-only empty destination" do
      empty = Bytes.new(0)
      read_only = Precedence.readonly_view(empty)
      expect_raises(ArgumentError, /unsupported SIMD backend/) do
        SIMD::X86::Family::Generated.family_byte_union(read_only, empty, 10_u8, 200_u8, empty, empty, backend: unsupported)
      end
      expect_raises(ArgumentError, /read-only/) do
        SIMD::X86::Family::Generated.family_byte_union(read_only, empty, 10_u8, 200_u8, empty, empty, backend: SIMD::Backend::Auto)
      end
    end
  end

  # Style C is backend-first by convention, not by construction: these two
  # domains validated their buffers before the backend, so they are pinned too.
  describe "style C: buffer-validating domains (compress, Base64)" do
    it "reports the unsupported backend instead of a read-only empty destination" do
      read_only = Slice(UInt32).new(0, 0_u32, read_only: true)
      empty = Slice(UInt32).new(0)
      expect_raises(ArgumentError, /unsupported SIMD backend/) do
        SIMD.compress(read_only, empty, Bytes.new(0), backend: unsupported)
      end
      expect_raises(ArgumentError, /read-only/) do
        SIMD.compress(read_only, empty, Bytes.new(0), backend: SIMD::Backend::Auto)
      end
    end

    it "reports the unsupported backend instead of a read-only empty Base64 destination" do
      read_only = Slice(UInt8).new(0, 0_u8, read_only: true)
      expect_raises(ArgumentError, /unsupported SIMD backend/) do
        SIMD::Base64.encode(read_only, Bytes.new(0), backend: unsupported)
      end
      expect_raises(ArgumentError, /read-only/) do
        SIMD::Base64.encode(read_only, Bytes.new(0), backend: SIMD::Backend::Auto)
      end
    end

    it "reports the unsupported backend instead of an undersized Base64 destination" do
      dst = Bytes.new(2, 0_u8)
      src = Bytes.new(8, 0x61_u8)
      expect_raises(ArgumentError, /unsupported SIMD backend/) do
        SIMD::Base64.encode(dst, src, backend: unsupported)
      end
      expect_raises(ArgumentError, /destination buffer too small/) do
        SIMD::Base64.encode(dst, src, backend: SIMD::Backend::Auto)
      end
    end
  end
end

# One row per entry point whose check order 352ec8d changed, plus three controls
# that were already backend-first. Each call carries exactly one argument error;
# `error` is the message that call raises under `Backend::Auto`, or nil where
# Crystal code cannot reach an argument error and the call's documented result
# (asserted inside the proc) is pinned instead.
private alias Call = Proc(SIMD::Backend, Nil)

private record Row, label : String, call : Call, error : Regex?

private def precedence_row(label : String, error : Regex?, &block : SIMD::Backend -> _) : Row
  Row.new(label, ->(backend : SIMD::Backend) { block.call(backend); nil }, error)
end

private LENGTH      = /\Alength mismatch\z/
private PACKED_LEN  = /\Apacked mask length mismatch\z/
private DST_TOO_BIG = /destination buffer too small/

private PRECEDENCE_ROWS = [
  # --- operations/byte-search.cr ---
  # equal_bytes? has no reachable argument error: on a length mismatch it
  # returns false, and its only guards (negative slice sizes) cannot be built
  # from Crystal code. 352ec8d only moved validate! above those guards, and the
  # pre-fix code already validated an explicit backend before the length check,
  # so this row is expected to pass against the pre-fix sources too.
  precedence_row("equal_bytes?", nil) { |b| SIMD.equal_bytes?(Bytes.new(4), Bytes.new(3), backend: b).should be_false },
  # find_byte_range/count_byte_range take no length argument; the one argument
  # error reachable is an inverted range.
  precedence_row("find_byte_range", /\Ainvalid byte range\z/) { |b| SIMD.find_byte_range(Bytes.new(4), 9_u8, 3_u8, backend: b) },
  precedence_row("count_byte_range", /\Ainvalid byte range\z/) { |b| SIMD.count_byte_range(Bytes.new(4), 9_u8, 3_u8, backend: b) },
  precedence_row("find_byte_class", /\Aunsupported byte class\z/) { |b| SIMD.find_byte_class(Bytes.new(4), SIMD::Byte::Class.new(99), backend: b) },
  precedence_row("count_byte_class", /\Aunsupported byte class\z/) { |b| SIMD.count_byte_class(Bytes.new(4), SIMD::Byte::Class.new(99), backend: b) },
  # --- operations/composition.cr ---
  precedence_row("select_byte_range", LENGTH) { |b| SIMD.select_byte_range(Bytes.new(4), Bytes.new(4), 1_u8, 2_u8, Bytes.new(4), Bytes.new(3), backend: b) },
  # --- operations/floating-point-extensions.cr ---
  precedence_row("abs_bits (Float32; family with negate_bits, sqrt)", LENGTH) { |b| SIMD.abs_bits(Slice(Float32).new(4), Slice(Float32).new(3), backend: b) },
  precedence_row("copy_sign_bits", LENGTH) { |b| SIMD.copy_sign_bits(Slice(Float32).new(4), Slice(Float32).new(4), Slice(Float32).new(3), backend: b) },
  # --- operations/integer-helpers.cr ---
  precedence_row("average_ceil (UInt8; family with average_floor, abs_diff)", LENGTH) { |b| SIMD.average_ceil(Bytes.new(4), Bytes.new(4), Bytes.new(3), backend: b) },
  precedence_row("negate_wrapping", LENGTH) { |b| SIMD.negate_wrapping(Slice(Int32).new(4), Slice(Int32).new(3), backend: b) },
  precedence_row("select_bits", LENGTH) { |b| SIMD.select_bits(Slice(UInt32).new(4), Slice(UInt32).new(4), Slice(UInt32).new(4), Slice(UInt32).new(3), backend: b) },
  # --- operations/logical.cr ---
  precedence_row("bit_not", LENGTH) { |b| SIMD.bit_not(Slice(UInt32).new(4), Slice(UInt32).new(3), backend: b) },
  precedence_row("bit_andnot", LENGTH) { |b| SIMD.bit_andnot(Slice(UInt32).new(4), Slice(UInt32).new(4), Slice(UInt32).new(3), backend: b) },
  # --- operations/lookup.cr ---
  precedence_row("lookup16_zero", /lookup table must contain exactly 16 bytes/) { |b| SIMD.lookup16_zero(Bytes.new(4), Bytes.new(15), Bytes.new(4), backend: b) },
  # --- operations/indexed-access.cr ---
  precedence_row("gather", LENGTH) { |b| SIMD.gather(Slice(UInt32).new(4), Slice(UInt32).new(4), Slice(Int32).new(3), backend: b) },
  precedence_row("scatter", LENGTH) { |b| SIMD.scatter(Slice(UInt32).new(4), Slice(UInt32).new(4), Slice(Int32).new(3), backend: b) },
  precedence_row("gather with a mask", LENGTH) { |b| SIMD.gather(Slice(UInt32).new(4), Slice(UInt32).new(4), Slice(Int32).new(3), mask: Bytes.new(1), backend: b) },
  precedence_row("scatter with a mask", PACKED_LEN) { |b| SIMD.scatter(Slice(UInt32).new(4), Slice(UInt32).new(4), Slice(Int32).new(4), mask: Bytes.new(2), backend: b) },
  # --- operations/masked-access.cr ---
  precedence_row("masked_load", LENGTH) { |b| SIMD.masked_load(Slice(UInt32).new(4), Slice(UInt32).new(3), mask: Bytes.new(1), backend: b) },
  precedence_row("masked_store", PACKED_LEN) { |b| SIMD.masked_store(Slice(UInt32).new(4), Slice(UInt32).new(4), mask: Bytes.new(2), backend: b) },
  # --- operations/numeric.cr ---
  precedence_row("abs_wrapping", LENGTH) { |b| SIMD.abs_wrapping(Slice(Int16).new(4), Slice(Int16).new(3), backend: b) },
  # extended_minmax_public is instantiated for Int32 and UInt32 (min and max).
  precedence_row("min (Int32; extended_minmax_public, also max and UInt32)", LENGTH) { |b| SIMD.min(Slice(Int32).new(4), Slice(Int32).new(4), Slice(Int32).new(3), backend: b) },
  # --- operations/ordered-extrema.cr ---
  precedence_row("min_num (Float32; family with max_num)", LENGTH) { |b| SIMD.min_num(Slice(Float32).new(4), Slice(Float32).new(4), Slice(Float32).new(3), backend: b) },
  # --- operations/packed-integer.cr ---
  precedence_row("mul (Int32)", LENGTH) { |b| SIMD.mul(Slice(Int32).new(4), Slice(Int32).new(4), Slice(Int32).new(3), backend: b) },
  precedence_row("mul_high (Int16)", LENGTH) { |b| SIMD.mul_high(Slice(Int16).new(4), Slice(Int16).new(4), Slice(Int16).new(3), backend: b) },
  precedence_row("mul_widened (Int16 to Int32)", LENGTH) { |b| SIMD.mul_widened(Slice(Int32).new(4), Slice(Int16).new(4), Slice(Int16).new(3), backend: b) },
  precedence_row("narrow_saturating (Int16 to Int8)", LENGTH) { |b| SIMD.narrow_saturating(Slice(Int8).new(4), Slice(Int16).new(3), backend: b) },
  # --- operations/packed-masks.cr ---
  precedence_row("range_mask_packed", PACKED_LEN) { |b| SIMD.range_mask_packed(Bytes.new(1), Bytes.new(16), 1_u8, 2_u8, backend: b) },
  precedence_row("pack_mask", PACKED_LEN) { |b| SIMD.pack_mask(Bytes.new(1), Bytes.new(16), backend: b) },
  precedence_row("unpack_mask", PACKED_LEN) { |b| SIMD.unpack_mask(Bytes.new(16), Bytes.new(1), backend: b) },
  precedence_row("mask_and_packed (family with or, xor, andnot)", PACKED_LEN) { |b| SIMD.mask_and_packed(Bytes.new(1), Bytes.new(2), Bytes.new(2), 16, backend: b) },
  precedence_row("mask_not_packed", PACKED_LEN) { |b| SIMD.mask_not_packed(Bytes.new(1), Bytes.new(2), 16, backend: b) },
  precedence_row("select_mask_packed", LENGTH) { |b| SIMD.select_mask_packed(Bytes.new(16), Bytes.new(2), Bytes.new(16), Bytes.new(15), backend: b) },
  precedence_row("pack_mask_u16", PACKED_LEN) { |b| SIMD.pack_mask_u16(Bytes.new(1), Slice(UInt16).new(16), backend: b) },
  precedence_row("unpack_mask_u16", PACKED_LEN) { |b| SIMD.unpack_mask_u16(Slice(UInt16).new(16), Bytes.new(1), backend: b) },
  precedence_row("select_mask_packed_u16", LENGTH) { |b| SIMD.select_mask_packed_u16(Slice(UInt16).new(16), Bytes.new(2), Slice(UInt16).new(16), Slice(UInt16).new(15), backend: b) },
  # --- operations/range-arithmetic.cr ---
  precedence_row("clamp (Int32)", LENGTH) { |b| SIMD.clamp(Slice(Int32).new(4), Slice(Int32).new(4), Slice(Int32).new(4), Slice(Int32).new(3), backend: b) },
  precedence_row("add_saturating (Int32; family with sub_saturating)", LENGTH) { |b| SIMD.add_saturating(Slice(Int32).new(4), Slice(Int32).new(4), Slice(Int32).new(3), backend: b) },
  # --- operations/variable-shift.cr ---
  precedence_row("shift_left (family with shift_right, shift_right_arithmetic)", LENGTH) { |b| SIMD.shift_left(Slice(UInt32).new(4), Slice(UInt32).new(4), Slice(UInt32).new(3), backend: b) },
  # --- compress.cr ---
  precedence_row("compress", /destination too small for compressed output/) { |b| SIMD.compress(Slice(UInt32).new(2), Slice(UInt32).new(8), Bytes.new(1, 0xff_u8), backend: b) },
  precedence_row("compress_copy", PACKED_LEN) { |b| SIMD.compress_copy(Slice(UInt32).new(8), Bytes.new(2), backend: b) },
  precedence_row("expand", /source too small for expanded output/) { |b| SIMD.expand(Slice(UInt32).new(8), Slice(UInt32).new(2), Bytes.new(1, 0xff_u8), backend: b) },
  precedence_row("expand_copy", PACKED_LEN) { |b| SIMD.expand_copy(Slice(UInt32).new(8), Bytes.new(1), 16, backend: b) },
  # --- Base64.cr ---
  precedence_row("Base64.encode (encode_impl)", DST_TOO_BIG) { |b| SIMD::Base64.encode(Bytes.new(2), Bytes.new(8, 0x61_u8), backend: b) },
  # decode_impl's destination-size check already followed the backend check before
  # 352ec8d; only the read-only and overlap guards were jumped, so the row uses overlap.
  precedence_row("Base64.decode (decode_impl)", /destination must not overlap source/) { |b| buf = Bytes.new(8, 0x41_u8); SIMD::Base64.decode(buf, buf, backend: b) },
  # --- kernel-family/30-emit-dispatch.crfrag ---
  precedence_row("family_byte_union (generated dispatcher)", /destination length/) do |b|
    SIMD::X86::Family::Generated.family_byte_union(Bytes.new(35), Bytes.new(36), 10_u8, 200_u8, Bytes.new(36), Bytes.new(36), backend: b)
  end,
  # --- controls: backend-first before 352ec8d, so they pass on pre-fix sources ---
  precedence_row("control: SIMD.add (Int32)", LENGTH) { |b| SIMD.add(Slice(Int32).new(4), Slice(Int32).new(4), Slice(Int32).new(3), backend: b) },
  precedence_row("control: FP16.to_f32", LENGTH) { |b| SIMD::FP16.to_f32(Slice(Float32).new(4), Slice(UInt16).new(3), backend: b) },
  precedence_row("control: Complex.mul_f32", LENGTH) { |b| SIMD::Complex.mul_f32(Slice(Float32).new(4), Slice(Float32).new(4), Slice(Float32).new(2), backend: b) },
]

describe "validation precedence: every entry point 352ec8d reordered" do
  PRECEDENCE_ROWS.each do |row|
    it "#{row.label} reports each unsupported backend before its argument error" do
      Precedence.unsupported_backends.each do |unsupported|
        expect_raises(ArgumentError, /unsupported SIMD backend/) { row.call.call(unsupported) }
      end
      if error = row.error
        expect_raises(ArgumentError, error) { row.call.call(SIMD::Backend::Auto) }
      else
        row.call.call(SIMD::Backend::Auto)
      end
    end
  end
end
