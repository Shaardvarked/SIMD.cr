# Generated-NEON public-shape probe. Same typed graph language as x86;
# a native ARM consumer instantiates these methods through opt-in compiler.
require "../../../src/SIMD/compiler"

{% if flag?(:aarch64) %}
  module SIMD::ARM::Family::Generated
    SIMD::Kernel::Compiler.compile_family :neon_byte_union,
      params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8, yes: Bytes, no: Bytes},
      private_kernels: false do
      values = load(:input)
      hit = between(values, :low, :high)
      output = choose(hit, :yes, :no)
      store(:dst, output)
      first_match(hit)
    end

    SIMD::Kernel::Compiler.compile_family :neon_word_arithmetic,
      params: {dst: Slice(UInt16), input: Slice(UInt16), low: UInt16, high: UInt16,
               yes: Slice(UInt16), no: Slice(UInt16)}, element_type: UInt16 do
      values = load(:input)
      extra = load(:yes)
      added = add_wrap(values, extra)
      hit = between(added, :low, :high)
      output = choose(hit, :yes, :no)
      store(:dst, output)
      first_match(hit)
    end

    SIMD::Kernel::Compiler.compile_family :neon_signed_filter,
      params: {dst: Slice(Int16), input: Slice(Int16), low: Int16, high: Int16,
               yes: Slice(Int16), no: Slice(Int16)}, element_type: Int16 do
      values = load(:input)
      extra = load(:yes)
      added = add_wrap(values, extra)
      hit = between(added, :low, :high)
      lt = cmp_lt_signed(values, extra)
      gt = cmp_gt_signed(values, extra)
      asym = mask_xor(lt, gt)
      accepted = mask_or(hit, asym)
      output = choose(accepted, :yes, :no)
      store(:dst, output)
      first_match(accepted)
    end

    SIMD::Kernel::Compiler.compile_family :neon_byte_mixed,
      params: {dst: Bytes, input: Bytes, src_extra: Bytes, yes: Bytes, no: Bytes} do
      values = load(:input)
      other = load(:src_extra)
      diff = sub_wrap(values, other)
      mixed = bit_xor(diff, other)
      masked = bit_and(mixed, values)
      merged = bit_or(masked, other)
      a = cmp_lt_unsigned(merged, values)
      b = cmp_eq(values, other)
      c = cmp_gt_unsigned(values, other)
      either = mask_xor(b, c)
      accepted = mask_or(a, either)
      output = choose(accepted, :yes, :no)
      store(:dst, output)
      first_match(accepted)
    end
  end
{% end %}
