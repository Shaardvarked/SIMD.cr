# Two element shapes exercise the same graph/allocator in each x86 backend.
{% if flag?(:x86_64) %}
{% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
  module {{target}}
    SIMD::Kernel::Compiler.compile :unsigned_byte_mixed, {{isa}},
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

    SIMD::Kernel::Compiler.compile :unsigned_word_mixed, {{isa}},
      params: {dst: Slice(UInt16), input: Slice(UInt16), src_extra: Slice(UInt16),
               yes: Slice(UInt16), no: Slice(UInt16)}, element_type: UInt16 do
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
{% end %}
