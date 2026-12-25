module SIMD::X86::Family::Signed
  SIMD::Kernel::Compiler.compile_family :i16_signed_filter,
    params: {dst: Slice(Int16), input: Slice(Int16), low: Int16, high: Int16,
             yes: Slice(Int16), no: Slice(Int16)}, element_type: Int16 do
    values = load(:input)
    increments = load(:yes)
    sum = add_wrap(values, increments)
    range_hit = between(sum, :low, :high)
    small = cmp_lt_signed(values, increments)
    large = cmp_gt_signed(values, increments)
    different = mask_xor(small, large)
    accepted = mask_or(range_hit, different)
    output = choose(accepted, :yes, :no)
    store(:dst, output)
    first_match(accepted)
  end
end
