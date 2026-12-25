module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :family_byte_union,
    params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8, yes: Bytes, no: Bytes} do
    values = load(:input)
    hit = between(values, :low, :high)
    output = choose(hit, :yes, :no)
    store(:dst, output)
    first_match(hit)
  end

  SIMD::Kernel::Compiler.compile_family :family_word_arithmetic,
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
end
