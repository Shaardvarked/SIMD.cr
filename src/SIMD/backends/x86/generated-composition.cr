# Explicit opt-in experimental compiled graph kernels, never used by public
# dispatch. This demonstrates two independent output shapes from one DSL.
module SIMD::X86::SSE2
  SIMD::Kernel::Compiler.compile :select_byte_range_generated, :sse2 do
    values = load(:input)
    predicate = between(values, :low, :high)
    result = choose(predicate, :yes, :no)
    store(:dst, result)
    first_match(predicate)
  end

  SIMD::Kernel::Compiler.compile :range_mask_packed_generated, :sse2 do
    values = load(:input)
    predicate = between(values, :low, :high)
    store_packed(:dst, predicate)
    first_match(predicate)
  end
end

module SIMD::X86::AVX2
  SIMD::Kernel::Compiler.compile :select_byte_range_generated, :avx2 do
    values = load(:input)
    predicate = between(values, :low, :high)
    result = choose(predicate, :yes, :no)
    store(:dst, result)
    first_match(predicate)
  end

  SIMD::Kernel::Compiler.compile :range_mask_packed_generated, :avx2 do
    values = load(:input)
    predicate = between(values, :low, :high)
    store_packed(:dst, predicate)
    first_match(predicate)
  end
end

# Independent range predicates composed through the same IR/allocator.
module SIMD::X86::SSE2
  SIMD::Kernel::Compiler.compile :classify_select_generated, :sse2 do
    values = load(:input)
    first = between(values, :low_a, :high_a)
    second = between(values, :low_b, :high_b)
    accepted = mask_or(first, second)
    result = choose(accepted, :yes, :no)
    store(:dst, result)
    first_match(accepted)
  end

  SIMD::Kernel::Compiler.compile :exclude_range_generated, :sse2 do
    values = load(:input)
    first = between(values, :low_a, :high_a)
    second = between(values, :low_b, :high_b)
    accepted = mask_and_not(first, second)
    result = choose(accepted, :yes, :no)
    store(:dst, result)
    first_match(accepted)
  end
end

module SIMD::X86::AVX2
  SIMD::Kernel::Compiler.compile :classify_select_generated, :avx2 do
    values = load(:input)
    first = between(values, :low_a, :high_a)
    second = between(values, :low_b, :high_b)
    accepted = mask_or(first, second)
    result = choose(accepted, :yes, :no)
    store(:dst, result)
    first_match(accepted)
  end

  SIMD::Kernel::Compiler.compile :exclude_range_generated, :avx2 do
    values = load(:input)
    first = between(values, :low_a, :high_a)
    second = between(values, :low_b, :high_b)
    accepted = mask_and_not(first, second)
    result = choose(accepted, :yes, :no)
    store(:dst, result)
    first_match(accepted)
  end
end
