# Opt-in test kernels. The two range lowerings have identical semantics.
# Explicit parameter declarations, including unused bound parameters, pin ABI.
{% if flag?(:x86_64) %}
{% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
  module {{target}}

    # The single-range select and packed outputs again, to compare the two lowerings.
    SIMD::Kernel::Compiler.compile :lowering_single_minmax, {{isa}},
      params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8, yes: Bytes, no: Bytes},
      range_lowering: :minmax do
      x = load(:input)
      accepted = between(x, :low, :high)
      selected = choose(accepted, :yes, :no)
      store(:dst, selected)
      first_match(accepted)
    end

    SIMD::Kernel::Compiler.compile :lowering_packed_minmax, {{isa}},
      params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8},
      range_lowering: :minmax do
      x = load(:input)
      accepted = between(x, :low, :high)
      store_packed(:dst, accepted)
      first_match(accepted)
    end

    SIMD::Kernel::Compiler.compile :lowering_union_minmax, {{isa}},
      params: {dst: Bytes, input: Bytes, low_a: UInt8, high_a: UInt8, low_b: UInt8, high_b: UInt8, unused: UInt8, yes: Bytes, no: Bytes},
      range_lowering: :minmax do
      x = load(:input)
      a = between(x, :low_a, :high_a)
      b = between(x, :low_b, :high_b)
      result = mask_or(a, b)
      selected = choose(result, :yes, :no)
      store(:dst, selected)
      first_match(result)
    end

    SIMD::Kernel::Compiler.compile :lowering_union_reordered, {{isa}},
      params: {dst: Bytes, input: Bytes, low_a: UInt8, high_a: UInt8, low_b: UInt8, high_b: UInt8, unused: UInt8, yes: Bytes, no: Bytes},
      range_lowering: :minmax do
      x = load(:input)
      b = between(x, :low_b, :high_b)
      a = between(x, :low_a, :high_a)
      result = mask_or(a, b)
      selected = choose(result, :yes, :no)
      store(:dst, selected)
      first_match(result)
    end

    SIMD::Kernel::Compiler.compile :lowering_union_saturating, {{isa}},
      params: {dst: Bytes, input: Bytes, low_a: UInt8, high_a: UInt8, low_b: UInt8, high_b: UInt8, unused: UInt8, yes: Bytes, no: Bytes} do
      x = load(:input)
      a = between(x, :low_a, :high_a)
      b = between(x, :low_b, :high_b)
      result = mask_or(a, b)
      selected = choose(result, :yes, :no)
      store(:dst, selected)
      first_match(result)
    end

    SIMD::Kernel::Compiler.compile :lowering_exclude_minmax, {{isa}},
      params: {dst: Bytes, input: Bytes, low_a: UInt8, high_a: UInt8, low_b: UInt8, high_b: UInt8, yes: Bytes, no: Bytes},
      range_lowering: :minmax do
      x = load(:input)
      a = between(x, :low_a, :high_a)
      b = between(x, :low_b, :high_b)
      result = mask_and_not(a, b)
      selected = choose(result, :yes, :no)
      store(:dst, selected)
      first_match(result)
    end

    SIMD::Kernel::Compiler.compile :lowering_mask_xor, {{isa}},
      params: {dst: Bytes, input: Bytes, low_a: UInt8, high_a: UInt8, low_b: UInt8, high_b: UInt8, yes: Bytes, no: Bytes},
      range_lowering: :minmax do
      x = load(:input)
      a = between(x, :low_a, :high_a)
      b = between(x, :low_b, :high_b)
      result = mask_xor(a, b)
      selected = choose(result, :yes, :no)
      store(:dst, selected)
      first_match(result)
    end

    SIMD::Kernel::Compiler.compile :lowering_mask_and, {{isa}},
      params: {dst: Bytes, input: Bytes, low_a: UInt8, high_a: UInt8, low_b: UInt8, high_b: UInt8, yes: Bytes, no: Bytes},
      range_lowering: :minmax do
      x = load(:input)
      a = between(x, :low_a, :high_a)
      b = between(x, :low_b, :high_b)
      result = mask_and(a, b)
      selected = choose(result, :yes, :no)
      store(:dst, selected)
      first_match(result)
    end

    SIMD::Kernel::Compiler.compile :lowering_same_xor, {{isa}},
      params: {dst: Bytes, input: Bytes, low_a: UInt8, high_a: UInt8, yes: Bytes, no: Bytes},
      range_lowering: :minmax do
      x = load(:input)
      a = between(x, :low_a, :high_a)
      result = mask_xor(a, a)
      selected = choose(result, :yes, :no)
      store(:dst, selected)
      first_match(result)
    end

    SIMD::Kernel::Compiler.compile :lowering_dead, {{isa}},
      params: {dst: Bytes, input: Bytes, low_a: UInt8, high_a: UInt8, low_b: UInt8, high_b: UInt8, yes: Bytes, no: Bytes},
      range_lowering: :minmax do
      x = load(:input)
      unused = between(x, :low_b, :high_b)
      a = between(x, :low_a, :high_a)
      selected = choose(a, :yes, :no)
      store(:dst, selected)
      first_match(a)
    end
  end
{% end %}
{% end %}
