# These UInt16 graphs exercise the same SSA, register allocation and operand emission
# as the byte graphs. Bounds in params: order, not graph order, define the call ABI.
{% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
  module {{target}}
    SIMD::Kernel::Compiler.compile :u16_word_union, {{isa}},
      params: {dst: Slice(UInt16), input: Slice(UInt16), low_a: UInt16, high_a: UInt16,
               low_b: UInt16, high_b: UInt16, unused: UInt16, yes: Slice(UInt16), no: Slice(UInt16)},
      element_type: UInt16 do
      values = load(:input)
      a = between(values, :low_a, :high_a)
      b = between(values, :low_b, :high_b)
      accepted = mask_or(a, b)
      output = choose(accepted, :yes, :no)
      store(:dst, output)
      first_match(accepted)
    end

    SIMD::Kernel::Compiler.compile :u16_word_union_reordered, {{isa}},
      params: {dst: Slice(UInt16), input: Slice(UInt16), low_a: UInt16, high_a: UInt16,
               low_b: UInt16, high_b: UInt16, unused: UInt16, yes: Slice(UInt16), no: Slice(UInt16)},
      element_type: UInt16 do
      values = load(:input)
      dead = between(values, :low_a, :high_a)
      b = between(values, :low_b, :high_b)
      a = between(values, :low_a, :high_a)
      accepted = mask_or(b, a)
      output = choose(accepted, :yes, :no)
      store(:dst, output)
      first_match(accepted)
    end

    SIMD::Kernel::Compiler.compile :u16_word_arithmetic, {{isa}},
      params: {dst: Slice(UInt16), input: Slice(UInt16), low_a: UInt16, high_a: UInt16,
               low_b: UInt16, high_b: UInt16, unused: UInt16, yes: Slice(UInt16), no: Slice(UInt16)},
      element_type: UInt16 do
      values = load(:input)
      other = load(:yes)
      sum = add_wrap(values, other)
      a = between(sum, :low_a, :high_a)
      b = between(values, :low_b, :high_b)
      accepted = mask_and_not(a, b)
      output = choose(accepted, :yes, :no)
      store(:dst, output)
      first_match(accepted)
    end

    SIMD::Kernel::Compiler.compile :u16_word_and, {{isa}},
      params: {dst: Slice(UInt16), input: Slice(UInt16), low_a: UInt16, high_a: UInt16,
               low_b: UInt16, high_b: UInt16, yes: Slice(UInt16), no: Slice(UInt16)},
      element_type: UInt16 do
      values = load(:input)
      a = between(values, :low_a, :high_a)
      b = between(values, :low_b, :high_b)
      accepted = mask_and(a, b)
      output = choose(accepted, :yes, :no)
      store(:dst, output)
      first_match(accepted)
    end

    SIMD::Kernel::Compiler.compile :u16_word_xor, {{isa}},
      params: {dst: Slice(UInt16), input: Slice(UInt16), low_a: UInt16, high_a: UInt16,
               low_b: UInt16, high_b: UInt16, yes: Slice(UInt16), no: Slice(UInt16)},
      element_type: UInt16 do
      values = load(:input)
      a = between(values, :low_a, :high_a)
      b = between(values, :low_b, :high_b)
      accepted = mask_xor(a, b)
      output = choose(accepted, :yes, :no)
      store(:dst, output)
      first_match(accepted)
    end

    SIMD::Kernel::Compiler.compile :u16_byte_add, {{isa}},
      params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8, yes: Bytes, no: Bytes} do
      values = load(:input)
      other = load(:yes)
      sum = add_wrap(values, other)
      accepted = between(sum, :low, :high)
      output = choose(accepted, :yes, :no)
      store(:dst, output)
      first_match(accepted)
    end
  end
{% end %}
