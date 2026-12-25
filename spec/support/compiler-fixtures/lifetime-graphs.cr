# Different outputs, fan-out and live destructive operands. These are test
# declarations, not alternative compiler implementations.
{% if flag?(:x86_64) %}
{% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
  module {{target}}
    SIMD::Kernel::Compiler.compile :ownership_lifetime, {{isa}} do
      x = load(:input)
      a = between(x, :low_a, :high_a)
      b = between(x, :low_b, :high_b)
      either = mask_or(a, b)
      retained = mask_and_not(either, b)
      y = load(:yes)
      n = load(:no)
      result = choose(retained, y, n)
      store(:dst, result)
      first_match(b)
    end

    SIMD::Kernel::Compiler.compile :ownership_packed_distinct, {{isa}} do
      x = load(:input)
      a = between(x, :low_a, :high_a)
      b = between(x, :low_b, :high_b)
      either = mask_or(a, b)
      store_packed(:dst, either)
      first_match(b)
    end

    SIMD::Kernel::Compiler.compile :ownership_identical_arms, {{isa}} do
      x = load(:input)
      same_x = load(:input)
      mask = between(same_x, :low, :high)
      unused = between(x, :unused_low, :unused_high)
      result = choose(mask, :yes, :yes)
      store(:dst, result)
      first_match(mask)
    end
  end
{% end %}
{% end %}
