# Deterministic floating-point sums (`SIMD.sum`). A 128-byte block holds
# `B = 128 / sizeof(T)` lanes (32 for Float32, 16 for Float64). In increasing
# index order, add element `i` to partial sum `p[i % B]`. Fold the partials
# pairwise with `p[j] = p[j] + p[j + h]` for `0 <= j < h`, halving `h` from
# `B/2` down to 1. The result is `p[0]`. Every backend and the compiler's
# `sum_float` follow this order (docs/OPERATIONS.md).
#
# The vector kernels here accumulate and fold in registers. They pad a
# partial final block with +0.0 using masked loads on AVX2 or a copy on
# SSE2 and NEON. Explicit `AVX512` uses the AVX2 path here. The compiler's
# AVX-512 `sum_float` kernel masks any nonempty remainder by default.
# Partials start at +0.0 and cannot become -0.0 under default rounding.
# Rounding toward negative infinity can produce -0.0. In that mode,
# adding +0.0 preserves -0.0.

module SIMD::Scalar
  {% for type, lanes in {Float32 => 32, Float64 => 16} %}
    def self.sum(input : Slice({{type}})) : {{type}}
      partials = StaticArray({{type}}, {{lanes}}).new({{type}}.zero)
      input.size.times do |i|
        partials[i & {{lanes - 1}}] += SIMD::Unaligned.load(input.to_unsafe + i, {{type}})
      end
      h = {{lanes // 2}}
      while h > 0
        h.times { |j| partials[j] = partials[j] + partials[j + h] }
        h >>= 1
      end
      partials[0]
    end
  {% end %}
end

module SIMD
  {% for type, lanes in {Float32 => 32, Float64 => 16} %}
    # Returns the sum of `input`'s elements, `0.0` for an empty slice.
    #
    # Element `i` goes to partial sum `i % {{lanes}}` and the partials are
    # folded pairwise. Under the same default floating-point environment,
    # non-NaN results match bit for bit across backends and CPUs and agree
    # with the compiler's `sum_float`. NaN bits can vary. The result can
    # differ from the left-to-right sum and is usually closer to the exact one.
    #
    # `Auto` prefers AVX2 from two elements and can use SSE2 or NEON from
    # one, falling back to Scalar. Explicit `AVX512` uses AVX2's kernel.
    # Each partial is one chain of additions, so wider registers would
    # not make it faster.
    def self.sum(input : Slice({{type}}), *, backend : Backend = Backend::Auto) : {{type}}
      selected = CPU.resolve(backend, input.size, 1)
      trace_resolved("SIMD.sum", input.size, backend, selected) if CPU.trace?
      src = input.to_unsafe
      limit = (input.size & ~{{lanes - 1}}).to_i64
      rest = input.size.to_i64 - limit
      result = {{type}}.zero
      {% if flag?(:x86_64) %}
        if selected.avx2?
          X86::AVX2.sum_avx2(src, limit, rest, pointerof(result))
          return result
        end
      {% end %}
      return Scalar.sum(input) if selected.scalar?
      {% if flag?(:x86_64) || flag?(:aarch64) %}
        block = StaticArray({{type}}, {{lanes}}).new({{type}}.zero)
        tail = Pointer({{type}}).null
        if rest > 0
          block.to_unsafe.copy_from(src + limit, rest)
          tail = block.to_unsafe
        end
        {% if flag?(:x86_64) %}
          X86::SSE2.sum_sse2(src, limit, tail, pointerof(result))
        {% else %}
          ARM::NEON.sum_neon(src, limit, tail, pointerof(result))
        {% end %}
        result
      {% else %}
        Scalar.sum(input)
      {% end %}
    end
  {% end %}
end
