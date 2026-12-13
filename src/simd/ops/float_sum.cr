# Deterministic floating-point sums (`SIMD.sum`). Element `i` is added to
# partial sum `p[i % B]` in increasing `i`, where `B` is 128 bytes of
# elements (32 `Float32`, 16 `Float64`), and the partials are then folded
# pairwise, `p[j] = p[j] + p[j + h]` for `h = B/2, B/4, ..., 1`, giving
# `p[0]`. Every backend follows this order, so the result is the same on every
# backend and CPU, NaN payloads aside, and equals the compiler's `sum_float`
# (docs/OPS.md). It is not the left-to-right sum.
#
# Each vector kernel keeps the partials in registers, adds the elements after
# the last whole block as one more block padded with +0.0 (AVX2 with masked
# loads; SSE2 and NEON from a copy), and folds in registers. Padding is exact:
# a partial starts at +0.0 and so can never be -0.0 (a sum rounds to -0.0
# only from two -0.0, or when rounding toward negative infinity, where adding
# +0.0 keeps -0.0), and adding +0.0 to anything else returns it unchanged.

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
    # The order is fixed: element `i` goes to partial sum `i % {{lanes}}`
    # (128 bytes of elements), and the partials are folded pairwise. Every
    # backend and CPU returns the same bits, NaN payloads aside, the same as
    # the compiler's `sum_float`. The result can differ from the
    # left-to-right sum, and is usually closer to the exact one.
    #
    # `Auto` runs AVX2 from two elements, and otherwise SSE2 or NEON, from
    # one. `AVX512` runs AVX2's kernel: each partial is one chain of
    # additions, so wider registers would not make it faster.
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
