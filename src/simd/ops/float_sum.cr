# Deterministic floating-point sums (`SIMD.sum`). Element `i` is added to
# partial sum `p[i % B]` in increasing `i`, where `B` is 128 bytes of
# elements (32 `Float32`, 16 `Float64`), and the partials are then folded
# pairwise, `p[j] = p[j] + p[j + h]` for `h = B/2, B/4, ..., 1`, giving
# `p[0]`. Every backend follows this order, so the result is the same on every
# backend and CPU, NaN payloads aside, and equals the compiler's `sum_float`
# (docs/OPS.md). It is not the left-to-right sum.
#
# The vector kernels add whole blocks with the partials in registers and
# store them; the elements after the last block and the fold are this file's
# Crystal, shared by every backend.

# :nodoc:
module SIMD::FloatSum
  {% for type, lanes in {Float32 => 32, Float64 => 16} %}
    # Adds one block, `src[0, {{lanes}}]`, to the partials.
    @[AlwaysInline]
    def self.add_block(partials : Pointer({{type}}), src : Pointer({{type}})) : Nil
      {% for k in 0...lanes %}
        partials[{{k}}] = partials[{{k}}] + src[{{k}}]
      {% end %}
    end

    # Adds `src[done...n]`, fewer than one block, to the partials, then folds
    # them. `done` is a whole number of blocks, so element `done + k` goes to
    # partial `k`.
    def self.finish(src : Pointer({{type}}), n : Int32, done : Int32, partials : Pointer({{type}})) : {{type}}
      tail = src + done
      k = 0
      while k < n - done
        partials[k] = partials[k] + tail[k]
        k += 1
      end
      {% h = lanes // 2 %}
      {% for level in 0...6 %}
        {% if h > 0 %}
          {% for j in 0...h %}
            partials[{{j}}] = partials[{{j}}] + partials[{{j + h}}]
          {% end %}
          {% h = h // 2 %}
        {% end %}
      {% end %}
      partials[0]
    end
  {% end %}
end

module SIMD::Scalar
  {% for type, lanes in {Float32 => 32, Float64 => 16} %}
    def self.sum(input : Slice({{type}})) : {{type}}
      partials = StaticArray({{type}}, {{lanes}}).new({{type}}.zero)
      src = input.to_unsafe
      done = 0
      while done <= input.size - {{lanes}}
        FloatSum.add_block(partials.to_unsafe, src + done)
        done += {{lanes}}
      end
      FloatSum.finish(src, input.size, done, partials.to_unsafe)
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
    # the compiler's `sum_float`; the result can differ from a left-to-right
    # sum, and is usually closer to the exact one.
    #
    # `Auto` runs Scalar below {{lanes // 2}} elements, AVX2 from {{lanes}},
    # and otherwise SSE2 or NEON. `AVX512` runs AVX2's kernel: each partial
    # is one chain of additions, so wider registers would not help.
    def self.sum(input : Slice({{type}}), *, backend : Backend = Backend::Auto) : {{type}}
      selected = CPU.resolve(backend, input.size, {{lanes // 2}})
      trace_resolved("SIMD.sum", input.size, backend, selected) if CPU.trace?
      return Scalar.sum(input) if selected.scalar?
      partials = StaticArray({{type}}, {{lanes}}).new({{type}}.zero)
      src = input.to_unsafe
      limit = (input.size & ~{{lanes - 1}}).to_i64
      if limit > 0
        {% if flag?(:x86_64) %}
          if selected.avx2?
            X86::AVX2.sum_blocks_avx2(src, limit, partials.to_unsafe)
          else
            X86::SSE2.sum_blocks_sse2(src, limit, partials.to_unsafe)
          end
        {% elsif flag?(:aarch64) %}
          ARM::NEON.sum_blocks_neon(src, limit, partials.to_unsafe)
        {% else %}
          return Scalar.sum(input)
        {% end %}
      end
      FloatSum.finish(src, input.size, limit.to_i32, partials.to_unsafe)
    end
  {% end %}
end
