# Float32/Float64 graphs for the opt-in generated compiler.
#
# A float graph loads Float32 or Float64 slices, combines them with
# element-wise operations, and ends in exactly one output: a store, a
# sum_float(v), a dot_float(a, b), or a count_match, any_match, first_match
# or all_match of a mask. `compile`
# and `compile_family` route Float32/Float64 element types here; the integer
# pipeline is untouched.
#
# Graphs may also use div_float, min_float, max_float, sqrt_float, abs_float,
# neg_float, the six comparisons cmp_{lt,le,gt,ge,eq,ne}_float producing
# masks, mask_and, mask_or, mask_not, choose(mask, yes, no), count_match and
# scalar parameters (any other declared name of the element type, read as a
# symbol and broadcast once before the loop). Every operation is exact in
# IEEE arithmetic (no approximate reciprocal, and no fused multiply-add
# except mul_add_float, mul_sub_float and neg_mul_add_float, written out or
# contracted from a * b +/- c under `fuse_fma: true`, which the scalar
# projection fuses too), so every backend returns the same bits, NaN
# payloads aside.
# rsqrt_float(x) is 1.0 / sqrt_float(x): the square root and the
# divide each rounded, never the rsqrtps or vrsqrt14 estimate.
# min_float(a, b) is `a < b ? a : b` and max_float(a, b) is `a > b ? a : b`
# (minps/maxps semantics: the second operand when either is NaN or both are
# zeros), so neither is commutative.
#
# Summation order is part of the contract, so every backend returns the same
# bits. Element i is added to partial sum p[i % B], where B is 128 bytes of
# elements (32 Float32 or 16 Float64), in increasing i; the B partial sums
# are then folded pairwise, p[j] += p[j + h] for h = B/2, B/4, ..., 1, and
# p[0] is the result. A dot product multiplies each pair, rounds the
# product, and sums the products the same way: no fused multiply-add. The
# vector kernels hold the partial sums in two AVX-512, four AVX2 or eight
# SSE2 or NEON accumulators (or in memory when the graph needs more
# registers) and handle whole 128-byte blocks; an AVX-512 kernel also adds
# the remaining elements in one masked block unless `masked_tail:` says
# otherwise. Any other remaining elements, and the fold, are Crystal code
# shared with the Scalar projection. The result is not the left-to-right
# sum, and NaN payloads may differ between backends.
module SIMD::KernelCompiler
  {% unless @type.has_constant?("RESERVED_PARAM_NAMES") %}
    # :nodoc:
    RESERVED_PARAM_NAMES = %w(
      abstract alias alignof annotation as asm begin break case class def do else elsif end ensure
      enum extend false for fun if in include instance_alignof instance_sizeof lib macro module next nil
      of offsetof out pointerof private protected require rescue return select self sizeof struct
      super then true type typeof uninitialized union unless until verbatim when while with yield
    )
  {% end %}

  # The `compile_float` macro is split by phase into the ordered fragments
  # below (src/simd/compiler/float_kernel_compiler/*.crfrag), joined here before the
  # macro is defined, exactly as in kernel_compiler.cr.
  {{ %w(
       10_options 15_desugar 20_parse 30_liveness 40_registers 45_lower_ops 48_lower_outputs
       50_region_tail 60_method
     ).map { |part| part == "15_desugar" ? read_file("#{__DIR__}/kernel_compiler/15_desugar.crfrag") : read_file("#{__DIR__}/float_kernel_compiler/#{part.id}.crfrag") }.join("").id }}
end

# round_float's scalar projection (and the scalar tail of every float
# kernel that rounds) rounds to nearest, ties to even, whatever the caller's
# rounding mode. Float#round_even calls rint, which follows the current mode
# (fesetround, MXCSR), and llvm.roundeven becomes a roundevenf call that
# Windows' C runtime lacks. Below 2^23 (2^52) the projection truncates with
# cvttss2si/cvttsd2si, which ignores the mode, steps away from zero when the
# exact remainder is over one half or is one half with an odd quotient, and
# takes the sign from x (so -0.3 gives -0.0). NaN, infinities and larger
# values are already integers.

# :nodoc:
module SIMD::FloatRoundEven
  {% for entry in [{Float32, Int32, 8388608.0}, {Float64, Int64, 4503599627370496.0}] %}
    @[AlwaysInline]
    def self.call(x : {{entry[0]}}) : {{entry[0]}}
      return x unless x.abs < {{entry[0]}}.new({{entry[2]}})
      i = x.to_{{entry[1] == Int32 ? "i32".id : "i64".id}}!
      d = (x - i.to_{{entry[0] == Float32 ? "f32".id : "f64".id}}).abs
      half = {{entry[0]}}.new(0.5)
      # Branch-free: up is 0 or 1, and sign is -1 or 1 from x's sign bit.
      up = (d > half ? 1 : 0) | (d == half ? i & 1 : 0)
      sign = (x.unsafe_as({{entry[1]}}) >> {{entry[1] == Int32 ? 31 : 63}}) | 1
      i = i &+ up &* sign
      ::Math.copysign(i.to_{{entry[0] == Float32 ? "f32".id : "f64".id}}, x)
    end
  {% end %}
end
