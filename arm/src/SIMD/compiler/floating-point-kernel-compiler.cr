# Float32/Float64 graphs for the opt-in generated compiler.
#
# A float graph computes in Float32 or Float64, converting other supported
# storage types on load. It ends in exactly one output, either a store,
# sum_float(v), dot_float(a, b), or a count_match, any_match, first_match
# or all_match of a mask. With `require "SIMD/compiler"`, `compile` and
# `compile_family` route Float32/Float64 element types here.
#
# Graphs may also use div_float, min_float, max_float, sqrt_float, abs_float,
# neg_float, the six comparisons cmp_{lt,le,gt,ge,eq,ne}_float producing
# masks, mask_and, mask_or, mask_not, choose(mask, yes, no), count_match and
# scalar parameters (any other declared name of the element type, read as a
# symbol and broadcast once before the loop).
#
# In the same default floating-point environment, backends agree bit for
# bit on non-NaN results, including signed zeros. General graph comparisons
# treat any two NaNs as equivalent. NaN signs and payloads can differ
# across backends even for the same mul_add_float inputs. The bitwise
# rules still apply. abs_float clears and neg_float flips only the sign bit.
# Only mul_add_float, mul_sub_float and neg_mul_add_float fuse a multiply
# and add or subtract. They round once even in the scalar projection,
# whether written explicitly or contracted from expressions such as
# `a * b + c` under `fuse_fma: true`.
# rsqrt_float(x) is 1.0 / sqrt_float(x): the square root and the
# divide each rounded, never the rsqrtps or vrsqrt14 estimate.
# min_float(a, b) is `a < b ? a : b` and max_float(a, b) is `a > b ? a : b`
# (minps/maxps semantics: the second operand when either is NaN or both are
# zeros), so neither is commutative.
#
# round_float rounds to nearest, ties to even, independently of the rounding
# mode. For store_round and store_sat, nearest-even conversion assumes the
# default floating-point environment. The x86 vector conversions use MXCSR,
# so directed rounding can disagree with the scalar integer conversions.
#
# Summation order is part of the contract. A 128-byte block has B lanes,
# B = 128 / sizeof(T) (32 for Float32 or 16 for Float64). Starting with
# positive zeros, add element i to p[i % B] in increasing i. Fold pairwise
# with p[j] += p[j + h] for 0 <= j < h and h = B/2, B/4, ..., 1. The result
# p[0] can differ from a left-to-right sum. dot_float rounds each product
# separately before summing in the same order.
#
# Vector kernels process whole blocks with two AVX-512, four AVX2 or eight
# SSE2 or NEON accumulators (or partials in memory under register pressure).
# By default, generated AVX-512 sums and dots mask any nonempty remainder
# in one block. `masked_tail: false` disables this and a positive integer
# sets the minimum remainder in elements. Interleaved Float32 graphs
# use a scalar remainder for every setting. The scalar projection supplies
# the loop for any unmasked remainder and all tiers share the Crystal fold.
module SIMD::Kernel::Compiler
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
  # below (src/SIMD/compiler/floating-point-kernel-compiler/*.crfrag plus
  # kernel-compiler/15-desugar.crfrag), joined here before the macro is
  # defined, exactly as in kernel-compiler.cr.
  {{ %w(
       10-options 15-desugar 20-parse 30-liveness 40-registers 42-lower-channels
       45-lower-operations 48-lower-outputs 50-region-tail 60-method
     ).map { |part| part == "15-desugar" ? read_file("#{__DIR__}/kernel-compiler/15-desugar.crfrag") : read_file("#{__DIR__}/floating-point-kernel-compiler/#{part.id}.crfrag") }.join("").id }}
end

# Scalar round_float and the scalar integer conversions in store_round
# and store_sat round to nearest, ties to even, whatever the caller's
# rounding mode. Float#round_even calls rint, which follows the current mode
# (fesetround, MXCSR), and llvm.roundeven becomes a roundevenf call that
# Windows' C runtime lacks. For magnitudes below 2^23 (Float32) or 2^52
# (Float64), the projection truncates toward zero (cvttss2si/cvttsd2si
# on x86), steps away from zero when the absolute remainder exceeds one
# half or equals one half with an odd quotient, and takes the sign from x
# (so -0.3 gives -0.0). Finite values at or above those magnitudes are
# already integral. NaNs and infinities pass through unchanged.

# :nodoc:
module SIMD::Kernel::Rounding
  {% for entry in [{Float32, Int32, 8388608.0}, {Float64, Int64, 4503599627370496.0}] %}
    @[AlwaysInline]
    def self.round_even(x : {{entry[0]}}) : {{entry[0]}}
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
