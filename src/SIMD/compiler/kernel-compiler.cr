# Experimental, opt-in 8- to 64-bit (signed and unsigned) integer vector/mask graph compiler
# (Float32/Float64 graphs: floating-point-kernel-compiler.cr). All IR and register state is
# macro-local. A direct native kernel has one inline asm region and scalar
# code. With `scalar_only: true` the scalar projection handles the entire input.
# `compile_family` generates a checked dispatcher and helpers for the scalar
# projection, applicable ISA tiers and optional extensions.
module SIMD::Kernel::Compiler
  # The `compile` macro is one macro split by phase into the ordered fragments
  # below (src/SIMD/compiler/kernel-compiler/*.crfrag). They are read and joined here
  # while Crystal reads this file, before the macro is defined, so Crystal
  # sees one macro, character for character the same as one file would give.
  # A fragment is not Crystal on its own: it may open a `{% for %}` or an
  # `{% if %}` that a later one closes. Add a fragment by adding its name
  # here, in order; `node tools/kernel-compiler-fragments.mjs --check`
  # checks this list against the directory, and `--join` writes the joined
  # file for reading or diffing.
  # The ops that end a graph: stores, then at most one final reduction.
  # Both macros read these lists (compile_family adds the float ops);
  # nothing reads them at run time.

  # :nodoc:
  STORE_OPS = %w(store store_packed store_trunc store_sat store_lanes)

  # :nodoc:
  TERMINAL_OPS = %w(first_match count_match any_match all_match sum_wrap sum_widen dot_widen min_reduce max_reduce)

  {% unless @type.has_constant?("RESERVED_PARAM_NAMES") %}
    # :nodoc:
    RESERVED_PARAM_NAMES = %w(
      abstract alias alignof annotation as asm begin break case class def do else elsif end ensure
      enum extend false for fun if in include instance_alignof instance_sizeof lib macro module next nil
      of offsetof out pointerof private protected require rescue return select self sizeof struct
      super then true type typeof uninitialized union unless until verbatim when while with yield
    )
  {% end %}

  {{ %w(
       10-options 15-desugar 18-scan 20-operation-tables 30-parse-operations 31-parse-arguments 32-parse-CSE
       35-linear-fold 40-liveness 50-hoist-invariants 52-pressure-estimate 54-allocate-fixed
       60-lower-setup 61-lower-NEON 62-lower-x86-vector 62b-lower-x86-bit-operations 63-lower-x86-compare-mask
       64-lower-x86-outputs 65-lower-x86-dot-sum 66-lower-finish 70-region-setup-tail
       72-region-loops 74-region-folds
       75-EVEX 80-operands 90-method
     ).map { |part| read_file("#{__DIR__}/kernel-compiler/#{part.id}.crfrag") }.join("").id }}
end
