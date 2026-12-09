# Experimental, opt-in 8- to 64-bit (signed and unsigned) integer vector/mask graph compiler
# (Float32/Float64 graphs: float_kernel_compiler.cr). All IR and register state is
# macro-local; generated methods contain only scalar control flow and one asm.
module SIMD::KernelCompiler
  # The `compile` macro is one macro split by phase into the ordered fragments
  # below (src/simd/compiler/kernel_compiler/*.crfrag). They are read and joined here
  # while Crystal reads this file, before the macro is defined, so Crystal
  # sees one macro, character for character the same as one file would give.
  # A fragment is not Crystal on its own: it may open a `{% for %}` or an
  # `{% if %}` that a later one closes. Add a fragment by adding its name
  # here, in order; `node tools/kernel_compiler_fragments.mjs --check`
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
       10_options 15_desugar 18_scan 20_op_tables 30_parse_ops 31_parse_args 32_parse_cse
       35_linear_fold 40_liveness 50_hoist_invariants 52_pressure_est 54_alloc_fixed
       60_lower_setup 61_lower_neon 62_lower_x86_vector 62b_lower_x86_bitops 63_lower_x86_compare_mask
       64_lower_x86_outputs 65_lower_x86_dot_sum 66_lower_finish 70_region_setup_tail
       72_region_loops 74_region_folds
       75_evex 80_operands 90_method
     ).map { |part| read_file("#{__DIR__}/kernel_compiler/#{part.id}.crfrag") }.join("").id }}
end
