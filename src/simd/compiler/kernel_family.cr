# Explicit, checked opt-in wrapper for one normalized SIMD graph. The native
# methods remain direct, caller-validated kernels; scalar_only compiles the
# same normalized IR's scalar projection for the entire input length.
require "../runtime/family_validation"

module SIMD::KernelCompiler
  # :nodoc:
  SUPPORTED_ELEMENT_TYPES = %w(UInt8 Int8 UInt16 Int16 UInt32 Int32 UInt64 Int64 Float32 Float64)

  # The `compile_family` macro is split by phase into the ordered fragments
  # below (src/simd/compiler/kernel_family/*.crfrag, sharing 15_desugar from
  # src/simd/compiler/kernel_compiler/15_desugar.crfrag), joined here before the
  # macro is defined, exactly as in kernel_compiler.cr.
  {{ %w(
       10_options_infer 15_desugar 20_tier_detect 30_emit_dispatch
     ).map { |part| part == "15_desugar" ? read_file("#{__DIR__}/kernel_compiler/15_desugar.crfrag") : read_file("#{__DIR__}/kernel_family/#{part.id}.crfrag") }.join("").id }}
end
