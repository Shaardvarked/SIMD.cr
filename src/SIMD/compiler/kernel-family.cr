# Explicit, checked opt-in wrapper for one normalized SIMD graph. The native
# methods remain direct, caller-validated kernels; scalar_only compiles the
# same normalized IR's scalar projection for the entire input length.
require "../runtime/family-validation"

module SIMD::Kernel::Compiler
  # :nodoc:
  SUPPORTED_ELEMENT_TYPES = %w(UInt8 Int8 UInt16 Int16 UInt32 Int32 UInt64 Int64 Float32 Float64)

  # The `compile_family` macro is split by phase into the ordered fragments
  # below (src/SIMD/compiler/kernel-family/*.crfrag, sharing 15-desugar from
  # src/SIMD/compiler/kernel-compiler/15-desugar.crfrag), joined here before the
  # macro is defined, exactly as in kernel-compiler.cr.
  {{ %w(
       10-options-infer 15-desugar 20-tier-detect 30-emit-dispatch
     ).map { |part| part == "15-desugar" ? read_file("#{__DIR__}/kernel-compiler/15-desugar.crfrag") : read_file("#{__DIR__}/kernel-family/#{part.id}.crfrag") }.join("").id }}
end
