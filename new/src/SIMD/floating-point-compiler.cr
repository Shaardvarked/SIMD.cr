# Load SIMD::Kernel::Compiler.compile_float on x86-64 and AArch64.
# Only the shared desugaring fragment comes from the integer compiler.
require "./core"
{% if flag?(:x86_64) || flag?(:aarch64) %}
  require "./runtime/family-validation"
  require "./runtime/half-precision"
  require "./compiler/floating-point-kernel-compiler"
{% end %}
