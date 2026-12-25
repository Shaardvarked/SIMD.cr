# Load SIMD::Kernel::Compiler.compile for integer graphs on x86-64 and AArch64.
# For float graphs through `compile`, require "SIMD/compiler" instead.
require "./core"
{% if flag?(:x86_64) || flag?(:aarch64) %}
  require "./runtime/family-validation"
  require "./compiler/kernel-compiler"
{% end %}
