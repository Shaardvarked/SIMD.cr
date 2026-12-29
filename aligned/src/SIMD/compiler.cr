# Load all SIMD::Kernel::Compiler macros on x86-64 and AArch64.
# Other targets load only the core. The ready-made operations in
# `require "SIMD"` are independent of this entrypoint.
require "./integer-compiler"
require "./floating-point-compiler"
{% if flag?(:x86_64) || flag?(:aarch64) %}
  require "./compiler/kernel-family"
{% end %}
{% if flag?(:x86_64) %}
  require "./backends/x86/generated-composition"
{% end %}
