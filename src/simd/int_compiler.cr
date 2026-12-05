# Granular opt-in integer kernel compiler entrypoint (`SIMD::KernelCompiler.compile`).
# Avoids parsing the float kernel compiler fragments when only integer kernels are needed.
require "./core"
{% if flag?(:x86_64) || flag?(:aarch64) %}
  require "./runtime/family_validation"
  require "./compiler/kernel_compiler"
{% end %}
