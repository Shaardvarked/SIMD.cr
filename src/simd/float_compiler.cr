# Granular opt-in float kernel compiler entrypoint (`SIMD::KernelCompiler.compile_float`).
# Avoids parsing the integer kernel compiler fragments when only float kernels are needed.
require "./core"
{% if flag?(:x86_64) || flag?(:aarch64) %}
  require "./runtime/family_validation"
  require "./compiler/float_kernel_compiler"
{% end %}
