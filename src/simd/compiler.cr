# Explicit opt-in compiler surface. `require "simd"` does not parse or emit
# experimental kernels and retains its existing public API/compile footprint.
require "./int_compiler"
require "./float_compiler"
{% if flag?(:x86_64) || flag?(:aarch64) %}
  require "./compiler/kernel_family"
{% end %}
{% if flag?(:x86_64) %}
  require "./backends/x86/generated_composition"
{% end %}
