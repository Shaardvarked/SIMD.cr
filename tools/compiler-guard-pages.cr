# Protected-page checks of the compiler's generated kernels (float operations/reductions,
# conversions, AVX-512 masked tails, FMA, Int8/VNNI dot, mixed-width loads and
# narrowing stores, popcount/lookup64/float rounding, multi-output stores,
# load_lane, store_lanes, and rsqrt_float).
# Production code is Crystal and inline asm; this is a development-only runner.
require "../src/SIMD"
require "../src/SIMD/compiler"
require "./guards/kernels"
require "./guards/arena"
require "./guards/runner"

{% if flag?(:linux) && flag?(:x86_64) %}
  if ARGV == ["--negative-read"]
    Guard::Compiler.must_fault(:read)
  elsif ARGV == ["--negative-left"]
    Guard::Compiler.must_fault(:left)
  elsif ARGV == ["--negative-write"]
    Guard::Compiler.must_fault(:write)
  elsif ARGV.empty?
    Guard::Compiler.run
  else
    abort "Usage: compiler-guard-pages [--negative-read | --negative-left | --negative-write]"
  end
{% else %}
  abort "Compiler guarded memory checks require Linux/x86-64"
{% end %}
