# Protected-page checks of the compiler's generated kernels (float ops/reductions,
# conversions, AVX-512 masked tails, FMA, Int8/VNNI dot, mixed-width loads and
# narrowing stores, popcount/lookup64/float rounding, multi-output stores,
# load_lane, store_lanes, and rsqrt_float).
# Production code is Crystal and inline asm; this is a development-only runner.
require "../src/simd"
require "../src/simd/compiler"
require "./guards/kernels"
require "./guards/arena"
require "./guards/runner"

{% if flag?(:linux) && flag?(:x86_64) %}
  if ARGV == ["--negative-read"]
    R44R72Guard.must_fault(:read)
  elsif ARGV == ["--negative-left"]
    R44R72Guard.must_fault(:left)
  elsif ARGV == ["--negative-write"]
    R44R72Guard.must_fault(:write)
  elsif ARGV.empty?
    R44R72Guard.run
  else
    abort "Usage: compiler_guard_pages [--negative-read | --negative-left | --negative-write]"
  end
{% else %}
  abort "R44-R72 guarded memory checks require Linux/x86-64"
{% end %}
