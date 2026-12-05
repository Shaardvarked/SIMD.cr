# Single-build seeded macro-graph fuzzer for crystal-simd-native.
# Compiles 80 diverse integer and float DAGs once and verifies bit-exact parity
# of Auto, SSE2, AVX2, direct :sse41, and direct :avx512 (masked_tail: 1 / false)
# against Scalar across lengths 0..131 with randomized seeded input buffers.
#
# Usage:
#   crystal run --release tools/fuzz_macro_graphs.cr [-- --seed N]
#   SIMD_TEST_HIGH_REGISTERS=1 crystal run tools/fuzz_macro_graphs.cr
require "../src/simd/compiler"
require "./fuzz/int_graphs"
require "./fuzz/float_graphs"
require "./fuzz/runner"

seed = 42_u64
i = 0
while i < ARGV.size
  case ARGV[i]
  when "--seed"
    i += 1
    abort "Missing value for --seed" if i >= ARGV.size
    seed = ARGV[i].to_u64
  else
    abort "Usage: fuzz_macro_graphs.cr [--seed N]"
  end
  i += 1
end

runner = FuzzMacroGraphs::Runner.new(seed)
runner.run_all
puts "FUZZ PASS: 80 graphs, seed=#{seed}, #{runner.checks} checks, #{runner.mismatches} mismatches"
