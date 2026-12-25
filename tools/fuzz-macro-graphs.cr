# Single-build seeded macro-graph fuzzer for SIMD.
# Compiles 80 integer and float DAGs once and compares Auto against Scalar.
# CPU features gate SSE2, AVX2 and the direct :sse41 and :avx512 variants
# (masked_tail: 1 / false). Checks use seeded inputs at lengths 0..131,
# 1025, 4097 and 8193. Float comparisons are bit-exact except that NaNs
# compare equal to each other.
#
# Usage:
#   crystal run --release tools/fuzz-macro-graphs.cr [-- --seed N]
#   SIMD_TEST_HIGH_REGISTERS=1 crystal run tools/fuzz-macro-graphs.cr
require "../src/SIMD/compiler"
require "./fuzz/integer-graphs"
require "./fuzz/floating-point-graphs"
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
    abort "Usage: fuzz-macro-graphs.cr [--seed N]"
  end
  i += 1
end

runner = Fuzz::Graphs::Runner.new(seed)
runner.run_all
puts "FUZZ PASS: 80 graphs, seed=#{seed}, #{runner.checks} checks, #{runner.mismatches} mismatches"
