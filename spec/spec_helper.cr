require "spec"
require "../src/simd"

# Nested compile probes assert x86-64 compiler diagnostics. Off x86-64 they
# cross-target x86-64 Linux (every caller passes --no-codegen), so the same
# assertions run on every host instead of stopping at the x86-64 guard. A
# caller that names its own --target keeps it.
module CompileProbe
  X86_TARGET = ["--target", "x86_64-unknown-linux-gnu"]

  def self.args(args : Array(String)) : Array(String)
    {% if flag?(:x86_64) %}
      args
    {% else %}
      args.includes?("--target") ? args : args + X86_TARGET
    {% end %}
  end

  # Environment for a nested `crystal build` of a program written to a temp
  # directory: CRYSTAL_PATH resolves `require "simd"` to this checkout's
  # `src/`, so the probe does not depend on a `lib/simd` symlink, which a
  # fresh clone (and CI) does not have. Joined with the platform's path
  # delimiter (";" on Windows).
  def self.crystal_path_env : Hash(String, String)
    @@crystal_path_env ||= begin
      base = `crystal env CRYSTAL_PATH`.strip
      {"CRYSTAL_PATH" => "#{File.expand_path("../src", __DIR__)}#{Process::PATH_DELIMITER}#{base}"}
    end
  end
end

# Fixed-seed generation makes reproductions stable across debug/release builds.
module Fixture
  def self.bytes(n : Int, seed = 0x13572468_u32) : Bytes
    state = seed
    Bytes.new(n) do
      state = state &* 1664525_u32 &+ 1013904223_u32
      (state >> 24).to_u8
    end
  end

  def self.floats(n : Int, offset = 0) : Slice(Float32)
    Slice(Float32).new(n) { |i| (((i * 31 + offset) % 307) - 153).to_f32 / 19.0_f32 }
  end
end

# Every explicit backend this CPU/OS accepts, in tier order: `Scalar`, then
# `SSE2`, `SSE41`, `AVX2` and `AVX512` on x86-64, or `NEON` and `SVE` on
# AArch64 (docs/PLAN.md D7, D12). Specs that cover every backend iterate
# `[SIMD::Backend::Auto] + explicit_backends`. Until a domain's dispatcher
# converts to per-call tiers, its `SSE41`, `AVX512` and `SVE` requests run
# the `SSE2`, `AVX2` and `NEON` family kernels again.
def explicit_backends : Array(SIMD::Backend)
  [
    SIMD::Backend::Scalar,
    SIMD::Backend::SSE2,
    SIMD::Backend::SSE41,
    SIMD::Backend::AVX2,
    SIMD::Backend::AVX512,
    SIMD::Backend::NEON,
    SIMD::Backend::SVE,
  ].select { |backend| SIMD::CPU.supported?(backend) }
end
