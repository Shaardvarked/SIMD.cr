require "spec"
require "../src/SIMD"

# Nested compile probes assert x86-64 compiler diagnostics. Off x86-64 they
# cross-target x86-64 Linux (every caller passes --no-codegen), so the same
# assertions run on every host instead of stopping at the x86-64 guard. A
# caller that names its own --target keeps it.
module Test::Compilation
  X86_TARGET = ["--target", "x86_64-unknown-linux-gnu"]

  # Whether a nested build may target AArch64, which needs LLVM 16
  # (src/SIMD/core.cr). CI's Intel Mac runs the official macOS Crystal, on
  # LLVM 15, so its AArch64 cross-compiles are left to the other jobs.
  AARCH64_TARGET = {{ compare_versions(Crystal::LLVM_VERSION, "16.0.0") >= 0 }}

  def self.args(args : Array(String)) : Array(String)
    {% if flag?(:x86_64) %}
      args
    {% else %}
      args.includes?("--target") ? args : args + X86_TARGET
    {% end %}
  end

  # Environment for a nested `crystal build` of a program written to a temp
  # directory: CRYSTAL_PATH resolves `require "SIMD"` to this checkout's
  # `src/`, so the probe does not depend on a `lib/SIMD` symlink, which a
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
# `[SIMD::Backend::Auto] + explicit_backends`. The list is
# `SIMD.supported_backends`; the helper predates it listing every tier.
def explicit_backends : Array(SIMD::Backend)
  SIMD.supported_backends
end
