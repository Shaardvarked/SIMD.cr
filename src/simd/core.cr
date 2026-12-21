# Core SIMD definitions, CPU feature detection, and buffer validation helpers.
# Required by `simd` and every standalone domain entrypoint (`simd/utf8`,
# `simd/json`, `simd/compress`, `simd/math`, `simd/compiler`, etc.).

# AArch64 code may use anything LLVM 16 assembles, SME2 included. x86-64 has
# no LLVM floor: the official macOS Crystal, which bundles LLVM 15, still
# builds for Intel Macs.
{% if flag?(:aarch64) && compare_versions(Crystal::LLVM_VERSION, "16.0.0") < 0 %}
  {% raise "SIMD.cr needs LLVM 16 or later to build for AArch64; this Crystal uses LLVM #{Crystal::LLVM_VERSION.id}. The official macOS Crystal bundles LLVM 15; on Apple silicon use one built on a newer LLVM, such as Homebrew's `crystal`." %}
{% end %}

module SIMD
  VERSION = "0.3.0"

  enum Backend
    Auto
    Scalar
    SSE2
    AVX2
    NEON
    # Tiers 2 and 4 on x86-64. They are appended so the four family values
    # keep their existing order; `family` maps each onto the family that
    # carries its kernels.
    SSE41
    AVX512
    # AArch64's second tier (docs/PLAN.md D12): SVE and SVE2 kernels, and
    # NEON's where an operation has none.
    SVE

    # The kernel family that holds this backend's kernels: `SSE41` is in the
    # SSE2 family, `AVX512` in the AVX2 family and `SVE` in the NEON family.
    # Identity for `Auto`, `Scalar` and the family values. `CPU.resolve`
    # returns it for an explicit backend, and the dispatchers that call
    # `resolve` (the byte and numeric operations, and `compile_family`'s) branch on it.
    # The family only picks the branch: inside it, as in every other
    # operation, the kernels are capped at `CPU.tier` of the backend
    # requested, so `SSE41` runs SSSE3 and SSE4.1 kernels that `SSE2` does not.
    def family : Backend
      case self
      when .sse41?  then Backend::SSE2
      when .avx512? then Backend::AVX2
      when .sve?    then Backend::NEON
      else               self
      end
    end
  end

  # Scanner-facing ASCII byte classes. Non-ASCII bytes never match.
  enum ByteClass
    AsciiDigit
    AsciiHexDigit
    AsciiWhitespace
    AsciiIdentifierStart
    AsciiIdentifierContinue
  end

  # :nodoc:
  module Scalar
  end

  # :nodoc:
  module X86
    # LLVM does not see the cleanup inside inline asm. Its extra vzeroupper
    # can land between the final stack adjustment and ret on Win64, where
    # the OS expects a restricted epilog. Make the cleanup visible to LLVM
    # while the frame is intact. Keep the asm clobbers on every platform.
    {% if flag?(:win32) && flag?(:x86_64) %}
      lib LibAVX
        fun clear_upper = "llvm.x86.avx.vzeroupper" : Void
      end
    {% end %}

    macro finish_win64_avx
      {% if flag?(:win32) && flag?(:x86_64) %}
        SIMD::X86::LibAVX.clear_upper
      {% end %}
    end
  end

  # :nodoc:
  module ARM
  end

  # :nodoc: LLVM's `llvm.expect.i1`: `LibExpect.i1(test, false)` has LLVM
  # lay out the path where `test` is false as the one that falls through,
  # as for a kernel's test for the lengths that run its wide version.
  lib LibExpect
    fun i1 = "llvm.expect.i1"(value : Bool, expected : Bool) : Bool
  end
end

require "./runtime/cpu"
require "./runtime/validation"
require "./runtime/unaligned"

module SIMD
  # Every backend is selectable explicitly to enable exhaustive differential
  # testing. Unsupported explicit selections raise, rather than risking SIGILL.
  def self.backend : Backend
    CPU.best
  end

  # Every explicit backend this CPU/OS accepts (`CPU.supported?`), in tier
  # order: `Scalar`, then `SSE2`, `SSE41`, `AVX2` and `AVX512` on x86-64, or
  # `NEON` and `SVE` on AArch64. `Auto` is not listed. In every operation,
  # each runs the best kernel at or below its tier (`CPU.tier`) whose CPU
  # features are present, so a differential test that iterates this list
  # runs every tier the machine has.
  def self.supported_backends : Array(Backend)
    [
      Backend::Scalar,
      Backend::SSE2,
      Backend::SSE41,
      Backend::AVX2,
      Backend::AVX512,
      Backend::NEON,
      Backend::SVE,
    ].select { |value| CPU.supported?(value) }
  end
end
