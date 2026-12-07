# Core SIMD definitions, CPU feature detection, and buffer validation helpers.
# Required by `simd` and every standalone domain entrypoint (`simd/utf8`,
# `simd/json`, `simd/compress`, `simd/math`, `simd/compiler`, etc.).
module SIMD
  VERSION = "0.2.0"

  enum Backend
    Auto
    Scalar
    SSE2
    AVX2
    NEON
    # Exact-tier requests. They are appended so the four family values keep
    # their existing order; `family` maps each request onto the dispatch
    # family that carries it.
    SSE41
    AVX512
    # AArch64's second tier (docs/PLAN.md D12): SVE and SVE2 kernels, and
    # NEON's where an operation has none.
    SVE

    # The dispatch family whose kernels can run this backend: `SSE41` runs on
    # the SSE2 family, `AVX512` on the AVX2 family and `SVE` on the NEON
    # family, so a `case backend` dispatcher keeps working without a branch
    # per request. Identity for the family values.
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
  end

  # :nodoc:
  module ARM
  end
end

require "./runtime/cpu"
require "./runtime/validation"

module SIMD
  # Every backend is selectable explicitly to enable exhaustive differential
  # testing. Unsupported explicit selections raise, rather than risking SIGILL.
  def self.backend : Backend
    CPU.best
  end

  # The dispatch families this CPU/OS can run: `Scalar` plus whichever of
  # `SSE2`, `AVX2` and `NEON` it supports. The exact-tier requests `SSE41`,
  # `AVX512` and `SVE` are never listed, even where `CPU.supported?` accepts
  # them: a ready-made operation runs them on their family's kernels
  # (`Backend#family`), so differential tests iterating this list would only
  # repeat a family. Test an exact tier with `CPU.supported?`.
  def self.supported_backends : Array(Backend)
    [Backend::Scalar, Backend::SSE2, Backend::AVX2, Backend::NEON].select do |value|
      CPU.supported?(value)
    end
  end
end
