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

  def self.supported_backends : Array(Backend)
    [Backend::Scalar, Backend::SSE2, Backend::AVX2, Backend::NEON].select do |value|
      CPU.supported?(value)
    end
  end
end
