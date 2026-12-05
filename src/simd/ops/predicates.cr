module SIMD::Scalar
  {% for type in [Int32, UInt32] %}
    def self.equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dst.size.times { |i| dst[i] = a[i] == b[i] ? {{type}}.new!(-1) : {{type}}.zero }
    end
  {% end %}
  {% for type in [UInt8, Int32, UInt32] %}
    def self.greater_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dst.size.times { |i| dst[i] = a[i] > b[i] ? {{type}}.new!(-1) : {{type}}.zero }
    end
  {% end %}
end

module SIMD
  define_numeric_operation equal_mask, Int32, 4
  define_numeric_operation equal_mask, UInt32, 4
  define_numeric_operation greater_mask, UInt8, 16
  define_numeric_operation greater_mask, Int32, 4
  define_numeric_operation greater_mask, UInt32, 4

  # Derived relations deliberately reuse verified full-lane predicates. Inverse
  # forms take a second in-place pass, not an allocated intermediate mask.
  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
    def self.less_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      greater_mask(dst, b, a, backend: backend)
    end
    def self.not_equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      {% if flag?(:x86_64) %}
        # The 256-bit path fuses comparison and inversion into one traversal.
        # Other backends retain the audited composition until separately tuned.
        if CPU.resolve(backend, dst.size, sizeof({{type}}) == 1 ? 16 : sizeof({{type}}) == 2 ? 8 : 4).avx2?
          validate_numeric!(dst, a, b)
          return X86::AVX2.not_equal_mask(dst, a, b)
        end
      {% elsif flag?(:aarch64) %}
        if CPU.resolve(backend, dst.size, sizeof({{type}}) == 1 ? 16 : sizeof({{type}}) == 2 ? 8 : 4).neon?
          validate_numeric!(dst, a, b)
          return ARM::NEON.not_equal_mask(dst, a, b)
        end
      {% end %}
      equal_mask(dst, a, b, backend: backend)
      bit_not(dst, dst, backend: backend)
    end
    def self.less_equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      {% if flag?(:x86_64) %}
        if CPU.resolve(backend, dst.size, sizeof({{type}}) == 1 ? 16 : sizeof({{type}}) == 2 ? 8 : 4).avx2?
          validate_numeric!(dst, a, b)
          return X86::AVX2.less_equal_mask(dst, a, b)
        end
      {% elsif flag?(:aarch64) %}
        if CPU.resolve(backend, dst.size, sizeof({{type}}) == 1 ? 16 : sizeof({{type}}) == 2 ? 8 : 4).neon?
          validate_numeric!(dst, a, b)
          return ARM::NEON.less_equal_mask(dst, a, b)
        end
      {% end %}
      greater_mask(dst, a, b, backend: backend)
      bit_not(dst, dst, backend: backend)
    end
    def self.greater_equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      less_equal_mask(dst, b, a, backend: backend)
    end
  {% end %}
end
