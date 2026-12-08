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

  # :nodoc: Whether not_equal_mask and less_equal_mask run their fused
  # kernel for `selected`. The 256-bit x86-64 path and NEON fuse comparison
  # and inversion into one traversal. Other backends retain the audited
  # composition of two passes until separately tuned.
  @[AlwaysInline]
  private def self.fused_mask?(selected : Backend) : Bool
    {% if flag?(:x86_64) %}
      selected.avx2?
    {% elsif flag?(:aarch64) %}
      selected.neon?
    {% else %}
      false
    {% end %}
  end

  # :nodoc: `trace_resolve` for not_equal_mask and less_equal_mask: the
  # fused kernel's family where `fused_mask?` holds, else `scalar`. The two
  # passes report their own kernels; this selection point runs none.
  @[NoInline]
  private def self.trace_fused_mask(op : String, n : Int32, backend : Backend, minimum : Int32) : Nil
    selected = CPU.resolve(backend, n, minimum)
    trace_resolved(op, n, backend, fused_mask?(selected) ? selected : Backend::Scalar)
  end

  # Derived relations deliberately reuse verified full-lane predicates. Inverse
  # forms take a second in-place pass, not an allocated intermediate mask.
  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
    def self.less_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      greater_mask(dst, b, a, backend: backend)
    end

    def self.not_equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      lanes = sizeof({{type}}) == 1 ? 16 : sizeof({{type}}) == 2 ? 8 : 4
      # Length and backend checks here, as before; the selection follows the trace.
      CPU.resolve(backend, dst.size, lanes)
      validate_numeric!(dst, a, b)
      trace_fused_mask("SIMD.not_equal_mask", dst.size, backend, lanes) if CPU.trace?
      selected = CPU.resolve(backend, dst.size, lanes)
      {% if flag?(:x86_64) %}
        return X86::AVX2.not_equal_mask(dst, a, b) if fused_mask?(selected)
      {% elsif flag?(:aarch64) %}
        return ARM::NEON.not_equal_mask(dst, a, b) if fused_mask?(selected)
      {% end %}
      equal_mask(dst, a, b, backend: backend)
      bit_not(dst, dst, backend: backend)
    end

    def self.less_equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      lanes = sizeof({{type}}) == 1 ? 16 : sizeof({{type}}) == 2 ? 8 : 4
      # Length and backend checks here, as before; the selection follows the trace.
      CPU.resolve(backend, dst.size, lanes)
      validate_numeric!(dst, a, b)
      trace_fused_mask("SIMD.less_equal_mask", dst.size, backend, lanes) if CPU.trace?
      selected = CPU.resolve(backend, dst.size, lanes)
      {% if flag?(:x86_64) %}
        return X86::AVX2.less_equal_mask(dst, a, b) if fused_mask?(selected)
      {% elsif flag?(:aarch64) %}
        return ARM::NEON.less_equal_mask(dst, a, b) if fused_mask?(selected)
      {% end %}
      greater_mask(dst, a, b, backend: backend)
      bit_not(dst, dst, backend: backend)
    end

    def self.greater_equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}}), *, backend : Backend = Backend::Auto) : Nil
      less_equal_mask(dst, b, a, backend: backend)
    end
  {% end %}
end
