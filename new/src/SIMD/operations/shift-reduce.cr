# Explicit vector-wide shift counts, rotations and widened sums.
# Count >= 32 yields zero on logical shifts, while rotations mask modulo 32.
module SIMD::Scalar
  def self.shift_left(dst : Slice(UInt32), input : Slice(UInt32), count : UInt32) : Nil
    return if dst.empty?
    if count >= 32_u32
      dst.fill(0_u32)
    else
      SIMD::Unaligned.transform(dst, input) { |x| x << count }
    end
  end

  def self.shift_right(dst : Slice(UInt32), input : Slice(UInt32), count : UInt32) : Nil
    return if dst.empty?
    if count >= 32_u32
      dst.fill(0_u32)
    else
      SIMD::Unaligned.transform(dst, input) { |x| x >> count }
    end
  end

  def self.rotate_left(dst : Slice(UInt32), input : Slice(UInt32), count : UInt32) : Nil
    return if dst.empty?
    amount = count & 31_u32
    if amount == 0_u32
      dst.copy_from(input) unless dst.to_unsafe == input.to_unsafe
    else
      inverse = 32_u32 - amount
      SIMD::Unaligned.transform(dst, input) { |x| (x << amount) | (x >> inverse) }
    end
  end

  # Arithmetic right shift: sign-extend for counts at or beyond lane width.
  def self.shift_right_arithmetic(dst : Slice(Int32), input : Slice(Int32), count : UInt32) : Nil
    return if dst.empty?
    if count >= 32_u32
      SIMD::Unaligned.transform(dst, input) { |x| x < 0 ? -1_i32 : 0_i32 }
    else
      SIMD::Unaligned.transform(dst, input) { |x| x >> count }
    end
  end

  def self.rotate_right(dst : Slice(UInt32), input : Slice(UInt32), count : UInt32) : Nil
    return if dst.empty?
    amount = count & 31_u32
    if amount == 0_u32
      dst.copy_from(input) unless dst.to_unsafe == input.to_unsafe
    else
      inverse = 32_u32 - amount
      SIMD::Unaligned.transform(dst, input) { |x| (x >> amount) | (x << inverse) }
    end
  end

  def self.sum_widened(input : Bytes) : UInt64
    sum = 0_u64
    input.each { |byte| sum += byte.to_u64 }
    sum
  end

  def self.sum_widened(input : Slice(Int16)) : Int64
    sum = 0_i64
    input.size.times { |i| sum += SIMD::Unaligned.load(input.to_unsafe + i, Int16).to_i64 }
    sum
  end
end

module SIMD
  private def self.validate_shift!(dst : Slice(UInt32), input : Slice(UInt32)) : Nil
    raise ArgumentError.new("length mismatch") unless dst.size == input.size
    validate_numeric_alias!(dst, input)
  end

  private def self.validate_shift!(dst : Slice(Int32), input : Slice(Int32)) : Nil
    raise ArgumentError.new("length mismatch") unless dst.size == input.size
    validate_numeric_alias!(dst, input)
  end

  # :nodoc: The constant shifts' selection. Scalar wins below 64 UInt32 lanes
  # on the measured short-buffer cases. Explicit requests bypass that cutoff.
  # Only the SSE2 and AVX2 families have vector kernels here.
  @[AlwaysInline]
  private def self.shift_resolve(backend : Backend, n : Int32) : Backend
    backend.auto? && n < 64 ? Backend::Scalar : CPU.resolve(backend, n, 4)
  end

  # :nodoc:
  macro shift_public(operation, element_type = UInt32)
    def self.{{operation.id}}(dst : Slice({{element_type}}), input : Slice({{element_type}}), count : UInt32, *, backend : Backend = Backend::Auto) : Nil
      selected = shift_resolve(backend, dst.size)
      validate_shift!(dst, input)
      return if dst.empty?
      {% if operation.stringify != "rotate_left" && operation.stringify != "rotate_right" && operation.stringify != "shift_right_arithmetic" %}
        if count >= 32_u32
          dst.fill(0_u32)
          return
        end
      {% end %}
      {% if operation.stringify == "rotate_left" || operation.stringify == "rotate_right" %}
        if (count & 31_u32) == 0_u32
          dst.copy_from(input) unless dst.to_unsafe == input.to_unsafe
          return
        end
      {% else %}
        if count == 0_u32
          dst.copy_from(input) unless dst.to_unsafe == input.to_unsafe
          return
        end
      {% end %}
      trace_resolved("SIMD.{{operation.id}}", dst.size, backend, selected, "sse2", "avx2", "scalar") if CPU.trace?
      case selected
      when .sse2?
        {% if flag?(:x86_64) %}
          X86::SSE2.{{operation.id}}(dst, input, count)
        {% else %}
          Scalar.{{operation.id}}(dst, input, count)
        {% end %}
      when .avx2?
        {% if flag?(:x86_64) %}
          X86::AVX2.{{operation.id}}(dst, input, count)
        {% else %}
          Scalar.{{operation.id}}(dst, input, count)
        {% end %}
      else
        Scalar.{{operation.id}}(dst, input, count)
      end
    end
  end

  shift_public shift_left
  shift_public shift_right
  shift_public rotate_left
  shift_public shift_right_arithmetic, Int32
  shift_public rotate_right

  def self.sum_widened(input : Bytes, *, backend : Backend = Backend::Auto) : UInt64
    trace_resolve("SIMD.sum_widened", input.size, backend, 16, "sse2", "avx2", "scalar") if CPU.trace?
    selected = CPU.resolve(backend, input.size, 16)
    case selected
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.sum_widened(input)
      {% else %}
        Scalar.sum_widened(input)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.sum_widened(input)
      {% else %}
        Scalar.sum_widened(input)
      {% end %}
    else
      Scalar.sum_widened(input)
    end
  end

  def self.sum_widened(input : Slice(Int16), *, backend : Backend = Backend::Auto) : Int64
    trace_resolve("SIMD.sum_widened", input.size, backend, 8, "sse2", "avx2", "scalar") if CPU.trace?
    selected = CPU.resolve(backend, input.size, 8)
    case selected
    when .sse2?
      {% if flag?(:x86_64) %}
        X86::SSE2.sum_widened(input)
      {% else %}
        Scalar.sum_widened(input)
      {% end %}
    when .avx2?
      {% if flag?(:x86_64) %}
        X86::AVX2.sum_widened(input)
      {% else %}
        Scalar.sum_widened(input)
      {% end %}
    else
      Scalar.sum_widened(input)
    end
  end
end
