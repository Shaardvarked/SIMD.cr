# :nodoc:
module SIMD::Loops
  # Reinterpret same-width local values. Object#unsafe_as can become an
  # out-of-line call inside a kernel with different target features.
  macro reinterpret(value, type)
    begin
      %local = {{value}}
      pointerof(%local).as(Pointer({{type}})).value
    end
  end

  # The kernels below finish with a 16-byte step or a shorter scalar
  # remainder. The mask bounds that remainder for LLVM even when the
  # preceding vector loop is inline assembly. Callers prove 0 <= n-i < lanes.
  # Expand the primitive arithmetic inside the kernel's target features.
  macro numeric_tail(name, type, lanes, dest, left, right, offset, n)
    {% op = name.id.stringify %}
    {% t = type.stringify %}
    {% floating = t == "Float32" || t == "Float64" %}
    %right_ptr = {{right}}
    %dst_ptr = {{dest}}
    %src_ptr = {{left}}
    %i = {{offset}}.to_i64
    %remaining = ({{n}}.to_i64 &- %i) & {{lanes - 1}}_i64
    while %remaining > 0
      %x = SIMD::Unaligned.load(%src_ptr + %i, {{type}})
      %y = SIMD::Unaligned.load(%right_ptr + %i, {{type}})
      {% if op == "add" %}
        %result = {% if floating %}%x + %y {% else %}%x &+ %y {% end %}
      {% elsif op == "sub" %}
        %result = {% if floating %}%x - %y {% else %}%x &- %y {% end %}
      {% elsif op == "mul" %}
        %result = {% if floating %}%x * %y {% else %}%x &* %y {% end %}
      {% elsif op == "div" %}
        %result = %x / %y
      {% elsif op == "mul_high" %}
        {% if t == "Int16" %}
          %result = (%x.to_i32 &* %y.to_i32).unsafe_shr(16).to_i16!
        {% else %}
          %result = (%x.to_u32 &* %y.to_u32).unsafe_shr(16).to_u16!
        {% end %}
      {% elsif op == "bit_and" %}
        %result = %x & %y
      {% elsif op == "bit_or" %}
        %result = %x | %y
      {% elsif op == "bit_andnot" %}
        %result = %x & (%y ^ ({{type}}::MIN ^ {{type}}::MAX))
      {% elsif op == "bit_xor" %}
        %result = %x ^ %y
      {% elsif op == "min" %}
        %result = %x < %y ? %x : %y
      {% elsif op == "max" %}
        %result = %x > %y ? %x : %y
      {% elsif op == "average_floor" || op == "average_ceil" %}
        %sum = %x.to_u32 &+ %y.to_u32
        {% if op == "average_ceil" %}
          %sum &+= 1_u32
        {% end %}
        %result = {% if t == "UInt8" %}%sum.unsafe_shr(1).to_u8!{% else %}%sum.unsafe_shr(1).to_u16!{% end %}
      {% elsif op == "abs_diff" %}
        %result = %x >= %y ? %x &- %y : %y &- %x
      {% elsif op == "min_num" || op == "max_num" %}
        # Test the right operand first so two NaNs preserve the left bits.
        {% bits = t == "Float32" ? UInt32 : UInt64 %}
        %result = if %y != %y
                    %x
                  elsif %x != %x
                    %y
                  elsif %x == %y
                    %a = SIMD::Loops.reinterpret(%x, {{bits}})
                    %b = SIMD::Loops.reinterpret(%y, {{bits}})
                    {% if op == "min_num" %}
                      SIMD::Loops.reinterpret(%a | %b, {{type}})
                    {% else %}
                      SIMD::Loops.reinterpret(%a & %b, {{type}})
                    {% end %}
                  else
                    {% if op == "min_num" %}%x < %y ? %x : %y {% else %}%x > %y ? %x : %y {% end %}
                  end
      {% elsif op == "copy_sign_bits" %}
        {% bits = t == "Float32" ? UInt32 : UInt64 %}
        {% sign = t == "Float32" ? 0x8000_0000_u32 : 0x8000_0000_0000_0000_u64 %}
        %magnitude = SIMD::Loops.reinterpret(%x, {{bits}}) & ({{bits}}::MAX ^ {{sign}})
        %result = SIMD::Loops.reinterpret(%magnitude | (SIMD::Loops.reinterpret(%y, {{bits}}) & {{sign}}), {{type}})
      {% elsif op == "equal_mask" || op == "greater_mask" || op == "not_equal_mask" || op == "less_equal_mask" %}
        {% cmp = {"equal_mask" => "==", "greater_mask" => ">", "not_equal_mask" => "!=", "less_equal_mask" => "<="}[op] %}
        %match = %x {{cmp.id}} %y
        %result = %match ? ({{type}}::MAX ^ {{type}}::MIN) : ({{type}}::MIN ^ {{type}}::MIN)
      {% elsif op == "add_saturating" || op == "sub_saturating" %}
        # Int64 fits the full sum or difference, including unsigned subtraction.
        {% unless ["Int8", "UInt8", "Int16", "UInt16", "Int32", "UInt32"].includes?(t) %}
          {% raise "saturating tail requires lanes of at most 32 bits" %}
        {% end %}
        {% if op == "add_saturating" %}
          %wide = %x.to_i64 &+ %y.to_i64
        {% else %}
          %wide = %x.to_i64 &- %y.to_i64
        {% end %}
        {% conversion = t.gsub(/UInt/, "u").gsub(/Int/, "i") %}
        %result = %wide < {{type}}::MIN.to_i64 ? {{type}}::MIN : %wide > {{type}}::MAX.to_i64 ? {{type}}::MAX : %wide.to_{{conversion.id}}!
      {% else %}
        {% raise "unknown numeric tail: #{op}" %}
      {% end %}
      SIMD::Unaligned.store(%dst_ptr + %i, {{type}}, %result)
      %i &+= 1_i64
      %remaining &-= 1_i64
    end
  end

  macro unary_tail(name, type, lanes, dest, left, offset, n)
    {% op = name.id.stringify %}
    %dst_ptr = {{dest}}
    %src_ptr = {{left}}
    %i = {{offset}}.to_i64
    %remaining = ({{n}}.to_i64 &- %i) & {{lanes - 1}}_i64
    while %remaining > 0
      %x = SIMD::Unaligned.load(%src_ptr + %i, {{type}})
      {% if op == "abs_wrapping" %}
        %zero = {{type}}::MIN ^ {{type}}::MIN
        %result = %x < %zero ? %zero &- %x : %x
      {% elsif op == "bit_not" %}
        %result = %x ^ ({{type}}::MIN ^ {{type}}::MAX)
      {% elsif op == "negate_wrapping" %}
        %result = ({{type}}::MIN ^ {{type}}::MIN) &- %x
      {% elsif op == "abs_bits" || op == "negate_bits" %}
        {% bits = type.stringify == "Float32" ? UInt32 : UInt64 %}
        {% sign = type.stringify == "Float32" ? 0x8000_0000_u32 : 0x8000_0000_0000_0000_u64 %}
        {% if op == "abs_bits" %}
          %result = SIMD::Loops.reinterpret(SIMD::Loops.reinterpret(%x, {{bits}}) & ({{bits}}::MAX ^ {{sign}}), {{type}})
        {% else %}
          %result = SIMD::Loops.reinterpret(SIMD::Loops.reinterpret(%x, {{bits}}) ^ {{sign}}, {{type}})
        {% end %}
      {% elsif op == "sqrt" %}
        %result = {% if type.stringify == "Float32" %}LibM.sqrt_f32(%x){% else %}LibM.sqrt_f64(%x){% end %}
      {% else %}
        {% raise "unknown unary tail: #{op}" %}
      {% end %}
      SIMD::Unaligned.store(%dst_ptr + %i, {{type}}, %result)
      %i &+= 1_i64
      %remaining &-= 1_i64
    end
  end

  # Per-lane counts may alias the output. Both inputs are live before the
  # store. LLVM requires both shift amounts to be strictly below 32.
  macro shift_tail(name, type, dest, left, count, offset, n, per_lane = false)
    {% op = name.id.stringify %}
    %dst_ptr = {{dest}}
    %src_ptr = {{left}}
    %i = {{offset}}.to_i64
    {% unless type.stringify == "UInt32" || type.stringify == "Int32" %}
      {% raise "shift tail requires 32-bit lanes" %}
    {% end %}
    %counts = {{count}}
    # The last vector step consumes four 32-bit lanes.
    %remaining = ({{n}}.to_i64 &- %i) & 3_i64
    while %remaining > 0
      %x = SIMD::Unaligned.load(%src_ptr + %i, {{type}})
      {% if per_lane %}
        %count = SIMD::Unaligned.load(%counts + %i, UInt32)
      {% else %}
        %count = %counts
      {% end %}
      {% if op == "shift_left" %}
        %result = %count >= 32_u32 ? 0_u32 : %x.unsafe_shl(%count)
      {% elsif op == "shift_right" %}
        %result = %count >= 32_u32 ? 0_u32 : %x.unsafe_shr(%count)
      {% elsif op == "shift_right_arithmetic" %}
        %result = %x.unsafe_shr(%count >= 32_u32 ? 31_u32 : %count)
      {% elsif op == "rotate_left" || op == "rotate_right" %}
        %amount = %count & 31_u32
        %inverse = (0_u32 &- %amount) & 31_u32
        {% if op == "rotate_left" %}
          %result = %x.unsafe_shl(%amount) | %x.unsafe_shr(%inverse)
        {% else %}
          %result = %x.unsafe_shr(%amount) | %x.unsafe_shl(%inverse)
        {% end %}
      {% else %}
        {% raise "unknown shift: #{op}" %}
      {% end %}
      SIMD::Unaligned.store(%dst_ptr + %i, {{type}}, %result)
      %i &+= 1_i64
      %remaining &-= 1_i64
    end
  end
end
