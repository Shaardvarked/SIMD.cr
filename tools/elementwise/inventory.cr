# Public elementwise overloads from API §§3–4. Use the expanded Crystal
# declarations to include both handwritten and macro-generated methods.
# The callback is another macro taking (name, lane, shape, dispatcher, swap).
# Shape distinguishes a scalar count from a slice of UInt32 counts, even
# for shift_right_arithmetic's signed destination.
macro each_elementwise_signature(callback)
  {% names = %w(
       xor! add sub mul div add_saturating sub_saturating
       bit_and bit_or bit_xor bit_andnot bit_not
       min max min_num max_num clamp
       greater_mask equal_mask less_mask less_equal_mask greater_equal_mask not_equal_mask
       abs_wrapping abs_diff average_floor average_ceil negate_wrapping select_bits mul_high
       abs_bits negate_bits copy_sign_bits sqrt
       shift_left shift_right shift_right_arithmetic rotate_left rotate_right
     ) %}
  {% methods = SIMD.class.methods.select { |op| op.visibility == :public && names.includes?(op.name.stringify) } %}
  {% signatures = [] of String %}
  {% dispatchers = [] of String %}
  {% for op in methods.sort_by { |m| m.name.stringify + m.args.map(&.restriction).join(",") } %}
    {% name = op.name.stringify %}
    {% raise "Missing named backend for #{name}" unless op.args.last.name == "backend" && op.args[-2].name == "" %}
    {% params = op.args[0...-2].map(&.restriction) %}
    {% lane = name == "xor!" ? UInt8 : params[0].type_vars.first %}
    {% if name == "xor!" %}
      {% shape = "mask" %}
    {% elsif params.last.stringify == "UInt32" %}
      {% shape = "count" %}
    {% elsif name.starts_with?("shift_") %}
      {% shape = "counts" %}
    {% else %}
      {% shape = {2 => "unary", 3 => "binary", 4 => "ternary"}[params.size] %}
    {% end %}
    {% dispatcher = {"less_mask" => "greater_mask", "greater_equal_mask" => "less_equal_mask"}[name] || name %}
    {% signatures << "#{name.id}/#{lane.id}/#{shape.id}" %}
    {% dispatchers << "#{dispatcher.id}/#{lane.id}/#{shape.id}" %}
    {{callback.id}}({{name}}, {{lane}}, {{shape}}, {{dispatcher}}, {{dispatcher != name}})
  {% end %}
  {% raise "Expected 176 distinct public signatures" unless signatures.size == 176 && signatures.uniq.size == 176 %}
  {% raise "Expected 164 distinct dispatchers" unless dispatchers.uniq.size == 164 && (dispatchers - signatures).empty? %}
end
