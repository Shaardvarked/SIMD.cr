{% if flag?(:release) %} puts "release=true" {% else %} puts "release=false" {% end %}
puts((-5_i32) >> 32_u32)
s = Slice(Float32).new(Pointer(Float32).null, -1)
puts "slice size=#{s.size}"
