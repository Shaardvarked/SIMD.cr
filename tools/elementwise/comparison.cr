# Shared by benchmarks and differential specs. Only arithmetic and sqrt
# permit an arbitrary NaN result, and only for a NaN reference lane.
module Elementwise::Comparison
  def self.same?(op : Symbol, actual : T, expected : T) : Bool forall T
    {% if T == Float32 || T == Float64 %}
      case op
      when :add, :sub, :mul, :div, :sqrt
        return actual.nan? if expected.nan?
      end
      {% bits = T == Float32 ? UInt32 : UInt64 %}
      actual.unsafe_as({{bits}}) == expected.unsafe_as({{bits}})
    {% elsif T < Int %}
      actual == expected
    {% else %}
      {% raise "Unsupported elementwise lane #{T}" %}
    {% end %}
  end

  # Use byte copies to read even an odd-address output. The reference
  # always lives on independent, aligned storage.
  def self.same_slice?(op : Symbol, actual : Slice(T), expected : Slice(T)) : Bool forall T
    return false unless actual.size == expected.size
    {% if T == Float32 || T == Float64 %}
      actual.size.times do |i|
        lane = uninitialized T
        LibIntrinsics.memcpy(pointerof(lane).as(Void*), (actual.to_unsafe + i).as(Void*), sizeof(T).to_u64!, false)
        return false unless same?(op, lane, expected[i])
      end
      true
    {% else %}
      actual.to_unsafe_bytes == expected.to_unsafe_bytes
    {% end %}
  end
end
