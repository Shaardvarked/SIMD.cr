# Compile time and binary size consumer. Use the same files in both trees.
# crystal build tools/elementwise/consumer.cr -o /tmp/consumer [--release] [-Delementwise_runtime]
# /tmp/consumer 257 3 41 Auto   # elements, shift count, input seed, runtime backend
# To print the signature inventory without generating code, build with
# --no-codegen -Delementwise_inventory.
require "../../src/simd"
require "./inventory"

# Keep the length, lane values and shift counts opaque to LLVM. Two disjoint
# ranges for b and c give valid clamp bounds, even for signed 8-bit lanes.
@[NoInline]
def samples(type : T.class, n : Int32, seed : UInt32, offset : Int32) : Slice(T) forall T
  Slice(T).new(n) { |i| T.new((seed &+ i.to_u32 &* 37_u32).to_i32! & 63) + T.new(offset) }
end

# Read every byte before the next call reuses the destination.
@[NoInline]
def consume(bytes : Bytes, checksum : UInt64) : UInt64
  bytes.each { |v| checksum = (checksum ^ v) &* 1099511628211_u64 }
  checksum
end

macro exercise(name, lane, shape, dispatcher, swap)
  {% if flag?(:elementwise_inventory) %}
    {% puts "#{name.id},#{lane.id},#{shape.id},#{dispatcher.id},#{swap ? "swap" : "identity"}" %}
  {% end %}
  {% suffix = lane.stringify.downcase.id %}
  {% if shape == "mask" %}
    dst_{{suffix}}.copy_from(a_{{suffix}})
  {% end %}
  SIMD.{{name.id}}(
    dst_{{suffix}},
    {% if shape == "mask" %}
      seed.to_u8!,
    {% else %}
      a_{{suffix}},
      {% if shape == "count" %}
        count,
      {% elsif shape == "counts" %}
        counts,
      {% elsif shape == "binary" || shape == "ternary" %}
        b_{{suffix}},
        {% if shape == "ternary" %}
          c_{{suffix}},
        {% end %}
      {% end %}
    {% end %}
    {% if flag?(:elementwise_runtime) %}
      backend: backend,
    {% end %}
  )
  checksum = consume(dst_{{suffix}}.to_unsafe.as(UInt8*).to_slice(n * sizeof({{lane}})), checksum)
end

n = ARGV[0].to_i
count = ARGV[1].to_u32
seed = ARGV[2].to_u32
{% if flag?(:elementwise_runtime) %}
  backend = SIMD::Backend.parse(ARGV[3])
{% end %}
{% for lane in [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float32, Float64] %}
  {% suffix = lane.stringify.downcase.id %}
  dst_{{suffix}} = Slice({{lane}}).new(n)
  a_{{suffix}} = samples({{lane}}, n, seed, 0)
  b_{{suffix}} = samples({{lane}}, n, seed &+ 17_u32, 1)
  c_{{suffix}} = samples({{lane}}, n, seed &+ 31_u32, 64)
{% end %}
counts = samples(UInt32, n, seed &+ 53_u32, 0)
checksum = 14695981039346656037_u64
each_elementwise_signature exercise
puts checksum
