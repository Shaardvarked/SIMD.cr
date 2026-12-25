require "./spec-helper"
require "./support/elementwise-guard"
require "../tools/elementwise/inventory"
require "../tools/elementwise/comparison"

# Run the full public inventory on odd byte addresses. Keep all typed test
# accesses on naturally aligned snapshots and check byte guards on both sides.
# Explicit AVX512 runs here when supported, including on the SDE lane.
private module Alignment
  # Arrays keep LLVM from unrolling the entire nested test grid per type.
  LENGTHS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 257]
  OFFSETS = [1, 3, 7]

  def self.check(type : T.class, name, shape, &call : Slice(T), Slice(T), Slice(T), Slice(T), Slice(UInt32), UInt32, SIMD::Backend? ->) forall T
    requests = [nil, SIMD::Backend::Auto] + explicit_backends
    rng = Random.new(43)
    LENGTHS.each do |n|
      Test::Elementwise::Guard.each_case(T, name, shape, n, rng) do |rows, i, j, k, count, expected|
        OFFSETS.each do |offset|
          stride = (expected.bytesize + 95) & ~15
          bytes = Bytes.new(4 * stride, 0x5b_u8)
          front = 32 + offset
          # Sources remain read-only even when sharing destination storage.
          slots = StaticArray(Slice(T), 4).new do |id|
            pos = id * stride + (id < 2 ? front : id == 2 ? 33 : 35)
            bytes[pos, expected.bytesize].copy_from(rows[id].to_unsafe_bytes)
            Slice(T).new((bytes.to_unsafe + pos).as(T*), n, read_only: true)
          end
          shifts = shape == :counts ? Slice(UInt32).new(slots[j].to_unsafe.as(UInt32*), n, read_only: true) : Slice(UInt32).empty
          before = bytes.dup
          dst = Slice(T).new(slots[0].to_unsafe, n)
          requests.each do |backend|
            dst.to_unsafe_bytes.copy_from(rows[0].to_unsafe_bytes)
            call.call(dst, slots[i], slots[j], slots[k], shifts, count, backend)
            tail = front + expected.bytesize
            unless ::Elementwise::Comparison.same_slice?(name, dst, expected) &&
                   bytes[0, front] == before[0, front] && bytes[tail..] == before[tail..]
              fail "#{name}(#{T}, #{shape}) failed with #{backend || "omitted"}, n=#{n}, offset=#{offset}, groups=#{i},#{j},#{k}, count=#{count}"
            end
          end
        end
      end
    end
  end
end

private macro invoke_elementwise(name, shape, explicit)
  SIMD.{{name.id}}(d,
    {% if shape == "mask" %}
      0x9d_u8,
    {% else %}
      a,
      {% if shape == "count" %} count,
      {% elsif shape == "counts" %} counts,
      {% elsif shape == "binary" %} b,
      {% elsif shape == "ternary" %} b, c,
      {% end %}
    {% end %}
    {% if explicit %} backend: request, {% end %}
  )
end

private macro check_alignment(name, lane, shape, dispatcher, swap)
  Alignment.check({{lane}}, :{{name.id}}, :{{shape.id}}) do |d, a, b, c, counts, count, request|
    if request
      invoke_elementwise({{name}}, {{shape}}, true)
    else
      invoke_elementwise({{name}}, {{shape}}, false)
    end
  end
end

describe "elementwise public alignment" do
  it "checks all 176 signatures and exact aliases against independent aligned inputs" do
    each_elementwise_signature check_alignment
  end
end

describe "elementwise kernel bounds" do
  it "keeps every operand inside its mapping at both edges, including exact aliases" do
    Test::Elementwise::Guard::TERNARY.uniq.size.should eq(15)
    Test::Elementwise::Guard.with_pages do |pages|
      each_elementwise_signature check_guarded_elementwise
    end
  end
end
