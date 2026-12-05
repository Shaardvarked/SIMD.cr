require "./spec_helper"
require "../src/simd/compiler"
require "./support/compiler_fixtures/r08_graphs"

# Regression for the formerly divergent branches: normal packed-mask SIMD
# dispatch and opt-in generated graph methods must coexist in one consumer.
describe "R05-B native masks with R08 compiled graphs" do
  it "agrees with an independent byte oracle across tail lengths, alignments and CPU backends" do
    [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 257, 4097].each do |n|
      [0, 1, 7].each do |offset|
        backing = Bytes.new(n + offset + 2) { |i| ((i * 61 + 31) & 255).to_u8 }
        input = backing[offset, n]
        yes = Bytes.new(n) { |i| ((i * 11 + 23) & 255).to_u8 }
        no = Bytes.new(n) { |i| ((i * 37 + 129) & 255).to_u8 }
        packed_size = (n + 7) // 8
        left = Bytes.new(packed_size)
        right = Bytes.new(packed_size)
        union = Bytes.new(packed_size)
        expected = Bytes.new(n)
        expected_first = nil.as(Int32?)
        input.each_with_index do |byte, i|
          hit = (48_u8 <= byte && byte <= 57_u8) || (65_u8 <= byte && byte <= 90_u8)
          expected[i] = hit ? yes[i] : no[i]
          expected_first ||= i if hit
        end
        [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
          next unless SIMD::CPU.supported?(backend)
          SIMD.range_mask_packed(left, input, 48_u8, 57_u8, backend: backend)
          SIMD.range_mask_packed(right, input, 65_u8, 90_u8, backend: backend)
          SIMD.mask_or_packed(union, left, right, n, backend: backend)
          selected = Bytes.new(n)
          SIMD.select_mask_packed(selected, union, yes, no, backend: backend)
          selected.should eq(expected)
        end
        {% if flag?(:x86_64) %}
          [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
            next unless SIMD::CPU.supported?(backend)
            generated = Bytes.new(n)
            first = if backend.avx2?
                      SIMD::X86::AVX2.r08_union_minmax(generated, input, 48_u8, 57_u8, 65_u8, 90_u8, 0_u8, yes, no)
                    else
                      SIMD::X86::SSE2.r08_union_minmax(generated, input, 48_u8, 57_u8, 65_u8, 90_u8, 0_u8, yes, no)
                    end
            first.should eq(expected_first)
            generated.should eq(expected)
          end
        {% end %}
      end
    end
  end
end
