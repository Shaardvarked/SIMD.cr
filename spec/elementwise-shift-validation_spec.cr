require "./spec-helper"

# Catch the error inside capture_dispatch so a stray event remains visible.
private def check_shift_rejection(storage, expected, &)
  before = storage.dup
  events = SIMD::CPU.capture_dispatch do
    error = expect_raises(ArgumentError) { yield }
    error.message.should eq(expected)
  end
  events.should be_empty
  storage.should eq(before)
end

describe "shift validation before dispatch or mutation" do
  {% for op in %w(shift_left shift_right shift_right_arithmetic rotate_left rotate_right) %}
    {% t = op == "shift_right_arithmetic" ? Int32 : UInt32 %}
    it "orders size, writability and overlap errors for {{op.id}}" do
      storage = Slice(UInt32).new(32) { |i| i.to_u32 + 1 }
      ptr = storage.to_unsafe.as(Pointer({{t}}))
      ([nil, SIMD::Backend::Auto] + explicit_backends).each do |backend|
        {false, true}.each do |readonly|
          sizes = {-1, Int32::MIN, 0, 4}
          sizes.each do |n|
            dst = Slice({{t}}).new(ptr + 8, n, read_only: readonly)
            sizes.each do |m|
              next if n >= 0 && m >= 0
              src = Slice({{t}}).new(ptr + 16, m)
              # Short Auto bypasses CPU.resolve only for one-count calls.
              reason = if n < 0 && backend && !backend.auto?
                         "SIMD length must be non-negative (got #{n})"
                       elsif n == m
                         "slice length must be non-negative"
                       else
                         "length mismatch"
                       end
              check_shift_rejection(storage, reason) do
                backend ? SIMD.{{op.id}}(dst, src, 3_u32, backend: backend) : SIMD.{{op.id}}(dst, src, 3_u32)
              end
              {% unless op.starts_with?("rotate") %}
                counts = storage[24, 4]
                reason = n < 0 ? "SIMD length must be non-negative (got #{n})" : "length mismatch"
                check_shift_rejection(storage, reason) do
                  backend ? SIMD.{{op.id}}(dst, src, counts, backend: backend) : SIMD.{{op.id}}(dst, src, counts)
                end
              {% end %}
            end
          end

          dst = Slice({{t}}).new(ptr + 8, 4, read_only: readonly)
          {% unless op.starts_with?("rotate") %}
            {-1, Int32::MIN}.each do |n|
              counts = Slice(UInt32).new(storage.to_unsafe + 24, n)
              check_shift_rejection(storage, "length mismatch") do
                backend ? SIMD.{{op.id}}(dst, dst, counts, backend: backend) : SIMD.{{op.id}}(dst, dst, counts)
              end
            end
          {% end %}
          {-1, 1}.each do |delta|
            partial = Slice({{t}}).new(ptr + 8 - delta, 4)
            overlap = "partial overlap with destination is not supported"
            unwritable = "destination slice is read-only"
            {0_u32, 3_u32, 32_u32}.each do |count|
              check_shift_rejection(storage, readonly ? unwritable : overlap) do
                backend ? SIMD.{{op.id}}(dst, partial, count, backend: backend) : SIMD.{{op.id}}(dst, partial, count)
              end
            end
            {% unless op.starts_with?("rotate") %}
              {:input, :counts, :both}.each do |which|
                src = which == :counts ? Slice({{t}}).new(ptr + 16, 4) : partial
                counts = storage[which == :input ? 24 : 8 + delta, 4]
                reason = which == :counts ? "partial overlap with counts is not supported" : overlap
                check_shift_rejection(storage, readonly ? unwritable : reason) do
                  backend ? SIMD.{{op.id}}(dst, src, counts, backend: backend) : SIMD.{{op.id}}(dst, src, counts)
                end
              end
            {% end %}
          end
        end
      end
    end
  {% end %}

  it "traces executed shifts in order, skipping empty, copy and zero-fill exits" do
    words = Slice[1_u32, 7_u32, 18_u32, 31_u32]
    counts = Slice[32_u32, 1_u32, 0_u32, 31_u32]
    scalar = SIMD::Backend::Scalar
    events = SIMD::CPU.capture_dispatch do
      SIMD.rotate_left(words[0, 0], words[0, 0], 1_u32)
      SIMD.shift_left(words, words, 1_u32, backend: scalar)
      SIMD.rotate_right(words, words, 32_u32)
      SIMD.shift_right(words, words, counts, backend: scalar)
      SIMD.shift_left(words, words, 32_u32)
    end
    events.should eq([
      SIMD::CPU::Dispatch::Event.new("SIMD.shift_left", 4, scalar, "scalar", nil),
      SIMD::CPU::Dispatch::Event.new("SIMD.shift_right", 4, scalar, "scalar", nil),
    ])
  end
end
