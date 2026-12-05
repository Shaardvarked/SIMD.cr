require "spec"
require "../src/simd"

# Fixed-seed generation makes reproductions stable across debug/release builds.
module Fixture
  def self.bytes(n : Int, seed = 0x13572468_u32) : Bytes
    state = seed
    Bytes.new(n) do
      state = state &* 1664525_u32 &+ 1013904223_u32
      (state >> 24).to_u8
    end
  end

  def self.floats(n : Int, offset = 0) : Slice(Float32)
    Slice(Float32).new(n) { |i| (((i * 31 + offset) % 307) - 153).to_f32 / 19.0_f32 }
  end
end
