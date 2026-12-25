require "../src/SIMD"
require "../src/SIMD/compiler"

# Cookbook example: 3-stage RGB image pipeline built with `compile_family`.
# 1. Deinterleave packed RGB bytes with `load_lane`.
# 2. Apply 16-bit widening fixed-point gain (Q9.7) + brightness offset with `store_sat`.
# 3. Re-interleave planar R/G/B channels into packed RGB with `store_lanes`.
module Image::Pipeline
  SIMD::Kernel::Compiler.compile_family :deinterleave_rgb,
    params: {dst: Bytes, dst_g: Bytes, dst_b: Bytes, input: Bytes},
    element_type: UInt8 do
    r = load_lane(:input, 0, 3)
    g = load_lane(:input, 1, 3)
    b = load_lane(:input, 2, 3)
    store(:dst, r)
    store(:dst_g, g)
    store(:dst_b, b)
  end

  SIMD::Kernel::Compiler.compile_family :gain_brightness_u8,
    params: {dst: Bytes, input: Bytes, src_gain: Slice(UInt16), src_bias: Slice(UInt16)},
    element_type: UInt16 do
    px = load(:input)
    gain = load(:src_gain)
    bias = load(:src_bias)
    scaled = mul_wrap(px, gain)
    shifted = shr_const(scaled, 7)
    bright = add_sat(shifted, bias)
    store_sat(:dst, bright)
  end

  SIMD::Kernel::Compiler.compile_family :interleave_rgb,
    params: {dst: Bytes, input: Bytes, src_g: Bytes, src_b: Bytes},
    element_type: UInt8 do
    r = load(:input)
    g = load(:src_g)
    b = load(:src_b)
    store_lanes(:dst, r, g, b)
  end
end

pixels = 1025 # non-multiple of vector width to exercise tails
rgb_in = Bytes.new(pixels * 3) { |i| ((i * 53 + 17) & 0xff).to_u8 }

plane_r = Bytes.new(pixels)
plane_g = Bytes.new(pixels)
plane_b = Bytes.new(pixels)
out_r = Bytes.new(pixels)
out_g = Bytes.new(pixels)
out_b = Bytes.new(pixels)
rgb_out = Bytes.new(pixels * 3)

# Q9.7 per-channel gain (128 = 1.0x: 1.25x R, ~1.10x G, ~0.95x B) and additive brightness planes.
# Max product 255 * 160 = 40,800 fits cleanly in UInt16 without wrapping.
gain_r = Slice(UInt16).new(pixels, 160_u16)
bias_r = Slice(UInt16).new(pixels, 12_u16)
gain_g = Slice(UInt16).new(pixels, 141_u16)
bias_g = Slice(UInt16).new(pixels, 8_u16)
gain_b = Slice(UInt16).new(pixels, 122_u16)
bias_b = Slice(UInt16).new(pixels, 4_u16)

Image::Pipeline.deinterleave_rgb(plane_r, plane_g, plane_b, rgb_in)
Image::Pipeline.gain_brightness_u8(out_r, plane_r, gain_r, bias_r)
Image::Pipeline.gain_brightness_u8(out_g, plane_g, gain_g, bias_g)
Image::Pipeline.gain_brightness_u8(out_b, plane_b, gain_b, bias_b)
Image::Pipeline.interleave_rgb(rgb_out, out_r, out_g, out_b)

# Independent scalar oracle verification.
expected = Bytes.new(pixels * 3)
pixels.times do |i|
  r = ((((rgb_in[i * 3].to_u32 * gain_r[i]) >> 7) + bias_r[i]).clamp(0_u32, 255_u32)).to_u8
  g = ((((rgb_in[i * 3 + 1].to_u32 * gain_g[i]) >> 7) + bias_g[i]).clamp(0_u32, 255_u32)).to_u8
  b = ((((rgb_in[i * 3 + 2].to_u32 * gain_b[i]) >> 7) + bias_b[i]).clamp(0_u32, 255_u32)).to_u8
  expected[i * 3] = r
  expected[i * 3 + 1] = g
  expected[i * 3 + 2] = b
end

raise "Image::Pipeline mismatch!" unless rgb_out == expected

saturated = rgb_out.count(255_u8)
puts "image_pipeline: OK (backend=#{SIMD.backend}, pixels=#{pixels}, bytes=#{rgb_out.size}, saturated_channels=#{saturated})"
