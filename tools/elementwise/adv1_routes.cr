# Run only in the ADV-1 trial tree, once per feature mask.
require "../../src/simd"

puts "ARM64 routes with #{SIMD::CPU.features}"
{% for type in [Int32, UInt32] %}
  (0..65).each do |n|
    dst = Slice({{type}}).new(n)
    a = Slice({{type}}).new(n) { |i| {{type}}.new!(0xfd63ad25_u32 &+ i.to_u32) }
    b = Slice({{type}}).new(n) { |i| {{type}}.new(i * 19 + 11) }
    expected = Slice({{type}}).new(n) { |i| a[i] &* b[i] }
    {nil, SIMD::Backend::Auto, SIMD::Backend::NEON, SIMD::Backend::SVE, SIMD::Backend::Scalar}.each do |request|
      backend = request || SIMD::Backend::Auto
      dst.fill({{type}}.zero)
      if !SIMD::CPU.supported?(backend)
        begin
          SIMD.mul(dst, a, b, backend: backend)
          raise "accepted unsupported #{backend}"
        rescue ex : ArgumentError
          raise ex unless ex.message.try(&.starts_with?("unsupported SIMD backend"))
        end
        next
      end
      events = SIMD::CPU.capture_dispatch do
        if request
          SIMD.mul(dst, a, b, backend: request)
        else
          SIMD.mul(dst, a, b)
        end
      end
      neon = backend.neon? || backend.sve? || (backend.auto? && SIMD::CPU.features.neon? && n >= 4)
      want = SIMD::CPU::DispatchEvent.new("SIMD.mul", n, backend, neon ? "neon" : "scalar", nil)
      raise "#{events} expected #{want}" unless events == [want]
      raise "wrong result {{type}} n=#{n}" unless dst == expected
    end
  end
{% end %}
puts "ADV-1 route checks passed"
