# W1a only. Both images use the same two public, runtime-selected routes.
require "../../../src/simd"

{% if flag?(:w1a_driver) %}
  lib LibW1a
    fun w1a_start(argc : Int32, argv : UInt8**) : Int32
  end

  # Windows wmain converts the arguments to UTF-8. Before enabling Crystal's
  # GC, top-level initializers, or SIMD CPU dispatch, let the C driver handle
  # --check-frames. No allocation or Crystal library call on that path.
  fun main(argc : Int32, argv : UInt8**) : Int32
    status = LibW1a.w1a_start(argc, argv)
    return status unless status == -1
    Crystal.main(argc, argv)
  end
{% end %}

@[NoInline]
fun probe_dot_f32(x : Float32*, y : Float32*, n : Int32, backend : SIMD::Backend) : Float32
  SIMD.dot_f32(Slice.new(x, n), Slice.new(y, n), backend: backend)
end

@[NoInline]
fun probe_jaccard_bits(x : UInt8*, y : UInt8*, n : Int32, backend : SIMD::Backend) : Float64
  SIMD.jaccard_bits(Slice.new(x, n), Slice.new(y, n), backend: backend)
end

abort "expected --normal LENGTH" unless ARGV.size == 2 && ARGV[0] == "--normal"
n = ARGV[1].to_i
abort "invalid length" unless 64 <= n <= 4096
backend = SIMD::CPU.supported?(SIMD::Backend::AVX2) ? SIMD::Backend::AVX2 : SIMD::Backend::Scalar
a = Slice(Float32).new(n, 1.0_f32)
b = Slice(Float32).new(n, 2.0_f32)
x = Bytes.new(n, 0x0f_u8)
y = Bytes.new(n, 0x33_u8)
dot = probe_dot_f32(a.to_unsafe, b.to_unsafe, n, backend)
ratio = probe_jaccard_bits(x.to_unsafe, y.to_unsafe, n, backend)
abort "unexpected dot or Jaccard result" unless dot == n * 2 && ratio == 1.0 / 3.0
puts "normal #{n} #{backend}"
