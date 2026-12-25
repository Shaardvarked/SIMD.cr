# Compare a checked one-pass half-storage graph with ready-made conversion,
# the same Float32 affine/clamp graph in place, and ready-made narrowing.
# Reuse a single Float32 scratch slice or allocate it for every staged call.
#
#   crystal build --release tools/benchmark-half-storage.cr -o /tmp/half-storage
#   /tmp/half-storage --check
#   LENS=31,32,33,1024,1031,65536 /tmp/half-storage
#
# Six samples per variant cover all run orders. Medians report time and
# bytes allocated per public call (GC.stats.total_bytes, including the
# allocator's rounding). Input/output buffers and reusable scratch are
# prepared outside timing. All three variants use Auto and separate
# Float32 multiply and add. Validate results and routes before sampling.

require "../src/SIMD/half-precision"
require "../src/SIMD/compiler"

module Benchmark::Half::Storage
  ORDERS = [{0, 1, 2}, {2, 1, 0}, {1, 2, 0}, {0, 2, 1}, {2, 0, 1}, {1, 0, 2}]
  SCALE  =  1.25_f32
  BIAS   = 0.125_f32
  @@checksum = 0_u64

  SIMD::Kernel::Compiler.compile_family :transform_f32,
    params: {dst: Slice(Float32), input: Slice(Float32), scale: Float32, bias: Float32},
    element_type: Float32 do
    store(:dst, clamp(load(:input) * :scale + :bias, -2.0_f32, 2.0_f32))
  end

  private def self.verify(label : String, dst : Slice(UInt16), reference : Slice(UInt16), count : Int32, &)
    dst.fill(0xffff_u16)
    events = SIMD::CPU.capture_dispatch { yield }
    raise "#{label} result mismatch at n=#{dst.size}" unless dst == reference
    unless events.size == count && events.all? { |event| event.requested.auto? && event.n == dst.size }
      raise "#{label} unexpected dispatch at n=#{dst.size}: #{events}"
    end
    events.map(&.ran).join("+")
  end

  private def self.sample(iterations : Int32, &) : {Float64, Float64}
    sum = 0_u64
    bytes = GC.stats.total_bytes
    start = Time.instant
    iterations.times { sum &+= yield }
    elapsed = Time.instant - start
    bytes = GC.stats.total_bytes &- bytes
    @@checksum &+= sum
    {elapsed.total_nanoseconds / iterations, bytes.to_f64 / iterations}
  end

  private def self.median(values : Array(Float64)) : Float64
    values.sort!
    (values[(values.size - 1) // 2] + values[values.size // 2]) / 2
  end

  {% for format in [:fp16, :bf16] %}
    SIMD::Kernel::Compiler.compile_family :transform_{{format.id}},
      params: {dst: Slice(UInt16), input: Slice(UInt16), scale: Float32, bias: Float32},
      element_type: Float32 do
      value = load_{{format.id}}(:input)
      store_{{format.id}}(:dst, clamp(value * :scale + :bias, -2.0_f32, 2.0_f32))
    end

    private def self.staged_{{format.id}}(dst, src, scratch)
      SIMD::{{format.id.stringify.upcase.id}}.to_f32(scratch, src)
      transform_f32(scratch, scratch, SCALE, BIAS)
      SIMD::{{format.id.stringify.upcase.id}}.from_f32(dst, scratch)
    end

    private def self.run_{{format.id}}(n : Int32, check_only : Bool) : Nil
      src = Slice(UInt16).new(n) do |i|
        x = (((i &* 109 &+ 29) % 1021) - 510).to_f32 / 200
        SIMD::{{format.id.stringify.upcase.id}}.from_f32_scalar(x)
      end
      reference = Slice(UInt16).new(n) do |i|
        x = SIMD::{{format.id.stringify.upcase.id}}.to_f32_scalar(src[i])
        SIMD::{{format.id.stringify.upcase.id}}.from_f32_scalar((x * SCALE + BIAS).clamp(-2.0_f32, 2.0_f32))
      end
      dst = Slice(UInt16).new(n)
      scratch = Slice(Float32).new(n)
      graph = verify("one pass", dst, reference, 1) { transform_{{format.id}}(dst, src, SCALE, BIAS) }
      reused = verify("reused", dst, reference, 3) { staged_{{format.id}}(dst, src, scratch) }
      fresh = verify("fresh", dst, reference, 3) { staged_{{format.id}}(dst, src, Slice(Float32).new(n)) }
      raise "staged routes differ" unless reused == fresh
      if check_only
        puts "{{format.id}} #{n} #{graph} #{reused}"
        return
      end

      iterations = (524_288 // n).clamp(4, 65_536)
      index = n // 2
      ns = Array.new(3) { [] of Float64 }
      allocated = Array.new(3) { [] of Float64 }
      ORDERS.each do |order|
        order.each do |variant|
          time, bytes = case variant
                        when 0
                          sample(iterations) do
                            transform_{{format.id}}(dst, src, SCALE, BIAS)
                            dst[index]
                          end
                        when 1
                          sample(iterations) do
                            staged_{{format.id}}(dst, src, scratch)
                            dst[index]
                          end
                        else
                          sample(iterations) do
                            staged_{{format.id}}(dst, src, Slice(Float32).new(n))
                            dst[index]
                          end
                        end
          ns[variant] << time
          allocated[variant] << bytes
        end
      end
      puts "{{format.id}} #{n} #{graph} #{reused} #{(ns + allocated).map { |v| median(v).round(3) }.join(" ")}"
    end
  {% end %}

  def self.run : Nil
    abort "usage: half-storage [--check]" unless ARGV.empty? || ARGV == ["--check"]
    check_only = !ARGV.empty?
    lengths = (ENV["LENS"]? || "1,7,8,15,16,31,32,33,64,128,256,1024,1031,16384,65536").split(',').map do |length|
      n = length.to_i?
      abort "LENS must contain positive integers" unless n && n > 0
      n
    end
    header = "format n graph_route staged_routes"
    header += " graph_ns reuse_ns fresh_ns graph_bytes reuse_bytes fresh_bytes" unless check_only
    puts header
    lengths.each do |n|
      run_fp16(n, check_only)
      run_bf16(n, check_only)
    end
    STDERR.puts "checksum #{@@checksum}" unless check_only
  end
end

Benchmark::Half::Storage.run
