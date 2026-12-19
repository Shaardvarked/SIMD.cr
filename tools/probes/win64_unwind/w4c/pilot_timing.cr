# Separate cost observer. A process serves one feature mask and one build.
# The controller supplies operands and fresh trial IDs, never expected bytes.
require "../../../../src/simd"
require "c/profileapi"

module PilotTiming
  extend self
  alias CPU = SIMD::CPU

  OPS    = {"FP16.to_f32", "FP16.to_f32", "FP16.from_f32", "FP16.dot_f32"}
  TIERS  = {SIMD::Backend::Auto, SIMD::Backend::AVX512, SIMD::Backend::AVX512, SIMD::Backend::AVX2}
  DIRECT = 4

  private def aligned(size)
    b = Bytes.new(size + 63)
    b[(64 - (b.to_unsafe.address % 64)).to_i % 64, size]
  end

  # Keep the layout in byte slices. Introducing a new Crystal type shifts
  # the Float32 type ID referenced by both reviewed S4 dot kernels.
  private def input_size(code, n)
    n * (code == 2 || code == 3 ? 4 : 2)
  end

  private def output_size(code, n)
    code == 3 ? 4 : n * (code == 2 ? 2 : 4)
  end

  private def prepare(rows, template, payload, reference)
    # Poison every byte, including zeroes and bytes equal to the canary.
    reference.each_with_index { |byte, i| payload[i] = ~byte }
    stride = template.size
    (rows.size // stride).times { |i| rows[i * stride, stride].copy_from(template) }
    payload.copy_from(reference)
  end

  private def check(rows, expected)
    stride = expected.size
    (rows.size // stride).times do |i|
      raise "timing row mismatch #{i}" unless rows[i * stride, stride] == expected
    end
  end

  @[NoInline]
  private def invoke(code, n, input, output)
    src = input.to_unsafe.as(UInt16*)
    dst = output.to_unsafe.as(Float32*)
    case code
    when 0, 1
      SIMD::FP16.to_f32(Slice.new(dst, n), Slice.new(src, n, read_only: true), backend: TIERS[code])
    when 2
      SIMD::FP16.from_f32(Slice.new(dst.as(UInt16*), n),
        Slice.new(src.as(Float32*), n, read_only: true), backend: SIMD::Backend::AVX512)
    when 3
      dst.value = SIMD::FP16.dot_f32(Slice.new(src, n, read_only: true),
        Slice.new(src + n, n, read_only: true), backend: SIMD::Backend::AVX2)
    when DIRECT
      SIMD::HalfFloatDetail.fp16_to_f32_f16c_128(dst, src, n)
    else
      raise "unknown timing operation"
    end
    nil
  end

  private def route(code, n, input, output)
    if code == DIRECT
      raise "direct F16C unavailable" unless CPU.f16c?
      invoke(code, n, input, output)
      return "direct_f16c_128"
    end
    events = CPU.capture_dispatch { invoke(code, n, input, output) }
    raise "timing dispatch count" unless events.size == 1
    event = events.first
    raise "timing dispatch" unless event.op == OPS[code] && event.n == n && event.requested == TIERS[code] && event.done.nil?
    event.ran
  end

  @[NoInline]
  private def batch(code, n, rows, count, stride, dst)
    src_bytes = input_size(code, n)
    dst_bytes = output_size(code, n)
    count.times do |i|
      row = rows[i * stride, stride]
      output = row[dst, dst_bytes]
      invoke(code, n, row[64, src_bytes], output)
      asm("" :: "r"(output.to_unsafe) : "memory" : "volatile")
    end
  end

  private def ticks
    raise "QPC" if LibC.QueryPerformanceCounter(out value) == 0
    value
  end

  def run
    launch = ENV["W4_TIMING_LAUNCH"]
    raise "launch" unless launch.matches?(/\A[a-f0-9]{64}\z/) && !CPU.trace?
    mask = ENV["SIMD_DISABLE_FEATURES"]? || "-"
    raise "mask" unless {"-", "avx2", "f16c", "fma"}.includes?(mask)
    raise "QPF" if LibC.QueryPerformanceFrequency(out hz) == 0 || hz <= 0
    arena = aligned(32 * 1024 * 1024)
    while byte = STDIN.read_byte
      code = byte.to_i
      challenge = Bytes.new(32)
      STDIN.read_fully(challenge)
      n = STDIN.read_bytes(UInt32, IO::ByteFormat::LittleEndian).to_i
      count = STDIN.read_bytes(UInt32, IO::ByteFormat::LittleEndian).to_i
      raise "bounds" unless code <= DIRECT && 4 <= n <= 1024
      raise "timing count" unless count == (1_048_576 // n).clamp(4096, 65536)
      warm = count // 8
      src_bytes = input_size(code, n)
      dst_bytes = output_size(code, n)
      # At least 64 bytes of canaries before, between and after payloads.
      dst = 128 + ((src_bytes + 63) & ~63)
      stride = dst + ((dst_bytes + 63) & ~63) + 64
      rows = arena[0, (1 + warm + count) * stride]
      probe = rows[0, stride]
      warmup = rows[stride, warm * stride]
      measured = rows[(1 + warm) * stride, count * stride]

      template = Bytes.new(stride, 0xa5_u8)
      input = template[64, src_bytes]
      output = template[dst, dst_bytes]
      STDIN.read_fully(input)
      probe.copy_from(template)
      reference = probe[dst, dst_bytes]
      ran = route(code, n, probe[64, src_bytes], reference)
      raise "tracing during timing" if CPU.trace?
      prepare(rows[stride..], template, output, reference)
      check(probe, template)
      batch(code, n, warmup, warm, stride, dst)
      check(warmup, template)
      first = ticks
      batch(code, n, measured, count, stride, dst)
      last = ticks
      raise "sample mismatch" unless last > first && !CPU.trace?
      check(rows, template)
      puts "W4TIME1\t#{launch}\t#{Process.pid}\t#{challenge.hexstring}\t#{CPU.hardware_features.value}\t#{CPU.features.value}\t#{mask}\t#{code}\t#{n}\t#{ran}\t#{warm}\t#{count}\t#{hz}\t#{first}\t#{last}\t#{input.hexstring}\t#{output.hexstring}"
      STDOUT.flush
    end
  end
end

PilotTiming.run
