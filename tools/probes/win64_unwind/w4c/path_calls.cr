# One positive-length, disjoint PUBLIC call per isolated observer. Both
# executables use this source. Only the companion records work instructions.
require "../../../../src/simd"
require "c/processthreadsapi"

lib W4Path
  fun w4_path_begin(dst : UInt32*) : Void
  fun w4_path_end : UInt32
end

module PathCalls
  extend self
  alias CPU = SIMD::CPU
  OPS   = %w(FP16.to_f32 FP16.from_f32 FP16.dot_f32 FP16.add FP16.div)
  TIERS = {SIMD::Backend::Auto, SIMD::Backend::AVX2, SIMD::Backend::AVX512}

  @[NoInline]
  private def invoke(op, tier, n, input, output)
    ptr = input.to_unsafe.as(UInt16*)
    a = Slice.new(ptr, n, read_only: true)
    b = Slice.new(ptr + n, n, read_only: true) unless op == OPS[0]
    out16 = Slice.new(output.to_unsafe.as(UInt16*), output.size // 2)
    case op
    when "FP16.to_f32"
      SIMD::FP16.to_f32(Slice.new(output.to_unsafe.as(Float32*), n), a, backend: tier)
    when "FP16.from_f32"
      SIMD::FP16.from_f32(out16, Slice.new(input.to_unsafe.as(Float32*), n, read_only: true), backend: tier)
    when "FP16.dot_f32"
      result = SIMD::FP16.dot_f32(a, b.not_nil!, backend: tier)
      output.to_unsafe.as(UInt32*).value = result.unsafe_as(UInt32)
    when "FP16.add"
      SIMD::FP16.add(out16, a, b.not_nil!, backend: tier)
    when "FP16.div"
      SIMD::FP16.div(out16, a, b.not_nil!, backend: tier)
    else
      raise "unknown path"
    end
    nil
  end

  def run
    launch = ENV["W4_PATH_LAUNCH"]
    raise "launch" unless launch.matches?(/\A[a-f0-9]{64}\z/)
    # Separate out locals shared a slot in optimized builds. Use one aligned
    # buffer of four FILETIMEs. UInt64[4] preserves the S4 kernel type IDs.
    raise "unexpected FILETIME size" unless sizeof(LibC::FILETIME) == sizeof(UInt64)
    times = uninitialized UInt64[4]
    first = times.to_unsafe.as(LibC::FILETIME*)
    # Int64 offsets use Crystal's pointer primitive even in unoptimized builds.
    if LibC.GetProcessTimes(LibC.GetCurrentProcess, first, first + 1_i64, first + 2_i64, first + 3_i64) == 0
      raise "GetProcessTimes failed"
    end
    created = first.value
    creation = (created.dwHighDateTime.to_u64 << 32) | created.dwLowDateTime.to_u64
    mask = ENV["SIMD_DISABLE_FEATURES"]? || "-"
    trace = CPU.trace?
    raise "path request" unless STDIN.read_string(4) == "PTH1"
    op = OPS[STDIN.read_byte.not_nil!]
    tier = TIERS[STDIN.read_byte.not_nil!]
    n = STDIN.read_bytes(UInt32, IO::ByteFormat::LittleEndian).to_i
    raise "bad length" unless 0 < n <= 1119
    input = Bytes.new(n * (op == OPS[0] ? 2 : 4))
    STDIN.read_fully(input)
    raise "trailing request" if STDIN.read_byte
    output = Bytes.new(op == OPS[2] ? 4 : n * (op == OPS[0] ? 4 : 2), 0xa5_u8)
    order = Slice(UInt32).new(4096, 0_u32)
    ran = "-"
    count = 0_u32
    if trace
      events = CPU.capture_dispatch do
        W4Path.w4_path_begin(order.to_unsafe)
        invoke(op, tier, n, input, output)
        count = W4Path.w4_path_end
      end
      raise "event count" unless events.size == 1
      event = events[0]
      raise "event fields" unless event.op == op && event.n == n && event.requested == tier && event.done.nil?
      ran = event.ran
    else
      W4Path.w4_path_begin(order.to_unsafe)
      invoke(op, tier, n, input, output)
      count = W4Path.w4_path_end
    end
    raise "path overflow" if count > order.size
    puts "W4PATH1\t#{launch}\t#{Process.pid}\t#{creation}\t#{CPU.hardware_features.value}\t#{CPU.features.value}\t#{mask}\t#{trace}\t#{ran}\t#{count}"
    STDOUT.write(input)
    STDOUT.write(output)
    STDOUT.write(order[0, count.to_i].to_unsafe.as(UInt8*).to_slice(count.to_i * 4))
    STDOUT.flush
  end
end

PathCalls.run
