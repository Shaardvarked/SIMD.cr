# W4N3 is a separate process image. Its pre-trace sample and outer sample
# must agree. W4N2 stays frozen for historical observation replay.
require "../../../../src/simd"
require "c/processthreadsapi"

module SIMD::CPU
  @@w4_exit = 0_u32
  @@w4_event : DispatchEvent? = nil

  @[AlwaysInline]
  def self.trace_dispatch(op : String, n : Int, requested : SIMD::Backend, ran : String, done : Int? = nil) : Nil
    asm("stmxcsr ($0)" :: "r"(pointerof(@@w4_exit)) : "memory" : "volatile")
    previous_def
  end

  def self.w4_record
    # Use fixed storage. A second hit invalidates the measurement.
    @@dispatch_sink = ->(event : DispatchEvent) do
      raise "duplicate dispatch" if @@w4_event
      @@w4_event = event
      nil
    end
  end

  def self.w4_begin
    @@w4_exit = UInt32::MAX
    @@w4_event = nil
  end

  def self.w4_end(after)
    event = @@w4_event || raise "missing dispatch"
    raise "dispatch changed MXCSR" unless @@w4_exit == after
    {@@w4_exit, event}
  end
end

module W4Calls
  extend self
  alias Tier = SIMD::Backend
  alias CPU = SIMD::CPU

  TIERS  = {Tier::Auto, Tier::Scalar, Tier::SSE2, Tier::AVX2, Tier::AVX512}
  ROUTES = %w(scalar sse2 f16c_128 avx2 avx2_fma avx2_f16c avx2_f16c_fma avx512 avx512bf16 avx512fp16)
  OPS    = %w(FP16.to_f32 FP16.from_f32 FP16.dot_f32 FP16.l2_squared_f32 FP16.add FP16.sub FP16.mul FP16.div FP16.fma BF16.to_f32 BF16.from_f32 BF16.dot_f32 BF16.l2_squared_f32 BF16.add BF16.sub BF16.mul BF16.div BF16.fma)
  CLEAN  = 0x1f80_u32

  @[NoInline]
  private def invoke(op, tier, n, input, output)
    first = input.to_unsafe.as(UInt16*)
    a = Slice.new(first, n, read_only: true)
    dst = Slice.new(output.to_unsafe.as(UInt16*), output.size // 2)
    {% begin %}
    case op
    {% for type in [SIMD::FP16, SIMD::BF16] %}
      {% for method in %w(to_f32 from_f32 dot_f32 l2_squared_f32 add sub mul div fma) %}
        when {{(type.stringify.split("::").last + "." + method).stringify.id}}
          {% if method == "to_f32" %}
            {{type}}.to_f32(Slice.new(output.to_unsafe.as(Float32*), n), a, backend: tier)
          {% elsif method == "from_f32" %}
            {{type}}.from_f32(dst, Slice.new(input.to_unsafe.as(Float32*), n, read_only: true), backend: tier)
          {% else %}
            b = Slice.new(first + n, n, read_only: true)
            {% if method == "dot_f32" || method == "l2_squared_f32" %}
              result = {{type}}.{{method.id}}(a, b, backend: tier)
              output.to_unsafe.as(UInt32*).value = result.unsafe_as(UInt32)
            {% elsif method == "fma" %}
              c = Slice.new(first + 2*n, n, read_only: true)
              {{type}}.fma(dst, a, b, c, backend: tier)
            {% else %}
              {{type}}.{{method.id}}(dst, a, b, backend: tier)
            {% end %}
          {% end %}
      {% end %}
    {% end %}
    else
      raise "unknown operation"
    end
    {% end %}
    nil
  end

  private def observe(op, tier, n, input, output)
    saved = before = after = 0_u32
    clean = CLEAN
    asm("stmxcsr ($0)" :: "r"(pointerof(saved)) : "memory" : "volatile")
    raise "unexpected controls" unless saved & 0xffffffc0 == CLEAN
    begin
      asm("ldmxcsr ($0)
           stmxcsr ($1)" :: "r"(pointerof(clean)), "r"(pointerof(before)) : "memory" : "volatile")
      raise "dirty entry" unless before == CLEAN
      invoke(op, tier, n, input, output)
      asm("stmxcsr ($0)" :: "r"(pointerof(after)) : "memory" : "volatile")
      raise "changed controls" unless after & 0xffffffc0 == CLEAN
    ensure
      asm("ldmxcsr ($0)" :: "r"(pointerof(saved)) : "memory" : "volatile")
    end
    {before, after}
  end

  private def word
    STDIN.read_bytes(UInt32, IO::ByteFormat::LittleEndian)
  end

  private def write(*args)
    args.each { |v| STDOUT.write_bytes(v, IO::ByteFormat::LittleEndian) }
  end

  def run
    launch = ENV["W4_NUMERIC_LAUNCH"]
    raise "launch ID" unless launch.bytesize == 64 && launch.each_byte.all? { |b| (48..57).includes?(b) || (97..102).includes?(b) }
    mask = ENV["SIMD_DISABLE_FEATURES"]? || "-"
    trace = CPU.trace?
    CPU.w4_record if trace
    STDOUT.sync = false
    raise "unexpected FILETIME size" unless sizeof(LibC::FILETIME) == sizeof(UInt64)
    times = uninitialized UInt64[4]
    first = times.to_unsafe.as(LibC::FILETIME*)
    # Int64 offsets use Crystal's pointer primitive even in unoptimized builds.
    if LibC.GetProcessTimes(LibC.GetCurrentProcess, first, first + 1_i64, first + 2_i64, first + 3_i64) == 0
      raise "GetProcessTimes failed"
    end
    created = first.value
    creation = (created.dwHighDateTime.to_u64 << 32) | created.dwLowDateTime.to_u64
    puts "W4N3\t#{launch}\t#{Process.pid}\t#{creation}\t#{CPU.hardware_features.value}\t#{CPU.features.value}\t#{mask}\t#{trace}"
    raise "bad magic" unless STDIN.read_string(4) == "W4N3"
    calls = word
    raise "request size" unless 0 < calls <= 1_000_000
    calls.times do |i|
      raise "request order" unless word == i
      code = STDIN.read_byte.not_nil!
      kind = STDIN.read_byte.not_nil!
      n = word.to_i
      raise "input length" unless 0 < n <= 200_000
      raise "opcode or tier" unless code < OPS.size && kind < TIERS.size
      op = OPS[code]
      tier = TIERS[kind]
      method = code % 9
      input = Bytes.new(n * (method == 0 ? 2 : method == 8 ? 6 : 4))
      STDIN.read_fully(input)
      output = Bytes.new(method == 0 ? n*4 : method.in?(2, 3) ? 4 : n*2, 0xa5_u8)
      before = after = 0_u32
      route = 255_u8
      if trace
        CPU.w4_begin
        before, outer = observe(op, tier, n, input, output)
        after, event = CPU.w4_end(outer)
        raise "event fields" unless event.op == op && event.n == n && event.requested == tier && event.done.nil?
        route = ROUTES.index!(event.ran).to_u8
      else
        before, after = observe(op, tier, n, input, output)
      end
      write(i, code, kind, n.to_u32)
      STDOUT.write(input)
      write(route, before, after)
      STDOUT.write(output)
    end
    raise "trailing input" if STDIN.read_byte
    STDOUT.flush
  end
end

W4Calls.run
