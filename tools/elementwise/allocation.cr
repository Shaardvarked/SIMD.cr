# Build with the default Boehm collector. Run without arguments for the
# pilot and both positive controls. Each case starts a fresh process.
# Repeat with SIMD_DISABLE_FEATURES=all to exercise the fallback.
require "../../src/SIMD"
require "./comparison"

module Elementwise::Allocation
  extend self

  REPEATS = 4096
  @@held : Bytes? = nil

  @[NoInline]
  def allocate
    @@held = Bytes.new(64, 1_u8)
  end

  def measure(op, dst : Slice(T), expected, control, &) forall T
    # Prepare the collector before the first public operation.
    GC.stats
    GC.collect
    start = GC.stats.total_bytes
    allocate if control
    yield
    first = GC.stats.total_bytes - start
    raise "first result" unless Elementwise::Comparison.same_slice?(op, dst, expected)
    dst.fill(T.new(999))
    start = GC.stats.total_bytes
    REPEATS.times do
      allocate if control == "always"
      yield
    end
    repeated = GC.stats.total_bytes - start
    raise "repeated result" unless Elementwise::Comparison.same_slice?(op, dst, expected)

    ok = case control
         when "once"   then first >= 64 && repeated == 0
         when "always" then first >= 64 && repeated >= 64 * REPEATS
         else               first == 0 && repeated == 0
         end
    puts "#{ARGV.join(" ")} first=#{first} next_#{REPEATS}=#{repeated}"
    raise "allocation control failed" unless ok
  end

  def buffer(type : T.class, n, offset = 0) forall T
    arena = Slice(T).new(n + 1026, T.new(999))
    delta = (4096 - arena.to_unsafe.address % 4096).to_i
    data = arena[(delta + offset) // sizeof(T), n]
    raise "placement" unless data.to_unsafe.address % 4096 == offset
    data
  end

  def probe
    name, length, placement, form = ARGV
    control = ARGV[4]?
    raise "unknown control" unless {nil, "once", "always"}.includes?(control)
    n, offset = length.to_i, placement.to_i
    raise "invalid case" unless 1 <= n <= 16384 && {0, 8}.includes?(offset)
    backend = SIMD::Backend.parse(form) unless form == "default"
    case name
    when "add"
      a = buffer(Float32, n)
      b = buffer(Float32, n)
      d = buffer(Float32, n, offset)
      expected = Slice(Float32).new(n) do |i|
        a[i] = (i &* 37 &+ 11).to_f32
        b[i] = (i &* 91 &+ 200).to_f32
        a[i] + b[i]
      end
      measure(:add, d, expected, control) do
        asm("" :: "r"(a.to_unsafe), "r"(b.to_unsafe), "r"(d.to_unsafe) : "memory" : "volatile")
        backend ? SIMD.add(d, a, b, backend: backend) : SIMD.add(d, a, b)
      end
    when "select_bits"
      m = buffer(UInt32, n)
      a = buffer(UInt32, n)
      b = buffer(UInt32, n)
      d = buffer(UInt32, n, offset)
      expected = Slice(UInt32).new(n) do |i|
        m[i] = (i &* 37 &+ 11).to_u32!
        a[i] = (i % 64).to_u32!
        b[i] = (i % 64 + 63).to_u32!
        (m[i] & a[i]) | (~m[i] & b[i])
      end
      measure(:select_bits, d, expected, control) do
        asm("" :: "r"(m.to_unsafe), "r"(a.to_unsafe), "r"(b.to_unsafe), "r"(d.to_unsafe) : "memory" : "volatile")
        backend ? SIMD.select_bits(d, m, a, b, backend: backend) : SIMD.select_bits(d, m, a, b)
      end
    else
      raise "unknown operation"
    end
  end

  def run_case(*args)
    status = Process.run(Process.executable_path.not_nil!, args.to_a, output: STDOUT, error: STDERR)
    raise "failed #{args}" unless status.success?
  end

  def run
    raise "tracing enabled" if SIMD::CPU.trace?
    return probe unless ARGV.empty?
    puts "target=#{Crystal::TARGET_TRIPLE} crystal=#{Crystal::VERSION} llvm=#{Crystal::LLVM_VERSION} mask=#{ENV["SIMD_DISABLE_FEATURES"]? || "none"}"
    run_case("add", "8", "8", "default", "once")
    run_case("add", "8", "8", "default", "always")
    {"add", "select_bits"}.each do |op|
      {1, 2, 4, 8, 16, 33, 16384}.each do |n|
        {"0", "8"}.each do |offset|
          run_case(op, n.to_s, offset, "default")
          run_case(op, n.to_s, offset, "Auto")
        end
      end
    end
  end
end

Elementwise::Allocation.run
