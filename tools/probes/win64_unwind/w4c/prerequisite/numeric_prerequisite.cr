# Initialized companion. Verify suitability, linked paths and capabilities
# independently per process. It does not measure ordinary-image preservation.
require "./numeric_widen"

# Single-threaded diagnostic only. Sample inside the traced reduction, before
# the real dispatcher can process the event. The outer sample checks neutrality.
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

  def self.w4_rejected
    raise "rejection trace" unless @@w4_event.nil? && @@w4_exit == UInt32::MAX
  end
end

module W4Prerequisite
  extend self

  alias CPU = SIMD::CPU
  alias Tier = SIMD::Backend
  alias FP = SIMD::FP16
  alias Words = Slice(UInt16)

  FALLBACK = {0, 0x8000, 1, 0x3c00, 0x7c00, 0x7c01, 0xfc01, 0xfe01}
  ROUTES   = {"avx512", "avx2_f16c", "scalar", "avx2_f16c_fma"}

  private def leaf(n : UInt32, sub = 0_u32)
    a = b = c = d = 0_u32
    asm("cpuid"
            : "={eax}"(a), "={ebx}"(b), "={ecx}"(c), "={edx}"(d)
            : "{eax}"(n), "{ecx}"(sub)
            : "memory" : "volatile")
    {a, b, c, d}
  end

  private def host
    maximum = leaf(0_u32)[0]
    raise "CPUID leaf 7 unavailable" if maximum < 7
    c1 = leaf(1_u32)[2]
    a7, b7, c7, d7 = leaf(7_u32)
    a71 = a7 >= 1 ? leaf(7_u32, 1_u32)[0] : 0_u32
    raise "AVX/F16C/FMA/OSXSAVE" unless c1.bits_set?(0x3800_1000_u32)
    raise "AVX2/AVX512" unless b7.bits_set?(0xc003_0020_u32)
    lo = hi = 0_u32
    asm("xgetbv"
            : "={eax}"(lo), "={edx}"(hi)
            : "{ecx}"(0_u32)
            : "memory" : "volatile")
    raise "XCR0" unless lo.bits_set?(0xe6_u32)
    {maximum, c1, a7, b7, c7, d7, a71, lo.to_u64 | (hi.to_u64 << 32)}.join(",")
  end

  @[NoInline]
  private def invoke(a, b, tier, dot)
    dot ? FP.dot_f32(a, b, backend: tier) : FP.l2_squared_f32(a, b, backend: tier)
  end

  @[NoInline]
  private def observe(a, b, tier, dot)
    saved = before = after = 0_u32
    clean = W4Widen::CLEAN
    asm("stmxcsr ($0)" :: "r"(pointerof(saved)) : "memory" : "volatile")
    raise "unexpected numerical controls" unless saved & 0xffc0 == clean
    begin
      asm("ldmxcsr ($0)
           stmxcsr ($1)" :: "r"(pointerof(clean)), "r"(pointerof(before)) : "memory" : "volatile")
      raise "dirty entry" unless before == clean
      result = invoke(a, b, tier, dot)
      asm("stmxcsr ($0)" :: "r"(pointerof(after)), "x"(result) : "memory" : "volatile")
    ensure
      asm("ldmxcsr ($0)" :: "r"(pointerof(saved)) : "memory" : "volatile")
    end
    {result.unsafe_as(UInt32), before, after}
  end

  private def route(n, tier)
    return 0_u8 if CPU.avx512? && CPU.fma? && (tier == Tier::AVX512 || n >= 16)
    return 3_u8 if n >= 8 && CPU.f16c_fma?
    return 1_u8 if n >= 8 && CPU.f16c_avx2?
    2_u8
  end

  private def measured(a, b, tier, dot, expected)
    return observe(a, b, tier, dot) unless CPU.trace?
    CPU.w4_begin
    result, before, after = observe(a, b, tier, dot)
    status, e = CPU.w4_end(after)
    op = dot ? "FP16.dot_f32" : "FP16.l2_squared_f32"
    raise "trace fields" unless e.op == op && e.n == a.size && e.requested == tier && e.ran == ROUTES[expected] && e.done.nil?
    {result, before, status}
  end

  private def write(values)
    values.each { |x| STDOUT.write_bytes(x, IO::ByteFormat::LittleEndian) }
  end

  private def exhaustive(tier, wide)
    a = Words.new(17, 0_u16)
    b = Words.new(17, 0_u16)
    ran = route(17, tier)
    path = ran == 0 ? W4Widen::PATH : (ran == 1 ? 0_u8 : 2_u8)
    index = 0_u32
    (wide ? 65_536 : FALLBACK.size).times do |i|
      h = (wide ? i : FALLBACK[i]).to_u16
      2.times do |side|
        a[16], b[16] = side == 0 ? {h, 0x3c00_u16} : {0x3c00_u16, h}
        2.times do |op|
          write({index, h, (tier == Tier::Auto ? 0_u8 : 1_u8), op.to_u8, side.to_u8, 17_u8, 16_u8, path, ran})
          STDOUT.write(a.to_unsafe.as(UInt8*).to_slice(34))
          STDOUT.write(b.to_unsafe.as(UInt8*).to_slice(34))
          write(measured(a, b, tier, op == 0, ran))
          index += 1
        end
      end
    end
  end

  private def threshold(a, b, tier)
    ran = route(a.size, tier)
    write({a.size.to_u16, ran})
    STDOUT.write(a.to_unsafe.as(UInt8*).to_slice(a.size * 2))
    STDOUT.write(b.to_unsafe.as(UInt8*).to_slice(b.size * 2))
    write(measured(a, b, tier, true, ran))
    write(measured(a, b, tier, false, ran))
  end

  private def boundaries(tier)
    {1..33, 496..543}.each do |range|
      range.each do |n|
        a = Words.new(n, 0_u16)
        b = Words.new(n, 0_u16)
        a[0], b[0] = 0x4000_u16, 0x4200_u16 if n > 1
        a[-1], b[-1] = 0x3800_u16, 0xbc00_u16
        threshold(a, b, tier)
        a.fill(0x3c00_u16)
        b.fill(0x4000_u16)
        threshold(a, b, tier)
        (n - n % 16...n).each do |i|
          a[i], b[i] = 0x4400_u16, 0x3c00_u16
          threshold(a, b, tier)
          a[i], b[i] = 0x3c00_u16, 0x4000_u16
        end
      end
    end
  end

  private def reject_explicit
    a, b = Words.new(17, 0_u16), Words.new(17, 0_u16)
    # Keep the process's original trace state. capture_dispatch would install
    # a sink even in a plain process. The traced process already has w4_record.
    {true, false}.each do |dot|
      CPU.w4_begin
      traced = CPU.trace?
      begin
        invoke(a, b, Tier::AVX512, dot)
        raise "AVX512 accepted"
      rescue ex : ArgumentError
        raise ex unless ex.message == "unsupported SIMD backend for this CPU/OS: AVX512"
      end
      CPU.w4_rejected
      raise "changed rejection trace" unless CPU.trace? == traced
      op = dot ? "FP16.dot_f32" : "FP16.l2_squared_f32"
      puts "REJECT #{op} #{traced}"
    end
  end

  def run
    side = ARGV.size == 1 ? ARGV[0] : raise "side"
    mask = ENV["SIMD_DISABLE_FEATURES"]?
    raise "ineligible source" unless W4Widen::PATH == 0 ? side == "H0" : side.in?("P", "G")
    raise "masked H0" if side == "H0" && mask
    wide = mask.nil? || mask == "f16c"
    raise "invalid fallback" unless wide || (side == "G" && mask.in?("fma", "fma,f16c"))
    raise "stale features" unless CPU.avx512? == wide && CPU.fma? == wide && CPU.f16c? == !(mask.try(&.includes?("f16c")) || false)
    STDOUT.sync = false
    puts "#{host}\t#{CPU.hardware_features.value}\t#{CPU.features.value}\t#{mask || "-"}\t#{CPU.trace?}\t#{Process.pid}\t#{side}"
    CPU.w4_record if CPU.trace?
    wide ? W4Widen.run : reject_explicit
    {Tier::Auto, Tier::AVX512}.each do |tier|
      next if tier == Tier::AVX512 && !wide
      exhaustive(tier, wide)
      boundaries(tier)
    end
    STDOUT.flush
  end
end

W4Prerequisite.run
