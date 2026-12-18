# The two first-chance read controls from the reviewed PublicProbe.
# Standalone so these children cannot dispatch any library operation.
{% unless flag?(:win32) && flag?(:x86_64) %}
  {% raise "Guard calibration requires Windows x64" %}
{% end %}

require "../../../../spec/support/guard_page"
require "c/errhandlingapi"
require "c/processthreadsapi"

module GuardCalibration
  extend self

  private def leaf(n : UInt32, sub = 0_u32)
    a = b = c = d = 0_u32
    asm("cpuid"
            : "={eax}"(a), "={ebx}"(b), "={ecx}"(c), "={edx}"(d)
            : "{eax}"(n), "{ecx}"(sub)
            : "memory" : "volatile")
    {a, b, c, d}
  end

  private def raw_cpu
    max, vb, vc, vd = leaf(0_u32)
    raise "Missing CPU signature" if max < 1
    signature, _, c1, _ = leaf(1_u32)
    a7, b7, c7, d7 = max >= 7 ? leaf(7_u32) : {0_u32, 0_u32, 0_u32, 0_u32}
    a71 = a7 >= 1 ? leaf(7_u32, 1_u32)[0] : 0_u32
    lo = hi = 0_u32
    if c1.bits_set?(1_u32 << 27)
      asm("xgetbv"
              : "={eax}"(lo), "={edx}"(hi)
              : "{ecx}"(0_u32)
              : "memory" : "volatile")
    end
    {vb, vd, vc, signature, max, c1, a7, b7, c7, d7, a71, lo.to_u64 | (hi.to_u64 << 32)}.join(",")
  end

  private def header
    raise "Unexpected mask or trace" if ENV["SIMD_DISABLE_FEATURES"]? || ENV["SIMD_TRACE_DISPATCH"]?
    launch = ENV["W4_PUBLIC_LAUNCH"]
    raise "unexpected FILETIME size" unless sizeof(LibC::FILETIME) == sizeof(UInt64)
    times = uninitialized UInt64[4]
    first = times.to_unsafe.as(LibC::FILETIME*)
    # Int64 offsets use Crystal's pointer primitive even in unoptimized builds.
    if LibC.GetProcessTimes(LibC.GetCurrentProcess, first, first + 1_i64, first + 2_i64, first + 3_i64) == 0
      raise "GetProcessTimes failed"
    end
    created = first.value
    creation = (created.dwHighDateTime.to_u64 << 32) | created.dwLowDateTime.to_u64
    puts "W4GUARD1\t#{raw_cpu}\t-\tfalse\t#{Process.pid}\t#{creation}\twin32\t#{launch}"
  end

  @@fault = 0_u64

  def on_fault(info : LibC::EXCEPTION_POINTERS*) : Int32
    rec = info.value.exceptionRecord.value
    if rec.exceptionCode == 0xC0000005_u32 && rec.numberParameters >= 2 &&
       rec.exceptionInformation[0] == 0 && rec.exceptionInformation[1] == @@fault
      LibC.ExitProcess(86_u32)
    end
    0
  end

  def calibrate(start)
    header
    edge = start ? SIMDTestSupport.guarded_start : SIMDTestSupport.guarded_end
    p = start ? edge - 1 : edge
    @@fault = p.address
    hook = LibC.AddVectoredExceptionHandler(1_u32, ->GuardCalibration.on_fault(LibC::EXCEPTION_POINTERS*))
    raise "guard handler" if hook.null?
    puts "CALIBRATE\t#{start ? "start" : "end"}\tread\t#{edge.address}\t#{@@fault}"
    STDOUT.flush
    puts p.value
    raise "missing guard fault"
  end
end

abort "Expected one calibration" unless ARGV.size == 1 && ARGV.first.in?("--calibrate-start", "--calibrate-end")
GuardCalibration.calibrate(ARGV.first == "--calibrate-start")
