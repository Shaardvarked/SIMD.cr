# Real Slice validation and dispatch observer. This is a separate process
# from both the ordinary linked image and the internal path companion.
{% unless flag?(:win32) && flag?(:x86_64) %}
  {% raise "Public observation requires Windows x64" %}
{% end %}

require "../../../../src/simd"
require "../../../../spec/support/guard_page"
{% if flag?(:win32) %}
  require "c/errhandlingapi"
  require "c/processthreadsapi"
{% end %}

module PublicProbe
  extend self

  alias Backend = SIMD::Backend
  alias CPU = SIMD::CPU

  OPS      = %w(to_f32 from_f32 dot_f32 l2_squared_f32 add sub mul div fma)
  READONLY = "destination slice is read-only"
  NEGATIVE = "length must be non-negative"
  MISMATCH = "length mismatch"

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

  # Each check compares the entire backing allocation against an
  # independent expected copy, including canaries.
  private def invoke(name, pointers, lengths, read_only, backend)
    result = 0_u32
    dest, y, z, w = pointers
    nx, ny, nz, nw = lengths
    a = Slice.new(y.as(UInt16*), ny, read_only: true)
    b = Slice.new(z.as(UInt16*), nz, read_only: true)
    c = Slice.new(w.as(UInt16*), nw, read_only: true)
    d = Slice.new(dest.as(UInt16*), nx, read_only: read_only)
    {% begin %}
    case name
    {% for type in [SIMD::FP16, SIMD::BF16] %}
      {% for method in %w(to_f32 from_f32 dot_f32 l2_squared_f32 add sub mul div fma) %}
        when {{(type.stringify.split("::").last + "." + method).stringify.id}}
          {% if method == "to_f32" %}
            {{type}}.to_f32(Slice.new(dest.as(Float32*), nx, read_only: read_only), a, backend: backend)
          {% elsif method == "from_f32" %}
            {{type}}.from_f32(d, Slice.new(y.as(Float32*), ny, read_only: true), backend: backend)
          {% elsif method == "dot_f32" || method == "l2_squared_f32" %}
            result = {{type}}.{{method.id}}(d, a, backend: backend).unsafe_as(UInt32)
          {% elsif method == "fma" %}
            {{type}}.fma(d, a, b, c, backend: backend)
          {% else %}
            {{type}}.{{method.id}}(d, a, b, backend: backend)
          {% end %}
      {% end %}
    {% end %}
    else
      raise "unknown entry"
    end
    {% end %}
    result
  end

  private def check(name, n, offsets, lengths, read_only, backend, reason, capture)
    method = name.split('.').last
    reduce = method.in?("dot_f32", "l2_squared_f32")
    widths = {method == "to_f32" ? 4 : 2, method == "from_f32" ? 4 : 2, 2, 2}
    count = method == "fma" ? 4 : (OPS.index!(method) >= 4 ? 3 : 2)
    raise "bad extent" unless (0..1119).includes?(n)
    storage = Bytes.new(offsets.max + 4*n + 128, 0xA5_u8)
    ptr = storage.to_unsafe
    one = name.starts_with?("FP16") ? 0x3C00_u16 : 0x3F80_u16
    # For exact aliases, +1 * +1 and +1 / +1 can hide a skipped store.
    # Both inputs are +2 even if they share the same storage.
    aliased = reason.nil? && n > 0 && method.in?("mul", "div") &&
              (offsets[0] == offsets[1] || offsets[0] == offsets[2])
    count.times do |i|
      at = ptr + offsets[i]
      raise "alignment" unless at.address % widths[i] == 0
      raise "wrong adjacency" unless at.address - ptr.address == offsets[i]
      next if i == 0 && !reduce
      if widths[i] == 4
        Slice.new(at.as(Float32*), n).fill(1_f32)
      else
        Slice.new(at.as(UInt16*), n).fill(aliased ? 0x4000_u16 : one)
      end
    end
    before = storage.dup
    original = storage[offsets[0], 2*n].hexstring if aliased
    expected = 0_u32
    if reason.nil?
      output = before.to_unsafe + offsets[0]
      if method == "to_f32"
        Slice.new(output.as(Float32*), n).fill(1_f32)
      elsif reduce
        expected = n.to_f32.unsafe_as(UInt32) if method == "dot_f32"
      else
        word = case method
               when "sub"        then 0_u16
               when "add", "fma" then 0x4000_u16
               when "mul"        then aliased ? (name.starts_with?("FP16") ? 0x4400_u16 : 0x4080_u16) : one
               else                   one
               end
        Slice.new(output.as(UInt16*), n).fill(word)
      end
    end
    error = nil
    result = 0_u32
    call = -> {
      begin
        result = invoke(name, offsets.map { |offset| ptr + offset }, lengths, read_only || reduce, backend)
      rescue ex : ArgumentError
        raise ex unless ex.class == ArgumentError
        error = ex.message
      end
      nil
    }
    if capture
      events = CPU.capture_dispatch { call.call }
    else
      raise "unexpected active sink" if CPU.trace?
      call.call
      events = [] of CPU::DispatchEvent
    end
    raise "#{name} #{backend} #{offsets} #{lengths} expected #{reason}, got #{error}" unless error == reason
    raise "storage change #{name} #{offsets} #{lengths}" unless storage == before
    raise "reduction result" unless result == expected
    dispatched = !reason && n > 0
    raise "event count" unless events.size == (capture && dispatched ? 1 : 0)
    if ARGV.first? == "--validation-list"
      bytes = original ? "\t#{original}\t#{storage[offsets[0], 2*n].hexstring}" : ""
      puts "#{name}\t#{n}:#{offsets.join(",")}:#{lengths.join(",")}:#{read_only}:#{backend}:#{reason || "ok"}#{bytes}"
    end
    if event = events.first?
      raise "event identity" unless event.op == name && event.n == n && event.requested == backend && event.done.nil?
      return CPU.format_event(event)
    end
    "-"
  end

  private def place(name, offsets, n, error : String? = nil)
    check(name, n, offsets, {n, n, n, n}, false, Backend::Auto, error, true)
  end

  def validation
    header if ARGV.first? == "--validation-list"
    # Exercise constructor and API rejection independently. This constructor
    # accepts a negative size in the supported Crystal releases.
    empty = Bytes.new(1)
    neg = Slice.new(empty.to_unsafe, -1)
    raise "negative Slice unavailable" unless neg.size == -1
    checks = 0
    {"FP16", "BF16"}.each do |type|
      OPS.each do |op|
        name = "#{type}.#{op}"
        reduce = op.in?("dot_f32", "l2_squared_f32")
        convert = op.in?("to_f32", "from_f32")
        count = reduce || convert ? 2 : (op == "fma" ? 4 : 3)
        offsets = [128, 130, 512, 1024]
        offsets[1] = 132 if op == "from_f32"
        n = 8
        unsupported = Backend::SVE
        raise "SVE guard requires unsupported backend" if CPU.supported?(unsupported)
        check(name, n, offsets, {-1, n, n, n}, true, unsupported, "unsupported SIMD backend for this CPU/OS: SVE", true)
        check(name, n, offsets, {-1, n, n, n}, true, Backend::Auto, NEGATIVE, true)
        check(name, n, offsets, {n, n - 1, n, n}, true, Backend::Auto, MISMATCH, true)
        check(name, 0, offsets, {0, 0, 0, 0}, false, Backend::Auto, nil, true)
        checks += 4
        unless reduce
          check(name, 0, offsets, {0, 0, 0, 0}, true, Backend::Auto, READONLY, true)
          check(name, n, offsets, {n, n, n, n}, true, Backend::Auto, READONLY, true)
          checks += 2
        end
        {8, 44}.each do |len|
          ds = op == "to_f32" ? 4 : 2
          ss = op == "from_f32" ? 4 : 2
          distant = [512, 1024, 1536, 2048]
          place(name, distant, len)
          place(name, [512 + ds, 1024 + ss, 1538, 2050], len)
          checks += 2
          if count > 2
            place(name, [512, 1024, 1026, 1028], len)
            checks += 1
            (1...(1 << (count - 1))).each do |mask|
              at = distant.dup
              (1...count).each { |i| at[i] = at[0] if mask.bit(i - 1) == 1 }
              place(name, at, len)
              checks += 1
            end
          end
          (1...count).each do |i|
            {-1, 1}.each do |direction|
              {-2, 0, 2}.each do |delta|
                extent = len * (direction < 0 ? ss : ds)
                offset = direction * (extent + delta)
                at = distant.dup
                at[0] += (-offset) % ss
                at[i] = at[0] + offset
                raise "placement" unless at[i] - at[0] == offset
                error = if delta < 0 && !reduce
                          convert ? "overlapping destination and source are not supported" : "partial overlap with destination is not supported"
                        end
                place(name, at, len, error)
                checks += 1
              end
            end
          end
          if convert || reduce
            place(name, [512, 512, 1536, 2048], len, convert ? "overlapping destination and source are not supported" : nil)
            checks += 1
          end
        end
      end
    end
    puts "PASS 18 roots #{checks} slice checks"
  end

  # Physical start and end boundaries get distinct child processes. Use one
  # guard per stream, since conversions have unequal element widths.
  def guards(start)
    header
    pages = [] of UInt8*
    total = 0
    begin
      4.times { pages << (start ? SIMDTestSupport.guarded_start : SIMDTestSupport.guarded_end) }
      {"FP16", "BF16"}.each do |type|
        OPS.each do |op|
          name = "#{type}.#{op}"
          reduce = op.in?("dot_f32", "l2_squared_f32")
          one = type == "FP16" ? 0x3C00_u16 : 0x3F80_u16
          sizes = [op == "to_f32" ? 4 : 2, op == "from_f32" ? 4 : 2, 2, 2]
          Backend.values.each do |backend|
            next unless CPU.supported?(backend)
            ARGV[1..].each do |length|
              n = length.to_i
              raise "guard size" unless n.in?(1..1119) && 4*n + 8 <= SIMDTestSupport.guarded_bytes
              pointers = pages.map_with_index do |p, i|
                width = sizes[i]
                at = start ? p : p - n*width
                raise "alignment" unless at.address % width == 0
                pad = start ? at + n*width : at - 8
                Bytes.new(pad, 8).fill(0xAA_u8)
                if !reduce && i == 0
                  Bytes.new(at, width*n).fill(0xA5_u8)
                elsif width == 4
                  Slice.new(at.as(Float32*), n).fill(1_f32)
                else
                  Slice.new(at.as(UInt16*), n).fill(one)
                end
                at
              end
              result = invoke(name, pointers, {n, n, n, n}, reduce, backend)
              expected = op == "dot_f32" ? n.to_f32.unsafe_as(UInt32) : 0_u32
              raise "guard reduction" unless result == expected
              pointers.each_with_index do |at, i|
                width = sizes[i]
                pad = start ? at + n*width : at - 8
                raise "guard padding" unless Bytes.new(pad, 8).all?(&.==(0xAA_u8))
                if width == 4
                  raise "guard f32" unless Slice.new(at.as(Float32*), n).all?(&.==(1_f32))
                else
                  want = one
                  if i == 0
                    want = 0_u16 if op == "sub"
                    want = 0x4000_u16 if op.in?("add", "fma")
                  end
                  raise "guard half" unless Slice.new(at.as(UInt16*), n).all?(&.==(want))
                end
              end
              total += 1
            end
          end
        end
      end
    ensure
      pages.each { |p| start ? SIMDTestSupport.release_guarded_start(p) : SIMDTestSupport.release_guarded_end(p) }
    end
    raise "empty guard run" if total == 0
    puts "PASS #{start ? "start" : "end"} #{total} guarded calls"
  end

  {% if flag?(:win32) %}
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
      # Single-use Windows child. Exit 86 only on an exact read violation.
      header
      edge = start ? SIMDTestSupport.guarded_start : SIMDTestSupport.guarded_end
      p = start ? edge - 1 : edge
      @@fault = p.address
      hook = LibC.AddVectoredExceptionHandler(1_u32, ->PublicProbe.on_fault(LibC::EXCEPTION_POINTERS*))
      raise "guard handler" if hook.null?
      puts "CALIBRATE\t#{start ? "start" : "end"}\tread\t#{edge.address}\t#{@@fault}"
      STDOUT.flush
      puts p.value
      raise "missing guard fault"
    end
  {% end %}

  private def header
    mask = ENV["SIMD_DISABLE_FEATURES"]? || "-"
    trace = ENV["SIMD_TRACE_DISPATCH"]? == "1"
    initial = {CPU.hardware_features.value, CPU.features.value}
    raise "trace configuration" unless trace == CPU.trace?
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
    puts "W4PUBLIC2\t#{raw_cpu}\t#{initial[0]}\t#{initial[1]}\t#{mask}\t#{trace}\t#{Process.pid}\t#{creation}\twin32\t#{launch}"
    {mask, trace, initial}
  end

  def stderr_probe
    header
    raise "expected default dispatch sink" unless CPU.trace?
    values = Slice.new(44, 0x3C00_u16)
    result = Slice.new(44, 0_u16)
    SIMD::FP16.add(result, values, values, backend: Backend::Auto)
    raise "trace result" unless result.all?(&.==(0x4000_u16))
    puts "END"
  end

  def matrix
    mask, trace, initial = header
    ENV["SIMD_DISABLE_FEATURES"] = mask == "all" ? "avx2" : "all"
    STDIN.each_line do |line|
      name, backend_name, size = line.split('\t')
      backend = Backend.parse(backend_name)
      n = size.to_i
      reason = CPU.supported?(backend) ? nil : "unsupported SIMD backend for this CPU/OS: #{backend}"
      event = check(name, n, [128, 5120, 10240, 15360], {n, n, n, n}, false, backend, reason, trace)
      puts "#{line}\t#{reason ? "reject" : (n == 0 ? "empty" : "ok")}\t#{event}"
    end
    raise "feature word changed after initialization" unless initial == {CPU.hardware_features.value, CPU.features.value}
    puts "END"
  end
end

if ARGV == ["--validation"] || ARGV == ["--validation-list"]
  PublicProbe.validation
elsif ARGV == ["--stderr"]
  PublicProbe.stderr_probe
elsif ARGV == ["--matrix"]
  PublicProbe.matrix
else
  case ARGV.first?
  when "--guard-start", "--guard-end"
    PublicProbe.guards(ARGV.first == "--guard-start")
  when "--calibrate-start", "--calibrate-end"
    {% if flag?(:win32) %}
      PublicProbe.calibrate(ARGV.first == "--calibrate-start")
    {% else %}
      abort "Windows calibration only"
    {% end %}
  else
    abort "use --validation, --matrix or --guard-{start,end} with lengths"
  end
end
