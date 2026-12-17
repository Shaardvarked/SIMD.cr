# Initialized diagnostic companion only. Its output is the DIRECT stream
# from numeric_stream.py. It gives no ordinary-image ABI or unwind evidence.
require "../../../../src/simd/half_float"

{% unless flag?(:x86_64) && flag?(:win32) %}
  {% raise "W4 helper sweep requires Windows x64" %}
{% end %}

module W4Widen
  CLEAN = 0x1f80_u32
  {% if SIMD::HalfFloatDetail.class.has_method?(:fp16_to_f32_vcvtph2ps_evex) %}
    PATH = 1_u8
  {% else %}
    PATH = 0_u8
  {% end %}

  private def self.check_host
    mask = ENV["SIMD_DISABLE_FEATURES"]?
    raise "unexpected helper mask" unless mask.nil? || (PATH == 1 && mask == "f16c")
    raw = SIMD::CPU.hardware_features
    unless raw.avx512? && raw.avx2? && raw.f16c? && raw.fma?
      raise "ineligible helper host"
    end
    expected = mask ? raw & ~SIMD::CPU::Feature::F16C : raw
    raise "stale feature word" unless expected == SIMD::CPU.features
    raise "ineligible conversion" unless SIMD::CPU.avx512? && SIMD::CPU.fma? && (PATH == 1 || SIMD::CPU.f16c?)
  end

  @[NoInline]
  private def self.sample(h : UInt16, before : Pointer(UInt32), after : Pointer(UInt32)) : Float32
    clean = CLEAN
    input = 0_u32
    # Dependency on input prevents hoisting the conversion across the clear.
    asm("ldmxcsr ($1)
         stmxcsr ($2)
         movl $3, $0"
            : "=r"(input)
            : "r"(pointerof(clean)), "r"(before), "r"(h.to_u32)
            : "memory" : "volatile")
    raise "dirty entry" unless before.value == CLEAN
    result = 0.0_f32
    {% if SIMD::HalfFloatDetail.class.has_method?(:fp16_to_f32_vcvtph2ps_evex) %}
      result = SIMD::HalfFloatDetail.fp16_to_f32_vcvtph2ps_evex(input.to_u16!)
    {% else %}
      result = SIMD::HalfFloatDetail.fp16_to_f32_vcvtph2ps(input.to_u16!)
    {% end %}
    asm("stmxcsr ($0)" :: "r"(after), "x"(result) : "memory" : "volatile")
    result
  end

  @[NoInline]
  private def self.observe(h : UInt16)
    saved = before = after = 0_u32
    asm("stmxcsr ($0)" :: "r"(pointerof(saved)) : "memory" : "volatile")
    raise "unexpected numerical controls" unless saved & 0xffc0 == CLEAN
    begin
      result = sample(h, pointerof(before), pointerof(after))
    ensure
      asm("ldmxcsr ($0)" :: "r"(pointerof(saved)) : "memory" : "volatile")
    end
    {result, before, after}
  end

  def self.run
    check_host
    65_536.times do |i|
      h = i.to_u16
      result, before, after = observe(h)
      {i.to_u32, h, PATH, result.unsafe_as(UInt32), before, after}.each do |value|
        STDOUT.write_bytes(value, IO::ByteFormat::LittleEndian)
      end
    end
    STDOUT.flush
  end
end
