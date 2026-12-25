require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/guard-page"

module Test::Float::Half::Storage
  {% for format in [:fp16, :bf16] %}
    SIMD::Kernel::Compiler.compile_family :decode_{{format.id}},
      params: {dst: Slice(Float32), input: Slice(UInt16)}, element_type: Float32, masked_tail: 1 do
      store(:dst, load_{{format.id}}(:input))
    end

    SIMD::Kernel::Compiler.compile_family :encode_{{format.id}},
      params: {dst: Slice(UInt16), input: Slice(Float32)}, element_type: Float32, masked_tail: 1 do
      store_{{format.id}}(:dst, :input)
    end

    {% for fused in [false, true] %}
      SIMD::Kernel::Compiler.compile_family :transform_{{format.id}}_{{fused ? "fused".id : "separate".id}},
        params: {dst: Slice(UInt16), input: Slice(UInt16), scale: Float32, bias: Float32},
        element_type: Float32, fuse_fma: {{fused}}, masked_tail: 1 do
        value = load_{{format.id}}(:input)
        store_{{format.id}}(:dst, clamp(value * :scale + :bias, -2.0_f32, 2.0_f32))
      end
    {% end %}

    SIMD::Kernel::Compiler.compile_family :splat_{{format.id}},
      params: {dst: Slice(UInt16), input: Slice(Float32), value: Float32}, element_type: Float32 do
      store_{{format.id}}(:dst, :value)
    end

    {% if flag?(:x86_64) %}
      SIMD::Kernel::Compiler.compile_float :unmasked_transform_{{format.id}}, :avx512,
        params: {dst: Slice(UInt16), input: Slice(UInt16), scale: Float32, bias: Float32},
        masked_tail: false do
        value = load_{{format.id}}(:input)
        store_{{format.id}}(:dst, clamp(value * :scale + :bias, -2.0_f32, 2.0_f32))
      end

      SIMD::Kernel::Compiler.compile_float :unmasked_encode_{{format.id}}, :avx512,
        params: {dst: Slice(UInt16), input: Slice(Float32)}, masked_tail: false do
        store_{{format.id}}(:dst, :input)
      end

      SIMD::Kernel::Compiler.compile_float :unmasked_{{format.id}}, :avx512,
        params: {dst: Slice(Float32), input: Slice(UInt16)}, masked_tail: false do
        store(:dst, load_{{format.id}}(:input))
      end
    {% end %}
  {% end %}

  {% if flag?(:x86_64) %}
    # Count actual entries independently of the dispatcher trace. The
    # unmasked control must reach the same helper that the mask excludes.
    class_getter f16c_calls = 0

    @[TargetFeature("+avx2,+f16c")]
    private def self.transform_fp16_separate_avx2(dst : Slice(UInt16), input : Slice(UInt16), scale : Float32, bias : Float32) : Nil
      @@f16c_calls &+= 1
      previous_def
    end
  {% elsif flag?(:aarch64) %}
    class_getter bf16_calls = 0

    @[TargetFeature("+bf16")]
    private def self.encode_bf16_neon_bf16(dst : Slice(UInt16), input : Slice(Float32)) : Nil
      @@bf16_calls &+= 1
      previous_def
    end
  {% end %}

  SIMD::Kernel::Compiler.compile_family :convert_sum,
    params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)}, element_type: Float32 do
    store_fp16(:dst, load_fp16(:input) + load_bf16(:src_b))
  end

  SIMD::Kernel::Compiler.compile_family :mixed,
    params: {dst: Slice(Float32), input: Slice(UInt16), src_b: Slice(UInt16), src_i: Slice(UInt16)}, element_type: Float32 do
    a = load_fp16(:input)
    b = load_bf16(:src_b)
    store(:dst, (a + load_fp16(:input)) + b + load(:src_i))
  end

  # Count graphs have no AVX-512 helper. Rounding alone would select
  # SSE4.1, which cannot convert binary16. The FMA variant needs both
  # AVX2 extensions.
  SIMD::Kernel::Compiler.compile_family :rounded,
    params: {input: Slice(UInt16)}, element_type: Float32 do
    count_match(round_float(load_fp16(:input)) > 0.0_f32)
  end

  SIMD::Kernel::Compiler.compile_family :positive,
    params: {input: Slice(UInt16)}, element_type: Float32 do
    x = load_fp16(:input)
    count_match(mul_add_float(x, 2.0_f32, -1.0_f32) > 0.0_f32)
  end
end

private def half_suffix(backend : SIMD::Backend, fp16 : Bool, store = false) : String
  case backend
  when .avx512?        then "avx512"
  when .avx2?          then fp16 && !SIMD::CPU.f16c? ? "scalar" : "avx2"
  when .sse2?, .sse41? then "sse2"
  when .neon?, .sve?   then store && !fp16 && SIMD::CPU.arm_bf16? ? "neon_bf16" : "neon"
  else                      "scalar"
  end
end

# Independent of the converter used for scalar projection and tails. For
# subnormals one unit of fraction equals 2^-24. Quiet signaling NaNs.
private def decoded_fp16_bits(h : UInt16) : UInt32
  word = h.to_u32
  sign = (word & 0x8000) << 16
  exponent = (word >> 10) & 31
  fraction = word & 1023
  case exponent
  when 0
    sign | (fraction.to_f32 / 16_777_216_f32).unsafe_as(UInt32)
  when 31
    sign | (fraction == 0 ? 0x7f80_0000_u32 : 0x7fc0_0000_u32) | (fraction << 13)
  else
    sign | ((exponent + 112_u32) << 23) | (fraction << 13)
  end
end

private def check_decoded(dst : Slice(Float32), input : Slice(UInt16), fp16 : Bool, backend : SIMD::Backend)
  input.each_with_index do |h, i|
    expected = fp16 ? decoded_fp16_bits(h) : h.to_u32 << 16
    actual = dst[i].unsafe_as(UInt32)
    if actual != expected
      fail "#{backend} #{fp16 ? "FP16" : "BF16"} n=#{input.size} 0x#{h.to_s(16)} decoded to 0x#{actual.to_s(16)}, expected 0x#{expected.to_s(16)}"
    end
  end
end

# For each adjacent positive pair, take the Float32 values immediately
# below, at and above the midpoint. Include the overflow boundary and
# repeat with the opposite sign. BF16 flushes *before* rounding.
private def half_midpoints(fp16 : Bool)
  limit = fp16 ? 0x7c00 : 0x7f80
  src = Slice(Float32).new(limit * 6)
  expected = Slice(UInt16).new(src.size)
  limit.times do |h|
    mid = if fp16
            lo = decoded_fp16_bits(h.to_u16).unsafe_as(Float32)
            hi = h == 0x7bff ? 65536_f32 : decoded_fp16_bits((h + 1).to_u16).unsafe_as(Float32)
            ((lo + hi) * 0.5_f32).unsafe_as(UInt32)
          else
            (h.to_u32 << 16) | 0x8000_u32
          end
    3.times do |j|
      bits = mid - 1_u32 + j.to_u32
      high = j == 2 || (j == 1 && h.odd?)
      rounded = !fp16 && bits < 0x0080_0000_u32 ? 0 : (high ? h + 1 : h)
      i = 6 * h + j
      src[i] = bits.unsafe_as(Float32)
      src[i + 3] = (bits | 0x8000_0000_u32).unsafe_as(Float32)
      expected[i] = rounded.to_u16
      expected[i + 3] = expected[i] | 0x8000_u16
    end
  end
  {src, expected}
end

private def half_storage_probe(graph : String, arm = false)
  path = File.tempname("simd-half-load", ".cr")
  begin
    File.write(path, "require \"SIMD/compiler\"\nmodule Sample\n#{graph}\nend\n")
    output = IO::Memory.new
    args = ["build", "--no-codegen", "--no-color", path]
    # -Dgc_none avoids gc/boehm, whose compile-time pkg-config call fails on a
    # Windows host.
    args += ["--target", "aarch64-unknown-linux-gnu", "-Dgc_none"] if arm
    status = Process.run("crystal", Test::Compilation.args(args),
      env: Test::Compilation.crystal_path_env, output: output, error: output)
    {status.success?, output.to_s}
  ensure
    File.delete?(path)
  end
end

describe "Float32 graph storage" do
  g = Test::Float::Half::Storage

  {% for format in [:fp16, :bf16] %}
    it "decodes all 65,536 {{format.id}} patterns on every available tier" do
      input = Slice(UInt16).new(65536, &.to_u16)
      explicit_backends.each do |backend|
        dst = Slice(Float32).new(input.size, -42.0_f32)
        events = SIMD::CPU.capture_dispatch { g.decode_{{format.id}}(dst, input, backend: backend) }
        events.map { |e| {e.requested, e.n, e.ran} }.should eq([{backend, input.size, half_suffix(backend, {{format == :fp16}})}])
        check_decoded(dst, input, {{format == :fp16}}, backend)
      end
    end

    it "rounds every {{format.id}} midpoint and its adjacent Float32 values" do
      src, expected = half_midpoints({{format == :fp16}})
      explicit_backends.each do |backend|
        dst = Slice(UInt16).new(src.size, 0xdead_u16)
        events = SIMD::CPU.capture_dispatch { g.encode_{{format.id}}(dst, src, backend: backend) }
        events.map { |e| {e.requested, e.n, e.ran} }.should eq([{backend, src.size, half_suffix(backend, {{format == :fp16}}, store: true)}])
        if index = dst.size.times.find { |i| dst[i] != expected[i] }
          fail "#{backend} {{format.id}} 0x#{src[index].unsafe_as(UInt32).to_s(16)} encoded as 0x#{dst[index].to_s(16)}, expected 0x#{expected[index].to_s(16)}"
        end
      end
    end

    it "quiets {{format.id}} NaNs, keeps sign and payload and preserves repeated scalar operands" do
      # Bit 0 ensures NaN even when all retained fraction bits are zero.
      src = Slice(Float32).new(2048) do |i|
        sign = (i.to_u32 & 1024) << 21
        (sign | 0x7f80_0001_u32 | ((i.to_u32 & 1023) << 13)).unsafe_as(Float32)
      end
      explicit_backends.each do |backend|
        dst = Slice(UInt16).new(src.size)
        g.encode_{{format.id}}(dst, src, backend: backend)
        dst.each_with_index do |h, i|
          sign = i >= 1024 ? 0x8000_u16 : 0_u16
          payload = (i & 1023).to_u16
          h.should eq(sign | {{format == :fp16 ? "0x7e00_u16 | payload".id : "0x7fc0_u16 | (payload >> 3)".id}})
        end
        g.splat_{{format.id}}(dst, src, -1.25_f32, backend: backend)
        dst.all? { |v| v == {{format == :fp16 ? 0xbd00_u16 : 0xbfa0_u16}} }.should be_true
      end
    end

    it "keeps Float32 arithmetic between {{format.id}} loads and stores" do
      scale = 0x3f7f_ffa0_u32.unsafe_as(Float32)
      bias = 0xbf80_ffd0_u32.unsafe_as(Float32)
      # At x = 129/128 separate rounding gives +0, FMA gives -3 * 2^-26.
      input = Slice(UInt16).new(65, {{format == :fp16 ? 0x3c08_u16 : 0x3f81_u16}})
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        dst = Slice(UInt16).new(input.size, 0xdead_u16)
        g.transform_{{format.id}}_separate(dst, input, scale, bias, backend: backend)
        dst.all?(&.zero?).should be_true
        g.transform_{{format.id}}_fused(dst, input, scale, bias, backend: backend)
        dst.all? { |v| v == {{format == :fp16 ? 0x8001_u16 : 0xb340_u16}} }.should be_true
      end
    end

    it "bounds {{format.id}} reads and writes at vector and block edges" do
      {% for edge in [:start, :end] %}
        Test::Support.with_guarded_{{edge.id}} do |ip|
          Test::Support.with_guarded_{{edge.id}} do |dp|
            [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65].each do |n|
              input = Slice.new(ip.as(UInt16*) {% if edge == :end %} - n {% end %}, n)
              dst = Slice.new(dp.as(Float32*) {% if edge == :end %} - n {% end %}, n)
              patterns = {0x8000_u16, 0x0001_u16, 0x3c00_u16, 0x7fa1_u16, 0xfc01_u16}
              n.times { |i| input[i] = patterns[i % patterns.size] }
              ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
                dst.fill(-42.0_f32)
                g.decode_{{format.id}}(dst, input, backend: backend)
                check_decoded(dst, input, {{format == :fp16}}, backend)
              end
              {% if flag?(:x86_64) %}
                if SIMD::CPU.avx512?
                  dst.fill(-42.0_f32)
                  g.unmasked_{{format.id}}(dst, input)
                  check_decoded(dst, input, {{format == :fp16}}, SIMD::Backend::AVX512)
                end
              {% end %}

              # Reverse the roles of the two guarded slices for stores.
              samples = {0x007f_ffff_u32, 0xff80_0001_u32, 0x8000_0000_u32, 0x7f80_0000_u32, 0x3f81_8000_u32, 0xff80_0000_u32}
              n.times { |i| dst[i] = samples[i % samples.size].unsafe_as(Float32) }
              expected = Slice(UInt16).new(n) { |i| SIMD::{{format.id.stringify.upcase.id}}.from_f32_scalar(dst[i]) }
              ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
                input.fill(0xdead_u16)
                g.encode_{{format.id}}(input, dst, backend: backend)
                input.should eq(expected)
              end
              {% if flag?(:x86_64) %}
                if SIMD::CPU.avx512?
                  input.fill(0xdead_u16)
                  g.unmasked_encode_{{format.id}}(input, dst)
                  input.should eq(expected)
                end
              {% end %}

              result = Slice.new(dp.as(UInt16*) {% if edge == :end %} - n {% end %}, n)
              words = Slice(UInt16).new(n) { |i| SIMD::{{format.id.stringify.upcase.id}}.from_f32_scalar((i - 32).to_f32 / 8) }
              reference = Slice(UInt16).new(n) do |i|
                value = SIMD::{{format.id.stringify.upcase.id}}.to_f32_scalar(words[i])
                SIMD::{{format.id.stringify.upcase.id}}.from_f32_scalar((value * 1.25_f32 + 0.125_f32).clamp(-2.0_f32, 2.0_f32))
              end
              ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
                input.copy_from(words)
                result.fill(0xdead_u16)
                g.transform_{{format.id}}_separate(result, input, 1.25_f32, 0.125_f32, backend: backend)
                result.should eq(reference)
                input.should eq(words)
                g.transform_{{format.id}}_separate(input, input, 1.25_f32, 0.125_f32, backend: backend)
                input.should eq(reference)
              end
              {% if flag?(:x86_64) %}
                if SIMD::CPU.avx512?
                  input.copy_from(words)
                  g.unmasked_transform_{{format.id}}(input, input, 1.25_f32, 0.125_f32)
                  input.should eq(reference)
                end
              {% end %}
            end
          end
        end
      {% end %}
    end
  {% end %}

  it "widens BF16 subnormals before arithmetic and flushes before narrowing" do
    explicit_backends.each do |backend|
      dst = Slice(UInt16).new(65)
      g.transform_bf16_separate(dst, Slice(UInt16).new(65, 1_u16), 128_f32, 0_f32, backend: backend)
      dst.all? { |v| v == 0x0080 }.should be_true
      g.transform_bf16_separate(dst, Slice(UInt16).new(65, 0x007f_u16), 129_f32 / 128, 0_f32, backend: backend)
      dst.all?(&.zero?).should be_true
    end
  end

  it "rounds in Float32 before FP16 narrowing even when FMA contracts" do
    # An FMA performed directly in binary16 would produce 0x3e01.
    input = Slice(UInt16).new(65, 0x3c01_u16)
    explicit_backends.each do |backend|
      dst = Slice(UInt16).new(input.size)
      g.transform_fp16_fused(dst, input, 1.5_f32, 0xb380_0000_u32.unsafe_as(Float32), backend: backend)
      dst.all? { |v| v == 0x3e02 }.should be_true
    end
  end

  it "permits exact same-width aliases across formats and rejects partial overlap" do
    explicit_backends.each do |backend|
      a = Slice(UInt16).new(65, 0x3c00_u16)
      b = Slice(UInt16).new(65, 0x3f00_u16)
      g.convert_sum(b, a, b, backend: backend)
      b.all? { |v| v == 0x3e00 }.should be_true
      expect_raises(ArgumentError, /overlap/) do
        g.convert_sum(a[1..], a[0, 64], b[0, 64], backend: backend)
      end
      a.all? { |v| v == 0x3c00 }.should be_true
    end
  end

  it "keeps repeated FP16, BF16 and numeric UInt16 reads distinct" do
    words = Slice(UInt16).new(97, 0x3c00_u16)
    explicit_backends.each do |backend|
      dst = Slice(Float32).new(words.size)
      g.mixed(dst, words, words, words, backend: backend)
      dst.all? { |v| v == 15362.0078125_f32 }.should be_true
    end
  end

  it "runs rounded counts within the requested tier even without a wide helper" do
    input = Slice(UInt16).new(65) { |i| i.even? ? 0x3800_u16 : 0x3c00_u16 }
    explicit_backends.each do |backend|
      events = SIMD::CPU.capture_dispatch { g.rounded(input, backend: backend).should eq(32) }
      expected = half_suffix(backend.avx512? ? SIMD::Backend::AVX2 : backend, true)
      events.map(&.ran).should eq([expected])
    end
  end

  it "rejects invalid sizes, read-only output and cross-width overlap before writing" do
    words = Slice(UInt16).new(65, 0x3c00_u16)
    dst = Slice(Float32).new(65, -42.0_f32)
    expect_raises(ArgumentError, /source length/) { g.mixed(dst, words, words[1..], words) }
    expect_raises(ArgumentError, /destination length/) { g.decode_bf16(dst[1..], words) }
    frozen = Slice.new(dst.to_unsafe, 65, read_only: true)
    expect_raises(ArgumentError, /read-only/) { g.decode_fp16(frozen, words) }
    aliasing = Slice.new(dst.to_unsafe.as(UInt16*), 65)
    expect_raises(ArgumentError, /overlap/) { g.decode_fp16(dst, aliasing) }
    expect_raises(ArgumentError, /overlap/) { g.mixed(dst, words, aliasing, words) }
    expect_raises(ArgumentError, /overlap/) { g.encode_fp16(aliasing, dst) }
    expect_raises(ArgumentError, /destination length/) { g.encode_bf16(words, dst[1..]) }
    expect_raises(ArgumentError, /read-only/) { g.encode_fp16(Slice.new(words.to_unsafe, 65, read_only: true), dst) }
    dst.all? { |v| v == -42.0_f32 }.should be_true
    words.all? { |v| v == 0x3c00_u16 }.should be_true
  end

  {% if flag?(:aarch64) %}
    if SIMD::CPU.supported?(SIMD::Backend::NEON)
      it "uses the native BF16 store only when the Arm extension is enabled" do
        {3, 4, 5, 31, 32, 33}.each do |n|
          input = Slice(Float32).new(n, 0x3f81_8000_u32.unsafe_as(Float32))
          dst = Slice(UInt16).new(n)
          {SIMD::Backend::Auto, SIMD::Backend::NEON}.each do |backend|
            dst.fill(0xffff_u16)
            calls = g.bf16_calls
            events = SIMD::CPU.capture_dispatch { g.encode_bf16(dst, input, backend: backend) }
            scalar = backend.auto? && n < 4
            native = !scalar && SIMD::CPU.arm_bf16?
            events.map(&.ran).should eq([scalar ? "scalar" : (native ? "neon_bf16" : "neon")])
            (g.bf16_calls - calls).should eq(native ? 1 : 0)
            dst.all? { |v| v == 0x3f82_u16 }.should be_true
          end
        end
      end
    end
  {% elsif flag?(:x86_64) %}
    if SIMD::CPU.features.avx2?
      it "gates FP16 conversion independently of AVX2 and FMA", tags: "no-avx512-children" do
        words = Slice(UInt16).new(65, 0x3c00_u16)
        dst = Slice(Float32).new(words.size)
        avx = SIMD::Backend::AVX2
        events = SIMD::CPU.capture_dispatch { g.decode_fp16(dst, words, backend: avx) }
        events.map(&.ran).should eq([SIMD::CPU.f16c? ? "avx2" : "scalar"])
        dst.all? { |x| x == 1.0_f32 }.should be_true
        events = SIMD::CPU.capture_dispatch { g.encode_fp16(words, dst, backend: avx) }
        events.map(&.ran).should eq([SIMD::CPU.f16c? ? "avx2" : "scalar"])
        words.all? { |x| x == 0x3c00_u16 }.should be_true
        calls = g.f16c_calls
        g.transform_fp16_separate(words, words, 1.0_f32, 0.0_f32, backend: avx)
        (g.f16c_calls - calls).should eq(SIMD::CPU.f16c? ? 1 : 0)
        events = SIMD::CPU.capture_dispatch { g.rounded(words, backend: avx).should eq(65) }
        events.map(&.ran).should eq([SIMD::CPU.f16c? ? "avx2" : "scalar"])
        events = SIMD::CPU.capture_dispatch { g.positive(words, backend: avx).should eq(65) }
        events.map(&.ran).should eq([SIMD::CPU.f16c? && SIMD::CPU.fma? ? "avx2" : "scalar"])
        if ENV["SIMD_TEST_HALF_MASK"]?
          SIMD::CPU.f16c?.should be_false
          puts "FP16 masked route checked"
        elsif SIMD::CPU.f16c?
          io = IO::Memory.new
          status = Process.run(Process.executable_path.not_nil!, ["-e", "gates FP16 conversion independently"],
            env: {"SIMD_DISABLE_FEATURES" => "f16c,avx512", "SIMD_TEST_HALF_MASK" => "1"}, output: io, error: io)
          status.success?.should be_true, io.to_s
          io.to_s.should contain("FP16 masked route checked")
        end
      end
    end
  {% end %}

  if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
    it "diagnoses invalid load roles, formats, graph types and ISA requirements", tags: "no-avx512-children" do
      fp = "SIMD::Kernel::Compiler.compile_float :example, :avx2, params: {input: Slice(UInt16)} do\n"
      store = "SIMD::Kernel::Compiler.compile_float :example, :avx2, params: {input: Slice(Float32), dst: Slice(UInt16)} do\nstore_fp16(:dst, :input)\nend"
      ok, message = half_storage_probe(fp + "sum_float(load_fp16(:input))\nend")
      ok.should be_true, message
      ok, message = half_storage_probe(store)
      ok.should be_true, message
      if Test::Compilation::AARCH64_TARGET
        arm_store = store.sub(":avx2,", ":neon, bf16: true,")
        ok, message = half_storage_probe(arm_store.sub("store_fp16", "store_bf16"), arm: true)
        ok.should be_true, message
        ok, message = half_storage_probe(arm_store, arm: true)
        ok.should be_false
        message.should contain("bf16 requires store_bf16")
      end
      decode = "SIMD::Kernel::Compiler.compile_family :example, params: {input: Slice(UInt16), dst: Slice(Float32)} do\nstore(:dst, load_fp16(:input))\nend"
      ok, message = half_storage_probe(decode.sub("params:", "element_type: Float32, params:"))
      ok.should be_true, message
      [
        {decode, "e.g. element_type: Float32"},
        {"SIMD::Kernel::Compiler.compile_family :example, params: {dst: Slice(UInt16), input: Slice(UInt16)} do\nstore_bf16(:dst, load_fp16(:input))\nend", "load_fp16 requires element_type: Float32"},
        {store.sub("UInt16", "Int16"), "store_fp16 requires a Slice(UInt16)"},
        {store.sub(":avx2,", ":avx2, bf16: true,"), "bf16 requires a native :neon kernel"},
        {store.sub(":avx2,", ":avx2, bf16: :yes,"), "bf16 must be a Boolean literal"},
        {store.sub("compile_float", "compile").sub(":avx2,", ":avx2, bf16: true,"), "bf16 requires a Float32 NEON graph"},
        {store.sub("store_fp16", "store_bf16").sub("UInt16", "Float32"), "store_bf16 requires a Slice(UInt16)"},
        {store.sub(":avx2", ":sse2"), "store_fp16 requires :avx2 with F16C"},
        {store.sub("compile_float :example, :avx2", "compile_family :example, element_type: Float64"), "store_fp16 requires element_type: Float32"},
        {fp.sub("UInt16", "Int16") + "sum_float(load_fp16(:input))\nend", "load_fp16 requires a Slice(UInt16)"},
        {fp + "sum_float(load_bf16(:src_missing))\nend", "load_bf16 reads :src_missing"},
        {fp + "sum_float(load_fp16(:input) + load_bf16(:input))\nend", "conflicting loads of :input as FP16 and BF16"},
        {fp + "sum_float(load_bf16(:input) + :input)\nend", "conflicting loads of :input as BF16 and UInt16"},
        {fp.sub(":avx2", ":sse41") + "sum_float(load_fp16(:input))\nend", "load_fp16 requires :avx2 with F16C"},
        {fp.sub("compile_float :example, :avx2", "compile_family :example") + "sum_float(load_fp16(:input))\nend", "load_fp16 requires element_type: Float32"},
        {fp.sub("compile_float :example, :avx2", "compile_family :example, element_type: Float64") + "sum_float(load_bf16(:input))\nend", "load_bf16 requires element_type: Float32"},
      ].each do |code, reason|
        ok, message = half_storage_probe(code)
        ok.should be_false
        message.should contain(reason)
      end
    end
  end
end
