require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/guard-page"

module Test::Float::Lanes
  {% for width in [2, 3, 4] %}
    SIMD::Kernel::Compiler.compile_family :extract{{width}},
      params: {dst: Slice(Float32), input: Slice(Float32)}, masked_tail: 1 do
      store(:dst, load_lane(:input, 1, {{width}}))
    end

    SIMD::Kernel::Compiler.compile_family :reverse{{width}},
      params: {dst: Slice(Float32), input: Slice(Float32)}, masked_tail: 1 do
      {% for j in 0...width %}
        x{{j}} = load_lane(:input, {{j}}, {{width}})
      {% end %}
      store_lanes(:dst{% for j in 0...width %}, x{{width - j - 1}}{% end %})
    end
  {% end %}

  SIMD::Kernel::Compiler.compile_family :pack2,
    params: {dst: Slice(Float32), input: Slice(Float32), src_g: Slice(Float32)}, masked_tail: 1 do
    store_lanes(:dst, :input, :src_g)
  end

  SIMD::Kernel::Compiler.compile_family :pack3,
    params: {dst: Slice(Float32), input: Slice(Float32), src_g: Slice(Float32), src_b: Slice(Float32)}, masked_tail: 1 do
    store_lanes(:dst, :input, :src_g, :src_b)
  end

  SIMD::Kernel::Compiler.compile_family :pack4,
    params: {dst: Slice(Float32), input: Slice(Float32), src_g: Slice(Float32), src_b: Slice(Float32), src_a: Slice(Float32)}, masked_tail: 1 do
    store_lanes(:dst, :input, :src_g, :src_b, :src_a)
  end

  {% for isa in (flag?(:x86_64) ? [:scalar, :sse41, :avx2, :avx512] : [:scalar, :neon]) %}
    SIMD::Kernel::Compiler.compile_float :direct_{{isa.id}},
      {{isa == :scalar ? (flag?(:x86_64) ? :sse2 : :neon) : isa}},
      params: {dst: Slice(Float32), input: Slice(Float32)}, scalar_only: {{isa == :scalar}}, masked_tail: 1 do
      store(:dst, load_lane(:input, 1, 3))
    end
  {% end %}

  # A plain input precedes a read/write cursor in the asm operand list.
  # Each cursor has to stay tied to the correct input on x86.
  SIMD::Kernel::Compiler.compile_family :scaled,
    params: {dst: Slice(Float32), input: Slice(Float32), scale: Float32, src_rgb: Slice(Float32)} do
    x = load_lane(:src_rgb, 1, 3)
    store(:dst, mul_add_float(x, :scale, :input))
  end

  SIMD::Kernel::Compiler.compile_family :tint,
    params: {dst: Slice(Float32), input: Slice(Float32), scale: Float32, bias: Float32}, fuse_fma: true do
    x = load(:input)
    y = x * :scale + :bias
    store_lanes(:dst, x, y, x)
  end

  SIMD::Kernel::Compiler.compile_family :sum_default, params: {input: Slice(Float32)} do
    sum_float(load_lane(:input, 2, 3))
  end

  SIMD::Kernel::Compiler.compile_family :sum_numeric, params: {input: Slice(Float32)}, masked_tail: 1 do
    sum_float(load_lane(:input, 2, 3))
  end

  # The guards are reused across lengths. The third placement misaligns
  # even four-plane buffers, whose byte length is a multiple of 16.
  def self.each_placement(&)
    {:start, :end, :unaligned}.each do |edge|
      pages = [] of UInt8*
      begin
        5.times { pages << (edge == :end ? Test::Support.guarded_end : Test::Support.guarded_start) }
        yield ->(page : Int32, count : Int32) {
          offset = edge == :end ? -count : (edge == :start ? 0 : 1)
          Slice(Float32).new(pages[page].as(Float32*) + offset, count)
        }
      ensure
        pages.each do |ptr|
          edge == :end ? Test::Support.release_guarded_end(ptr) : Test::Support.release_guarded_start(ptr)
        end
      end
    end
  end

  def self.label(i : Int32) : Float32
    case i
    when 0 then 0.0_f32
    when 1 then -0.0_f32
    when 2 then 0x7fc1_2345_u32.unsafe_as(Float32)
    when 3 then 0xffc5_4321_u32.unsafe_as(Float32)
    else        i.to_f32
    end
  end

  # Independent expectation for maps of at most 65 groups, well below
  # every L1 bound. Only three-plane stores and lane reads need SSE4.1.
  def self.route(backend, n, shuffle = true, fused = false)
    case backend
    when .scalar?      then "scalar"
    when .neon?, .sve? then "neon"
    when .avx512?      then fused && !SIMD::CPU.fma? ? "scalar" : "avx512"
    when .avx2?        then fused && !SIMD::CPU.fma? ? "scalar" : "avx2"
    when .sse41?       then shuffle && !fused ? "sse41" : "sse2"
    when .sse2?        then "sse2"
    else
      if SIMD::CPU.features.avx2? && (n >= 8 || (fused && SIMD::CPU.fma? && n >= 3))
        return "scalar" if fused && !SIMD::CPU.fma?
        return SIMD::CPU.avx512? ? "avx512" : "avx2"
      end
      return "scalar" if n < 4
      return "neon" if SIMD::CPU.features.neon?
      return "sse41" if shuffle && !fused && SIMD::CPU.sse41?
      SIMD::CPU.features.sse2? ? "sse2" : "scalar"
    end
  end

  def self.check_route(backend, n, expected, &)
    events = SIMD::CPU.capture_dispatch { yield }
    events.map { |e| {e.requested, e.n, e.ran, e.done} }.should eq([{backend, n, expected, nil}])
  end

  # Group into 32 independent partials and fold opposite halves together.
  def self.sum_blue(rgb : Slice(Float32))
    p = StaticArray(Float32, 32).new(0.0_f32)
    (rgb.size // 3).times { |i| p[i % 32] += rgb[3 * i + 2] }
    {16, 8, 4, 2, 1}.each { |h| h.times { |j| p[j] += p[j + h] } }
    p[0]
  end

  def self.probe(graphs : String)
    path = File.tempname("simd-float-lanes", ".cr")
    begin
      File.write(path, "require \"SIMD/compiler\"\nmodule Example\n#{graphs}\nend\n")
      output = IO::Memory.new
      args = ["build", "--no-codegen", "--no-color", path]
      status = Process.run("crystal", Test::Compilation.args(args),
        env: Test::Compilation.crystal_path_env, output: output, error: output)
      {status.success?, output.to_s}
    ensure
      File.delete?(path)
    end
  end
end

describe "Float32 interleaved channels" do
  g = Test::Float::Lanes
  backends = [SIMD::Backend::Auto] + explicit_backends
  lengths = (0..35).to_a + [64, 65]

  {% for width in [2, 3, 4] %}
    it "packs, extracts and reverses {{width}} channels in place at guarded boundaries" do
      g.each_placement do |view|
        lengths.each do |n|
          packed = view.call(0, n * {{width}})
          planes = Array.new({{width}}) do |c|
            plane = view.call(c + 1, n)
            n.times { |i| plane[i] = g.label(i * {{width}} + c) }
            plane
          end
          expected = Slice(Float32).new(packed.size) { |i| g.label(i) }
          flipped = Slice(Float32).new(packed.size) { |i| g.label((i // {{width}} + 1) * {{width}} - 1 - i % {{width}}) }
          picked = planes[1].dup
          backends.each do |backend|
            packed.fill(-1.0_f32)
            g.check_route(backend, n, g.route(backend, n, shuffle: {{width == 3}})) do
              g.pack{{width}}(packed{% for j in 0...width %}, planes[{{j}}]{% end %}, backend: backend)
            end
            packed.to_unsafe_bytes.should eq(expected.to_unsafe_bytes)
            planes[1].fill(-1.0_f32)
            g.check_route(backend, n, g.route(backend, n)) do
              g.extract{{width}}(planes[1], packed, backend: backend)
            end
            planes[1].to_unsafe_bytes.should eq(picked.to_unsafe_bytes)
            g.reverse{{width}}(packed, packed, backend: backend)
            packed.to_unsafe_bytes.should eq(flipped.to_unsafe_bytes)
            g.reverse{{width}}(packed, packed, backend: backend)
            packed.to_unsafe_bytes.should eq(expected.to_unsafe_bytes)
          end
        end
      end
    end
  {% end %}

  it "extracts 33 green values from exactly 99 floats in each supported direct kernel" do
    g.each_placement do |view|
      input = view.call(0, 99)
      dst = view.call(1, 33)
      input.size.times { |i| input[i] = g.label(i) }
      expected = Slice(Float32).new(33) { |i| input[3 * i + 1] }
      explicit_backends.each do |backend|
        dst.fill(-1.0_f32)
        {% if flag?(:x86_64) %}
          case backend
          when .scalar? then g.direct_scalar(dst, input)
          when .sse41?  then g.direct_sse41(dst, input)
          when .avx2?   then g.direct_avx2(dst, input)
          when .avx512? then g.direct_avx512(dst, input)
          else               next # SSE2 has no direct lane read.
          end
        {% elsif flag?(:aarch64) %}
          case backend
          when .scalar? then g.direct_scalar(dst, input)
          when .neon?   then g.direct_neon(dst, input)
          else               next # SVE shares NEON.
          end
        {% end %}
        dst.to_unsafe_bytes.should eq(expected.to_unsafe_bytes)
      end
    end
  end

  it "preserves the partial sum order for default and numeric tails" do
    g.each_placement do |view|
      lengths.each do |n|
        input = view.call(0, 3 * n)
        input.fill(Float32::NAN)
        n.times { |i| input[3 * i + 2] = {1e8_f32, 1.0_f32, -1e8_f32, 2.0_f32, 3.0_f32}[i % 5] }
        expected = g.sum_blue(input).unsafe_as(UInt32)
        backends.each do |backend|
          g.sum_default(input, backend: backend).unsafe_as(UInt32).should eq(expected)
          g.sum_numeric(input, backend: backend).unsafe_as(UInt32).should eq(expected)
        end
      end
    end
  end

  it "keeps one rounding for explicit and contracted FMA through lane reads and stores" do
    x = 0x3f80_0001_u32.unsafe_as(Float32)
    scale = 0x3f7f_fffe_u32.unsafe_as(Float32)
    expected = Math.fma(x, scale, -1.0_f32)
    expected.should_not eq(0.0_f32) # A separate multiply and add would cancel.
    g.each_placement do |view|
      lengths.each do |n|
        rgb = view.call(0, 3 * n)
        plain = view.call(1, n)
        result = Slice(Float32).new(n) { |i| Math.fma(i.even? ? x : i.to_f32, scale, -1.0_f32) }
        backends.each do |backend|
          route = g.route(backend, n, fused: true)
          rgb.fill(Float32::NAN)
          n.times { |i| rgb[3 * i + 1] = i.even? ? x : i.to_f32 }
          plain.fill(-1.0_f32)
          g.check_route(backend, n, route) { g.scaled(plain, plain, scale, rgb, backend: backend) }
          plain.should eq(result)
          plain.fill(x)
          g.check_route(backend, n, route) { g.tint(rgb, plain, scale, -1.0_f32, backend: backend) }
          rgb.each_with_index { |v, i| v.should eq(i % 3 == 1 ? expected : x) }
        end
      end
    end
  end

  it "rejects incomplete groups, incompatible buffers and overlap before writing" do
    data = Fixture.floats(100)
    saved = data.dup
    dst = data[0, 33]
    other = Fixture.floats(99, 1)
    readonly = Slice(Float32).new(dst.to_unsafe, 33, read_only: true)
    expect_raises(ArgumentError, /multiple/) { g.extract3(dst, other[0, 98]) }
    expect_raises(ArgumentError, /multiple/) { g.sum_default(other[0, 98]) }
    expect_raises(ArgumentError, /destination length/) { g.extract3(dst[0, 32], other) }
    expect_raises(ArgumentError, /source length/) { g.scaled(dst, other[0, 33], 2.0_f32, other[0, 98]) }
    expect_raises(ArgumentError, /destination length/) { g.pack3(data, dst, dst, dst) }
    expect_raises(ArgumentError, /read-only/) { g.extract3(readonly, other) }
    expect_raises(ArgumentError, /overlap/) { g.extract3(dst, data[0, 99]) }
    expect_raises(ArgumentError, /overlap/) { g.pack3(data[0, 99], dst, dst, dst) }
    expect_raises(ArgumentError, /overlap/) { g.reverse3(data[1, 99], data[0, 99]) }
    data.should eq(saved)
  end

  {% if flag?(:x86_64) %}
    it "uses float map routes for pair and quad reads and four-plane writes across L1" do
      if SIMD::CPU.features.avx2?
        {% for op, planes in {extract2: 3, extract4: 5, pack4: 8} %}
          limit = SIMD::CPU.l1d_bytes // ({{planes}} * sizeof(Float32))
          [32, limit, limit + 1].each do |n|
            expected = SIMD::CPU.avx512? && n <= limit ? "avx512" : "avx2"
            {% if op.id.stringify == "pack4" %}
              a = Fixture.floats(n)
              dst = Slice(Float32).new(4 * n)
              g.check_route(SIMD::Backend::Auto, n, expected) { g.pack4(dst, a, a, a, a) }
              dst.each_with_index { |v, i| v.should eq(a[i // 4]) }
            {% else %}
              input = Fixture.floats({{planes - 1}} * n)
              dst = Slice(Float32).new(n)
              g.check_route(SIMD::Backend::Auto, n, expected) { g.{{op.id}}(dst, input) }
              dst.each_with_index { |v, i| v.should eq(input[i * {{planes - 1}} + 1]) }
            {% end %}
          end
        {% end %}
      end
    end
  {% end %}

  if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
    it "lists the eligible x86 helpers for lane reads and fused graphs in both trace modes", tags: "no-avx512-children" do
      params = "params: {dst: Slice(Float32), input: Slice(Float32)}"
      code = String.build do |io|
        [":family", "true"].each_with_index do |trace, i|
          io << <<-CR
          SIMD::Kernel::Compiler.compile_family :read#{i}, #{params}, trace: #{trace} do
            store(:dst, load_lane(:input, 1, 3))
          end
          SIMD::Kernel::Compiler.compile_family :fused#{i}, #{params}, trace: #{trace} do
            x = load_lane(:input, 1, 3)
            store(:dst, mul_add_float(x, x, x))
          end
          SIMD::Kernel::Compiler.compile_family :tint#{i}, #{params}, trace: #{trace}, fuse_fma: true do
            x = load(:input)
            y = x * x + x
            store_lanes(:dst, x, y, x)
          end

          CR
        end
      end
      ok, output = g.probe(code)
      ok.should be_true, output
      summaries = output.lines.select(&.starts_with?("SIMD FAMILY "))
      2.times do |i|
        summaries.should contain("SIMD FAMILY read#{i} element_type=Float32 tiers=scalar,sse2(scalar),sse41,avx2,avx512")
        {"fused", "tint"}.each do |name|
          summaries.should contain("SIMD FAMILY #{name}#{i} element_type=Float32 tiers=scalar,sse2(scalar),avx2,avx512")
        end
      end
    end

    it "diagnoses invalid channel graphs and unsupported direct tiers on x86", tags: "no-avx512-children" do
      params = "params: {dst: Slice(Float32), input: Slice(Float32)}, element_type: Float32"
      mixed = "params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(UInt16)}, element_type: Float32"
      read = "x = load_lane(:input, 1, 3)"
      family = "SIMD::Kernel::Compiler.compile_family :example,"
      direct = "SIMD::Kernel::Compiler.compile_float :example,"
      {family, "#{direct} :avx2,"}.each do |compiler|
        ok, output = g.probe("#{compiler} #{params} do\n#{read}\nstore(:dst, x)\nend")
        ok.should be_true, output
        {
          {params, "#{read}\ny = load_lane(:input, 0, 2)\nstore(:dst, x + y)", "one interleave"},
          {mixed, "#{read}\nstore(:dst, x + load_fp16(:src_b))", "requires Float32 with Slice(Float32)"},
          {params, "store(:dst, load_lane(:input, 3, 3))", "takes 2, 3 or 4 lanes"},
          {params, "store(:dst, load_lane(:input, 0, 5))", "takes 2, 3 or 4 lanes"},
          {params, "store_lanes(:dst, :input)", "takes 2, 3 or 4 lanes"},
          {params, "y = load(:input)\n#{read}\nstore(:dst, x + y)", "read only with load_lane"},
          {params, "#{read}\ny = load(:input)\nstore(:dst, x + y)", "every read of it is a load_lane"},
          {params, "y = abs_float(:input)\n#{read}\nstore(:dst, x + y)", "read only with load_lane"},
          {params, "#{read}\nstore(:dst, x + :input)", "every read of it is a load_lane"},
        }.each do |args, body, reason|
          ok, output = g.probe("#{compiler} #{args} do\n#{body}\nend")
          ok.should be_false, "#{compiler} accepted #{body}"
          output.should contain(reason), output
        end
      end
      {
        {"sse2", "#{read}\nstore(:dst, x)", "requires :sse41"},
        {"sse2", "store_lanes(:dst, :input, :input, :input)", "requires :sse41"},
        {"sse41", "#{read}\nstore(:dst, mul_add_float(x, x, x))", "needs FMA"},
        {"sse41", "x = load(:input)\ny = x * x + x\nstore_lanes(:dst, x, y, x)", "needs FMA"},
      }.each do |isa, body, reason|
        ok, output = g.probe("#{direct} :#{isa}, #{params}, fuse_fma: true do\n#{body}\nend")
        ok.should be_false, ":#{isa} accepted #{body}"
        output.should contain(reason), output
      end
    end
  end
end
