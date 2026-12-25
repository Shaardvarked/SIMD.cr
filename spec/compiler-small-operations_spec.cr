require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"
require "./support/rounding"

# Small operations: popcount (8- to 64-bit integer types), lookup64
# (table[v & 63] over a literal 64-byte table, UInt8) and the float roundings
# floor_float, ceil_float, round_float (to nearest even) and trunc_float.
# Every kernel below is compiled for each ISA that lowers it (:sse2 only for
# popcount; :sse41, :avx2, :avx512 with a masked tail from one element, and
# the _ext kernels with vpermb and vpopcnt) and must return exactly what the
# scalar projection returns over lengths 0-300 and longer inputs, at offsets
# into buffers whose elements past the end are set, with zmm0-zmm31 and k1-k7
# (ymm0-ymm15 with AVX2 only, xmm0-xmm15 below that) set to all-ones before
# each AVX call. A store must not write past dst. Float results are compared
# bit for bit (signed zeros, NaN).
module Test::Small::Kernels
  T64A = [11, 48, 85, 122, 159, 196, 233, 14, 51, 88, 125, 162, 199, 236, 17, 54,
          91, 128, 165, 202, 239, 20, 57, 94, 131, 168, 205, 242, 23, 60, 97, 134,
          171, 208, 245, 26, 63, 100, 137, 174, 211, 248, 29, 66, 103, 140, 177, 214,
          251, 32, 69, 106, 143, 180, 217, 254, 35, 72, 109, 146, 183, 220, 1, 38]
  # Quarters that repeat and are zero, so differenced quarters coincide.
  T64B = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
          255, 254, 253, 252, 251, 250, 249, 248, 247, 246, 245, 244, 243, 242, 241, 240,
          255, 254, 253, 252, 251, 250, 249, 248, 247, 246, 245, 244, 243, 242, 241, 240]

  macro g(name, params, element_type = UInt8, sse2 = true, ext = :none, &block)
    {% for isa in (sse2 ? [:sse2, :sse41, :avx2] : [:sse41, :avx2]) %}
      SIMD::Kernel::Compiler.compile :{{name.id}}_{{isa.id}}, {{isa}}, params: {{params}}, element_type: {{element_type}} do
        {{block.body}}
      end
    {% end %}
    SIMD::Kernel::Compiler.compile :{{name.id}}_avx512, :avx512, masked_tail: 1, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
    {% if ext != :none %}
      SIMD::Kernel::Compiler.compile :{{name.id}}_ext, :avx512, masked_tail: 1, params: {{params}}, element_type: {{element_type}}, vbmi: {{ext == :vbmi || ext == :both}}, vpopcnt: {{ext == :vpopcnt || ext == :both}} do
        {{block.body}}
      end
    {% end %}
    SIMD::Kernel::Compiler.compile :{{name.id}}_ref, :sse2, scalar_only: true, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
  end

  {% if flag?(:x86_64) %}
  {% for t in [UInt8, Int8, UInt16, Int16, UInt32, Int32, UInt64, Int64] %}
    {% st = t.stringify == "UInt8" ? "Bytes".id : "Slice(#{t})".id %}
    {% sfx = t.stringify.downcase.id %}
    # popcount in place (its input dies there).
    g :pc_{{sfx}}, {dst: {{st}}, input: {{st}}}, {{t}}, true, :vpopcnt do
      x = load(:input)
      y = popcount(x)
      store(:dst, y)
    end

    # The input stays live past its count; a count of a count.
    g :pcmix_{{sfx}}, {dst: {{st}}, input: {{st}}, src_b: {{st}}}, {{t}}, true, :vpopcnt do
      x = load(:input)
      y = load(:src_b)
      a = popcount(x)
      b = bit_xor(x, y)
      c = popcount(b)
      d = popcount(c)
      e = add_wrap(a, d)
      f = bit_xor(e, x)
      store(:dst, f)
    end
  {% end %}

  g :pcsum, {input: Bytes}, UInt8, true, :vpopcnt do
    x = load(:input)
    y = popcount(x)
    sum_widen(y)
  end

  g :pcmax, {input: Slice(UInt32)}, UInt32, true, :vpopcnt do
    x = load(:input)
    y = popcount(x)
    max_reduce(y)
  end

  g :pccount, {input: Slice(Int16), src_b: Slice(Int16)}, Int16, true, :vpopcnt do
    x = load(:input)
    y = load(:src_b)
    a = popcount(x)
    b = popcount(y)
    m = cmp_gt_signed(a, b)
    count_match(m)
  end

  g :lu, {dst: Bytes, input: Bytes}, UInt8, false, :vbmi do
    x = load(:input)
    y = lookup64(x, [11, 48, 85, 122, 159, 196, 233, 14, 51, 88, 125, 162, 199, 236, 17, 54, 91, 128, 165, 202, 239, 20, 57, 94, 131, 168, 205, 242, 23, 60, 97, 134, 171, 208, 245, 26, 63, 100, 137, 174, 211, 248, 29, 66, 103, 140, 177, 214, 251, 32, 69, 106, 143, 180, 217, 254, 35, 72, 109, 146, 183, 220, 1, 38])
    store(:dst, y)
  end

  # The index stays live; a lookup16 after it; a table whose differenced
  # quarters coincide.
  g :lumix, {dst: Bytes, input: Bytes}, UInt8, false, :vbmi do
    x = load(:input)
    a = lookup64(x, [11, 48, 85, 122, 159, 196, 233, 14, 51, 88, 125, 162, 199, 236, 17, 54, 91, 128, 165, 202, 239, 20, 57, 94, 131, 168, 205, 242, 23, 60, 97, 134, 171, 208, 245, 26, 63, 100, 137, 174, 211, 248, 29, 66, 103, 140, 177, 214, 251, 32, 69, 106, 143, 180, 217, 254, 35, 72, 109, 146, 183, 220, 1, 38])
    b = lookup16(a, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
    c = add_wrap(b, x)
    store(:dst, c)
  end

  g :lub, {dst: Bytes, input: Bytes}, UInt8, false, :vbmi do
    x = load(:input)
    a = lookup64(x, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 254, 253, 252, 251, 250, 249, 248, 247, 246, 245, 244, 243, 242, 241, 240, 255, 254, 253, 252, 251, 250, 249, 248, 247, 246, 245, 244, 243, 242, 241, 240])
    c = bit_xor(a, x)
    store(:dst, c)
  end

  # lookup64 + popcount + a second source need 15 GPR operands: the whole
  # x86-64 budget, which macOS (rbp kept as frame pointer) lowers to 14, so
  # the kernel compiler rejects this graph there.
  {% unless flag?(:darwin) %}
  g :lucount, {input: Bytes, src_b: Bytes}, UInt8, false, :both do
    x = load(:input)
    y = load(:src_b)
    a = lookup64(x, [11, 48, 85, 122, 159, 196, 233, 14, 51, 88, 125, 162, 199, 236, 17, 54, 91, 128, 165, 202, 239, 20, 57, 94, 131, 168, 205, 242, 23, 60, 97, 134, 171, 208, 245, 26, 63, 100, 137, 174, 211, 248, 29, 66, 103, 140, 177, 214, 251, 32, 69, 106, 143, 180, 217, 254, 35, 72, 109, 146, 183, 220, 1, 38])
    b = popcount(y)
    m = cmp_eq(a, b)
    count_match(m)
  end
  {% end %}

  # Two lookup64 tables (eight shuffle constants once identical ones are shared) fit 16 ymm
  # registers.
  {% for isa in [:avx2, :avx512] %}
    SIMD::Kernel::Compiler.compile :lu2_{{isa.id}}, {{isa}}, params: {dst: Bytes, input: Bytes} do
      x = load(:input)
      a = lookup64(x, [11, 48, 85, 122, 159, 196, 233, 14, 51, 88, 125, 162, 199, 236, 17, 54, 91, 128, 165, 202, 239, 20, 57, 94, 131, 168, 205, 242, 23, 60, 97, 134, 171, 208, 245, 26, 63, 100, 137, 174, 211, 248, 29, 66, 103, 140, 177, 214, 251, 32, 69, 106, 143, 180, 217, 254, 35, 72, 109, 146, 183, 220, 1, 38])
      b = lookup64(x, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 254, 253, 252, 251, 250, 249, 248, 247, 246, 245, 244, 243, 242, 241, 240, 255, 254, 253, 252, 251, 250, 249, 248, 247, 246, 245, 244, 243, 242, 241, 240])
      c = add_wrap(a, b)
      store(:dst, c)
    end
  {% end %}
  SIMD::Kernel::Compiler.compile :lu2_ext, :avx512, vbmi: true, params: {dst: Bytes, input: Bytes} do
    x = load(:input)
    a = lookup64(x, [11, 48, 85, 122, 159, 196, 233, 14, 51, 88, 125, 162, 199, 236, 17, 54, 91, 128, 165, 202, 239, 20, 57, 94, 131, 168, 205, 242, 23, 60, 97, 134, 171, 208, 245, 26, 63, 100, 137, 174, 211, 248, 29, 66, 103, 140, 177, 214, 251, 32, 69, 106, 143, 180, 217, 254, 35, 72, 109, 146, 183, 220, 1, 38])
    b = lookup64(x, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 254, 253, 252, 251, 250, 249, 248, 247, 246, 245, 244, 243, 242, 241, 240, 255, 254, 253, 252, 251, 250, 249, 248, 247, 246, 245, 244, 243, 242, 241, 240])
    c = add_wrap(a, b)
    store(:dst, c)
  end
  SIMD::Kernel::Compiler.compile :lu2_ref, :sse2, scalar_only: true, params: {dst: Bytes, input: Bytes} do
    x = load(:input)
    a = lookup64(x, [11, 48, 85, 122, 159, 196, 233, 14, 51, 88, 125, 162, 199, 236, 17, 54, 91, 128, 165, 202, 239, 20, 57, 94, 131, 168, 205, 242, 23, 60, 97, 134, 171, 208, 245, 26, 63, 100, 137, 174, 211, 248, 29, 66, 103, 140, 177, 214, 251, 32, 69, 106, 143, 180, 217, 254, 35, 72, 109, 146, 183, 220, 1, 38])
    b = lookup64(x, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 254, 253, 252, 251, 250, 249, 248, 247, 246, 245, 244, 243, 242, 241, 240, 255, 254, 253, 252, 251, 250, 249, 248, 247, 246, 245, 244, 243, 242, 241, 240])
    c = add_wrap(a, b)
    store(:dst, c)
  end

  {% end %}

  macro f(name, params, element_type, &block)
    {% for isa in [:sse41, :avx2] %}
      SIMD::Kernel::Compiler.compile :{{name.id}}_{{isa.id}}, {{isa}}, params: {{params}}, element_type: {{element_type}} do
        {{block.body}}
      end
    {% end %}
    SIMD::Kernel::Compiler.compile :{{name.id}}_avx512, :avx512, masked_tail: 1, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
    SIMD::Kernel::Compiler.compile :{{name.id}}_ref, :sse2, scalar_only: true, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
  end

  {% if flag?(:x86_64) %}
  {% for t in [Float32, Float64] %}
    {% sfx = t.stringify.downcase.id %}
    {% for op in %w(floor_float ceil_float round_float trunc_float) %}
      f :{{op.id}}_{{sfx}}, {dst: Slice({{t}}), input: Slice({{t}})}, {{t}} do
        x = load(:input)
        y = {{op.id}}(x)
        store(:dst, y)
      end
    {% end %}

    # The source stays live past each rounding; a rounding of a rounding.
    f :frmix_{{sfx}}, {dst: Slice({{t}}), input: Slice({{t}}), src_b: Slice({{t}})}, {{t}} do
      x = load(:input)
      y = load(:src_b)
      a = floor_float(x)
      b = ceil_float(x)
      c = round_float(y)
      d = trunc_float(y)
      e = floor_float(a)
      g = sub_float(b, e)
      h = mul_float(c, d)
      k = add_float(g, h)
      m = cmp_lt_float(x, y)
      n = choose(m, k, x)
      store(:dst, n)
    end

    f :frsum_{{sfx}}, {input: Slice({{t}})}, {{t}} do
      x = load(:input)
      y = round_float(x)
      sum_float(y)
    end
  {% end %}
  {% end %}
end

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :small_pc, params: {dst: Slice(UInt16), input: Slice(UInt16)}, element_type: UInt16, private_kernels: false do
    x = load(:input)
    y = popcount(x)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :small_pcsum, params: {input: Bytes} do
    x = load(:input)
    y = popcount(x)
    sum_widen(y)
  end

  SIMD::Kernel::Compiler.compile_family :small_lu, params: {dst: Bytes, input: Bytes}, private_kernels: false do
    x = load(:input)
    y = lookup64(x, [0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x4b, 0x4c, 0x4d, 0x4e, 0x4f, 0x50,
                     0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66,
                     0x67, 0x68, 0x69, 0x6a, 0x6b, 0x6c, 0x6d, 0x6e, 0x6f, 0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76,
                     0x77, 0x78, 0x79, 0x7a, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x2b, 0x2f])
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :small_lucount, params: {input: Bytes, src_b: Bytes}, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    a = lookup64(x, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                     32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63])
    b = popcount(y)
    m = cmp_eq(a, b)
    count_match(m)
  end

  SIMD::Kernel::Compiler.compile_family :small_floor, params: {dst: Slice(Float32), input: Slice(Float32)}, element_type: Float32, private_kernels: false do
    x = load(:input)
    y = floor_float(x)
    store(:dst, y)
  end

  SIMD::Kernel::Compiler.compile_family :small_round_sum, params: {input: Slice(Float64)}, element_type: Float64 do
    x = load(:input)
    y = round_float(x)
    sum_float(y)
  end
end

module Test::Small
  PAD     = 80
  LENGTHS = (0..300).to_a + [511, 512, 513, 1023, 4097]
  F32     = [0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0.0, -0.0, -0.3, 0.3, -0.7, 0.7, 0.49999997, -0.49999997,
             8388607.5, -8388607.5, 8388608.0, 16777217.0, 1.0e-40, -1.0e-40, 3.0e38, -3.0e38,
             Float64::INFINITY, -Float64::INFINITY, Float64::NAN]
  F64 = [0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0.0, -0.0, -0.3, 0.3, -0.7, 0.7, 0.49999999999999994, -0.49999999999999994,
         4503599627370495.5, -4503599627370495.5, 4503599627370496.0, 9007199254740993.0, 5.0e-324, -5.0e-324,
         1.0e308, -1.0e308, Float64::INFINITY, -Float64::INFINITY, Float64::NAN]

  def self.avx2? : Bool
    SIMD::CPU.supported?(SIMD::Backend::AVX2)
  end

  def self.run?(isa : String) : Bool
    case isa
    when "sse41"   then SIMD::CPU.sse41?
    when "avx2"    then avx2?
    when "avx512"  then SIMD::CPU.avx512?
    when "vbmi"    then SIMD::CPU.avx512_vbmi?
    when "vpopcnt" then SIMD::CPU.avx512_popcnt?
    when "both"    then SIMD::CPU.avx512_vbmi? && SIMD::CPU.avx512_popcnt?
    else                true
    end
  end

  # kind 0 random, 1 all bits set, 2 alternating extremes, 3 small values,
  # 4 every byte value in turn.
  def self.ints(t : T.class, kind : Int32, n : Int32, off : Int32, rng : Random) : Slice(T) forall T
    buf = Slice(T).new(off + n + PAD) { random_int(T, rng) }
    n.times do |i|
      buf[off + i] = case kind
                     when 1 then T.new!(-1)
                     when 2 then i.even? ? T::MAX : T::MIN
                     when 3 then T.new!(rng.rand(0..3))
                     when 4 then T.new!(i.to_u64 &* 0x0101010101010101_u64)
                     else        random_int(T, rng)
                     end
    end
    buf[off, n]
  end

  # Every bit of a 64-bit element is random; narrower types keep the
  # 32-bit draws (and the sequence) they always had.
  def self.random_int(t : T.class, rng : Random) : T forall T
    sizeof(T) == 8 ? T.new!(rng.rand(UInt64::MAX)) : T.new!(rng.rand(UInt32::MAX))
  end

  def self.floats(t : T.class, kind : Int32, n : Int32, off : Int32, rng : Random) : Slice(T) forall T
    specials = T == Float32 ? F32 : F64
    buf = Slice(T).new(off + n + PAD, T::NAN)
    n.times do |i|
      buf[off + i] = case kind
                     when 1 then T.new(specials[(i * 7 + 3) % specials.size])
                     when 2 then T.new((rng.rand - 0.5) * 8)
                     when 3 then T.new((rng.rand - 0.5) * 1.0e9).round + (i.even? ? T.new(0.5) : T.new(-0.5))
                     else        T.new((rng.rand - 0.5) * 200)
                     end
    end
    buf[off, n]
  end

  def self.same_bits?(a : Slice(Float32), b : Slice(Float32)) : Bool
    a.size == b.size && a.each_with_index.all? { |x, i| x.unsafe_as(UInt32) == b[i].unsafe_as(UInt32) }
  end

  def self.same_bits?(a : Slice(Float64), b : Slice(Float64)) : Bool
    a.size == b.size && a.each_with_index.all? { |x, i| x.unsafe_as(UInt64) == b[i].unsafe_as(UInt64) }
  end
end

private macro int_store(name, t, sources, isas)
  it "{{name.id}} matches the scalar projection and writes nothing past dst" do
    rng = Random.new(62)
    Test::Small::LENGTHS.each do |n|
      {0, 3}.each do |off|
        (0..4).each do |kind|
          {% for i in 0...sources %}
            s{{i}} = Test::Small.ints({{t}}, {{i}} == 0 ? kind : 0, n, off, rng)
          {% end %}
          want = Slice({{t}}).new(n + Test::Small::PAD) { |i| {{t}}.new!(i &* 37 &+ 11) }
          Test::Small::Kernels.{{name.id}}_ref(want[0, n]{% for i in 0...sources %}, s{{i}}{% end %})
          {% for isa in isas %}
            if Test::Small.run?({{isa}})
              got = Slice({{t}}).new(n + Test::Small::PAD) { |i| {{t}}.new!(i &* 37 &+ 11) }
              Test::Support.poison_for_cpu
              Test::Small::Kernels.{{name.id}}_{{(isa == "vbmi" || isa == "vpopcnt" ? "ext" : isa).id}}(got[0, n]{% for i in 0...sources %}, s{{i}}{% end %})
              got.should eq(want), "{{name.id}} {{isa.id}} n=#{n} off=#{off} kind=#{kind}"
            end
          {% end %}
        end
      end
    end
  end
end

private macro int_reduce(name, t, sources, isas)
  it "{{name.id}} matches the scalar projection" do
    rng = Random.new(620)
    Test::Small::LENGTHS.each do |n|
      {0, 1, 3}.each do |off|
        (0..4).each do |kind|
          {% for i in 0...sources %}
            s{{i}} = Test::Small.ints({{t}}, {{i}} == 0 ? kind : (kind + 2) % 5, n, off, rng)
          {% end %}
          want = Test::Small::Kernels.{{name.id}}_ref({% for i in 0...sources %}{{",".id if i > 0}}s{{i}}{% end %})
          {% for isa in isas %}
            if Test::Small.run?({{isa}})
              Test::Support.poison_for_cpu
              Test::Small::Kernels.{{name.id}}_{{(isa == "vbmi" || isa == "vpopcnt" || isa == "both" ? "ext" : isa).id}}({% for i in 0...sources %}{{",".id if i > 0}}s{{i}}{% end %}).should eq(want), "{{name.id}} {{isa.id}} n=#{n} off=#{off} kind=#{kind}"
            end
          {% end %}
        end
      end
    end
  end
end

private macro float_store(name, t, sources)
  it "{{name.id}} matches the scalar projection bit for bit and writes nothing past dst" do
    rng = Random.new(621)
    Test::Small::LENGTHS.each do |n|
      {0, 1}.each do |off|
        (0..3).each do |kind|
          {% for i in 0...sources %}
            s{{i}} = Test::Small.floats({{t}}, {{i}} == 0 ? kind : (kind + 1) % 4, n, off, rng)
          {% end %}
          want = Slice({{t}}).new(n + Test::Small::PAD) { |i| {{t}}.new(i) }
          Test::Small::Kernels.{{name.id}}_ref(want[0, n]{% for i in 0...sources %}, s{{i}}{% end %})
          {% for isa in %w(sse41 avx2 avx512) %}
            if Test::Small.run?({{isa}})
              got = Slice({{t}}).new(n + Test::Small::PAD) { |i| {{t}}.new(i) }
              Test::Support.poison_for_cpu
              Test::Small::Kernels.{{name.id}}_{{isa.id}}(got[0, n]{% for i in 0...sources %}, s{{i}}{% end %})
              Test::Small.same_bits?(got, want).should be_true, "{{name.id}} {{isa.id}} n=#{n} off=#{off} kind=#{kind}"
            end
          {% end %}
        end
      end
    end
  end
end

{% if flag?(:x86_64) %}
describe "popcount" do
  {% for t in [UInt8, Int8, UInt16, Int16, UInt32, Int32, UInt64, Int64] %}
    int_store :pc_{{t.stringify.downcase.id}}, {{t}}, 1, ["sse2", "sse41", "avx2", "avx512", "vpopcnt"]
    int_store :pcmix_{{t.stringify.downcase.id}}, {{t}}, 2, ["sse2", "sse41", "avx2", "avx512", "vpopcnt"]
  {% end %}
  int_reduce :pcsum, UInt8, 1, ["sse2", "sse41", "avx2", "avx512", "vpopcnt"]
  int_reduce :pcmax, UInt32, 1, ["sse2", "sse41", "avx2", "avx512", "vpopcnt"]
  int_reduce :pccount, Int16, 2, ["sse2", "sse41", "avx2", "avx512", "vpopcnt"]

  it "the scalar projection is the bit count in the element type" do
    d = Slice(Int8).new(2)
    Test::Small::Kernels.pc_int8_ref(d, Slice(Int8).new(2) { |i| i == 0 ? -1_i8 : -128_i8 })
    d.should eq(Slice[8_i8, 1_i8])
    w = Slice(Int32).new(1)
    Test::Small::Kernels.pc_int32_ref(w, Slice[-1])
    w[0].should eq(32)
    q = Slice(Int64).new(3)
    Test::Small::Kernels.pc_int64_ref(q, Slice[-1_i64, Int64::MIN, 0x5555555555555555_i64])
    q.should eq(Slice[64_i64, 1_i64, 32_i64])
    Test::Small::Kernels.pcsum_ref(Bytes.new(1000, 255_u8)).should eq(8000_u64)
  end
end

describe "lookup64" do
  int_store :lu, UInt8, 1, ["sse41", "avx2", "avx512", "vbmi"]
  int_store :lumix, UInt8, 1, ["sse41", "avx2", "avx512", "vbmi"]
  int_store :lub, UInt8, 1, ["sse41", "avx2", "avx512", "vbmi"]
  int_store :lu2, UInt8, 1, ["avx2", "avx512", "vbmi"]
  {% unless flag?(:darwin) %}
    int_reduce :lucount, UInt8, 2, ["sse41", "avx2", "avx512", "both"]
  {% end %}

  it "the scalar projection is table[v & 63]" do
    src = Bytes.new(256) { |i| i.to_u8 }
    d = Bytes.new(256)
    Test::Small::Kernels.lu_ref(d, src)
    d.each_with_index { |v, i| v.should eq(Test::Small::Kernels::T64A[i & 63]) }
  end
end

describe "float rounding" do
  {% for t in [Float32, Float64] %}
    {% for op in %w(floor_float ceil_float round_float trunc_float) %}
      float_store :{{op.id}}_{{t.stringify.downcase.id}}, {{t}}, 1
    {% end %}
    float_store :frmix_{{t.stringify.downcase.id}}, {{t}}, 2

    it "frsum_{{t.stringify.downcase.id}} matches the scalar projection" do
      rng = Random.new(622)
      Test::Small::LENGTHS.each do |n|
        (0..3).each do |kind|
          s = Test::Small.floats({{t}}, kind == 1 ? 2 : kind, n, 1, rng)
          want = Test::Small::Kernels.frsum_{{t.stringify.downcase.id}}_ref(s)
          {% for isa in %w(sse41 avx2 avx512) %}
            if Test::Small.run?({{isa}})
              Test::Support.poison_for_cpu
              got = Test::Small::Kernels.frsum_{{t.stringify.downcase.id}}_{{isa.id}}(s)
              # Sums group lanes differently from the scalar loop; rounded
              # values are integers, so small sums are exact.
              got.should eq(want), "frsum {{isa.id}} n=#{n} kind=#{kind}" if kind != 3
            end
          {% end %}
        end
      end
    end
  {% end %}

  it "rounds halves, signed zeros and the largest non-integers exactly" do
    src = Slice[-2.5_f32, -1.5_f32, -0.5_f32, -0.3_f32, 0.5_f32, 1.5_f32, 2.5_f32, -0.0_f32, 8388607.5_f32, -8388607.5_f32]
    d = Slice(Float32).new(src.size)
    Test::Small::Kernels.round_float_float32_ref(d, src)
    Test::Small.same_bits?(d, Slice[-2.0_f32, -2.0_f32, -0.0_f32, -0.0_f32, 0.0_f32, 2.0_f32, 2.0_f32, -0.0_f32, 8388608.0_f32, -8388608.0_f32]).should be_true
    Test::Small::Kernels.ceil_float_float32_ref(d, src)
    Test::Small.same_bits?(d, Slice[-2.0_f32, -1.0_f32, -0.0_f32, -0.0_f32, 1.0_f32, 2.0_f32, 3.0_f32, -0.0_f32, 8388608.0_f32, -8388607.0_f32]).should be_true
  end
end

describe "float rounding under another MXCSR rounding mode" do
  # Each rounding encodes its mode in the instruction (immediate 8-11, which
  # also suppresses the inexact exception), so a caller's fesetround, which
  # glibc applies to MXCSR, must not change any result. Modes: downward,
  # upward and toward zero.
  it "floor, ceil, round and trunc ignore the caller's rounding mode" do
    {% for t in [Float32, Float64] %}
      {% sfx = t.stringify.downcase.id %}
      src = ({{t == Float32 ? "Test::Small::F32".id : "Test::Small::F64".id}}).map(&.to_{{t == Float32 ? "f32".id : "f64".id}})
      src = Slice({{t}}).new(src.size * 3) { |i| src[i % src.size] * (i // src.size + 1) }
      {% for op in %w(floor_float ceil_float round_float trunc_float) %}
        want = Slice({{t}}).new(src.size)
        Test::Small::Kernels.{{op.id}}_{{sfx}}_ref(want, src)
        {% for isa in %w(sse41 avx2 avx512) %}
          if Test::Small.run?({{isa}})
            # fesetround takes platform constants for downward, upward and
            # toward zero. Windows uses _RC_DOWN, _RC_UP and _RC_CHOP.
            # The glibc and macOS values also differ from the raw MXCSR bits.
            {% if flag?(:win32) %}[0x100, 0x200, 0x300]{% else %}[0x400, 0x800, 0xC00]{% end %}.each do |mode|
              got = Slice({{t}}).new(src.size)
              old = Test::Rounding.fegetround
              Test::Rounding.fesetround(mode).should eq(0)
              begin
                Test::Support.poison_for_cpu
                Test::Small::Kernels.{{op.id}}_{{sfx}}_{{isa.id}}(got, src)
              ensure
                Test::Rounding.fesetround(old)
              end
              Test::Small.same_bits?(got, want).should be_true, "{{op.id}} {{sfx}} {{isa.id}} mode=#{mode}"
            end
          end
        {% end %}
      {% end %}
    {% end %}
  end
end
{% end %}

describe "popcount, lookup64 and float rounding families" do
  it "Auto, SSE2 and AVX2 match the Scalar backend" do
    rng = Random.new(6262)
    backends = [SIMD::Backend::Auto]
    backends << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
    backends << SIMD::Backend::AVX2 if Test::Small.avx2?
    gen = SIMD::X86::Family::Generated
    ((0..300).to_a + [1000, 4097, 70000]).each do |n|
      a = Test::Small.ints(UInt16, n % 5, n, 1, rng)
      b = Test::Small.ints(UInt8, n % 5, n, 0, rng)
      c = Test::Small.ints(UInt8, (n + 2) % 5, n, 2, rng)
      f = Test::Small.floats(Float32, n % 4, n, 0, rng)
      e = Test::Small.floats(Float64, n.odd? ? 2 : 0, n, 0, rng)
      wa = Slice(UInt16).new(n)
      gen.small_pc(wa, a, backend: SIMD::Backend::Scalar)
      wb = Bytes.new(n)
      gen.small_lu(wb, b, backend: SIMD::Backend::Scalar)
      wf = Slice(Float32).new(n)
      gen.small_floor(wf, f, backend: SIMD::Backend::Scalar)
      want = {gen.small_pcsum(b, backend: SIMD::Backend::Scalar), gen.small_lucount(b, c, backend: SIMD::Backend::Scalar),
              gen.small_round_sum(e, backend: SIMD::Backend::Scalar)}
      backends.each do |be|
        Test::Support.poison_for_cpu
        got = {gen.small_pcsum(b, backend: be), gen.small_lucount(b, c, backend: be), gen.small_round_sum(e, backend: be)}
        got.should eq(want), "#{be} n=#{n}"
        da = Slice(UInt16).new(n)
        gen.small_pc(da, a, backend: be)
        da.should eq(wa), "pc #{be} n=#{n}"
        db = Bytes.new(n)
        gen.small_lu(db, b, backend: be)
        db.should eq(wb), "lu #{be} n=#{n}"
        df = Slice(Float32).new(n)
        gen.small_floor(df, f, backend: be)
        Test::Small.same_bits?(df, wf).should be_true, "floor #{be} n=#{n}"
      end
    end
  end

  {% if flag?(:x86_64) %}
    it "has _avx512_ext kernels for popcount and lookup64 graphs and SSE4.1 kernels" do
      gen = SIMD::X86::Family::Generated
      gen.responds_to?(:small_pc_avx512_ext).should be_true
      gen.responds_to?(:small_lu_avx512_ext).should be_true
      gen.responds_to?(:small_lucount_avx512_ext).should be_true
      gen.responds_to?(:small_pc_sse41).should be_true
      gen.responds_to?(:small_lu_sse41).should be_true
      gen.responds_to?(:small_floor_sse41).should be_true
      gen.responds_to?(:small_floor_avx512_ext).should be_false
      gen.responds_to?(:shuffle_pop_avx512_ext).should be_false
    end
  {% end %}
end
