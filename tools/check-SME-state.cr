# Standalone process because changing the Linux streaming length and
# instrumenting the layout helpers would affect unrelated specs.
# Run on AArch64 with SME2, SME_F64F64, I8MM and DotProd. Lengths are in bytes.
#   crystal run --release tools/check-SME-state.cr -- 64
#   qemu-aarch64 -cpu max,sme-default-vector-length=64 ./check-SME-state 64 32
require "../src/SIMD/algebra/linear"
require "../src/SIMD/distances"
require "../src/SIMD/quantization"

{% if flag?(:aarch64) %}
  {% if flag?(:linux) %}
    lib LibC
      PR_SME_SET_VL = 63

      fun prctl(option : Int32, arg2 : UInt64, arg3 : UInt64, arg4 : UInt64, arg5 : UInt64) : Int32
    end
  {% end %}

  # Both layouts trace as neon_sme2. Record actual entry to each helper,
  # including the I8MM fallback for rows outside the last complete pass.
  module SIMD::ARM::SME::Quantization
    {% for layout in [:gemv_four_rows, :gemv_four_vectors] %}
      @[TargetFeature("+sme2")]
      def self.{{layout.id}}(params : Pointer(UInt64)) : Nil
        Check::SME.helpers << {{layout}}
        previous_def
      end
    {% end %}
  end

  module SIMD::Quantization
    @[NoInline]
    private def self.gemv_u8_i8_i32_neon_i8mm(
      y_ptr : Pointer(Int32), a_ptr : Pointer(UInt8), x_ptr : Pointer(Int8), m : Int32, k : Int32,
    ) : Nil
      Check::SME.helpers << :i8mm
      previous_def
    end
  end

  # Model a caller with a pending AAPCS64 lazy save. Load and compare all
  # ZA slices. Only PSTATE.ZA changes, so streaming mode stays off.
  module Check::ZA
    private def self.svcr
      value = 0_u64
      asm("mrs $0, S3_3_C4_C2_2" : "=r"(value) ::: "volatile")
      value
    end

    private def self.tpidr2
      value = 0_u64
      asm("mrs $0, S3_3_C13_C0_5" : "=r"(value) ::: "volatile")
      value
    end

    def self.require_clean
      raise "expected SM=0, ZA=0 and TPIDR2_EL0=0" unless svcr == 0 && tpidr2 == 0
    end

    @[TargetFeature("+sme")]
    private def self.prepare(pattern : UInt8*, block : UInt64*)
      asm("smstart za
           rdsvl x9, #1
           mov x10, $0
           mov w12, wzr
           1:
           ldr za[w12, 0], [x10]
           add x10, x10, x9
           add w12, w12, #1
           cmp w12, w9
           b.lo 1b
           msr S3_3_C13_C0_5, $1"
              :: "r"(pattern), "r"(block) : "x9", "x10", "x12", "za", "cc", "memory" : "volatile")
    end

    @[TargetFeature("+sme")]
    private def self.finish(output : UInt8*)
      # Avoid storing disabled ZA if the callee destroyed the caller state.
      asm("msr S3_3_C13_C0_5, xzr
           mrs x9, S3_3_C4_C2_2
           tbz x9, #1, 2f
           rdsvl x9, #1
           mov x10, $0
           mov w12, wzr
           1:
           str za[w12, 0], [x10]
           add x10, x10, x9
           add w12, w12, #1
           cmp w12, w9
           b.lo 1b
           smstop za
           2:"
              :: "r"(output) : "x9", "x10", "x12", "za", "cc", "memory" : "volatile")
    end

    def self.with_dormant(bytes, name, &)
      require_clean
      pattern = Bytes.new(bytes * bytes) { |i| ((13 * i + 17 * (i // bytes) + 5) & 255).to_u8 }
      output = Bytes.new(pattern.size)
      saved = Bytes.new(pattern.size, 0xa5_u8)
      # TPIDR2 block on little-endian AArch64: buffer address, 16-bit
      # slice count and six reserved bytes set to zero.
      block = Slice(UInt64).new(2, 0_u64)
      block[0] = saved.to_unsafe.address
      block[1] = bytes.to_u64
      pointer = block.to_unsafe
      preserved = false
      prepare(pattern.to_unsafe, pointer)
      begin
        raise "invalid dormant ZA setup" unless svcr == 2 && tpidr2 == pointer.address
        Check::SME.check_width(bytes)
        yield
        preserved = svcr == 2 && tpidr2 == pointer.address
      ensure
        finish(output.to_unsafe)
      end
      require_clean
      raise "#{name} damaged dormant ZA" unless preserved && output == pattern
      unless block[0] == saved.to_unsafe.address && block[1] == bytes.to_u64 && saved.all? { |b| b == 0xa5_u8 }
        raise "#{name} modified the caller's save block or buffer"
      end
    end
  end

  class Check::SME
    class_getter helpers = [] of Symbol

    def initialize(@bytes : Int32, @dormant : Bool)
    end

    @[TargetFeature("+sme")]
    private def self.live_bytes : Int32
      bytes = 0_i64
      asm("rdsvl $0, #1" : "=r"(bytes) ::: "volatile")
      bytes.to_i32
    end

    def self.check_width(bytes : Int32)
      # A stale width can undersize packed scratch. Stop before any products.
      raise "unexpected SME feature change" unless SIMD::CPU.sme? && SIMD::CPU.sme2? && SIMD::CPU.sme_f64f64?
      actual = live_bytes
      public_width = SIMD::CPU.sme_vector_bytes
      raise "expected #{bytes} bytes, rdsvl=#{actual}, public=#{public_width}" unless actual == bytes && public_width == bytes
    end

    private def check_route(op, n, clean, fallback, &)
      self.class.helpers.clear
      events = SIMD::CPU.capture_dispatch do
        if @dormant
          Check::ZA.with_dormant(@bytes, op) { yield }
        else
          yield
          Check::ZA.require_clean
        end
      end
      suffix = @dormant ? fallback : clean
      expected = SIMD::CPU::Dispatch::Event.new(op, n, SIMD::Backend::NEON, suffix, nil)
      raise "expected #{expected}, saw #{events}" unless events == [expected]
    end

    private def check_gemv(m, k, expected)
      a = Slice(UInt8).new(m * k) { |i| (i % 251 + 1).to_u8 }
      x = Slice(Int8).new(k) { |i| (i % 13 - 6).to_i8 }
      y = Slice(Int32).new(m, -1)
      reference = y.dup
      SIMD::Quantization.gemv_u8_i8_i32(reference, a, x, m, k, backend: SIMD::Backend::Scalar)
      check_route("Quantization.gemv_u8_i8_i32", k, "neon_sme2", "neon_i8mm") do
        SIMD::Quantization.gemv_u8_i8_i32(y, a, x, m, k, backend: SIMD::Backend::NEON)
      end
      expected = [:i8mm] if @dormant
      helpers = self.class.helpers
      raise "GEMV #{m}×#{k} expected #{expected}, saw #{helpers}" unless helpers == expected
      raise "wrong GEMV #{m}×#{k}" unless y == reference
    end

    def check_products
      Check::ZA.require_clean
      self.class.check_width(@bytes)

      {% for typ, suffix in {Float32 => :f32, Float64 => :f64} %}
        m, n, k = 20, 40, 512
        a = Slice({{typ}}).new(m * k) { |i| {{typ}}.new(i % 7 - 3) }
        b = Slice({{typ}}).new(k * n) { |i| {{typ}}.new(i % 5 - 2) }
        c = Slice({{typ}}).new(m * n)
        reference = c.dup
        SIMD::Algebra::Linear.gemm_{{suffix.id}}(reference, a, b, m, n, k, backend: SIMD::Backend::Scalar)
        check_route("Algebra::Linear.gemm_{{suffix.id}}", n, "neon_sme", "neon") do
          SIMD::Algebra::Linear.gemm_{{suffix.id}}(c, a, b, m, n, k, backend: SIMD::Backend::NEON)
        end
        raise "wrong GEMM {{typ}}" unless c == reference
      {% end %}

      if @bytes == 256
        # A four-row pass needs 256 rows. A four-vector pass needs 64.
        check_gemv(128, 128, [:gemv_four_vectors])
        check_gemv(256, 128, [:gemv_four_rows])
      else
        check_gemv(128, 128, [:gemv_four_rows])
      end
      check_gemv(80, 1024, @bytes >= 128 ? [:gemv_four_vectors, :i8mm] : [:gemv_four_vectors])
    end

    def check_dots
      {% for typ, suffix in {Float32 => :f32, Float64 => :f64} %}
        a = Slice({{typ}}).new(4096, {{typ}}.new(3))
        b = Slice({{typ}}).new(a.size, {{typ}}.new(2))
        dot = {{typ}}.zero
        check_route("SIMD.dot_{{suffix.id}}", a.size, "neon_sme2", "neon") do
          dot = SIMD.dot_{{suffix.id}}(a, b, backend: SIMD::Backend::NEON)
        end
        raise "wrong {{typ}} dot" unless dot == a.size * 6
      {% end %}

      u = Slice(UInt8).new(16384, 3_u8)
      v = Slice(Int8).new(u.size, 2_i8)
      product = 0
      check_route("Quantization.dot_u8_i8", u.size, "neon_sme2", "neon_i8mm") do
        product = SIMD::Quantization.dot_u8_i8(u, v, backend: SIMD::Backend::NEON)
      end
      raise "wrong UInt8 × Int8 dot" unless product == u.size * 6
      check_route("Quantization.dot_i8_i8", v.size, "neon_sme2", "neon_dotprod") do
        product = SIMD::Quantization.dot_i8_i8(v, v, backend: SIMD::Backend::NEON)
      end
      raise "wrong Int8 × Int8 dot" unless product == v.size * 4
    end

    def check_all
      check_products
      check_gemv(256, 64, [:gemv_four_rows])
      check_gemv(64, 1024, [:gemv_four_vectors])
      check_dots
      puts "SME #{@bytes} bytes, #{@dormant ? "dormant" : "clean"} ZA: products, routes and caller state passed"
    end
  end

  abort "requires SME2, SME_F64F64, I8MM and DotProd" unless SIMD::CPU.sme2? && SIMD::CPU.sme_f64f64? && SIMD::CPU.i8mm? && SIMD::CPU.dotprod?
  abort "usage: check-SME-state INITIAL_BYTES [NEW_BYTES]" unless ARGV.size.in?(1..2)
  bytes = ARGV[0].to_i
  if target = ARGV[1]?
    {% if flag?(:linux) %}
      Check::SME.new(bytes, false).check_products
      bytes = target.to_i
      abort "expected 32, 64 or 256 bytes" unless {32, 64, 256}.includes?(bytes)
      Check::ZA.require_clean
      result = LibC.prctl(LibC::PR_SME_SET_VL, bytes.to_u64, 0_u64, 0_u64, 0_u64)
      raise "PR_SME_SET_VL(#{bytes}) returned #{result}" unless result == bytes
    {% else %}
      abort "changing the streaming length requires Linux"
    {% end %}
  end
  clean = Check::SME.new(bytes, false)
  clean.check_all
  Check::ZA.with_dormant(bytes, "no-call control") { }
  Check::SME.new(bytes, true).check_all
  clean.check_all
{% else %}
  abort "requires AArch64"
{% end %}
