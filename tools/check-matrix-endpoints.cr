# Build as a standalone binary. Only this process overrides the initial
# cursors. Public dispatch, address calculations and loop exits stay intact.
#
# Examples on an SME2 host with I8MM and DotProd, after building with --release:
#   ./check-matrix-endpoints neon_sme
#   SIMD_DISABLE_FEATURES=sme ./check-matrix-endpoints neon neon_i8mm
#   SIMD_DISABLE_FEATURES=sme2,i8mm ./check-matrix-endpoints rows neon_dotprod
# Examples on x86-64:
#   ./check-matrix-endpoints avx512_fma avx512_vnni
#   SIMD_DISABLE_FEATURES=fma,vnni ./check-matrix-endpoints avx2 avx2
require "../src/SIMD/algebra/linear"
require "../src/SIMD/quantization"
require "c/sys/mman"
require "c/unistd"

module SIMD::Loops
  def self.each_matrix_block(first : Int32, limit : Int32, step : Int32, &) : Nil
    first = (limit - 1) // step * step if limit == Int32::MAX
    previous_def(first, limit, step) { |start, stop| yield start, stop }
  end

  def self.each_four_rows(row : Int32, limit : Int32, &) : Int32
    # GEMV starts at zero. Keep the last full group and three trailing rows.
    # In GEMM the outer block loop already positioned the row cursor.
    row = limit - 7 if row == 0 && limit == Int32::MAX
    previous_def(row, limit) { |r| yield r }
  end
end

{% if flag?(:aarch64) %}
  # The ordinary and masked loops share a trace suffix.
  module SIMD::Quantization
    class_getter row_helpers = [] of String

    {% for variant in %w(i8mm dotprod i8mm_masked dotprod_masked) %}
      @[NoInline]
      private def self.gemv_u8_i8_i32_neon_{{variant.id}}(
        y_ptr : Pointer(Int32), a_ptr : Pointer(UInt8), x_ptr : Pointer(Int8), m : Int32, k : Int32,
      ) : Nil
        row_helpers << {{variant}}
        previous_def
      end
    {% end %}
  end
{% end %}

module Matrix::Endpoints
  alias Backend = SIMD::Backend
  LIMIT = Int32::MAX
  PAGE  = LibC.sysconf(LibC::SC_PAGESIZE).to_u64

  # Reserve the logical slice plus a guard page. Only the page immediately
  # before the guard is accessible, initially zero. It fits the widest panel.
  def self.sparse(type : T.class, n : Int32, &) forall T
    bytes = n.to_u64 * sizeof(T)
    span = (bytes + PAGE - 1) // PAGE * PAGE + PAGE
    memory = LibC.mmap(nil, span, LibC::PROT_NONE, LibC::MAP_PRIVATE | LibC::MAP_ANON, -1, 0)
    raise "mmap failed for #{span} bytes" if memory == LibC::MAP_FAILED
    begin
      edge = memory.as(UInt8*) + (span - PAGE)
      raise "mprotect failed" unless LibC.mprotect((edge - PAGE).as(Void*), PAGE, LibC::PROT_READ | LibC::PROT_WRITE) == 0
      yield Slice(T).new((edge - bytes).as(T*), n)
    ensure
      raise "munmap failed" unless LibC.munmap(memory, span) == 0
    end
  end

  def self.check(op, n, backend, suffix, &)
    expected = SIMD::CPU::Dispatch::Event.new(op, n, backend, suffix, nil)
    events = SIMD::CPU.capture_dispatch { yield }
    raise "expected #{expected}, got #{events}" unless events == [expected]
  end

  def self.floating(backend, suffix)
    count = 0
    {% for type, name in {Float32 => :f32, Float64 => :f64} %}
      [{LIMIT, 1, 1}, {1, LIMIT, 1}, {1, 1, LIMIT}].each do |(m, n, k)|
        # SME processes all columns inside assembly, with no column cursor.
        next if n == LIMIT && suffix == "neon_sme"
        sparse({{type}}, m * k) do |a|
          sparse({{type}}, k * n) do |b|
            sparse({{type}}, m * n) do |c|
              # One nonzero term at the very end, independent of panel size.
              a[-1] = {{type}}.new(3)
              b[-1] = {{type}}.new(5)
              check("Algebra::Linear.gemm_{{name.id}}", n, backend, suffix) do
                SIMD::Algebra::Linear.gemm_{{name.id}}(c, a, b, m, n, k, backend: backend)
              end
              raise "wrong GEMM {{name.id}} #{m}×#{n}×#{k} result" unless c[-1] == 15
              count += 1
            end
          end
        end
      end
      unless suffix == "neon_sme"
        sparse({{type}}, LIMIT) do |a|
          sparse({{type}}, LIMIT) do |y|
            a[-7, 7].fill({{type}}.new(3))
            x = Slice({{type}}).new(1, {{type}}.new(5))
            check("Algebra::Linear.gemv_{{name.id}}", 1, backend, suffix) do
              SIMD::Algebra::Linear.gemv_{{name.id}}(y, a, x, LIMIT, 1, backend: backend)
            end
            raise "wrong GEMV {{name.id}} result" unless y[-7, 7].all? { |v| v == 15 }
            count += 1
          end
        end
      end
    {% end %}
    count
  end

  def self.quantized(backend, suffix, m, k)
    sparse(UInt8, m * k) do |a|
      sparse(Int32, m) do |y|
        a[-7 * k, 7 * k].fill(201_u8)
        x = Slice(Int8).new(k, -3_i8)
        {% if flag?(:aarch64) %}
          SIMD::Quantization.row_helpers.clear
        {% end %}
        check("Quantization.gemv_u8_i8_i32", k, backend, suffix) do
          SIMD::Quantization.gemv_u8_i8_i32(y, a, x, m, k, backend: backend)
        end
        raise "wrong quantized GEMV #{m}×#{k} result" unless y[-7, 7].all? { |v| v == -603 * k }
        {% if flag?(:aarch64) %}
          helpers = SIMD::Quantization.row_helpers
          name = suffix.lchop("neon_") + (k == 18 ? "_masked" : "")
          expected = suffix == "neon" || suffix == "scalar" ? [] of String : [name]
          raise "expected #{expected}, got #{helpers}" unless helpers == expected
        {% end %}
      end
    end
  end

  def self.run
    usage = "usage: check-matrix-endpoints neon_sme | LINEAR_SUFFIX|rows QUANTIZED_SUFFIX"
    route = ARGV[0]? || ""
    abort usage unless ARGV.size == (route == "neon_sme" ? 1 : 2)
    backend = case route
              when "neon_sme", "neon", "rows" then Backend::NEON
              when "sse2"                     then Backend::SSE2
              when "avx2", "avx2_fma"         then Backend::AVX2
              when "avx512_fma"               then Backend::AVX512
              when "scalar"                   then Backend::Scalar
              else
                abort usage
              end
    if route == "neon_sme"
      abort "expected SME with Float64 support" unless SIMD::CPU.sme_f64f64?
      raise "missing SME endpoints" unless floating(backend, route) == 4
      puts "4 SME GEMM endpoints passed"
      return
    end

    suffix = ARGV[1]
    if route == "rows"
      abort "mask sme2 for row loops" if SIMD::CPU.sme2?
      # k=1 at the maximum row count. Use small shapes for both column tails.
      quantized(backend, suffix, LIMIT, 1)
      quantized(backend, suffix, 7, 16)
      quantized(backend, suffix, 7, 18)
      puts "quantized GEMV endpoint and row loops passed (#{suffix})"
    else
      abort "mask sme for ordinary GEMM" if backend.neon? && SIMD::CPU.sme?
      raise "missing ordinary floating endpoints" unless floating(backend, route) == 8
      quantized(backend, suffix, LIMIT, 1)
      puts "9 ordinary GEMM/GEMV endpoints passed (#{route}, #{suffix})"
    end
  end
end

Matrix::Endpoints.run
