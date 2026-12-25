require "option_parser"
require "../src/SIMD"

module Benchmark::Numeric
  BATCHES = 5

  struct Configuration
    property size : Int32
    property iters : Int32
    property filter : String?

    def initialize(@size = 65_536, @iters = 200, @filter = nil)
    end
  end

  struct Result
    getter name : String
    getter throughputs : Hash(SIMD::Backend, Float64)

    def initialize(@name : String, @throughputs : Hash(SIMD::Backend, Float64))
    end
  end

  def self.parse_args(args : Array(String)) : Configuration
    config = Configuration.new

    OptionParser.parse(args) do |parser|
      parser.banner = "Usage: benchmark-numeric [options]"
      parser.on("--size N", "Number of elements per benchmark (default: 65536)") do |val|
        n = val.to_i32?
        if n.nil? || n <= 0
          STDERR.puts "Error: --size must be a positive integer (got #{val.inspect})"
          exit 1
        end
        config.size = n
      end
      parser.on("--iters N", "Timed iterations per benchmark/backend (default: 200)") do |val|
        n = val.to_i32?
        if n.nil? || n <= 0
          STDERR.puts "Error: --iters must be a positive integer (got #{val.inspect})"
          exit 1
        end
        config.iters = n
      end
      parser.on("--filter SUBSTR", "Case-insensitive substring filter on benchmark name") do |val|
        config.filter = val
      end
      parser.on("-h", "--help", "Show this help") do
        puts parser
        exit 0
      end
    end

    config
  end

  def self.target_backends : Array(SIMD::Backend)
    backends = [] of SIMD::Backend
    {% if flag?(:x86_64) %}
      [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto].each do |b|
        backends << b if SIMD::CPU.supported?(b)
      end
    {% elsif flag?(:aarch64) %}
      [SIMD::Backend::Scalar, SIMD::Backend::NEON, SIMD::Backend::Auto].each do |b|
        backends << b if SIMD::CPU.supported?(b)
      end
    {% else %}
      backends << SIMD::Backend::Scalar
      backends << SIMD::Backend::Auto
    {% end %}
    backends
  end

  def self.backend_label(backend : SIMD::Backend) : String
    case backend
    when .scalar? then "Scalar"
    when .sse2?   then "SSE2"
    when .avx2?   then "AVX2"
    when .neon?   then "NEON"
    when .auto?   then "Auto"
    else               backend.to_s
    end
  end

  def self.print_banner(config : Configuration, backends : Array(SIMD::Backend)) : Nil
    puts "Track 4 Throughput Benchmark Harness (SIMD #{SIMD::VERSION})"
    puts "Configuration: size=#{config.size} elements, iters=#{config.iters}, batches=#{BATCHES}, l1d=#{SIMD::CPU.l1d_bytes} B"
    {% if flag?(:x86_64) %}
      puts "Host: x86_64 | features: avx512_fp16=#{SIMD::CPU.avx512_fp16?} avx512f=#{SIMD::CPU.avx512?} avx512_bf16=#{SIMD::CPU.avx512_bf16?} avx2=#{SIMD::CPU.supported?(SIMD::Backend::AVX2)} fma=#{SIMD::CPU.fma?} f16c=#{SIMD::CPU.f16c?} sse2=#{SIMD::CPU.supported?(SIMD::Backend::SSE2)}"
    {% elsif flag?(:aarch64) %}
      puts "Host: aarch64 | features: neon=#{SIMD::CPU.supported?(SIMD::Backend::NEON)} arm_fp16=#{SIMD::CPU.arm_fp16?} arm_bf16=#{SIMD::CPU.arm_bf16?} dotprod=#{SIMD::CPU.dotprod?} sve=#{SIMD::CPU.sve?}"
    {% else %}
      puts "Host: generic | features: scalar_only=true"
    {% end %}
    puts "Backends: #{backends.map { |b| backend_label(b) }.join(", ")}"
    if filter = config.filter
      puts "Filter: #{filter.inspect}"
    end
    puts
  end

  # Deterministic PRNG (xorshift64*) for reproducible benchmark inputs.
  private class Generator
    @state : UInt64

    def initialize(seed : UInt64 = 0x9E37_79B9_7F4A_7C15_u64)
      @state = seed == 0_u64 ? 1_u64 : seed
    end

    def next_u64 : UInt64
      x = @state
      x ^= x >> 12
      x ^= x << 25
      x ^= x >> 27
      @state = x
      x &* 0x2545_F491_4F6C_DD1D_u64
    end

    def next_f64(min : Float64, max : Float64) : Float64
      u = (next_u64 >> 11).to_f64 / (1_u64 << 53).to_f64
      min + u * (max - min)
    end

    def next_f32(min : Float32, max : Float32) : Float32
      next_f64(min.to_f64, max.to_f64).to_f32
    end
  end

  def self.measure_m_elem_per_sec(elements : Int32, iters : Int32, sink : Pointer(Float64), &block : -> Float64) : Float64
    warmup = {iters // 10, 4}.max
    acc = sink.value
    warmup.times do
      acc += yield
    end

    batches = iters >= BATCHES ? BATCHES : iters
    batch_iters = {iters // batches, 1}.max
    per_iter_ns = Array(Float64).new(batches)

    batches.times do
      t0 = Time.instant
      batch_iters.times do
        acc += yield
      end
      elapsed = (Time.instant - t0).total_nanoseconds
      per_iter_ns << (elapsed / batch_iters.to_f64)
    end

    sink.value = acc
    per_iter_ns.sort!
    median_ns = per_iter_ns[batches // 2]
    return 0.0 if median_ns <= 0.0
    # elements / (median_ns * 1e-9) / 1e6 == elements * 1000.0 / median_ns
    (elements.to_f64 * 1000.0) / median_ns
  end

  def self.matches_filter?(name : String, filter : String?) : Bool
    return true if filter.nil? || filter.empty?
    name.downcase.includes?(filter.downcase)
  end

  def self.run(config : Configuration) : Nil
    backends = target_backends
    print_banner(config, backends)

    n = config.size
    iters = config.iters
    rng = Generator.new(0x5452_4143_4B34_0001_u64)

    # FP16 buffers (UInt16 bit patterns) and F32 conversion buffers.
    a_fp16 = Slice(UInt16).new(n) { SIMD::FP16.from_f32_scalar(rng.next_f32(-2.0_f32, 2.0_f32)) }
    b_fp16 = Slice(UInt16).new(n) do
      # Random signs and magnitudes in [0.5, 2.5] keep divisors away from zero.
      mag = rng.next_f32(0.5_f32, 2.5_f32)
      val = (rng.next_u64 & 1_u64) == 0_u64 ? mag : -mag
      SIMD::FP16.from_f32_scalar(val)
    end
    c_fp16 = Slice(UInt16).new(n) { SIMD::FP16.from_f32_scalar(rng.next_f32(-2.0_f32, 2.0_f32)) }
    dst_fp16 = Slice(UInt16).new(n, 0_u16)

    # Float32 / Float64 general buffers.
    a_f32 = Slice(Float32).new(n) { rng.next_f32(-2.0_f32, 2.0_f32) }
    b_f32 = Slice(Float32).new(n) { rng.next_f32(-2.0_f32, 2.0_f32) }
    dst_f32 = Slice(Float32).new(n, 0.0_f32)

    a_f64 = Slice(Float64).new(n) { rng.next_f64(-2.0, 2.0) }
    b_f64 = Slice(Float64).new(n) { rng.next_f64(-2.0, 2.0) }
    dst_f64 = Slice(Float64).new(n, 0.0)
    dst_f32_b = Slice(Float32).new(n, 0.0_f32)
    dst_f64_b = Slice(Float64).new(n, 0.0)

    # Transcendental input domains (finite, non-saturating, strictly positive for log).
    exp_f32_in = Slice(Float32).new(n) { rng.next_f32(-8.0_f32, 8.0_f32) }
    log_f32_in = Slice(Float32).new(n) { rng.next_f32(0.1_f32, 100.0_f32) }
    tanh_f32_in = Slice(Float32).new(n) { rng.next_f32(-4.0_f32, 4.0_f32) }

    exp_f64_in = Slice(Float64).new(n) { rng.next_f64(-8.0, 8.0) }
    log_f64_in = Slice(Float64).new(n) { rng.next_f64(0.1, 100.0) }
    tanh_f64_in = Slice(Float64).new(n) { rng.next_f64(-4.0, 4.0) }

    # Interleaved complex buffers: n complex elements = 2 * n floats.
    c_a_f32 = Slice(Float32).new(n * 2) { rng.next_f32(-2.0_f32, 2.0_f32) }
    c_b_f32 = Slice(Float32).new(n * 2) { rng.next_f32(-2.0_f32, 2.0_f32) }
    c_dst_f32 = Slice(Float32).new(n * 2, 0.0_f32)

    c_a_f64 = Slice(Float64).new(n * 2) { rng.next_f64(-2.0, 2.0) }
    c_b_f64 = Slice(Float64).new(n * 2) { rng.next_f64(-2.0, 2.0) }
    c_dst_f64 = Slice(Float64).new(n * 2, 0.0)

    sink = 0.0_f64
    sink_ptr = pointerof(sink)
    probe_idx = n - 1
    c_probe_idx = n * 2 - 1

    benchmarks = [
      # FP16 arithmetic and conversions
      {"FP16.add", ->(b : SIMD::Backend) {
        SIMD::FP16.add(dst_fp16, a_fp16, b_fp16, backend: b)
        dst_fp16.to_unsafe[probe_idx].to_f64
      }},
      {"FP16.mul", ->(b : SIMD::Backend) {
        SIMD::FP16.mul(dst_fp16, a_fp16, b_fp16, backend: b)
        dst_fp16.to_unsafe[probe_idx].to_f64
      }},
      {"FP16.div", ->(b : SIMD::Backend) {
        SIMD::FP16.div(dst_fp16, a_fp16, b_fp16, backend: b)
        dst_fp16.to_unsafe[probe_idx].to_f64
      }},
      {"FP16.fma", ->(b : SIMD::Backend) {
        SIMD::FP16.fma(dst_fp16, a_fp16, b_fp16, c_fp16, backend: b)
        dst_fp16.to_unsafe[probe_idx].to_f64
      }},
      {"FP16.to_f32", ->(b : SIMD::Backend) {
        SIMD::FP16.to_f32(dst_f32, a_fp16, backend: b)
        dst_f32.to_unsafe[probe_idx].to_f64
      }},
      {"FP16.from_f32", ->(b : SIMD::Backend) {
        SIMD::FP16.from_f32(dst_fp16, a_f32, backend: b)
        dst_fp16.to_unsafe[probe_idx].to_f64
      }},
      {"FP16.dot_f32", ->(b : SIMD::Backend) {
        SIMD::FP16.dot_f32(a_fp16, b_fp16, backend: b).to_f64
      }},
      {"BF16.add", ->(b : SIMD::Backend) {
        SIMD::BF16.add(dst_fp16, a_fp16, b_fp16, backend: b)
        dst_fp16.to_unsafe[probe_idx].to_f64
      }},
      {"BF16.mul", ->(b : SIMD::Backend) {
        SIMD::BF16.mul(dst_fp16, a_fp16, b_fp16, backend: b)
        dst_fp16.to_unsafe[probe_idx].to_f64
      }},
      {"BF16.div", ->(b : SIMD::Backend) {
        SIMD::BF16.div(dst_fp16, a_fp16, b_fp16, backend: b)
        dst_fp16.to_unsafe[probe_idx].to_f64
      }},
      {"BF16.fma", ->(b : SIMD::Backend) {
        SIMD::BF16.fma(dst_fp16, a_fp16, b_fp16, c_fp16, backend: b)
        dst_fp16.to_unsafe[probe_idx].to_f64
      }},

      # Float vector distances
      {"dot_f32", ->(b : SIMD::Backend) {
        SIMD.dot_f32(a_f32, b_f32, backend: b).to_f64
      }},
      {"dot_f64", ->(b : SIMD::Backend) {
        SIMD.dot_f64(a_f64, b_f64, backend: b)
      }},
      {"l2_squared_f32", ->(b : SIMD::Backend) {
        SIMD.l2_squared_f32(a_f32, b_f32, backend: b).to_f64
      }},
      {"l2_squared_f64", ->(b : SIMD::Backend) {
        SIMD.l2_squared_f64(a_f64, b_f64, backend: b)
      }},
      {"cosine_similarity_f32", ->(b : SIMD::Backend) {
        SIMD.cosine_similarity_f32(a_f32, b_f32, backend: b)
      }},
      {"cosine_similarity_f64", ->(b : SIMD::Backend) {
        SIMD.cosine_similarity_f64(a_f64, b_f64, backend: b)
      }},

      # Transcendentals
      {"Mathematics.exp_f32", ->(b : SIMD::Backend) {
        SIMD::Mathematics.exp_f32(dst_f32, exp_f32_in, backend: b)
        dst_f32.to_unsafe[probe_idx].to_f64
      }},
      {"Mathematics.log_f32", ->(b : SIMD::Backend) {
        SIMD::Mathematics.log_f32(dst_f32, log_f32_in, backend: b)
        dst_f32.to_unsafe[probe_idx].to_f64
      }},
      {"Mathematics.tanh_f32", ->(b : SIMD::Backend) {
        SIMD::Mathematics.tanh_f32(dst_f32, tanh_f32_in, backend: b)
        dst_f32.to_unsafe[probe_idx].to_f64
      }},
      {"Mathematics.sigmoid_f32", ->(b : SIMD::Backend) {
        SIMD::Mathematics.sigmoid_f32(dst_f32, exp_f32_in, backend: b)
        dst_f32.to_unsafe[probe_idx].to_f64
      }},
      {"Mathematics.sin_f32", ->(b : SIMD::Backend) {
        SIMD::Mathematics.sin_f32(dst_f32, exp_f32_in, backend: b)
        dst_f32.to_unsafe[probe_idx].to_f64
      }},
      {"Mathematics.cos_f32", ->(b : SIMD::Backend) {
        SIMD::Mathematics.cos_f32(dst_f32, exp_f32_in, backend: b)
        dst_f32.to_unsafe[probe_idx].to_f64
      }},
      {"Mathematics.sincos_f32", ->(b : SIMD::Backend) {
        SIMD::Mathematics.sincos_f32(dst_f32, dst_f32_b, exp_f32_in, backend: b)
        dst_f32.to_unsafe[probe_idx].to_f64 + dst_f32_b.to_unsafe[probe_idx].to_f64
      }},
      {"Mathematics.exp_f64", ->(b : SIMD::Backend) {
        SIMD::Mathematics.exp_f64(dst_f64, exp_f64_in, backend: b)
        dst_f64.to_unsafe[probe_idx]
      }},
      {"Mathematics.log_f64", ->(b : SIMD::Backend) {
        SIMD::Mathematics.log_f64(dst_f64, log_f64_in, backend: b)
        dst_f64.to_unsafe[probe_idx]
      }},
      {"Mathematics.tanh_f64", ->(b : SIMD::Backend) {
        SIMD::Mathematics.tanh_f64(dst_f64, tanh_f64_in, backend: b)
        dst_f64.to_unsafe[probe_idx]
      }},
      {"Mathematics.sigmoid_f64", ->(b : SIMD::Backend) {
        SIMD::Mathematics.sigmoid_f64(dst_f64, exp_f64_in, backend: b)
        dst_f64.to_unsafe[probe_idx]
      }},
      {"Mathematics.sin_f64", ->(b : SIMD::Backend) {
        SIMD::Mathematics.sin_f64(dst_f64, exp_f64_in, backend: b)
        dst_f64.to_unsafe[probe_idx]
      }},
      {"Mathematics.cos_f64", ->(b : SIMD::Backend) {
        SIMD::Mathematics.cos_f64(dst_f64, exp_f64_in, backend: b)
        dst_f64.to_unsafe[probe_idx]
      }},
      {"Mathematics.sincos_f64", ->(b : SIMD::Backend) {
        SIMD::Mathematics.sincos_f64(dst_f64, dst_f64_b, exp_f64_in, backend: b)
        dst_f64.to_unsafe[probe_idx] + dst_f64_b.to_unsafe[probe_idx]
      }},
      {"Mathematics.softmax_f32", ->(b : SIMD::Backend) {
        SIMD::Mathematics.softmax_f32(dst_f32, exp_f32_in, backend: b)
        dst_f32.to_unsafe[probe_idx].to_f64
      }},
      {"Mathematics.softmax_f64", ->(b : SIMD::Backend) {
        SIMD::Mathematics.softmax_f64(dst_f64, exp_f64_in, backend: b)
        dst_f64.to_unsafe[probe_idx]
      }},
      {"Mathematics.gelu_f32", ->(b : SIMD::Backend) {
        SIMD::Mathematics.gelu_f32(dst_f32, tanh_f32_in, backend: b)
        dst_f32.to_unsafe[probe_idx].to_f64
      }},
      {"Mathematics.gelu_f64", ->(b : SIMD::Backend) {
        SIMD::Mathematics.gelu_f64(dst_f64, tanh_f64_in, backend: b)
        dst_f64.to_unsafe[probe_idx]
      }},
      {"Mathematics.rmsnorm_f32", ->(b : SIMD::Backend) {
        SIMD::Mathematics.rmsnorm_f32(dst_f32, a_f32, b_f32, backend: b)
        dst_f32.to_unsafe[probe_idx].to_f64
      }},
      {"Mathematics.rmsnorm_f64", ->(b : SIMD::Backend) {
        SIMD::Mathematics.rmsnorm_f64(dst_f64, a_f64, b_f64, backend: b)
        dst_f64.to_unsafe[probe_idx]
      }},
      {"Mathematics.layernorm_f32", ->(b : SIMD::Backend) {
        SIMD::Mathematics.layernorm_f32(dst_f32, a_f32, b_f32, dst_f32_b, backend: b)
        dst_f32.to_unsafe[probe_idx].to_f64
      }},
      {"Mathematics.layernorm_f64", ->(b : SIMD::Backend) {
        SIMD::Mathematics.layernorm_f64(dst_f64, a_f64, b_f64, dst_f64_b, backend: b)
        dst_f64.to_unsafe[probe_idx]
      }},

      # Complex
      {"Complex.mul_f32", ->(b : SIMD::Backend) {
        SIMD::Complex.mul_f32(c_dst_f32, c_a_f32, c_b_f32, backend: b)
        c_dst_f32.to_unsafe[c_probe_idx].to_f64
      }},
      {"Complex.mul_f64", ->(b : SIMD::Backend) {
        SIMD::Complex.mul_f64(c_dst_f64, c_a_f64, c_b_f64, backend: b)
        c_dst_f64.to_unsafe[c_probe_idx]
      }},
    ]

    results = [] of Result
    benchmarks.each do |(name, fn)|
      next unless matches_filter?(name, config.filter)
      throughputs = Hash(SIMD::Backend, Float64).new
      backends.each do |backend|
        throughputs[backend] = measure_m_elem_per_sec(n, iters, sink_ptr) do
          fn.call(backend)
        end
      end
      results << Result.new(name, throughputs)
    end

    if results.empty?
      puts "No benchmarks matched filter #{config.filter.inspect}."
      return
    end

    print_table(results, backends)
    puts
    puts "Checksum sink: #{sprintf("%.6e", sink)}"
  end

  def self.print_table(results : Array(Result), backends : Array(SIMD::Backend)) : Nil
    headers = ["Benchmark"]
    backends.each do |b|
      headers << "#{backend_label(b)} (M elem/s)"
    end
    headers << "Auto vs Scalar"

    puts "| #{headers.join(" | ")} |"
    aligns = [":---"] + Array.new(headers.size - 1, "---:")
    puts "| #{aligns.join(" | ")} |"

    results.each do |res|
      cols = [res.name]
      backends.each do |b|
        cols << sprintf("%.2f", res.throughputs[b])
      end
      scalar_val = res.throughputs[SIMD::Backend::Scalar]? || 0.0
      auto_val = res.throughputs[SIMD::Backend::Auto]? || 0.0
      ratio = scalar_val > 0.0 ? sprintf("%.2fx", auto_val / scalar_val) : "n/a"
      cols << ratio
      puts "| #{cols.join(" | ")} |"
    end
  end
end

config = Benchmark::Numeric.parse_args(ARGV)
Benchmark::Numeric.run(config)
