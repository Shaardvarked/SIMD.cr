require "../src/SIMD/compiler"

# Compares Auto with direct kernel calls for selected compile_family
# graphs on x86-64. Each result is checked against the scalar projection
# before timing.
#
#   crystal run --release tools/benchmark-automatic-routing.cr
#   node tools/remote-check.mjs bench:tools/benchmark-automatic-routing.cr
#
# Current x86-64 Auto routes for the tables below
#
# 1. Both dot_widen graphs use one element type (UInt8 or Int8). Auto
#    selects AVX512-VNNI where available from 21 elements, before CPU.resolve.
# 2. Five tables count or search one lane of an interleaved source and
#    five store results. On AVX2 hosts, including those with AVX-512, Auto
#    uses AVX2 from 32 elements for 8- and 16-bit graphs and the UInt32 search.
#    With AVX-512 and POPCNT, the UInt64 count takes the early AVX-512
#    route from two elements. All other sparse cases use the scalar
#    projection, including the UInt32 and UInt64 stores at every length.
#
# Direct AVX-512 count_match kernels require POPCNT. The other AVX-512
# columns remain eligible with POPCNT masked.
#
# Numbers are ns per call, median of 5 samples. Compare columns within one
# run: they share a build, so code placement is the same for all of them.

module Benchmark::Routing
  SIMD::Kernel::Compiler.compile_family :rt_dot_u8,
    params: {input: Bytes, src_b: Bytes},
    element_type: UInt8,
    private_kernels: false do
    dot_widen(load(:input), load(:src_b))
  end

  SIMD::Kernel::Compiler.compile_family :rt_dot_i8,
    params: {input: Slice(Int8), src_b: Slice(Int8)},
    element_type: Int8,
    private_kernels: false do
    dot_widen(load(:input), load(:src_b))
  end

  # One byte of four.
  SIMD::Kernel::Compiler.compile_family :rt_lane4_count,
    params: {input: Bytes, k: UInt8},
    element_type: UInt8,
    masked_tail: true,
    private_kernels: false do
    count_match(cmp_eq(load_lane(:input, 0, 4), :k))
  end

  # One UInt32 of two.
  SIMD::Kernel::Compiler.compile_family :rt_lane2_u32_find,
    params: {input: Slice(UInt32), k: UInt32},
    element_type: UInt32,
    masked_tail: true,
    private_kernels: false do
    first_match(cmp_eq(load_lane(:input, 1, 2), :k))
  end

  # One byte of four added to a plain source.
  SIMD::Kernel::Compiler.compile_family :rt_lane4_plus_count,
    params: {input: Bytes, src_b: Bytes, k: UInt8},
    element_type: UInt8,
    masked_tail: true,
    private_kernels: false do
    count_match(cmp_eq(add_wrap(load_lane(:input, 2, 4), load(:src_b)), :k))
  end

  # One byte of four added to a plain source, then one UInt32 of two plus one.
  SIMD::Kernel::Compiler.compile_family :rt_lane4_store,
    params: {dst: Bytes, input: Bytes, src_b: Bytes},
    element_type: UInt8,
    private_kernels: false do
    store(:dst, add_wrap(load_lane(:input, 0, 4), load(:src_b)))
  end

  SIMD::Kernel::Compiler.compile_family :rt_lane2_u32_store,
    params: {dst: Slice(UInt32), input: Slice(UInt32)},
    element_type: UInt32,
    private_kernels: false do
    store(:dst, add_wrap(load_lane(:input, 1, 2), 1_u32))
  end

  # Count one UInt16 of four or one UInt64 of two.
  SIMD::Kernel::Compiler.compile_family :rt_lane4_u16_count,
    params: {input: Slice(UInt16), k: UInt16},
    element_type: UInt16,
    masked_tail: true,
    private_kernels: false do
    count_match(cmp_eq(load_lane(:input, 1, 4), :k))
  end

  SIMD::Kernel::Compiler.compile_family :rt_lane2_u64_count,
    params: {input: Slice(UInt64), k: UInt64},
    element_type: UInt64,
    masked_tail: true,
    private_kernels: false do
    count_match(cmp_eq(load_lane(:input, 0, 2), :k))
  end

  # Store one lane of two plus one, then mix plain and interleaved UInt16.
  SIMD::Kernel::Compiler.compile_family :rt_lane2_u16_store,
    params: {dst: Slice(UInt16), input: Slice(UInt16)},
    element_type: UInt16,
    private_kernels: false do
    store(:dst, add_wrap(load_lane(:input, 1, 2), 1_u16))
  end

  SIMD::Kernel::Compiler.compile_family :rt_lane2_u64_store,
    params: {dst: Slice(UInt64), input: Slice(UInt64)},
    element_type: UInt64,
    private_kernels: false do
    store(:dst, add_wrap(load_lane(:input, 1, 2), 1_u64))
  end

  SIMD::Kernel::Compiler.compile_family :rt_lane_mix_u16,
    params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)},
    element_type: UInt16,
    private_kernels: false do
    store(:dst, add_wrap(load(:input), load_lane(:src_b, 3, 4)))
  end
end

module Benchmark::Routing::Run
  SAMPLES = 5

  # Runs the block enough times to fill about a millisecond, five times, and
  # returns the median ns per call. The results are summed so no call is dead.
  def self.median_ns(&block : -> Int64) : Float64
    sink = 0_i64
    iterations = 1
    loop do
      start = Time.instant
      iterations.times { sink &+= block.call }
      break if (Time.instant - start).total_milliseconds >= 1.0 || iterations >= 1 << 24
      iterations *= 2
    end
    observations = Array(Float64).new(SAMPLES) do
      start = Time.instant
      iterations.times { sink &+= block.call }
      (Time.instant - start).total_nanoseconds / iterations
    end
    puts "sink=#{sink}" if ENV["SIMD_BENCH_SINK"]? == "1"
    observations.sort![SAMPLES // 2]
  end

  def self.row(n : Int32, cells : Array(Float64?)) : Nil
    puts "| #{n} | " + cells.map { |c| c ? "%.1f" % c : "-" }.join(" | ") + " |"
  end

  # Builds one table: a column for Auto, the scalar projection and each
  # kernel the family has (`names` lists the suffixes).
  macro table(family, names, lengths, count_match = false, &block)
    {% suffixes = names.select { |s| s == "scalar" || Benchmark::Routing.class.has_method?("#{family.id}_#{s.id}") } %}
    puts ""
    puts "### {{family.id}}"
    puts ""
    puts "| n | Auto | {{suffixes.map(&.id).join(" | ").id}} |"
    puts "| ---: | ---: | {{suffixes.map { "---:" }.join(" | ").id}} |"
    {{lengths}}.each do |bench_n|
      {{block.args[0]}} = bench_n
      args = begin
        {{block.body}}
      end
      want = Benchmark::Routing.{{family.id}}_scalar(*args)
      auto = Benchmark::Routing.{{family.id}}(*args)
      raise "{{family.id}} Auto n=#{bench_n}: #{auto} != #{want}" unless auto == want
      cells = [median_ns { Benchmark::Routing::Run.sink(Benchmark::Routing.{{family.id}}(*args)) }] of Float64?
      {% for s in suffixes %}
        if Benchmark::Routing::Run.runs?({{s}}, count_match: {{count_match}})
          got = Benchmark::Routing.{{family.id}}_{{s.id}}(*args)
          raise "{{family.id}}_{{s.id}} n=#{bench_n}: #{got} != #{want}" unless got == want
          cells << median_ns { Benchmark::Routing::Run.sink(Benchmark::Routing.{{family.id}}_{{s.id}}(*args)) }
        else
          cells << nil
        end
      {% end %}
      row(bench_n, cells)
    end
  end

  # The same for graphs that store: `dst_type` is the destination's type,
  # created n elements long, and the block returns the other arguments.
  macro store_table(family, dst_type, names, lengths, &block)
    {% suffixes = names.select { |s| s == "scalar" || Benchmark::Routing.class.has_method?("#{family.id}_#{s.id}") } %}
    puts ""
    puts "### {{family.id}}"
    puts ""
    puts "| n | Auto | {{suffixes.map(&.id).join(" | ").id}} |"
    puts "| ---: | ---: | {{suffixes.map { "---:" }.join(" | ").id}} |"
    {{lengths}}.each do |bench_n|
      {{block.args[0]}} = bench_n
      args = begin
        {{block.body}}
      end
      want = {{dst_type}}.new(bench_n)
      Benchmark::Routing.{{family.id}}_scalar(want, *args)
      got = {{dst_type}}.new(bench_n)
      Benchmark::Routing.{{family.id}}(got, *args)
      raise "{{family.id}} Auto n=#{bench_n}" unless got == want
      cells = [median_ns { Benchmark::Routing.{{family.id}}(got, *args); got[0].to_i64! }] of Float64?
      {% for s in suffixes %}
        if Benchmark::Routing::Run.runs?({{s}})
          got = {{dst_type}}.new(bench_n)
          Benchmark::Routing.{{family.id}}_{{s.id}}(got, *args)
          raise "{{family.id}}_{{s.id}} n=#{bench_n}" unless got == want
          cells << median_ns { Benchmark::Routing.{{family.id}}_{{s.id}}(got, *args); got[0].to_i64! }
        else
          cells << nil
        end
      {% end %}
      row(bench_n, cells)
    end
  end

  # A search returns an index or nil.
  def self.sink(value : Int) : Int64
    value.to_i64!
  end

  def self.sink(value : Nil) : Int64
    -1_i64
  end

  def self.runs?(suffix : String, *, count_match : Bool = false) : Bool
    case suffix
    when "sse2"        then SIMD::CPU.features.sse2?
    when "sse41"       then SIMD::CPU.sse41?
    when "avx2"        then SIMD::CPU.features.avx2?
    when "avx2_vnni"   then SIMD::CPU.avx_vnni?
    when "avx512"      then SIMD::CPU.avx512? && (!count_match || SIMD::CPU.popcnt?)
    when "avx512_vnni" then SIMD::CPU.avx512_vnni?
    when "avx512_ext"  then SIMD::CPU.avx512_popcnt? && SIMD::CPU.avx512_vbmi?
    else                    true
    end
  end

  def self.bytes(n : Int32, seed : Int32) : Bytes
    Bytes.new(n) { |i| ((i &* 37 &+ seed &* 11) & 0xFF).to_u8 }
  end

  def self.run : Nil
    {% if flag?(:x86_64) %}
      measure
    {% else %}
      puts "bench_auto_routing: x86-64 only (this is not)"
    {% end %}
  end

  def self.measure : Nil
    puts "CPU: #{SIMD::CPU.features}"
    puts "ns per call, median of #{SAMPLES} samples; - means the CPU cannot run that kernel"

    dot_lengths = (16..40).to_a + [48, 56, 63, 64, 96, 128, 256]
    table(:rt_dot_u8, ["scalar", "sse2", "sse41", "avx2", "avx2_vnni", "avx512", "avx512_ext", "avx512_vnni"], dot_lengths) do |n|
      {bytes(n, 1), bytes(n, 2)}
    end
    table(:rt_dot_i8, ["scalar", "sse2", "sse41", "avx2", "avx2_vnni", "avx512", "avx512_ext", "avx512_vnni"], dot_lengths) do |n|
      {Slice(Int8).new(n) { |i| (i &* 37 &+ 5).to_i8! }, Slice(Int8).new(n) { |i| (i &* 91 &+ 3).to_i8! }}
    end

    lane_lengths = [4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 1024, 4096]
    table(:rt_lane4_count, ["scalar", "sse2", "sse41", "avx2", "avx512", "avx512_ext"], lane_lengths, count_match: true) do |n|
      {bytes(4 * n, 3), 0x2A_u8}
    end
    table(:rt_lane2_u32_find, ["scalar", "sse2", "sse41", "avx2", "avx512", "avx512_ext"], lane_lengths) do |n|
      # The match is the last element, so every kernel scans the whole input.
      input = Slice(UInt32).new(2 * n) { |i| (i.to_u32 &* 2654435761_u32) | 1_u32 }
      input[2 * n - 1] = 0_u32 if n > 0
      {input, 0_u32}
    end
    table(:rt_lane4_plus_count, ["scalar", "sse2", "sse41", "avx2", "avx512", "avx512_ext"], lane_lengths, count_match: true) do |n|
      {bytes(4 * n, 4), bytes(n, 5), 0x2A_u8}
    end
    table(:rt_lane4_u16_count, ["scalar", "sse2", "sse41", "avx2", "avx512", "avx512_ext"], lane_lengths, count_match: true) do |n|
      {Slice(UInt16).new(4 * n) { |i| (i &* 7).to_u16! }, 42_u16}
    end
    table(:rt_lane2_u64_count, ["scalar", "sse2", "sse41", "avx2", "avx512", "avx512_ext"], lane_lengths, count_match: true) do |n|
      {Slice(UInt64).new(2 * n) { |i| (i % 5).to_u64 }, 3_u64}
    end
    store_table(:rt_lane2_u16_store, Slice(UInt16), ["scalar", "sse2", "sse41", "avx2", "avx512"], lane_lengths) do |n|
      {Slice(UInt16).new(2 * n) { |i| (i &* 31).to_u16! }}
    end
    store_table(:rt_lane2_u64_store, Slice(UInt64), ["scalar", "sse2", "sse41", "avx2", "avx512"], lane_lengths) do |n|
      {Slice(UInt64).new(2 * n) { |i| i.to_u64 &* 0x9E3779B97F4A7C15_u64 }}
    end
    store_table(:rt_lane4_store, Bytes, ["scalar", "sse2", "sse41", "avx2", "avx512"], lane_lengths) do |n|
      {bytes(4 * n, 6), bytes(n, 7)}
    end
    store_table(:rt_lane2_u32_store, Slice(UInt32), ["scalar", "sse2", "sse41", "avx2", "avx512"], lane_lengths) do |n|
      {Slice(UInt32).new(2 * n) { |i| i.to_u32 &* 2654435761_u32 }}
    end
    store_table(:rt_lane_mix_u16, Slice(UInt16), ["scalar", "sse2", "sse41", "avx2", "avx512"], lane_lengths) do |n|
      {Slice(UInt16).new(n) { |i| i.to_u16! }, Slice(UInt16).new(4 * n) { |i| (i &* 7).to_u16! }}
    end
  end
end

Benchmark::Routing::Run.run
