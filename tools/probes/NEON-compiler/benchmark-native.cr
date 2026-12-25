# Native ARM64 benchmark requiring an eligible NEON backend. CI's native-arm64
# job uploads neon-compiler-benchmark.csv for seven days.
require "./graphs"

{% if flag?(:aarch64) %}
  raise "Native NEON benchmark requires an eligible NEON backend" unless SIMD::CPU.supported?(SIMD::Backend::NEON)
  puts "family,elements,backend,round,ns,result_index"
  [4096, 524288].each do |n|
    input = Bytes.new(n) { |i| ((i * 107 + 71) & 255).to_u8 }
    yes = Bytes.new(n) { |i| ((i * 43 + 13) & 255).to_u8 }
    no = Bytes.new(n) { |i| ((i * 19 + 201) & 255).to_u8 }
    expected = Bytes.new(n) { |i| input[i].in?(25_u8..180_u8) ? yes[i] : no[i] }
    first = input.index { |v| v.in?(25_u8..180_u8) }
    dst = Bytes.new(n)
    invoke = ->(backend : Symbol) do
      case backend
      when :scalar then SIMD::ARM::Family::Generated.neon_byte_union(dst, input, 25_u8, 180_u8, yes, no, backend: SIMD::Backend::Scalar)
      when :neon   then SIMD::ARM::Family::Generated.neon_byte_union(dst, input, 25_u8, 180_u8, yes, no, backend: SIMD::Backend::NEON)
      when :auto   then SIMD::ARM::Family::Generated.neon_byte_union(dst, input, 25_u8, 180_u8, yes, no, backend: SIMD::Backend::Auto)
      when :direct then SIMD::ARM::Family::Generated.neon_byte_union_neon(dst, input, 25_u8, 180_u8, yes, no)
      else              raise "invalid benchmark variant"
      end
    end
    variants = [:scalar, :neon, :auto, :direct]
    variants.each do |backend|
      3.times do
        index = invoke.call(backend)
        raise "NEON benchmark oracle mismatch" unless index == first && dst == expected
      end
    end
    7.times do |round|
      variants.rotate(round % variants.size).each do |backend|
        start = Time.instant
        index = invoke.call(backend)
        elapsed = (Time.instant - start).total_nanoseconds.to_i64
        raise "NEON benchmark result mismatch" unless index == first && dst == expected
        puts "byte_union,#{n},#{backend},#{round},#{elapsed},#{index || -1}"
      end
    end
  end
{% end %}
