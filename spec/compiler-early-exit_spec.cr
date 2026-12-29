require "./spec-helper"
require "./support/guard-page"
require "../src/SIMD/compiler"

# Integer graphs without a store stop at the element that decides
# first_match, any_match and all_match. A graph with a store writes its whole
# output first.
module Test::EarlyExit
  {% begin %}
    {% types = %w(UInt8 Int8 UInt16 Int16 UInt32 Int32 UInt64 Int64) %}
    {% for type in types %}
      {% for terminal in %w(first_match any_match all_match) %}
        SIMD::Kernel::Compiler.compile_family :{{terminal.id}}_{{type.downcase.id}},
          params: {input: Slice({{type.id}}), value: {{type.id}}} do
          {{terminal.id}}(load(:input) == :value)
        end
      {% end %}
    {% end %}
  {% end %}

  # Two sources, and a load widened from a narrower slice.
  SIMD::Kernel::Compiler.compile_family :first_difference,
    params: {input: Bytes, src_other: Bytes} do
    first_match(load(:input) != load(:src_other))
  end
  SIMD::Kernel::Compiler.compile_family :first_wide,
    params: {input: Bytes, value: Int32}, element_type: Int32 do
    first_match(load(:input) == :value)
  end

  # Two sources and a range, each with an error of its own.
  {% for terminal in %w(first_match any_match all_match) %}
    SIMD::Kernel::Compiler.compile_family :{{terminal.id}}_between,
      params: {input: Bytes, lo: UInt8, hi: UInt8, src_other: Bytes} do
      {{terminal.id}}(between(load(:input), :lo, :hi) & (load(:src_other) == :lo))
    end
  {% end %}

  {% if flag?(:x86_64) || flag?(:aarch64) %}
    {% for terminal in %w(first_match any_match all_match) %}
      SIMD::Kernel::Compiler.compile_family :{{terminal.id}}_lane,
        params: {input: Bytes, value: UInt8} do
        {{terminal.id}}(load_lane(:input, 1, 3) == :value)
      end
    {% end %}
  {% end %}

  SIMD::Kernel::Compiler.compile_family :store_first,
    params: {input: Bytes, value: UInt8, dst: Bytes} do
    x = load(:input)
    store(:dst, x ^ :value)
    first_match(x == :value)
  end
  SIMD::Kernel::Compiler.compile_family :store_any,
    params: {input: Bytes, value: UInt8, dst: Bytes} do
    x = load(:input)
    store(:dst, x ^ :value)
    any_match(x == :value)
  end

  def self.backends : Array(SIMD::Backend)
    all = [SIMD::Backend::Auto, SIMD::Backend::Scalar]
    {% if flag?(:x86_64) %}
      all += [SIMD::Backend::SSE2, SIMD::Backend::SSE41, SIMD::Backend::AVX2, SIMD::Backend::AVX512]
    {% elsif flag?(:aarch64) %}
      all << SIMD::Backend::NEON
    {% end %}
    all.select { |backend| backend.auto? || backend.scalar? || SIMD::CPU.supported?(backend) }
  end

  # The most that a kernel reads at once, four of the longest vectors.
  BLOCK = 4 * 64

  # Every length up to three of the longest vectors, then lengths around whole
  # groups of four vectors, in bytes.
  LENGTHS = (0..193).to_a + [255, 256, 257, 320, 383, 384, 385, 511, 512, 513, 575, 576, 577, 640, 767, 768, 769, 1100]
end

describe "integer graphs that stop at the first match" do
  # Each slice claims thousands of elements more than are mapped. Reading on
  # after the vectors that decide the answer would fault.
  {% for type in %w(UInt8 Int8 UInt16 Int16 UInt32 Int32 UInt64 Int64) %}
    {% suffix = type.downcase.id %}
    it "reads at most four vectors at once and nothing after the match in {{type.id}} graphs" do
      Test::Support.with_guarded_end do |edge|
        size = sizeof({{type.id}})
        mapped = 4 * Test::EarlyExit::BLOCK // size
        input = Slice({{type.id}}).new((edge - mapped * size).as({{type.id}}*), mapped + 4096)
        Test::EarlyExit.backends.each do |backend|
          mapped.times { |i| input.to_unsafe[i] = {{type.id}}.new(3) }
          (3 * Test::EarlyExit::BLOCK // size).times do |position|
            input.to_unsafe[position] = {{type.id}}.new(5)
            Test::EarlyExit.first_match_{{suffix}}(input, {{type.id}}.new(5), backend: backend).should eq(position)
            Test::EarlyExit.any_match_{{suffix}}(input, {{type.id}}.new(5), backend: backend).should be_true
            Test::EarlyExit.all_match_{{suffix}}(input, {{type.id}}.new(3), backend: backend).should be_false
            input.to_unsafe[position] = {{type.id}}.new(3)
          end
        end
      end
    end

    it "gives a plain loop's answer at every length and position in {{type.id}} graphs, within bounds" do
      size = sizeof({{type.id}})
      Test::Support.with_guarded_end do |edge|
        Test::Support.with_guarded_start do |start|
          Test::EarlyExit.backends.each do |backend|
            Test::EarlyExit::LENGTHS.map { |bytes| (bytes + size - 1) // size }.uniq!.each do |n|
              [(edge - n * size), start].each do |base|
                input = Slice({{type.id}}).new(base.as({{type.id}}*), n)
                input.fill({{type.id}}.new(3))
                Test::EarlyExit.first_match_{{suffix}}(input, {{type.id}}.new(5), backend: backend).should be_nil
                Test::EarlyExit.any_match_{{suffix}}(input, {{type.id}}.new(5), backend: backend).should be_false
                Test::EarlyExit.all_match_{{suffix}}(input, {{type.id}}.new(3), backend: backend).should be_true
                n.times do |position|
                  input[position] = {{type.id}}.new(5)
                  Test::EarlyExit.first_match_{{suffix}}(input, {{type.id}}.new(5), backend: backend).should eq(position)
                  Test::EarlyExit.any_match_{{suffix}}(input, {{type.id}}.new(5), backend: backend).should be_true
                  Test::EarlyExit.all_match_{{suffix}}(input, {{type.id}}.new(3), backend: backend).should be_false
                  input[position] = {{type.id}}.new(3)
                end
                # Every element after the first match matches too.
                (n - 1).downto(0) do |position|
                  input[position] = {{type.id}}.new(5)
                  Test::EarlyExit.first_match_{{suffix}}(input, {{type.id}}.new(5), backend: backend).should eq(position)
                end
              end
            end
          end
        end
      end
    end
  {% end %}

  it "stops with two sources, a widened source and an interleaved source" do
    Test::Support.with_guarded_end do |edge|
      Test::Support.with_guarded_end do |other_edge|
        mapped = 12 * Test::EarlyExit::BLOCK
        a = Slice(UInt8).new(edge - mapped, mapped + 4098)
        b = Slice(UInt8).new(other_edge - mapped, mapped + 4098)
        Test::EarlyExit.backends.each do |backend|
          mapped.times { |i| a.to_unsafe[i] = b.to_unsafe[i] = 3_u8 }
          (2 * Test::EarlyExit::BLOCK + 9).times do |position|
            a.to_unsafe[position] = 5_u8
            Test::EarlyExit.first_difference(a, b, backend: backend).should eq(position)
            Test::EarlyExit.first_wide(a, 5, backend: backend).should eq(position)
            a.to_unsafe[position] = 3_u8
            a.to_unsafe[3 * position + 1] = 5_u8
            Test::EarlyExit.first_match_lane(a, 5_u8, backend: backend).should eq(position)
            Test::EarlyExit.any_match_lane(a, 5_u8, backend: backend).should be_true
            Test::EarlyExit.all_match_lane(a, 3_u8, backend: backend).should be_false
            a.to_unsafe[3 * position + 1] = 3_u8
          end
        end
      end
    end
  end

  it "gives a plain loop's answer for those sources at every length" do
    Test::EarlyExit.backends.each do |backend|
      Test::EarlyExit::LENGTHS.each do |n|
        input = Bytes.new(n, 3_u8)
        other = Bytes.new(n, 3_u8)
        lanes = Bytes.new(3 * n, 3_u8)
        ([nil] + (0...n).to_a).each do |position|
          if position
            input[position] = 5_u8
            lanes[3 * position + 1] = 5_u8
          end
          Test::EarlyExit.first_difference(input, other, backend: backend).should eq(position)
          Test::EarlyExit.first_wide(input, 5, backend: backend).should eq(position)
          Test::EarlyExit.first_match_lane(lanes, 5_u8, backend: backend).should eq(position)
          Test::EarlyExit.any_match_lane(lanes, 5_u8, backend: backend).should eq(!position.nil?)
          Test::EarlyExit.all_match_lane(lanes, 3_u8, backend: backend).should eq(position.nil?)
          if position
            input[position] = 3_u8
            lanes[3 * position + 1] = 3_u8
          end
        end
      end
    end
  end

  # On x86-64 `Auto` calls the kernels without the full dispatcher, which has these checks.
  it "rejects sources of other lengths and inverted ranges at every length" do
    Test::EarlyExit.backends.each do |backend|
      (0..140).each do |n|
        input = Bytes.new(n, 3_u8)
        {% for terminal in %w(first_match any_match all_match) %}
          expected = {{terminal == "first_match" ? "n > 0 ? 0 : nil".id : (terminal == "any_match" ? "n > 0".id : "true".id)}}
          Test::EarlyExit.{{terminal.id}}_between(input, 3_u8, 3_u8, input, backend: backend).should eq(expected)
          [n - 1, n + 1].each do |other|
            next if other < 0
            expect_raises(ArgumentError, /source length/) do
              Test::EarlyExit.{{terminal.id}}_between(input, 3_u8, 3_u8, Bytes.new(other, 3_u8), backend: backend)
            end
          end
          expect_raises(ArgumentError, /invalid inclusive range/) do
            Test::EarlyExit.{{terminal.id}}_between(input, 4_u8, 3_u8, input, backend: backend)
          end
        {% end %}
      end
    end
  end

  {% if flag?(:x86_64) %}
    it "runs the SSE2 kernel from 8 bytes on, and from one vector on for 4-byte elements" do
      # With AVX-512, `Auto` takes its masked kernel from 6 elements on.
      next if !SIMD::CPU.features.sse2? || SIMD::CPU.supported?(SIMD::Backend::AVX512)
      (1..15).each do |n|
        {% for type, size in {UInt8: 1, Int8: 1, UInt16: 2, Int16: 2, UInt32: 4} %}
          input = Slice({{type.id}}).new(n) { {{type.id}}.new(3) }
          expected = n >= 16 // {{size}} // {{size <= 2 ? 2 : 1}} ? (n >= 32 // {{size}} && SIMD::CPU.features.avx2? ? "avx2" : "sse2") : "scalar"
          {% for terminal in %w(first_match any_match all_match) %}
            events = SIMD::CPU.capture_dispatch { Test::EarlyExit.{{terminal.id}}_{{type.stringify.downcase.id}}(input, {{type.id}}.new(5)) }
            events.map(&.ran).should eq([expected])
          {% end %}
        {% end %}
      end
    end
  {% end %}

  it "still writes the whole output of a graph with a store" do
    Test::EarlyExit.backends.each do |backend|
      [1, 15, 16, 33, 64, 100, 257].each do |n|
        n.times do |position|
          input = Bytes.new(n) { |i| i >= position ? 5_u8 : 3_u8 }
          expected = input.map { |x| x ^ 5_u8 }
          output = Bytes.new(n, 0xAA_u8)
          Test::EarlyExit.store_first(input, 5_u8, output, backend: backend).should eq(position)
          output.should eq(expected)
          output.fill(0xAA_u8)
          Test::EarlyExit.store_any(input, 5_u8, output, backend: backend).should be_true
          output.should eq(expected)
        end
      end
    end
  end
end
