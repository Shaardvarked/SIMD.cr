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

  # The longest vector. A kernel may read the whole block the match is in.
  BLOCK = 64
end

describe "integer graphs that stop at the first match" do
  # Each slice claims thousands of elements more than are mapped. Reading on
  # after the block that decides the answer would fault.
  {% for type in %w(UInt8 Int8 UInt16 Int16 UInt32 Int32 UInt64 Int64) %}
    {% suffix = type.downcase.id %}
    it "reads nothing after the block with the match in {{type.id}} graphs" do
      Test::Support.with_guarded_end do |edge|
        size = sizeof({{type.id}})
        mapped = 4 * Test::EarlyExit::BLOCK // size
        input = Slice({{type.id}}).new((edge - mapped * size).as({{type.id}}*), mapped + 4096)
        Test::EarlyExit.backends.each do |backend|
          (3 * Test::EarlyExit::BLOCK // size).times do |position|
            mapped.times { |i| input.to_unsafe[i] = {{type.id}}.new(3) }
            input.to_unsafe[position] = {{type.id}}.new(5)
            Test::EarlyExit.first_match_{{suffix}}(input, {{type.id}}.new(5), backend: backend).should eq(position)
            Test::EarlyExit.any_match_{{suffix}}(input, {{type.id}}.new(5), backend: backend).should be_true
            Test::EarlyExit.all_match_{{suffix}}(input, {{type.id}}.new(3), backend: backend).should be_false
          end
        end
      end
    end

    it "gives a plain loop's answer at every length and position in {{type.id}} graphs, within bounds" do
      size = sizeof({{type.id}})
      Test::Support.with_guarded_end do |edge|
        Test::Support.with_guarded_start do |start|
          Test::EarlyExit.backends.each do |backend|
            (0..(3 * Test::EarlyExit::BLOCK // size + 1)).each do |n|
              [(edge - n * size), start].each do |base|
                input = Slice({{type.id}}).new(base.as({{type.id}}*), n)
                input.fill({{type.id}}.new(3))
                Test::EarlyExit.first_match_{{suffix}}(input, {{type.id}}.new(5), backend: backend).should be_nil
                Test::EarlyExit.any_match_{{suffix}}(input, {{type.id}}.new(5), backend: backend).should be_false
                Test::EarlyExit.all_match_{{suffix}}(input, {{type.id}}.new(3), backend: backend).should be_true
                n.times do |position|
                  # Every element from here on matches, so a later one must not win.
                  (position...n).each { |i| input[i] = {{type.id}}.new(5) }
                  Test::EarlyExit.first_match_{{suffix}}(input, {{type.id}}.new(5), backend: backend).should eq(position)
                  input.fill({{type.id}}.new(3))
                  input[position] = {{type.id}}.new(5)
                  Test::EarlyExit.first_match_{{suffix}}(input, {{type.id}}.new(5), backend: backend).should eq(position)
                  Test::EarlyExit.any_match_{{suffix}}(input, {{type.id}}.new(5), backend: backend).should be_true
                  Test::EarlyExit.all_match_{{suffix}}(input, {{type.id}}.new(3), backend: backend).should be_false
                  input[position] = {{type.id}}.new(3)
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
        mapped = 6 * Test::EarlyExit::BLOCK
        a = Slice(UInt8).new(edge - mapped, mapped + 4098)
        b = Slice(UInt8).new(other_edge - mapped, mapped + 4098)
        Test::EarlyExit.backends.each do |backend|
          (Test::EarlyExit::BLOCK + 9).times do |position|
            mapped.times { |i| a.to_unsafe[i] = b.to_unsafe[i] = 3_u8 }
            a.to_unsafe[position] = 5_u8
            Test::EarlyExit.first_difference(a, b, backend: backend).should eq(position)
            Test::EarlyExit.first_wide(a, 5, backend: backend).should eq(position)
            a.to_unsafe[position] = 3_u8
            a.to_unsafe[3 * position + 1] = 5_u8
            Test::EarlyExit.first_match_lane(a, 5_u8, backend: backend).should eq(position)
            Test::EarlyExit.any_match_lane(a, 5_u8, backend: backend).should be_true
            Test::EarlyExit.all_match_lane(a, 3_u8, backend: backend).should be_false
          end
        end
      end
    end
  end

  it "gives a plain loop's answer for those sources at every length" do
    Test::EarlyExit.backends.each do |backend|
      (0..150).each do |n|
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
