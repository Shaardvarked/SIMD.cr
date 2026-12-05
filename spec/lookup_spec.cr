require "./spec_helper"

describe "fixed-table byte lookup" do
  it "covers every byte index, both AVX2 halves, offsets, tails and exact aliases" do
    [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 4096].each do |n|
      (0..31).each do |offset|
        table = Bytes.new(16) { |i| ((i * 13 + offset + 1) & 255).to_u8 }
        backing = Bytes.new(n + offset + 32, 0xa7_u8)
        input = backing[offset, n]
        n.times { |i| input[i] = ((i + offset) & 255).to_u8 }
        before = backing.dup
        expected = Bytes.new(n) { |i| input[i] < 16 ? table[input[i]] : 0_u8 }
        ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
          output = Bytes.new(n + 64, 0x91_u8)
          SIMD.lookup16_zero(output[31, n], table, input, backend: backend)
          output[31, n].should eq(expected)
          output[0, 31].all?(&.==(0x91_u8)).should be_true
          output[31 + n, 33].all?(&.==(0x91_u8)).should be_true
          inplace = input.dup
          SIMD.lookup16_zero(inplace, table, inplace, backend: backend)
          inplace.should eq(expected)
        end
        {% if flag?(:x86_64) %}
          if SIMD::CPU.ssse3?
            output = Bytes.new(n)
            SIMD::X86::SSSE3.lookup16_zero(output, table, input)
            output.should eq(expected)
          end
        {% end %}
        backing.should eq(before)
      end
    end
  end

  it "permits overlapping read-only table and indices" do
    table = Bytes.new(16) { |i| i.to_u8 }
    dst = Bytes.new(16)
    SIMD.lookup16_zero(dst, table, table)
    dst.should eq(table)
  end

  it "rejects table sizes, output lengths and every forbidden alias before writes" do
    mem = Bytes.new(80, 0x97_u8)
    before = mem.dup
    table = Bytes.new(16, 1_u8)
    expect_raises(ArgumentError, /exactly 16/) { SIMD.lookup16_zero(mem[0, 16], table[0, 15], mem[32, 16]) }
    expect_raises(ArgumentError, /length mismatch/) { SIMD.lookup16_zero(mem[0, 15], table, mem[32, 16]) }
    expect_raises(ArgumentError, /overlaps table/) { SIMD.lookup16_zero(mem[0, 16], mem[0, 16], mem[32, 16]) }
    expect_raises(ArgumentError, /overlaps table/) { SIMD.lookup16_zero(mem[0, 32], mem[31, 16], mem[48, 32]) }
    expect_raises(ArgumentError, /overlaps table/) { SIMD.lookup16_zero(mem[15, 32], mem[0, 16], mem[48, 32]) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD.lookup16_zero(mem[0, 16], table, mem[1, 16]) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD.lookup16_zero(mem[1, 16], table, mem[0, 16]) }
    mem.should eq(before)
  end
end
