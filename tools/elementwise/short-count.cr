# Test-only instrumentation. Results and dispatch events alone cannot tell
# whether the AVX2 count used its optional POPCNT helper.
require "../../src/SIMD"

{% if flag?(:x86_64) %}
  module SIMD::X86::AVX2
    @@short_entries = 0

    def self.short_entries : Int32
      @@short_entries
    end

    private def self.short_count_byte_popcnt(input : Bytes, needle : UInt8) : Int32
      @@short_entries += 1
      raise "entered short count with POPCNT disabled" unless SIMD::CPU.popcnt?
      previous_def
    end
  end

  if SIMD::CPU.features.avx2?
    enabled = SIMD::CPU.popcnt?
    raise "POPCNT mask ignored" if ENV["SIMD_DISABLE_FEATURES"]? == "popcnt" && enabled
    {SIMD::Backend::Auto, SIMD::Backend::AVX2}.each do |backend|
      {31, 32, 63, 64}.each do |n|
        input = Bytes.new(n, 37_u8)
        before = SIMD::X86::AVX2.short_entries
        actual = SIMD.count_byte(input, 37_u8, backend: backend)
        entries = SIMD::X86::AVX2.short_entries - before
        expected = enabled && 32 <= n < 64 ? 1 : 0
        raise "#{backend} n=#{n} count=#{actual} entries=#{entries}, expected #{expected}" unless actual == n && entries == expected
      end
    end
    puts "AVX2 count: 8 cases, POPCNT=#{enabled}, #{SIMD::X86::AVX2.short_entries} helper entries"
  else
    puts "AVX2 count skipped (no AVX2)"
  end
{% end %}
