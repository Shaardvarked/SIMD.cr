require "../../src/SIMD"

# The public trace stops at the AVX2 entry. Count its internal calls in
# this separate process so the overrides cannot affect other specs.
module SIMD::X86::SSE2
  class_getter search_calls = [] of Symbol

  @[TargetFeature("+ssse3")]
  def self.find_any_nibble_exact_ssse3(haystack : Bytes, lo_lut : Pointer(UInt8), hi_lut : Pointer(UInt8), bitmap : Pointer(UInt64)) : Int32?
    search_calls << :exact
    previous_def
  end

  @[TargetFeature("+ssse3")]
  def self.find_any_nibble_verified_ssse3(haystack : Bytes, lo_lut : Pointer(UInt8), hi_lut : Pointer(UInt8), bitmap : Pointer(UInt64)) : Int32?
    search_calls << :verified
    previous_def
  end
end

masked = ENV["SIMD_DISABLE_FEATURES"]? == "ssse3"
raise "AVX2 must remain enabled" unless SIMD::CPU.features.avx2?
raise "unexpected SSSE3 state" if SIMD::CPU.ssse3? == masked

backends = [SIMD::Backend::AVX2]
backends << SIMD::Backend::AVX512 if SIMD::CPU.avx512?
{5 => :exact, 12 => :verified}.each do |count, helper|
  bytes = Bytes.new(count) { |i| (i + 1).to_u8 }
  set = SIMD::Byte::Set.new(bytes)
  [15, 16, 23, 31, 32, 33].each do |n|
    haystack = Bytes.new(n, 0_u8)
    haystack[n - 1] = 1_u8
    backends.each do |backend|
      {bytes, set}.each do |needles|
        calls = SIMD::X86::SSE2.search_calls
        calls.clear
        events = SIMD::CPU.capture_dispatch do
          result = SIMD.find_any_of(haystack, needles, backend: backend)
          raise "wrong match at length #{n}" unless result == n - 1
        end
        raise "wrong outer route for #{backend}" unless events.map(&.ran) == ["avx2"]
        if masked || n >= 32
          raise "#{backend} n=#{n} unexpectedly entered #{calls}" unless calls.empty?
        elsif n >= 16
          raise "#{backend} n=#{n} expected #{helper}, got #{calls}" unless calls == [helper]
        end
      end
    end
  end
end
