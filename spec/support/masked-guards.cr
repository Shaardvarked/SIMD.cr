require "./guard-page"

# Masked access next to unreadable pages, for the guard runners of x86-64 and Arm
# Linux, which try every feature mask. `spec/masked-access_spec.cr` tests more
# lengths and the results.
module Test::Support::MaskedGuards
  private def self.expect(ok : Bool, call : String, n : Int32, kept : Int32, backend : SIMD::Backend) : Int32
    raise "#{call} n=#{n} kept=#{kept} #{backend}" unless ok
    1
  end

  # `n` elements of which only `kept` are readable, at the start of the slice if
  # `at_end`, else at its end. Lanes of the others are off.
  private def self.check(edge : UInt8*, at_end : Bool, n : Int32, kept : Int32, backend : SIMD::Backend) : Int32
    first = edge - (at_end ? kept : n - kept) * 4
    split = Slice.new(first.as(UInt32*), n)
    lanes = at_end ? (0...kept) : (n - kept...n)
    mask = Bytes.new((n + 7) // 8)
    lanes.each { |i| mask[i // 8] |= 1_u8 << (i % 8) }
    # Off lanes name the elements on the unreadable page, and then one outside.
    inside = Slice(Int32).new(n) { |i| i }
    outside = Slice(Int32).new(n) { |i| lanes.includes?(i) ? i : (at_end ? n : -1) }
    result = Slice(UInt32).new(n)
    values = Slice(UInt32).new(n) { |i| i.to_u32 + 7 }
    checks = 0

    lanes.each { |i| split[i] = values[i] }
    right = -> { (0...n).all? { |i| result[i] == (lanes.includes?(i) ? values[i] : 5_u32) } }
    SIMD.masked_load(result, split, mask: mask, fill: 5_u32, backend: backend)
    checks += expect(right.call, "masked_load", n, kept, backend)
    {inside, outside}.each do |indices|
      result.fill(0_u32)
      SIMD.gather(result, split, indices, mask: mask, fill: 5_u32, backend: backend)
      checks += expect(right.call, "gather", n, kept, backend)
    end

    written = -> { lanes.all? { |i| split[i] == values[i] } }
    lanes.each { |i| split[i] = 0_u32 }
    SIMD.masked_store(split, values, mask: mask, backend: backend)
    checks += expect(written.call, "masked_store", n, kept, backend)
    {inside, outside}.each do |indices|
      lanes.each { |i| split[i] = 0_u32 }
      SIMD.scatter(split, values, indices, mask: mask, backend: backend)
      checks += expect(written.call, "scatter", n, kept, backend)
    end
    checks
  end

  def self.check(backend : SIMD::Backend) : Int32
    checks = 0
    ((1..40).to_a + [64, 65, 129]).each do |n|
      Test::Support.with_guarded_end { |edge| (0..n).each { |kept| checks += check(edge, true, n, kept, backend) } }
      Test::Support.with_guarded_start { |edge| (0..n).each { |kept| checks += check(edge, false, n, kept, backend) } }
    end
    checks
  end
end
