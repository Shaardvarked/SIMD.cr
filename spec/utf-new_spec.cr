require "./spec-helper"
require "./support/guard-page"
require "./utf-x86"
CHARS = ["a", "é", "漢", "🌍", "\u{7ff}", "\u{800}", "\u{ffff}", "\u{10ffff}", "\u{d7ff}", "\u{e000}", "\u{10000}", "\u{80}"]
BAD   = [0x80, 0xBF, 0xC0, 0xC1, 0xC2, 0xDF, 0xE0, 0xED, 0xEF, 0xF0, 0xF4, 0xF5, 0xFF, 0x7F, 0x00, 0x90, 0x9F, 0xA0, 0x8F]
describe "new UTF-8 kernels" do
  { {"avx2", Int32::MAX}, {"avx512", 80} }.each do |name, limit|
    it name do
      next if name == "avx2" && !SIMD::CPU.features.avx2?
      next if name == "avx512" && !SIMD::CPU.supported?(SIMD::Backend::AVX512)
      random = Random::PCG32.new(5_u64)
      finish = Test::Support.guarded_end
      start = Test::Support.guarded_start
      time = Time.instant
      count = {0, 0}
      failures = 0
      while (Time.instant - time).total_seconds < (ENV["SECONDS"]? || "10").to_f
        200.times do
          style = random.rand(5)
          size = random.rand(5) == 0 ? random.rand(1500) : random.rand(400)
          z = String.build { |io| while io.bytesize < size
            io << (style == 0 ? "a" : style == 1 ? (random.rand(60) == 0 ? CHARS.sample(random) : "a") : style == 2 ? CHARS.sample(random) : style == 3 ? CHARS[2] : CHARS.sample(random) * random.rand(9))
          end }.to_slice
          z = z[0, Math.min(size, z.size)].dup
          random.rand(3).times { z[random.rand(z.size)] = (random.rand(3) == 0 ? random.rand(256) : BAD.sample(random)).to_u8 } unless z.empty?
          want = String.new(z).valid_encoding?
          {finish - z.size, start}.each do |x|
            x.copy_from(z.to_unsafe, z.size)
            next if SIMD::X86::UTF8.valid2(x, z.size, limit) == want
            failures += 1
            puts "#{name} size=#{z.size} want=#{want} #{z.hexstring}" if failures < 4
          end
          count = want ? {count[0] + 1, count[1]} : {count[0], count[1] + 1}
        end
      end
      puts "#{name}: valid #{count[0]}, invalid #{count[1]}, failures #{failures}"
      failures.should eq 0
    end
  end
end
