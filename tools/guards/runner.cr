{% if flag?(:linux) && flag?(:x86_64) %}
  module R44R72Guard
    LENGTHS = (0..131).to_a

    @@checks = 0_i64

    def self.check(ok : Bool, label : String) : Nil
      raise "R44-R72 guard failure: #{label}" unless ok
      @@checks += 1
    end

    def self.same_bits?(a : Float32, b : Float32) : Bool
      return true if a.nan? && b.nan?
      a.unsafe_as(UInt32) == b.unsafe_as(UInt32)
    end

    def self.same_bits?(a : Float64, b : Float64) : Bool
      return true if a.nan? && b.nan?
      a.unsafe_as(UInt64) == b.unsafe_as(UInt64)
    end

    def self.same_slice_f32?(a : Slice(Float32), b : Slice(Float32)) : Bool
      return false unless a.size == b.size
      a.size.times { |i| return false unless same_bits?(a[i], b[i]) }
      true
    end

    def self.same_slice_f64?(a : Slice(Float64), b : Slice(Float64)) : Bool
      return false unless a.size == b.size
      a.size.times { |i| return false unless same_bits?(a[i], b[i]) }
      true
    end

    def self.fill_u8(s : Bytes, seed : Int32) : Nil
      s.size.times { |i| s[i] = ((i * 73 + seed * 31 + 17) & 0xFF).to_u8 }
    end

    def self.fill_i8(s : Slice(Int8), seed : Int32) : Nil
      s.size.times { |i| s[i] = (i % 13 == 0 ? -128 : ((i * 59 + seed * 19) & 0xFF) - 128).to_i8! }
    end

    def self.fill_u16(s : Slice(UInt16), seed : Int32) : Nil
      s.size.times { |i| s[i] = ((i.to_u32 &* 40503_u32 &+ seed.to_u32 &* 97_u32) & 0xFFFF_u32).to_u16 }
    end

    def self.fill_i16(s : Slice(Int16), seed : Int32) : Nil
      s.size.times { |i| s[i] = (i % 11 == 0 ? Int16::MIN : (i.to_u32 &* 25173_u32 &+ seed.to_u32 &* 13849_u32).to_i16!) }
    end

    def self.fill_i32(s : Slice(Int32), seed : Int32) : Nil
      s.size.times { |i| s[i] = (i.to_u32! &* 0x9e3779b9_u32 &+ seed.to_u32! &* 0x72e459d1_u32).to_i32! }
    end

    def self.fill_f32(s : Slice(Float32), seed : Int32, positive : Bool = false) : Nil
      s.size.times do |i|
        v = ((i * 37 + seed * 13) % 257 - 128).to_f32 * 0.25_f32 + 0.125_f32
        v = v.abs + 0.25_f32 if positive
        s[i] = v
      end
    end

    def self.fill_f64(s : Slice(Float64), seed : Int32, positive : Bool = false) : Nil
      s.size.times do |i|
        v = ((i * 41 + seed * 17) % 257 - 128).to_f64 * 0.125_f64 + 0.0625_f64
        v = v.abs + 0.25_f64 if positive
        s[i] = v
      end
    end

    def self.exercise_all(arenas : Array(GuardArena), n : Int32, edge : Symbol, backends : Array(SIMD::Backend)) : Nil
      k = R44R72GuardKernels
      sc = SIMD::Backend::Scalar

      # 1. R44/R47 float ops + sum + dot
      begin
        a = arenas[0].slice(Float32, n, edge)
        b = arenas[1].slice(Float32, n, edge)
        dst = arenas[2].slice(Float32, n, edge)
        ref = Slice(Float32).new(n)
        fill_f32(a, 1)
        fill_f32(b, 2, positive: true)
        k.r47_f32_ops(ref, a, b, backend: sc)
        ref_sum = k.r44_f32_sum(a, b, backend: sc)
        backends.each do |bk|
          k.r47_f32_ops(dst, a, b, backend: bk)
          check(same_slice_f32?(dst, ref), "r47_f32_ops n=#{n} edge=#{edge} bk=#{bk}")
          got_sum = k.r44_f32_sum(a, b, backend: bk)
          check(same_bits?(got_sum, ref_sum), "r44_f32_sum n=#{n} edge=#{edge} bk=#{bk}")
        end
        if SIMD::CPU.avx512?
          k.r56_f32_masked_ref(ref, a, b)
          k.r56_f32_masked_avx512(dst, a, b)
          check(same_slice_f32?(dst, ref), "r56_f32_masked_avx512 n=#{n} edge=#{edge}")
        end
      end

      begin
        a = arenas[0].slice(Float64, n, edge)
        b = arenas[1].slice(Float64, n, edge)
        c = arenas[2].slice(Float64, n, edge)
        fill_f64(a, 3)
        fill_f64(b, 4)
        fill_f64(c, 5)
        ref_dot = k.r44_f64_dot(a, b, backend: sc)
        ref_fma = k.r57_fma_f64_sum(a, b, c, backend: sc)
        ref_rsq = k.r72_rsqrt_f64_sum(a, backend: sc)
        backends.each do |bk|
          check(same_bits?(k.r44_f64_dot(a, b, backend: bk), ref_dot), "r44_f64_dot n=#{n} edge=#{edge} bk=#{bk}")
          check(same_bits?(k.r57_fma_f64_sum(a, b, c, backend: bk), ref_fma), "r57_fma_f64_sum n=#{n} edge=#{edge} bk=#{bk}")
          check(same_bits?(k.r72_rsqrt_f64_sum(a, backend: bk), ref_rsq), "r72_rsqrt_f64_sum n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      # 2. R48 converting loads & store_sat
      begin
        inp = arenas[0].slice(UInt8, n, edge)
        dst = arenas[1].slice(UInt8, n, edge)
        ref = Bytes.new(n)
        fill_u8(inp, 6)
        k.r48_pixel_sat(ref, inp, 1.35_f32, -20.5_f32, backend: sc)
        backends.each do |bk|
          k.r48_pixel_sat(dst, inp, 1.35_f32, -20.5_f32, backend: bk)
          check(dst == ref, "r48_pixel_sat n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      begin
        a = arenas[0].slice(Int16, n, edge)
        b = arenas[1].slice(UInt16, n, edge)
        dst = arenas[2].slice(Int16, n, edge)
        ref = Slice(Int16).new(n)
        fill_i16(a, 7)
        fill_u16(b, 8)
        k.r48_conv_i16_sat(ref, a, b, backend: sc)
        backends.each do |bk|
          k.r48_conv_i16_sat(dst, a, b, backend: bk)
          check(dst == ref, "r48_conv_i16_sat n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      # 3. R49/R50/R51 AVX-512 masked tail (Int32)
      if SIMD::CPU.avx512?
        a = arenas[0].slice(Int32, n, edge)
        b = arenas[1].slice(Int32, n, edge)
        dst = arenas[2].slice(Int32, n, edge)
        ref = Slice(Int32).new(n)
        fill_i32(a, 9)
        fill_i32(b, 10)
        ref_cnt = k.r51_i32_masked_ref(ref, a, b, -500_000_000, 500_000_000)
        got_cnt = k.r51_i32_masked_avx512(dst, a, b, -500_000_000, 500_000_000)
        check(got_cnt == ref_cnt && dst == ref, "r51_i32_masked_avx512 n=#{n} edge=#{edge}")
      end

      # 4. R57 FMA Float32 + R72 rsqrt Float32 + R62 float rounding
      begin
        a = arenas[0].slice(Float32, n, edge)
        b = arenas[1].slice(Float32, n, edge)
        dst = arenas[2].slice(Float32, n, edge)
        ref_fma = Slice(Float32).new(n)
        ref_rnd = Slice(Float32).new(n)
        ref_rsq = Slice(Float32).new(n)
        fill_f32(a, 11)
        fill_f32(b, 12)
        k.r57_fma_f32(ref_fma, a, b, -1.75_f32, backend: sc)
        k.r62_fround_f32(ref_rnd, a, b, backend: sc)
        fill_f32(b, 13, positive: true)
        k.r72_rsqrt_f32(ref_rsq, b, backend: sc)
        backends.each do |bk|
          fill_f32(b, 12)
          k.r57_fma_f32(dst, a, b, -1.75_f32, backend: bk)
          check(same_slice_f32?(dst, ref_fma), "r57_fma_f32 n=#{n} edge=#{edge} bk=#{bk}")
          k.r62_fround_f32(dst, a, b, backend: bk)
          check(same_slice_f32?(dst, ref_rnd), "r62_fround_f32 n=#{n} edge=#{edge} bk=#{bk}")
          fill_f32(b, 13, positive: true)
          k.r72_rsqrt_f32(dst, b, backend: bk)
          check(same_slice_f32?(dst, ref_rsq), "r72_rsqrt_f32 n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      # 5. R58 Int8 & u8 x i8 VNNI dot + Int8 sat
      begin
        a = arenas[0].slice(Int8, n, edge)
        b = arenas[1].slice(Int8, n, edge)
        u = arenas[2].slice(UInt8, n, edge)
        dst = arenas[3].slice(Int8, n, edge)
        ref_sat = Slice(Int8).new(n)
        fill_i8(a, 14)
        fill_i8(b, 15)
        fill_u8(u, 16)
        ref_dot = k.r58_i8_dot(a, b, backend: sc)
        ref_mix = k.r58_u8_i8_dot(u, b, backend: sc)
        k.r58_i8_sat(ref_sat, a, b, backend: sc)
        backends.each do |bk|
          check(k.r58_i8_dot(a, b, backend: bk) == ref_dot, "r58_i8_dot n=#{n} edge=#{edge} bk=#{bk}")
          check(k.r58_u8_i8_dot(u, b, backend: bk) == ref_mix, "r58_u8_i8_dot n=#{n} edge=#{edge} bk=#{bk}")
          k.r58_i8_sat(dst, a, b, backend: bk)
          check(dst == ref_sat, "r58_i8_sat n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      # 6. R61 mixed-width narrow loads & store_sat / store_trunc
      begin
        a = arenas[0].slice(UInt8, n, edge)
        b = arenas[1].slice(Int8, n, edge)
        dst = arenas[2].slice(UInt8, n, edge)
        ref = Bytes.new(n)
        fill_u8(a, 17)
        fill_i8(b, 18)
        k.r61_mix_sat(ref, a, b, backend: sc)
        backends.each do |bk|
          k.r61_mix_sat(dst, a, b, backend: bk)
          check(dst == ref, "r61_mix_sat n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      begin
        a = arenas[0].slice(Int16, n, edge)
        b = arenas[1].slice(UInt8, n, edge)
        c = arenas[2].slice(Int8, n, edge)
        dst = arenas[3].slice(Int16, n, edge)
        ref = Slice(Int16).new(n)
        fill_i16(a, 19)
        fill_u8(b, 20)
        fill_i8(c, 21)
        k.r61_mix_trunc(ref, a, b, c, backend: sc)
        backends.each do |bk|
          k.r61_mix_trunc(dst, a, b, c, backend: bk)
          check(dst == ref, "r61_mix_trunc n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      # 7. R62 popcount & lookup64
      begin
        a = arenas[0].slice(UInt16, n, edge)
        dst = arenas[1].slice(UInt16, n, edge)
        ref = Slice(UInt16).new(n)
        fill_u16(a, 22)
        k.r62_popcount_u16(ref, a, backend: sc)
        backends.each do |bk|
          k.r62_popcount_u16(dst, a, backend: bk)
          check(dst == ref, "r62_popcount_u16 n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      begin
        a = arenas[0].slice(UInt8, n, edge)
        dst = arenas[1].slice(UInt8, n, edge)
        ref = Bytes.new(n)
        fill_u8(a, 23)
        k.r62_lookup64(ref, a, backend: sc)
        backends.each do |bk|
          k.r62_lookup64(dst, a, backend: bk)
          check(dst == ref, "r62_lookup64 n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      # 8. R65 multi-output stores
      begin
        a = arenas[0].slice(UInt8, n, edge)
        b = arenas[1].slice(UInt8, n, edge)
        d0 = arenas[2].slice(UInt16, n, edge)
        d1 = arenas[3].slice(UInt8, n, edge)
        d2 = arenas[4].slice(UInt8, n, edge)
        r0 = Slice(UInt16).new(n)
        r1 = Bytes.new(n)
        r2 = Bytes.new(n)
        fill_u8(a, 24)
        fill_u8(b, 25)
        k.r65_multi_out(r0, r1, r2, a, b, backend: sc)
        backends.each do |bk|
          k.r65_multi_out(d0, d1, d2, a, b, backend: bk)
          check(d0 == r0 && d1 == r1 && d2 == r2, "r65_multi_out n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      # 9. R66 load_lane (2, 3, 4 planes)
      begin
        inp = arenas[0].slice(Int16, n * 2, edge)
        d0 = arenas[1].slice(Int16, n, edge)
        d1 = arenas[2].slice(Int16, n, edge)
        r0 = Slice(Int16).new(n)
        r1 = Slice(Int16).new(n)
        fill_i16(inp, 26)
        k.r66_load2(r0, r1, inp, backend: sc)
        backends.each do |bk|
          k.r66_load2(d0, d1, inp, backend: bk)
          check(d0 == r0 && d1 == r1, "r66_load2 n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      begin
        inp = arenas[0].slice(UInt8, n * 3, edge)
        d0 = arenas[1].slice(UInt8, n, edge)
        d1 = arenas[2].slice(UInt8, n, edge)
        d2 = arenas[3].slice(UInt8, n, edge)
        r0 = Bytes.new(n)
        r1 = Bytes.new(n)
        r2 = Bytes.new(n)
        fill_u8(inp, 27)
        k.r66_load3(r0, r1, r2, inp, backend: sc)
        backends.each do |bk|
          k.r66_load3(d0, d1, d2, inp, backend: bk)
          check(d0 == r0 && d1 == r1 && d2 == r2, "r66_load3 n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      begin
        inp = arenas[0].slice(UInt8, n * 4, edge)
        d0 = arenas[1].slice(UInt8, n, edge)
        d1 = arenas[2].slice(UInt8, n, edge)
        d2 = arenas[3].slice(UInt8, n, edge)
        d3 = arenas[4].slice(UInt8, n, edge)
        r0 = Bytes.new(n)
        r1 = Bytes.new(n)
        r2 = Bytes.new(n)
        r3 = Bytes.new(n)
        fill_u8(inp, 28)
        k.r66_load4(r0, r1, r2, r3, inp, backend: sc)
        backends.each do |bk|
          k.r66_load4(d0, d1, d2, d3, inp, backend: bk)
          check(d0 == r0 && d1 == r1 && d2 == r2 && d3 == r3, "r66_load4 n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      # 10. R68 store_lanes (2, 3, 4 planes)
      begin
        a = arenas[0].slice(Int16, n, edge)
        b = arenas[1].slice(Int16, n, edge)
        dst = arenas[2].slice(Int16, n * 2, edge)
        ref = Slice(Int16).new(n * 2)
        fill_i16(a, 29)
        fill_i16(b, 30)
        k.r68_store2(ref, a, b, backend: sc)
        backends.each do |bk|
          k.r68_store2(dst, a, b, backend: bk)
          check(dst == ref, "r68_store2 n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      begin
        r = arenas[0].slice(UInt8, n, edge)
        g = arenas[1].slice(UInt8, n, edge)
        b = arenas[2].slice(UInt8, n, edge)
        dst = arenas[3].slice(UInt8, n * 3, edge)
        ref = Bytes.new(n * 3)
        fill_u8(r, 31)
        fill_u8(g, 32)
        fill_u8(b, 33)
        k.r68_store3(ref, r, g, b, backend: sc)
        backends.each do |bk|
          k.r68_store3(dst, r, g, b, backend: bk)
          check(dst == ref, "r68_store3 n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      begin
        r = arenas[0].slice(UInt8, n, edge)
        g = arenas[1].slice(UInt8, n, edge)
        b = arenas[2].slice(UInt8, n, edge)
        a = arenas[3].slice(UInt8, n, edge)
        dst = arenas[4].slice(UInt8, n * 4, edge)
        ref = Bytes.new(n * 4)
        fill_u8(r, 34)
        fill_u8(g, 35)
        fill_u8(b, 36)
        fill_u8(a, 37)
        k.r68_store4(ref, r, g, b, a, backend: sc)
        backends.each do |bk|
          k.r68_store4(dst, r, g, b, a, backend: bk)
          check(dst == ref, "r68_store4 n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      # 11. RT2-16: Float64 store + Float64 store_round (Float32) & store_trunc (Int32)
      begin
        a = arenas[0].slice(Float64, n, edge)
        b = arenas[1].slice(Float64, n, edge)
        d_f64 = arenas[2].slice(Float64, n, edge)
        d_f32 = arenas[3].slice(Float32, n, edge)
        d_i32 = arenas[4].slice(Int32, n, edge)
        ref_f64 = Slice(Float64).new(n)
        ref_f32 = Slice(Float32).new(n)
        ref_i32 = Slice(Int32).new(n)
        fill_f64(a, 38)
        fill_f64(b, 39)
        k.r44_f64_store(ref_f64, a, b, backend: sc)
        k.r48_f64_store_round_f32(ref_f32, a, b, backend: sc)
        k.r48_f64_store_trunc_i32(ref_i32, a, b, backend: sc)
        backends.each do |bk|
          k.r44_f64_store(d_f64, a, b, backend: bk)
          check(same_slice_f64?(d_f64, ref_f64), "r44_f64_store n=#{n} edge=#{edge} bk=#{bk}")
          k.r48_f64_store_round_f32(d_f32, a, b, backend: bk)
          check(same_slice_f32?(d_f32, ref_f32), "r48_f64_store_round_f32 n=#{n} edge=#{edge} bk=#{bk}")
          k.r48_f64_store_trunc_i32(d_i32, a, b, backend: bk)
          check(d_i32 == ref_i32, "r48_f64_store_trunc_i32 n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      # 12. RT2-16: Multi-output with AVX-512 masked_tail: 1
      if SIMD::CPU.avx512?
        a = arenas[0].slice(UInt16, n, edge)
        b = arenas[1].slice(UInt16, n, edge)
        d0 = arenas[2].slice(UInt16, n, edge)
        d1 = arenas[3].slice(UInt16, n, edge)
        r0 = Slice(UInt16).new(n)
        r1 = Slice(UInt16).new(n)
        fill_u16(a, 40)
        fill_u16(b, 41)
        k.r65_multi_masked_ref(r0, r1, a, b)
        k.r65_multi_masked_avx512(d0, d1, a, b)
        check(d0 == r0 && d1 == r1, "r65_multi_masked_avx512 n=#{n} edge=#{edge}")
      end

      # 13. RT2-16: avg_round + store_packed (packed byte count = (n + 7) // 8)
      begin
        a = arenas[0].slice(UInt8, n, edge)
        b = arenas[1].slice(UInt8, n, edge)
        packed_len = (n + 7) // 8
        dst = arenas[2].slice(UInt8, packed_len, edge)
        ref = Bytes.new(packed_len)
        fill_u8(a, 42)
        fill_u8(b, 43)
        k.r45_store_packed_avg(ref, a, b, 64_u8, 192_u8, backend: sc)
        backends.each do |bk|
          k.r45_store_packed_avg(dst, a, b, 64_u8, 192_u8, backend: bk)
          check(dst == ref, "r45_store_packed_avg n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      # 14. RT2-16: byte_swap (UInt16) + lookup16 (UInt8) + u8 x u8 VNNI dot
      begin
        a16 = arenas[0].slice(UInt16, n, edge)
        d16 = arenas[1].slice(UInt16, n, edge)
        r16 = Slice(UInt16).new(n)
        fill_u16(a16, 44)
        k.r46_bswap_u16(r16, a16, backend: sc)
        backends.each do |bk|
          k.r46_bswap_u16(d16, a16, backend: bk)
          check(d16 == r16, "r46_bswap_u16 n=#{n} edge=#{edge} bk=#{bk}")
        end

        a8 = arenas[0].slice(UInt8, n, edge)
        b8 = arenas[1].slice(UInt8, n, edge)
        d8 = arenas[2].slice(UInt8, n, edge)
        r8 = Bytes.new(n)
        fill_u8(a8, 45)
        fill_u8(b8, 46)
        k.r46_lookup16_u8(r8, a8, backend: sc)
        ref_vnni = k.r52_u8_u8_vnni_dot(a8, b8, backend: sc)
        backends.each do |bk|
          k.r46_lookup16_u8(d8, a8, backend: bk)
          check(d8 == r8, "r46_lookup16_u8 n=#{n} edge=#{edge} bk=#{bk}")
          check(k.r52_u8_u8_vnni_dot(a8, b8, backend: bk) == ref_vnni, "r52_u8_u8_vnni_dot n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      # 15. RT2-16: R53 high-register (>16 live vectors) AVX-512 UInt8 graph
      if SIMD::CPU.avx512?
        a = arenas[0].slice(UInt8, n, edge)
        b = arenas[1].slice(UInt8, n, edge)
        c = arenas[2].slice(UInt8, n, edge)
        dst = arenas[3].slice(UInt8, n, edge)
        ref = Bytes.new(n)
        fill_u8(a, 47)
        fill_u8(b, 48)
        fill_u8(c, 49)
        k.r53_high_reg_ref(ref, a, b, c)
        k.r53_high_reg_avx512(dst, a, b, c)
        check(dst == ref, "r53_high_reg_avx512 n=#{n} edge=#{edge}")
      end

      # 16. R75-R76: Int32 runtime scalars + inline literals + bit_and_not + neg_wrap + abs_wrap + clamp
      begin
        a = arenas[0].slice(Int32, n, edge)
        b = arenas[1].slice(Int32, n, edge)
        dst = arenas[2].slice(Int32, n, edge)
        ref = Slice(Int32).new(n)
        fill_i32(a, 60)
        fill_i32(b, 61)
        k.r75_r76_i32_scalars_abs_andnot(ref, a, b, -50000, 50000, backend: sc)
        backends.each do |bk|
          k.r75_r76_i32_scalars_abs_andnot(dst, a, b, -50000, 50000, backend: bk)
          check(dst == ref, "r75_r76_i32_scalars_abs_andnot n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      # 17. R77: UInt8 expression sugar + a & ~b + multi-output + count_match
      begin
        a = arenas[0].slice(UInt8, n, edge)
        b = arenas[1].slice(UInt8, n, edge)
        d0 = arenas[2].slice(UInt8, n, edge)
        d1 = arenas[3].slice(UInt8, n, edge)
        r0 = Bytes.new(n)
        r1 = Bytes.new(n)
        fill_u8(a, 62)
        fill_u8(b, 63)
        ref_cnt = k.r77_u8_sugar_multi_out(r0, r1, a, b, 0x5A_u8, backend: sc)
        backends.each do |bk|
          got_cnt = k.r77_u8_sugar_multi_out(d0, d1, a, b, 0x5A_u8, backend: bk)
          check(got_cnt == ref_cnt && d0 == r0 && d1 == r1, "r77_u8_sugar_multi_out n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      # 18. R78: Float early-exit reductions (any_match, first_match, all_match) + mask_xor + clamp + fuse_fma: true
      begin
        a32 = arenas[0].slice(Float32, n, edge)
        b32 = arenas[1].slice(Float32, n, edge)
        c32 = arenas[2].slice(Float32, n, edge)
        d32 = arenas[3].slice(Float32, n, edge)
        r32 = Slice(Float32).new(n)
        fill_f32(a32, 64)
        fill_f32(b32, 65)
        fill_f32(c32, 66)

        # Pass 1: No-match full scan (thresh = 100.0 > max(fill_f32) = 32.125) reaches the right PROT_NONE guard page.
        ref_any_none = k.r78_f32_any_match(a32, 100.0_f32, backend: sc)
        ref_first_none = k.r78_f32_first_match(a32, b32, 100.0_f32, backend: sc)
        check(!ref_any_none && ref_first_none.nil?, "r78_f32_nomatch_ref n=#{n} edge=#{edge}")
        backends.each do |bk|
          check(k.r78_f32_any_match(a32, 100.0_f32, backend: bk) == ref_any_none, "r78_f32_any_match_nomatch n=#{n} edge=#{edge} bk=#{bk}")
          check(k.r78_f32_first_match(a32, b32, 100.0_f32, backend: bk) == ref_first_none, "r78_f32_first_match_nomatch n=#{n} edge=#{edge} bk=#{bk}")
        end
        if SIMD::CPU.avx512?
          ref_any_none_512 = k.r78_f32_any_match_ref(a32, 100.0_f32)
          check(k.r78_f32_any_match_avx512(a32, 100.0_f32) == ref_any_none_512, "r78_f32_any_match_avx512_nomatch n=#{n} edge=#{edge}")
          ref_first_none_512 = k.r78_f32_first_match_ref(a32, b32, 100.0_f32)
          check(k.r78_f32_first_match_avx512(a32, b32, 100.0_f32) == ref_first_none_512, "r78_f32_first_match_avx512_nomatch n=#{n} edge=#{edge}")
        end

        # Pass 2: Last-element-only match right at the guard boundary.
        if n > 0
          orig_a = a32[n - 1]
          orig_b = b32[n - 1]
          a32[n - 1] = 150.0_f32
          b32[n - 1] = 0.0_f32
          ref_any_last = k.r78_f32_any_match(a32, 100.0_f32, backend: sc)
          ref_first_last = k.r78_f32_first_match(a32, b32, 100.0_f32, backend: sc)
          check(ref_any_last && ref_first_last == n - 1, "r78_f32_last_ref n=#{n} edge=#{edge}")
          backends.each do |bk|
            check(k.r78_f32_any_match(a32, 100.0_f32, backend: bk) == ref_any_last, "r78_f32_any_match_last n=#{n} edge=#{edge} bk=#{bk}")
            check(k.r78_f32_first_match(a32, b32, 100.0_f32, backend: bk) == ref_first_last, "r78_f32_first_match_last n=#{n} edge=#{edge} bk=#{bk}")
          end
          if SIMD::CPU.avx512?
            ref_any_last_512 = k.r78_f32_any_match_ref(a32, 100.0_f32)
            check(k.r78_f32_any_match_avx512(a32, 100.0_f32) == ref_any_last_512, "r78_f32_any_match_avx512_last n=#{n} edge=#{edge}")
            ref_first_last_512 = k.r78_f32_first_match_ref(a32, b32, 100.0_f32)
            check(k.r78_f32_first_match_avx512(a32, b32, 100.0_f32) == ref_first_last_512, "r78_f32_first_match_avx512_last n=#{n} edge=#{edge}")
          end
          a32[n - 1] = orig_a
          b32[n - 1] = orig_b
        end

        # Pass 3: General-match pass + mask_xor + clamp/fuse_fma.
        ref_any = k.r78_f32_any_match(a32, 20.0_f32, backend: sc)
        ref_first = k.r78_f32_first_match(a32, b32, 15.0_f32, backend: sc)
        k.r78_f32_clamp_fuse_fma(r32, a32, b32, c32, backend: sc)
        r32_xor = Slice(Float32).new(n)
        k.r78_f32_mask_xor(r32_xor, a32, b32, 5.0_f32, backend: sc)
        backends.each do |bk|
          check(k.r78_f32_any_match(a32, 20.0_f32, backend: bk) == ref_any, "r78_f32_any_match n=#{n} edge=#{edge} bk=#{bk}")
          check(k.r78_f32_first_match(a32, b32, 15.0_f32, backend: bk) == ref_first, "r78_f32_first_match n=#{n} edge=#{edge} bk=#{bk}")
          k.r78_f32_clamp_fuse_fma(d32, a32, b32, c32, backend: bk)
          check(same_slice_f32?(d32, r32), "r78_f32_clamp_fuse_fma n=#{n} edge=#{edge} bk=#{bk}")
          k.r78_f32_mask_xor(d32, a32, b32, 5.0_f32, backend: bk)
          check(same_slice_f32?(d32, r32_xor), "r78_f32_mask_xor n=#{n} edge=#{edge} bk=#{bk}")
        end
        if SIMD::CPU.avx512?
          ref_any_512 = k.r78_f32_any_match_ref(a32, 20.0_f32)
          check(k.r78_f32_any_match_avx512(a32, 20.0_f32) == ref_any_512, "r78_f32_any_match_avx512 n=#{n} edge=#{edge}")
          ref_first_512 = k.r78_f32_first_match_ref(a32, b32, 15.0_f32)
          check(k.r78_f32_first_match_avx512(a32, b32, 15.0_f32) == ref_first_512, "r78_f32_first_match_avx512 n=#{n} edge=#{edge}")
          k.r78_f32_mask_xor_ref(r32_xor, a32, b32, 5.0_f32)
          k.r78_f32_mask_xor_avx512(d32, a32, b32, 5.0_f32)
          check(same_slice_f32?(d32, r32_xor), "r78_f32_mask_xor_avx512 n=#{n} edge=#{edge}")
        end
        if SIMD::CPU.avx512? && SIMD::CPU.fma?
          k.r78_f32_clamp_fuse_fma_ref(r32, a32, b32, c32)
          k.r78_f32_clamp_fuse_fma_avx512(d32, a32, b32, c32)
          check(same_slice_f32?(d32, r32), "r78_f32_clamp_fuse_fma_avx512 n=#{n} edge=#{edge}")
        end

        a64 = arenas[0].slice(Float64, n, edge)
        fill_f64(a64, 67)
        ref_all = k.r78_f64_all_match(a64, -20.0_f64, backend: sc)
        backends.each do |bk|
          check(k.r78_f64_all_match(a64, -20.0_f64, backend: bk) == ref_all, "r78_f64_all_match n=#{n} edge=#{edge} bk=#{bk}")
        end
        if SIMD::CPU.avx512?
          ref_all_512 = k.r78_f64_all_match_ref(a64, -20.0_f64)
          check(k.r78_f64_all_match_avx512(a64, -20.0_f64) == ref_all_512, "r78_f64_all_match_avx512 n=#{n} edge=#{edge}")
        end
        if n > 0
          orig_64 = a64[n - 1]
          a64[n - 1] = -25.0_f64
          ref_all_last = k.r78_f64_all_match(a64, -20.0_f64, backend: sc)
          check(!ref_all_last, "r78_f64_all_match_last_ref n=#{n} edge=#{edge}")
          backends.each do |bk|
            check(k.r78_f64_all_match(a64, -20.0_f64, backend: bk) == ref_all_last, "r78_f64_all_match_last n=#{n} edge=#{edge} bk=#{bk}")
          end
          if SIMD::CPU.avx512?
            ref_all_last_512 = k.r78_f64_all_match_ref(a64, -20.0_f64)
            check(k.r78_f64_all_match_avx512(a64, -20.0_f64) == ref_all_last_512, "r78_f64_all_match_avx512_last n=#{n} edge=#{edge}")
          end
          a64[n - 1] = orig_64
        end
      end

      # 19. R78: SIMD.find_any_of with both haystack and needles against PROT_NONE guard pages
      begin
        haystack = arenas[0].slice(UInt8, n, edge)
        fill_u8(haystack, 68)
        n.times { |i| haystack[i] &= 0x7F_u8 }
        {0, 1, 2, 3, 4, 5, 8, 9, 16, 64}.each do |m|
          needles = arenas[1].slice(UInt8, m, edge)
          m.times do |j|
            needles[j] = (0x80 + ((j * 29 + (n & 0x0F)) & 0x7F)).to_u8
          end
          # Pass 1: Guaranteed no-match full scan to the right PROT_NONE guard page.
          ref_pos = SIMD.find_any_of(haystack, needles, backend: sc)
          check(ref_pos.nil?, "r78_find_any_of_nomatch_ref n=#{n} m=#{m} edge=#{edge}")
          backends.each do |bk|
            got_pos = SIMD.find_any_of(haystack, needles, backend: bk)
            check(got_pos == ref_pos, "r78_find_any_of_nomatch n=#{n} m=#{m} edge=#{edge} bk=#{bk}")
          end
          # Pass 2: Last-byte match right at the guard boundary.
          if n > 0 && m > 0
            orig_h = haystack[n - 1]
            haystack[n - 1] = needles[m - 1]
            ref_last = SIMD.find_any_of(haystack, needles, backend: sc)
            check(ref_last == n - 1, "r78_find_any_of_last_ref n=#{n} m=#{m} edge=#{edge}")
            backends.each do |bk|
              got_last = SIMD.find_any_of(haystack, needles, backend: bk)
              check(got_last == ref_last, "r78_find_any_of_last n=#{n} m=#{m} edge=#{edge} bk=#{bk}")
            end
            haystack[n - 1] = orig_h
          end
        end
      end

      # 20. Wave 2: previously unguarded integer/float DSL ops, range_lowering: :minmax, masked_tail: 2
      begin
        a16 = arenas[0].slice(UInt16, n, edge)
        b16 = arenas[1].slice(UInt16, n, edge)
        d16 = arenas[2].slice(UInt16, n, edge)
        r16 = Slice(UInt16).new(n)
        fill_u16(a16, 70)
        fill_u16(b16, 71)
        k.cov_int_ops_u16(r16, a16, b16, backend: sc)
        backends.each do |bk|
          k.cov_int_ops_u16(d16, a16, b16, backend: bk)
          check(d16 == r16, "cov_int_ops_u16 n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      begin
        a16 = arenas[0].slice(Int16, n, edge)
        b16 = arenas[1].slice(Int16, n, edge)
        d16 = arenas[2].slice(Int16, n, edge)
        r16 = Slice(Int16).new(n)
        fill_i16(a16, 72)
        fill_i16(b16, 73)
        k.cov_int_signed_i16(r16, a16, b16, backend: sc)
        backends.each do |bk|
          k.cov_int_signed_i16(d16, a16, b16, backend: bk)
          check(d16 == r16, "cov_int_signed_i16 n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      begin
        a8 = arenas[0].slice(UInt8, n, edge)
        d8 = arenas[1].slice(UInt8, n, edge)
        r8 = Bytes.new(n)
        fill_u8(a8, 74)
        k.cov_u8_lookup16_high_minmax(r8, a8, 40_u8, 180_u8, backend: sc)
        backends.each do |bk|
          k.cov_u8_lookup16_high_minmax(d8, a8, 40_u8, 180_u8, backend: bk)
          check(d8 == r8, "cov_u8_lookup16_high_minmax n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      begin
        a32 = arenas[0].slice(Float32, n, edge)
        b32 = arenas[1].slice(Float32, n, edge)
        d32 = arenas[2].slice(Float32, n, edge)
        r32 = Slice(Float32).new(n)
        fill_f32(a32, 75)
        fill_f32(b32, 76)
        k.cov_f32_cmp_ne_not(r32, a32, b32, backend: sc)
        backends.each do |bk|
          k.cov_f32_cmp_ne_not(d32, a32, b32, backend: bk)
          check(same_slice_f32?(d32, r32), "cov_f32_cmp_ne_not n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      begin
        a64 = arenas[0].slice(Float64, n, edge)
        b64 = arenas[1].slice(Float64, n, edge)
        d64 = arenas[2].slice(Float64, n, edge)
        r64 = Slice(Float64).new(n)
        fill_f64(a64, 77)
        fill_f64(b64, 78)
        k.cov_f64_cmp_ne_not(r64, a64, b64, backend: sc)
        backends.each do |bk|
          k.cov_f64_cmp_ne_not(d64, a64, b64, backend: bk)
          check(same_slice_f64?(d64, r64), "cov_f64_cmp_ne_not n=#{n} edge=#{edge} bk=#{bk}")
        end
      end

      if SIMD::CPU.avx512?
        a32i = arenas[0].slice(Int32, n, edge)
        b32i = arenas[1].slice(Int32, n, edge)
        d32i = arenas[2].slice(Int32, n, edge)
        r32i = Slice(Int32).new(n)
        fill_i32(a32i, 79)
        fill_i32(b32i, 80)
        ref_cnt = k.cov_i32_mt2_ref(r32i, a32i, b32i, -500_000_000, 500_000_000)
        got_cnt = k.cov_i32_mt2_avx512(d32i, a32i, b32i, -500_000_000, 500_000_000)
        check(got_cnt == ref_cnt && d32i == r32i, "cov_i32_mt2_avx512 n=#{n} edge=#{edge}")

        a32f = arenas[0].slice(Float32, n, edge)
        b32f = arenas[1].slice(Float32, n, edge)
        d32f = arenas[2].slice(Float32, n, edge)
        r32f = Slice(Float32).new(n)
        fill_f32(a32f, 81)
        fill_f32(b32f, 82)
        k.cov_f32_mt2_ref(r32f, a32f, b32f)
        k.cov_f32_mt2_avx512(d32f, a32f, b32f)
        check(same_slice_f32?(d32f, r32f), "cov_f32_mt2_avx512 n=#{n} edge=#{edge}")
      end
    end

    # RT2-16: R67 split-projection guard pass at large lengths (1025, 4097) on 10-page GuardArenas.
    def self.exercise_split_projection(backends : Array(SIMD::Backend)) : Nil
      k = R44R72GuardKernels
      sc = SIMD::Backend::Scalar
      arenas = Array.new(5) { GuardArena.new(10) }
      begin
        [1025, 4097].each do |n|
          [:left, :right].each do |edge|
            # r47_f32_ops
            a32 = arenas[0].slice(Float32, n, edge)
            b32 = arenas[1].slice(Float32, n, edge)
            d32 = arenas[2].slice(Float32, n, edge)
            r32 = Slice(Float32).new(n)
            fill_f32(a32, 51)
            fill_f32(b32, 52, positive: true)
            k.r47_f32_ops(r32, a32, b32, backend: sc)
            backends.each do |bk|
              k.r47_f32_ops(d32, a32, b32, backend: bk)
              check(same_slice_f32?(d32, r32), "split r47_f32_ops n=#{n} edge=#{edge} bk=#{bk}")
            end

            # r44_f64_store
            a64 = arenas[0].slice(Float64, n, edge)
            b64 = arenas[1].slice(Float64, n, edge)
            d64 = arenas[2].slice(Float64, n, edge)
            r64 = Slice(Float64).new(n)
            fill_f64(a64, 53)
            fill_f64(b64, 54)
            k.r44_f64_store(r64, a64, b64, backend: sc)
            backends.each do |bk|
              k.r44_f64_store(d64, a64, b64, backend: bk)
              check(same_slice_f64?(d64, r64), "split r44_f64_store n=#{n} edge=#{edge} bk=#{bk}")
            end

            # r65_multi_out
            u0 = arenas[0].slice(UInt8, n, edge)
            u1 = arenas[1].slice(UInt8, n, edge)
            m0 = arenas[2].slice(UInt16, n, edge)
            m1 = arenas[3].slice(UInt8, n, edge)
            m2 = arenas[4].slice(UInt8, n, edge)
            rm0 = Slice(UInt16).new(n)
            rm1 = Bytes.new(n)
            rm2 = Bytes.new(n)
            fill_u8(u0, 55)
            fill_u8(u1, 56)
            k.r65_multi_out(rm0, rm1, rm2, u0, u1, backend: sc)
            backends.each do |bk|
              k.r65_multi_out(m0, m1, m2, u0, u1, backend: bk)
              check(m0 == rm0 && m1 == rm1 && m2 == rm2, "split r65_multi_out n=#{n} edge=#{edge} bk=#{bk}")
            end

            # r66_load3
            inp3 = arenas[0].slice(UInt8, n * 3, edge)
            l0 = arenas[1].slice(UInt8, n, edge)
            l1 = arenas[2].slice(UInt8, n, edge)
            l2 = arenas[3].slice(UInt8, n, edge)
            rl0 = Bytes.new(n)
            rl1 = Bytes.new(n)
            rl2 = Bytes.new(n)
            fill_u8(inp3, 57)
            k.r66_load3(rl0, rl1, rl2, inp3, backend: sc)
            backends.each do |bk|
              k.r66_load3(l0, l1, l2, inp3, backend: bk)
              check(l0 == rl0 && l1 == rl1 && l2 == rl2, "split r66_load3 n=#{n} edge=#{edge} bk=#{bk}")
            end
          end
        end
      ensure
        arenas.each(&.release)
      end
    end

    # Intentional 1-byte out-of-bounds access into a PROT_NONE guard page.
    def self.must_fault(mode : Symbol) : Nil
      arena = GuardArena.new
      begin
        case mode
        when :read
          slice = arena.slice(UInt8, 17, :right)
          slice.fill(0x5A_u8)
          puts (slice.to_unsafe + slice.size).value
        when :left
          slice = arena.slice(UInt8, 17, :left)
          slice.fill(0x5A_u8)
          puts (slice.to_unsafe - 1).value
        when :write
          slice = arena.slice(UInt8, 17, :right)
          slice.fill(0x5A_u8)
          (slice.to_unsafe + slice.size).value = 0xAA_u8
        else
          raise "unknown negative mode: #{mode}"
        end
        raise "negative control (#{mode}) did not fault"
      ensure
        arena.release
      end
    end

    def self.run : Nil
      # `Auto` and every explicit backend this CPU/OS accepts, in tier order
      # (docs/PLAN.md D7; specs use `explicit_backends` from spec_helper).
      backends = [SIMD::Backend::Auto] + [
        SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::SSE41,
        SIMD::Backend::AVX2, SIMD::Backend::AVX512, SIMD::Backend::NEON, SIMD::Backend::SVE,
      ].select { |b| SIMD::CPU.supported?(b) }
      arenas = Array.new(5) { GuardArena.new }
      begin
        LENGTHS.each do |n|
          [:left, :right].each do |edge|
            exercise_all(arenas, n, edge, backends)
          end
        end
      ensure
        arenas.each(&.release)
      end
      exercise_split_projection(backends)
      puts "R44-R72 GUARD PASS: #{@@checks} protected-memory assertions"
    end
  end
{% end %}
