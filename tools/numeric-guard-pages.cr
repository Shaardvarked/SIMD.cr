# Protected-page checks of the half-float, math, distance, complex and quantized kernels:
#   - SIMD::FP16 (to_f32, from_f32, dot_f32, l2_squared_f32, fma in-place)
#     SIMD::BF16 (to_f32, from_f32, dot_f32, l2_squared_f32)
#   - SIMD::Mathematics (exp_f32, log_f32, sin_f32, cos_f32, sincos_f32, tanh_f32, sigmoid_f32)
#     including out-of-place, in-place (dst == src, sin_dst == src, cos_dst == src), and 3-arena sincos
#   - SIMD.hamming_bits (Bytes and Slice(UInt64)), SIMD.hamming_bytes,
#     SIMD.jaccard_bits (Bytes and Slice(UInt64)), SIMD.tanimoto_distance_bits (Bytes and Slice(UInt64))
#   - SIMD::Complex (mul_f32, mul_conj_f32, magnitude_sq_f32, mul_f64, mul_conj_f64, magnitude_sq_f64)
#     including 3-arena out-of-place and in-place (dst == a, dst == b, dst == a == b)
#   - SIMD::Quantization (dot_u8_i8, dot_i8_i8, gemv_u8_i8_i32) at every partial 64-byte block
#
# All slices abut PROT_NONE on both :left and :right edges using 3 independent GuardArenas,
# with canary-tail checks on every write buffer and 3 must-fault SIGSEGV controls.
# Linux on x86-64 or AArch64; tools/run-numeric-guards.mjs runs it under each feature mask.
require "../src/SIMD"

{% if flag?(:linux) && (flag?(:x86_64) || flag?(:aarch64)) %}
  require "c/sys/mman"
  require "c/unistd"

  module Guard::Numeric
    PAGE = LibC.sysconf(LibC::SC_PAGESIZE).to_i

    struct Arena
      getter base : Pointer(UInt8)
      getter usable_pages : Int32

      def initialize(@usable_pages : Int32 = 1)
        total = (@usable_pages + 2) * PAGE
        mem = LibC.mmap(nil, total, LibC::PROT_NONE, LibC::MAP_PRIVATE | LibC::MAP_ANONYMOUS, -1, 0)
        raise "mmap failed" if mem == LibC::MAP_FAILED
        @base = mem.as(Pointer(UInt8))
        middle = @base + PAGE
        unless LibC.mprotect(middle.as(Void*), @usable_pages * PAGE, LibC::PROT_READ | LibC::PROT_WRITE) == 0
          LibC.munmap(mem, total)
          raise "mprotect failed"
        end
      end

      def slice(type : T.class, count : Int32, edge : Symbol) : Slice(T) forall T
        usable_bytes = @usable_pages * PAGE
        bytes = count * sizeof(T)
        raise "invalid guard slice: #{bytes} > #{usable_bytes}" unless bytes >= 0 && bytes <= usable_bytes
        middle = @base + PAGE
        start = edge == :right ? middle + usable_bytes - bytes : middle
        Slice(T).new(start.as(T*), count)
      end

      def release : Nil
        raise "munmap failed" unless LibC.munmap(@base.as(Void*), (@usable_pages + 2) * PAGE) == 0
      end
    end

    def self.must_fault(mode : Symbol) : NoReturn
      arena = Arena.new(1)
      s = arena.slice(UInt8, 16, mode == :left ? :left : :right)
      ptr = s.to_unsafe
      case mode
      when :read
        val = (ptr + 16).value
        abort "unexpected survival after guard read: #{val}"
      when :left
        val = (ptr - 1).value
        abort "unexpected survival after left guard read: #{val}"
      when :write
        (ptr + 16).value = 1_u8
        abort "unexpected survival after guard write"
      else
        abort "unknown negative control mode: #{mode}"
      end
    end

    private def self.close_f32?(a : Float32, b : Float32, rtol : Float32 = 1e-4_f32, atol : Float32 = 1e-5_f32) : Bool
      return true if a == b
      return false if a.nan? || b.nan?
      scale = b.abs > 1.0_f32 ? b.abs : 1.0_f32
      (a - b).abs <= atol + rtol * scale
    end

    private def self.close_f64?(a : Float64, b : Float64, rtol : Float64 = 1e-11_f64, atol : Float64 = 1e-12_f64) : Bool
      return true if a == b
      return false if a.nan? || b.nan?
      scale = b.abs > 1.0_f64 ? b.abs : 1.0_f64
      (a - b).abs <= atol + rtol * scale
    end

    private def self.slice_close_f32?(got : Slice(Float32), want : Slice(Float32), rtol : Float32 = 1e-4_f32, atol : Float32 = 1e-5_f32) : Bool
      return false unless got.size == want.size
      got.size.times do |i|
        return false unless close_f32?(got[i], want[i], rtol, atol)
      end
      true
    end

    private def self.slice_close_f64?(got : Slice(Float64), want : Slice(Float64), rtol : Float64 = 1e-11_f64, atol : Float64 = 1e-12_f64) : Bool
      return false unless got.size == want.size
      got.size.times do |i|
        return false unless close_f64?(got[i], want[i], rtol, atol)
      end
      true
    end

    private def self.make_f32(len : Int32, seed : Int32 = 0) : Slice(Float32)
      Slice(Float32).new(len) do |i|
        v = (((i * 37 + seed * 13 + 7) % 200) - 100).to_f32 * 0.03125_f32
        v == 0.0_f32 ? 0.125_f32 : v
      end
    end

    private def self.make_pos_f32(len : Int32) : Slice(Float32)
      Slice(Float32).new(len) do |i|
        0.25_f32 + ((i * 29 + 5) % 120).to_f32 * 0.0625_f32
      end
    end

    private def self.make_f64(len : Int32, seed : Int32 = 0) : Slice(Float64)
      Slice(Float64).new(len) do |i|
        v = (((i * 41 + seed * 17 + 11) % 200) - 100).to_f64 * 0.03125_f64
        v == 0.0_f64 ? 0.125_f64 : v
      end
    end

    private def self.make_bytes(len : Int32, seed : UInt32 = 0_u32) : Bytes
      Bytes.new(len) { |i| ((i.to_u32 &* 73_u32 &+ 19_u32 &+ seed) & 0xff_u32).to_u8 }
    end

    private def self.make_u64s(len : Int32, seed : UInt64 = 0_u64) : Slice(UInt64)
      Slice(UInt64).new(len) { |i| (i.to_u64 &* 0x9e3779b97f4a7c15_u64) ^ (0x0123456789abcdef_u64 &+ seed) }
    end

    def self.run : Nil
      assertions = 0_i64
      arena_a = Arena.new(1)
      arena_b = Arena.new(1)
      arena_c = Arena.new(1)

      # `Auto` and every explicit backend this CPU/OS accepts, in tier order
      # (docs/PLAN.md D7; specs use `explicit_backends` from spec-helper).
      backends = [SIMD::Backend::Auto] + [
        SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::SSE41,
        SIMD::Backend::AVX2, SIMD::Backend::AVX512, SIMD::Backend::NEON, SIMD::Backend::SVE,
      ].select { |b| SIMD::CPU.supported?(b) }

      lengths = (0..68).to_a + [127, 128, 129, 257]
      complex_lengths = (0..68).step(2).to_a + [128, 130, 256]
      extra = 19
      f32_canary = -9876.5_f32
      f64_canary = -9876.5_f64
      u16_canary = 0xa55a_u16

      # --- FP16 and BF16 ---
      lengths.each do |len|
        ref_f32_a = make_f32(len, 1)
        ref_f32_b = make_f32(len, 2)

        fp16_a = Slice(UInt16).new(len, 0_u16)
        fp16_b = Slice(UInt16).new(len, 0_u16)
        SIMD::FP16.from_f32(fp16_a, ref_f32_a, backend: SIMD::Backend::Scalar)
        SIMD::FP16.from_f32(fp16_b, ref_f32_b, backend: SIMD::Backend::Scalar)
        want_fp16_to_f32 = Slice(Float32).new(len, 0.0_f32)
        SIMD::FP16.to_f32(want_fp16_to_f32, fp16_a, backend: SIMD::Backend::Scalar)
        want_fp16_dot = SIMD::FP16.dot_f32(fp16_a, fp16_b, backend: SIMD::Backend::Scalar)
        want_fp16_l2 = SIMD::FP16.l2_squared_f32(fp16_a, fp16_b, backend: SIMD::Backend::Scalar)
        fp16_c = Slice(UInt16).new(len) { |i| i.even? ? 0x0001_u16 : 0x8001_u16 }
        want_fp16_fma = Slice(UInt16).new(len)
        SIMD::FP16.fma(want_fp16_fma, fp16_a, fp16_b, fp16_c, backend: SIMD::Backend::Scalar)

        bf16_a = Slice(UInt16).new(len, 0_u16)
        bf16_b = Slice(UInt16).new(len, 0_u16)
        SIMD::BF16.from_f32(bf16_a, ref_f32_a, backend: SIMD::Backend::Scalar)
        SIMD::BF16.from_f32(bf16_b, ref_f32_b, backend: SIMD::Backend::Scalar)
        want_bf16_to_f32 = Slice(Float32).new(len, 0.0_f32)
        SIMD::BF16.to_f32(want_bf16_to_f32, bf16_a, backend: SIMD::Backend::Scalar)
        want_bf16_dot = SIMD::BF16.dot_f32(bf16_a, bf16_b, backend: SIMD::Backend::Scalar)
        want_bf16_l2 = SIMD::BF16.l2_squared_f32(bf16_a, bf16_b, backend: SIMD::Backend::Scalar)

        {:left, :right}.each do |edge|
          # FP16
          g_f32_in = arena_a.slice(Float32, len, edge)
          len.times { |i| g_f32_in[i] = ref_f32_a[i] }
          g_h_a = arena_a.slice(UInt16, len, edge)
          g_h_b = arena_b.slice(UInt16, len, edge)

          backends.each do |backend|
            # FP16.from_f32 tight-fit + canary tail
            g_f32_src = arena_a.slice(Float32, len, edge)
            len.times { |i| g_f32_src[i] = ref_f32_a[i] }
            g_h_dst = arena_c.slice(UInt16, len, edge)
            len.times { |i| g_h_dst[i] = u16_canary }
            SIMD::FP16.from_f32(g_h_dst, g_f32_src, backend: backend)
            raise "FP16.from_f32 mismatch n=#{len} #{edge} #{backend}" unless g_h_dst == fp16_a
            assertions += 1

            g_h_wide = arena_c.slice(UInt16, len + extra, :left)
            (len + extra).times { |i| g_h_wide[i] = u16_canary }
            SIMD::FP16.from_f32(g_h_wide[0, len], g_f32_src, backend: backend)
            raise "FP16.from_f32 wide mismatch n=#{len} #{edge} #{backend}" unless g_h_wide[0, len] == fp16_a
            extra.times { |j| raise "FP16.from_f32 canary clobbered n=#{len} #{backend}" unless g_h_wide[len + j] == u16_canary }
            assertions += 1

            # FP16.to_f32 tight-fit + canary tail
            len.times { |i| g_h_a[i] = fp16_a[i] }
            g_f32_dst = arena_c.slice(Float32, len, edge)
            len.times { |i| g_f32_dst[i] = f32_canary }
            SIMD::FP16.to_f32(g_f32_dst, g_h_a, backend: backend)
            raise "FP16.to_f32 mismatch n=#{len} #{edge} #{backend}" unless g_f32_dst == want_fp16_to_f32
            assertions += 1

            g_f32_wide = arena_c.slice(Float32, len + extra, :left)
            (len + extra).times { |i| g_f32_wide[i] = f32_canary }
            SIMD::FP16.to_f32(g_f32_wide[0, len], g_h_a, backend: backend)
            raise "FP16.to_f32 wide mismatch n=#{len} #{edge} #{backend}" unless g_f32_wide[0, len] == want_fp16_to_f32
            extra.times { |j| raise "FP16.to_f32 canary clobbered n=#{len} #{backend}" unless g_f32_wide[len + j] == f32_canary }
            assertions += 1

            # FP16.dot_f32 and l2_squared_f32
            len.times { |i| g_h_b[i] = fp16_b[i] }
            got_dot = SIMD::FP16.dot_f32(g_h_a, g_h_b, backend: backend)
            raise "FP16.dot_f32 mismatch n=#{len} #{edge} #{backend}: got=#{got_dot} want=#{want_fp16_dot}" unless close_f32?(got_dot, want_fp16_dot, 5e-4_f32, 1e-4_f32)
            assertions += 1

            got_l2 = SIMD::FP16.l2_squared_f32(g_h_a, g_h_b, backend: backend)
            raise "FP16.l2_squared_f32 mismatch n=#{len} #{edge} #{backend}: got=#{got_l2} want=#{want_fp16_l2}" unless close_f32?(got_l2, want_fp16_l2, 5e-4_f32, 1e-4_f32)
            assertions += 1

            # Make the addend and output share the third guard arena.
            g_h_dst.copy_from(fp16_c)
            SIMD::FP16.fma(g_h_dst, g_h_a, g_h_b, g_h_dst, backend: backend)
            raise "FP16.fma mismatch n=#{len} #{edge} #{backend}" unless g_h_dst == want_fp16_fma
            assertions += 1

            g_h_wide.fill(u16_canary)
            addend = g_h_wide[0, len]
            addend.copy_from(fp16_c)
            SIMD::FP16.fma(addend, g_h_a, g_h_b, addend, backend: backend)
            raise "FP16.fma wide mismatch n=#{len} #{edge} #{backend}" unless addend == want_fp16_fma
            extra.times { |j| raise "FP16.fma canary clobbered n=#{len} #{backend}" unless g_h_wide[len + j] == u16_canary }
            assertions += 1

            # BF16.from_f32 tight-fit + canary tail
            len.times { |i| g_f32_src[i] = ref_f32_a[i] }
            len.times { |i| g_h_dst[i] = u16_canary }
            SIMD::BF16.from_f32(g_h_dst, g_f32_src, backend: backend)
            raise "BF16.from_f32 mismatch n=#{len} #{edge} #{backend}" unless g_h_dst == bf16_a
            assertions += 1

            (len + extra).times { |i| g_h_wide[i] = u16_canary }
            SIMD::BF16.from_f32(g_h_wide[0, len], g_f32_src, backend: backend)
            raise "BF16.from_f32 wide mismatch n=#{len} #{edge} #{backend}" unless g_h_wide[0, len] == bf16_a
            extra.times { |j| raise "BF16.from_f32 canary clobbered n=#{len} #{backend}" unless g_h_wide[len + j] == u16_canary }
            assertions += 1

            # BF16.to_f32 tight-fit + canary tail
            len.times { |i| g_h_a[i] = bf16_a[i] }
            len.times { |i| g_f32_dst[i] = f32_canary }
            SIMD::BF16.to_f32(g_f32_dst, g_h_a, backend: backend)
            raise "BF16.to_f32 mismatch n=#{len} #{edge} #{backend}" unless g_f32_dst == want_bf16_to_f32
            assertions += 1

            (len + extra).times { |i| g_f32_wide[i] = f32_canary }
            SIMD::BF16.to_f32(g_f32_wide[0, len], g_h_a, backend: backend)
            raise "BF16.to_f32 wide mismatch n=#{len} #{edge} #{backend}" unless g_f32_wide[0, len] == want_bf16_to_f32
            extra.times { |j| raise "BF16.to_f32 canary clobbered n=#{len} #{backend}" unless g_f32_wide[len + j] == f32_canary }
            assertions += 1

            # BF16.dot_f32 and l2_squared_f32
            len.times { |i| g_h_b[i] = bf16_b[i] }
            got_bdot = SIMD::BF16.dot_f32(g_h_a, g_h_b, backend: backend)
            raise "BF16.dot_f32 mismatch n=#{len} #{edge} #{backend}: got=#{got_bdot} want=#{want_bf16_dot}" unless close_f32?(got_bdot, want_bf16_dot, 5e-4_f32, 1e-4_f32)
            assertions += 1

            got_bl2 = SIMD::BF16.l2_squared_f32(g_h_a, g_h_b, backend: backend)
            raise "BF16.l2_squared_f32 mismatch n=#{len} #{edge} #{backend}: got=#{got_bl2} want=#{want_bf16_l2}" unless close_f32?(got_bl2, want_bf16_l2, 5e-4_f32, 1e-4_f32)
            assertions += 1
          end
        end
      end

      # --- SIMD::Mathematics (out-of-place, in-place, 3-arena sincos, canary tails) ---
      lengths.each do |len|
        src_signed = make_f32(len, 3)
        src_pos = make_pos_f32(len)

        want_exp = Slice(Float32).new(len, 0.0_f32)
        want_log = Slice(Float32).new(len, 0.0_f32)
        want_sin = Slice(Float32).new(len, 0.0_f32)
        want_cos = Slice(Float32).new(len, 0.0_f32)
        want_tanh = Slice(Float32).new(len, 0.0_f32)
        want_sig = Slice(Float32).new(len, 0.0_f32)

        SIMD::Mathematics.exp_f32(want_exp, src_signed, backend: SIMD::Backend::Scalar)
        SIMD::Mathematics.log_f32(want_log, src_pos, backend: SIMD::Backend::Scalar)
        SIMD::Mathematics.sin_f32(want_sin, src_signed, backend: SIMD::Backend::Scalar)
        SIMD::Mathematics.cos_f32(want_cos, src_signed, backend: SIMD::Backend::Scalar)
        SIMD::Mathematics.tanh_f32(want_tanh, src_signed, backend: SIMD::Backend::Scalar)
        SIMD::Mathematics.sigmoid_f32(want_sig, src_signed, backend: SIMD::Backend::Scalar)

        {:left, :right}.each do |edge|
          g_src = arena_a.slice(Float32, len, edge)
          g_sin = arena_b.slice(Float32, len, edge)
          g_dst = arena_c.slice(Float32, len, edge)
          g_wide = arena_c.slice(Float32, len + extra, :left)

          backends.each do |backend|
            # exp_f32 (out-of-place, canary tail, in-place)
            len.times { |i| g_src[i] = src_signed[i]; g_dst[i] = f32_canary }
            SIMD::Mathematics.exp_f32(g_dst, g_src, backend: backend)
            raise "exp_f32 mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_dst, want_exp)
            assertions += 1

            (len + extra).times { |i| g_wide[i] = f32_canary }
            SIMD::Mathematics.exp_f32(g_wide[0, len], g_src, backend: backend)
            extra.times { |j| raise "exp_f32 canary clobbered n=#{len} #{backend}" unless g_wide[len + j] == f32_canary }
            assertions += 1

            len.times { |i| g_dst[i] = src_signed[i] }
            SIMD::Mathematics.exp_f32(g_dst, g_dst, backend: backend)
            raise "exp_f32 inplace mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_dst, want_exp)
            assertions += 1

            # log_f32 (out-of-place, canary tail, in-place)
            len.times { |i| g_src[i] = src_pos[i]; g_dst[i] = f32_canary }
            SIMD::Mathematics.log_f32(g_dst, g_src, backend: backend)
            raise "log_f32 mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_dst, want_log)
            assertions += 1

            (len + extra).times { |i| g_wide[i] = f32_canary }
            SIMD::Mathematics.log_f32(g_wide[0, len], g_src, backend: backend)
            extra.times { |j| raise "log_f32 canary clobbered n=#{len} #{backend}" unless g_wide[len + j] == f32_canary }
            assertions += 1

            len.times { |i| g_dst[i] = src_pos[i] }
            SIMD::Mathematics.log_f32(g_dst, g_dst, backend: backend)
            raise "log_f32 inplace mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_dst, want_log)
            assertions += 1

            # sin_f32 (out-of-place, canary tail, in-place)
            len.times { |i| g_src[i] = src_signed[i]; g_dst[i] = f32_canary }
            SIMD::Mathematics.sin_f32(g_dst, g_src, backend: backend)
            raise "sin_f32 mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_dst, want_sin)
            assertions += 1

            (len + extra).times { |i| g_wide[i] = f32_canary }
            SIMD::Mathematics.sin_f32(g_wide[0, len], g_src, backend: backend)
            extra.times { |j| raise "sin_f32 canary clobbered n=#{len} #{backend}" unless g_wide[len + j] == f32_canary }
            assertions += 1

            len.times { |i| g_dst[i] = src_signed[i] }
            SIMD::Mathematics.sin_f32(g_dst, g_dst, backend: backend)
            raise "sin_f32 inplace mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_dst, want_sin)
            assertions += 1

            # cos_f32 (out-of-place, canary tail, in-place)
            len.times { |i| g_src[i] = src_signed[i]; g_dst[i] = f32_canary }
            SIMD::Mathematics.cos_f32(g_dst, g_src, backend: backend)
            raise "cos_f32 mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_dst, want_cos)
            assertions += 1

            (len + extra).times { |i| g_wide[i] = f32_canary }
            SIMD::Mathematics.cos_f32(g_wide[0, len], g_src, backend: backend)
            extra.times { |j| raise "cos_f32 canary clobbered n=#{len} #{backend}" unless g_wide[len + j] == f32_canary }
            assertions += 1

            len.times { |i| g_dst[i] = src_signed[i] }
            SIMD::Mathematics.cos_f32(g_dst, g_dst, backend: backend)
            raise "cos_f32 inplace mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_dst, want_cos)
            assertions += 1

            # sincos_f32 (3-arena out-of-place, canary tails, sin_dst == src, cos_dst == src)
            len.times { |i| g_src[i] = src_signed[i]; g_sin[i] = f32_canary; g_dst[i] = f32_canary }
            SIMD::Mathematics.sincos_f32(g_sin, g_dst, g_src, backend: backend)
            raise "sincos_f32 sin mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_sin, want_sin)
            raise "sincos_f32 cos mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_dst, want_cos)
            assertions += 1

            g_sin_wide = arena_b.slice(Float32, len + extra, :left)
            (len + extra).times { |i| g_sin_wide[i] = f32_canary; g_wide[i] = f32_canary }
            SIMD::Mathematics.sincos_f32(g_sin_wide[0, len], g_wide[0, len], g_src, backend: backend)
            extra.times do |j|
              raise "sincos_f32 sin canary clobbered n=#{len} #{backend}" unless g_sin_wide[len + j] == f32_canary
              raise "sincos_f32 cos canary clobbered n=#{len} #{backend}" unless g_wide[len + j] == f32_canary
            end
            assertions += 1

            # sin_dst == src
            len.times { |i| g_src[i] = src_signed[i]; g_dst[i] = f32_canary }
            SIMD::Mathematics.sincos_f32(g_src, g_dst, g_src, backend: backend)
            raise "sincos_f32 inplace sin==src mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_src, want_sin) && slice_close_f32?(g_dst, want_cos)
            assertions += 1

            # cos_dst == src
            len.times { |i| g_src[i] = src_signed[i]; g_sin[i] = f32_canary }
            SIMD::Mathematics.sincos_f32(g_sin, g_src, g_src, backend: backend)
            raise "sincos_f32 inplace cos==src mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_sin, want_sin) && slice_close_f32?(g_src, want_cos)
            assertions += 1

            # tanh_f32 (out-of-place, canary tail, in-place)
            len.times { |i| g_src[i] = src_signed[i]; g_dst[i] = f32_canary }
            SIMD::Mathematics.tanh_f32(g_dst, g_src, backend: backend)
            raise "tanh_f32 mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_dst, want_tanh)
            assertions += 1

            (len + extra).times { |i| g_wide[i] = f32_canary }
            SIMD::Mathematics.tanh_f32(g_wide[0, len], g_src, backend: backend)
            extra.times { |j| raise "tanh_f32 canary clobbered n=#{len} #{backend}" unless g_wide[len + j] == f32_canary }
            assertions += 1

            len.times { |i| g_dst[i] = src_signed[i] }
            SIMD::Mathematics.tanh_f32(g_dst, g_dst, backend: backend)
            raise "tanh_f32 inplace mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_dst, want_tanh)
            assertions += 1

            # sigmoid_f32 (out-of-place, canary tail, in-place)
            len.times { |i| g_src[i] = src_signed[i]; g_dst[i] = f32_canary }
            SIMD::Mathematics.sigmoid_f32(g_dst, g_src, backend: backend)
            raise "sigmoid_f32 mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_dst, want_sig)
            assertions += 1

            (len + extra).times { |i| g_wide[i] = f32_canary }
            SIMD::Mathematics.sigmoid_f32(g_wide[0, len], g_src, backend: backend)
            extra.times { |j| raise "sigmoid_f32 canary clobbered n=#{len} #{backend}" unless g_wide[len + j] == f32_canary }
            assertions += 1

            len.times { |i| g_dst[i] = src_signed[i] }
            SIMD::Mathematics.sigmoid_f32(g_dst, g_dst, backend: backend)
            raise "sigmoid_f32 inplace mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(g_dst, want_sig)
            assertions += 1
          end
        end
      end

      # --- Bit and byte distances ---
      lengths.each do |len|
        bytes_a = make_bytes(len, 11_u32)
        bytes_b = make_bytes(len, 47_u32)
        want_hb = SIMD.hamming_bits(bytes_a, bytes_b, backend: SIMD::Backend::Scalar)
        want_hbytes = SIMD.hamming_bytes(bytes_a, bytes_b, backend: SIMD::Backend::Scalar)
        want_jac_b = SIMD.jaccard_bits(bytes_a, bytes_b, backend: SIMD::Backend::Scalar)
        want_tan_b = SIMD.tanimoto_distance_bits(bytes_a, bytes_b, backend: SIMD::Backend::Scalar)

        u64_a = make_u64s(len, 1_u64)
        u64_b = make_u64s(len, 99_u64)
        want_hb_u64 = SIMD.hamming_bits(u64_a, u64_b, backend: SIMD::Backend::Scalar)
        want_jac_u64 = SIMD.jaccard_bits(u64_a, u64_b, backend: SIMD::Backend::Scalar)
        want_tan_u64 = SIMD.tanimoto_distance_bits(u64_a, u64_b, backend: SIMD::Backend::Scalar)

        {:left, :right}.each do |edge|
          ga_b = arena_a.slice(UInt8, len, edge)
          gb_b = arena_b.slice(UInt8, len, edge)
          len.times { |i| ga_b[i] = bytes_a[i]; gb_b[i] = bytes_b[i] }

          backends.each do |backend|
            raise "hamming_bits(Bytes) mismatch n=#{len} #{edge} #{backend}" unless SIMD.hamming_bits(ga_b, gb_b, backend: backend) == want_hb
            raise "hamming_bytes mismatch n=#{len} #{edge} #{backend}" unless SIMD.hamming_bytes(ga_b, gb_b, backend: backend) == want_hbytes
            raise "jaccard_bits(Bytes) mismatch n=#{len} #{edge} #{backend}" unless SIMD.jaccard_bits(ga_b, gb_b, backend: backend) == want_jac_b
            raise "tanimoto_distance_bits(Bytes) mismatch n=#{len} #{edge} #{backend}" unless SIMD.tanimoto_distance_bits(ga_b, gb_b, backend: backend) == want_tan_b
            assertions += 4
          end

          ga_u = arena_a.slice(UInt64, len, edge)
          gb_u = arena_b.slice(UInt64, len, edge)
          len.times { |i| ga_u[i] = u64_a[i]; gb_u[i] = u64_b[i] }

          backends.each do |backend|
            raise "hamming_bits(UInt64) mismatch n=#{len} #{edge} #{backend}" unless SIMD.hamming_bits(ga_u, gb_u, backend: backend) == want_hb_u64
            raise "jaccard_bits(UInt64) mismatch n=#{len} #{edge} #{backend}" unless SIMD.jaccard_bits(ga_u, gb_u, backend: backend) == want_jac_u64
            raise "tanimoto_distance_bits(UInt64) mismatch n=#{len} #{edge} #{backend}" unless SIMD.tanimoto_distance_bits(ga_u, gb_u, backend: backend) == want_tan_u64
            assertions += 3
          end
        end
      end

      # --- SIMD::Complex (3-arena out-of-place, in-place dst==a / dst==b / dst==a==b, canary tails) ---
      complex_lengths.each do |len|
        pairs = len // 2
        a32 = make_f32(len, 5)
        b32 = make_f32(len, 9)
        want_mul32 = Slice(Float32).new(len, 0.0_f32)
        want_mulc32 = Slice(Float32).new(len, 0.0_f32)
        want_sq32 = Slice(Float32).new(len, 0.0_f32)
        want_sqc32 = Slice(Float32).new(len, 0.0_f32)
        want_mag32 = Slice(Float32).new(pairs, 0.0_f32)

        SIMD::Complex.mul_f32(want_mul32, a32, b32, backend: SIMD::Backend::Scalar)
        SIMD::Complex.mul_conj_f32(want_mulc32, a32, b32, backend: SIMD::Backend::Scalar)
        SIMD::Complex.mul_f32(want_sq32, a32, a32, backend: SIMD::Backend::Scalar)
        SIMD::Complex.mul_conj_f32(want_sqc32, a32, a32, backend: SIMD::Backend::Scalar)
        SIMD::Complex.magnitude_sq_f32(want_mag32, a32, backend: SIMD::Backend::Scalar)

        a64 = make_f64(len, 5)
        b64 = make_f64(len, 9)
        want_mul64 = Slice(Float64).new(len, 0.0_f64)
        want_mulc64 = Slice(Float64).new(len, 0.0_f64)
        want_sq64 = Slice(Float64).new(len, 0.0_f64)
        want_sqc64 = Slice(Float64).new(len, 0.0_f64)
        want_mag64 = Slice(Float64).new(pairs, 0.0_f64)

        SIMD::Complex.mul_f64(want_mul64, a64, b64, backend: SIMD::Backend::Scalar)
        SIMD::Complex.mul_conj_f64(want_mulc64, a64, b64, backend: SIMD::Backend::Scalar)
        SIMD::Complex.mul_f64(want_sq64, a64, a64, backend: SIMD::Backend::Scalar)
        SIMD::Complex.mul_conj_f64(want_sqc64, a64, a64, backend: SIMD::Backend::Scalar)
        SIMD::Complex.magnitude_sq_f64(want_mag64, a64, backend: SIMD::Backend::Scalar)

        {:left, :right}.each do |edge|
          ga32 = arena_a.slice(Float32, len, edge)
          gb32 = arena_b.slice(Float32, len, edge)
          gc32 = arena_c.slice(Float32, len, edge)
          gc32_wide = arena_c.slice(Float32, len + extra, :left)
          gmag32 = arena_c.slice(Float32, pairs, edge)
          gmag32_wide = arena_c.slice(Float32, pairs + extra, :left)

          backends.each do |backend|
            # mul_f32: 3-arena, canary, dst==a, dst==b, dst==a==b
            len.times { |i| ga32[i] = a32[i]; gb32[i] = b32[i]; gc32[i] = f32_canary }
            SIMD::Complex.mul_f32(gc32, ga32, gb32, backend: backend)
            raise "Complex.mul_f32 mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(gc32, want_mul32)
            assertions += 1

            (len + extra).times { |i| gc32_wide[i] = f32_canary }
            SIMD::Complex.mul_f32(gc32_wide[0, len], ga32, gb32, backend: backend)
            extra.times { |j| raise "Complex.mul_f32 canary clobbered n=#{len} #{backend}" unless gc32_wide[len + j] == f32_canary }
            assertions += 1

            len.times { |i| gc32[i] = a32[i]; gb32[i] = b32[i] }
            SIMD::Complex.mul_f32(gc32, gc32, gb32, backend: backend)
            raise "Complex.mul_f32 dst==a mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(gc32, want_mul32)
            assertions += 1

            len.times { |i| ga32[i] = a32[i]; gc32[i] = b32[i] }
            SIMD::Complex.mul_f32(gc32, ga32, gc32, backend: backend)
            raise "Complex.mul_f32 dst==b mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(gc32, want_mul32)
            assertions += 1

            len.times { |i| gc32[i] = a32[i] }
            SIMD::Complex.mul_f32(gc32, gc32, gc32, backend: backend)
            raise "Complex.mul_f32 dst==a==b mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(gc32, want_sq32)
            assertions += 1

            # mul_conj_f32: 3-arena, canary, dst==a, dst==b, dst==a==b
            len.times { |i| ga32[i] = a32[i]; gb32[i] = b32[i]; gc32[i] = f32_canary }
            SIMD::Complex.mul_conj_f32(gc32, ga32, gb32, backend: backend)
            raise "Complex.mul_conj_f32 mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(gc32, want_mulc32)
            assertions += 1

            (len + extra).times { |i| gc32_wide[i] = f32_canary }
            SIMD::Complex.mul_conj_f32(gc32_wide[0, len], ga32, gb32, backend: backend)
            extra.times { |j| raise "Complex.mul_conj_f32 canary clobbered n=#{len} #{backend}" unless gc32_wide[len + j] == f32_canary }
            assertions += 1

            len.times { |i| gc32[i] = a32[i]; gb32[i] = b32[i] }
            SIMD::Complex.mul_conj_f32(gc32, gc32, gb32, backend: backend)
            raise "Complex.mul_conj_f32 dst==a mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(gc32, want_mulc32)
            assertions += 1

            len.times { |i| ga32[i] = a32[i]; gc32[i] = b32[i] }
            SIMD::Complex.mul_conj_f32(gc32, ga32, gc32, backend: backend)
            raise "Complex.mul_conj_f32 dst==b mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(gc32, want_mulc32)
            assertions += 1

            len.times { |i| gc32[i] = a32[i] }
            SIMD::Complex.mul_conj_f32(gc32, gc32, gc32, backend: backend)
            raise "Complex.mul_conj_f32 dst==a==b mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(gc32, want_sqc32)
            assertions += 1

            # magnitude_sq_f32: tight-fit + canary tail
            len.times { |i| ga32[i] = a32[i] }
            pairs.times { |i| gmag32[i] = f32_canary }
            SIMD::Complex.magnitude_sq_f32(gmag32, ga32, backend: backend)
            raise "Complex.magnitude_sq_f32 mismatch n=#{len} #{edge} #{backend}" unless slice_close_f32?(gmag32, want_mag32)
            assertions += 1

            (pairs + extra).times { |i| gmag32_wide[i] = f32_canary }
            SIMD::Complex.magnitude_sq_f32(gmag32_wide[0, pairs], ga32, backend: backend)
            extra.times { |j| raise "Complex.magnitude_sq_f32 canary clobbered n=#{len} #{backend}" unless gmag32_wide[pairs + j] == f32_canary }
            assertions += 1
          end

          ga64 = arena_a.slice(Float64, len, edge)
          gb64 = arena_b.slice(Float64, len, edge)
          gc64 = arena_c.slice(Float64, len, edge)
          gc64_wide = arena_c.slice(Float64, len + extra, :left)
          gmag64 = arena_c.slice(Float64, pairs, edge)
          gmag64_wide = arena_c.slice(Float64, pairs + extra, :left)

          backends.each do |backend|
            # mul_f64: 3-arena, canary, dst==a, dst==b, dst==a==b
            len.times { |i| ga64[i] = a64[i]; gb64[i] = b64[i]; gc64[i] = f64_canary }
            SIMD::Complex.mul_f64(gc64, ga64, gb64, backend: backend)
            raise "Complex.mul_f64 mismatch n=#{len} #{edge} #{backend}" unless slice_close_f64?(gc64, want_mul64)
            assertions += 1

            (len + extra).times { |i| gc64_wide[i] = f64_canary }
            SIMD::Complex.mul_f64(gc64_wide[0, len], ga64, gb64, backend: backend)
            extra.times { |j| raise "Complex.mul_f64 canary clobbered n=#{len} #{backend}" unless gc64_wide[len + j] == f64_canary }
            assertions += 1

            len.times { |i| gc64[i] = a64[i]; gb64[i] = b64[i] }
            SIMD::Complex.mul_f64(gc64, gc64, gb64, backend: backend)
            raise "Complex.mul_f64 dst==a mismatch n=#{len} #{edge} #{backend}" unless slice_close_f64?(gc64, want_mul64)
            assertions += 1

            len.times { |i| ga64[i] = a64[i]; gc64[i] = b64[i] }
            SIMD::Complex.mul_f64(gc64, ga64, gc64, backend: backend)
            raise "Complex.mul_f64 dst==b mismatch n=#{len} #{edge} #{backend}" unless slice_close_f64?(gc64, want_mul64)
            assertions += 1

            len.times { |i| gc64[i] = a64[i] }
            SIMD::Complex.mul_f64(gc64, gc64, gc64, backend: backend)
            raise "Complex.mul_f64 dst==a==b mismatch n=#{len} #{edge} #{backend}" unless slice_close_f64?(gc64, want_sq64)
            assertions += 1

            # mul_conj_f64: 3-arena, canary, dst==a, dst==b, dst==a==b
            len.times { |i| ga64[i] = a64[i]; gb64[i] = b64[i]; gc64[i] = f64_canary }
            SIMD::Complex.mul_conj_f64(gc64, ga64, gb64, backend: backend)
            raise "Complex.mul_conj_f64 mismatch n=#{len} #{edge} #{backend}" unless slice_close_f64?(gc64, want_mulc64)
            assertions += 1

            (len + extra).times { |i| gc64_wide[i] = f64_canary }
            SIMD::Complex.mul_conj_f64(gc64_wide[0, len], ga64, gb64, backend: backend)
            extra.times { |j| raise "Complex.mul_conj_f64 canary clobbered n=#{len} #{backend}" unless gc64_wide[len + j] == f64_canary }
            assertions += 1

            len.times { |i| gc64[i] = a64[i]; gb64[i] = b64[i] }
            SIMD::Complex.mul_conj_f64(gc64, gc64, gb64, backend: backend)
            raise "Complex.mul_conj_f64 dst==a mismatch n=#{len} #{edge} #{backend}" unless slice_close_f64?(gc64, want_mulc64)
            assertions += 1

            len.times { |i| ga64[i] = a64[i]; gc64[i] = b64[i] }
            SIMD::Complex.mul_conj_f64(gc64, ga64, gc64, backend: backend)
            raise "Complex.mul_conj_f64 dst==b mismatch n=#{len} #{edge} #{backend}" unless slice_close_f64?(gc64, want_mulc64)
            assertions += 1

            len.times { |i| gc64[i] = a64[i] }
            SIMD::Complex.mul_conj_f64(gc64, gc64, gc64, backend: backend)
            raise "Complex.mul_conj_f64 dst==a==b mismatch n=#{len} #{edge} #{backend}" unless slice_close_f64?(gc64, want_sqc64)
            assertions += 1

            # magnitude_sq_f64: tight-fit + canary tail
            len.times { |i| ga64[i] = a64[i] }
            pairs.times { |i| gmag64[i] = f64_canary }
            SIMD::Complex.magnitude_sq_f64(gmag64, ga64, backend: backend)
            raise "Complex.magnitude_sq_f64 mismatch n=#{len} #{edge} #{backend}" unless slice_close_f64?(gmag64, want_mag64)
            assertions += 1

            (pairs + extra).times { |i| gmag64_wide[i] = f64_canary }
            SIMD::Complex.magnitude_sq_f64(gmag64_wide[0, pairs], ga64, backend: backend)
            extra.times { |j| raise "Complex.magnitude_sq_f64 canary clobbered n=#{len} #{backend}" unless gmag64_wide[pairs + j] == f64_canary }
            assertions += 1
          end
        end
      end

      # --- SIMD::Quantization dot products ---
      # Every length to 136 puts each partial 64-byte block alone and after
      # one full block. The AVX512-VNNI dot products load a whole 64-byte
      # block under a byte mask there, so at the :right edge the bytes masked
      # off lie in the protected page; on AArch64 the tail block overlaps the
      # summed bytes instead and must end at the slice's end.
      quant_lengths = (0..136).to_a + [191, 192, 193, 255, 256, 257, 1000]
      quant_lengths.each do |len|
        ref_u8 = Slice(UInt8).new(len) { |i| (i &* 73 &+ 19).to_u8! }
        ref_a = Slice(Int8).new(len) { |i| (i &* 151 &+ 7).to_i8! }
        ref_b = Slice(Int8).new(len) { |i| (i &* 29 &+ 101).to_i8! }
        want_u8i8 = SIMD::Quantization.dot_u8_i8(ref_u8, ref_b, backend: SIMD::Backend::Scalar)
        want_i8i8 = SIMD::Quantization.dot_i8_i8(ref_a, ref_b, backend: SIMD::Backend::Scalar)

        {:left, :right}.each do |edge|
          g_u8 = arena_a.slice(UInt8, len, edge)
          g_a = arena_b.slice(Int8, len, edge)
          g_b = arena_c.slice(Int8, len, edge)
          ref_u8.copy_to(g_u8)
          ref_a.copy_to(g_a)
          ref_b.copy_to(g_b)

          backends.each do |backend|
            got = SIMD::Quantization.dot_u8_i8(g_u8, g_b, backend: backend)
            raise "Quantization.dot_u8_i8 mismatch n=#{len} #{edge} #{backend}: got=#{got} want=#{want_u8i8}" unless got == want_u8i8
            assertions += 1

            got = SIMD::Quantization.dot_i8_i8(g_a, g_b, backend: backend)
            raise "Quantization.dot_i8_i8 mismatch n=#{len} #{edge} #{backend}: got=#{got} want=#{want_i8i8}" unless got == want_i8i8
            assertions += 1
          end
        end
      end

      # gemv_u8_i8_i32 over five rows (the 4-row kernel, then one row), with
      # A, x and y each against a protected page: at the :right edge the last
      # row's masked block reaches into it.
      gemv_rows = 5
      (quant_lengths - [1000]).each do |k|
        ref_a = Slice(UInt8).new(gemv_rows * k) { |i| (i &* 73 &+ 19).to_u8! }
        ref_x = Slice(Int8).new(k) { |i| (i &* 29 &+ 101).to_i8! }
        want = Slice(Int32).new(gemv_rows, 0_i32)
        SIMD::Quantization.gemv_u8_i8_i32(want, ref_a, ref_x, gemv_rows, k, backend: SIMD::Backend::Scalar)

        {:left, :right}.each do |edge|
          g_a = arena_a.slice(UInt8, gemv_rows * k, edge)
          g_x = arena_b.slice(Int8, k, edge)
          g_y = arena_c.slice(Int32, gemv_rows, edge)
          ref_a.copy_to(g_a)
          ref_x.copy_to(g_x)

          backends.each do |backend|
            g_y.fill(-1)
            SIMD::Quantization.gemv_u8_i8_i32(g_y, g_a, g_x, gemv_rows, k, backend: backend)
            raise "Quantization.gemv_u8_i8_i32 mismatch k=#{k} #{edge} #{backend}: got=#{g_y.to_a} want=#{want.to_a}" unless g_y == want
            assertions += 1
          end
        end
      end

      puts "NUMERIC GUARD PASS: #{assertions} protected-memory assertions"
    ensure
      arena_a.try &.release
      arena_b.try &.release
      arena_c.try &.release
    end
  end

  if ARGV == ["--negative-read"]
    Guard::Numeric.must_fault(:read)
  elsif ARGV == ["--negative-left"]
    Guard::Numeric.must_fault(:left)
  elsif ARGV == ["--negative-write"]
    Guard::Numeric.must_fault(:write)
  elsif ARGV.empty?
    Guard::Numeric.run
  else
    abort "Usage: numeric-guard-pages [--negative-read | --negative-left | --negative-write]"
  end
{% else %}
  abort "Track 4 guarded memory checks require Linux on x86-64 or AArch64"
{% end %}
