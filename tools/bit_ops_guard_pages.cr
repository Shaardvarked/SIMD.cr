# Protected-page checks of compress/expand and the generated bit-op kernels:
#   - SIMD.compress and SIMD.expand across all 10 element types (UInt8..Float64),
#     tight-fit dst/src/mask abutting PROT_NONE on both :left and :right edges,
#     plus over-sized dst canary checks (no read past the input's end, no write
#     past the selected elements).
#   - 64-bit integer (Int64/UInt64), lzcnt, tzcnt, shl_var and rotl_var
#     generated kernel families abutting PROT_NONE on :left and :right edges.
# Production code is Crystal and inline asm; this is a development-only runner.
require "c/sys/mman"
require "c/unistd"
require "../src/simd"
require "../src/simd/compiler"

{% if flag?(:linux) && flag?(:x86_64) %}
  module BitOpsGuardKernels
    SIMD::KernelCompiler.compile_family :i64_arith_between,
      params: {dst: Slice(Int64), input: Slice(Int64), src_b: Slice(Int64), lo: Int64, hi: Int64},
      element_type: Int64,
      masked_tail: 1 do
      a = load(:input)
      b = load(:src_b)
      m = between(a, :lo, :hi)
      p = mul_wrap(add_wrap(a, b), sub_wrap(a, b))
      store(:dst, choose(m, p, neg_wrap(a)))
    end

    SIMD::KernelCompiler.compile_family :u64_bitops_shifts,
      params: {dst: Slice(UInt64), input: Slice(UInt64), src_b: Slice(UInt64)},
      element_type: UInt64,
      masked_tail: 1 do
      a = load(:input)
      b = load(:src_b)
      s = shl_var(a, b)
      r = rotl_var(a, b)
      l = lzcnt(a)
      t = tzcnt(b)
      store(:dst, bit_xor(add_wrap(s, r), add_wrap(l, t)))
    end

    SIMD::KernelCompiler.compile_family :i64_min_reduce,
      params: {input: Slice(Int64)},
      element_type: Int64 do
      min_reduce(load(:input))
    end
  end

  module BitOpsGuard
    PAGE = LibC.sysconf(LibC::SC_PAGESIZE).to_i

    struct GuardArena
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
      arena = GuardArena.new(1)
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

    private def self.make_val(t : UInt8.class, i : Int32) : UInt8
      ((i * 37 + 13) & 0xff).to_u8
    end

    private def self.make_val(t : Int8.class, i : Int32) : Int8
      (((i * 37 + 13) & 0xff) - 128).to_i8
    end

    private def self.make_val(t : UInt16.class, i : Int32) : UInt16
      ((i * 1021 + 257) & 0xffff).to_u16
    end

    private def self.make_val(t : Int16.class, i : Int32) : Int16
      (((i * 1021 + 257) & 0xffff) - 32768).to_i16
    end

    private def self.make_val(t : UInt32.class, i : Int32) : UInt32
      (i.to_u32 &* 2654435761_u32) ^ 0x13579bdf_u32
    end

    private def self.make_val(t : Int32.class, i : Int32) : Int32
      ((i.to_u32 &* 2654435761_u32) ^ 0x13579bdf_u32).unsafe_as(Int32)
    end

    private def self.make_val(t : UInt64.class, i : Int32) : UInt64
      (i.to_u64 &* 0x9e3779b97f4a7c15_u64) ^ 0x0123456789abcdef_u64
    end

    private def self.make_val(t : Int64.class, i : Int32) : Int64
      ((i.to_u64 &* 0x9e3779b97f4a7c15_u64) ^ 0x0123456789abcdef_u64).unsafe_as(Int64)
    end

    private def self.make_val(t : Float32.class, i : Int32) : Float32
      ((i - 64) * 1.25_f32 + 0.125_f32)
    end

    private def self.make_val(t : Float64.class, i : Int32) : Float64
      ((i - 64) * 1.25_f64 + 0.0625_f64)
    end

    private def self.canary(t : UInt8.class) : UInt8
      0xa5_u8
    end

    private def self.canary(t : Int8.class) : Int8
      -91_i8
    end

    private def self.canary(t : UInt16.class) : UInt16
      0xa55a_u16
    end

    private def self.canary(t : Int16.class) : Int16
      -23206_i16
    end

    private def self.canary(t : UInt32.class) : UInt32
      0xdeadbeef_u32
    end

    private def self.canary(t : Int32.class) : Int32
      -559038737_i32
    end

    private def self.canary(t : UInt64.class) : UInt64
      0xdeadbeefcafebabe_u64
    end

    private def self.canary(t : Int64.class) : Int64
      -2401053088876216593_i64
    end

    private def self.canary(t : Float32.class) : Float32
      -12345.625_f32
    end

    private def self.canary(t : Float64.class) : Float64
      -987654321.125_f64
    end

    private def self.build_masks(len : Int32) : Array(Bytes)
      nbytes = (len + 7) // 8
      rem = len & 7
      tail_mask = rem == 0 ? 0xff_u8 : (0xff_u8 >> (8 - rem))

      make_pat = ->(b : UInt8) do
        m = Bytes.new(nbytes, b)
        m[nbytes - 1] &= tail_mask if nbytes > 0
        m
      end

      sparse_last = Bytes.new(nbytes, 0_u8)
      if len > 0
        idx = len - 1
        sparse_last[idx >> 3] |= (1_u8 << (idx & 7))
      end

      # Pseudo-random mask
      state = (len + 1).to_u64 &* 0x517cc1b727220a95_u64
      rand_m = Bytes.new(nbytes, 0_u8)
      nbytes.times do |i|
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        rand_m[i] = (state & 0xff_u64).to_u8
      end
      rand_m[nbytes - 1] &= tail_mask if nbytes > 0

      [
        make_pat.call(0x00_u8),
        make_pat.call(0xff_u8),
        make_pat.call(0xaa_u8),
        sparse_last,
        rand_m,
      ]
    end

    private def self.popcount_mask(mask : Bytes) : Int32
      total = 0
      mask.each { |b| total += b.popcount.to_i32 }
      total
    end

    def self.run : Nil
      assertions = 0_i64
      a_src = GuardArena.new(1)
      a_dst = GuardArena.new(1)
      a_mask = GuardArena.new(1)
      a_b = GuardArena.new(1)

      # `Auto` and every explicit backend this CPU/OS accepts, in tier order
      # (docs/PLAN.md D7; specs use `explicit_backends` from spec_helper).
      backends = [SIMD::Backend::Auto] + [
        SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::SSE41,
        SIMD::Backend::AVX2, SIMD::Backend::AVX512, SIMD::Backend::NEON, SIMD::Backend::SVE,
      ].select { |b| SIMD::CPU.supported?(b) }

      lengths = (0..131).to_a

      {% for elem_type in [UInt8, Int8, UInt16, Int16, UInt32, Int32, UInt64, Int64, Float32, Float64] %}
        cval = canary({{elem_type}})
        lengths.each do |len|
          masks = build_masks(len)
          masks.each do |raw_mask|
            selected = popcount_mask(raw_mask)

            # Reference outputs via Scalar
            ref_src = Slice({{elem_type}}).new(len) { |i| make_val({{elem_type}}, i) }
            ref_comp = Slice({{elem_type}}).new(selected, cval)
            w_ref = SIMD.compress(ref_comp, ref_src, raw_mask, backend: SIMD::Backend::Scalar)
            raise "scalar compress count mismatch" unless w_ref == selected

            ref_exp = Slice({{elem_type}}).new(len, cval)
            c_ref = SIMD.expand(ref_exp, ref_comp, raw_mask, backend: SIMD::Backend::Scalar)
            raise "scalar expand count mismatch" unless c_ref == selected

            {:left, :right}.each do |edge|
              g_src = a_src.slice({{elem_type}}, len, edge)
              len.times { |i| g_src[i] = ref_src[i] }

              g_mask = a_mask.slice(UInt8, raw_mask.size, edge)
              raw_mask.size.times { |i| g_mask[i] = raw_mask[i] }

              backends.each do |backend|
                # 1. Tight-fit compress: dst has exact size `selected` abutting PROT_NONE
                g_dst = a_dst.slice({{elem_type}}, selected, edge)
                selected.times { |i| g_dst[i] = cval }
                written = SIMD.compress(g_dst, g_src, g_mask, backend: backend)
                raise "compress count mismatch {{elem_type}} n=#{len} #{edge} #{backend}" unless written == selected
                raise "compress data mismatch {{elem_type}} n=#{len} #{edge} #{backend}" unless g_dst == ref_comp
                assertions += 1

                # 2. Over-sized dst abutting PROT_NONE; the canary tail past the selected
                # elements must stay untouched
                extra = 19
                wide_dst = a_dst.slice({{elem_type}}, selected + extra, edge)
                (selected + extra).times { |i| wide_dst[i] = cval }
                written2 = SIMD.compress(wide_dst, g_src, g_mask, backend: backend)
                raise "compress wide count mismatch {{elem_type}} n=#{len} #{edge} #{backend}" unless written2 == selected
                raise "compress wide data mismatch {{elem_type}} n=#{len} #{edge} #{backend}" unless wide_dst[0, selected] == ref_comp
                extra.times do |j|
                  unless wide_dst[selected + j] == cval
                    raise "compress clobbered tail canary at #{selected + j} ({{elem_type}} n=#{len} #{edge} #{backend})"
                  end
                end
                assertions += 1

                # 3. Tight-fit expand: src has exact size `selected`, dst has exact size `len`
                g_esrc = a_b.slice({{elem_type}}, selected, edge)
                selected.times { |i| g_esrc[i] = ref_comp[i] }
                g_edst = a_dst.slice({{elem_type}}, len, edge)
                len.times { |i| g_edst[i] = cval }
                consumed = SIMD.expand(g_edst, g_esrc, g_mask, backend: backend)
                raise "expand count mismatch {{elem_type}} n=#{len} #{edge} #{backend}" unless consumed == selected
                raise "expand data mismatch {{elem_type}} n=#{len} #{edge} #{backend}" unless g_edst == ref_exp
                assertions += 1

                # 4. In-place compress (src == dst) abutting PROT_NONE on :left and :right edges
                g_inplace = a_dst.slice({{elem_type}}, len, edge)
                len.times { |i| g_inplace[i] = ref_src[i] }
                written_ip = SIMD.compress(g_inplace, g_inplace, g_mask, backend: backend)
                raise "compress inplace count mismatch {{elem_type}} n=#{len} #{edge} #{backend}" unless written_ip == selected
                raise "compress inplace data mismatch {{elem_type}} n=#{len} #{edge} #{backend}" unless g_inplace[0, selected] == ref_comp
                (selected...len).each do |j|
                  unless g_inplace[j] == ref_src[j]
                    raise "compress inplace clobbered tail at #{j} ({{elem_type}} n=#{len} #{edge} #{backend})"
                  end
                end
                assertions += 1
              end
            end
          end
        end
      {% end %}

      # 4. 64-bit integer + lzcnt/tzcnt/variable-shift/rotate compiler kernel guard-page checks
      lengths.each do |len|
        i64_a = Slice(Int64).new(len) { |i| make_val(Int64, i) }
        i64_b = Slice(Int64).new(len) { |i| make_val(Int64, i + 7) }
        u64_a = Slice(UInt64).new(len) { |i| make_val(UInt64, i) }
        u64_b = Slice(UInt64).new(len) { |i| (i % 80).to_u64 }

        want_arith = Slice(Int64).new(len, 0_i64)
        BitOpsGuardKernels.i64_arith_between(want_arith, i64_a, i64_b, -1_000_000_000_000_i64, 1_000_000_000_000_i64, backend: SIMD::Backend::Scalar)

        want_bits = Slice(UInt64).new(len, 0_u64)
        BitOpsGuardKernels.u64_bitops_shifts(want_bits, u64_a, u64_b, backend: SIMD::Backend::Scalar)

        want_min = BitOpsGuardKernels.i64_min_reduce(i64_a, backend: SIMD::Backend::Scalar)

        {:left, :right}.each do |edge|
          ga_i64 = a_src.slice(Int64, len, edge)
          gb_i64 = a_b.slice(Int64, len, edge)
          len.times do |i|
            ga_i64[i] = i64_a[i]
            gb_i64[i] = i64_b[i]
          end

          backends.each_with_index do |backend, bidx|
            gd_i64 = a_dst.slice(Int64, len, edge)
            sentinel_i64 = canary(Int64) ^ (bidx.to_i64 &* 0x0101010101010101_i64)
            len.times { |i| gd_i64[i] = sentinel_i64 }
            BitOpsGuardKernels.i64_arith_between(gd_i64, ga_i64, gb_i64, -1_000_000_000_000_i64, 1_000_000_000_000_i64, backend: backend)
            raise "i64_arith_between mismatch n=#{len} #{edge} #{backend}" unless gd_i64 == want_arith
            assertions += 1

            got_min = BitOpsGuardKernels.i64_min_reduce(ga_i64, backend: backend)
            raise "i64_min_reduce mismatch n=#{len} #{edge} #{backend}" unless got_min == want_min
            assertions += 1
          end

          ga_u64 = a_src.slice(UInt64, len, edge)
          gb_u64 = a_b.slice(UInt64, len, edge)
          len.times do |i|
            ga_u64[i] = u64_a[i]
            gb_u64[i] = u64_b[i]
          end

          backends.each_with_index do |backend, bidx|
            gd_u64 = a_dst.slice(UInt64, len, edge)
            sentinel_u64 = canary(UInt64) ^ (bidx.to_u64 &* 0x0101010101010101_u64)
            len.times { |i| gd_u64[i] = sentinel_u64 }
            BitOpsGuardKernels.u64_bitops_shifts(gd_u64, ga_u64, gb_u64, backend: backend)
            raise "u64_bitops_shifts mismatch n=#{len} #{edge} #{backend}" unless gd_u64 == want_bits
            assertions += 1
          end
        end
      end

      puts "BIT OPS GUARD PASS: #{assertions} protected-memory assertions"
    ensure
      a_src.try &.release
      a_dst.try &.release
      a_mask.try &.release
      a_b.try &.release
    end
  end

  if ARGV == ["--negative-read"]
    BitOpsGuard.must_fault(:read)
  elsif ARGV == ["--negative-left"]
    BitOpsGuard.must_fault(:left)
  elsif ARGV == ["--negative-write"]
    BitOpsGuard.must_fault(:write)
  elsif ARGV.empty?
    BitOpsGuard.run
  else
    abort "Usage: bit_ops_guard_pages [--negative-read | --negative-left | --negative-write]"
  end
{% else %}
  abort "Track 2 guarded memory checks require Linux/x86-64"
{% end %}
