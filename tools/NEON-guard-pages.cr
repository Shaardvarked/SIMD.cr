# Native Linux AArch64 protected-memory contract test for generated NEON,
# the manual NEON kernels, and the SIMD::Quantization DotProd/I8MM and widening
# NEON kernels. Standalone executable: --negative-read must crash on PROT_NONE.
# It is not a runtime correctness test for x86 or Apple hosts.
require "../src/SIMD"
require "c/sys/mman"
require "c/unistd"
require "./probes/NEON-compiler/graphs"

{% if flag?(:linux) && flag?(:aarch64) %}
  require "../spec/support/masked-guards"
  require "../spec/support/mismatch-guards"

  module Guard::Search::Families
    SIMD::Kernel::Compiler.compile_family :guard_f32_fma,
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), scale: Float32},
      element_type: Float32,
      fuse_fma: true do
      store(:dst, mul_add_float(load(:input), load(:src_b), :scale))
    end

    SIMD::Kernel::Compiler.compile_family :guard_f64_to_i32_trunc,
      params: {dst: Slice(Int32), input: Slice(Float64)},
      element_type: Float64 do
      store_trunc(:dst, load(:input))
    end

    SIMD::Kernel::Compiler.compile_family :guard_packed_u8,
      params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8},
      element_type: UInt8 do
      store_packed(:dst, between(load(:input), :low, :high))
    end

    SIMD::Kernel::Compiler.compile_family :guard_dot_u8,
      params: {input: Bytes, src_b: Bytes},
      element_type: UInt8 do
      dot_widen(load(:input), load(:src_b))
    end

    SIMD::Kernel::Compiler.compile_family :guard_dot_u8_i8,
      params: {input: Bytes, src_b: Slice(Int8)},
      element_type: UInt8 do
      dot_widen(load(:input), load(:src_b))
    end
  end

  module NEON::Guards
    PAGE  = LibC.sysconf(LibC::SC_PAGESIZE).to_i
    SPACE = PAGE * 2
    TOTAL = SPACE + PAGE * 2
    SIZES = [0, 1, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 97, 127, 128, 129, 160, 161, 192, 193, 224, 255, 256, 257, 320, 1023, 1024, 1025, 2048]
    # Every length up to 80 covers the widening kernels below the 32-byte
    # (dot) and 24-column (gemv) DotProd/I8MM floors, each 16-byte
    # remainder count after one 64-byte iteration, and each 32/16/tail split
    # of the I8MM gemv micro-kernel; the rest add longer main loops.
    QUANT_SIZES = (0..80).to_a + [95, 96, 97, 111, 112, 113, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 2048]
    @@checks = 0_i64

    def self.checked(condition : Bool, context : String)
      raise "NEON native guard failure: #{context}" unless condition
      @@checks += 1
    end

    def self.mapped(count : Int32, edge : Symbol, &block : Bytes ->) : Nil
      raise "invalid mapped byte count" unless count >= 0 && count <= SPACE
      map = LibC.mmap(nil, TOTAL, LibC::PROT_NONE, LibC::MAP_PRIVATE | LibC::MAP_ANONYMOUS, -1, 0)
      raise "mmap failed" if map == LibC::MAP_FAILED
      begin
        available = map.as(Pointer(UInt8)) + PAGE
        raise "mprotect failed" unless LibC.mprotect(available.as(Void*), SPACE, LibC::PROT_READ | LibC::PROT_WRITE) == 0
        start = edge == :right ? available + SPACE - count : available
        yield Bytes.new(start, count)
      ensure
        raise "munmap failed" unless LibC.munmap(map, TOTAL) == 0
      end
    end

    def self.test_bytes(n : Int32, edge : Symbol, backend : SIMD::Backend) : Nil
      mapped(n, edge) do |raw_input|
        mapped(n, edge) do |raw_yes|
          mapped(n, edge) do |raw_no|
            mapped(n, edge) do |raw_output|
              raw_input.fill(0_u8)
              raw_yes.fill(23_u8)
              raw_no.fill(87_u8)
              raw_output.fill(11_u8)
              raw_input[n - 1] = 100_u8 if n > 0
              index = SIMD::ARM::Family::Generated.neon_byte_union(raw_output, raw_input, 50_u8, 125_u8, raw_yes, raw_no, backend: backend)
              checked(index == (n > 0 ? n - 1 : nil), "byte first/#{n}/#{edge}/#{backend}")
              checked(n.times.all? { |i| raw_output[i] == (i == n - 1 ? 23_u8 : 87_u8) }, "byte value/#{n}/#{edge}/#{backend}")
            end
          end
        end
      end
    end

    def self.test_words(n : Int32, edge : Symbol, backend : SIMD::Backend) : Nil
      mapped(n * 2, edge) do |input_raw|
        mapped(n * 2, edge) do |yes_raw|
          mapped(n * 2, edge) do |no_raw|
            mapped(n * 2, edge) do |out_raw|
              input = Slice(UInt16).new(input_raw.to_unsafe.as(Pointer(UInt16)), n)
              yes = Slice(UInt16).new(yes_raw.to_unsafe.as(Pointer(UInt16)), n)
              no = Slice(UInt16).new(no_raw.to_unsafe.as(Pointer(UInt16)), n)
              dst_values = Slice(UInt16).new(out_raw.to_unsafe.as(Pointer(UInt16)), n)
              input.fill(0_u16)
              yes.fill(257_u16)
              no.fill(327_u16)
              input[n - 1] = 100_u16 if n > 0
              first = SIMD::ARM::Family::Generated.neon_word_arithmetic(dst_values, input, 357_u16, 357_u16, yes, no, backend: backend)
              checked(first == (n > 0 ? n - 1 : nil), "word first/#{n}/#{edge}/#{backend}")
              checked(n.times.all? { |i| dst_values[i] == (i == n - 1 ? 257_u16 : 327_u16) }, "word value/#{n}/#{edge}/#{backend}")
            end
          end
        end
      end
    end

    def self.test_signed(n : Int32, edge : Symbol, backend : SIMD::Backend) : Nil
      mapped(n * 2, edge) do |input_raw|
        mapped(n * 2, edge) do |yes_raw|
          mapped(n * 2, edge) do |no_raw|
            mapped(n * 2, edge) do |out_raw|
              input = Slice(Int16).new(input_raw.to_unsafe.as(Pointer(Int16)), n)
              yes = Slice(Int16).new(yes_raw.to_unsafe.as(Pointer(Int16)), n)
              no = Slice(Int16).new(no_raw.to_unsafe.as(Pointer(Int16)), n)
              dst_values = Slice(Int16).new(out_raw.to_unsafe.as(Pointer(Int16)), n)
              input.fill(-30000_i16)
              yes.fill(19_i16)
              no.fill(-51_i16)
              input[n - 1] = 21_i16 if n > 0
              # The signed graph's asymmetry mask is true when input != yes;
              # use a same-value reference to independently check every output.
              first = SIMD::ARM::Family::Generated.neon_signed_filter(dst_values, input, -30000_i16, -29970_i16, yes, no, backend: backend)
              checked(first == (n > 0 ? 0 : nil), "signed first/#{n}/#{edge}/#{backend}")
              checked(n.times.all? { |i| dst_values[i] == 19_i16 }, "signed value/#{n}/#{edge}/#{backend}")
            end
          end
        end
      end
    end

    def self.test_manual_neon(n : Int32, edge : Symbol, backend : SIMD::Backend) : Nil
      mapped(n, edge) do |buf|
        # 1. find_byte (miss + last-byte hit), 2. count_byte (dense + single-byte),
        # 3. first_non_ascii (all-ASCII miss + last-byte 0x80 hit), 4. xor! (write boundary).
        buf.fill(0x41_u8)
        checked(SIMD.find_byte(buf, 0x5A_u8, backend: backend).nil?, "neon find_byte miss/#{n}/#{edge}/#{backend}")
        checked(SIMD.count_byte(buf, 0x41_u8, backend: backend) == n, "neon count_byte dense/#{n}/#{edge}/#{backend}")
        checked(SIMD.first_non_ascii(buf, backend: backend).nil?, "neon first_non_ascii miss/#{n}/#{edge}/#{backend}")
        if backend.neon?
          checked(SIMD::ARM::NEON.find_byte(buf, 0x5A_u8).nil?, "direct neon find_byte miss/#{n}/#{edge}")
          checked(SIMD::ARM::NEON.count_byte(buf, 0x41_u8) == n, "direct neon count_byte dense/#{n}/#{edge}")
          checked(SIMD::ARM::NEON.first_non_ascii(buf).nil?, "direct neon first_non_ascii miss/#{n}/#{edge}")
        end

        if n > 0
          buf[n - 1] = 0x5A_u8
          checked(SIMD.find_byte(buf, 0x5A_u8, backend: backend) == n - 1, "neon find_byte last/#{n}/#{edge}/#{backend}")
          checked(SIMD.count_byte(buf, 0x5A_u8, backend: backend) == 1, "neon count_byte single/#{n}/#{edge}/#{backend}")
          if backend.neon?
            checked(SIMD::ARM::NEON.find_byte(buf, 0x5A_u8) == n - 1, "direct neon find_byte last/#{n}/#{edge}")
            checked(SIMD::ARM::NEON.count_byte(buf, 0x5A_u8) == 1, "direct neon count_byte single/#{n}/#{edge}")
          end

          buf[n - 1] = 0x80_u8
          checked(SIMD.first_non_ascii(buf, backend: backend) == n - 1, "neon first_non_ascii last/#{n}/#{edge}/#{backend}")
          if backend.neon?
            checked(SIMD::ARM::NEON.first_non_ascii(buf) == n - 1, "direct neon first_non_ascii last/#{n}/#{edge}")
          end
        end

        buf.fill(0x21_u8)
        SIMD.xor!(buf, 0x5A_u8, backend: backend)
        checked(buf.all? { |v| v == (0x21_u8 ^ 0x5A_u8) }, "neon xor!/#{n}/#{edge}/#{backend}")
        if backend.neon?
          SIMD::ARM::NEON.xor!(buf, 0x5A_u8)
          checked(buf.all? { |v| v == 0x21_u8 }, "direct neon xor!/#{n}/#{edge}")
        end
      end

      # 5. add(Float32) and 6. mul(Float32)
      if n <= SPACE // 4
        mapped(n * 4, edge) do |a_raw|
          mapped(n * 4, edge) do |b_raw|
            mapped(n * 4, edge) do |dst_raw|
              a_f32 = Slice(Float32).new(a_raw.to_unsafe.as(Pointer(Float32)), n)
              b_f32 = Slice(Float32).new(b_raw.to_unsafe.as(Pointer(Float32)), n)
              dst_f32 = Slice(Float32).new(dst_raw.to_unsafe.as(Pointer(Float32)), n)
              a_f32.fill(1.25_f32)
              b_f32.fill(2.0_f32)
              SIMD.add(dst_f32, a_f32, b_f32, backend: backend)
              checked(dst_f32.all? { |v| v == 3.25_f32 }, "neon add f32/#{n}/#{edge}/#{backend}")
              SIMD.mul(dst_f32, a_f32, b_f32, backend: backend)
              checked(dst_f32.all? { |v| v == 2.5_f32 }, "neon mul f32/#{n}/#{edge}/#{backend}")
              if backend.neon?
                dst_f32.fill(0.0_f32)
                SIMD::ARM::NEON.add(dst_f32, a_f32, b_f32)
                checked(dst_f32.all? { |v| v == 3.25_f32 }, "direct neon add f32/#{n}/#{edge}")
                dst_f32.fill(0.0_f32)
                SIMD::ARM::NEON.mul(dst_f32, a_f32, b_f32)
                checked(dst_f32.all? { |v| v == 2.5_f32 }, "direct neon mul f32/#{n}/#{edge}")
              end
            end
          end
        end
      end
    end

    def self.test_indexed(n : Int32, edge : Symbol, backend : SIMD::Backend) : Nil
      mapped(n * 4, edge) do |raw_source|
        mapped(n * 4, edge) do |raw_indices|
          mapped(n * 4, edge) do |raw_dst|
            source = Slice(UInt32).new(raw_source.to_unsafe.as(Pointer(UInt32)), n)
            indices = Slice(Int32).new(raw_indices.to_unsafe.as(Pointer(Int32)), n)
            dst = Slice(UInt32).new(raw_dst.to_unsafe.as(Pointer(UInt32)), n)
            n.times do |i|
              source[i] = i.to_u32 &* 40_503
              indices[i] = n - 1 - i
            end
            SIMD.gather(dst, source, indices, backend: backend)
            checked((0...n).all? { |i| dst[i] == source[n - 1 - i] }, "gather/#{n}/#{edge}/#{backend}")
            dst.fill(1_u32)
            SIMD.scatter(dst, source, indices, backend: backend)
            checked((0...n).all? { |i| dst[n - 1 - i] == source[i] }, "scatter/#{n}/#{edge}/#{backend}")
          end
        end
      end
    end

    # One, three, six and 26 prepared bytes: under 16 bytes `Auto` loads eight
    # or four bytes from each end, then the exact and verified nibble kernels run.
    SETS = {Bytes[0x9A], Bytes[0x5A, 0x6B, 0x9A], Bytes[0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC], Bytes.new(26) { |i| (0x90 + i).to_u8 }}.map { |bytes| SIMD::Byte::Set.new(bytes) }

    def self.test_byte_search_guards(n : Int32, edge : Symbol, backend : SIMD::Backend) : Nil
      # Byte search and numeric ops: shrn movemask searches, find_any_nibble_exact (6 needles), clamp, packed_masks, store_packed, dot_widen
      mapped(n, edge) do |buf|
        mapped(n, edge) do |other|
          mapped(n, edge) do |dst|
            buf.fill(0x14_u8)
            other.fill(0x14_u8)
            needles = Bytes[0x12_u8, 0x34_u8, 0x56_u8, 0x78_u8, 0x9A_u8, 0xBC_u8]
            checked(SIMD.find_any2(buf, 0x5A_u8, 0x6B_u8, backend: backend).nil?, "t1 find_any2 miss/#{n}/#{edge}/#{backend}")
            checked(SIMD.find_any3(buf, 0x5A_u8, 0x6B_u8, 0x7C_u8, backend: backend).nil?, "t1 find_any3 miss/#{n}/#{edge}/#{backend}")
            checked(SIMD.find_any_of(buf, needles, backend: backend).nil?, "t1 find_any_of miss/#{n}/#{edge}/#{backend}")
            SETS.each { |set| checked(SIMD.find_any_of(buf, set, backend: backend).nil?, "t1 prepared set of #{set.size} miss/#{n}/#{edge}/#{backend}") }
            checked(SIMD.find_byte_range(buf, 0x30_u8, 0x39_u8, backend: backend).nil?, "t1 find_byte_range miss/#{n}/#{edge}/#{backend}")
            checked(SIMD.find_byte_class(buf, SIMD::Byte::Class::ASCIIDigit, backend: backend).nil?, "t1 find_byte_class miss/#{n}/#{edge}/#{backend}")
            checked(SIMD.first_mismatch(buf, other, backend: backend).nil?, "t1 first_mismatch eq/#{n}/#{edge}/#{backend}")
            checked(SIMD.last_mismatch(buf, other, backend: backend).nil?, "t1 last_mismatch eq/#{n}/#{edge}/#{backend}")
            if n > 0
              buf[n - 1] = 0x9A_u8
              checked(SIMD.find_any_of(buf, needles, backend: backend) == n - 1, "t1 find_any_of last/#{n}/#{edge}/#{backend}")
              SETS.each { |set| checked(SIMD.find_any_of(buf, set, backend: backend) == n - 1, "t1 prepared set of #{set.size} last/#{n}/#{edge}/#{backend}") }
              checked(SIMD.first_mismatch(buf, other, backend: backend) == n - 1, "t1 first_mismatch last/#{n}/#{edge}/#{backend}")
              checked(SIMD.last_mismatch(buf, other, backend: backend) == n - 1, "t1 last_mismatch last/#{n}/#{edge}/#{backend}")
              buf[n - 1] = 0x35_u8
              checked(SIMD.find_byte_range(buf, 0x30_u8, 0x39_u8, backend: backend) == n - 1, "t1 find_byte_range last/#{n}/#{edge}/#{backend}")
              checked(SIMD.find_byte_class(buf, SIMD::Byte::Class::ASCIIDigit, backend: backend) == n - 1, "t1 find_byte_class last/#{n}/#{edge}/#{backend}")
              buf[n - 1] = 0x14_u8
              other[0] = 0x00_u8
              checked(SIMD.last_mismatch(buf, other, backend: backend) == 0, "t1 last_mismatch first/#{n}/#{edge}/#{backend}")
            end

            # clamp (8-bit)
            buf.fill(50_u8)
            other.fill(10_u8)
            mapped(n, edge) do |hi|
              hi.fill(40_u8)
              SIMD.clamp(dst, buf, other, hi, backend: backend)
              checked(dst.all? { |v| v == 40_u8 }, "t1 clamp u8/#{n}/#{edge}/#{backend}")
            end

            # packed_masks + store_packed
            pbytes = (n + 7) // 8
            mapped(pbytes, edge) do |pk|
              buf.fill(0xFF_u8)
              SIMD.pack_mask(pk, buf, backend: backend)
              SIMD.unpack_mask(dst, pk, backend: backend)
              checked(dst.all? { |v| v == 0xFF_u8 }, "t1 pack/unpack/#{n}/#{edge}/#{backend}")
              SIMD.select_mask_packed(dst, pk, buf, other, backend: backend)
              checked(dst.all? { |v| v == 0xFF_u8 }, "t1 select_mask_packed/#{n}/#{edge}/#{backend}")
              buf.fill(25_u8)
              Guard::Search::Families.guard_packed_u8(pk, buf, 10_u8, 40_u8, backend: backend)
              SIMD.unpack_mask(dst, pk, backend: backend)
              checked(dst.all? { |v| v == 0xFF_u8 }, "t1 store_packed/#{n}/#{edge}/#{backend}")
            end

            # dot_widen (UInt8 and mixed u8 x i8)
            buf.fill(2_u8)
            other.fill(3_u8)
            checked(Guard::Search::Families.guard_dot_u8(buf, other, backend: backend) == (n.to_u64 * 6_u64), "t1 dot_u8/#{n}/#{edge}/#{backend}")
            i8_other = Slice(Int8).new(other.to_unsafe.as(Pointer(Int8)), n)
            i8_other.fill(-3_i8)
            checked(Guard::Search::Families.guard_dot_u8_i8(buf, i8_other, backend: backend) == (n.to_i64 * -6_i64), "t1 dot_u8_i8/#{n}/#{edge}/#{backend}")
          end
        end
      end

      # Float32 FMA, and Float64 -> Int32 with no user parameters
      if n <= SPACE // 8
        mapped(n * 4, edge) do |a_raw|
          mapped(n * 4, edge) do |b_raw|
            mapped(n * 4, edge) do |dst_raw|
              a_f32 = Slice(Float32).new(a_raw.to_unsafe.as(Pointer(Float32)), n)
              b_f32 = Slice(Float32).new(b_raw.to_unsafe.as(Pointer(Float32)), n)
              dst_f32 = Slice(Float32).new(dst_raw.to_unsafe.as(Pointer(Float32)), n)
              a_f32.fill(2.0_f32)
              b_f32.fill(3.0_f32)
              Guard::Search::Families.guard_f32_fma(dst_f32, a_f32, b_f32, 1.5_f32, backend: backend)
              checked(dst_f32.all? { |v| v == 7.5_f32 }, "t1 guard_f32_fma/#{n}/#{edge}/#{backend}")
            end
          end
        end

        mapped(n * 8, edge) do |in_raw|
          mapped(n * 4, edge) do |out_raw|
            in_f64 = Slice(Float64).new(in_raw.to_unsafe.as(Pointer(Float64)), n)
            out_i32 = Slice(Int32).new(out_raw.to_unsafe.as(Pointer(Int32)), n)
            in_f64.fill(-42.75)
            Guard::Search::Families.guard_f64_to_i32_trunc(out_i32, in_f64, backend: backend)
            checked(out_i32.all? { |v| v == -42 }, "t1 guard_f64_to_i32_trunc/#{n}/#{edge}/#{backend}")
          end
        end
      end
    end

    def self.oracle_dot(a : Slice(UInt8) | Slice(Int8), b : Slice(Int8)) : Int32
      acc = 0_i32
      a.size.times { |i| acc = acc &+ (a[i].to_i32 &* b[i].to_i32) }
      acc
    end

    # Deterministic patterns with an extreme in the last element, which a
    # scalar tail or the final 16-byte block reads next to the guard page.
    def self.fill_u8(dst : Bytes, seed : Int32) : Nil
      dst.size.times { |i| dst[i] = ((i &* 73 &+ seed) & 0xff).to_u8 }
      dst[-1] = 255_u8 unless dst.empty?
    end

    def self.fill_i8(dst : Slice(Int8), seed : Int32) : Nil
      dst.size.times { |i| dst[i] = (((i &* 29 &+ seed) & 0xff) - 128).to_i8 }
      dst[-1] = -128_i8 unless dst.empty?
    end

    # SIMD::Quantization ready-made kernels with every operand flush against a
    # PROT_NONE page: the DotProd/I8MM kernels, where the CPU has them and
    # they are not masked, under NEON and SVE at every length and under Auto
    # from 32 bytes (gemv: 24 columns); the widening kernels under Auto below
    # that and wherever DotProd/I8MM are absent or masked; and the scalar
    # path under Scalar. gemv uses m = 4 (the micro-kernel's last row touches
    # the guard) and m = 5 (the single-row tail does).
    def self.test_quant(n : Int32, edge : Symbol, backend : SIMD::Backend) : Nil
      mapped(n, edge) do |u8|
        mapped(n, edge) do |a_raw|
          mapped(n, edge) do |b_raw|
            a = Slice(Int8).new(a_raw.to_unsafe.as(Pointer(Int8)), n)
            b = Slice(Int8).new(b_raw.to_unsafe.as(Pointer(Int8)), n)
            fill_u8(u8, 19)
            fill_i8(a, 7)
            fill_i8(b, 101)
            checked(SIMD::Quantization.dot_u8_i8(u8, b, backend: backend) == oracle_dot(u8, b), "quant dot_u8_i8/#{n}/#{edge}/#{backend}")
            checked(SIMD::Quantization.dot_i8_i8(a, b, backend: backend) == oracle_dot(a, b), "quant dot_i8_i8/#{n}/#{edge}/#{backend}")
          end
        end
      end

      {4, 5}.each do |m|
        next if m * n > SPACE
        mapped(m * n, edge) do |mat|
          mapped(n, edge) do |x_raw|
            mapped(m * 4, edge) do |y_raw|
              x = Slice(Int8).new(x_raw.to_unsafe.as(Pointer(Int8)), n)
              y = Slice(Int32).new(y_raw.to_unsafe.as(Pointer(Int32)), m)
              fill_u8(mat, 43)
              fill_i8(x, 211)
              y.fill(0x5A5A_5A5A)
              SIMD::Quantization.gemv_u8_i8_i32(y, mat, x, m, n, backend: backend)
              m.times do |r|
                checked(y[r] == oracle_dot(mat[r * n, n], x), "quant gemv #{m}x#{n} row #{r}/#{edge}/#{backend}")
              end
            end
          end
        end
      end
    end

    def self.run : Nil
      # `Auto` and every explicit backend this CPU/OS accepts, in tier order
      # (docs/PLAN.md D7; specs use `explicit_backends` from spec-helper).
      backends = [SIMD::Backend::Auto] + [
        SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::SSE41,
        SIMD::Backend::AVX2, SIMD::Backend::AVX512, SIMD::Backend::NEON, SIMD::Backend::SVE,
      ].select { |b| SIMD::CPU.supported?(b) }
      backends.each { |backend| @@checks += Test::Support::MismatchGuards.check(backend) + Test::Support::MaskedGuards.check(backend) }
      SIZES.each do |n|
        [:left, :right].each do |edge|
          backends.each do |backend|
            test_bytes(n, edge, backend)
            test_words(n, edge, backend)
            test_signed(n, edge, backend)
            test_manual_neon(n, edge, backend)
            test_byte_search_guards(n, edge, backend)
            test_indexed(n, edge, backend) if n * 4 <= SPACE
          end
        end
      end
      QUANT_SIZES.each do |n|
        [:left, :right].each do |edge|
          backends.each { |backend| test_quant(n, edge, backend) }
        end
      end
      puts "NEON GUARD PASS: #{@@checks} protected memory assertions; dotprod=#{SIMD::CPU.dotprod?} i8mm=#{SIMD::CPU.i8mm?}"
    end

    def self.negative : Nil
      map = LibC.mmap(nil, PAGE, LibC::PROT_NONE, LibC::MAP_PRIVATE | LibC::MAP_ANONYMOUS, -1, 0)
      raise "negative mmap failed" if map == LibC::MAP_FAILED
      puts map.as(Pointer(UInt8)).value
      raise "must-fault control unexpectedly survived"
    end
  end

  if ARGV == ["--negative-read"]
    NEON::Guards.negative
  elsif ARGV.empty?
    NEON::Guards.run
  else
    abort "usage: NEON-guard-pages [--negative-read]"
  end
{% end %}
