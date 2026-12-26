# Linux x86-64 external guard-page contract probe; never required by the shard.
# A failure in a native scan aborts this process with SIGSEGV/SIGBUS rather
# than being hidden by accessible padding inside a Crystal-owned allocation.
require "c/sys/mman"
require "c/unistd"
require "../src/SIMD"
require "../src/SIMD/compiler"
require "../spec/support/compiler-fixtures/lowering-graphs"
require "../spec/support/compiler-fixtures/uint16-graphs"
require "../spec/support/masked-guards"

{% if flag?(:linux) && flag?(:x86_64) %}
  module Guard::Scan
    PAGE_SIZE  = LibC.sysconf(LibC::SC_PAGESIZE).to_i
    ACCESSIBLE = PAGE_SIZE * 2
    TOTAL      = ACCESSIBLE + PAGE_SIZE * 2
    LENGTHS    = [0, 1, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 62, 63, 64, 65, 95, 96, 97, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 4103, 8192]

    def self.with_slice(size : Int32, edge : Symbol, &block : Bytes ->) : Nil
      raise "bad fixture size" unless size >= 0 && size <= ACCESSIBLE
      memory = LibC.mmap(nil, TOTAL, LibC::PROT_NONE, LibC::MAP_PRIVATE | LibC::MAP_ANONYMOUS, -1, 0)
      raise "mmap failed" if memory == LibC::MAP_FAILED
      begin
        start = memory.as(Pointer(UInt8)) + PAGE_SIZE
        raise "mprotect failed" unless LibC.mprotect(start.as(Void*), ACCESSIBLE, LibC::PROT_READ | LibC::PROT_WRITE) == 0
        pointer = edge == :right ? start + ACCESSIBLE - size : start
        yield Bytes.new(pointer, size)
      ensure
        raise "munmap failed" unless LibC.munmap(memory, TOTAL) == 0
      end
    end

    def self.check(condition : Bool, context : String) : Nil
      raise "guard-page mismatch: #{context}" unless condition
      @@checks += 1
    end

    @@checks = 0_i64

    def self.verify(input : Bytes, other : Bytes, backend : SIMD::Backend, label : String) : Nil
      # Dense scanner negatives; the exact end of each slice abuts PROT_NONE
      # for :right, and the beginning abuts PROT_NONE for :left.
      input.fill(0x11_u8)
      other.fill(0x11_u8)
      check(SIMD.find_byte(input, 0xfd_u8, backend: backend).nil?, "find nil #{label}")
      check(SIMD.count_byte(input, 0x11_u8, backend: backend) == input.size, "count dense #{label}")
      check(SIMD.find_any2(input, 0xfd_u8, 0xfe_u8, backend: backend).nil?, "find2 nil #{label}")
      check(SIMD.find_any3(input, 0xfd_u8, 0xfe_u8, 0xff_u8, backend: backend).nil?, "find3 nil #{label}")
      check(SIMD.first_non_ascii(input, backend: backend).nil?, "ascii nil #{label}")
      check(SIMD.first_mismatch(input, other, backend: backend).nil?, "mismatch nil #{label}")
      check(SIMD.last_mismatch(input, other, backend: backend).nil?, "reverse mismatch nil #{label}")
      check(SIMD.equal_bytes?(input, other, backend: backend), "equal #{label}")
      check(SIMD.find_byte_range(input, 0x30_u8, 0x39_u8, backend: backend).nil?, "range nil #{label}")
      check(SIMD.count_byte_range(input, 0x10_u8, 0x11_u8, backend: backend) == input.size, "range dense #{label}")
      check(SIMD.sum_widened(input, backend: backend) == input.size.to_u64 * 0x11_u64, "sum #{label}")
      SIMD::Byte::Class.each do |klass|
        check(SIMD.find_byte_class(input, klass, backend: backend).nil?, "class nil #{klass} #{label}")
        check(SIMD.count_byte_class(input, klass, backend: backend) == 0, "class count #{klass} #{label}")
      end
      unless input.empty?
        index = input.size - 1
        input[index] = 0xfd_u8
        other[index] = 0xfb_u8
        check(SIMD.find_byte(input, 0xfd_u8, backend: backend) == index, "find last #{label}")
        check(SIMD.count_byte(input, 0xfd_u8, backend: backend) == 1, "count last #{label}")
        check(SIMD.find_any2(input, 0xfd_u8, 0xfe_u8, backend: backend) == index, "find2 last #{label}")
        check(SIMD.find_any3(input, 0xfa_u8, 0xfc_u8, 0xfd_u8, backend: backend) == index, "find3 last #{label}")
        check(SIMD.first_non_ascii(input, backend: backend) == index, "nonascii last #{label}")
        check(SIMD.first_mismatch(input, other, backend: backend) == index, "mismatch last #{label}")
        check(SIMD.last_mismatch(input, other, backend: backend) == index, "reverse mismatch last #{label}")
        check(!SIMD.equal_bytes?(input, other, backend: backend), "not equal #{label}")
        check(SIMD.find_byte_range(input, 0xfc_u8, 0xff_u8, backend: backend) == index, "range last #{label}")
        check(SIMD.count_byte_range(input, 0xfc_u8, 0xff_u8, backend: backend) == 1, "range count last #{label}")
        check(SIMD.sum_widened(input, backend: backend) == ((input.size - 1).to_u64 * 0x11_u64 + 0xfd_u64), "sum last #{label}")
        input[index] = 0x39_u8
        check(SIMD.find_byte_class(input, SIMD::Byte::Class::ASCIIDigit, backend: backend) == index, "digit last #{label}")
        check(SIMD.count_byte_class(input, SIMD::Byte::Class::ASCIIDigit, backend: backend) == 1, "digit count #{label}")
        input[index] = 0x11_u8
        other[index] = 0x11_u8
        other[0] = 0x00_u8
        check(SIMD.last_mismatch(input, other, backend: backend) == 0, "reverse mismatch first #{label}")
        other[0] = 0x11_u8
      end
      # This is also a write boundary test. A vector store beyond the slice
      # will hit PROT_NONE on the right-hand placement.
      SIMD.xor!(input, 0x80_u8, backend: backend)
      check(input.all? { |value| value == 0x91_u8 }, "xor #{label}")
      SIMD.xor!(input, 0x80_u8, backend: backend)
      check(input.all? { |value| value == 0x11_u8 }, "xor restored #{label}")
    end

    # Aligned typed buffers test vector reads *and* destination stores right up
    # to the inaccessible page. Float32 values are exactly representable.
    def self.verify_typed(backends : Array(SIMD::Backend)) : Nil
      sizes = [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 2048]
      sizes.each do |n|
        [:left, :right].each do |edge|
          with_slice(n * 4, edge) do |raw_left|
            with_slice(n * 4, edge) do |raw_right|
              with_slice(n * 4, edge) do |raw_dst|
                uint_left = Slice(UInt32).new(raw_left.to_unsafe.as(Pointer(UInt32)), n)
                uint_dst = Slice(UInt32).new(raw_dst.to_unsafe.as(Pointer(UInt32)), n)
                signed_left = Slice(Int32).new(raw_left.to_unsafe.as(Pointer(Int32)), n)
                signed_dst = Slice(Int32).new(raw_dst.to_unsafe.as(Pointer(Int32)), n)
                float_left = Slice(Float32).new(raw_left.to_unsafe.as(Pointer(Float32)), n)
                float_right = Slice(Float32).new(raw_right.to_unsafe.as(Pointer(Float32)), n)
                float_dst = Slice(Float32).new(raw_dst.to_unsafe.as(Pointer(Float32)), n)
                backends.each do |backend|
                  uint_left.fill(0x81020304_u32)
                  SIMD.shift_left(uint_dst, uint_left, 3_u32, backend: backend)
                  check(uint_dst.all? { |x| x == (0x81020304_u32 << 3) }, "shift left #{n}/#{edge}/#{backend}")
                  SIMD.shift_right(uint_dst, uint_left, 3_u32, backend: backend)
                  check(uint_dst.all? { |x| x == (0x81020304_u32 >> 3) }, "shift right #{n}/#{edge}/#{backend}")
                  SIMD.rotate_left(uint_dst, uint_left, 31_u32, backend: backend)
                  expected = (0x81020304_u32 << 31) | (0x81020304_u32 >> 1)
                  check(uint_dst.all? { |x| x == expected }, "rotate #{n}/#{edge}/#{backend}")
                  SIMD.shift_left(uint_dst, uint_left, 32_u32, backend: backend)
                  check(uint_dst.all? { |x| x == 0_u32 }, "large shift #{n}/#{edge}/#{backend}")
                  signed_left.fill(Int32::MIN)
                  SIMD.shift_right_arithmetic(signed_dst, signed_left, 13_u32, backend: backend)
                  check(signed_dst.all? { |x| x == (Int32::MIN >> 13) }, "signed shift #{n}/#{edge}/#{backend}")
                  SIMD.shift_right_arithmetic(signed_dst, signed_left, 32_u32, backend: backend)
                  check(signed_dst.all? { |x| x == -1_i32 }, "saturated signed shift #{n}/#{edge}/#{backend}")
                  uint_left.fill(0x81020304_u32)
                  SIMD.rotate_right(uint_dst, uint_left, 13_u32, backend: backend)
                  expected_right = (0x81020304_u32 >> 13) | (0x81020304_u32 << 19)
                  check(uint_dst.all? { |x| x == expected_right }, "right rotation #{n}/#{edge}/#{backend}")
                  signed_right = Slice(Int32).new(raw_right.to_unsafe.as(Pointer(Int32)), n)
                  signed_left.fill(Int32::MIN)
                  signed_right.fill(Int32::MAX)
                  SIMD.min(signed_dst, signed_left, signed_right, backend: backend)
                  check(signed_dst.all? { |x| x == Int32::MIN }, "min i32 #{n}/#{edge}/#{backend}")
                  SIMD.max(signed_dst, signed_left, signed_right, backend: backend)
                  check(signed_dst.all? { |x| x == Int32::MAX }, "max i32 #{n}/#{edge}/#{backend}")
                  uint_right = Slice(UInt32).new(raw_right.to_unsafe.as(Pointer(UInt32)), n)
                  uint_left.fill(UInt32::MAX)
                  uint_right.fill(0_u32)
                  SIMD.min(uint_dst, uint_left, uint_right, backend: backend)
                  check(uint_dst.all? { |x| x == 0_u32 }, "min u32 #{n}/#{edge}/#{backend}")
                  SIMD.max(uint_dst, uint_left, uint_right, backend: backend)
                  check(uint_dst.all? { |x| x == UInt32::MAX }, "max u32 #{n}/#{edge}/#{backend}")
                  float_left.fill(1.25_f32)
                  float_right.fill(2.0_f32)
                  SIMD.add(float_dst, float_left, float_right, backend: backend)
                  check(float_dst.all? { |x| x == 3.25_f32 }, "float add #{n}/#{edge}/#{backend}")
                  SIMD.mul(float_dst, float_left, float_right, backend: backend)
                  check(float_dst.all? { |x| x == 2.5_f32 }, "float mul #{n}/#{edge}/#{backend}")
                end
              end
            end
          end
          with_slice(n * 2, edge) do |raw_abs_src|
            with_slice(n * 2, edge) do |raw_abs_dst|
              in16 = Slice(Int16).new(raw_abs_src.to_unsafe.as(Pointer(Int16)), n)
              out16 = Slice(Int16).new(raw_abs_dst.to_unsafe.as(Pointer(Int16)), n)
              in16.fill(Int16::MIN)
              backends.each do |backend|
                SIMD.abs_wrapping(out16, in16, backend: backend)
                check(out16.all? { |x| x == Int16::MIN }, "abs i16 #{n}/#{edge}/#{backend}")
              end
            end
          end
          with_slice(n * 2, edge) do |raw_i16|
            int16_values = Slice(Int16).new(raw_i16.to_unsafe.as(Pointer(Int16)), n)
            int16_values.fill(Int16::MIN)
            backends.each do |backend|
              check(SIMD.sum_widened(int16_values, backend: backend) == n.to_i64 * Int16::MIN.to_i64,
                "signed widened sum #{n}/#{edge}/#{backend}")
            end
          end
        end
      end
    end

    def self.verify_extensions(backends : Array(SIMD::Backend)) : Nil
      [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2048].each do |n|
        [:left, :right].each do |edge|
          with_slice(16, edge) do |table|
            table.size.times { |i| table[i] = (i * 13 + 17).to_u8 }
            with_slice(n, edge) do |indices|
              original = Bytes.new(n) { |i| ((i * 11 + n) & 255).to_u8 }
              expected = Bytes.new(n) { |i| original[i] < 16 ? table[original[i]] : 0_u8 }
              with_slice(n, edge) do |dst|
                backends.each do |backend|
                  indices.copy_from(original)
                  SIMD.lookup16_zero(dst, table, indices, backend: backend)
                  check(dst == expected, "lookup #{n} #{edge} #{backend}")
                  SIMD.lookup16_zero(indices, table, indices, backend: backend)
                  check(indices == expected, "lookup in-place #{n} #{edge} #{backend}")
                end
                if SIMD::CPU.ssse3?
                  indices.copy_from(original)
                  SIMD::X86::SSSE3.lookup16_zero(dst, table, indices)
                  check(dst == expected, "direct SSSE3 lookup #{n} #{edge}")
                end
              end
            end
          end
          with_slice(n * 4, edge) do |a_mem|
            with_slice(n * 4, edge) do |b_mem|
              with_slice(n * 4, edge) do |d_mem|
                {% for type in [Int32, UInt32] %}
                  a = Slice({{type}}).new(a_mem.to_unsafe.as(Pointer({{type}})), n)
                  b = Slice({{type}}).new(b_mem.to_unsafe.as(Pointer({{type}})), n)
                  dst = Slice({{type}}).new(d_mem.to_unsafe.as(Pointer({{type}})), n)
                  n.times do |i|
                    a[i] = {{type}}.new!(i.to_i64 * 2_654_435_761 + 0xffff_ffff)
                    b[i] = {{type}}.new!(i.to_i64 * 321_987_173 + 0x8000_0000)
                  end
                  expected = Slice({{type}}).new(n) { |i| {{type}}.new!(a[i].to_i128 * b[i].to_i128) }
                  backends.each do |backend|
                    SIMD.mul(dst, a, b, backend: backend)
                    check(dst == expected, "mul32 #{n} #{edge} #{backend} {{type}}")
                  end
                  if SIMD::CPU.sse41?
                    SIMD::X86::SSE41.mul(dst, a, b)
                    check(dst == expected, "direct SSE41 mul32 #{n} #{edge} {{type}}")
                  end
                {% end %}
              end
            end
          end
          with_slice(n * 2, edge) do |a_mem|
            with_slice(n * 2, edge) do |b_mem|
              with_slice(n * 4, edge) do |wide_mem|
                with_slice(n * 2, edge) do |high_mem|
                  with_slice(n, edge) do |narrow_mem|
                    {% for entry in [{Int16, Int32, Int8}, {UInt16, UInt32, UInt8}] %}
                      {% type = entry[0] %}{% wide = entry[1] %}{% narrow = entry[2] %}
                      a = Slice({{type}}).new(a_mem.to_unsafe.as(Pointer({{type}})), n)
                      b = Slice({{type}}).new(b_mem.to_unsafe.as(Pointer({{type}})), n)
                      hi = Slice({{type}}).new(high_mem.to_unsafe.as(Pointer({{type}})), n)
                      full = Slice({{wide}}).new(wide_mem.to_unsafe.as(Pointer({{wide}})), n)
                      packed = Slice({{narrow}}).new(narrow_mem.to_unsafe.as(Pointer({{narrow}})), n)
                      n.times do |i|
                        a[i] = {{type}}.new!(i.to_i64 * 17_291 + 32_768)
                        b[i] = {{type}}.new!(i.to_i64 * 11_071 + 65_535)
                      end
                      expected_full = Slice({{wide}}).new(n) { |i| {{wide}}.new(a[i].to_i64 * b[i].to_i64) }
                      expected_hi = Slice({{type}}).new(n) { |i| {{type}}.new!(expected_full[i].to_i64 >> 16) }
                      expected_pack = Slice({{narrow}}).new(n) { |i| {{narrow}}.new(a[i].to_i64.clamp({{narrow}}::MIN.to_i64, {{narrow}}::MAX.to_i64)) }
                      backends.each do |backend|
                        SIMD.mul_high(hi, a, b, backend: backend)
                        check(hi == expected_hi, "mul_high #{n} #{edge} #{backend} {{type}}")
                        SIMD.mul_widened(full, a, b, backend: backend)
                        check(full == expected_full, "mul_widened #{n} #{edge} #{backend} {{type}}")
                        SIMD.narrow_saturating(packed, a, backend: backend)
                        check(packed == expected_pack, "narrow #{n} #{edge} #{backend} {{type}}")
                      end
                    {% end %}
                  end
                end
              end
            end
          end
        end
      end
    end

    def self.verify_indexed(backends : Array(SIMD::Backend)) : Nil
      ((0..34).to_a + [63, 64, 65, 96, 97, 128, 129, 512]).each do |n|
        [:left, :right].each do |edge|
          with_slice(n * 4, edge) do |src_mem|
            with_slice(n * 4, edge) do |indices_mem|
              with_slice(n * 4, edge) do |dst_mem|
                src = Slice(UInt32).new(src_mem.to_unsafe.as(Pointer(UInt32)), n)
                indices = Slice(Int32).new(indices_mem.to_unsafe.as(Pointer(Int32)), n)
                dst = Slice(UInt32).new(dst_mem.to_unsafe.as(Pointer(UInt32)), n)
                n.times do |i|
                  src[i] = i.to_u32 &* 40_503
                  indices[i] = n - 1 - i
                end
                backends.each do |backend|
                  dst.fill(1_u32)
                  SIMD.gather(dst, src, indices, backend: backend)
                  check((0...n).all? { |i| dst[i] == src[n - 1 - i] }, "gather #{n} #{edge} #{backend}")
                  dst.fill(1_u32)
                  SIMD.scatter(dst, src, indices, backend: backend)
                  check((0...n).all? { |i| dst[n - 1 - i] == src[i] }, "scatter #{n} #{edge} #{backend}")
                end
              end
            end
          end
        end
      end
    end

    def self.verify_bitwise(backends : Array(SIMD::Backend)) : Nil
      [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1023, 1024].each do |n|
        [:left, :right].each do |edge|
          {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64] %}
            with_slice(n * sizeof({{type}}), edge) do |a_mem|
              with_slice(n * sizeof({{type}}), edge) do |b_mem|
                with_slice(n * sizeof({{type}}), edge) do |dst_mem|
                  a = Slice({{type}}).new(a_mem.to_unsafe.as(Pointer({{type}})), n)
                  b = Slice({{type}}).new(b_mem.to_unsafe.as(Pointer({{type}})), n)
                  dst = Slice({{type}}).new(dst_mem.to_unsafe.as(Pointer({{type}})), n)
                  n.times do |i|
                    a[i] = {{type}}.new!(i.to_u64 &* 11_400_714_819_323_198_485_u64)
                    b[i] = i % 3 == 0 ? a[i] : {{type}}.new!(i.to_u64 &* 6_364_136_223_846_793_005_u64 &+ 17_u64)
                  end
                  complement = Slice({{type}}).new(n) { |i| {{type}}.new!(a[i].to_i128 ^ ((1_i128 << (sizeof({{type}}) * 8)) - 1)) }
                  difference = Slice({{type}}).new(n) { |i| a[i] ^ (a[i] & b[i]) }
                  backends.each do |backend|
                    SIMD.bit_not(dst, a, backend: backend)
                    check(dst == complement, "bit_not #{n} #{edge} #{backend} {{type}}")
                    SIMD.bit_andnot(dst, a, b, backend: backend)
                    check(dst == difference, "andnot #{n} #{edge} #{backend} {{type}}")
                  end
                  # select_bits, abs_diff, average_floor/ceil and negate_wrapping
                  # with both input and output ending directly at a PROT_NONE page.
                  expected_select = Slice({{type}}).new(n) { |i| (a[i] & a[i]) | (~a[i] & b[i]) }
                  backends.each do |backend|
                    SIMD.select_bits(dst, a, a, b, backend: backend)
                    check(dst == expected_select, "select_bits #{n} #{edge} #{backend} {{type}}")
                  end
                  {% if type == UInt8 || type == UInt16 %}
                    expected_ceil = Slice({{type}}).new(n) { |i| {{type}}.new((a[i].to_u32 + b[i].to_u32 + 1_u32) // 2_u32) }
                    expected_floor = Slice({{type}}).new(n) { |i| {{type}}.new((a[i].to_u32 + b[i].to_u32) // 2_u32) }
                    expected_diff = Slice({{type}}).new(n) { |i| a[i] > b[i] ? a[i] - b[i] : b[i] - a[i] }
                    backends.each do |backend|
                      SIMD.average_ceil(dst, a, b, backend: backend)
                      check(dst == expected_ceil, "average_ceil #{n} #{edge} #{backend} {{type}}")
                      SIMD.average_floor(dst, a, b, backend: backend)
                      check(dst == expected_floor, "average_floor #{n} #{edge} #{backend} {{type}}")
                      SIMD.abs_diff(dst, a, b, backend: backend)
                      check(dst == expected_diff, "abs_diff #{n} #{edge} #{backend} {{type}}")
                    end
                  {% end %}
                  {% if type == Int8 || type == Int16 || type == Int32 || type == Int64 %}
                    expected_negate = Slice({{type}}).new(n) { |i| {{type}}.zero &- a[i] }
                    backends.each do |backend|
                      SIMD.negate_wrapping(dst, a, backend: backend)
                      check(dst == expected_negate, "negate_wrapping #{n} #{edge} #{backend} {{type}}")
                    end
                  {% end %}
                  {% if type != Int64 && type != UInt64 %}
                    {% for method, operator in {equal_mask: "==", not_equal_mask: "!=", less_mask: "<", less_equal_mask: "<=", greater_mask: ">", greater_equal_mask: ">="} %}
                      expected = Slice({{type}}).new(n) { |i| a[i].to_i64 {{operator.id}} b[i].to_i64 ? {{type}}.new!(-1) : {{type}}.zero }
                      backends.each do |backend|
                        SIMD.{{method.id}}(dst, a, b, backend: backend)
                        check(dst == expected, "{{method}} #{n} #{edge} #{backend} {{type}}")
                      end
                    {% end %}
                  {% end %}
                  {% if type == Int32 || type == UInt32 %}
                    counts = Slice(UInt32).new(b_mem.to_unsafe.as(Pointer(UInt32)), n)
                    amounts = [0_u32, 1_u32, 16_u32, 31_u32, 32_u32, 33_u32, UInt32::MAX]
                    n.times { |i| counts[i] = amounts[i % amounts.size] }
                    {% if type == Int32 %}
                      expected = Slice(Int32).new(n) { |i| counts[i] >= 32 ? (a[i] < 0 ? -1_i32 : 0_i32) : (a[i].to_i64 // (1_i64 << counts[i])).to_i32 }
                      backends.each do |backend|
                        SIMD.shift_right_arithmetic(dst, a, counts, backend: backend)
                        check(dst == expected, "variable arithmetic #{n} #{edge} #{backend}")
                      end
                    {% else %}
                      {% for method in [:shift_left, :shift_right] %}
                        expected = Slice(UInt32).new(n) do |i|
                          {% if method == :shift_left %}
                            counts[i] >= 32 ? 0_u32 : UInt32.new!(a[i].to_u64 * (1_u64 << counts[i]))
                          {% else %}
                            counts[i] >= 32 ? 0_u32 : (a[i].to_u64 // (1_u64 << counts[i])).to_u32
                          {% end %}
                        end
                        backends.each do |backend|
                          SIMD.{{method.id}}(dst, a, counts, backend: backend)
                          check(dst == expected, "{{method}} variable #{n} #{edge} #{backend}")
                        end
                      {% end %}
                    {% end %}
                  {% end %}
                end
              end
            end
          {% end %}
        end
      end
    end

    # abs_bits, negate_bits, copy_sign_bits and sqrt: independently guarded IEEE float
    # lanes at both page edges.
    def self.verify_float_bits(backends : Array(SIMD::Backend)) : Nil
      {% for type in [Float32, Float64] %}
        [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1024].each do |n|
          [:left, :right].each do |edge|
            with_slice(n * sizeof({{type}}), edge) do |raw_a|
              with_slice(n * sizeof({{type}}), edge) do |raw_b|
                with_slice(n * sizeof({{type}}), edge) do |raw_dst|
                  a = Slice({{type}}).new(raw_a.to_unsafe.as(Pointer({{type}})), n)
                  b = Slice({{type}}).new(raw_b.to_unsafe.as(Pointer({{type}})), n)
                  dst = Slice({{type}}).new(raw_dst.to_unsafe.as(Pointer({{type}})), n)
                  backends.each do |backend|
                    a.fill({{type}}.new(-4))
                    b.fill({{type}}.new(-1))
                    SIMD.abs_bits(dst, a, backend: backend)
                    check(dst.all? { |x| x == {{type}}.new(4) }, "float bits abs {{type}} #{n}/#{edge}/#{backend}")
                    SIMD.negate_bits(dst, a, backend: backend)
                    check(dst.all? { |x| x == {{type}}.new(4) }, "float bits negate {{type}} #{n}/#{edge}/#{backend}")
                    a.fill({{type}}.new(4))
                    SIMD.copy_sign_bits(dst, a, b, backend: backend)
                    check(dst.all? { |x| x == {{type}}.new(-4) }, "float bits copy sign {{type}} #{n}/#{edge}/#{backend}")
                    SIMD.sqrt(dst, a, backend: backend)
                    check(dst.all? { |x| x == {{type}}.new(2) }, "float bits sqrt {{type}} #{n}/#{edge}/#{backend}")
                  end
                end
              end
            end
          end
        end
      {% end %}
    end

    # min_num, max_num, clamp and add/sub_saturating: guarded whole-vector/tail loads,
    # bounds buffers and destination stores.
    def self.verify_float_extrema(backends : Array(SIMD::Backend)) : Nil
      {% for type in [Float32, Float64] %}
        [0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129].each do |n|
          [:left, :right].each do |edge|
            with_slice(n * sizeof({{type}}), edge) do |raw_a|
              with_slice(n * sizeof({{type}}), edge) do |raw_b|
                with_slice(n * sizeof({{type}}), edge) do |raw_dst|
                  a = Slice({{type}}).new(raw_a.to_unsafe.as(Pointer({{type}})), n)
                  b = Slice({{type}}).new(raw_b.to_unsafe.as(Pointer({{type}})), n)
                  d = Slice({{type}}).new(raw_dst.to_unsafe.as(Pointer({{type}})), n)
                  backends.each do |backend|
                    a.fill({{type}}.new(4))
                    b.fill({{type}}.new(-4))
                    SIMD.min_num(d, a, b, backend: backend)
                    check(d.all? { |x| x == {{type}}.new(-4) }, "float extrema float min {{type}} #{n}/#{edge}/#{backend}")
                    SIMD.max_num(d, a, b, backend: backend)
                    check(d.all? { |x| x == {{type}}.new(4) }, "float extrema float max {{type}} #{n}/#{edge}/#{backend}")
                  end
                end
              end
            end
          end
        end
      {% end %}
      {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
        [0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129].each do |n|
          [:left, :right].each do |edge|
            with_slice(n * sizeof({{type}}), edge) do |raw_a|
              with_slice(n * sizeof({{type}}), edge) do |raw_b|
                with_slice(n * sizeof({{type}}), edge) do |raw_c|
                  with_slice(n * sizeof({{type}}), edge) do |raw_d|
                    a = Slice({{type}}).new(raw_a.to_unsafe.as(Pointer({{type}})), n)
                    b = Slice({{type}}).new(raw_b.to_unsafe.as(Pointer({{type}})), n)
                    c = Slice({{type}}).new(raw_c.to_unsafe.as(Pointer({{type}})), n)
                    d = Slice({{type}}).new(raw_d.to_unsafe.as(Pointer({{type}})), n)
                    backends.each do |backend|
                      a.fill({{type}}.new(7))
                      b.fill({{type}}.new(2))
                      c.fill({{type}}.new(5))
                      SIMD.clamp(d, a, b, c, backend: backend)
                      check(d.all? { |x| x == {{type}}.new(5) }, "float extrema clamp upper {{type}} #{n}/#{edge}/#{backend}")
                      a.fill({{type}}.zero)
                      SIMD.clamp(d, a, b, c, backend: backend)
                      check(d.all? { |x| x == {{type}}.new(2) }, "float extrema clamp lower {{type}} #{n}/#{edge}/#{backend}")
                    end
                  end
                end
              end
            end
          end
        end
      {% end %}
      {% for type in [Int32, UInt32] %}
        [0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127].each do |n|
          [:left, :right].each do |edge|
            with_slice(n * sizeof({{type}}), edge) do |raw_a|
              with_slice(n * sizeof({{type}}), edge) do |raw_b|
                with_slice(n * sizeof({{type}}), edge) do |raw_d|
                  a = Slice({{type}}).new(raw_a.to_unsafe.as(Pointer({{type}})), n)
                  b = Slice({{type}}).new(raw_b.to_unsafe.as(Pointer({{type}})), n)
                  d = Slice({{type}}).new(raw_d.to_unsafe.as(Pointer({{type}})), n)
                  backends.each do |backend|
                    a.fill({{type}}::MAX)
                    b.fill({{type}}::MAX)
                    SIMD.add_saturating(d, a, b, backend: backend)
                    check(d.all? { |x| x == {{type}}::MAX }, "float extrema sat add {{type}} #{n}/#{edge}/#{backend}")
                    a.fill({{type}}::MIN)
                    SIMD.sub_saturating(d, a, b, backend: backend)
                    check(d.all? { |x| x == {{type}}::MIN }, "float extrema sat sub {{type}} #{n}/#{edge}/#{backend}")
                  end
                end
              end
            end
          end
        end
      {% end %}
    end

    # select_byte_range: independently protected input, truth/falsity buffers and output.
    # Both edges catch full-block loads/stores beyond the published slice.
    def self.verify_select_byte_range(backends : Array(SIMD::Backend)) : Nil
      [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 255, 256, 4095, 4096, 4097].each do |n|
        [:left, :right].each do |edge|
          with_slice(n, edge) do |input|
            with_slice(n, edge) do |yes|
              with_slice(n, edge) do |no|
                with_slice(n, edge) do |dst|
                  yes.fill(0x13_u8)
                  no.fill(0xc1_u8)
                  backends.each do |backend|
                    input.fill(0xff_u8)
                    input[n - 1] = 0x39_u8 unless input.empty?
                    expected = Bytes.new(n, 0xc1_u8)
                    expected[n - 1] = 0x13_u8 unless expected.empty?
                    found = SIMD.select_byte_range(dst, input, 0x30_u8, 0x39_u8, yes, no, backend: backend)
                    check(found == (n > 0 ? n - 1 : nil), "select_byte_range first #{n}/#{edge}/#{backend}")
                    check(dst == expected, "select_byte_range stored #{n}/#{edge}/#{backend}")
                    # Exact in-place source/destination alias is permitted.
                    input.fill(0xff_u8)
                    input[n - 1] = 0x39_u8 unless input.empty?
                    found = SIMD.select_byte_range(input, input, 0x30_u8, 0x39_u8, yes, no, backend: backend)
                    check(found == (n > 0 ? n - 1 : nil), "select_byte_range alias first #{n}/#{edge}/#{backend}")
                    check(input == expected, "select_byte_range alias stored #{n}/#{edge}/#{backend}")
                  end
                end
              end
            end
          end
        end
      end
    end


    # range_mask_packed, pack_mask/unpack_mask, select_mask_packed and mask_not_packed:
    # input and packed output independently abut protected pages.
    def self.verify_packed_masks(backends : Array(SIMD::Backend)) : Nil
      [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097].each do |n|
        [:left, :right].each do |edge|
          with_slice(n, edge) do |input|
            with_slice((n + 7) // 8, edge) do |packed|
              with_slice(n, edge) do |selected|
                backends.each do |backend|
                  input.fill(0xaa_u8)
                  input[n - 1] = 49_u8 unless input.empty?
                  packed.fill(0x77_u8)
                  first = SIMD.range_mask_packed(packed, input, 48_u8, 57_u8, backend: backend)
                  check(first == (n > 0 ? n - 1 : nil), "packed masks first #{n}/#{edge}/#{backend}")
                  expected = Bytes.new(packed.size)
                  expected[(n - 1) >> 3] = 1_u8 << ((n - 1) & 7) if n > 0
                  check(packed == expected, "packed masks packed #{n}/#{edge}/#{backend}")
                  SIMD.unpack_mask(selected, packed, backend: backend)
                  check(selected.count(0xff_u8) == (n > 0 ? 1 : 0), "packed masks unpack #{n}/#{edge}/#{backend}")
                  SIMD.pack_mask(packed, selected, backend: backend)
                  check(packed == expected, "packed masks repack #{n}/#{edge}/#{backend}")
                  a = Bytes.new(n, 0x15_u8)
                  b = Bytes.new(n, 0x39_u8)
                  SIMD.select_mask_packed(selected, packed, a, b, backend: backend)
                  check(n.times.all? { |i| selected[i] == (i == n - 1 ? 0x15_u8 : 0x39_u8) }, "packed masks selection #{n}/#{edge}/#{backend}")
                  SIMD.mask_not_packed(packed, packed, n, backend: backend)
                  check(n.times.all? { |i| ((packed[i >> 3] >> (i & 7)) & 1) == (i == n - 1 ? 0 : 1) }, "packed masks not #{n}/#{edge}/#{backend}")
                end
              end
            end
          end
        end
      end
    end

    # The generated select_byte_range and range_mask_packed graph kernels at both
    # protected-page edges, called without going through a manual dispatch/kernel.
    def self.verify_graph_selection(backends : Array(SIMD::Backend)) : Nil
      [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 255, 256, 4095, 4096, 4097].each do |n|
        [:left, :right].each do |edge|
          with_slice(n, edge) do |input|
            with_slice(n, edge) do |yes|
              with_slice(n, edge) do |no|
                with_slice(n, edge) do |dst|
                  with_slice((n + 7) // 8, edge) do |packed|
                    yes.fill(0x13_u8)
                    no.fill(0xc1_u8)
                    backends.each do |backend|
                      next if backend.scalar? || backend.neon? || backend.auto?
                      input.fill(0xff_u8)
                      input[n - 1] = 0x39_u8 unless input.empty?
                      expected = Bytes.new(n, 0xc1_u8)
                      expected[n - 1] = 0x13_u8 unless expected.empty?
                      first = if backend.avx2?
                                SIMD::X86::AVX2.select_byte_range_generated(dst, input, 0x30_u8, 0x39_u8, yes, no)
                              else
                                SIMD::X86::SSE2.select_byte_range_generated(dst, input, 0x30_u8, 0x39_u8, yes, no)
                              end
                      check(first == (n > 0 ? n - 1 : nil), "graph selection first #{n}/#{edge}/#{backend}")
                      check(dst == expected, "graph selection dst #{n}/#{edge}/#{backend}")
                      packed.fill(0xff_u8)
                      first = if backend.avx2?
                                SIMD::X86::AVX2.range_mask_packed_generated(packed, input, 0x30_u8, 0x39_u8)
                              else
                                SIMD::X86::SSE2.range_mask_packed_generated(packed, input, 0x30_u8, 0x39_u8)
                              end
                      check(first == (n > 0 ? n - 1 : nil), "graph selection packed first #{n}/#{edge}/#{backend}")
                      expected_packed = Bytes.new(packed.size, 0_u8)
                      expected_packed[(n - 1) >> 3] = 1_u8 << ((n - 1) & 7) if n > 0
                      check(packed == expected_packed, "graph selection packed #{n}/#{edge}/#{backend}")
                      # Exact alias must not permit a load after an output write.
                      input.fill(0xff_u8)
                      input[n - 1] = 0x39_u8 unless input.empty?
                      first = if backend.avx2?
                                SIMD::X86::AVX2.select_byte_range_generated(input, input, 0x30_u8, 0x39_u8, yes, no)
                              else
                                SIMD::X86::SSE2.select_byte_range_generated(input, input, 0x30_u8, 0x39_u8, yes, no)
                              end
                      check(first == (n > 0 ? n - 1 : nil), "graph selection alias first #{n}/#{edge}/#{backend}")
                      check(input == expected, "graph selection alias dst #{n}/#{edge}/#{backend}")
                    end
                  end
                end
              end
            end
          end
        end
      end
    end

    # Fused two-predicate graphs (classify_select, exclude_range): independently protected
    # inputs and destination, both edges, both Boolean modes and each exact destination alias.
    def self.verify_fused_predicates(backends : Array(SIMD::Backend)) : Nil
      [0, 1, 15, 16, 17, 31, 32, 33, 65, 257, 4095, 4096, 4097].each do |n|
        [:left, :right].each do |edge|
          with_slice(n, edge) do |input|
            with_slice(n, edge) do |yes|
              with_slice(n, edge) do |no|
                with_slice(n, edge) do |dst|
                  backends.each do |backend|
                    next unless backend.sse2? || backend.avx2?
                    [false, true].each do |exclude|
                      4.times do |alias_kind|
                        input.fill(255_u8)
                        input[n - 1] = 50_u8 if n > 0
                        yes.fill(19_u8)
                        no.fill(193_u8)
                        output = {dst, input, yes, no}[alias_kind]
                        first = if backend.avx2?
                                  exclude ? SIMD::X86::AVX2.exclude_range_generated(output, input, 48_u8, 90_u8, 65_u8, 90_u8, yes, no) : SIMD::X86::AVX2.classify_select_generated(output, input, 48_u8, 57_u8, 65_u8, 90_u8, yes, no)
                                else
                                  exclude ? SIMD::X86::SSE2.exclude_range_generated(output, input, 48_u8, 90_u8, 65_u8, 90_u8, yes, no) : SIMD::X86::SSE2.classify_select_generated(output, input, 48_u8, 57_u8, 65_u8, 90_u8, yes, no)
                                end
                        check(first == (n > 0 ? n - 1 : nil), "fused predicates first #{n}/#{edge}/#{backend}/#{exclude}/#{alias_kind}")
                        check(n.times.all? { |i| output[i] == (i == n - 1 ? 19_u8 : 193_u8) }, "fused predicates output #{n}/#{edge}/#{backend}/#{exclude}/#{alias_kind}")
                      end
                    end
                  end
                end
              end
            end
          end
        end
      end
    end

    # The compiler-fixtures/lowering-graphs.cr kernels (opt-in min/max range lowering, mask
    # xor/and/or graphs) at PROT_NONE boundaries. Independent oracle for three
    # inputs (one hit at the last byte, every byte a hit, no hit) and exact
    # aliases. 50 is a hit in every mode and 255 in none.
    def self.verify_lowering_graphs(backends : Array(SIMD::Backend)) : Nil
      [0, 1, 15, 16, 17, 31, 32, 33, 65, 257, 4095, 4096, 4097].each do |n|
        [:left, :right].each do |edge|
          with_slice(n, edge) do |input|
            with_slice(n, edge) do |yes|
              with_slice(n, edge) do |no|
                with_slice(n, edge) do |dst|
                  backends.each do |backend|
                    next unless backend.sse2? || backend.avx2?
                    [:or, :xor, :and, :exclude].each do |mode|
                      {:last, :all, :none}.each do |hits|
                        4.times do |alias_kind|
                          input.fill(hits == :all ? 50_u8 : 255_u8)
                          input[n - 1] = 50_u8 if hits == :last && !input.empty?
                          yes.fill(19_u8)
                          no.fill(193_u8)
                          output = {dst, input, yes, no}[alias_kind]
                          lb, hb = mode == :and ? {49_u8, 60_u8} : {65_u8, 90_u8}
                          first = if backend.avx2?
                                    case mode
                                    when :or      then SIMD::X86::AVX2.lowering_union_minmax(output, input, 48_u8, 57_u8, lb, hb, 0_u8, yes, no)
                                    when :xor     then SIMD::X86::AVX2.lowering_mask_xor(output, input, 48_u8, 57_u8, lb, hb, yes, no)
                                    when :and     then SIMD::X86::AVX2.lowering_mask_and(output, input, 48_u8, 57_u8, lb, hb, yes, no)
                                    else               SIMD::X86::AVX2.lowering_exclude_minmax(output, input, 48_u8, 57_u8, lb, hb, yes, no)
                                    end
                                  else
                                    case mode
                                    when :or      then SIMD::X86::SSE2.lowering_union_minmax(output, input, 48_u8, 57_u8, lb, hb, 0_u8, yes, no)
                                    when :xor     then SIMD::X86::SSE2.lowering_mask_xor(output, input, 48_u8, 57_u8, lb, hb, yes, no)
                                    when :and     then SIMD::X86::SSE2.lowering_mask_and(output, input, 48_u8, 57_u8, lb, hb, yes, no)
                                    else               SIMD::X86::SSE2.lowering_exclude_minmax(output, input, 48_u8, 57_u8, lb, hb, yes, no)
                                    end
                                  end
                          want_first = n == 0 || hits == :none ? nil : (hits == :all ? 0 : n - 1)
                          check(first == want_first, "lowering first #{n}/#{edge}/#{backend}/#{mode}/#{hits}/#{alias_kind}")
                          check(n.times.all? { |i| output[i] == ((hits == :all || (hits == :last && i == n - 1)) ? 19_u8 : 193_u8) }, "lowering output #{n}/#{edge}/#{backend}/#{mode}/#{hits}/#{alias_kind}")
                        end
                      end
                    end
                  end
                end
              end
            end
          end
        end
      end
    end

    # UInt16 word graphs u16_word_union and u16_word_arithmetic: independent protected
    # mappings for the input, selection arms and destination, including legal exact aliases.
    # Offsets are whole UInt16 elements; no half-word pointers are formed.
    def self.verify_word_graphs(backends : Array(SIMD::Backend)) : Nil
      lengths = [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257, 2048, 4094]
      lengths.each do |n|
        [:left, :right].each do |edge|
          [0, 1, 2].each do |offset|
            with_slice((n + offset) * 2, edge) do |raw_input|
              with_slice((n + offset) * 2, edge) do |raw_yes|
                with_slice((n + offset) * 2, edge) do |raw_no|
                  with_slice((n + offset) * 2, edge) do |raw_dst|
                    input = Slice(UInt16).new((raw_input.to_unsafe + offset * 2).as(Pointer(UInt16)), n)
                    yes = Slice(UInt16).new((raw_yes.to_unsafe + offset * 2).as(Pointer(UInt16)), n)
                    no = Slice(UInt16).new((raw_no.to_unsafe + offset * 2).as(Pointer(UInt16)), n)
                    dst = Slice(UInt16).new((raw_dst.to_unsafe + offset * 2).as(Pointer(UInt16)), n)
                    backends.each do |backend|
                      next unless backend.sse2? || backend.avx2?
                      [:union, :arithmetic].each do |mode|
                        4.times do |alias_kind|
                          input.fill(0x1111_u16)
                          yes.fill(mode == :arithmetic ? 0x2222_u16 : 0x8888_u16)
                          no.fill(0x7777_u16)
                          unless n == 0
                            if mode == :arithmetic
                              input[n - 1] = 0xffff_u16
                              yes[n - 1] = 1_u16
                            else
                              input[n - 1] = 0x8000_u16
                            end
                          end
                          output = {dst, input, yes, no}[alias_kind]
                          expected = Slice(UInt16).new(n)
                          first_expected = nil.as(Int32?)
                          n.times do |i|
                            match = if mode == :arithmetic
                                      (((input[i].to_u32 + yes[i].to_u32) & 65535_u32) == 0_u32) && input[i] != 0x1111_u16
                                    else
                                      input[i] == 0x8000_u16 || input[i] == 0xffff_u16
                                    end
                            first_expected ||= i if match
                            expected[i] = match ? yes[i] : no[i]
                          end
                          first = if backend.avx2?
                                    if mode == :arithmetic
                                      SIMD::X86::AVX2.u16_word_arithmetic(output, input, 0_u16, 0_u16, 0x1111_u16, 0x1111_u16, 0_u16, yes, no)
                                    else
                                      SIMD::X86::AVX2.u16_word_union(output, input, 0x8000_u16, 0x8000_u16, 0xffff_u16, 0xffff_u16, 0_u16, yes, no)
                                    end
                                  else
                                    if mode == :arithmetic
                                      SIMD::X86::SSE2.u16_word_arithmetic(output, input, 0_u16, 0_u16, 0x1111_u16, 0x1111_u16, 0_u16, yes, no)
                                    else
                                      SIMD::X86::SSE2.u16_word_union(output, input, 0x8000_u16, 0x8000_u16, 0xffff_u16, 0xffff_u16, 0_u16, yes, no)
                                    end
                                  end
                          check(first == first_expected, "word graphs first #{n}/#{edge}/#{offset}/#{backend}/#{mode}/#{alias_kind}")
                          check(output == expected, "word graphs data #{n}/#{edge}/#{offset}/#{backend}/#{mode}/#{alias_kind}")
                        end
                      end
                    end
                  end
                end
              end
            end
          end
        end
      end
    end

    # unpack_mask and select_mask_packed: guard the packed source, both selected inputs,
    # and output in distinct mappings. One vector byte over either boundary must fault.
    def self.verify_packed_selection(backends : Array(SIMD::Backend)) : Nil
      [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097].each do |n|
        [:left, :right].each do |edge|
          with_slice((n + 7) // 8, edge) do |packed|
            with_slice(n, edge) do |yes|
              with_slice(n, edge) do |no|
                with_slice(n, edge) do |dst|
                  packed.size.times { |i| packed[i] = (i * 19 + 0xa5).to_u8! }
                  packed[packed.size - 1] &= 0xff_u8 >> (8 - (n & 7)) if (n & 7) != 0
                  n.times do |i|
                    yes[i] = (i * 11 + 73).to_u8!
                    no[i] = (i * 31 + 5).to_u8!
                  end
                  backends.each do |backend|
                    SIMD.unpack_mask(dst, packed, backend: backend)
                    check(n.times.all? { |i| dst[i] == ((packed[i >> 3] & (1_u8 << (i & 7))) != 0 ? 0xff_u8 : 0_u8) }, "packed selection unpack guard #{n}/#{edge}/#{backend}")
                    SIMD.select_mask_packed(dst, packed, yes, no, backend: backend)
                    check(n.times.all? { |i| dst[i] == ((packed[i >> 3] & (1_u8 << (i & 7))) != 0 ? yes[i] : no[i]) }, "packed selection selection guard #{n}/#{edge}/#{backend}")
                  end
                end
              end
            end
          end
        end
      end
    end


    # PROT_NONE guard-page coverage for the public numeric compute methods and the
    # element-type overloads that the checks above do not reach.
    def self.verify_numeric_complete(backends : Array(SIMD::Backend)) : Nil
      sizes = [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257]
      sizes.each do |n|
        [:left, :right].each do |edge|
          {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64] %}
            with_slice(n * sizeof({{type}}), edge) do |a_mem|
              with_slice(n * sizeof({{type}}), edge) do |b_mem|
                with_slice(n * sizeof({{type}}), edge) do |dst_mem|
                  a = Slice({{type}}).new(a_mem.to_unsafe.as(Pointer({{type}})), n)
                  b = Slice({{type}}).new(b_mem.to_unsafe.as(Pointer({{type}})), n)
                  dst = Slice({{type}}).new(dst_mem.to_unsafe.as(Pointer({{type}})), n)
                  ref = Slice({{type}}).new(n)
                  n.times do |i|
                    a[i] = {{type}}.new!(i.to_u64 &* 11_400_714_819_323_198_485_u64 &+ 3_u64)
                    b[i] = {{type}}.new!(i.to_u64 &* 6_364_136_223_846_793_005_u64 &+ 17_u64)
                  end
                  {% for op in [:add, :sub, :bit_and, :bit_or, :bit_xor] %}
                    SIMD::Scalar.{{op.id}}(ref, a, b)
                    backends.each do |backend|
                      SIMD.{{op.id}}(dst, a, b, backend: backend)
                      check(dst == ref, "numeric {{op}} {{type}} #{n}/#{edge}/#{backend}")
                    end
                  {% end %}
                  {% if type == Int16 || type == UInt16 %}
                    SIMD::Scalar.mul(ref, a, b)
                    backends.each do |backend|
                      SIMD.mul(dst, a, b, backend: backend)
                      check(dst == ref, "numeric mul {{type}} #{n}/#{edge}/#{backend}")
                    end
                  {% end %}
                  {% if type == Int8 || type == UInt8 || type == Int16 || type == UInt16 %}
                    {% for op in [:min, :max, :add_saturating, :sub_saturating] %}
                      SIMD::Scalar.{{op.id}}(ref, a, b)
                      backends.each do |backend|
                        SIMD.{{op.id}}(dst, a, b, backend: backend)
                        check(dst == ref, "numeric {{op}} {{type}} #{n}/#{edge}/#{backend}")
                      end
                    {% end %}
                  {% end %}
                end
              end
            end
          {% end %}

          {% for type in [Float32, Float64] %}
            with_slice(n * sizeof({{type}}), edge) do |a_mem|
              with_slice(n * sizeof({{type}}), edge) do |b_mem|
                with_slice(n * sizeof({{type}}), edge) do |dst_mem|
                  a = Slice({{type}}).new(a_mem.to_unsafe.as(Pointer({{type}})), n)
                  b = Slice({{type}}).new(b_mem.to_unsafe.as(Pointer({{type}})), n)
                  dst = Slice({{type}}).new(dst_mem.to_unsafe.as(Pointer({{type}})), n)
                  ref = Slice({{type}}).new(n)
                  divisors = [{{type}}.new(0.5), {{type}}.new(1.0), {{type}}.new(2.0), {{type}}.new(4.0), {{type}}.new(-2.0)]
                  n.times do |i|
                    a[i] = {{type}}.new((i % 17) - 8) * {{type}}.new(0.5)
                    b[i] = divisors[i % divisors.size]
                  end
                  {% if type == Float64 %}
                    SIMD::Scalar.add(ref, a, b)
                    backends.each do |backend|
                      SIMD.add(dst, a, b, backend: backend)
                      check(dst == ref, "numeric add {{type}} #{n}/#{edge}/#{backend}")
                    end
                    SIMD::Scalar.mul(ref, a, b)
                    backends.each do |backend|
                      SIMD.mul(dst, a, b, backend: backend)
                      check(dst == ref, "numeric mul {{type}} #{n}/#{edge}/#{backend}")
                    end
                  {% end %}
                  SIMD::Scalar.sub(ref, a, b)
                  backends.each do |backend|
                    SIMD.sub(dst, a, b, backend: backend)
                    check(dst == ref, "numeric sub {{type}} #{n}/#{edge}/#{backend}")
                  end
                  SIMD::Scalar.div(ref, a, b)
                  backends.each do |backend|
                    SIMD.div(dst, a, b, backend: backend)
                    check(dst == ref, "numeric div {{type}} #{n}/#{edge}/#{backend}")
                  end
                end
              end
            end
          {% end %}
        end
      end
    end

    # PROT_NONE guard-page coverage for packed mask algebra
    # and UInt16 packed mask pack/unpack/select operations.
    def self.verify_packed_masks_complete(backends : Array(SIMD::Backend)) : Nil
      sizes = [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 257]
      sc = SIMD::Backend::Scalar
      sizes.each do |n|
        pbytes = (n + 7) // 8
        tail_mask = (n & 7) == 0 ? 0xff_u8 : (0xff_u8 >> (8 - (n & 7)))
        [:left, :right].each do |edge|
          with_slice(pbytes, edge) do |a|
            with_slice(pbytes, edge) do |b|
              with_slice(pbytes, edge) do |dst|
                pbytes.times do |i|
                  a[i] = (i * 29 + 0xa5).to_u8!
                  b[i] = (i * 47 + 0x5c).to_u8!
                end
                if pbytes > 0
                  a[pbytes - 1] &= tail_mask
                  b[pbytes - 1] &= tail_mask
                end
                ref = Bytes.new(pbytes)
                {% for op in [:mask_and_packed, :mask_or_packed, :mask_xor_packed, :mask_andnot_packed] %}
                  SIMD.{{op.id}}(ref, a, b, n, backend: sc)
                  backends.each do |bk|
                    SIMD.{{op.id}}(dst, a, b, n, backend: bk)
                    check(dst == ref, "packed {{op}} #{n}/#{edge}/#{bk}")
                  end
                {% end %}
              end
            end
          end

          with_slice(pbytes, edge) do |packed|
            with_slice(n * 2, edge) do |lanes_raw|
              with_slice(n * 2, edge) do |yes_raw|
                with_slice(n * 2, edge) do |no_raw|
                  with_slice(n * 2, edge) do |out_raw|
                    lanes_u16 = Slice(UInt16).new(lanes_raw.to_unsafe.as(Pointer(UInt16)), n)
                    yes_u16 = Slice(UInt16).new(yes_raw.to_unsafe.as(Pointer(UInt16)), n)
                    no_u16 = Slice(UInt16).new(no_raw.to_unsafe.as(Pointer(UInt16)), n)
                    out_u16 = Slice(UInt16).new(out_raw.to_unsafe.as(Pointer(UInt16)), n)
                    n.times do |i|
                      lanes_u16[i] = ((i * 7 + n) % 3 == 0) ? 0xffff_u16 : 0_u16
                      yes_u16[i] = (i.to_u32 &* 131_u32 &+ 0x1234_u32).to_u16!
                      no_u16[i] = (i.to_u32 &* 257_u32 &+ 0x5678_u32).to_u16!
                    end
                    ref_packed = Bytes.new(pbytes)
                    ref_unpacked = Slice(UInt16).new(n)
                    ref_selected = Slice(UInt16).new(n)
                    SIMD.pack_mask_u16(ref_packed, lanes_u16, backend: sc)
                    SIMD.unpack_mask_u16(ref_unpacked, ref_packed, backend: sc)
                    SIMD.select_mask_packed_u16(ref_selected, ref_packed, yes_u16, no_u16, backend: sc)
                    backends.each do |bk|
                      SIMD.pack_mask_u16(packed, lanes_u16, backend: bk)
                      check(packed == ref_packed, "pack_mask_u16 #{n}/#{edge}/#{bk}")
                      SIMD.unpack_mask_u16(out_u16, packed, backend: bk)
                      check(out_u16 == ref_unpacked, "unpack_mask_u16 #{n}/#{edge}/#{bk}")
                      SIMD.select_mask_packed_u16(out_u16, packed, yes_u16, no_u16, backend: bk)
                      check(out_u16 == ref_selected, "select_mask_packed_u16 #{n}/#{edge}/#{bk}")
                    end
                  end
                end
              end
            end
          end
        end
      end
    end

    def self.verify_readonly(backends : Array(SIMD::Backend)) : Nil
      memory = LibC.mmap(Pointer(Void).null, PAGE_SIZE, LibC::PROT_NONE, LibC::MAP_PRIVATE | LibC::MAP_ANON, -1, 0)
      raise "readonly mmap failed" if memory.address == UInt64::MAX
      begin
        dst = Slice(UInt32).new(memory.as(Pointer(UInt32)), 64, read_only: true)
        input = Slice(UInt32).new(64, 7_u32)
        backends.each do |backend|
          rejected = false
          begin
            SIMD.bit_not(dst, input, backend: backend)
          rescue ArgumentError
            rejected = true
          end
          check(rejected, "readonly permission before inaccessible output #{backend}")
          rejected = false
          begin
            SIMD.select_bits(dst, input, input, input, backend: backend)
          rescue ArgumentError
            rejected = true
          end
          check(rejected, "readonly select before inaccessible output #{backend}")
          packed_readonly = Slice(UInt8).new(memory.as(Pointer(UInt8)), 8, read_only: true)
          rejected = false
          begin
            SIMD.range_mask_packed(packed_readonly, Bytes.new(64, 1_u8), 0_u8, 2_u8, backend: backend)
          rescue ArgumentError
            rejected = true
          end
          check(rejected, "packed masks readonly packed mask before inaccessible output #{backend}")
        end
      ensure
        LibC.munmap(memory, PAGE_SIZE)
      end
    end

    def self.run : Nil
      raise "unexpected page size" if PAGE_SIZE <= 0 || (PAGE_SIZE & (PAGE_SIZE - 1)) != 0
      # `Auto` and every explicit backend this CPU/OS accepts, in tier order
      # (docs/PLAN.md D7; specs use `explicit_backends` from spec-helper).
      backends = [SIMD::Backend::Auto] + [
        SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::SSE41,
        SIMD::Backend::AVX2, SIMD::Backend::AVX512, SIMD::Backend::NEON, SIMD::Backend::SVE,
      ].select { |b| SIMD::CPU.supported?(b) }
      LENGTHS.each do |size|
        [:left, :right].each do |edge|
          with_slice(size, edge) do |input|
            with_slice(size, edge) do |other|
              backends.each do |backend|
                verify(input, other, backend, "#{size}/#{edge}/#{backend}")
              end
            end
          end
        end
      end
      verify_typed(backends)
      verify_extensions(backends)
      verify_indexed(backends)
      backends.each { |backend| @@checks += Test::Support::MaskedGuards.check(backend) }
      verify_bitwise(backends)
      verify_float_bits(backends)
      verify_float_extrema(backends)
      verify_select_byte_range(backends)
      verify_packed_masks(backends)
      verify_packed_selection(backends)
      verify_graph_selection(backends)
      verify_fused_predicates(backends)
      verify_lowering_graphs(backends)
      verify_word_graphs(backends)
      verify_numeric_complete(backends)
      verify_packed_masks_complete(backends)
      verify_readonly(backends)
      puts "BYTE SCAN GUARD PASS: #{@@checks} assertions, #{LENGTHS.size} lengths, #{backends.size} backends, 2 edges, page=#{PAGE_SIZE}"
    end

    def self.negative_control : Nil
      memory = LibC.mmap(nil, PAGE_SIZE, LibC::PROT_NONE, LibC::MAP_PRIVATE | LibC::MAP_ANONYMOUS, -1, 0)
      raise "mmap failed" if memory == LibC::MAP_FAILED
      # Read exactly one byte from the protected page. This process must die
      # with SIGSEGV (not print the marker below).
      STDERR.puts "negative read: #{memory.as(Pointer(UInt8)).value}"
      raise "guard page incorrectly readable"
    end
  end

  if ARGV == ["--negative-read"]
    Guard::Scan.negative_control
  elsif ARGV.empty?
    Guard::Scan.run
  else
    raise "usage: byte-scan-guard-pages [--negative-read]"
  end
{% else %}
  abort "Byte-scan guard-page probe currently supports Linux x86-64 only"
{% end %}
