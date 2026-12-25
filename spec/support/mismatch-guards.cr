require "./guard-page"

# Shared by the portable byte-search spec and the Linux Arm guard runner.
module Test::Support::MismatchGuards
  # The two operands need independent mappings even when both touch the
  # same edge. The end mapping also has a readable page boundary halfway
  # through it, so a split load can be paired with a guarded peer.
  private def self.with_bounds(& : UInt8*, UInt8* ->)
    Test::Support.with_guarded_start do |first|
      Test::Support.with_guarded_end do |last|
        yield first, last
      end
    end
  end

  private def self.placements(first, last, page, n)
    starts = [first, last - n]
    if n == 65 || n == page
      # Exclusive ends 1..15 split the first reverse window, 17..31
      # split the second. Include the flush ends around both windows.
      boundary = last - page
      (0..32).each { |k| starts << boundary + k - n }
      if page >= 4101
        starts << boundary + 4099 - n << boundary + 4101 - n
      end
    end
    starts
  end

  private def self.check_pair(a, b, expected, backend, i, j)
    forward = SIMD.last_mismatch(a, b, backend: backend)
    swapped = SIMD.last_mismatch(b, a, backend: backend)
    unless forward == expected && swapped == expected
      raise "last_mismatch expected #{expected.inspect}, got #{forward.inspect}/#{swapped.inspect} at #{a.size} bytes, placements #{i}/#{j}, #{backend}"
    end
    2
  end

  def self.check(backend : SIMD::Backend) : Int32
    page = Test::Support.guarded_bytes // 2
    checks = 0
    with_bounds do |a_start, a_end|
      with_bounds do |b_start, b_end|
        {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513, page - 1, page, page + 1}.each do |n|
          left = placements(a_start, a_end, page, n)
          right = placements(b_start, b_end, page, n)
          left.each_with_index do |p, i|
            a = Bytes.new(p, n).fill(0_u8)
            right.each_with_index do |q, j|
              b = Bytes.new(q, n).fill(0_u8)
              checks += check_pair(a, b, nil, backend, i, j)
              next if n == 0
              b[0] = 1_u8
              checks += check_pair(a, b, 0, backend, i, j)
              {0, 1, 7, 8, 14, 15, 16, 17, 31, 32}.each do |depth|
                break if depth >= n
                at = n - 1 - depth
                a[at] = 2_u8
                checks += check_pair(a, b, at, backend, i, j)
                a[at] = 0_u8
              end
            end
          end
        end
      end
    end
    checks
  end
end
