require "../src/SIMD"

# Cookbook example: the bounding rectangle of the pixels that differ between
# two RGBA frames, or nil if they are equal.
#
# Searching every row from both ends repeats work, most of all when the whole
# frame changed. This grows one box instead:
# 1. The first difference in the frame gives the top row.
# 2. Whole rows compared from the bottom up give the last changed row.
# 3. Each row between them is searched only outside the box so far, and the
#    search stops once the box is as wide as the frame.
#
# Both frames must hold `width * height * 4` bytes.
module Image::Changes
  record Rectangle, x : Int32, y : Int32, width : Int32, height : Int32

  def self.rectangle(previous : Bytes, current : Bytes, width : Int32, height : Int32) : Rectangle?
    expected = width.to_i64 * height * 4
    unless previous.size == expected && current.size == expected
      raise ArgumentError.new("frames must be #{width}x#{height}x4 bytes")
    end
    return nil unless first = SIMD.first_mismatch(previous, current)

    stride = width * 4
    top = first // stride
    left = right = (first - top * stride) // 4
    bottom = height - 1
    while bottom > top && SIMD.equal_bytes?(previous[bottom * stride, stride], current[bottom * stride, stride])
      bottom -= 1
    end

    (top..bottom).each do |y|
      row = y * stride
      if left > 0 && (found = SIMD.first_mismatch(previous[row, left * 4], current[row, left * 4]))
        left = found // 4
      end
      if right < width - 1
        # Test forward first: most rows end here, and the forward scan reads
        # more bytes per step than `last_mismatch`.
        outside = (right + 1) * 4
        a = previous[row + outside, stride - outside]
        b = current[row + outside, stride - outside]
        unless SIMD.equal_bytes?(a, b)
          right += 1 + SIMD.last_mismatch(a, b).not_nil! // 4
        end
      end
      break if left == 0 && right == width - 1
    end
    Rectangle.new(left, top, right - left + 1, bottom - top + 1)
  end

  # Every pixel, one at a time. Checks the version above.
  def self.reference(previous : Bytes, current : Bytes, width : Int32, height : Int32) : Rectangle?
    left, top, right, bottom = width, height, -1, -1
    height.times do |y|
      width.times do |x|
        at = (y * width + x) * 4
        next if previous[at, 4] == current[at, 4]
        left, right = {left, x}.min, {right, x}.max
        top, bottom = {top, y}.min, {bottom, y}.max
      end
    end
    right < 0 ? nil : Rectangle.new(left, top, right - left + 1, bottom - top + 1)
  end
end

random = Random.new(42)
checked = 0
2_000.times do |round|
  width, height = 1 + random.rand(70), 1 + random.rand(12)
  previous = Bytes.new(width * height * 4) { random.rand(256).to_u8 }
  current = previous.dup
  case round % 5
  when 0 # equal frames
  when 1 then current.map! { |byte| byte ^ 1 }
  when 2 then (width * height).times { |pixel| current[pixel * 4 + 3] ^= 1 }
  when 3 then current[random.rand(current.size)] ^= 0x80
  else        (1 + random.rand(5)).times { current[random.rand(current.size)] ^= 1 }
  end
  found = Image::Changes.rectangle(previous, current, width, height)
  unless found == Image::Changes.reference(previous, current, width, height)
    raise "#{width}x#{height}, round #{round}: got #{found}"
  end
  checked += 1
end
puts "Changed rectangles agree with the pixel-by-pixel reference on #{checked} frames"
