# The supervisor sends the frozen launch digest followed by the image SHA.
# Keep this outside the Gate B measurement code and its status intervals.
lib LibW4Pair
  fun w4_pair_identity(header : UInt8*, challenge : UInt8*, image : UInt8*) : Int32
end

header = Bytes.new(208, 0_u8)
challenge = Bytes.new(64)
image = Bytes.new(65, 0_u8)
STDIN.read_fully(challenge)
STDIN.read_fully(image[0, 64])
raise "pair identity" unless STDIN.read_byte.nil? && LibW4Pair.w4_pair_identity(header, challenge, image) == 1
STDOUT.write(header)

require "./numeric_prerequisite"
