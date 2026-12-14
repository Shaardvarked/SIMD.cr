# Enter the native checker before Crystal initializes user code.
require "./w1b_probe"

lib LibFrames
  fun w1a_start(argc : Int32, argv : UInt8**) : Int32
end

fun main(argc : Int32, argv : UInt8**) : Int32
  status = LibFrames.w1a_start(argc, argv)
  return status unless status == -1
  Crystal.main(argc, argv)
end
