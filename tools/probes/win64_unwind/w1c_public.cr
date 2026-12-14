# The same 17 public roots as the static distance consumer.
require "./distances"

lib PublicTest
  fun w1c_public(hardware : UInt64, features : UInt64, traced : Int32) : Int32
end

STDERR.sync = true
exit PublicTest.w1c_public(SIMD::CPU.hardware_features.value.to_u64,
  SIMD::CPU.features.value.to_u64, SIMD::CPU.trace? ? 1 : 0)
