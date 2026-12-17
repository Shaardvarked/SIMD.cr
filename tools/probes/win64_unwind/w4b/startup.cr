# The frame path in w1c_probe exits inside w1a_start before Crystal.main.
require "../w1c_probe"

lib LibQualification
  fun w4_initialized(argc : Int32, argv : UInt8**, raw : UInt32, effective : UInt32) : Int32
end

# Top level executes after the module initializers. Never expose kernel adapters.
exit LibQualification.w4_initialized(ARGC_UNSAFE, ARGV_UNSAFE, SIMD::CPU.hardware_features.value.to_u32!,
  SIMD::CPU.features.value.to_u32!)
