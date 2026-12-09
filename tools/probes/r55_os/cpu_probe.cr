# CPU detection probe: prints what SIMD::CPU detected. Run natively in CI on Windows
# (r15-native-win64) and Intel macOS (r55-native-macos-x64).
require "../../../src/simd/core"

puts "features #{SIMD::CPU.hardware_features}"
puts "avx512 #{SIMD::CPU.avx512?}"
puts "avx512_vnni #{SIMD::CPU.avx512_vnni?}"
