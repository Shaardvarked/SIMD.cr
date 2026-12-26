require "../src/SIMD"

# Times several forms of one comparison side by side, to find out why
# `first_mismatch` is slower than `equal_bytes?` on Zen 5 although both call the
# same kernel. Only this bench branch has it. Every loop is the one in
# benchmark-versus-C.cr. ns per call, the median of 41 samples.
alias Kernel = SIMD::X86::AVX2

# As the library's helper: one test, then a jump to the kernel.
{% for name in %w(helper helper_again) %}
  @[NoInline]
  def {{name.id}}(left : Bytes, right : Bytes) : Int32?
    return Kernel.first_mismatch(left, right) if left.size <= SIMD::CPU.direct_avx2_max
    SIMD.first_mismatch(left, right, backend: SIMD::Backend::Scalar)
  end
{% end %}

# The same with its result behind a call that returns here, not to the loop.
@[NoInline]
def helper_with_return(left : Bytes, right : Bytes) : Int32?
  result = Kernel.first_mismatch(left, right)
  asm("nop" :::: "volatile")
  result
end

macro loops(name, &call)
  # Two identical copies: if they differ, the place of the loop matters.
  {% for copy in %w(a b) %}
    @[NoInline]
    def {{name.id}}_{{copy.id}}(first : Pointer(UInt8), second : Pointer(UInt8), bytes : Int32, rows : Int32, repeats : Int32) : Int64
      total = 0_i64
      repeats.times do
        rows.times do |y|
          a = Slice.new(first + y &* bytes, bytes)
          b = Slice.new(second + y &* bytes, bytes)
          total = total &* 31 &+ ({{call.body}})
        end
      end
      total
    end
  {% end %}
end

loops(:position) { (SIMD.first_mismatch(a, b) || bytes) // 16 }
loops(:position_unscaled) { SIMD.first_mismatch(a, b) || -1 }
loops(:position_only_nil) { SIMD.first_mismatch(a, b).nil? ? 0 : 1 }
loops(:position_branch) { (i = SIMD.first_mismatch(a, b)) ? SIMD::X86::AVX2.kept(i) : bytes // 16 }
loops(:equality) { SIMD.equal_bytes?(a, b) ? 0 : 1 }
loops(:direct_position) { (Kernel.first_mismatch(a, b) || bytes) // 16 }
loops(:direct_only_nil) { Kernel.first_mismatch(a, b).nil? ? 0 : 1 }
loops(:other_helper) { (helper(a, b) || bytes) // 16 }
loops(:third_helper) { (helper_again(a, b) || bytes) // 16 }
loops(:returning_helper) { (helper_with_return(a, b) || bytes) // 16 }
loops(:dispatcher) { (SIMD.first_mismatch(a, b, backend: SIMD::Backend::AVX2) || bytes) // 16 }

module SIMD::X86::AVX2
  # Keeps LLVM from turning the branch on `nil` into a conditional move.
  @[AlwaysInline]
  def self.kept(value : Int32) : Int32
    asm("" : "=r"(value) : "0"(value) :: "volatile")
    value // 16
  end
end

{% begin %}
  {% names = %w(position position_unscaled position_only_nil position_branch equality direct_position direct_only_nil other_helper third_helper returning_helper dispatcher) %}
  puts "%-22s%s" % {"ns per call, copy a/b", {1, 4, 8, 20}.map { |blocks| "%14s" % "#{16 * blocks} B" }.join}
  lines = {} of String => Array(String)
  {1, 4, 8, 20}.each do |blocks|
    bytes = 16 * blocks
    rows = 64
    left = Bytes.new(rows * bytes) { |i| (i &* 37).to_u8! }
    right = left.dup
    times = Hash(String, Array(Float64)).new { |hash, key| hash[key] = [] of Float64 }
    calls = {
      {% for name in names %}
        {% for copy in %w(a b) %}
          "{{name.id}} {{copy.id}}" => ->(n : Int32) { {{name.id}}_{{copy.id}}(left.to_unsafe, right.to_unsafe, bytes, rows, n) },
        {% end %}
      {% end %}
    }
    # Interleaved, so that a change of clock speed reaches every form.
    41.times do
      calls.each do |name, call|
        start = Time.instant
        call.call(400)
        times[name] << (Time.instant - start).total_nanoseconds / (400 * rows)
      end
    end
    {% for name in names %}
      medians = {"a", "b"}.map { |copy| times["{{name.id}} #{copy}"].sort![20] }
      (lines["{{name.id}}"] ||= [] of String) << "%6.2f/%5.2f" % medians
    {% end %}
  end
  lines.each { |name, cells| puts "%-22s%s" % {name, cells.map { |cell| "%14s" % cell }.join} }
{% end %}
