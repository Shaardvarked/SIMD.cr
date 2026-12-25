# Compiled into the QEMU spec binary by SVE-spec.sh. Check both lengths in
# the thread that runs the specs, even when SIMD_DISABLE_FEATURES hides them.
{% if flag?(:aarch64) && flag?(:linux) %}
  @[TargetFeature("+sve,+sme")]
  private def check_vector_lengths
    sve = sme = 0_i64
    asm("rdvl $0, #1
         rdsvl $1, #1"
            : "=r"(sve), "=r"(sme) ::: "volatile")
    actual = {sve * 8, sme * 8}
    expected = {ENV["SIMD_EXPECT_SVE_BITS"].to_i, ENV["SIMD_EXPECT_SME_BITS"].to_i}
    puts "== SVE #{actual[0]} bits, SME #{actual[1]} bits, disabled features #{ENV["SIMD_DISABLE_FEATURES"]?.presence || "none"}"
    abort "Unexpected SVE/SME lengths, expected #{expected} bits" unless actual == expected
  end

  check_vector_lengths
{% end %}
