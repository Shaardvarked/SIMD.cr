module SIMDTestSupport
  {% if flag?(:x86_64) %}
    # Fills xmm0..xmm15 with all-ones (NaN in every float lane).
    def self.poison_xmm : Nil
      asm(
        "pcmpeqd %xmm0, %xmm0\npcmpeqd %xmm1, %xmm1\npcmpeqd %xmm2, %xmm2\npcmpeqd %xmm3, %xmm3\npcmpeqd %xmm4, %xmm4\npcmpeqd %xmm5, %xmm5\npcmpeqd %xmm6, %xmm6\npcmpeqd %xmm7, %xmm7\npcmpeqd %xmm8, %xmm8\npcmpeqd %xmm9, %xmm9\npcmpeqd %xmm10, %xmm10\npcmpeqd %xmm11, %xmm11\npcmpeqd %xmm12, %xmm12\npcmpeqd %xmm13, %xmm13\npcmpeqd %xmm14, %xmm14\npcmpeqd %xmm15, %xmm15"
 ::: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
     "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15" : "volatile"
      )
    end

    # Fills zmm0..zmm31 and opmask registers k1..k3 with all-ones without
    # vzeroupper, so the upper 384 bits of zmm0..zmm15 stay poisoned into the
    # kernel under test (every AVX2/AVX-512 kernel emits vzeroupper on exit;
    # legacy SSE2/SSE4.1 spec callers of poison_for_cpu accept the minor
    # spec-only AVX-SSE transition overhead).
    # Clobbering xmm0..xmm15 (instead of zmm0..zmm15) prevents LLVM's
    # X86VZeroUpperPass from auto-inserting vzeroupper before retq while still
    # preserving Win64 xmm6..xmm15 callee-save spills.
    @[TargetFeature("+avx512f,+avx512bw")]
    def self.poison_zmm : Nil
      return unless SIMD::CPU.avx512?
      asm(
        "vpternlogd $$0xFF, %zmm0, %zmm0, %zmm0\nvpternlogd $$0xFF, %zmm1, %zmm1, %zmm1\nvpternlogd $$0xFF, %zmm2, %zmm2, %zmm2\nvpternlogd $$0xFF, %zmm3, %zmm3, %zmm3\nvpternlogd $$0xFF, %zmm4, %zmm4, %zmm4\nvpternlogd $$0xFF, %zmm5, %zmm5, %zmm5\nvpternlogd $$0xFF, %zmm6, %zmm6, %zmm6\nvpternlogd $$0xFF, %zmm7, %zmm7, %zmm7\nvpternlogd $$0xFF, %zmm8, %zmm8, %zmm8\nvpternlogd $$0xFF, %zmm9, %zmm9, %zmm9\nvpternlogd $$0xFF, %zmm10, %zmm10, %zmm10\nvpternlogd $$0xFF, %zmm11, %zmm11, %zmm11\nvpternlogd $$0xFF, %zmm12, %zmm12, %zmm12\nvpternlogd $$0xFF, %zmm13, %zmm13, %zmm13\nvpternlogd $$0xFF, %zmm14, %zmm14, %zmm14\nvpternlogd $$0xFF, %zmm15, %zmm15, %zmm15\nvpternlogd $$0xFF, %zmm16, %zmm16, %zmm16\nvpternlogd $$0xFF, %zmm17, %zmm17, %zmm17\nvpternlogd $$0xFF, %zmm18, %zmm18, %zmm18\nvpternlogd $$0xFF, %zmm19, %zmm19, %zmm19\nvpternlogd $$0xFF, %zmm20, %zmm20, %zmm20\nvpternlogd $$0xFF, %zmm21, %zmm21, %zmm21\nvpternlogd $$0xFF, %zmm22, %zmm22, %zmm22\nvpternlogd $$0xFF, %zmm23, %zmm23, %zmm23\nvpternlogd $$0xFF, %zmm24, %zmm24, %zmm24\nvpternlogd $$0xFF, %zmm25, %zmm25, %zmm25\nvpternlogd $$0xFF, %zmm26, %zmm26, %zmm26\nvpternlogd $$0xFF, %zmm27, %zmm27, %zmm27\nvpternlogd $$0xFF, %zmm28, %zmm28, %zmm28\nvpternlogd $$0xFF, %zmm29, %zmm29, %zmm29\nvpternlogd $$0xFF, %zmm30, %zmm30, %zmm30\nvpternlogd $$0xFF, %zmm31, %zmm31, %zmm31\nkxnorq %k0, %k0, %k1\nkxnorq %k0, %k0, %k2\nkxnorq %k0, %k0, %k3"
 ::: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
     "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
     "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23",
     "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31",
     "k1", "k2", "k3" : "volatile"
      )
    end
  {% else %}
    def self.poison_xmm : Nil
    end

    def self.poison_zmm : Nil
    end
  {% end %}

  def self.poison_for_cpu : Nil
    if SIMD::CPU.avx512?
      poison_zmm
    else
      poison_xmm
    end
  end
end
