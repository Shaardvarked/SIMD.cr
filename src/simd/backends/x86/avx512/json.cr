# x86-64 json kernels for the avx512 tier, originally split from
# backends/x86/json.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::X86::JSON
  # Classifies 64 bytes at `ptr` using AVX-512BW and writes the 5 bitmasks into `out_masks`:
  #   out_masks[0] = bs_bits ('\\')
  #   out_masks[1] = quote_bits ('"')
  #   out_masks[2] = op_bits ('{', '}', '[', ']', ':', ',')
  #   out_masks[3] = ws_bits (0x20, 0x09, 0x0A, 0x0D)
  #   out_masks[4] = ctrl_bits (< 0x20)
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl")]
  def self.classify_64_avx512(ptr : Pointer(UInt8), out_masks : Pointer(UInt64)) : Nil
    lut = LUT_AVX512.to_unsafe
    ctrl_limit = 0x20_u32
    asm("vmovdqu8 ($0), %zmm0
         vmovdqu8 192($1), %zmm1
         vpcmpeqb %zmm1, %zmm0, %k1
         kmovq %k1, 0($2)
         vmovdqu8 256($1), %zmm1
         vpcmpeqb %zmm1, %zmm0, %k2
         kmovq %k2, 8($2)
         vpbroadcastb $3, %zmm1
         vpcmpub $$1, %zmm1, %zmm0, %k3
         kmovq %k3, 32($2)
         vmovdqu8 0($1), %zmm2
         vmovdqu8 64($1), %zmm3
         vmovdqu8 128($1), %zmm4
         vpandq %zmm4, %zmm0, %zmm1
         vpshufb %zmm1, %zmm2, %zmm1
         vpsrlw $$4, %zmm0, %zmm5
         vpandq %zmm4, %zmm5, %zmm5
         vpshufb %zmm5, %zmm3, %zmm5
         vpandq %zmm5, %zmm1, %zmm1
         vmovdqu8 384($1), %zmm2
         vptestmb %zmm2, %zmm1, %k4
         kmovq %k4, 16($2)
         vmovdqu8 448($1), %zmm3
         vptestmb %zmm3, %zmm1, %k5
         kmovq %k5, 24($2)
         vzeroupper"
            :
: "r"(ptr), "r"(lut), "r"(out_masks), "r"(ctrl_limit)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "k3", "k4", "k5", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
  end
end
