# CPU and OS feature detection is independent of the kernels. An optional machine
# instruction runs only once both its CPU support and its OS support are known.
module SIMD::CPU
  @[Flags]
  enum Feature : UInt32
    SSE2
    SSSE3
    SSE41
    AVX2
    POPCNT
    AVX512
    NEON
    AVX512VNNI
    AVXVNNI
    FMA
    AVX512VBMI
    AVX512POPCNT
    DOTPROD
    I8MM
    SVE
    SVE2
    BMI2
    AVX512CD
    AVX512VBMI2
    PCLMULQDQ
    VPCLMULQDQ
    GFNI
    PMULL
    F16C
    AVX512BF16
    AVX512FP16
    FP16
    BF16
    SME
    SME_F64F64
    SME2
    # Part of AVX2, with a switch of its own: see `CPU.vpmaskmov?`. This is the
    # last of 32 bits, so one more feature needs `UInt64`.
    VPMASKMOV

    # Crystal underscores `I8MM` to `i8_mm?` and `F16C` to `f16_c?`; these
    # aliases use the standard feature names.
    def i8mm? : Bool
      i8_mm?
    end

    def f16c? : Bool
      f16_c?
    end

    # Crystal underscores `SME_F64F64` to `sme_f64_f64?`.
    def sme_f64f64? : Bool
      sme_f64_f64?
    end
  end

  {% if flag?(:darwin) %}
    # :nodoc:
    private lib Darwin
      fun sysctlbyname(name : UInt8*, oldp : Void*, oldlenp : LibC::SizeT*, newp : Void*, newlen : LibC::SizeT) : LibC::Int
    end

    # macOS reports CPU features and cache sizes under sysctl.
    # 0 when the name is missing or the call fails.
    private def self.darwin_sysctl(name : String) : Int64
      value = 0_i64
      size = LibC::SizeT.new(sizeof(Int64))
      return 0_i64 if Darwin.sysctlbyname(name, pointerof(value).as(Void*), pointerof(size), Pointer(Void).null, LibC::SizeT.new(0)) != 0
      size == 4 ? value.to_i32!.to_i64 : value
    end
  {% end %}

  {% if flag?(:aarch64) && flag?(:linux) %}
    # :nodoc:
    private lib Linux
      AT_HWCAP  = 16_u64
      AT_HWCAP2 = 26_u64
      fun getauxval(type : LibC::ULong) : LibC::ULong
    end

    # Linux <asm/hwcap.h> AArch64 feature bitmasks.
    # :nodoc:
    private HWCAP_PMULL = 1_u64 << 4 # FEAT_PMULL (pmull/pmull2 64x64->128)
    # :nodoc:
    private HWCAP_FPHP = 1_u64 << 9 # FEAT_FP16 scalar half-precision arithmetic
    # :nodoc:
    private HWCAP_ASIMDHP = 1_u64 << 10 # FEAT_FP16 Advanced SIMD half-precision arithmetic
    # :nodoc:
    private HWCAP_ASIMDDP = 1_u64 << 20 # FEAT_DotProd (udot/sdot)
    # :nodoc:
    private HWCAP_SVE = 1_u64 << 22 # FEAT_SVE
    # :nodoc:
    private HWCAP2_SVE2 = 1_u64 << 1 # FEAT_SVE2
    # :nodoc:
    private HWCAP2_I8MM = 1_u64 << 13 # FEAT_I8MM (usdot/smmla/ummla)
    # :nodoc:
    private HWCAP2_BF16 = 1_u64 << 14 # FEAT_BF16 (bfcvtn/bfdot/bfmmla)
    # :nodoc:
    private HWCAP2_SME = 1_u64 << 23 # FEAT_SME (streaming SVE, ZA, fmopa)
    # :nodoc:
    private HWCAP2_SME_F64F64 = 1_u64 << 25 # FEAT_SME_F64F64 (fmopa on doubles)
    # :nodoc:
    private HWCAP2_SME2 = 1_u64 << 37 # FEAT_SME2 (multi-vector ZA instructions)
  {% end %}

  {% if flag?(:aarch64) && flag?(:win32) %}
    # :nodoc:
    @[Link("kernel32")]
    private lib Win32
      fun IsProcessorFeaturePresent(processor_feature : UInt32) : Int32
    end

    # Windows `processthreadsapi.h` processor-feature flags for AArch64.
    # A flag the running Windows does not know reads as absent: 43 needs
    # Windows 11 or Server 2022, and 46 and up need Windows 11 24H2 or
    # Server 2025.
    # :nodoc:
    private PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE = 30_u32 # AES, SHA1, SHA2; PMULL is part of the same extension
    # :nodoc:
    private PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE = 43_u32 # FEAT_DotProd (sdot/udot)
    # :nodoc:
    private PF_ARM_SVE_INSTRUCTIONS_AVAILABLE = 46_u32 # FEAT_SVE
    # :nodoc:
    private PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE = 47_u32 # FEAT_SVE2
    # :nodoc:
    private PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE = 66_u32 # FEAT_I8MM (usdot/smmla/ummla)
    # :nodoc:
    private PF_ARM_V82_FP16_INSTRUCTIONS_AVAILABLE = 67_u32 # FEAT_FP16 Advanced SIMD half precision
    # :nodoc:
    private PF_ARM_V86_BF16_INSTRUCTIONS_AVAILABLE = 68_u32 # FEAT_BF16 (bfcvtn/bfdot/bfmmla)
    # :nodoc:
    private PF_ARM_SME_INSTRUCTIONS_AVAILABLE = 70_u32 # FEAT_SME
    # :nodoc:
    private PF_ARM_SME2_INSTRUCTIONS_AVAILABLE = 71_u32 # FEAT_SME2
    # :nodoc:
    private PF_ARM_SME_F64F64_INSTRUCTIONS_AVAILABLE = 85_u32 # FEAT_SME_F64F64

    private def self.win32_feature?(flag : UInt32) : Bool
      Win32.IsProcessorFeaturePresent(flag) != 0
    end
  {% end %}

  {% if flag?(:x86_64) %}
    private def self.cpuid(leaf : UInt32, subleaf : UInt32) : Tuple(UInt32, UInt32, UInt32, UInt32)
      a = 0_u32
      b = 0_u32
      c = 0_u32
      d = 0_u32
      asm("cpuid"
              : "={eax}"(a), "={ebx}"(b), "={ecx}"(c), "={edx}"(d)
              : "{eax}"(leaf), "{ecx}"(subleaf)
              : "memory")
      {a, b, c, d}
    end

    # Whether the OS saves and restores the opmask and ZMM state. macOS
    # turns AVX-512 state on lazily, on a thread's first AVX-512 instruction,
    # so XCR0 bits 5-7 read clear on an Intel Mac with AVX-512 until then;
    # Apple's documented check is the sysctl hw.optional.avx512f. Linux and
    # Windows set the XCR0 bits up front.
    private def self.avx512_os_state? : Bool
      {% if flag?(:darwin) %}
        (xgetbv(0_u32) & 0xE6_u64) == 0xE6_u64 || darwin_sysctl("hw.optional.avx512f") == 1
      {% else %}
        (xgetbv(0_u32) & 0xE6_u64) == 0xE6_u64
      {% end %}
    end

    private def self.xgetbv(index : UInt32) : UInt64
      lo = 0_u32
      hi = 0_u32
      asm("xgetbv"
              : "={eax}"(lo), "={edx}"(hi)
              : "{ecx}"(index)
              : "memory")
      (hi.to_u64 << 32) | lo.to_u64
    end

    # Whether AMD made this CPU. Leaf 0 then spells "AuthenticAMD".
    private def self.amd? : Bool
      _, b, c, d = cpuid(0_u32, 0_u32)
      b == 0x6874_7541_u32 && d == 0x6974_6E65_u32 && c == 0x444D_4163_u32
    end

    # Family 0x1A, which leaf 1 spells as 0xF and an extended family of 0xB.
    private def self.zen5? : Bool
      a, _, _, _ = cpuid(1_u32, 0_u32)
      amd? && (a & 0x0FF0_0F00_u32) == 0x00B0_0F00_u32
    end
  {% end %}

  # L1 data cache size in bytes. On x86-64, read from CPUID's deterministic
  # cache parameters (leaf 4 on Intel, 0x8000001D on AMD). On AArch64, read from
  # sysctl hw.l1dcachesize on Darwin or /sys/devices/system/cpu/cpu0/cache on
  # Linux. Auto uses L1 size to limit some generated AVX-512 store kernels.
  # Packed stores, floating-point saturating stores and lookup64 stores
  # bypass this limit.
  # Defaults to 64 KiB on AArch64 and 32 KiB elsewhere when unknown; clamped to
  # 16-256 KiB, since hypervisors sometimes report nonsense.
  private def self.detect_l1d : Int32
    size = 0_i64
    {% if flag?(:x86_64) %}
      max_leaf, _, _, _ = cpuid(0_u32, 0_u32)
      leaf = 4_u32
      if amd?
        max_ext, _, _, _ = cpuid(0x8000_0000_u32, 0_u32)
        leaf = max_ext >= 0x8000_001D_u32 ? 0x8000_001D_u32 : 0_u32
      elsif max_leaf < 4_u32
        leaf = 0_u32
      end
      if leaf != 0_u32
        16.times do |i|
          a, b, c, _ = cpuid(leaf, i.to_u32)
          kind = a & 0x1F_u32
          break if kind == 0_u32
          if kind == 1_u32 && (a >> 5) & 0x7_u32 == 1_u32
            begin
              size = ((b >> 22) + 1_u32).to_i64 * (((b >> 12) & 0x3FF_u32) + 1_u32).to_i64 * ((b & 0xFFF_u32) + 1_u32).to_i64 * (c.to_i64 + 1_i64)
            rescue OverflowError
              size = 0_i64
            end
            break
          end
        end
      end
    {% elsif flag?(:aarch64) %}
      {% if flag?(:darwin) %}
        size = darwin_sysctl("hw.l1dcachesize")
      {% elsif flag?(:linux) %}
        4.times do |idx|
          base = "/sys/devices/system/cpu/cpu0/cache/index#{idx}"
          begin
            level = File.read("#{base}/level").strip
            kind = File.read("#{base}/type").strip
            next unless level == "1" && kind == "Data"
            raw = File.read("#{base}/size").strip
            if raw.ends_with?('K') || raw.ends_with?('k')
              size = raw[0...-1].to_i64 * 1024_i64
            elsif raw.ends_with?('M') || raw.ends_with?('m')
              size = raw[0...-1].to_i64 * 1024_i64 * 1024_i64
            else
              size = raw.to_i64
            end
            break if size > 0
          rescue IO::Error | ArgumentError | OverflowError
          end
        end
      {% end %}
    {% end %}
    default_l1d = {% if flag?(:aarch64) %} 65536 {% else %} 32768 {% end %}
    size <= 0 ? default_l1d : size.clamp(16384_i64, 262144_i64).to_i32
  end

  private def self.detect : Feature
    result = Feature::None
    {% if flag?(:x86_64) %}
      # x86-64 guarantees SSE2. AVX2 requires the instruction feature, OSXSAVE,
      # AVX, and XCR0 XMM/YMM state; CPUID alone is insufficient.
      result |= Feature::SSE2
      max_leaf, _, _, _ = cpuid(0_u32, 0_u32)
      if max_leaf >= 1_u32
        _, _, ecx1, _ = cpuid(1_u32, 0_u32)
        result |= Feature::SSSE3 if (ecx1 & (1_u32 << 9)) != 0
        result |= Feature::SSE41 if (ecx1 & (1_u32 << 19)) != 0
        result |= Feature::POPCNT if (ecx1 & (1_u32 << 23)) != 0
        result |= Feature::PCLMULQDQ if (ecx1 & (1_u32 << 1)) != 0
        max_sub7 = 0_u32
        ebx7 = 0_u32
        ecx7 = 0_u32
        edx7 = 0_u32
        if max_leaf >= 7_u32
          max_sub7, ebx7, ecx7, edx7 = cpuid(7_u32, 0_u32)
          # BMI2 (pdep/pext/bzhi) is a GPR extension independent of XCR0/AVX state.
          result |= Feature::BMI2 if (ebx7 & (1_u32 << 8)) != 0
          # Legacy SSE GFNI (gf2p8affineqb xmm) requires only SSE2 and CPUID(7,0).ECX[8].
          # VEX/EVEX forms are gated via CPU.gfni_avx2? and CPU.gfni_avx512?.
          result |= Feature::GFNI if (ecx7 & (1_u32 << 8)) != 0
        end
        avx = (ecx1 & (1_u32 << 28)) != 0
        osxsave = (ecx1 & (1_u32 << 27)) != 0
        if avx && osxsave && (xgetbv(0_u32) & 0x6_u64) == 0x6_u64
          # FMA3 (leaf 1 ECX bit 12) is VEX-encoded and needs only the
          # AVX state checked above.
          result |= Feature::FMA if (ecx1 & (1_u32 << 12)) != 0
          # F16C (leaf 1 ECX bit 29) is VEX-encoded and requires AVX and XCR0 XMM/YMM state.
          result |= Feature::F16C if (ecx1 & (1_u32 << 29)) != 0
          if max_leaf >= 7_u32
            result |= Feature::AVX2 | Feature::VPMASKMOV if (ebx7 & (1_u32 << 5)) != 0
            # VEX.256 vpclmulqdq requires CPUID(7,0).ECX[10], PCLMULQDQ (leaf 1 ECX bit 1) and AVX OS state (gated on AVX2).
            # EVEX.512 vpclmulqdq additionally requires CPU.avx512? (checked via CPU.vpclmulqdq_avx512?).
            result |= Feature::VPCLMULQDQ if result.avx2? && result.pclmulqdq? && (ecx7 & (1_u32 << 10)) != 0
            # AVX-VNNI (leaf 7 subleaf 1, EAX bit 4) is VEX-encoded and
            # needs only the AVX2 state.
            eax71 = 0_u32
            if result.avx2? && max_sub7 >= 1_u32
              eax71, _, _, _ = cpuid(7_u32, 1_u32)
              result |= Feature::AVXVNNI if (eax71 & (1_u32 << 4)) != 0
            end
            # The AVX-512 tier needs F (16), DQ (17), BW (30) and VL (31),
            # and XCR0 opmask, ZMM_Hi256 and Hi16_ZMM state (bits 5-7), or on
            # macOS the sysctl that stands for them (`avx512_os_state?`). It also
            # needs BMI1 (3), as its searches test the carry that `tzcnt` sets.
            # Without BMI1 that instruction is `bsf`, which leaves the carry
            # undefined. Every CPU with AVX-512 has BMI1, but a virtual machine can hide it.
            avx512 = 0xC003_0008_u32
            if result.avx2? && (ebx7 & avx512) == avx512 && avx512_os_state?
              result |= Feature::AVX512
              # AVX512-VNNI is leaf 7 ECX bit 11.
              result |= Feature::AVX512VNNI if (ecx7 & (1_u32 << 11)) != 0
              # AVX512-VBMI is ECX bit 1 (vpermb); AVX512POPCNT stands for
              # both BITALG (bit 12, vpopcntb/w) and VPOPCNTDQ (bit 14, vpopcntd/q).
              result |= Feature::AVX512VBMI if (ecx7 & (1_u32 << 1)) != 0
              result |= Feature::AVX512POPCNT if (ecx7 & 0x5000_u32) == 0x5000_u32
              # AVX512-CD is leaf 7 EBX bit 28 (vplzcntd/q);
              # AVX512-VBMI2 is leaf 7 ECX bit 6 (vpcompressb/w, vpexpandb/w, vpshldvw/vpshrdvw).
              result |= Feature::AVX512CD if (ebx7 & (1_u32 << 28)) != 0
              result |= Feature::AVX512VBMI2 if (ecx7 & (1_u32 << 6)) != 0
              # AVX512-BF16 is leaf 7 subleaf 1 EAX bit 5 (guarded by max_sub7 >= 1);
              # AVX512-FP16 is leaf 7 subleaf 0 EDX bit 23.
              result |= Feature::AVX512BF16 if max_sub7 >= 1_u32 && (eax71 & (1_u32 << 5)) != 0
              result |= Feature::AVX512FP16 if (edx7 & (1_u32 << 23)) != 0
            end
          end
        end
      end
    {% elsif flag?(:aarch64) %}
      # Advanced SIMD is baseline for the AArch64 application profile.
      result |= Feature::NEON
      {% if flag?(:linux) %}
        hwcap = Linux.getauxval(Linux::AT_HWCAP).to_u64
        hwcap2 = Linux.getauxval(Linux::AT_HWCAP2).to_u64
        result |= Feature::PMULL if (hwcap & HWCAP_PMULL) != 0_u64
        result |= Feature::DOTPROD if (hwcap & HWCAP_ASIMDDP) != 0_u64
        result |= Feature::SVE if (hwcap & HWCAP_SVE) != 0_u64
        result |= Feature::SVE2 if result.sve? && (hwcap2 & HWCAP2_SVE2) != 0_u64
        result |= Feature::I8MM if (hwcap2 & HWCAP2_I8MM) != 0_u64
        result |= Feature::FP16 if (hwcap & (HWCAP_FPHP | HWCAP_ASIMDHP)) == (HWCAP_FPHP | HWCAP_ASIMDHP)
        result |= Feature::BF16 if (hwcap2 & HWCAP2_BF16) != 0_u64
        result |= Feature::SME if (hwcap2 & HWCAP2_SME) != 0_u64
        result |= Feature::SME_F64F64 if result.sme? && (hwcap2 & HWCAP2_SME_F64F64) != 0_u64
        result |= Feature::SME2 if result.sme? && (hwcap2 & HWCAP2_SME2) != 0_u64
      {% elsif flag?(:darwin) %}
        # macOS reports ARMv8.2+ optional features via sysctlbyname.
        # darwin_sysctl returns 0 when a key is absent or the call fails.
        result |= Feature::PMULL if darwin_sysctl("hw.optional.arm.FEAT_PMULL") == 1_i64
        result |= Feature::DOTPROD if darwin_sysctl("hw.optional.arm.FEAT_DotProd") == 1_i64
        result |= Feature::I8MM if darwin_sysctl("hw.optional.arm.FEAT_I8MM") == 1_i64
        result |= Feature::FP16 if darwin_sysctl("hw.optional.arm.FEAT_FP16") == 1_i64 || darwin_sysctl("hw.optional.neon_fp16") == 1_i64
        result |= Feature::BF16 if darwin_sysctl("hw.optional.arm.FEAT_BF16") == 1_i64
        result |= Feature::SME if darwin_sysctl("hw.optional.arm.FEAT_SME") == 1_i64
        result |= Feature::SME_F64F64 if result.sme? && darwin_sysctl("hw.optional.arm.FEAT_SME_F64F64") == 1_i64
        result |= Feature::SME2 if result.sme? && darwin_sysctl("hw.optional.arm.FEAT_SME2") == 1_i64
        # Apple Silicon does not implement SVE/SVE2; leave SVE/SVE2 unset.
      {% elsif flag?(:win32) %}
        # Windows reports each feature through IsProcessorFeaturePresent.
        # It has a flag for the crypto extension as a whole, not for PMULL;
        # Rust's std_detect reads the same flag as AES, PMULL and SHA2.
        result |= Feature::PMULL if win32_feature?(PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE)
        result |= Feature::DOTPROD if win32_feature?(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE)
        result |= Feature::SVE if win32_feature?(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE)
        result |= Feature::SVE2 if result.sve? && win32_feature?(PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE)
        result |= Feature::I8MM if win32_feature?(PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE)
        result |= Feature::FP16 if win32_feature?(PF_ARM_V82_FP16_INSTRUCTIONS_AVAILABLE)
        result |= Feature::BF16 if win32_feature?(PF_ARM_V86_BF16_INSTRUCTIONS_AVAILABLE)
        result |= Feature::SME if win32_feature?(PF_ARM_SME_INSTRUCTIONS_AVAILABLE)
        result |= Feature::SME_F64F64 if result.sme? && win32_feature?(PF_ARM_SME_F64F64_INSTRUCTIONS_AVAILABLE)
        result |= Feature::SME2 if result.sme? && win32_feature?(PF_ARM_SME2_INSTRUCTIONS_AVAILABLE)
      {% end %}
      # BSD and other AArch64 OSes keep baseline NEON only.
    {% end %}
    result
  end

  # Optional feature suppression for reproducible absent-feature probes. This
  # can only remove detected features, never enable an instruction. Read once
  # before any dispatch is selected; e.g. SIMD_DISABLE_FEATURES=popcnt,avx2.
  private def self.apply_disabled(detected : Feature, setting : String?) : Feature
    return detected if setting.nil? || setting.empty?
    result = detected
    setting.split(',').each do |name|
      token = name.strip.downcase
      next if token.empty?
      case token
      when "all"                     then result = Feature::None
      when "popcnt"                  then result &= ~Feature::POPCNT
      when "avx2"                    then result &= ~(Feature::AVX2 | Feature::VPMASKMOV | Feature::AVX512 | Feature::AVX512VNNI | Feature::AVXVNNI | Feature::FMA | Feature::AVX512VBMI | Feature::AVX512POPCNT | Feature::AVX512CD | Feature::AVX512VBMI2 | Feature::VPCLMULQDQ | Feature::AVX512BF16 | Feature::AVX512FP16)
      when "vpmaskmov", "vpmaskmovd" then result &= ~Feature::VPMASKMOV
        # AVX-512F implies FMA3, so disabling FMA also disables AVX-512 tiers.
      when "fma"                                                                                                              then result &= ~(Feature::FMA | Feature::AVX512 | Feature::AVX512VNNI | Feature::AVX512VBMI | Feature::AVX512POPCNT | Feature::AVX512CD | Feature::AVX512VBMI2 | Feature::AVX512BF16 | Feature::AVX512FP16)
      when "avx512", "avx512f"                                                                                                then result &= ~(Feature::AVX512 | Feature::AVX512VNNI | Feature::AVX512VBMI | Feature::AVX512POPCNT | Feature::AVX512CD | Feature::AVX512VBMI2 | Feature::AVX512BF16 | Feature::AVX512FP16)
      when "vnni"                                                                                                             then result &= ~(Feature::AVX512VNNI | Feature::AVXVNNI)
      when "avx512vnni", "avx512_vnni"                                                                                        then result &= ~Feature::AVX512VNNI
      when "avxvnni", "avx_vnni"                                                                                              then result &= ~Feature::AVXVNNI
      when "vbmi", "avx512vbmi", "avx512_vbmi"                                                                                then result &= ~Feature::AVX512VBMI
      when "vpopcnt", "avx512popcnt", "avx512_popcnt", "avx512vpopcntdq", "avx512_vpopcntdq", "avx512bitalg", "avx512_bitalg" then result &= ~Feature::AVX512POPCNT
      when "bmi2"                                                                                                             then result &= ~Feature::BMI2
      when "cd", "avx512cd", "avx512_cd"                                                                                      then result &= ~Feature::AVX512CD
      when "vbmi2", "avx512vbmi2", "avx512_vbmi2"                                                                             then result &= ~Feature::AVX512VBMI2
      when "pclmulqdq", "clmul", "pclmul"                                                                                     then result &= ~(Feature::PCLMULQDQ | Feature::VPCLMULQDQ)
      when "vpclmulqdq", "vpclmul"                                                                                            then result &= ~Feature::VPCLMULQDQ
      when "gfni"                                                                                                             then result &= ~Feature::GFNI
      when "pmull"                                                                                                            then result &= ~Feature::PMULL
      when "f16c"                                                                                                             then result &= ~Feature::F16C
      when "avx512bf16", "avx512_bf16"                                                                                        then result &= ~Feature::AVX512BF16
      when "avx512fp16", "avx512_fp16"                                                                                        then result &= ~Feature::AVX512FP16
      when "arm_fp16"                                                                                                         then result &= ~Feature::FP16
      when "arm_bf16"                                                                                                         then result &= ~Feature::BF16
      when "fp16"                                                                                                             then result &= ~(Feature::AVX512FP16 | Feature::FP16)
      when "bf16"                                                                                                             then result &= ~(Feature::AVX512BF16 | Feature::BF16)
        # sse41 and ssse3 do not cascade to AVX2/AVX512: sse41 clears SSE4.1 only, ssse3 clears SSSE3 and SSE4.1.
      when "ssse3"                     then result &= ~(Feature::SSSE3 | Feature::SSE41)
      when "sse41", "sse4.1", "sse4_1" then result &= ~Feature::SSE41
        # By design "sse2" keeps POPCNT and BMI2, which are independent scalar GPR features (use "all" or explicit tokens to clear them too).
      when "sse2"               then result &= ~(Feature::SSE2 | Feature::SSSE3 | Feature::SSE41 | Feature::AVX2 | Feature::VPMASKMOV | Feature::AVX512 | Feature::AVX512VNNI | Feature::AVXVNNI | Feature::FMA | Feature::AVX512VBMI | Feature::AVX512POPCNT | Feature::AVX512CD | Feature::AVX512VBMI2 | Feature::PCLMULQDQ | Feature::VPCLMULQDQ | Feature::GFNI | Feature::F16C | Feature::AVX512BF16 | Feature::AVX512FP16)
      when "neon"               then result &= ~(Feature::NEON | Feature::DOTPROD | Feature::I8MM | Feature::SVE | Feature::SVE2 | Feature::PMULL | Feature::FP16 | Feature::BF16 | Feature::SME | Feature::SME_F64F64 | Feature::SME2)
      when "dotprod", "asimddp" then result &= ~Feature::DOTPROD
      when "i8mm"               then result &= ~Feature::I8MM
      when "sve"                then result &= ~(Feature::SVE | Feature::SVE2)
      when "sve2"               then result &= ~Feature::SVE2
      when "sme"                then result &= ~(Feature::SME | Feature::SME_F64F64 | Feature::SME2)
      when "sme_f64f64"         then result &= ~Feature::SME_F64F64
      when "sme2"               then result &= ~Feature::SME2
      else
        raise ArgumentError.new("unknown SIMD_DISABLE_FEATURES entry: #{name}")
      end
    end
    result
  end

  # :nodoc:
  HARDWARE_FEATURES = detect
  # :nodoc:
  FEATURES = apply_disabled(HARDWARE_FEATURES, ENV["SIMD_DISABLE_FEATURES"]?)
  # :nodoc:
  L1D_BYTES = detect_l1d
  {% if flag?(:x86_64) %}
    # :nodoc:
    VPMASKMOV_STORES = vpmaskmov_stores?(FEATURES, HARDWARE_FEATURES, amd?)
  {% end %}

  def self.l1d_bytes : Int32
    L1D_BYTES
  end

  def self.features : Feature
    FEATURES
  end

  def self.hardware_features : Feature
    HARDWARE_FEATURES
  end

  def self.ssse3? : Bool
    FEATURES.ssse3? && FEATURES.sse2?
  end

  def self.sse41? : Bool
    FEATURES.sse41? && FEATURES.ssse3? && FEATURES.sse2?
  end

  # AVX-512 F/BW/DQ/VL, AVX2 and BMI1 enabled with OS support. Kernel selection
  # also depends on the operation, requested tier and length policy.
  def self.avx512? : Bool
    FEATURES.avx512? && FEATURES.avx2?
  end

  # :nodoc: What the AVX-512 byte scans (`X86::AVX512`) need: the AVX-512 tier
  # plus BMI2 (`bzhi`, `shrx`) and POPCNT, tested as one mask.
  AVX512_SCAN_FEATURES = Feature::AVX512 | Feature::AVX2 | Feature::BMI2 | Feature::POPCNT

  # :nodoc:
  def self.avx512_scans? : Bool
    FEATURES & AVX512_SCAN_FEATURES == AVX512_SCAN_FEATURES
  end

  # :nodoc: The bytes from which `Auto` runs `find_byte` with AVX-512. Up to 64 bytes two
  # overlapping AVX2 vectors do the same (docs/WHY-IT-MATCHES-C.md).
  AVX512_SEARCH_MIN = 65

  # :nodoc: The bytes from which `Auto` compares with AVX-512, which it also does below 16.
  # SSE2 compares 16 to 32 bytes on every CPU.
  AVX512_COMPARE_MIN = 33

  # :nodoc: The bytes in one step of the AVX-512 comparison, whose loop starts above this.
  AVX512_COMPARE_STEP = 256

  # :nodoc: What the AVX-512 byte-set search needs: VBMI for `vpermb`, and BMI2.
  def self.avx512_sets? : Bool
    avx512_scans? && FEATURES.avx512_vbmi?
  end

  # AVX512-VNNI with the AVX-512 tier (vpdpbusd on ZMM registers).
  # Generated byte dot products can use the `_avx512_vnni` variant.
  def self.avx512_vnni? : Bool
    FEATURES.avx512_vnni? && avx512?
  end

  # AVX512-VBMI with the AVX-512 tier (vpermb for lookup64). A generated
  # `_avx512_ext` variant requires all extensions used by its graph.
  def self.avx512_vbmi? : Bool
    FEATURES.avx512_vbmi? && avx512?
  end

  # Both AVX512-BITALG (vpopcntb/w) and AVX512-VPOPCNTDQ (vpopcntd/q)
  # with the AVX-512 tier.
  def self.avx512_popcnt? : Bool
    FEATURES.avx512_popcnt? && avx512?
  end

  # AVX512-CD (vplzcntd/q) and AVX512-VBMI2 (vpcompressb/w, vpexpandb/w,
  # vpshldvw/vpshrdvw), each gated on the AVX-512 tier.
  def self.avx512_cd? : Bool
    FEATURES.avx512_cd? && avx512?
  end

  def self.avx512_vbmi2? : Bool
    FEATURES.avx512_vbmi2? && avx512?
  end

  # AVX-VNNI with AVX2 (VEX-encoded vpdpbusd on YMM registers). Generated
  # byte dot products check eligible AVX-512 variants before `_avx2_vnni`.
  def self.avx_vnni? : Bool
    FEATURES.avxvnni? && FEATURES.avx2?
  end

  # FMA3 together with AVX2 (FMA3 detection already requires AVX state).
  # Every AVX-512 CPU has it (AVX512F implies it); an AVX2 kernel with
  # mul_add_float runs only when this holds.
  def self.fma? : Bool
    FEATURES.fma? && FEATURES.avx2?
  end

  # Whether `masked_load` and `masked_store` may use `vpmaskmovd`. AMD's manual
  # lets a processor fault on an element that this instruction skips, if its page
  # is unreadable. Zen 3, 4 and 5 did not. SIMD_DISABLE_FEATURES=vpmaskmov turns it
  # off, and AVX2 calls then use code without it. `masked_store` also goes without
  # it on AMD CPUs that have no AVX-512.
  def self.vpmaskmov? : Bool
    FEATURES.vpmaskmov? && FEATURES.avx2?
  end

  # :nodoc: Whether `masked_store` may use `vpmaskmovd`. On Zen 3 a store of 1,000
  # elements took 494 ns with it and 371 with `cmov`. On Zen 5 it took 37 and 243,
  # so AMD CPUs that have AVX-512 keep it, even with AVX-512 turned off.
  def self.vpmaskmov_stores? : Bool
    {% if flag?(:x86_64) %}
      VPMASKMOV_STORES
    {% else %}
      false
    {% end %}
  end

  private def self.vpmaskmov_stores?(features : Feature, hardware : Feature, amd : Bool) : Bool
    features.vpmaskmov? && features.avx2? && (!amd || hardware.avx512?)
  end

  # POPCNT is independent of AVX2. Do not infer it from backend eligibility.
  def self.popcnt? : Bool
    FEATURES.popcnt?
  end

  # BMI2 (pdep/pext/bzhi) is an independent scalar GPR extension, like POPCNT.
  def self.bmi2? : Bool
    FEATURES.bmi2?
  end

  # 128-bit PCLMULQDQ (requires SSE2).
  def self.pclmulqdq? : Bool
    FEATURES.pclmulqdq? && FEATURES.sse2?
  end

  # 256-bit VEX VPCLMULQDQ (requires PCLMULQDQ, AVX2 and AVX OS state).
  def self.vpclmulqdq? : Bool
    FEATURES.vpclmulqdq? && FEATURES.pclmulqdq? && FEATURES.avx2?
  end

  # 512-bit EVEX VPCLMULQDQ (requires PCLMULQDQ and the AVX-512 tier).
  def self.vpclmulqdq_avx512? : Bool
    FEATURES.vpclmulqdq? && FEATURES.pclmulqdq? && avx512?
  end

  # Legacy SSE GFNI (gf2p8affineqb xmm; requires SSE2).
  def self.gfni? : Bool
    FEATURES.gfni? && FEATURES.sse2?
  end

  # VEX.256 GFNI (vgf2p8affineqb ymm; requires AVX2).
  def self.gfni_avx2? : Bool
    FEATURES.gfni? && FEATURES.avx2?
  end

  # EVEX.512 GFNI (vgf2p8affineqb zmm; requires AVX-512 tier).
  def self.gfni_avx512? : Bool
    FEATURES.gfni? && avx512?
  end

  # AArch64 FEAT_PMULL (64x64->128 pmull/pmull2; requires NEON).
  def self.pmull? : Bool
    FEATURES.pmull? && FEATURES.neon?
  end

  # x86-64 F16C (VEX vcvtph2ps / vcvtps2ph; requires AVX OS state checked at detect).
  def self.f16c? : Bool
    FEATURES.f16c? && FEATURES.sse2?
  end

  def self.f16c_avx2? : Bool
    FEATURES.f16c? && FEATURES.avx2?
  end

  def self.f16c_fma? : Bool
    FEATURES.f16c? && fma?
  end

  # x86-64 AVX512-BF16 (vcvtneps2bf16 / vdpbf16ps; requires AVX-512 tier).
  def self.avx512_bf16? : Bool
    FEATURES.avx512_bf16? && avx512?
  end

  # x86-64 AVX512-FP16. The FP16 conversion and dot kernels do not dispatch on it;
  # CPU-features-numeric_spec.cr checks the detection.
  def self.avx512_fp16? : Bool
    FEATURES.avx512_fp16? && avx512?
  end

  # AArch64 FEAT_FP16 (LLVM +fullfp16) enables native binary16 arithmetic.
  # The conversions and reductions only require baseline NEON on AArch64.
  def self.arm_fp16? : Bool
    FEATURES.fp16? && FEATURES.neon?
  end

  # AArch64 FEAT_BF16 (bfcvtn / bfdot; requires baseline NEON).
  def self.arm_bf16? : Bool
    FEATURES.bf16? && FEATURES.neon?
  end

  # ARMv8.2-A FEAT_DotProd (udot/sdot). Requires baseline NEON.
  def self.dotprod? : Bool
    FEATURES.dotprod? && FEATURES.neon?
  end

  # ARMv8.6-A FEAT_I8MM (usdot). Requires baseline NEON.
  def self.i8mm? : Bool
    FEATURES.i8mm? && FEATURES.neon?
  end

  # ARMv8.2-A SVE and ARMv9 SVE2.
  def self.sve? : Bool
    FEATURES.sve? && FEATURES.neon?
  end

  def self.sve2? : Bool
    FEATURES.sve2? && sve?
  end

  # FEAT_SME: streaming SVE mode and the ZA array, used by `gemm_f32` as
  # an extension of NEON's tier (docs/PLAN.md D4). Requires baseline NEON.
  def self.sme? : Bool
    FEATURES.sme? && FEATURES.neon?
  end

  # FEAT_SME_F64F64: SME `fmopa` on doubles, for `gemm_f64`.
  def self.sme_f64f64? : Bool
    FEATURES.sme_f64f64? && sme?
  end

  # FEAT_SME2: multi-vector instructions on ZA vector groups, for
  # `Quantization.gemv_u8_i8_i32`.
  def self.sme2? : Bool
    FEATURES.sme2? && sme?
  end

  {% if flag?(:aarch64) %}
    # The calling thread's current streaming vector length, or zero without SME.
    def self.sme_vector_bytes : Int32
      sme? ? read_svl_bytes : 0
    end

    @[TargetFeature("+sme")]
    private def self.read_svl_bytes : Int32
      bytes = 0_i64
      asm("rdsvl $0, #1" : "=r"(bytes) ::: "volatile")
      bytes.to_i32
    end
  {% else %}
    def self.sme_vector_bytes : Int32
      0
    end
  {% end %}

  # :nodoc:
  # Our private-ZA kernels overwrite ZA and do not commit a caller's
  # pending lazy save. AAPCS64 lets us leave that state dormant instead.
  # TPIDR2_EL0 is a per-call check. Only read it with SME enabled.
  @[AlwaysInline]
  def self.sme_za_available? : Bool
    {% if flag?(:aarch64) %}
      return false unless sme?
      block = 0_u64
      asm("mrs $0, S3_3_C13_C0_5" : "=r"(block) ::: "volatile")
      block == 0
    {% else %}
      false
    {% end %}
  end

  # Whether the backend is available after applying `SIMD_DISABLE_FEATURES`.
  # Individual kernels can require additional features.
  def self.supported?(backend : SIMD::Backend) : Bool
    case backend
    when .auto?   then true
    when .scalar? then true
    when .sse2?   then FEATURES.sse2?
    when .avx2?   then FEATURES.avx2?
    when .neon?   then FEATURES.neon?
    when .sse41?  then sse41?
    when .avx512? then avx512?
    when .sve?    then sve?
    else               false
    end
  end

  def self.best : SIMD::Backend
    if FEATURES.avx2?
      SIMD::Backend::AVX2
    elsif FEATURES.sse2?
      SIMD::Backend::SSE2
    elsif FEATURES.neon?
      SIMD::Backend::NEON
    else
      SIMD::Backend::Scalar
    end
  end

  # Error precedence applies even when both arguments are invalid. An
  # ordinary call only needs to check its explicit backend once.
  @[NoInline]
  private def self.reject_resolution(requested : SIMD::Backend, length : Int32, minimum : Int32) : NoReturn
    validate!(requested)
    raise ArgumentError.new("SIMD length must be non-negative (got #{length})") if length < 0
    raise ArgumentError.new("SIMD minimum must be non-negative (got #{minimum})")
  end

  # The kernel family a call dispatches on: `Scalar`, `SSE2`, `AVX2` or
  # `NEON`.
  #
  # `Auto` returns `Scalar` below `minimum` elements. From `minimum` it can
  # select SSE2 or NEON, preferring AVX2 from twice `minimum` when enabled.
  # It falls back to Scalar if no vector family is eligible.
  # An explicit backend skips this size policy. After validation, `resolve`
  # returns its `Backend#family` at every length. Within that branch the
  # caller caps kernels at `tier(requested)`. For example, `SSE41` permits
  # the SSE2 family's SSSE3 and SSE4.1 kernels (docs/PLAN.md D4).
  def self.resolve(requested : SIMD::Backend, length : Int32, minimum : Int32) : SIMD::Backend
    reject_resolution(requested, length, minimum) if length < 0 || minimum < 0
    if requested.auto?
      return SIMD::Backend::Scalar if length < minimum
      # Twice the usual 128-bit elementwise minimum fills a 256-bit block.
      # SIMD.sum sets minimum to one, so AVX2 is eligible at two elements.
      {% if flag?(:x86_64) %}
        return SIMD::Backend::AVX2 if FEATURES.avx2? && length.to_i64 >= minimum.to_i64 * 2_i64
        return SIMD::Backend::SSE2 if FEATURES.sse2?
      {% elsif flag?(:aarch64) %}
        return SIMD::Backend::NEON if FEATURES.neon?
      {% end %}
      SIMD::Backend::Scalar
    else
      validate!(requested)
      requested.family
    end
  end

  # :nodoc: `resolve` for generated matches on 1-byte and 2-byte elements, whose
  # SSE2 kernels start at half a vector: `half` elements. AVX2 still starts at two vectors. A
  # second condition around `resolve` instead made every short call slower.
  def self.resolve_half(requested : SIMD::Backend, length : Int32, half : Int32) : SIMD::Backend
    reject_resolution(requested, length, half) if length < 0 || half < 0
    if requested.auto?
      return SIMD::Backend::Scalar if length < half
      {% if flag?(:x86_64) %}
        return SIMD::Backend::AVX2 if FEATURES.avx2? && length.to_i64 >= half.to_i64 * 4_i64
        return SIMD::Backend::SSE2 if FEATURES.sse2?
      {% end %}
      SIMD::Backend::Scalar
    else
      validate!(requested)
      requested.family
    end
  end

  # :nodoc: `resolve` for an operation whose AVX2 family has an AVX-512 kernel
  # above it (`find_byte`, `count_byte`, `first_non_ascii` and both mismatch scans).
  # With the AVX-512 tier, BMI2 and POPCNT enabled, `Auto` selects `AVX512`
  # once both `minimum` and `wide_min` are met. Explicit `AVX512` skips both
  # thresholds but still needs BMI2 and POPCNT for the wide kernel.
  # Otherwise follow `resolve`, including its validation and family fallback.
  # Keep the two policies in step. Testing here, out of line, preserves the
  # dispatcher's AVX2 jump-table entry and call.
  def self.resolve_wide(requested : SIMD::Backend, length : Int32, minimum : Int32, wide_min : Int32) : SIMD::Backend
    resolve_wide_body(requested, length, minimum, wide_min, false)
  end

  # :nodoc: Elementwise variant with its own Auto policy. Inline it because
  # the out-of-line call cost 3-4% below 256 bytes on CI's runners
  # (docs/history/BENCHMARKS.md). The byte threshold divides exactly by each lane
  # width, so callers compare element counts without multiplying the length.
  @[AlwaysInline]
  def self.resolve_wide_inline(requested : SIMD::Backend, length : Int32, minimum : Int32, wide_min : Int32) : SIMD::Backend
    resolve_wide_body(requested, length, minimum, wide_min, true)
  end

  # :nodoc: Separate the optional elementwise preference from the kernel's
  # eligibility check. Both wide resolvers require BMI2 and POPCNT even
  # for explicit AVX512. Only elementwise Auto also needs AVX-VNNI or
  # AVX512-FP16. A negative threshold fails this test.
  @[AlwaysInline]
  def self.wide_kernel?(requested : SIMD::Backend, length : Int32, wide_min : Int32, features : Feature, elementwise : Bool) : Bool
    return false if wide_min < 0
    return false unless features & AVX512_SCAN_FEATURES == AVX512_SCAN_FEATURES
    return requested.avx512? unless requested.auto?
    length >= wide_min && (!elementwise || features.avxvnni? || features.avx512_fp16?)
  end

  @[AlwaysInline]
  private def self.resolve_wide_body(requested : SIMD::Backend, length : Int32, minimum : Int32, wide_min : Int32, elementwise : Bool) : SIMD::Backend
    reject_resolution(requested, length, minimum) if length < 0 || minimum < 0
    if wide_min < 0
      validate!(requested)
      raise ArgumentError.new("SIMD wide minimum must be non-negative (got #{wide_min})")
    end
    if requested.auto?
      return SIMD::Backend::Scalar if length < minimum
      {% if flag?(:x86_64) %}
        return SIMD::Backend::AVX512 if wide_kernel?(requested, length, wide_min, FEATURES, elementwise)
        return SIMD::Backend::AVX2 if FEATURES.avx2? && length.to_i64 >= minimum.to_i64 * 2_i64
        return SIMD::Backend::SSE2 if FEATURES.sse2?
      {% elsif flag?(:aarch64) %}
        return SIMD::Backend::NEON if FEATURES.neon?
      {% end %}
      SIMD::Backend::Scalar
    else
      validate!(requested)
      {% if flag?(:x86_64) %}
        return SIMD::Backend::AVX512 if wide_kernel?(requested, length, wide_min, FEATURES, elementwise)
      {% end %}
      requested.family
    end
  end

  def self.validate!(backend : SIMD::Backend) : Nil
    raise ArgumentError.new("unsupported SIMD backend for this CPU/OS: #{backend}") unless supported?(backend)
  end

  # The tier of `backend`: `Scalar` 0; `SSE2` 1, `SSE41` 2, `AVX2` 3 and
  # `AVX512` 4 on x86-64; `NEON` 1 and `SVE` 2 on AArch64. `Auto` is the
  # highest tier of the architecture this code was built for. An explicit
  # backend sets a ceiling. Dispatch can select a lower tier depending on
  # available kernels, enabled features and operation-specific size rules.
  def self.tier(backend : SIMD::Backend) : Int32
    case backend
    in .auto?
      {% if flag?(:x86_64) %} 4 {% elsif flag?(:aarch64) %} 2 {% else %} 0 {% end %}
    in .scalar? then 0
    in .sse2?   then 1
    in .sse41?  then 2
    in .avx2?   then 3
    in .avx512? then 4
    in .neon?   then 1
    in .sve?    then 2
    end
  end

  module Dispatch
    # One event per reported selection point. A call can report several
    # passes or return before any selection. `op` names the operation or pass.
    # `n` measures its work in units such as bytes, elements or GEMM columns.
    # `requested` is the original backend argument, including `Auto` (printed
    # as `backend=`). `ran` is the selected kernel suffix or `"scalar"`.
    # `done` counts work processed before the caller's scalar tail, such as
    # source bytes consumed by Base64. It is nil when no count is reported.
    record Event, op : String, n : Int32, requested : SIMD::Backend, ran : String, done : Int32?

    # Receives each dispatch event while installed.
    alias Sink = Proc(Event, Nil)
  end

  # :nodoc: The line `SIMD_TRACE_DISPATCH=1` prints for an event. Diagnostic,
  # not a stable interface.
  def self.format_event(event : Dispatch::Event) : String
    "simd: #{event.op} n=#{event.n} backend=#{event.requested} ran=#{event.ran} done=#{event.done || "-"}"
  end

  # SIMD_TRACE_DISPATCH=1 installs a sink that prints each event on STDERR.
  @@dispatch_sink : Dispatch::Sink? = ENV["SIMD_TRACE_DISPATCH"]? == "1" ? ->(event : Dispatch::Event) { STDERR.puts(SIMD::CPU.format_event(event)) } : nil

  # :nodoc: Whether NEON is enabled and no sink is installed. A short search
  # tests this one value instead of the feature set and the sink, which would
  # take seven instructions instead of two (docs/WHY-IT-MATCHES-C.md).
  class_getter? untraced_neon : Bool = FEATURES.neon? && @@dispatch_sink.nil?

  # :nodoc: SVE compares inputs shorter than this, so up to one 128-bit vector.
  SVE_COMPARE_UNDER = 17_u32

  # :nodoc: `SVE_COMPARE_UNDER` where `Auto` may take that path without the dispatcher, and
  # 0 without SVE or while a sink is installed.
  class_getter direct_sve_under : UInt32 = direct_sve_length(@@dispatch_sink.nil?)

  private def self.direct_sve_length(untraced : Bool) : UInt32
    untraced && sve? ? SVE_COMPARE_UNDER : 0_u32
  end

  # :nodoc: How `Auto` compares on x86-64 without the dispatcher: 2 is with AVX-512 below 16
  # and above 32 bytes, 3 is the same on Zen 5, where `first_mismatch` has its own loads for 33
  # to 128 bytes, 1 is without AVX-512, and 0 stands for a CPU without SSE2 and for an
  # installed sink.
  class_getter direct_comparison : Int32 = direct_comparison_kind(@@dispatch_sink.nil?)

  private def self.direct_comparison_kind(untraced : Bool) : Int32
    return 0 unless untraced && FEATURES.sse2?
    return 1 unless avx512_scans?
    {% if flag?(:x86_64) %}
      return 3 if zen5?
    {% end %}
    2
  end

  # :nodoc: As `untraced_neon?`, for AVX2.
  class_getter? untraced_avx2 : Bool = FEATURES.avx2? && @@dispatch_sink.nil?

  # :nodoc: The lengths at which `Auto` calls the AVX2 and AVX-512 byte searches
  # straight away: AVX2 up to the first value, AVX-512 above the second. Each also
  # stands for the features and the sink, so a search tests one value. On x86-64 the
  # full dispatcher took more instructions than the kernel (docs/WHY-IT-MATCHES-C.md).
  class_getter direct_avx2_max : Int32 = direct_avx2_length(@@dispatch_sink.nil?)
  # :nodoc:
  class_getter direct_avx512_over : Int32 = direct_avx512_length(@@dispatch_sink.nil?)

  # :nodoc: The best kernels that `Auto` runs for a generated match without the full
  # dispatcher: 3 AVX-512, 2 AVX2, 1 SSE2, and 0 for no SSE2 or an installed sink.
  class_getter direct_match_tier : Int32 = direct_match_kind(@@dispatch_sink.nil?)

  private def self.direct_match_kind(untraced : Bool) : Int32
    return 0 unless untraced && FEATURES.sse2?
    return 3 if avx512?
    FEATURES.avx2? ? 2 : 1
  end

  # SSSE3 is for the byte-set search, which uses `pshufb` below 32 bytes.
  private def self.direct_avx2_length(untraced : Bool) : Int32
    return 0 unless untraced && FEATURES.avx2? && ssse3?
    avx512_scans? ? AVX512_SEARCH_MIN - 1 : Int32::MAX
  end

  # :nodoc: As `direct_avx2_max` and `direct_avx512_over`, for comparisons. With AVX-512 they
  # leave AVX2 out, and the second value is where its loop starts.
  class_getter direct_avx2_comparison_max : Int32 = direct_avx2_comparison_length(@@dispatch_sink.nil?)

  private def self.direct_avx2_comparison_length(untraced : Bool) : Int32
    untraced && FEATURES.avx2? && !avx512_scans? ? Int32::MAX : 0
  end

  # :nodoc:
  class_getter direct_avx512_comparison_over : Int32 = direct_avx512_comparison_length(@@dispatch_sink.nil?)

  private def self.direct_avx512_comparison_length(untraced : Bool) : Int32
    untraced && avx512_scans? ? AVX512_COMPARE_STEP : Int32::MAX
  end

  private def self.direct_avx512_length(untraced : Bool) : Int32
    untraced && avx512_scans? ? AVX512_SEARCH_MIN - 1 : Int32::MAX
  end

  private def self.dispatch_sink=(sink : Dispatch::Sink?) : Nil
    @@dispatch_sink = sink
    @@untraced_neon = FEATURES.neon? && sink.nil?
    @@direct_sve_under = direct_sve_length(sink.nil?)
    @@untraced_avx2 = FEATURES.avx2? && sink.nil?
    @@direct_comparison = direct_comparison_kind(sink.nil?)
    @@direct_avx2_max = direct_avx2_length(sink.nil?)
    @@direct_match_tier = direct_match_kind(sink.nil?)
    @@direct_avx2_comparison_max = direct_avx2_comparison_length(sink.nil?)
    @@direct_avx512_over = direct_avx512_length(sink.nil?)
    @@direct_avx512_comparison_over = direct_avx512_comparison_length(sink.nil?)
  end

  # True while a sink is installed (`SIMD_TRACE_DISPATCH=1`, or inside
  # `capture_dispatch`). A selection point checks it before reporting, so
  # tracing off costs a class-variable load and a nil check.
  def self.trace? : Bool
    !@@dispatch_sink.nil?
  end

  # :nodoc: Called by a selection point, only when `trace?` is true: before its
  # kernel runs, or after it returns where the event reports `done`.
  def self.trace_dispatch(op : String, n : Int, requested : SIMD::Backend, ran : String, done : Int? = nil) : Nil
    if sink = @@dispatch_sink
      sink.call(Dispatch::Event.new(op, n.to_i32, requested, ran, done.try(&.to_i32)))
    end
  end

  # :nodoc: Spec helper: runs the block with a sink that records its events
  # instead of printing them, then restores the previous sink. Not
  # thread-safe; specs run on one fiber.
  def self.capture_dispatch(& : ->) : Array(Dispatch::Event)
    events = [] of Dispatch::Event
    previous = @@dispatch_sink
    self.dispatch_sink = ->(event : Dispatch::Event) { events << event; nil }
    begin
      yield
    ensure
      self.dispatch_sink = previous
    end
    events
  end
end
