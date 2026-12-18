require "base64"
require "./spec_helper"
require "../src/simd/compiler"

# The explicit-tier oracle (docs/PLAN.md D5). For each converted operation, a
# row restates the ladder of kernels its dispatcher may run, written from the
# operation's documented policy and never generated from the dispatch code.
# `expected` derives the kernel a call must run from a row, a length, a
# backend and the live CPU predicates, so every SIMD_DISABLE_FEATURES mask is
# covered; `violations` compares a call's dispatch events (D8) with it.
module ExplicitTier
  # The tier (D4) of every kernel suffix a dispatch event may name. A suffix
  # missing here is a violation: a new kernel name is placed in a tier before
  # any row may name it.
  SUFFIX_TIERS = {
    "scalar"        => 0,
    "sse2"          => 1,
    "sse2_swar"     => 1,
    "pclmul"        => 2, # legacy-encoded PCLMULQDQ: SSE41's tier (D4)
    "popcnt"        => 2,
    "sse2_popcnt"   => 2,
    "sse3"          => 2, # SSE3 is a tier-2 feature (D4)
    "sse41"         => 2,
    "sse_gfni"      => 2, # legacy-encoded GFNI: SSE41's tier (D4)
    "ssse3"         => 2,
    "ssse3_lut"     => 2,
    "avx2"          => 3,
    "avx2_bmi2"     => 3, # BMI2 (pdep/pext) is a tier-3 feature (D4)
    "avx2_lut"      => 3,
    "avx2_f16c"     => 3,
    "avx2_f16c_fma" => 3,
    "avx2_fma"      => 3,
    "avx2_lut"      => 3,
    "avx2_popcnt"   => 3,
    "avx2_swar"     => 3,
    "avx2_vnni"     => 3,
    "avx_vnni"      => 3, # Quant's AVX2 + AVX-VNNI kernels (`_avx_vnni`)
    "f16c_128"      => 3, # 128-bit VEX F16C: F16C is a tier-3 feature (D4)
    "avx512"        => 4,
    "avx512_ext"    => 4,
    "avx512_fma"    => 4,
    "avx512_popcnt" => 4,
    "avx512_swar"   => 4,
    "avx512_vnni"   => 4,
    "avx512bf16"    => 4,
    "avx512fp16"    => 4,
    "avx512vbmi"    => 4,
    "neon"          => 1,
    "neon_dotprod"  => 1,
    "neon_i8mm"     => 1,
    "neon_sme"      => 1, # FEAT_SME extends NEON's tier for gemm (D4)
    "neon_sme2"     => 1, # and FEAT_SME2 for Quant's dots and gemv and the float dots
    "pmull"         => 1, # AArch64 FEAT_PMULL (pmull, pmull2)
    "bf16"          => 1, # AArch64 FEAT_BF16 (bfcvtn, bfdot)
    "sve"           => 2,
    "sve2"          => 2,
  }

  # One kernel of a dispatch ladder; a row lists them in the dispatcher's
  # order. `predicate` is the kernel's complete CPU requirement (D4),
  # evaluated live. `w` is its vector block in elements, for the progress
  # check. `auto_min`/`auto_max` bound the lengths at which Auto takes it (nil:
  # unbounded on that side). `explicit_min` is a floor kept for explicit
  # requests (no operation row sets one). An `auto_only` rung is an Auto
  # detour to a lower tier or to Scalar, which explicit requests skip. An
  # `explicit_only` rung is one Auto never takes, because it measured no
  # faster than the rung below it (D12's SVE rungs). `step_down` names the
  # rung a `SelectThenGuard` row's Auto takes instead below `auto_min`, which
  # then applies its own window (gemv's AVX-VNNI rung steps down to AVX2).
  record Rung, suffix : String, tier : Int32, predicate : Proc(Bool), w : Int32,
    auto_min : Int32? = nil, auto_max : Int32? = nil, explicit_min : Int32? = nil, auto_only : Bool = false,
    explicit_only : Bool = false, step_down : String? = nil do
    def auto_window?(n : Int32) : Bool
      return false if explicit_only
      if min = auto_min
        return false if n < min
      end
      if max = auto_max
        return false if n > max
      end
      true
    end

    def explicit_allowed?(n : Int32) : Bool
      return false if auto_only
      if min = explicit_min
        return false if n < min
      end
      true
    end
  end

  enum Shape
    # Auto runs the first rung whose window holds `n`; otherwise scalar.
    FallThrough
    # Auto selects a rung by CPU alone, then a length guard decides: inside
    # the rung's window it runs, outside it the row's `short` result does.
    SelectThenGuard
  end

  # A converted operation, or one pass of a multi-pass operation (`op` is
  # then `<operation>/<pass>`). `call` runs it on an eligible input of length
  # `n` with the given backend. `selects_empty` is false for an operation that
  # returns before any selection point on empty input, so a call at length 0
  # emits no event at all.
  class OpRow
    getter op : String
    getter rungs : Array(Rung)
    getter call : Proc(Int32, SIMD::Backend, Nil)
    getter shape : Shape
    getter short : String
    getter? selects_empty : Bool

    def initialize(@op : String, @rungs : Array(Rung), @call : Proc(Int32, SIMD::Backend, Nil),
                   @shape : Shape = Shape::FallThrough, @short : String = "scalar", @selects_empty : Bool = true)
    end
  end

  # The kernel a call must run. Candidates are the rungs whose tier is at
  # most the backend's and whose predicate holds, in the row's order. Auto
  # applies the length windows (by the row's shape); an explicit backend takes
  # the first candidate it is allowed, whatever the length (D4.2).
  def self.expected(row : OpRow, n : Int32, backend : SIMD::Backend) : String
    t = SIMD::CPU.tier(backend)
    candidates = row.rungs.select { |rung| rung.tier <= t && rung.predicate.call }
    if backend.auto?
      case row.shape
      in .fall_through?
        candidates.find(&.auto_window?(n)).try(&.suffix) || "scalar"
      in .select_then_guard?
        # Auto never selects an `explicit_only` rung, here as in a FallThrough row.
        if first = candidates.reject(&.explicit_only).first?
          rung = first
          while !rung.auto_window?(n) && (floor = rung.auto_min) && n < floor &&
                (down = rung.step_down) && (lower = candidates.find { |c| c.suffix == down })
            rung = lower
          end
          rung.auto_window?(n) ? rung.suffix : row.short
        else
          "scalar"
        end
      end
    else
      candidates.find(&.explicit_allowed?(n)).try(&.suffix) || "scalar"
    end
  end

  # 0, 1, both sides of every window edge, and a long length of at least
  # twice the widest block and above every floor.
  def self.lengths(row : OpRow) : Array(Int32)
    list = [0, 1]
    row.rungs.each do |rung|
      [rung.auto_min, rung.auto_max, rung.explicit_min].each do |edge|
        list.push(edge - 1, edge, edge + 1) if edge
      end
    end
    list << long_length(row)
    list.select { |n| n >= 0 }.uniq.sort
  end

  def self.long_length(row : OpRow) : Int32
    widest = row.rungs.max_of?(&.w) || 1
    floor = row.rungs.max_of? { |rung| Math.max(rung.auto_min || 0, rung.explicit_min || 0) } || 0
    Math.max(2 * widest, floor + 1) + widest + 3
  end

  # Everything wrong with the events one call of `row` emitted at length `n`
  # with `backend`. Empty when the call ran the expected kernel, once, and
  # nothing above the backend's tier.
  def self.violations(row : OpRow, n : Int32, backend : SIMD::Backend, events : Array(SIMD::CPU::DispatchEvent)) : Array(String)
    found = [] of String
    where = "#{row.op} n=#{n} backend=#{backend}"
    t = SIMD::CPU.tier(backend)

    # 0. An operation that returns before dispatch on empty input selects
    # nothing there.
    if n == 0 && !row.selects_empty?
      found << "#{where}: #{events.size} events, expected none on empty input" unless events.empty?
      return found
    end
    primary = events.select { |event| event.op == row.op }
    want = expected(row, n, backend)

    # 1. Selection: the row's event names the expected kernel, exactly.
    if primary.size != 1
      found << "#{where}: #{primary.size} events named #{row.op}, expected 1"
    elsif primary[0].ran != want
      found << "#{where}: ran #{primary[0].ran}, expected #{want}"
    end

    # 2. The ceiling covers every event of the call, helpers included.
    events.each do |event|
      if event.requested != backend
        found << "#{where}: event #{event.op} reports backend=#{event.requested}"
      end
      tier = SUFFIX_TIERS[event.ran]?
      if tier.nil?
        found << "#{where}: event #{event.op} ran #{event.ran.inspect}, which has no tier in SUFFIX_TIERS"
      elsif tier > t
        found << "#{where}: event #{event.op} ran #{event.ran} (tier #{tier}) above #{backend} (tier #{t})"
      end
    end

    # 3. Progress, only where the kernel reports it, at the long length.
    if primary.size == 1 && n == long_length(row)
      event = primary[0]
      if (done = event.done) && (rung = row.rungs.find { |r| r.suffix == event.ran }) && done < rung.w
        found << "#{where}: #{event.ran} reported done=#{done}, less than one #{rung.w}-element block"
      end
    end

    # 4. Explicit Scalar runs no kernel at all.
    if backend.scalar? && (kernel = events.find { |event| event.ran != "scalar" })
      found << "#{where}: Scalar ran #{kernel.ran} in #{kernel.op}"
    end
    found
  end

  # Runs `row` at each of its lengths with each of `backends` (by default
  # Auto and every explicit backend this CPU accepts), and returns every
  # violation. A domain's Auto rows run alone against its unconverted
  # dispatcher before any condition changes (docs/PLAN.md, Phase B step 2).
  def self.check(row : OpRow, backends : Array(SIMD::Backend) = [SIMD::Backend::Auto] + explicit_backends) : Array(String)
    found = [] of String
    backends.each do |backend|
      lengths(row).each do |n|
        events = SIMD::CPU.capture_dispatch { row.call.call(n, backend) }
        found.concat(violations(row, n, backend, events))
      end
    end
    found
  end
end

# compile_family graphs with the shapes of the compiler fixtures: at least
# one per policy in docs/PLAN.md's "Size policies" and per generated kernel
# kind (D5). The first two came with the fix for explicit AVX512 running a
# generated kernel without its own CPU check: a UInt8 dot product, which has
# AVX512-VNNI and AVX-VNNI kernels, and a byte count, whose AVX-512 kernel
# uses popcntq.
module ExplicitTierFamilies
  # As in compiler_vnni_spec.cr
  SIMD::KernelCompiler.compile_family :oracle_dot_u8, params: {input: Bytes, src_b: Bytes} do
    x = load(:input)
    y = load(:src_b)
    dot_widen(x, y)
  end

  # As in compiler_mask_reduction_spec.cr
  SIMD::KernelCompiler.compile_family :oracle_count_between, params: {input: Bytes, low: UInt8, high: UInt8} do
    values = load(:input)
    count_match(between(values, :low, :high))
  end

  # A u8 x i8 dot (compiler_int8_spec.cr; `dot_mixed` in compiler_auto_routing_spec.cr)
  SIMD::KernelCompiler.compile_family :oracle_dot_u8_i8, params: {input: Bytes, src_w: Slice(Int8)} do
    x = load(:input)
    w = load(:src_w)
    dot_widen(x, w)
  end

  # `fam_sum32` in compiler_float_tail_spec.cr
  SIMD::KernelCompiler.compile_family :oracle_sum_f32, params: {input: Slice(Float32)}, element_type: Float32 do
    x = load(:input)
    sum_float(x)
  end

  # A plain integer store (compiler_avx512_spec.cr, compiler_avx512_integer_spec.cr)
  SIMD::KernelCompiler.compile_family :oracle_add_u8, params: {dst: Bytes, input: Bytes, src_b: Bytes} do
    x = load(:input)
    y = load(:src_b)
    store(:dst, add_wrap(x, y))
  end

  # `sum_u8` in compiler_auto_routing_spec.cr
  SIMD::KernelCompiler.compile_family :oracle_sum_u8, params: {input: Bytes} do
    x = load(:input)
    sum_widen(x)
  end

  # `store_lanes_rgba` in compiler_store_lanes_spec.cr
  SIMD::KernelCompiler.compile_family :oracle_rgba, params: {dst: Bytes, input: Bytes, src_g: Bytes, src_b: Bytes, src_a: Bytes}, element_type: UInt8 do
    r = load(:input)
    g = load(:src_g)
    b = load(:src_b)
    a = load(:src_a)
    store_lanes(:dst, r, g, b, a)
  end

  # `deint_mix` in compiler_deinterleave_spec.cr
  SIMD::KernelCompiler.compile_family :oracle_lane_mix, params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)}, element_type: UInt16 do
    a = load(:input)
    b = load_lane(:src_b, 3, 4)
    store(:dst, add_wrap(a, b))
  end

  # `fam_axpy32` in compiler_fma_spec.cr
  SIMD::KernelCompiler.compile_family :oracle_axpy_f32, params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), a: Float32}, element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    store(:dst, mul_add_float(:a, x, y))
  end

  # `small_pcsum` in compiler_small_ops_spec.cr
  SIMD::KernelCompiler.compile_family :oracle_popcount_sum, params: {input: Bytes} do
    x = load(:input)
    sum_widen(popcount(x))
  end
end

private ORACLE_A = Bytes.new(512) { |i| (i &* 37 &+ 11).to_u8! }
private ORACLE_B = Bytes.new(512) { |i| (i &* 101 &+ 7).to_u8! }

private def oracle_bytes(n : Int32, seed : Int32) : Bytes
  Bytes.new(n) { |i| (i &* 37 &+ seed).to_u8! }
end

private def oracle_f32(n : Int32) : Slice(Float32)
  Slice(Float32).new(n) { |i| 0.5_f32 + (i % 13).to_f32 * 0.25_f32 }
end

# A generated family routes by `CPU.resolve` with `lanes` = 16 bytes of its
# element type: Scalar below `lanes` elements, the AVX2 branch from twice
# that where the CPU has AVX2, the SSE2 branch (or NEON) otherwise. These
# rows restate each graph's ladder from the policies in
# kernel_family/20_tier_detect.crfrag and 30_emit_dispatch.crfrag, which
# docs/OPS.md summarises. The kernels return a reduction or nothing, so no
# event has `done` (D8), and `w` is the kernel's vector block.
private def oracle_sse2_rung(lanes : Int32 = 16, suffix : String = "sse2", tier : Int32 = 1, predicate : Proc(Bool) = -> { SIMD::CPU.features.sse2? }, w : Int32 = lanes) : ExplicitTier::Rung
  # The SSE2 branch: Auto reaches it from `lanes` elements, and only up to
  # twice that, less one, where the AVX2 branch takes over.
  ExplicitTier::Rung.new(suffix, tier, predicate, w, auto_min: lanes, auto_max: SIMD::CPU.features.avx2? ? 2 * lanes - 1 : nil)
end

private def oracle_neon_rung(lanes : Int32 = 16, w : Int32 = lanes) : ExplicitTier::Rung
  ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, w, auto_min: lanes)
end

# In the AVX2 branch, below `max + 1` elements, a byte reduction or dot
# runs the SSE kernel (SSE4.1 where the graph has one and the CPU has it).
private def oracle_byte_cut_rung(max : Int32, suffix : String = "sse2", tier : Int32 = 1, predicate : Proc(Bool) = -> { SIMD::CPU.features.avx2? }) : ExplicitTier::Rung
  ExplicitTier::Rung.new(suffix, tier, predicate, 16, auto_min: 32, auto_max: max, auto_only: true)
end

private def oracle_dot_row : ExplicitTier::OpRow
  ExplicitTier::OpRow.new("ExplicitTierFamilies.oracle_dot_u8", [
    # AVX512-VNNI from 21 elements, through the early route.
    ExplicitTier::Rung.new("avx512_vnni", 4, -> { SIMD::CPU.avx512_vnni? }, 64, auto_min: 21),
    # Below 64 elements, a byte dot without AVX512-VNNI runs SSE2.
    oracle_byte_cut_rung(63),
    ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? }, 64, auto_min: 32),
    # AVX-VNNI from 128 elements. AVX-VNNI is a tier-3 feature (D4).
    ExplicitTier::Rung.new("avx2_vnni", 3, -> { SIMD::CPU.avx_vnni? }, 32, auto_min: 128),
    ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 32, auto_min: 32),
    oracle_sse2_rung,
    # DotProd (udot) is NEON's tier (D4): Auto takes it wherever it runs NEON.
    ExplicitTier::Rung.new("neon_dotprod", 1, -> { SIMD::CPU.dotprod? }, 16, auto_min: 16),
    oracle_neon_rung,
  ], ->(n : Int32, backend : SIMD::Backend) {
    ExplicitTierFamilies.oracle_dot_u8(ORACLE_A[0, n], ORACLE_B[0, n], backend: backend)
    nil
  })
end

private def oracle_count_row : ExplicitTier::OpRow
  ExplicitTier::OpRow.new("ExplicitTierFamilies.oracle_count_between", [
    # A count runs its AVX-512 kernel from the masked tail's minimum,
    # 6 elements; a counting kernel also needs POPCNT.
    ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? && SIMD::CPU.popcnt? }, 64, auto_min: 6),
    ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 32, auto_min: 32),
    oracle_sse2_rung,
    oracle_neon_rung,
  ], ->(n : Int32, backend : SIMD::Backend) {
    ExplicitTierFamilies.oracle_count_between(ORACLE_A[0, n], 40_u8, 200_u8, backend: backend)
    nil
  })
end

private def oracle_mixed_dot_row : ExplicitTier::OpRow
  ExplicitTier::OpRow.new("ExplicitTierFamilies.oracle_dot_u8_i8", [
    # A u8 x i8 dot runs AVX512-VNNI from 16 elements (no bias
    # correction, so one masked block beats SSE2).
    ExplicitTier::Rung.new("avx512_vnni", 4, -> { SIMD::CPU.avx512_vnni? }, 64, auto_min: 16),
    oracle_byte_cut_rung(63),
    ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? }, 64, auto_min: 32),
    ExplicitTier::Rung.new("avx2_vnni", 3, -> { SIMD::CPU.avx_vnni? }, 32, auto_min: 128),
    ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 32, auto_min: 32),
    oracle_sse2_rung,
    # I8MM (usdot) is NEON's tier (D4).
    ExplicitTier::Rung.new("neon_i8mm", 1, -> { SIMD::CPU.i8mm? }, 16, auto_min: 16),
    oracle_neon_rung,
  ], ->(n : Int32, backend : SIMD::Backend) {
    ExplicitTierFamilies.oracle_dot_u8_i8(ORACLE_A[0, n], Slice(Int8).new(ORACLE_B.to_unsafe.as(Int8*), n), backend: backend)
    nil
  })
end

# Generated families outside the byte dots and count: one row per remaining
# size policy (docs/PLAN.md "Size policies"), and the `_sse41` and
# `_avx512_ext` kernels.
private def oracle_policy_rows : Array(ExplicitTier::OpRow)
  l1d = SIMD::CPU.l1d_bytes
  sparse = [] of ExplicitTier::Rung
  {% if flag?(:x86_64) %}
    # Auto runs the AVX2 kernel from 32 elements (not AVX-512's, even on
    # an AVX-512 host) and the scalar projection below that, or without AVX2.
    sparse << ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 16, auto_min: 32, auto_only: true)
    sparse << ExplicitTier::Rung.new("scalar", 0, -> { true }, 1, auto_only: true)
  {% end %}
  [
    # A Float32 sum runs AVX-512 from one element while its input is at
    # most 8 KiB (2,048 elements), AVX2 beyond. Every kernel keeps 32
    # partial sums, so its block is 32 elements. 4 lanes.
    ExplicitTier::OpRow.new("ExplicitTierFamilies.oracle_sum_f32", [
      ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? }, 32, auto_min: 1, auto_max: 2048),
      ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 32, auto_min: 8),
      oracle_sse2_rung(4, w: 32),
      oracle_neon_rung(4, w: 32),
    ], ->(n : Int32, backend : SIMD::Backend) {
      ExplicitTierFamilies.oracle_sum_f32(oracle_f32(n), backend: backend)
      nil
    }),
    # A plain integer store runs AVX-512 while the call's data (3
    # bytes an element) fits in L1, AVX2 beyond.
    ExplicitTier::OpRow.new("ExplicitTierFamilies.oracle_add_u8", [
      ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? }, 64, auto_min: 32, auto_max: l1d // 3),
      ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 32, auto_min: 32),
      oracle_sse2_rung,
      oracle_neon_rung,
    ], ->(n : Int32, backend : SIMD::Backend) {
      ExplicitTierFamilies.oracle_add_u8(Bytes.new(n), oracle_bytes(n, 11), oracle_bytes(n, 7), backend: backend)
      nil
    }),
    # Below 128 elements, a byte sum runs SSE2 where AVX2 would run;
    # AVX-512 at every size from there.
    ExplicitTier::OpRow.new("ExplicitTierFamilies.oracle_sum_u8", [
      oracle_byte_cut_rung(127),
      ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? }, 64, auto_min: 32),
      ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 32, auto_min: 32),
      oracle_sse2_rung,
      oracle_neon_rung,
    ], ->(n : Int32, backend : SIMD::Backend) {
      ExplicitTierFamilies.oracle_sum_u8(oracle_bytes(n, 3), backend: backend)
      nil
    }),
    # Four planes from plain sources interleave on AVX2 (no AVX-512
    # kernel), and once the call's data (8 bytes an element) exceeds L1 Auto
    # runs the 16-byte kernel instead.
    ExplicitTier::OpRow.new("ExplicitTierFamilies.oracle_rgba", [
      ExplicitTier::Rung.new("sse2", 1, -> { SIMD::CPU.features.avx2? }, 16, auto_min: l1d // 8 + 1, auto_only: true),
      ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 32, auto_min: 32),
      oracle_sse2_rung,
      oracle_neon_rung,
    ], ->(n : Int32, backend : SIMD::Backend) {
      ExplicitTierFamilies.oracle_rgba(Bytes.new(4 * n), oracle_bytes(n, 1), oracle_bytes(n, 2), oracle_bytes(n, 3), oracle_bytes(n, 4), backend: backend)
      nil
    }),
    # One lane of a four-lane source (a UInt16 store). On x86-64 Auto runs
    # the AVX2 kernel from 32 elements and the scalar projection below
    # (the `sparse` rungs); `_sse2` is the projection too (the graph
    # deinterleaves with pshufb) and `_sse41` deinterleaves. 8 lanes; the
    # rungs below have no Auto window, because Auto reaches them only
    # through `sparse`.
    ExplicitTier::OpRow.new("ExplicitTierFamilies.oracle_lane_mix", sparse + [
      ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? }, 32),
      ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 16),
      ExplicitTier::Rung.new("sse41", 2, -> { SIMD::CPU.sse41? }, 8),
      ExplicitTier::Rung.new("sse2", 1, -> { SIMD::CPU.features.sse2? }, 8),
      oracle_neon_rung(8),
    ], ->(n : Int32, backend : SIMD::Backend) {
      ExplicitTierFamilies.oracle_lane_mix(Slice(UInt16).new(n), Slice(UInt16).new(n) { |i| i.to_u16! }, Slice(UInt16).new(4 * n) { |i| (i &* 7).to_u16! }, backend: backend)
      nil
    }),
    # A store with mul_add_float runs its FMA kernels from 3 elements
    # where the CPU has FMA: AVX-512 while the call's data (12 bytes an
    # element) fits in L1, AVX2 beyond. Without FMA the AVX2 branch
    # runs the scalar projection, and `_sse2` is the projection too.
    # 4 lanes.
    ExplicitTier::OpRow.new("ExplicitTierFamilies.oracle_axpy_f32", [
      ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? && SIMD::CPU.fma? }, 16, auto_min: 3, auto_max: l1d // 12),
      ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.fma? }, 8, auto_min: 3),
      ExplicitTier::Rung.new("scalar", 3, -> { SIMD::CPU.features.avx2? && !SIMD::CPU.fma? }, 1, auto_min: 8),
      oracle_sse2_rung(4),
      oracle_neon_rung(4),
    ], ->(n : Int32, backend : SIMD::Backend) {
      ExplicitTierFamilies.oracle_axpy_f32(Slice(Float32).new(n), oracle_f32(n), oracle_f32(n), 1.5_f32, backend: backend)
      nil
    }),
    # A popcount sum has an SSE4.1 kernel (pshufb nibble table) and an
    # AVX-512 one with BITALG/VPOPCNTDQ (`_avx512_ext`), which runs wherever
    # `_avx512` would and the CPU has them. Below 128 elements, where
    # AVX2 would run, Auto runs the SSE kernel, SSE4.1 where the CPU has it.
    ExplicitTier::OpRow.new("ExplicitTierFamilies.oracle_popcount_sum", [
      oracle_byte_cut_rung(127, "sse41", 2, -> { SIMD::CPU.features.avx2? && SIMD::CPU.sse41? }),
      oracle_byte_cut_rung(127),
      ExplicitTier::Rung.new("avx512_ext", 4, -> { SIMD::CPU.avx512_popcnt? }, 64, auto_min: 32),
      ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? }, 64, auto_min: 32),
      ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 32, auto_min: 32),
      oracle_sse2_rung(16, "sse41", 2, -> { SIMD::CPU.sse41? }),
      oracle_sse2_rung,
      oracle_neon_rung,
    ], ->(n : Int32, backend : SIMD::Backend) {
      ExplicitTierFamilies.oracle_popcount_sum(oracle_bytes(n, 5), backend: backend)
      nil
    }),
  ]
end

private def compile_family_rows : Array(ExplicitTier::OpRow)
  [oracle_dot_row, oracle_count_row, oracle_mixed_dot_row] + oracle_policy_rows
end

# UTF-8 validation (src/simd/utf8.cr header, docs/API.md): Auto runs
# AVX-512BW from 64 bytes, AVX2 from 32, SSSE3 from 16 and NEON from 16, else
# Scalar. Each kernel returns a Bool, so its event has no `done` (D8); each
# runs `len // w` full blocks and then its zero-padded tail block, so at the
# long length every kernel runs at least two full blocks.
private UTF8_ORACLE_INPUT = Bytes.new(512) { |i| (i % 95 + 0x20).to_u8 }

private def utf8_row : ExplicitTier::OpRow
  ExplicitTier::OpRow.new("UTF8.valid?", [
    ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? }, 64, auto_min: 64),
    ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 32, auto_min: 32),
    ExplicitTier::Rung.new("ssse3", 2, -> { SIMD::CPU.ssse3? }, 16, auto_min: 16),
    ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, 16, auto_min: 16),
  ], ->(n : Int32, backend : SIMD::Backend) {
    SIMD::UTF8.valid?(UTF8_ORACLE_INPUT[0, n], backend: backend)
    nil
  })
end

# Math (src/simd/math.cr). Every transcendental runs AVX-512 from one
# 512-bit vector (16 Float32 or 8 Float64), AVX2 with FMA and then AVX2 from
# one 256-bit vector, SSE4.1 (Float32 only) and then SSE2 from one 128-bit
# vector, or NEON from one 128-bit vector. Softmax's passes have no FMA or
# SSE4.1 kernel. `exp_f32` also has an SVE kernel, which `Auto` runs from 16
# elements (D12). The kernels report how many elements they handled before
# the scalar tail (trig through `run_trig_loop`; all of them for SVE), so
# those events carry `done`; softmax's max and sum passes return a reduction
# value, so theirs do not. Every operation returns before dispatch on empty
# input. `lanes` is the 128-bit vector's element count.
private def math_rungs(lanes : Int32, fma : Bool, sse41 : Bool, sve : Bool = false) : Array(ExplicitTier::Rung)
  rungs = [ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? }, 4 * lanes, auto_min: 4 * lanes)]
  rungs << ExplicitTier::Rung.new("avx2_fma", 3, -> { SIMD::CPU.fma? }, 2 * lanes, auto_min: 2 * lanes) if fma
  rungs << ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 2 * lanes, auto_min: 2 * lanes)
  rungs << ExplicitTier::Rung.new("sse41", 2, -> { SIMD::CPU.sse41? }, lanes, auto_min: lanes) if sse41
  rungs << ExplicitTier::Rung.new("sse2", 1, -> { SIMD::CPU.features.sse2? }, lanes, auto_min: lanes)
  rungs << ExplicitTier::Rung.new("sve", 2, -> { SIMD::CPU.sve? }, lanes, auto_min: 16) if sve
  rungs << ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, lanes, auto_min: lanes)
  rungs
end

# Inputs inside every function's domain (log needs positive values).
private def math_input_f32(n : Int32) : Slice(Float32)
  Slice(Float32).new(n) { |i| 0.25_f32 + (i % 13).to_f32 * 0.125_f32 }
end

private def math_input_f64(n : Int32) : Slice(Float64)
  Slice(Float64).new(n) { |i| 0.25 + (i % 13) * 0.125 }
end

private def math_rows : Array(ExplicitTier::OpRow)
  f32 = math_rungs(4, fma: true, sse41: true)
  exp_f32 = math_rungs(4, fma: true, sse41: true, sve: true)
  f64 = math_rungs(2, fma: true, sse41: false)
  rows = [] of ExplicitTier::OpRow
  {% for name in ["exp", "log", "tanh", "sigmoid", "gelu", "sin", "cos"] %}
    rows << ExplicitTier::OpRow.new("Math.{{name.id}}_f32", {{name == "exp" ? "exp_f32".id : "f32".id}}, ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Math.{{name.id}}_f32(Slice(Float32).new(n, 0.0_f32), math_input_f32(n), backend: backend)
      nil
    }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("Math.{{name.id}}_f64", f64, ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Math.{{name.id}}_f64(Slice(Float64).new(n, 0.0), math_input_f64(n), backend: backend)
      nil
    }, selects_empty: false)
  {% end %}
  rows << ExplicitTier::OpRow.new("Math.sincos_f32", f32, ->(n : Int32, backend : SIMD::Backend) {
    SIMD::Math.sincos_f32(Slice(Float32).new(n, 0.0_f32), Slice(Float32).new(n, 0.0_f32), math_input_f32(n), backend: backend)
    nil
  }, selects_empty: false)
  rows << ExplicitTier::OpRow.new("Math.sincos_f64", f64, ->(n : Int32, backend : SIMD::Backend) {
    SIMD::Math.sincos_f64(Slice(Float64).new(n, 0.0), Slice(Float64).new(n, 0.0), math_input_f64(n), backend: backend)
    nil
  }, selects_empty: false)
  # Softmax: one row per pass; its exp pass is exp's own selection point,
  # checked by the rows above and covered here by the ceiling.
  %w(max sub sum scale).each do |pass|
    rows << ExplicitTier::OpRow.new("Math.softmax_f32/#{pass}", math_rungs(4, fma: false, sse41: false), ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Math.softmax_f32(Slice(Float32).new(n, 0.0_f32), math_input_f32(n), backend: backend)
      nil
    }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("Math.softmax_f64/#{pass}", math_rungs(2, fma: false, sse41: false), ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Math.softmax_f64(Slice(Float64).new(n, 0.0), math_input_f64(n), backend: backend)
      nil
    }, selects_empty: false)
  end
  rows
end

# Norm (src/simd/norm.cr). rmsnorm runs a sum-of-squares pass, then a scale
# pass (`scale_w` with a weight); layernorm runs a sum, a centered sum of
# squares, then an affine pass (`affine_wb`, `affine_w`, `affine_b` or
# `affine`, by which of weight and bias it has). Every pass runs AVX-512 from
# 8 elements, AVX2 with FMA (where the pass has an FMA kernel) and then AVX2
# from 4, SSE2 from 2, or NEON from one 128-bit vector (4 Float32 or 2
# Float64); an FMA pass's AVX-512 kernel needs FMA too. The scale and affine
# kernels report how many elements they handled; the reductions return a sum,
# so their events carry no `done`. Both operations return before dispatch on
# empty input.
private def norm_rungs(fma : Bool, neon : Int32) : Array(ExplicitTier::Rung)
  rungs = [] of ExplicitTier::Rung
  if fma
    rungs << ExplicitTier::Rung.new("avx512_fma", 4, -> { SIMD::CPU.avx512? && SIMD::CPU.fma? }, 8, auto_min: 8)
    rungs << ExplicitTier::Rung.new("avx2_fma", 3, -> { SIMD::CPU.fma? }, 4, auto_min: 4)
  else
    rungs << ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? }, 8, auto_min: 8)
  end
  rungs << ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 4, auto_min: 4)
  rungs << ExplicitTier::Rung.new("sse2", 1, -> { SIMD::CPU.features.sse2? }, 2, auto_min: 2)
  rungs << ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, neon, auto_min: neon)
  rungs
end

private def norm_rows : Array(ExplicitTier::OpRow)
  rows = [] of ExplicitTier::OpRow
  {% for bits in [32, 64] %}
    {% t = "Float#{bits}".id %}
    neon{{bits}} = {{bits == 32 ? 4 : 2}}
    input{{bits}} = ->(n : Int32) { Slice({{t}}).new(n) { |i| {{t}}.new(0.25 + (i % 13) * 0.125) } }
    rms{{bits}} = ->(n : Int32, backend : SIMD::Backend, weighted : Bool) {
      SIMD::Math.rmsnorm_f{{bits}}(Slice({{t}}).new(n, {{t}}.zero), input{{bits}}.call(n), weighted ? input{{bits}}.call(n) : nil, backend: backend)
      nil
    }
    ln{{bits}} = ->(n : Int32, backend : SIMD::Backend, weighted : Bool, biased : Bool) {
      SIMD::Math.layernorm_f{{bits}}(Slice({{t}}).new(n, {{t}}.zero), input{{bits}}.call(n), weighted ? input{{bits}}.call(n) : nil, biased ? input{{bits}}.call(n) : nil, backend: backend)
      nil
    }
    rows << ExplicitTier::OpRow.new("Math.rmsnorm_f{{bits}}/sum_sq", norm_rungs(true, neon{{bits}}), ->(n : Int32, b : SIMD::Backend) { rms{{bits}}.call(n, b, false) }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("Math.rmsnorm_f{{bits}}/scale", norm_rungs(false, neon{{bits}}), ->(n : Int32, b : SIMD::Backend) { rms{{bits}}.call(n, b, false) }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("Math.rmsnorm_f{{bits}}/scale_w", norm_rungs(false, neon{{bits}}), ->(n : Int32, b : SIMD::Backend) { rms{{bits}}.call(n, b, true) }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("Math.layernorm_f{{bits}}/sum", norm_rungs(false, neon{{bits}}), ->(n : Int32, b : SIMD::Backend) { ln{{bits}}.call(n, b, false, false) }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("Math.layernorm_f{{bits}}/centered_sq", norm_rungs(true, neon{{bits}}), ->(n : Int32, b : SIMD::Backend) { ln{{bits}}.call(n, b, false, false) }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("Math.layernorm_f{{bits}}/affine_wb", norm_rungs(true, neon{{bits}}), ->(n : Int32, b : SIMD::Backend) { ln{{bits}}.call(n, b, true, true) }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("Math.layernorm_f{{bits}}/affine_w", norm_rungs(false, neon{{bits}}), ->(n : Int32, b : SIMD::Backend) { ln{{bits}}.call(n, b, true, false) }, selects_empty: false)
    # The Float64 bias-only pass has FMA kernels; the Float32 one does not.
    rows << ExplicitTier::OpRow.new("Math.layernorm_f{{bits}}/affine_b", norm_rungs({{bits == 64}}, neon{{bits}}), ->(n : Int32, b : SIMD::Backend) { ln{{bits}}.call(n, b, false, true) }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("Math.layernorm_f{{bits}}/affine", norm_rungs(false, neon{{bits}}), ->(n : Int32, b : SIMD::Backend) { ln{{bits}}.call(n, b, false, false) }, selects_empty: false)
  {% end %}
  rows
end

# Half floats (src/simd/half_float.cr, docs/API.md): SIMD::FP16 and
# SIMD::BF16, one selection point per operation. Auto takes every kernel from
# one block of its width. On x86-64, FP16 has no kernel without F16C, a
# tier-3 feature (D4): AVX-512F (`avx512`) from 16 elements converts and
# reduces, AVX512-FP16 (`avx512fp16`) from 32 does the arithmetic, AVX2+F16C
# (with FMA for the reductions and `fma`) runs from 8, and 128-bit F16C
# (`f16c_128`) from 4 for the conversions and arithmetic. BF16 runs AVX-512F
# (`avx512`: `to_f32`, `l2_squared_f32`) or AVX512-BF16 (`avx512bf16`: the
# rest; `dot_f32` from 32) from 16, AVX2 (with FMA for `dot_f32`,
# `l2_squared_f32` and `fma`) from 8, and SSE2 from 4. On AArch64 every
# operation runs NEON from 8, and BF16's `from_f32` and `dot_f32` first take
# FEAT_BF16 (`bf16`) from 8. Every kernel finishes its own tail and returns
# Nil or a reduction, so no event carries `done` (D8); each runs `n // w`
# full blocks first, so at the long length every kernel runs at least two.
# Every operation returns before dispatch on empty input.
private def half_rung(suffix : String, tier : Int32, w : Int32, predicate : Proc(Bool)) : ExplicitTier::Rung
  ExplicitTier::Rung.new(suffix, tier, predicate, w, auto_min: w)
end

# FP16's ladder below its tier-4 kernel. `fma` adds AVX2+F16C+FMA (the
# reductions and `fma`); `narrow` adds 128-bit F16C (the conversions and the
# arithmetic).
private def fp16_rungs(top : ExplicitTier::Rung, fma : Bool, narrow : Bool) : Array(ExplicitTier::Rung)
  rungs = [top]
  rungs << half_rung("avx2_f16c_fma", 3, 8, -> { SIMD::CPU.f16c_fma? }) if fma
  rungs << half_rung("avx2_f16c", 3, 8, -> { SIMD::CPU.f16c_avx2? })
  rungs << half_rung("f16c_128", 3, 4, -> { SIMD::CPU.f16c? }) if narrow
  rungs << half_rung("neon", 1, 8, -> { SIMD::CPU.features.neon? })
  rungs
end

# BF16's ladder below its tier-4 kernel. `fma` adds AVX2+FMA (`dot_f32`,
# `l2_squared_f32`, `fma`); `arm_bf16` adds FEAT_BF16 (`from_f32`, `dot_f32`).
private def bf16_rungs(top : ExplicitTier::Rung, fma : Bool, arm_bf16 : Bool) : Array(ExplicitTier::Rung)
  rungs = [top]
  rungs << half_rung("avx2_fma", 3, 8, -> { SIMD::CPU.fma? }) if fma
  rungs << half_rung("avx2", 3, 8, -> { SIMD::CPU.features.avx2? })
  rungs << half_rung("sse2", 1, 4, -> { SIMD::CPU.features.sse2? })
  rungs << half_rung("bf16", 1, 8, -> { SIMD::CPU.arm_bf16? }) if arm_bf16
  rungs << half_rung("neon", 1, 8, -> { SIMD::CPU.features.neon? })
  rungs
end

private def half_input_f32(n : Int32) : Slice(Float32)
  Slice(Float32).new(n) { |i| 0.25_f32 + (i % 13).to_f32 * 0.125_f32 }
end

private def fp16_input(n : Int32) : Slice(UInt16)
  Slice(UInt16).new(n) { |i| SIMD::FP16.from_f32_scalar(0.25_f32 + (i % 13).to_f32 * 0.125_f32) }
end

private def bf16_input(n : Int32) : Slice(UInt16)
  Slice(UInt16).new(n) { |i| SIMD::BF16.from_f32_scalar(0.25_f32 + (i % 13).to_f32 * 0.125_f32) }
end

private def half_rows : Array(ExplicitTier::OpRow)
  avx512 = half_rung("avx512", 4, 16, -> { SIMD::CPU.avx512? })
  avx512_fma = half_rung("avx512", 4, 16, -> { SIMD::CPU.avx512? && SIMD::CPU.fma? })
  fp16_ext = half_rung("avx512fp16", 4, 32, -> { SIMD::CPU.avx512_fp16? })
  bf16_ext = half_rung("avx512bf16", 4, 16, -> { SIMD::CPU.avx512_bf16? })
  bf16_dot = half_rung("avx512bf16", 4, 32, -> { SIMD::CPU.avx512_bf16? })
  rows = [] of ExplicitTier::OpRow

  rows << ExplicitTier::OpRow.new("FP16.to_f32", fp16_rungs(avx512, fma: false, narrow: true), ->(n : Int32, b : SIMD::Backend) {
    SIMD::FP16.to_f32(Slice(Float32).new(n, 0.0_f32), fp16_input(n), backend: b)
    nil
  }, selects_empty: false)
  rows << ExplicitTier::OpRow.new("FP16.from_f32", fp16_rungs(avx512, fma: false, narrow: true), ->(n : Int32, b : SIMD::Backend) {
    SIMD::FP16.from_f32(Slice(UInt16).new(n, 0_u16), half_input_f32(n), backend: b)
    nil
  }, selects_empty: false)
  rows << ExplicitTier::OpRow.new("FP16.dot_f32", fp16_rungs(avx512_fma, fma: true, narrow: false), ->(n : Int32, b : SIMD::Backend) {
    SIMD::FP16.dot_f32(fp16_input(n), fp16_input(n), backend: b)
    nil
  }, selects_empty: false)
  rows << ExplicitTier::OpRow.new("FP16.l2_squared_f32", fp16_rungs(avx512_fma, fma: true, narrow: false), ->(n : Int32, b : SIMD::Backend) {
    SIMD::FP16.l2_squared_f32(fp16_input(n), fp16_input(n), backend: b)
    nil
  }, selects_empty: false)
  {% for op in %w(add sub mul div) %}
    rows << ExplicitTier::OpRow.new("FP16.{{op.id}}", fp16_rungs(fp16_ext, fma: false, narrow: true), ->(n : Int32, b : SIMD::Backend) {
      SIMD::FP16.{{op.id}}(Slice(UInt16).new(n, 0_u16), fp16_input(n), fp16_input(n), backend: b)
      nil
    }, selects_empty: false)
  {% end %}
  rows << ExplicitTier::OpRow.new("FP16.fma", fp16_rungs(fp16_ext, fma: true, narrow: true), ->(n : Int32, b : SIMD::Backend) {
    SIMD::FP16.fma(Slice(UInt16).new(n, 0_u16), fp16_input(n), fp16_input(n), fp16_input(n), backend: b)
    nil
  }, selects_empty: false)

  rows << ExplicitTier::OpRow.new("BF16.to_f32", bf16_rungs(avx512, fma: false, arm_bf16: false), ->(n : Int32, b : SIMD::Backend) {
    SIMD::BF16.to_f32(Slice(Float32).new(n, 0.0_f32), bf16_input(n), backend: b)
    nil
  }, selects_empty: false)
  rows << ExplicitTier::OpRow.new("BF16.from_f32", bf16_rungs(bf16_ext, fma: false, arm_bf16: true), ->(n : Int32, b : SIMD::Backend) {
    SIMD::BF16.from_f32(Slice(UInt16).new(n, 0_u16), half_input_f32(n), backend: b)
    nil
  }, selects_empty: false)
  rows << ExplicitTier::OpRow.new("BF16.dot_f32", bf16_rungs(bf16_dot, fma: true, arm_bf16: true), ->(n : Int32, b : SIMD::Backend) {
    SIMD::BF16.dot_f32(bf16_input(n), bf16_input(n), backend: b)
    nil
  }, selects_empty: false)
  rows << ExplicitTier::OpRow.new("BF16.l2_squared_f32", bf16_rungs(avx512_fma, fma: true, arm_bf16: false), ->(n : Int32, b : SIMD::Backend) {
    SIMD::BF16.l2_squared_f32(bf16_input(n), bf16_input(n), backend: b)
    nil
  }, selects_empty: false)
  {% for op in %w(add sub mul div) %}
    rows << ExplicitTier::OpRow.new("BF16.{{op.id}}", bf16_rungs(bf16_ext, fma: false, arm_bf16: false), ->(n : Int32, b : SIMD::Backend) {
      SIMD::BF16.{{op.id}}(Slice(UInt16).new(n, 0_u16), bf16_input(n), bf16_input(n), backend: b)
      nil
    }, selects_empty: false)
  {% end %}
  rows << ExplicitTier::OpRow.new("BF16.fma", bf16_rungs(bf16_ext, fma: true, arm_bf16: false), ->(n : Int32, b : SIMD::Backend) {
    SIMD::BF16.fma(Slice(UInt16).new(n, 0_u16), bf16_input(n), bf16_input(n), bf16_input(n), backend: b)
    nil
  }, selects_empty: false)
  rows
end

# Distances (src/simd/distances.cr, docs/API.md). Each operation passes one
# selection point with no length policy: Auto runs the first kernel whose CPU
# requirement holds, from one element, and every kernel finishes its own
# tail. The kernels return a count, a sum or a tuple of sums, never how many
# elements they handled, so no event carries `done`; each runs `n // w` full
# vector blocks, at least two at the long length. Every operation returns
# before dispatch on empty input. `l2_f32`/`l2_f64` run `l2_squared_*`'s
# selection point and report under its name, and `cosine_distance_*` under
# `cosine_similarity_*`'s; `jaccard_bits` and `tanimoto_distance_bits` share
# one bit-count selection point, and each reports under its own name.
#
# The popcount ladder of hamming_bits, jaccard_bits and tanimoto_distance_bits.
# `size` is the element size in bytes: the `Slice(UInt64)` overloads count
# words.
private def popcount_rungs(size : Int32) : Array(ExplicitTier::Rung)
  [
    # vpopcntq and vpopcntb: AVX512-VPOPCNTDQ and BITALG.
    ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512_popcnt? }, 64 // size),
    ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 32 // size),
    ExplicitTier::Rung.new("ssse3", 2, -> { SIMD::CPU.ssse3? }, 16 // size),
    # popcntq over 64-bit words; POPCNT is a tier-2 feature (D4).
    ExplicitTier::Rung.new("popcnt", 2, -> { SIMD::CPU.popcnt? }, 8 // size),
    ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, 16 // size),
  ]
end

# hamming_bytes: each x86-64 tier compares bytes into a bit mask and counts
# it with popcntq where the CPU has POPCNT, or by SWAR; the SSE2 compare with
# popcntq is a tier-2 kernel.
private def hamming_bytes_rungs : Array(ExplicitTier::Rung)
  [
    ExplicitTier::Rung.new("avx512_popcnt", 4, -> { SIMD::CPU.avx512? && SIMD::CPU.popcnt? }, 64),
    ExplicitTier::Rung.new("avx512_swar", 4, -> { SIMD::CPU.avx512? }, 64),
    ExplicitTier::Rung.new("avx2_popcnt", 3, -> { SIMD::CPU.features.avx2? && SIMD::CPU.popcnt? }, 32),
    ExplicitTier::Rung.new("avx2_swar", 3, -> { SIMD::CPU.features.avx2? }, 32),
    ExplicitTier::Rung.new("sse2_popcnt", 2, -> { SIMD::CPU.features.sse2? && SIMD::CPU.popcnt? }, 16),
    ExplicitTier::Rung.new("sse2_swar", 1, -> { SIMD::CPU.features.sse2? }, 16),
    ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, 16),
  ]
end

# dot, l2_squared and cosine_similarity: AVX-512 with FMA, AVX2 with FMA,
# AVX2, SSE2 or NEON. The arguments are each kernel's vector block in
# elements (cosine_similarity_f32 widens to Float64 on x86-64).
private def float_distance_rungs(w512 : Int32, w256 : Int32, w128 : Int32, w_neon : Int32) : Array(ExplicitTier::Rung)
  [
    ExplicitTier::Rung.new("avx512_fma", 4, -> { SIMD::CPU.avx512? && SIMD::CPU.fma? }, w512),
    ExplicitTier::Rung.new("avx2_fma", 3, -> { SIMD::CPU.fma? }, w256),
    ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, w256),
    ExplicitTier::Rung.new("sse2", 1, -> { SIMD::CPU.features.sse2? }, w128),
    ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, w_neon),
  ]
end

private def distance_words(n : Int32, seed : UInt64) : Slice(UInt64)
  Slice(UInt64).new(n) { |i| (i.to_u64 &+ seed) &* 0x9E37_79B9_7F4A_7C15_u64 }
end

private def distance_rows : Array(ExplicitTier::OpRow)
  bytes = popcount_rungs(1)
  words = popcount_rungs(8)
  rows = [
    ExplicitTier::OpRow.new("SIMD.hamming_bits", bytes, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.hamming_bits(ORACLE_A[0, n], ORACLE_B[0, n], backend: backend)
      nil
    }, selects_empty: false),
    ExplicitTier::OpRow.new("SIMD.hamming_bits", words, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.hamming_bits(distance_words(n, 1), distance_words(n, 7), backend: backend)
      nil
    }, selects_empty: false),
    ExplicitTier::OpRow.new("SIMD.jaccard_bits", bytes, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.jaccard_bits(ORACLE_A[0, n], ORACLE_B[0, n], backend: backend)
      nil
    }, selects_empty: false),
    ExplicitTier::OpRow.new("SIMD.jaccard_bits", words, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.jaccard_bits(distance_words(n, 1), distance_words(n, 7), backend: backend)
      nil
    }, selects_empty: false),
    ExplicitTier::OpRow.new("SIMD.tanimoto_distance_bits", bytes, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.tanimoto_distance_bits(ORACLE_A[0, n], ORACLE_B[0, n], backend: backend)
      nil
    }, selects_empty: false),
    ExplicitTier::OpRow.new("SIMD.tanimoto_distance_bits", words, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.tanimoto_distance_bits(distance_words(n, 1), distance_words(n, 7), backend: backend)
      nil
    }, selects_empty: false),
    ExplicitTier::OpRow.new("SIMD.hamming_bytes", hamming_bytes_rungs, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.hamming_bytes(ORACLE_A[0, n], ORACLE_B[0, n], backend: backend)
      nil
    }, selects_empty: false),
  ]
  {% for bits in [32, 64] %}
    {% t = "Float#{bits}".id %}
    input{{bits}} = ->(n : Int32, seed : Int32) { Slice({{t}}).new(n) { |i| {{t}}.new((i * seed) % 17 - 8) * {{t}}.new(0.25) } }
    # SME2 runs the dot products under Auto from 14 KiB of each input,
    # explicit NEON at every length.
    {% if bits == 32 %}
      flat{{bits}} = float_distance_rungs(16, 8, 4, 4)
      cosine{{bits}} = float_distance_rungs(8, 4, 2, 4)
      sme2_dot{{bits}} = ExplicitTier::Rung.new("neon_sme2", 1, -> { SIMD::CPU.sme2? }, 16, auto_min: 3584)
    {% else %}
      flat{{bits}} = float_distance_rungs(8, 4, 2, 2)
      cosine{{bits}} = float_distance_rungs(8, 4, 2, 2)
      sme2_dot{{bits}} = ExplicitTier::Rung.new("neon_sme2", 1, -> { SIMD::CPU.sme2? && SIMD::CPU.sme_f64f64? }, 8, auto_min: 1792)
    {% end %}
    rows << ExplicitTier::OpRow.new("SIMD.dot_f{{bits}}", [sme2_dot{{bits}}] + flat{{bits}}, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.dot_f{{bits}}(input{{bits}}.call(n, 3), input{{bits}}.call(n, 5), backend: backend)
      nil
    }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("SIMD.l2_squared_f{{bits}}", flat{{bits}}, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.l2_squared_f{{bits}}(input{{bits}}.call(n, 3), input{{bits}}.call(n, 5), backend: backend)
      nil
    }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("SIMD.l2_squared_f{{bits}}", flat{{bits}}, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.l2_f{{bits}}(input{{bits}}.call(n, 3), input{{bits}}.call(n, 5), backend: backend)
      nil
    }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("SIMD.cosine_similarity_f{{bits}}", cosine{{bits}}, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.cosine_similarity_f{{bits}}(input{{bits}}.call(n, 3), input{{bits}}.call(n, 5), backend: backend)
      nil
    }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("SIMD.cosine_similarity_f{{bits}}", cosine{{bits}}, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.cosine_distance_f{{bits}}(input{{bits}}.call(n, 3), input{{bits}}.call(n, 5), backend: backend)
      nil
    }, selects_empty: false)
  {% end %}
  rows
end

# LinAlg (src/simd/linalg.cr, docs/API.md). Each call selects one kernel set
# by CPU alone: AVX-512F with FMA, AVX2 with FMA, AVX2, SSE2 or NEON. axpy
# then runs its kernel from one vector of input, and gemv from one vector of
# `x` (`k` at least the same width); below that the scalar loop does all of
# it, so on Auto a short input runs Scalar even where a narrower kernel would
# fit (select-then-guard). gemm has no length condition: it runs the set's
# 4-row tiles and one-row edge kernels wherever they fit and scalar code
# elsewhere, so its event names the set at every shape. axpy's kernels report
# how many elements they handled; gemv's return a dot product or nothing and
# gemm's nothing, so theirs carry no `done`. An event's `n` is the dimension
# the kernels vectorize: the length for axpy, `k` for gemv and `n` for gemm;
# each operation returns before dispatch when it is 0. `w` is the vector in
# elements for axpy and gemv, the tile's width (NR) for gemm.
private def linalg_rungs(w512 : Int32, w256 : Int32, w128 : Int32, guarded : Bool, sme : Proc(Bool)? = nil) : Array(ExplicitTier::Rung)
  rungs = [
    ExplicitTier::Rung.new("avx512_fma", 4, -> { SIMD::CPU.avx512? && SIMD::CPU.fma? }, w512, auto_min: guarded ? w512 : nil),
    ExplicitTier::Rung.new("avx2_fma", 3, -> { SIMD::CPU.fma? }, w256, auto_min: guarded ? w256 : nil),
    ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, w256, auto_min: guarded ? w256 : nil),
    ExplicitTier::Rung.new("sse2", 1, -> { SIMD::CPU.features.sse2? }, w128, auto_min: guarded ? w128 : nil),
  ]
  # gemm's SME set: Auto takes it from shapes this row (k = 3) never
  # reaches, explicit NEON at every shape.
  if sme
    rungs << ExplicitTier::Rung.new("neon_sme", 1, sme, w128, explicit_only: true)
  end
  rungs << ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, w128, auto_min: guarded ? w128 : nil)
  rungs
end

private def linalg_rows : Array(ExplicitTier::OpRow)
  rows = [] of ExplicitTier::OpRow
  guard = ExplicitTier::Shape::SelectThenGuard
  {% for bits in [32, 64] %}
    {% t = "Float#{bits}".id %}
    input{{bits}} = ->(n : Int32) { Slice({{t}}).new(n) { |i| {{t}}.new(0.25 + (i % 13) * 0.125) } }
    # One 512-, 256- and 128-bit vector; gemm's tiles are two vectors wide
    # (4 x 4 on SSE2 and NEON, which is two vectors only for Float64).
    vector{{bits}} = linalg_rungs({{512 // bits}}, {{256 // bits}}, {{128 // bits}}, true)
    tiles{{bits}} = linalg_rungs({{1024 // bits}}, {{512 // bits}}, 4, false, {{ bits == 32 ? "-> { SIMD::CPU.sme? }".id : "-> { SIMD::CPU.sme_f64f64? }".id }})
    rows << ExplicitTier::OpRow.new("LinAlg.axpy_f{{bits}}", vector{{bits}}, ->(n : Int32, backend : SIMD::Backend) {
      SIMD::LinAlg.axpy_f{{bits}}(input{{bits}}.call(n), {{t}}.new(1.5), input{{bits}}.call(n), backend: backend)
      nil
    }, shape: guard, selects_empty: false)
    # Five rows, so the 4-row kernel and the one-row kernel both run.
    rows << ExplicitTier::OpRow.new("LinAlg.gemv_f{{bits}}", vector{{bits}}, ->(n : Int32, backend : SIMD::Backend) {
      SIMD::LinAlg.gemv_f{{bits}}(Slice({{t}}).new(5, {{t}}.zero), input{{bits}}.call(5 * n), input{{bits}}.call(n), 5, n, backend: backend)
      nil
    }, shape: guard, selects_empty: false)
    # `C` is 5 x n with k = 3: a block of 4-row tiles and a row below it.
    rows << ExplicitTier::OpRow.new("LinAlg.gemm_f{{bits}}", tiles{{bits}}, ->(n : Int32, backend : SIMD::Backend) {
      SIMD::LinAlg.gemm_f{{bits}}(Slice({{t}}).new(5 * n, {{t}}.zero), input{{bits}}.call(5 * 3), input{{bits}}.call(3 * n), 5, n, 3, backend: backend)
      nil
    }, shape: guard, selects_empty: false)
  {% end %}
  rows
end

# Compress and expand (src/simd/compress.cr, docs/API.md). Each call counts
# the mask's set bits, then compacts or expands with one kernel; the
# allocating `_copy` variants count first and then call `compress` or
# `expand`, which count again. Neither selection point has a length policy:
# Auto runs the first kernel whose CPU requirement holds, from one element,
# and each kernel finishes its own tail. The kernels return the selected or
# consumed count, not how many elements they handled, so no event carries
# `done`; each runs full vector blocks while the source and the destination
# both have one left, which a mask with 7 bits of every 8 set gives at least
# twice at the long length. Every operation returns before any selection on
# empty input. An event's `n` is the call's element count (the source's for
# compress, the destination's for expand).
#
# The mask count: `popcntq` over 8 mask bytes (64 elements) at a time where
# the CPU has POPCNT, a tier-2 feature (D4); otherwise plain Crystal.
private def count_mask_rungs : Array(ExplicitTier::Rung)
  [ExplicitTier::Rung.new("popcnt", 2, -> { SIMD::CPU.popcnt? }, 64)]
end

# The compaction or expansion of `bits`-wide elements. The 8- and 16-bit
# AVX-512 kernels use AVX512-VBMI2 (`vpcompressb/w`, `vpexpandb/w`), the
# 32- and 64-bit ones AVX-512F; all four count with `popcntq`. The 8-bit
# compress has two AVX2 kernels: `pdep`/`pext` where the CPU has BMI2 (a
# tier-3 feature, D4), else a lookup table. The SSSE3 kernels shuffle with
# `pshufb`. `w` is each kernel's block in elements.
private def compress_rungs(bits : Int32, expand : Bool) : Array(ExplicitTier::Rung)
  avx512 = bits <= 16 ? -> { SIMD::CPU.avx512? && SIMD::CPU.popcnt? && SIMD::CPU.avx512_vbmi2? } : -> { SIMD::CPU.avx512? && SIMD::CPU.popcnt? }
  rungs = [ExplicitTier::Rung.new("avx512", 4, avx512, 512 // bits)]
  if bits == 8 && !expand
    rungs << ExplicitTier::Rung.new("avx2_bmi2", 3, -> { SIMD::CPU.features.avx2? && SIMD::CPU.bmi2? }, 8)
    rungs << ExplicitTier::Rung.new("avx2_lut", 3, -> { SIMD::CPU.features.avx2? }, 8)
  else
    rungs << ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, Math.min(8, 256 // bits))
  end
  rungs << ExplicitTier::Rung.new("ssse3", 2, -> { SIMD::CPU.ssse3? }, Math.min(8, 128 // bits))
  rungs << ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, Math.min(8, 128 // bits))
  rungs
end

# A canonical mask of `n` lanes with 7 bits of every 8 set, bit 0 included,
# so every call with `n >= 1` selects an element and reaches its kernel.
private def compress_oracle_mask(n : Int32) : Bytes
  mask = Bytes.new((n + 7) // 8, 0xEF_u8)
  mask[-1] &= 0xFF_u8 >> (8 - n % 8) if n % 8 != 0
  mask
end

private def compress_oracle_input(type : T.class, n : Int32) : Slice(T) forall T
  Slice(T).new(n) { |i| T.new(i % 100) }
end

private def compress_rows : Array(ExplicitTier::OpRow)
  rows = [] of ExplicitTier::OpRow
  {% for t in [UInt8, Int8, UInt16, Int16, UInt32, Int32, Float32, UInt64, Int64, Float64] %}
    rows << ExplicitTier::OpRow.new("SIMD.compress", compress_rungs(sizeof({{t}}) * 8, false), ->(n : Int32, backend : SIMD::Backend) {
      SIMD.compress(Slice({{t}}).new(n, {{t}}.zero), compress_oracle_input({{t}}, n), compress_oracle_mask(n), backend: backend)
      nil
    }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("SIMD.compress/count_mask_bits", count_mask_rungs, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.compress(Slice({{t}}).new(n, {{t}}.zero), compress_oracle_input({{t}}, n), compress_oracle_mask(n), backend: backend)
      nil
    }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("SIMD.compress_copy/count_mask_bits", count_mask_rungs, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.compress_copy(compress_oracle_input({{t}}, n), compress_oracle_mask(n), backend: backend)
      nil
    }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("SIMD.expand", compress_rungs(sizeof({{t}}) * 8, true), ->(n : Int32, backend : SIMD::Backend) {
      SIMD.expand(Slice({{t}}).new(n, {{t}}.zero), compress_oracle_input({{t}}, n), compress_oracle_mask(n), backend: backend)
      nil
    }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("SIMD.expand/count_mask_bits", count_mask_rungs, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.expand(Slice({{t}}).new(n, {{t}}.zero), compress_oracle_input({{t}}, n), compress_oracle_mask(n), backend: backend)
      nil
    }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("SIMD.expand_copy/count_mask_bits", count_mask_rungs, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.expand_copy(compress_oracle_input({{t}}, n), compress_oracle_mask(n), n, backend: backend)
      nil
    }, selects_empty: false)
  {% end %}
  rows
end

# Complex (src/simd/complex.cr, docs/API.md). Each operation passes one
# selection point with no length policy: Auto runs the first kernel whose CPU
# requirement holds, from one complex value, and every kernel finishes its
# own tail. mul and mul_conj run AVX-512F, AVX2 with FMA, AVX2, SSE3 (its
# addsubps/addsubpd, which the dispatcher gates on SSSE3; both are tier-2
# features, D4), SSE2 or NEON; magnitude_sq runs AVX-512F, AVX2, SSE2 or
# NEON. The kernels return nothing, so no event carries `done`; each runs
# `n // w` full blocks first, at least two at the long length. Every
# operation returns before dispatch on empty input. A row's `n` counts
# complex values (`2 * n` floats in each interleaved input) and `w` is each
# kernel's block in complex values: one vector of products for mul and
# mul_conj (two for NEON), one vector of results for magnitude_sq.
private def complex_rungs(w512 : Int32, w256 : Int32, w128 : Int32, w_neon : Int32, mul : Bool) : Array(ExplicitTier::Rung)
  rungs = [ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? }, w512)]
  rungs << ExplicitTier::Rung.new("avx2_fma", 3, -> { SIMD::CPU.fma? }, w256) if mul
  rungs << ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, w256)
  rungs << ExplicitTier::Rung.new("sse3", 2, -> { SIMD::CPU.ssse3? }, w128) if mul
  rungs << ExplicitTier::Rung.new("sse2", 1, -> { SIMD::CPU.features.sse2? }, w128)
  rungs << ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, w_neon)
  rungs
end

private def complex_rows : Array(ExplicitTier::OpRow)
  rows = [] of ExplicitTier::OpRow
  {% for bits in [32, 64] %}
    {% t = "Float#{bits}".id %}
    input{{bits}} = ->(n : Int32, seed : Int32) { Slice({{t}}).new(2 * n) { |i| {{t}}.new((i * seed) % 17 - 8) * {{t}}.new(0.25) } }
    mul{{bits}} = complex_rungs({{512 // (2 * bits)}}, {{256 // (2 * bits)}}, {{128 // (2 * bits)}}, {{256 // (2 * bits)}}, true)
    magnitude{{bits}} = complex_rungs({{512 // bits}}, {{256 // bits}}, {{128 // bits}}, {{128 // bits}}, false)
    rows << ExplicitTier::OpRow.new("Complex.mul_f{{bits}}", mul{{bits}}, ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Complex.mul_f{{bits}}(Slice({{t}}).new(2 * n, {{t}}.zero), input{{bits}}.call(n, 3), input{{bits}}.call(n, 5), backend: backend)
      nil
    }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("Complex.mul_conj_f{{bits}}", mul{{bits}}, ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Complex.mul_conj_f{{bits}}(Slice({{t}}).new(2 * n, {{t}}.zero), input{{bits}}.call(n, 3), input{{bits}}.call(n, 5), backend: backend)
      nil
    }, selects_empty: false)
    rows << ExplicitTier::OpRow.new("Complex.magnitude_sq_f{{bits}}", magnitude{{bits}}, ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Complex.magnitude_sq_f{{bits}}(Slice({{t}}).new(n, {{t}}.zero), input{{bits}}.call(n, 3), backend: backend)
      nil
    }, selects_empty: false)
  {% end %}
  rows
end

# Quant (src/simd/quant.cr, docs/API.md). On x86-64 each call selects one
# kernel by CPU alone and then runs it only from one block of that kernel's
# width, so on Auto a shorter input runs Scalar, not a narrower kernel
# (select-then-guard). The 8-bit dot products and gemv run AVX512-VNNI from
# 64 bytes (gemv: columns), AVX-VNNI from 32, AVX2 from 16 and SSE2 from 8,
# except that AVX512-VNNI starts at 16 bytes (gemv: columns), as one masked
# block below 64, and that gemv on a CPU with AVX-VNNI runs the AVX2 kernels
# from 16 to 31 columns.
# quantize_sym_f32_to_i8's max-abs pass and dequantize_sym_i8_to_f32 run
# AVX-512F from 16 elements, AVX2 from 8 and SSE2 from 4; its quantize pass
# runs every tier from 16. On AArch64 Auto chooses by length first: FEAT_I8MM
# (`usdot`: dot_u8_i8, gemv), else FEAT_DotProd (`sdot`: dot_i8_i8, and
# dot_u8_i8 and gemv with a bias) from 32 bytes (gemv: 24 columns), else the
# widening NEON kernel from 16 bytes (fall-through); the max-abs pass runs NEON from 4 elements, the quantize
# pass and dequantize from 16. The quantize pass and dequantize report how
# many elements they handled; the dot kernels and the max-abs pass return a
# reduction and gemv a row of sums, so theirs carry no `done` (D8), and each
# runs `n // w` full blocks first, at least two at the long length. Every
# operation returns before dispatch on empty input (gemv: when `k` is 0). An
# event's `n` is the length, or `k` for gemv. `quantize_sym_f32_to_i8` reports
# each pass, `/max_abs` then `/quantize`.
private def quant_dot_rungs(exts : Array({String, Proc(Bool)}), ext_w : Int32, ext_min : Int32, avx512_min : Int32 = 64, vnni_step_down : Bool = false) : Array(ExplicitTier::Rung)
  [
    ExplicitTier::Rung.new("avx512_vnni", 4, -> { SIMD::CPU.avx512_vnni? && SIMD::CPU.bmi2? }, 64, auto_min: avx512_min),
    # AVX-VNNI: VEX-encoded vpdpbusd, a tier-3 feature (D4).
    # gemv: below one AVX-VNNI block, Auto steps down to the AVX2 kernels.
    ExplicitTier::Rung.new("avx_vnni", 3, -> { SIMD::CPU.avx_vnni? }, 32, auto_min: 32, step_down: vnni_step_down ? "avx2" : nil),
    ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 16, auto_min: 16),
    ExplicitTier::Rung.new("sse2", 1, -> { SIMD::CPU.features.sse2? }, 8, auto_min: 8),
  ] + exts.map { |(ext, predicate)|
    # DotProd and I8MM belong to NEON's tier (D4).
    ExplicitTier::Rung.new(ext, 1, predicate, ext_w, auto_min: ext_min)
  } + [
    ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, 16, auto_min: 16),
  ]
end

# The dot products and gemv choose by CPU first on x86-64, by length first on
# AArch64 (above).
private def quant_dot_shape : ExplicitTier::Shape
  {% if flag?(:aarch64) %}
    ExplicitTier::Shape::FallThrough
  {% else %}
    ExplicitTier::Shape::SelectThenGuard
  {% end %}
end

# The Float32 passes: AVX-512F from 16 elements, then AVX2, SSE2 and NEON
# from the given lengths, each also its vector block.
private def quant_f32_rungs(avx2 : Int32, sse2 : Int32, neon : Int32) : Array(ExplicitTier::Rung)
  [
    ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? }, 16, auto_min: 16),
    ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, avx2, auto_min: avx2),
    ExplicitTier::Rung.new("sse2", 1, -> { SIMD::CPU.features.sse2? }, sse2, auto_min: sse2),
    ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, neon, auto_min: neon),
  ]
end

private def quant_u8(n : Int32) : Slice(UInt8)
  Slice(UInt8).new(n) { |i| (i &* 37 &+ 11).to_u8! }
end

private def quant_i8(n : Int32, seed : Int32 = 7) : Slice(Int8)
  Slice(Int8).new(n) { |i| (i &* 101 &+ seed).to_i8! }
end

# Finite, nonzero and normal, so quantize_sym_f32_to_i8 runs both passes.
private def quant_f32(n : Int32) : Slice(Float32)
  Slice(Float32).new(n) { |i| 0.25_f32 + (i % 13).to_f32 * 0.125_f32 }
end

private def quant_rows : Array(ExplicitTier::OpRow)
  guard = ExplicitTier::Shape::SelectThenGuard
  i8mm = -> { SIMD::CPU.i8mm? }
  dotprod = -> { SIMD::CPU.dotprod? }
  u8i8 = [{"neon_i8mm", i8mm}, {"neon_dotprod", dotprod}]
  sme2_dot = ExplicitTier::Rung.new("neon_sme2", 1, -> { SIMD::CPU.sme2? }, 64, auto_min: 8192)
  [
    # SME2 runs the dot products under Auto from 8,192 bytes, explicit NEON
    # at every length.
    ExplicitTier::OpRow.new("Quant.dot_u8_i8", [sme2_dot] + quant_dot_rungs(u8i8, 64, 32, 16), ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Quant.dot_u8_i8(quant_u8(n), quant_i8(n), backend: backend)
      nil
    }, shape: quant_dot_shape, selects_empty: false),
    ExplicitTier::OpRow.new("Quant.dot_i8_i8", [sme2_dot] + quant_dot_rungs([{"neon_dotprod", dotprod}], 64, 32, 16), ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Quant.dot_i8_i8(quant_i8(n), quant_i8(n, 59), backend: backend)
      nil
    }, shape: quant_dot_shape, selects_empty: false),
    # Five rows, so the 4-row kernel and the one-row kernel both run. At a
    # 128-bit streaming vector length a pass of SME2's `gemv_four_vectors`
    # is 4 rows, so explicit NEON runs SME2 there, and Auto from k = 1,024.
    ExplicitTier::OpRow.new("Quant.gemv_u8_i8_i32", [ExplicitTier::Rung.new("neon_sme2", 1, -> { SIMD::CPU.sme2? && SIMD::CPU.sme_vector_bytes // 4 <= 5 }, 16, auto_min: 1024)] + quant_dot_rungs(u8i8, 32, 24, 16, vnni_step_down: true), ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Quant.gemv_u8_i8_i32(Slice(Int32).new(5, 0), quant_u8(5 * n), quant_i8(n), 5, n, backend: backend)
      nil
    }, shape: quant_dot_shape, selects_empty: false),
    # 256 rows, a whole pass of either SME2 layout at every streaming vector
    # length to 2,048 bits: Auto takes SME2 from k = 64 (16 KiB of A),
    # explicit NEON at every k.
    ExplicitTier::OpRow.new("Quant.gemv_u8_i8_i32", [ExplicitTier::Rung.new("neon_sme2", 1, -> { SIMD::CPU.sme2? }, 16, auto_min: 64)] + quant_dot_rungs(u8i8, 32, 24, 16, vnni_step_down: true), ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Quant.gemv_u8_i8_i32(Slice(Int32).new(256, 0), quant_u8(256 * n), quant_i8(n), 256, n, backend: backend)
      nil
    }, shape: quant_dot_shape, selects_empty: false),
    ExplicitTier::OpRow.new("Quant.quantize_sym_f32_to_i8/max_abs", quant_f32_rungs(8, 4, 4), ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Quant.quantize_sym_f32_to_i8(Slice(Int8).new(n, 0_i8), quant_f32(n), backend: backend)
      nil
    }, shape: guard, selects_empty: false),
    ExplicitTier::OpRow.new("Quant.quantize_sym_f32_to_i8/quantize", quant_f32_rungs(16, 16, 16), ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Quant.quantize_sym_f32_to_i8(Slice(Int8).new(n, 0_i8), quant_f32(n), backend: backend)
      nil
    }, shape: guard, selects_empty: false),
    ExplicitTier::OpRow.new("Quant.dequantize_sym_i8_to_f32", quant_f32_rungs(8, 4, 16), ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Quant.dequantize_sym_i8_to_f32(Slice(Float32).new(n, 0.0_f32), quant_i8(n), 0.5_f32, backend: backend)
      nil
    }, shape: guard, selects_empty: false),
  ]
end

# Carry-less multiply, CRC-32C and GFNI (src/simd/clmul.cr, docs/API.md).
# clmul64 and the one-word prefix_xor run PCLMULQDQ or PMULL, else Scalar;
# they have no length, so their rows ignore `n` and report `n = 1`. The batch
# prefix_xor runs VPCLMULQDQ on AVX-512 (8 words per iteration) or AVX2 (4),
# PCLMULQDQ (2) or PMULL (2), with no length condition. crc32c runs the same
# four kernel kinds on 64 bytes per iteration; Auto takes VPCLMULQDQ from 64
# bytes and PCLMULQDQ and PMULL from 16. gf2p8affine and bit_reverse_bytes
# run GFNI on AVX-512 (64 bytes per iteration), AVX2 (32) and SSE (16), then
# the nibble-table kernels on AVX2 (32) and SSSE3 (16), or NEON (16 bytes
# for gf2p8affine's tables, 64 for bit_reverse_bytes's `rbit`), with no
# length condition. Legacy PCLMULQDQ and GFNI are SSE41's tier, the VEX
# forms AVX2's and the EVEX forms AVX512's (D4). No kernel returns how many
# elements it handled (CRC-32C returns the checksum, the others a product or
# nothing), so no event carries `done`. Each batch operation returns before
# dispatch on empty input.
private def clmul_words(n : Int32) : Slice(UInt64)
  Slice(UInt64).new(n) { |i| ((i.to_u64 &+ 1_u64) &* 0x9E37_79B9_7F4A_7C15_u64) ^ (i.to_u64 << 32) }
end

private def gfni_rungs(neon_w : Int32) : Array(ExplicitTier::Rung)
  [
    ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.gfni_avx512? }, 64),
    ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.gfni_avx2? }, 32),
    ExplicitTier::Rung.new("sse_gfni", 2, -> { SIMD::CPU.gfni? }, 16),
    ExplicitTier::Rung.new("avx2_lut", 3, -> { SIMD::CPU.features.avx2? }, 32),
    ExplicitTier::Rung.new("ssse3_lut", 2, -> { SIMD::CPU.ssse3? }, 16),
    ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, neon_w),
  ]
end

private def clmul_rows : Array(ExplicitTier::OpRow)
  word = [
    ExplicitTier::Rung.new("pclmul", 2, -> { SIMD::CPU.pclmulqdq? }, 1),
    ExplicitTier::Rung.new("pmull", 1, -> { SIMD::CPU.pmull? }, 1),
  ]
  prefix = [
    ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.vpclmulqdq_avx512? }, 8),
    ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.vpclmulqdq? }, 4),
    ExplicitTier::Rung.new("pclmul", 2, -> { SIMD::CPU.pclmulqdq? }, 2),
    ExplicitTier::Rung.new("pmull", 1, -> { SIMD::CPU.pmull? }, 2),
  ]
  crc = [
    ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.vpclmulqdq_avx512? }, 64, auto_min: 64),
    ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.vpclmulqdq? }, 64, auto_min: 64),
    ExplicitTier::Rung.new("pclmul", 2, -> { SIMD::CPU.pclmulqdq? }, 64, auto_min: 16),
    ExplicitTier::Rung.new("pmull", 1, -> { SIMD::CPU.pmull? }, 64, auto_min: 16),
  ]
  [
    ExplicitTier::OpRow.new("SIMD.clmul64", word, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.clmul64(0xF0E1_D2C3_B4A5_9687_u64, 0x1357_9BDF_2468_ACE0_u64, backend: backend)
      nil
    }),
    ExplicitTier::OpRow.new("SIMD.prefix_xor", word, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.prefix_xor(0x8000_0001_0001_0001_u64, backend: backend)
      nil
    }),
    ExplicitTier::OpRow.new("SIMD.prefix_xor", prefix, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.prefix_xor(Slice(UInt64).new(n, 0_u64), clmul_words(n), backend: backend)
      nil
    }, selects_empty: false),
    ExplicitTier::OpRow.new("SIMD.crc32c", crc, ->(n : Int32, backend : SIMD::Backend) {
      SIMD.crc32c(ORACLE_A[0, n], 0x1234_5678_u32, backend: backend)
      nil
    }, selects_empty: false),
    ExplicitTier::OpRow.new("SIMD.gf2p8affine", gfni_rungs(16), ->(n : Int32, backend : SIMD::Backend) {
      SIMD.gf2p8affine(Bytes.new(n), ORACLE_A[0, n], 0xF1E2_D3C4_B5A6_9788_u64, 0xA5_u8, backend: backend)
      nil
    }, selects_empty: false),
    ExplicitTier::OpRow.new("SIMD.bit_reverse_bytes", gfni_rungs(64), ->(n : Int32, backend : SIMD::Backend) {
      SIMD.bit_reverse_bytes(Bytes.new(n), ORACLE_A[0, n], backend: backend)
      nil
    }, selects_empty: false),
  ]
end

# Base64 (src/simd/base64.cr, docs/API.md). Encode and decode each select
# one kernel by CPU alone, with no length condition: AVX-512 VBMI, AVX2,
# SSSE3 (tier 2, D4) or NEON, else Scalar. Each kernel consumes whole
# blocks of source (encode: 48, 24 and 12 bytes, NEON 48; decode: 64, 32 and
# 16 characters, NEON 64), none of a short input, and returns how many
# source bytes it consumed before the scalar tail, so every event carries
# `done`. The events are named by alphabet, `encode_to_string` and
# `decode_to_bytes` reporting as the operation they run. A decode row's `n`
# is the decoded length: its call decodes the encoding of `n` bytes, so
# `n = 1` is 4 or 2 characters and no whole block. Every operation returns
# before dispatch on empty input. `w` is the kernel's block in source bytes.
private BASE64_ORACLE_RAW = Bytes.new(512) { |i| (i &* 73 &+ 5).to_u8! }

private def base64_rungs(w512 : Int32, w256 : Int32, w128 : Int32, neon : Int32) : Array(ExplicitTier::Rung)
  [
    ExplicitTier::Rung.new("avx512vbmi", 4, -> { SIMD::CPU.avx512_vbmi? }, w512),
    ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, w256),
    ExplicitTier::Rung.new("ssse3", 2, -> { SIMD::CPU.ssse3? }, w128),
    ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, neon),
  ]
end

private def base64_rows : Array(ExplicitTier::OpRow)
  encode = base64_rungs(48, 24, 12, 48)
  decode = base64_rungs(64, 32, 16, 64)
  raw = ->(n : Int32) { BASE64_ORACLE_RAW[0, n] }
  [
    ExplicitTier::OpRow.new("Base64.encode", encode, ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Base64.encode(Bytes.new(SIMD::Base64.encoded_size(n)), raw.call(n), backend: backend)
      nil
    }, selects_empty: false),
    ExplicitTier::OpRow.new("Base64.encode_urlsafe", encode, ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Base64.encode_urlsafe(Bytes.new(SIMD::Base64.encoded_size(n, padding: false)), raw.call(n), padding: false, backend: backend)
      nil
    }, selects_empty: false),
    ExplicitTier::OpRow.new("Base64.encode_urlsafe", encode, ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Base64.encode_to_string(raw.call(n), urlsafe: true, backend: backend)
      nil
    }, selects_empty: false),
    ExplicitTier::OpRow.new("Base64.decode", decode, ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Base64.decode(Bytes.new(n), ::Base64.strict_encode(raw.call(n)).to_slice, backend: backend)
      nil
    }, selects_empty: false),
    ExplicitTier::OpRow.new("Base64.decode_urlsafe", decode, ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Base64.decode_urlsafe(Bytes.new(n), ::Base64.urlsafe_encode(raw.call(n), padding: false).to_slice, backend: backend)
      nil
    }, selects_empty: false),
    ExplicitTier::OpRow.new("Base64.decode", decode, ->(n : Int32, backend : SIMD::Backend) {
      SIMD::Base64.decode_to_bytes(::Base64.strict_encode(raw.call(n)), backend: backend)
      nil
    }, selects_empty: false),
  ]
end

# JSON Stage-1 (src/simd/json.cr header, docs/API.md). Each call selects one
# 64-byte block classifier by CPU alone: AVX-512BW, AVX2, SSSE3 or NEON,
# else Scalar. There is no length condition: the classifier runs on every
# full 64-byte block and on the space-padded copy of the tail, so it runs at
# every length from 1, and at the long length on three full blocks. The
# same call selects, once, the one-word prefix_xor kernel its blocks run
# (PCLMULQDQ or PMULL, else Scalar, as `SIMD.prefix_xor(mask)` does), and
# reports it as one `SIMD.prefix_xor` event, so it has a row of its own.
# No kernel here returns a processed count, so no event has `done` (D8).
# The call also passes its backend to `UTF8.valid?`, whose event falls under
# the same ceiling. It returns before validating or selecting on empty
# input. The input has no quote, so every prefix is accepted.
private JSON_ORACLE_INPUT = ("[1, 23, true, null, {}, -4.5e6]\n" * 8).to_slice

private def json_rows : Array(ExplicitTier::OpRow)
  call = ->(n : Int32, backend : SIMD::Backend) {
    SIMD::JSON.index_structural(Slice(UInt32).new(n), JSON_ORACLE_INPUT[0, n], backend: backend)
    nil
  }
  [
    ExplicitTier::OpRow.new("JSON.index_structural", [
      ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? }, 64),
      ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 64),
      ExplicitTier::Rung.new("ssse3", 2, -> { SIMD::CPU.ssse3? }, 64),
      ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, 64),
    ], call, selects_empty: false),
    # One mask per 64-byte block, so the row's lengths match the classifier's.
    ExplicitTier::OpRow.new("SIMD.prefix_xor", [
      ExplicitTier::Rung.new("pclmul", 2, -> { SIMD::CPU.pclmulqdq? }, 64),
      ExplicitTier::Rung.new("pmull", 1, -> { SIMD::CPU.pmull? }, 64),
    ], call, selects_empty: false),
  ]
end

# Core operations (src/simd.cr and src/simd/ops/*.cr; docs/API.md sections 3 to 5).
# Each operation selects a kernel family through `SIMD::CPU.resolve` with a
# minimum `min` of one 128-bit vector of its elements (16 bytes) unless its
# row says otherwise: Auto runs Scalar below `min`, AVX2 from `2 * min` where
# the CPU has AVX2, and otherwise SSE2 or NEON from `min` (the SSE2 family
# only up to `2 * min - 1` where AVX2 takes over). An operation with no kernel
# in a family runs Scalar there (`sse2: false`, `neon: false`), and the
# uniform shifts and rotations run Scalar under Auto below 64 elements
# (`auto_floor`). In the SSE2 family, abs_wrapping and lookup16_zero run an
# SSSE3 kernel and Int32/UInt32 min, max and mul an SSE4.1 kernel where the
# CPU has the feature, and find_any_of's nibble paths have only an SSSE3
# kernel there; SSSE3 and SSE4.1 belong to SSE41's tier (D4). count_byte_class
# runs an AVX2+POPCNT kernel for every class but ASCII digits: Auto from 4,096
# bytes, explicit AVX2 and AVX512 from 64. find_any2, find_any3 and
# find_any_of up to 16 unique needles run an SVE2 kernel (`sve2`, SVE's tier) where the CPU has SVE2: explicit SVE at
# every length, Auto inside the windows `byte_search_rungs` takes. find_byte,
# count_byte, first_non_ascii and first_mismatch run an AVX-512 kernel
# (`avx512`) where the CPU has AVX-512, BMI2 and POPCNT: explicit AVX512 at
# every length, Auto from `SIMD::AVX512_SCAN_MIN` bytes. Wrapping add and sub,
# bit_and, bit_or and bit_xor (and the packed and, or and xor), the 8- and
# 16-bit saturating add and sub and min and max, 16-bit mul and float add,
# sub, mul and div run an AVX-512 kernel too: explicit AVX512 at every length,
# Auto from `SIMD::ELEMENTWISE_AVX512_MIN` bytes only on CPUs with AVX-VNNI
# or AVX512-FP16 (`avx512_auto:`). The other core operations have no
# AVX-512 kernel and no other SVE one, so AVX512 runs AVX2's and SVE NEON's.
# Every kernel finishes its own tail and none returns a processed count, so
# no event carries `done`; `w` is the kernel's vector in elements.
# A call that delegates to another public operation reports as that one
# (equal_bytes? as first_mismatch, less_mask as greater_mask,
# greater_equal_mask as less_equal_mask, the packed-mask algebra as the
# byte-wise bit operations). not_equal_mask and less_equal_mask run one fused
# kernel (AVX2, NEON) or report `scalar` and compose two passes, which report
# their own kernels under the same ceiling.
private TRACK1_BYTES = Bytes.new(8192) { |i| (i &* 37 &+ 11).to_u8! }

# `sve2` is Auto's SVE2 window pair `{low, high}`: from `low` to `min - 1`
# and from `high` (one window from `low` where they are equal); explicit SVE
# takes the kernel at every length either way. `avx512` is the length from
# which Auto takes the AVX-512 kernel; explicit AVX512 takes it at every
# length.
private def byte_search_rungs(min : Int32, *, sse2 : Bool = true, neon : Bool = true, tier2 : {String, Proc(Bool)}? = nil, auto_floor : Int32 = 0, sve2 : {Int32, Int32}? = nil, avx512 : Int32? = nil, avx512_auto : Bool = true) : Array(ExplicitTier::Rung)
  sse_min = Math.max(min, auto_floor)
  sse_max = SIMD::CPU.features.avx2? ? 2 * min - 1 : nil
  rungs = [] of ExplicitTier::Rung
  if low = avx512
    # `avx512_auto` false: a rung Auto never takes on this CPU (explicit only).
    rungs << ExplicitTier::Rung.new("avx512", 4, -> { SIMD::CPU.avx512? && SIMD::CPU.bmi2? && SIMD::CPU.popcnt? }, 4 * min,
      auto_min: avx512_auto ? low : nil, explicit_only: !avx512_auto)
  end
  if windows = sve2
    low, high = windows
    if low == high
      rungs << ExplicitTier::Rung.new("sve2", 2, -> { SIMD::CPU.sve2? }, min, auto_min: low)
    else
      rungs << ExplicitTier::Rung.new("sve2", 2, -> { SIMD::CPU.sve2? }, min, auto_min: low, auto_max: min - 1)
      rungs << ExplicitTier::Rung.new("sve2", 2, -> { SIMD::CPU.sve2? }, min, auto_min: high)
    end
  end
  rungs << ExplicitTier::Rung.new("avx2", 3, -> { SIMD::CPU.features.avx2? }, 2 * min, auto_min: Math.max(2 * min, auto_floor))
  if tier2
    rungs << ExplicitTier::Rung.new(tier2[0], 2, tier2[1], min, auto_min: sse_min, auto_max: sse_max)
  end
  rungs << ExplicitTier::Rung.new("sse2", 1, -> { SIMD::CPU.features.sse2? }, min, auto_min: sse_min, auto_max: sse_max) if sse2
  rungs << ExplicitTier::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, min, auto_min: sse_min) if neon
  rungs
end

private def byte_search_values(type : T.class, n : Int32, seed : Int32 = 3) : Slice(T) forall T
  Slice(T).new(n) { |i| T.new((i &* seed &+ 5) % 100) }
end

private def byte_search_row(op : String, rungs : Array(ExplicitTier::Rung), selects_empty : Bool = true, &call : Int32, SIMD::Backend -> Nil) : ExplicitTier::OpRow
  ExplicitTier::OpRow.new(op, rungs, call, selects_empty: selects_empty)
end

# Byte search, counting and comparison (docs/API.md section 3).
private def byte_search_byte_rows : Array(ExplicitTier::OpRow)
  bytes = byte_search_rungs(16)
  scans = byte_search_rungs(16, avx512: SIMD::AVX512_SCAN_MIN)
  ssse3 = {"ssse3", -> { SIMD::CPU.ssse3? }}
  nibble = byte_search_rungs(16, sse2: false, tier2: ssse3)
  # Auto's SVE2 windows (docs/API.md section 3): two to four needles from 6
  # to 15 bytes and from 96 (two), 80 (three) or 56 (four); five to 16 from 4.
  any2 = byte_search_rungs(16, sve2: {6, 96})
  any3 = byte_search_rungs(16, sve2: {6, 80})
  any4 = byte_search_rungs(16, sve2: {6, 56})
  match_nibble = byte_search_rungs(16, sse2: false, tier2: ssse3, sve2: {4, 4})
  rows = [
    byte_search_row("SIMD.find_byte", scans) { |n, backend| SIMD.find_byte(TRACK1_BYTES[0, n], 0x00_u8, backend: backend); nil },
    byte_search_row("SIMD.count_byte", scans) { |n, backend| SIMD.count_byte(TRACK1_BYTES[0, n], 0x30_u8, backend: backend); nil },
    byte_search_row("SIMD.first_non_ascii", scans) { |n, backend| SIMD.first_non_ascii(Bytes.new(n, 0x41_u8), backend: backend); nil },
    byte_search_row("SIMD.find_any2", any2) { |n, backend| SIMD.find_any2(TRACK1_BYTES[0, n], 0x00_u8, 0x01_u8, backend: backend); nil },
    byte_search_row("SIMD.find_any3", any3) { |n, backend| SIMD.find_any3(TRACK1_BYTES[0, n], 0x00_u8, 0x01_u8, 0x02_u8, backend: backend); nil },
    byte_search_row("SIMD.first_mismatch", scans) { |n, backend| SIMD.first_mismatch(TRACK1_BYTES[0, n], TRACK1_BYTES[0, n], backend: backend); nil },
    byte_search_row("SIMD.first_mismatch", scans) { |n, backend| SIMD.equal_bytes?(TRACK1_BYTES[0, n], TRACK1_BYTES[0, n], backend: backend); nil },
    # find_byte_range returns nil before selecting on empty input.
    byte_search_row("SIMD.find_byte_range", bytes, selects_empty: false) { |n, backend| SIMD.find_byte_range(TRACK1_BYTES[0, n], 0x30_u8, 0x39_u8, backend: backend); nil },
    byte_search_row("SIMD.count_byte_range", bytes) { |n, backend| SIMD.count_byte_range(TRACK1_BYTES[0, n], 0x30_u8, 0x39_u8, backend: backend); nil },
    byte_search_row("SIMD.xor!", bytes) { |n, backend| SIMD.xor!(Bytes.new(n), 0x5A_u8, backend: backend); nil },
    # find_any_of returns nil before selecting on an empty haystack. Four
    # unique needles run the four-needle kernels; five to eight the exact
    # nibble kernels, nine or more the verified ones. SVE2's MATCH kernel
    # takes up to 16; with 20, explicit SVE runs NEON's verified kernel.
    byte_search_row("SIMD.find_any_of", any4, selects_empty: false) { |n, backend| SIMD.find_any_of(TRACK1_BYTES[0, n], Bytes[1, 2, 3, 4], backend: backend); nil },
    byte_search_row("SIMD.find_any_of", match_nibble, selects_empty: false) { |n, backend| SIMD.find_any_of(TRACK1_BYTES[0, n], Bytes[1, 2, 3, 4, 5, 6], backend: backend); nil },
    byte_search_row("SIMD.find_any_of", match_nibble, selects_empty: false) { |n, backend| SIMD.find_any_of(TRACK1_BYTES[0, n], Bytes.new(12) { |i| (i &* 7 &+ 1).to_u8 }, backend: backend); nil },
    byte_search_row("SIMD.find_any_of", match_nibble, selects_empty: false) { |n, backend| SIMD.find_any_of(TRACK1_BYTES[0, n], Bytes.new(16) { |i| (i &* 7 &+ 1).to_u8 }, backend: backend); nil },
    byte_search_row("SIMD.find_any_of", nibble, selects_empty: false) { |n, backend| SIMD.find_any_of(TRACK1_BYTES[0, n], Bytes.new(20) { |i| (i &* 7 &+ 1).to_u8 }, backend: backend); nil },
  ]
  SIMD::ByteClass.each do |byte_class|
    rows << byte_search_row("SIMD.find_byte_class", bytes) { |n, backend| SIMD.find_byte_class(TRACK1_BYTES[0, n], byte_class, backend: backend); nil }
    count = bytes
    unless byte_class.ascii_digit?
      count = [ExplicitTier::Rung.new("avx2_popcnt", 3, -> { SIMD::CPU.features.avx2? && SIMD::CPU.popcnt? }, 32, auto_min: 4096, explicit_min: 64)] + bytes
    end
    rows << byte_search_row("SIMD.count_byte_class", count) { |n, backend| SIMD.count_byte_class(TRACK1_BYTES[0, n], byte_class, backend: backend); nil }
  end
  rows
end

# Element-wise arithmetic, bitwise logic, predicates, extrema, clamps, float
# extensions and lookups (docs/API.md section 4).
private def byte_search_element_rows : Array(ExplicitTier::OpRow)
  rows = [] of ExplicitTier::OpRow
  sse41 = {"sse41", -> { SIMD::CPU.sse41? }}
  ssse3 = {"ssse3", -> { SIMD::CPU.ssse3? }}
  # Same-type binary operations with every family's kernel.
  {% for entry in [
                    {"add", [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float32, Float64]},
                    {"sub", [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float32, Float64]},
                    {"add_saturating", [Int8, UInt8, Int16, UInt16, Int32, UInt32]},
                    {"sub_saturating", [Int8, UInt8, Int16, UInt16, Int32, UInt32]},
                    {"bit_and", [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64]},
                    {"bit_or", [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64]},
                    {"bit_xor", [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64]},
                    {"bit_andnot", [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64]},
                    {"min", [Int8, UInt8, Int16, UInt16]},
                    {"max", [Int8, UInt8, Int16, UInt16]},
                    {"equal_mask", [Int8, UInt8, Int16, UInt16, Int32, UInt32]},
                    {"greater_mask", [Int8, UInt8, Int16, UInt16, Int32, UInt32]},
                    {"mul", [Int16, UInt16, Float32, Float64]},
                    {"div", [Float32, Float64]},
                    {"average_ceil", [UInt8, UInt16]},
                    {"average_floor", [UInt8, UInt16]},
                    {"abs_diff", [UInt8, UInt16]},
                    {"min_num", [Float32, Float64]},
                    {"max_num", [Float32, Float64]},
                  ] %}
    {% for t in entry[1] %}
      # The operations with an AVX-512 kernel (src/simd/backends/x86/avx512/numeric.cr),
      # which Auto runs from 256 bytes on a CPU with AVX-VNNI or AVX512-FP16 and never elsewhere.
      {% wide = %w(add sub bit_and bit_or bit_xor min max mul div).includes?(entry[0]) || (%w(add_saturating sub_saturating).includes?(entry[0]) && !%w(Int32 UInt32).includes?(t.stringify)) %}
      rows << byte_search_row("SIMD.{{entry[0].id}}", byte_search_rungs(16 // sizeof({{t}}){% if wide %}, avx512: 256 // sizeof({{t}}), avx512_auto: SIMD::CPU.avx_vnni? || SIMD::CPU.avx512_fp16?{% end %})) do |n, backend|
        SIMD.{{entry[0].id}}(Slice({{t}}).new(n), byte_search_values({{t}}, n, 3), byte_search_values({{t}}, n, 7), backend: backend)
        nil
      end
    {% end %}
  {% end %}
  {% for t in [Int32, UInt32] %}
    rows << byte_search_row("SIMD.min", byte_search_rungs(4, tier2: sse41)) { |n, backend| SIMD.min(Slice({{t}}).new(n), byte_search_values({{t}}, n, 3), byte_search_values({{t}}, n, 7), backend: backend); nil }
    rows << byte_search_row("SIMD.max", byte_search_rungs(4, tier2: sse41)) { |n, backend| SIMD.max(Slice({{t}}).new(n), byte_search_values({{t}}, n, 3), byte_search_values({{t}}, n, 7), backend: backend); nil }
    rows << byte_search_row("SIMD.mul", byte_search_rungs(4, neon: false, tier2: sse41)) { |n, backend| SIMD.mul(Slice({{t}}).new(n), byte_search_values({{t}}, n, 3), byte_search_values({{t}}, n, 7), backend: backend); nil }
  {% end %}
  # Delegations, and the predicates with one fused kernel.
  {% for t in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
    rows << byte_search_row("SIMD.greater_mask", byte_search_rungs(16 // sizeof({{t}}))) { |n, backend| SIMD.less_mask(Slice({{t}}).new(n), byte_search_values({{t}}, n, 3), byte_search_values({{t}}, n, 7), backend: backend); nil }
    rows << byte_search_row("SIMD.not_equal_mask", byte_search_rungs(16 // sizeof({{t}}), sse2: false)) { |n, backend| SIMD.not_equal_mask(Slice({{t}}).new(n), byte_search_values({{t}}, n, 3), byte_search_values({{t}}, n, 7), backend: backend); nil }
    rows << byte_search_row("SIMD.less_equal_mask", byte_search_rungs(16 // sizeof({{t}}), sse2: false)) { |n, backend| SIMD.less_equal_mask(Slice({{t}}).new(n), byte_search_values({{t}}, n, 3), byte_search_values({{t}}, n, 7), backend: backend); nil }
    rows << byte_search_row("SIMD.less_equal_mask", byte_search_rungs(16 // sizeof({{t}}), sse2: false)) { |n, backend| SIMD.greater_equal_mask(Slice({{t}}).new(n), byte_search_values({{t}}, n, 3), byte_search_values({{t}}, n, 7), backend: backend); nil }
    rows << byte_search_row("SIMD.clamp", byte_search_rungs(16 // sizeof({{t}}), sse2: {{t == UInt8 || t == Int16}})) do |n, backend|
      SIMD.clamp(Slice({{t}}).new(n), byte_search_values({{t}}, n, 3), Slice({{t}}).new(n) { |i| {{t}}.new(i % 3) }, Slice({{t}}).new(n) { |i| {{t}}.new(40 + i % 3) }, backend: backend)
      nil
    end
  {% end %}
  # Unary operations.
  {% for entry in [
                    {"bit_not", [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64], true},
                    {"negate_wrapping", [Int8, Int16, Int32, Int64], true},
                    {"abs_bits", [Float32, Float64], false},
                    {"negate_bits", [Float32, Float64], false},
                    {"sqrt", [Float32, Float64], false},
                  ] %}
    {% for t in entry[1] %}
      rows << byte_search_row("SIMD.{{entry[0].id}}", byte_search_rungs(16 // sizeof({{t}}), neon: {{entry[2]}})) { |n, backend| SIMD.{{entry[0].id}}(Slice({{t}}).new(n), byte_search_values({{t}}, n, 3), backend: backend); nil }
    {% end %}
  {% end %}
  rows << byte_search_row("SIMD.abs_wrapping", byte_search_rungs(8, tier2: ssse3)) { |n, backend| SIMD.abs_wrapping(Slice(Int16).new(n), Slice(Int16).new(n) { |i| (i &* 4099 &- 30000).to_i16! }, backend: backend); nil }
  {% for t in [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64] %}
    rows << byte_search_row("SIMD.select_bits", byte_search_rungs(16 // sizeof({{t}}))) do |n, backend|
      SIMD.select_bits(Slice({{t}}).new(n), byte_search_values({{t}}, n, 11), byte_search_values({{t}}, n, 3), byte_search_values({{t}}, n, 7), backend: backend)
      nil
    end
  {% end %}
  {% for t in [Float32, Float64] %}
    rows << byte_search_row("SIMD.copy_sign_bits", byte_search_rungs(16 // sizeof({{t}}), neon: false)) do |n, backend|
      SIMD.copy_sign_bits(Slice({{t}}).new(n), byte_search_values({{t}}, n, 3), byte_search_values({{t}}, n, 7).map { |v| -v }, backend: backend)
      nil
    end
  {% end %}
  {% for pair in [{Int16, Int32}, {UInt16, UInt32}] %}
    rows << byte_search_row("SIMD.mul_high", byte_search_rungs(8, neon: false)) { |n, backend| SIMD.mul_high(Slice({{pair[0]}}).new(n), byte_search_values({{pair[0]}}, n, 3), byte_search_values({{pair[0]}}, n, 7), backend: backend); nil }
    rows << byte_search_row("SIMD.mul_widened", byte_search_rungs(8, neon: false)) { |n, backend| SIMD.mul_widened(Slice({{pair[1]}}).new(n), byte_search_values({{pair[0]}}, n, 3), byte_search_values({{pair[0]}}, n, 7), backend: backend); nil }
  {% end %}
  {% for pair in [{Int8, Int16}, {UInt8, UInt16}] %}
    rows << byte_search_row("SIMD.narrow_saturating", byte_search_rungs(16, neon: false)) { |n, backend| SIMD.narrow_saturating(Slice({{pair[0]}}).new(n), byte_search_values({{pair[1]}}, n, 3), backend: backend); nil }
  {% end %}
  # Uniform shifts and rotations return before selecting on empty input.
  {% for entry in [{"shift_left", UInt32}, {"shift_right", UInt32}, {"rotate_left", UInt32}, {"rotate_right", UInt32}, {"shift_right_arithmetic", Int32}] %}
    rows << byte_search_row("SIMD.{{entry[0].id}}", byte_search_rungs(4, neon: false, auto_floor: 64), selects_empty: false) do |n, backend|
      SIMD.{{entry[0].id}}(Slice({{entry[1]}}).new(n), byte_search_values({{entry[1]}}, n, 3), 3_u32, backend: backend)
      nil
    end
  {% end %}
  {% for entry in [{"shift_left", UInt32}, {"shift_right", UInt32}, {"shift_right_arithmetic", Int32}] %}
    rows << byte_search_row("SIMD.{{entry[0].id}}", byte_search_rungs(4, sse2: false, neon: false)) do |n, backend|
      SIMD.{{entry[0].id}}(Slice({{entry[1]}}).new(n), byte_search_values({{entry[1]}}, n, 3), Slice(UInt32).new(n) { |i| (i % 40).to_u32 }, backend: backend)
      nil
    end
  {% end %}
  rows << byte_search_row("SIMD.sum_widened", byte_search_rungs(16, neon: false)) { |n, backend| SIMD.sum_widened(TRACK1_BYTES[0, n], backend: backend); nil }
  rows << byte_search_row("SIMD.sum_widened", byte_search_rungs(8, neon: false)) { |n, backend| SIMD.sum_widened(byte_search_values(Int16, n, 3), backend: backend); nil }
  # SIMD.sum: Auto runs AVX2 from two elements, SSE2 or NEON from one, and
  # AVX512 runs AVX2's.
  rows << byte_search_row("SIMD.sum", byte_search_rungs(1)) { |n, backend| SIMD.sum(byte_search_values(Float32, n, 3), backend: backend); nil }
  rows << byte_search_row("SIMD.sum", byte_search_rungs(1)) { |n, backend| SIMD.sum(byte_search_values(Float64, n, 3), backend: backend); nil }
  rows << byte_search_row("SIMD.lookup16_zero", byte_search_rungs(16, sse2: false, tier2: ssse3)) do |n, backend|
    SIMD.lookup16_zero(Bytes.new(n), TRACK1_BYTES[4096, 16], Bytes.new(n) { |i| (i % 20).to_u8 }, backend: backend)
    nil
  end
  rows << byte_search_row("SIMD.select_byte_range", byte_search_rungs(16, neon: false)) do |n, backend|
    SIMD.select_byte_range(Bytes.new(n), TRACK1_BYTES[0, n], 0x30_u8, 0x39_u8, TRACK1_BYTES[1024, n], TRACK1_BYTES[2048, n], backend: backend)
    nil
  end
  rows
end

# Packed Boolean masks (docs/API.md section 5). The mask algebra's `n` is
# its byte count, 8 * n mask bits, because it runs the byte-wise bit
# operations over the packed bytes.
private def byte_search_packed_rows : Array(ExplicitTier::OpRow)
  bytes = byte_search_rungs(16)
  lanes = ->(n : Int32) { Bytes.new(n) { |i| i % 3 == 0 ? 0xFF_u8 : 0x00_u8 } }
  rows = [
    byte_search_row("SIMD.range_mask_packed", bytes) { |n, backend| SIMD.range_mask_packed(Bytes.new((n + 7) // 8), TRACK1_BYTES[0, n], 0x30_u8, 0x39_u8, backend: backend); nil },
    byte_search_row("SIMD.pack_mask", bytes) { |n, backend| SIMD.pack_mask(Bytes.new((n + 7) // 8), lanes.call(n), backend: backend); nil },
    byte_search_row("SIMD.pack_mask_u16", byte_search_rungs(8)) do |n, backend|
      SIMD.pack_mask_u16(Bytes.new((n + 7) // 8), Slice(UInt16).new(n) { |i| i % 3 == 0 ? 0xFFFF_u16 : 0_u16 }, backend: backend)
      nil
    end,
    byte_search_row("SIMD.unpack_mask", bytes) { |n, backend| SIMD.unpack_mask(Bytes.new(n), compress_oracle_mask(n), backend: backend); nil },
    byte_search_row("SIMD.select_mask_packed", bytes) do |n, backend|
      SIMD.select_mask_packed(Bytes.new(n), compress_oracle_mask(n), TRACK1_BYTES[0, n], TRACK1_BYTES[1024, n], backend: backend)
      nil
    end,
    byte_search_row("SIMD.bit_not", bytes) { |n, backend| SIMD.mask_not_packed(Bytes.new(n), TRACK1_BYTES[0, n], 8 * n, backend: backend); nil },
  ]
  # The packed masks run the UInt8 bitwise operations, so and, or and xor
  # take their AVX-512 rung (src/simd/backends/x86/avx512/numeric.cr).
  {% for pair in [{"mask_and_packed", "bit_and"}, {"mask_or_packed", "bit_or"}, {"mask_xor_packed", "bit_xor"}, {"mask_andnot_packed", "bit_andnot"}] %}
    rows << byte_search_row("SIMD.{{pair[1].id}}", {% if pair[1] == "bit_andnot" %}bytes{% else %}byte_search_rungs(16, avx512: 256, avx512_auto: SIMD::CPU.avx_vnni? || SIMD::CPU.avx512_fp16?){% end %}) do |n, backend|
      SIMD.{{pair[0].id}}(Bytes.new(n), TRACK1_BYTES[0, n], TRACK1_BYTES[1024, n], 8 * n, backend: backend)
      nil
    end
  {% end %}
  rows
end

private def byte_search_rows : Array(ExplicitTier::OpRow)
  byte_search_byte_rows + byte_search_element_rows + byte_search_packed_rows
end

private def tier_event(op : String, n : Int32, backend : SIMD::Backend, ran : String, done : Int32? = nil) : SIMD::CPU::DispatchEvent
  SIMD::CPU::DispatchEvent.new(op, n, backend, ran, done)
end

private def noop_call : Proc(Int32, SIMD::Backend, Nil)
  ->(n : Int32, backend : SIMD::Backend) { nil }
end

private ALWAYS = -> { true }

# x86-64 rungs whose predicates always hold, so expectations depend only on
# tiers and lengths. `CPU.tier` is defined for every backend, supported or not.
private def x86_ladder_row(op = "Synthetic.op") : ExplicitTier::OpRow
  ExplicitTier::OpRow.new(op, [
    ExplicitTier::Rung.new("avx512", 4, ALWAYS, 16, auto_min: 64),
    ExplicitTier::Rung.new("avx2", 3, ALWAYS, 8, auto_min: 16),
    ExplicitTier::Rung.new("sse2", 1, ALWAYS, 4, auto_min: 4),
  ], noop_call)
end

describe "explicit-tier oracle" do
  describe "SIMD::CPU.tier" do
    it "orders the backends by tier and gives Auto its architecture's top" do
      SIMD::CPU.tier(SIMD::Backend::Scalar).should eq(0)
      SIMD::CPU.tier(SIMD::Backend::SSE2).should eq(1)
      SIMD::CPU.tier(SIMD::Backend::SSE41).should eq(2)
      SIMD::CPU.tier(SIMD::Backend::AVX2).should eq(3)
      SIMD::CPU.tier(SIMD::Backend::AVX512).should eq(4)
      SIMD::CPU.tier(SIMD::Backend::NEON).should eq(1)
      SIMD::CPU.tier(SIMD::Backend::SVE).should eq(2)
      {% if flag?(:x86_64) %}
        SIMD::CPU.tier(SIMD::Backend::Auto).should eq(4)
      {% elsif flag?(:aarch64) %}
        SIMD::CPU.tier(SIMD::Backend::Auto).should eq(2)
      {% end %}
    end
  end

  describe "SIMD::CPU.capture_dispatch" do
    it "records events in order, with done or nil, and restores the previous sink" do
      before = SIMD::CPU.trace?
      inner = [] of SIMD::CPU::DispatchEvent
      outer = SIMD::CPU.capture_dispatch do
        SIMD::CPU.trace?.should be_true
        SIMD::CPU.trace_dispatch("A.first", 5, SIMD::Backend::Auto, "scalar", 5)
        inner = SIMD::CPU.capture_dispatch do
          SIMD::CPU.trace_dispatch("B.nested", 3_i64, SIMD::Backend::Scalar, "scalar")
        end
        SIMD::CPU.trace_dispatch("A.second", 9, SIMD::Backend::SSE2, "sse2")
      end
      SIMD::CPU.trace?.should eq(before)
      outer.map(&.op).should eq(["A.first", "A.second"])
      outer[0].done.should eq(5)
      outer[1].done.should be_nil
      inner.map(&.op).should eq(["B.nested"])
      inner[0].n.should eq(3)
    end

    it "restores the previous sink when the block raises" do
      before = SIMD::CPU.trace?
      expect_raises(Exception, "boom") do
        SIMD::CPU.capture_dispatch { raise "boom" }
      end
      SIMD::CPU.trace?.should eq(before)
    end

    it "formats the SIMD_TRACE_DISPATCH line" do
      SIMD::CPU.format_event(tier_event("Math.exp_f32", 100, SIMD::Backend::AVX2, "avx2", 96))
        .should eq("simd: Math.exp_f32 n=100 backend=AVX2 ran=avx2 done=96")
      SIMD::CPU.format_event(tier_event("UTF8.valid?", 7, SIMD::Backend::Auto, "scalar"))
        .should eq("simd: UTF8.valid? n=7 backend=Auto ran=scalar done=-")
    end
  end

  describe "ExplicitTier.expected" do
    it "caps an explicit backend at its tier and ignores Auto's windows" do
      row = x86_ladder_row
      ExplicitTier.expected(row, 1, SIMD::Backend::AVX512).should eq("avx512")
      ExplicitTier.expected(row, 1, SIMD::Backend::AVX2).should eq("avx2")
      ExplicitTier.expected(row, 1, SIMD::Backend::SSE41).should eq("sse2")
      ExplicitTier.expected(row, 0, SIMD::Backend::SSE2).should eq("sse2")
      ExplicitTier.expected(row, 1000, SIMD::Backend::Scalar).should eq("scalar")
    end

    it "skips a rung whose predicate does not hold, at every backend" do
      row = ExplicitTier::OpRow.new("Synthetic.op", [
        ExplicitTier::Rung.new("avx512_vnni", 4, -> { false }, 16),
        ExplicitTier::Rung.new("avx512", 4, ALWAYS, 16),
      ], noop_call)
      ExplicitTier.expected(row, 100, SIMD::Backend::AVX512).should eq("avx512")
    end

    it "applies Auto's windows in a fall-through ladder" do
      # Tier-1 rungs, so Auto's expectations are the same on every architecture.
      row = ExplicitTier::OpRow.new("Synthetic.op", [
        ExplicitTier::Rung.new("neon_dotprod", 1, ALWAYS, 16, auto_min: 64),
        ExplicitTier::Rung.new("neon", 1, ALWAYS, 4, auto_min: 4, auto_max: 32),
      ], noop_call)
      ExplicitTier.expected(row, 3, SIMD::Backend::Auto).should eq("scalar")
      ExplicitTier.expected(row, 4, SIMD::Backend::Auto).should eq("neon")
      ExplicitTier.expected(row, 32, SIMD::Backend::Auto).should eq("neon")
      ExplicitTier.expected(row, 33, SIMD::Backend::Auto).should eq("scalar")
      ExplicitTier.expected(row, 64, SIMD::Backend::Auto).should eq("neon_dotprod")
      ExplicitTier.expected(row, 3, SIMD::Backend::NEON).should eq("neon_dotprod")
    end

    it "gives Auto the row's short result outside a select-then-guard rung's window" do
      row = ExplicitTier::OpRow.new("Synthetic.op", [
        ExplicitTier::Rung.new("neon_i8mm", 1, ALWAYS, 16, auto_min: 64),
        ExplicitTier::Rung.new("neon", 1, ALWAYS, 16),
      ], noop_call, shape: ExplicitTier::Shape::SelectThenGuard)
      ExplicitTier.expected(row, 63, SIMD::Backend::Auto).should eq("scalar")
      ExplicitTier.expected(row, 64, SIMD::Backend::Auto).should eq("neon_i8mm")
      ExplicitTier.expected(row, 63, SIMD::Backend::NEON).should eq("neon_i8mm")
    end

    it "lets Auto take a detour that explicit requests skip, and keeps an explicit floor" do
      row = ExplicitTier::OpRow.new("Synthetic.op", [
        ExplicitTier::Rung.new("sse2", 1, ALWAYS, 4, auto_max: 15, auto_only: true),
        ExplicitTier::Rung.new("avx512", 4, ALWAYS, 32, explicit_min: 32),
        ExplicitTier::Rung.new("avx2", 3, ALWAYS, 8),
      ], noop_call)
      ExplicitTier.expected(row, 8, SIMD::Backend::SSE2).should eq("scalar")
      ExplicitTier.expected(row, 8, SIMD::Backend::AVX512).should eq("avx2")
      ExplicitTier.expected(row, 32, SIMD::Backend::AVX512).should eq("avx512")
      ExplicitTier.expected(row, 8, SIMD::Backend::AVX2).should eq("avx2")
    end
  end

  describe "Rung#explicit_only" do
    it "keeps Auto off the rung and lets an explicit backend at its tier take it" do
      row = ExplicitTier::OpRow.new("Synthetic.op", [
        ExplicitTier::Rung.new("sve", 2, ALWAYS, 16, auto_min: 16, explicit_only: true),
        ExplicitTier::Rung.new("neon", 1, ALWAYS, 4, auto_min: 4),
      ], noop_call)
      ExplicitTier.expected(row, 64, SIMD::Backend::Auto).should eq("neon")
      ExplicitTier.expected(row, 3, SIMD::Backend::Auto).should eq("scalar")
      ExplicitTier.expected(row, 3, SIMD::Backend::SVE).should eq("sve")
      ExplicitTier.expected(row, 64, SIMD::Backend::NEON).should eq("neon")
    end
  end

  describe "ExplicitTier.lengths" do
    it "covers 0, 1, both sides of every edge, and a long length past every floor" do
      row = x86_ladder_row
      lengths = ExplicitTier.lengths(row)
      [0, 1, 3, 4, 5, 15, 16, 17, 63, 64, 65].each { |n| lengths.should contain(n) }
      long = ExplicitTier.long_length(row)
      lengths.max.should eq(long)
      long.should be >= 2 * 16
      long.should be > 64
    end
  end

  describe "ExplicitTier.violations" do
    it "accepts a call that ran the expected kernel and nothing above its tier" do
      row = x86_ladder_row
      long = ExplicitTier.long_length(row)
      events = [
        tier_event("Synthetic.helper", long, SIMD::Backend::AVX2, "sse2"),
        tier_event("Synthetic.op", long, SIMD::Backend::AVX2, "avx2", long - 3),
      ]
      ExplicitTier.violations(row, long, SIMD::Backend::AVX2, events).should be_empty
    end

    # Negative controls (D5): each must be reported.
    it "reports a primary event at a lower tier than expected" do
      row = x86_ladder_row
      events = [tier_event("Synthetic.op", 20, SIMD::Backend::AVX2, "sse2")]
      ExplicitTier.violations(row, 20, SIMD::Backend::AVX2, events)
        .should eq(["Synthetic.op n=20 backend=AVX2: ran sse2, expected avx2"])
    end

    it "reports a helper event above the requested tier" do
      row = x86_ladder_row
      events = [
        tier_event("Synthetic.op", 20, SIMD::Backend::AVX2, "avx2"),
        tier_event("Synthetic.helper", 20, SIMD::Backend::AVX2, "avx512"),
      ]
      ExplicitTier.violations(row, 20, SIMD::Backend::AVX2, events)
        .should eq(["Synthetic.op n=20 backend=AVX2: event Synthetic.helper ran avx512 (tier 4) above AVX2 (tier 3)"])
    end

    it "reports a missing or repeated primary event" do
      row = x86_ladder_row
      ExplicitTier.violations(row, 20, SIMD::Backend::AVX2, [] of SIMD::CPU::DispatchEvent)
        .should eq(["Synthetic.op n=20 backend=AVX2: 0 events named Synthetic.op, expected 1"])
      twice = [tier_event("Synthetic.op", 20, SIMD::Backend::AVX2, "avx2")] * 2
      ExplicitTier.violations(row, 20, SIMD::Backend::AVX2, twice)
        .should eq(["Synthetic.op n=20 backend=AVX2: 2 events named Synthetic.op, expected 1"])
    end

    it "reports a kernel suffix with no tier" do
      row = x86_ladder_row
      events = [tier_event("Synthetic.op", 20, SIMD::Backend::AVX2, "avx2"), tier_event("Synthetic.helper", 20, SIMD::Backend::AVX2, "avx3")]
      ExplicitTier.violations(row, 20, SIMD::Backend::AVX2, events)
        .should eq([%(Synthetic.op n=20 backend=AVX2: event Synthetic.helper ran "avx3", which has no tier in SUFFIX_TIERS)])
    end

    it "reports an event whose backend is not the call's" do
      row = x86_ladder_row
      events = [tier_event("Synthetic.op", 20, SIMD::Backend::AVX512, "avx2")]
      ExplicitTier.violations(row, 20, SIMD::Backend::AVX2, events)
        .should eq(["Synthetic.op n=20 backend=AVX2: event Synthetic.op reports backend=AVX512"])
    end

    it "reports any event on empty input from an operation that selects nothing there" do
      row = ExplicitTier::OpRow.new("Synthetic.op", x86_ladder_row.rungs, noop_call, selects_empty: false)
      ExplicitTier.violations(row, 0, SIMD::Backend::AVX2, [] of SIMD::CPU::DispatchEvent).should be_empty
      ExplicitTier.violations(row, 0, SIMD::Backend::AVX2, [tier_event("Synthetic.op", 0, SIMD::Backend::AVX2, "avx2")])
        .should eq(["Synthetic.op n=0 backend=AVX2: 1 events, expected none on empty input"])
      ExplicitTier.violations(x86_ladder_row, 0, SIMD::Backend::AVX2, [] of SIMD::CPU::DispatchEvent)
        .should eq(["Synthetic.op n=0 backend=AVX2: 0 events named Synthetic.op, expected 1"])
    end

    it "reports a kernel that did less than one block at the long length" do
      row = x86_ladder_row
      long = ExplicitTier.long_length(row)
      events = [tier_event("Synthetic.op", long, SIMD::Backend::AVX2, "avx2", 7)]
      ExplicitTier.violations(row, long, SIMD::Backend::AVX2, events)
        .should eq(["Synthetic.op n=#{long} backend=AVX2: avx2 reported done=7, less than one 8-element block"])
    end

    it "reports any kernel under explicit Scalar" do
      row = x86_ladder_row
      events = [
        tier_event("Synthetic.op", 20, SIMD::Backend::Scalar, "scalar"),
        tier_event("Synthetic.helper", 20, SIMD::Backend::Scalar, "sse2"),
      ]
      ExplicitTier.violations(row, 20, SIMD::Backend::Scalar, events).should eq([
        "Synthetic.op n=20 backend=Scalar: event Synthetic.helper ran sse2 (tier 1) above Scalar (tier 0)",
        "Synthetic.op n=20 backend=Scalar: Scalar ran sse2 in Synthetic.helper",
      ])
    end
  end

  describe "ExplicitTier.check" do
    # A synthetic dispatcher with no length policy, called through
    # capture_dispatch like a converted operation.
    it "passes a dispatcher that follows the rule and fails one that ignores the tier" do
      rungs = [
        ExplicitTier::Rung.new("avx2", 3, ALWAYS, 8),
        ExplicitTier::Rung.new("sse2", 1, ALWAYS, 4),
      ]
      follows = ExplicitTier::OpRow.new("Synthetic.follows", rungs, ->(n : Int32, backend : SIMD::Backend) {
        t = SIMD::CPU.tier(backend)
        ran = t >= 3 ? "avx2" : t >= 1 ? "sse2" : "scalar"
        SIMD::CPU.trace_dispatch("Synthetic.follows", n, backend, ran, ran == "scalar" ? nil : n)
      })
      ignores = ExplicitTier::OpRow.new("Synthetic.ignores", rungs, ->(n : Int32, backend : SIMD::Backend) {
        SIMD::CPU.trace_dispatch("Synthetic.ignores", n, backend, "avx2", n)
      })
      ExplicitTier.check(follows).should be_empty
      found = ExplicitTier.check(ignores)
      found.should contain("Synthetic.ignores n=0 backend=Scalar: ran avx2, expected scalar")
      found.any?(&.includes?("above Scalar (tier 0)")).should be_true
    end
  end

  describe "Math" do
    it "runs today's Auto ladder" do
      math_rows.flat_map { |row| ExplicitTier.check(row, [SIMD::Backend::Auto]) }.should be_empty
    end

    it "runs every explicit backend's best kernel at or below its tier, at every length" do
      math_rows.flat_map { |row| ExplicitTier.check(row, explicit_backends) }.should be_empty
    end
  end

  describe "Norm" do
    it "runs today's Auto ladder" do
      norm_rows.flat_map { |row| ExplicitTier.check(row, [SIMD::Backend::Auto]) }.should be_empty
    end

    it "runs every explicit backend's best kernel at or below its tier, at every length" do
      norm_rows.flat_map { |row| ExplicitTier.check(row, explicit_backends) }.should be_empty
    end
  end

  describe "FP16 and BF16" do
    it "runs today's Auto ladder" do
      half_rows.flat_map { |row| ExplicitTier.check(row, [SIMD::Backend::Auto]) }.should be_empty
    end

    it "runs every explicit backend's best kernel at or below its tier, at every length" do
      half_rows.flat_map { |row| ExplicitTier.check(row, explicit_backends) }.should be_empty
    end
  end

  describe "Distances" do
    it "runs today's Auto ladder" do
      distance_rows.flat_map { |row| ExplicitTier.check(row, [SIMD::Backend::Auto]) }.should be_empty
    end

    it "runs every explicit backend's best kernel at or below its tier, at every length" do
      distance_rows.flat_map { |row| ExplicitTier.check(row, explicit_backends) }.should be_empty
    end
  end

  describe "LinAlg" do
    it "runs today's Auto ladder" do
      linalg_rows.flat_map { |row| ExplicitTier.check(row, [SIMD::Backend::Auto]) }.should be_empty
    end

    it "runs every explicit backend's best kernel at or below its tier, at every length" do
      linalg_rows.flat_map { |row| ExplicitTier.check(row, explicit_backends) }.should be_empty
    end
  end

  describe "Compress and expand" do
    it "runs today's Auto ladder" do
      compress_rows.flat_map { |row| ExplicitTier.check(row, [SIMD::Backend::Auto]) }.should be_empty
    end

    it "runs every explicit backend's best kernel at or below its tier, at every length" do
      compress_rows.flat_map { |row| ExplicitTier.check(row, explicit_backends) }.should be_empty
    end
  end

  describe "Complex" do
    it "runs today's Auto ladder" do
      complex_rows.flat_map { |row| ExplicitTier.check(row, [SIMD::Backend::Auto]) }.should be_empty
    end

    it "runs every explicit backend's best kernel at or below its tier, at every length" do
      complex_rows.flat_map { |row| ExplicitTier.check(row, explicit_backends) }.should be_empty
    end
  end

  describe "Quant" do
    it "runs today's Auto ladder" do
      quant_rows.flat_map { |row| ExplicitTier.check(row, [SIMD::Backend::Auto]) }.should be_empty
    end

    it "runs every explicit backend's best kernel at or below its tier, at every length" do
      quant_rows.flat_map { |row| ExplicitTier.check(row, explicit_backends) }.should be_empty
    end
  end

  describe "CLMUL, CRC-32C and GFNI" do
    it "runs today's Auto ladder" do
      clmul_rows.flat_map { |row| ExplicitTier.check(row, [SIMD::Backend::Auto]) }.should be_empty
    end

    it "runs every explicit backend's best kernel at or below its tier, at every length" do
      clmul_rows.flat_map { |row| ExplicitTier.check(row, explicit_backends) }.should be_empty
    end
  end

  describe "Base64" do
    it "runs today's Auto ladder" do
      base64_rows.flat_map { |row| ExplicitTier.check(row, [SIMD::Backend::Auto]) }.should be_empty
    end

    it "runs every explicit backend's best kernel at or below its tier, at every length" do
      base64_rows.flat_map { |row| ExplicitTier.check(row, explicit_backends) }.should be_empty
    end
  end

  describe "JSON" do
    it "runs today's Auto ladder" do
      json_rows.flat_map { |row| ExplicitTier.check(row, [SIMD::Backend::Auto]) }.should be_empty
    end

    it "runs every explicit backend's best kernel at or below its tier, at every length" do
      json_rows.flat_map { |row| ExplicitTier.check(row, explicit_backends) }.should be_empty
    end
  end

  describe "core operations" do
    it "runs today's Auto ladder" do
      byte_search_rows.flat_map { |row| ExplicitTier.check(row, [SIMD::Backend::Auto]) }.should be_empty
    end

    it "runs every explicit backend's best kernel at or below its tier, at every length" do
      byte_search_rows.flat_map { |row| ExplicitTier.check(row, explicit_backends) }.should be_empty
    end
  end

  describe "UTF8.valid?" do
    it "runs today's Auto ladder" do
      ExplicitTier.check(utf8_row, [SIMD::Backend::Auto]).should be_empty
    end

    it "runs every explicit backend's best kernel at or below its tier, at every length" do
      ExplicitTier.check(utf8_row, explicit_backends).should be_empty
    end
  end

  # A generated kernel runs only where its own CPU requirement holds; when
  # explicit AVX512 skipped that check, an AVX-512 host under
  # SIMD_DISABLE_FEATURES=vnni or =popcnt failed the dot and count rows at
  # explicit AVX512. Explicit AVX2 takes AVX-VNNI, and NEON and SVE take
  # DotProd and I8MM.
  describe "compile_family" do
    it "runs today's Auto ladder" do
      compile_family_rows.flat_map { |row| ExplicitTier.check(row, [SIMD::Backend::Auto]) }.should be_empty
    end

    it "runs every explicit backend's best kernel at or below its tier, at every length" do
      compile_family_rows.flat_map { |row| ExplicitTier.check(row, explicit_backends) }.should be_empty
    end
  end
end
