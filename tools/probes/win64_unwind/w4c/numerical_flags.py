"""MXCSR predictions from the input words and the selected machine operations.

No observed status, result or cross-host consensus contributes to an expectation.
Integer conversion tails do not execute hardware conversion instructions.
"""
from struct import iter_unpack

from inventory import require
from numerical_arithmetic import arithmetic, finite_fold
from public_observer import bits

INVALID, DENORMAL, OVERFLOW, UNDERFLOW, PRECISION = 1, 2, 8, 16, 32
F16C_AVX2 = bits("F16C AVX2")


def narrow(x):
    """VCVTPS2PH, RNE, DAZ/FTZ off. Test representability at the *half* spacing."""
    x &= 0x7fffffff
    if x >= 0x7f800000:
        return INVALID if 0x7f800000 < x < 0x7fc00000 else 0
    if x >= 0x477ff000:  # 65520, the halfway point above the largest finite half
        return OVERFLOW | PRECISION
    if x >= 0x38800000:
        return PRECISION if x & 0x1fff else 0
    if not x:
        return 0
    # Subnormal half spacing is 2**-24. A float with biased exponent E
    # is an integer significand times 2**(E-150).
    shift = 126 - (x >> 23)
    if shift < 24 and not x & ((1 << shift) - 1):
        return 0
    return PRECISION | UNDERFLOW | (DENORMAL if x < 0x800000 else 0)


def conversion(op, route, active, inputs):
    if route == "scalar" or op == "BF16.to_f32":
        return 0
    width = 2 if op == "FP16.to_f32" else 4
    n = len(inputs) // width
    start = 0
    if op == "BF16.from_f32":
        # VCVTNEPS2BF16 does not raise exceptions. The AVX2 delegated
        # eight and SSE2/AVX2 full blocks use CMPUNORDPS on the source.
        if route == "avx512bf16":
            start = n // 16 * 16
        block = 4 if route == "sse2" else 8
    else:
        block = {"f16c_128": 4, "avx2_f16c": 8, "avx512": 16}[route]
        if block == 16 and active & F16C_AVX2 == F16C_AVX2:
            block = 8
    whole = inputs[width*start:width*(n // block * block)]
    if op == "FP16.to_f32":
        return int(any(0x7c00 < (x & 0x7fff) < 0x7e00 for x, in iter_unpack("<H", whole)))
    flags = 0
    if op == "FP16.from_f32":
        for x, in iter_unpack("<I", whole):
            flags |= narrow(x)
    else:
        require(op == "BF16.from_f32", "unknown conversion")
        for x, in iter_unpack("<I", whole):
            x &= 0x7fffffff
            if 0x7f800000 < x < 0x7fc00000:
                flags |= INVALID
            if 0 < x < 0x800000:
                flags |= DENORMAL
    return flags


def expected(row, route, active, query):
    """Return None where a separate instruction-level status oracle is still owed."""
    if row["kind"] in ("conversion","edge"):
        return conversion(row["op"],route,active,query[10:])
    if row["kind"] == "threshold":  # short sums of exact, small dyadic rationals
        return 0
    if row["kind"] == "arithmetic":
        return arithmetic(row,route,query[10:])
    if row["kind"] == "vdp":
        # Both commissioned 64-term probes have one active accumulator
        # lane. The rounded dot instruction does not set flags, and the
        # horizontal additions of normal values and zero are exact.
        require(row["fixture"] == "vdp_calibration" and route == "avx512bf16",
                "unknown VDP control")
        return 0
    if row["kind"] == "reduction":
        if row["fixture"] in ("subnormal-0","subnormal-32"):
            # 2**-126 * 0.5 is exact. A subsequent float32 add consumes
            # the subnormal product, including the uncontracted scalar
            # tail. Only the full VDP block flushes the product to zero.
            require(row["op"] == "BF16.dot_f32", "subnormal fixture")
            return 0 if route == "avx512bf16" and row["fixture"] == "subnormal-0" else DENORMAL
        if row["fixture"] in ("bf16-tail-3","bf16-tail-7") and route == "avx512bf16":
            # 512 ones + three 3/256 terms, or 1024 hundreds + seven
            # ones. Every intermediate is exactly representable in FP32.
            return 0
        if row["fixture"] == "daz-times-inf":
            return 0 if route == "avx512bf16" else INVALID
        if row["fixture"].endswith("opposed-inf"):
            return INVALID
        if row["fixture"].endswith("-signaling-nan"):
            integer_quiet = row["op"].startswith("FP16.") and route == "scalar"
            return 0 if integer_quiet or route == "avx512bf16" else INVALID
        if row["fixture"].endswith(("-quiet-nan","-positive-inf","-negative-inf")):
            return 0
        return finite_fold(row["op"],route,query[10:])
    return None
