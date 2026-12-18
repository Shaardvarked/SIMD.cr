"""Sticky exception model for the frozen full-block and single-tail fixtures.

The AVX-512 FP16 arithmetic instructions and approximate division use
different intermediate operations and stay held for independent calibration.
"""
from fractions import Fraction
from functools import lru_cache
from struct import unpack

IE, DE, ZE, OE, UE, PE = 1, 2, 4, 8, 16, 32


def _finite(x, fraction, bias):
    exponent, mantissa = divmod(x & 32767, 1 << fraction)
    if exponent:
        mantissa |= 1 << fraction
    power = max(1,exponent) - bias - fraction
    return Fraction((-mantissa if x & 32768 else mantissa) << max(0,power), 1 << max(0,-power))


def _rounding(x, fraction, bias):
    if not x:
        return 0
    n,d = abs(x.numerator), x.denominator
    power = n.bit_length() - d.bit_length()
    if n << max(0,-power) < d << max(0,power):
        power -= 1
    if power > bias:
        return OE | PE
    scale = fraction - max(power,1-bias)
    q,r = divmod(n << max(0,scale), d << max(0,-scale))
    if not r:
        return 0
    q += 2*r > d << max(0,-scale) or (2*r == d << max(0,-scale) and q & 1)
    if power == bias and q == 2 << fraction:
        return OE | PE
    return PE | (UE if q < 1 << fraction else 0)


@lru_cache(maxsize=2048)
def _lane(fp16, scalar, op, words):
    fraction,bias,inf = (10,15,0x7c00) if fp16 else (7,127,0x7f80)
    sizes = [v & 0x7fff for v in words]
    if max(sizes) > inf:
        # Integer half widening quiets sNaN. Bfloat widening preserves all bits.
        signal = any(inf < x < inf + (1 << (fraction-1)) for x in sizes)
        return IE if signal and not (fp16 and scalar) else 0
    flags = DE if not fp16 and any(0 < x < 128 for x in sizes) else 0
    x,y = sizes[:2]
    opposite = bool((words[0] ^ words[1]) & 0x8000)
    if op == "div":
        if x == y and x in (0,inf):
            return IE
        if not y:
            return ZE if x != inf else 0
    if max(sizes) == inf:
        if op in ("add","sub") and x == y and opposite == (op == "add"):
            return IE
        if op in ("mul","fma") and max(x,y) == inf:
            if min(x,y) == 0 or (op == "fma" and sizes[2] == inf and
                                opposite != bool(words[2] & 0x8000)):
                return IE
        return flags
    a,b,*c = [_finite(v,fraction,bias) for v in words]
    if op == "add":
        exact = a+b
    elif op == "sub":
        exact = a-b
    elif op == "div":
        exact = a/b
    else:
        exact = a*b + (c[0] if c else 0)
    if fp16 and not scalar:
        # All non-FMA inputs in the fixture are exact binary32 operands.
        # The FMA lanes use the double round-to-odd bridge before VCVTPS2PH.
        return _rounding(exact,10,15)
    if fp16 and op == "fma":
        return _rounding(exact,52,1023)  # integer narrowing from Float64
    return flags | _rounding(exact,23,127)


def arithmetic(row, route, data):
    family,op = row["op"].split(".")
    if route == "avx512fp16" or row["fixture"] != family.lower()+"-"+op:
        return None
    step = 3 if op == "fma" else 2
    n = len(data)//(2*step)
    width = 1 if route == "scalar" else 4 if route in ("sse2","f16c_128") else (
        16 if route == "avx512bf16" else 8)
    if n%width not in (0,1):
        return None
    words = unpack(f"<{step*n}H",data)
    flags = 0
    for i in range(n):
        flags |= _lane(family=="FP16",route=="scalar" or i>=n-n%width,op,words[i::n])
    return flags


@lru_cache(maxsize=256)
def finite_fold(op, route, data):
    """First inexact operation sets PE irrevocably in the bounded dyadic fixtures.

    Inputs on a 2**-24 grid with magnitude at most 65536 and n <= 1119
    cannot reach underflow or overflow in this fold. Do not infer flags
    for ordered VDP pairs, arbitrary exponents or uncommissioned lengths.
    """
    fp = op.startswith("FP16.")
    l2 = op.endswith("l2_squared_f32")
    n = len(data)//4
    if route == "avx512bf16" or n > 1119:
        return None
    words = unpack(f"<{2*n}H", data)
    if any((w & 32767) >= (0x7c00 if fp else 0x7f80) for w in words):
        return None
    numbers = [_finite(w,10,15) if fp else _finite(w,7,127) for w in words]
    if any(abs(x) > 65536 or x.denominator > 1<<24 for x in numbers):
        return None
    width, threshold = {
        "scalar": (1,None), "sse2": (4,256 if l2 else None), "avx2": (8,None),
        "avx2_fma": (8,128 if l2 else 512), "avx2_f16c": (8,512),
        "avx2_f16c_fma": (8,64), "avx512": (16,512),
    }[route]
    fused = route.endswith("_fma") or route == "avx512"
    lost = False

    def fp32(x):
        nonlocal lost
        lost |= bool(_rounding(x,23,127))
        return x

    def term(i, acc, fma):
        a,b = numbers[i],numbers[n+i]
        if l2:
            a = b = fp32(a-b)
        return fp32(acc + (a*b if fma else fp32(a*b)))

    four = (n//(4*width))*(4*width) if threshold and n>=threshold else 0
    lanes = [0]*(4*width)
    for i in range(four):
        j = i%(4*width)
        lanes[j] = term(i,lanes[j],fused)
    def fold(lanes, count):
        while len(lanes)>count:
            half = len(lanes)//2
            lanes = [fp32(lanes[j]+lanes[j+half]) for j in range(half)]
        return lanes

    lanes = fold(lanes,width) if four else [0]*width
    for i in range(four,n-n%width):
        lanes[i%width] = term(i,lanes[i%width],fused)
    acc = fold(lanes,1)[0]
    for i in range(n-n%width,n):
        acc = term(i,acc,False)
    return PE if lost else 0
