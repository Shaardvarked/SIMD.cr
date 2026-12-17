"""Read the Gate B numeric companion output, preserving the raw parity contract."""
from hashlib import sha256
from io import BytesIO
import json
import struct

import direct_process
import pair_numeric_fixture
from inventory import digest, require
import prerequisites as p


CLEAN = 0x1f80
TABLE = struct.Struct("<IIIBB")
DIRECT = struct.Struct("<IHBIII")
RECORD = struct.Struct("<IH7B68sIII")
BOUNDARY = struct.Struct("<HB")
BOTH = struct.Struct("<6I")
VALUE = struct.Struct("<II")
ROUTES = ("avx512", "avx2_f16c", "scalar", "avx2_f16c_fma")
PATHS = ("vex", "evex", "integer")
# Independent reference commissioned in Gate B, numeric.py and numeric_stream.py.
STATUS = "58a6be82b9b7cf4bc28f016d6a932e0fe573e4489537e2f13199ffc5bfc59c37"
MAX_STREAM = 56 * 1024 * 1024


def oracle(gate_b, sources):
    if gate_b.is_file():
        fixture = pair_numeric_fixture.read(gate_b)
        require(fixture["sources"] == sources, "Gate B projected sources")
        thresholds = fixture["thresholds"]
        data = b"".join(TABLE.pack(*row) for row in fixture["oracle"])
    else:
        data = (gate_b/"numeric/fp16-status.bin").read_bytes()
        fixtures = (gate_b/p.THRESHOLDS).read_bytes()
        require(digest(fixtures) == sources[p.THRESHOLDS], "Gate B threshold oracle")
        thresholds = json.loads(fixtures)["thresholds"]
    require(len(data) == TABLE.size*p.WORDS and digest(data) == STATUS, "Gate B status oracle")
    return list(TABLE.iter_unpack(data)), thresholds


def _header(stream, row, cpu, seal, image, pid, created):
    from live_image import features
    require(type(pid) is int and 0 < pid < 2**32 and type(created) is int and 0 < created < 2**64,
            "pair process identity")
    raw = cpu["cpuid"]
    vendor = struct.unpack("<3I", cpu["vendor"].encode("ascii"))
    header = direct_process.HEADER.pack(b"W4PAIR01", pid, 0, created, *vendor, cpu["signature"],
                                       *raw[:7], 0, raw[7], seal.encode("ascii"), image.encode("ascii"))
    require(stream.read(len(header)) == header, "pair launch, host or image")
    hardware, effective = features(cpu, row["mask"])
    expected = "\t".join((",".join(map(str, raw)), str(hardware), str(effective), row["mask"] or "-",
                          str(row["trace"]).lower(), str(pid), row["side"]))
    require(stream.readline(1024) == (expected+"\n").encode("ascii"), "pair feature word, trace or side")


def _direct(stream, table, path):
    require(path in ("vex", "evex") and len(table) == p.WORDS, "direct conversion assignment")
    tag = PATHS.index(path)
    parity = sha256()
    for h, (bits, _, _, invalid, _) in enumerate(table):
        data = stream.read(DIRECT.size)
        if data != DIRECT.pack(h, h, tag, bits, CLEAN, CLEAN | invalid):
            raise ValueError(f"direct widening input, result or MXCSR at {h}")
        parity.update(VALUE.pack(bits, CLEAN | invalid))
    return parity.hexdigest()


def _reductions(stream, table, backend, route, conversion):
    """Compare both operands and all status bits before admitting a result to parity."""
    wide = route == "avx512"
    require((wide and conversion in ("vex","evex")) or
            (backend == "Auto" and (route, conversion) in (("avx2_f16c","vex"), ("scalar","integer"))),
            "ineligible reduction path")
    words = range(p.WORDS) if wide else p.FALLBACK
    tier, path, ran = ("Auto", "AVX512").index(backend), PATHS.index(conversion), ROUTES.index(route)
    one, zeros = b"\x00\x3c", bytes(32)
    parity = sha256()
    ordinal = 0
    for h in words:
        tail = h.to_bytes(2, "little")
        row = table[h]
        for side in (0, 1):
            inputs = zeros + (one if side else tail) + zeros + (tail if side else one)
            for op in (0, 1):
                data = stream.read(RECORD.size)
                if len(data) != RECORD.size:
                    raise ValueError(f"truncated {backend} reduction at {(h,side,op)}")
                index, word, bid, kind, pos, n, j, converter, actual, operands, bits, entry, after = RECORD.unpack(data)
                if ((index, word, bid, kind, pos, n, j, converter, actual) !=
                        (ordinal, h, tier, op, side, 17, 16, path, ran) or operands != inputs):
                    raise ValueError(f"ordered {backend} identity or operands at {ordinal}")
                # The integer scalar path quiets a signaling NaN before the arithmetic.
                flags = row[3+op] & (~1 if conversion == "integer" else -1)
                if entry != CLEAN or after != CLEAN | flags:
                    raise ValueError(f"{backend} MXCSR at {ordinal}")
                expected = row[1+op]
                if expected & 0x7fffffff > 0x7f800000:
                    if bits & 0x7fc00000 != 0x7fc00000:
                        raise ValueError(f"{backend} quiet NaN at {ordinal}")
                elif bits != expected:
                    raise ValueError(f"{backend} result at {ordinal}")
                parity.update(VALUE.pack(bits, after))
                ordinal += 1
    return parity.hexdigest()


def _thresholds(stream, thresholds, backend, mask):
    parity = sha256()
    for index, (n, _, seal, dot, l2) in enumerate(thresholds):
        header = stream.read(BOUNDARY.size)
        route = p._route(backend, mask, n)
        require(header == BOUNDARY.pack(n, ROUTES.index(route)), f"threshold route at {index}")
        values = stream.read(4*n)
        require(digest(values) == seal, f"threshold inputs at {index}")
        results = stream.read(BOTH.size)
        require(results == BOTH.pack(dot, CLEAN, CLEAN, l2, CLEAN, CLEAN), f"threshold results at {index}")
        parity.update(header + values + results)
    return parity.hexdigest()


def grade(payload, row, cpu, seal, image, pid, created, reference):
    """row comes from the recomputed schedule. No child-supplied counts control the reader."""
    table, thresholds = reference
    require(len(payload) <= MAX_STREAM and len(thresholds) == 763, "numeric stream extent")
    stream = BytesIO(payload)
    _header(stream, row, cpu, seal, image, pid, created)
    results = {}
    if row["sweep"]:
        results["direct"] = _direct(stream, table, row["conversion"])
    else:
        for op in p.OPS:
            marker = f"REJECT {op} {str(row['trace']).lower()}\n".encode("ascii")
            require(stream.read(len(marker)) == marker, "explicit AVX512 rejection "+op)
    for backend in ("Auto", "AVX512"):
        if row[backend] == "reject":
            continue
        results[backend] = _reductions(stream, table, backend, row[backend], row["conversion"])
        results["threshold/"+backend] = _thresholds(stream, thresholds, backend, row["mask"])
    require(not stream.read(1), "extra numerical records")
    return results


def compare(parity, mode, row, results):
    """Preserve sign and NaN payload equality on common routes, separately per experiment."""
    for name, value in results.items():
        threshold = name.startswith("threshold/")
        key = (row["experiment"], mode, row["Auto"], row["mask"] if threshold else None,
               "reduction" if name in ("Auto", "AVX512") else name)
        require(parity.setdefault(key, value) == value, "different raw numerical results "+str(key))
