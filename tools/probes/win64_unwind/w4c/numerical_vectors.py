"""Expand the Gate B value fixtures in their original element order, retaining raw IEEE bits."""
from struct import pack, unpack

from inventory import digest, require


def _half(words):
    return pack(f"<{len(words)}H", *words)


def _columns(raw, first):
    size = len(raw)//6
    x = bytearray(size*first)
    y = bytearray(len(raw)-len(x))
    for j in range(first):
        x[j::first] = raw[j::6]
    for j in range(6-first):
        y[j::6-first] = raw[first+j::6]
    return x, y


def _conversion(row, spec, raw):
    first = 2 if row["fixture"].endswith("-widen") else 4
    second = 6-first
    if row["kind"] == "edge":
        for n, x, y in spec["ordered_last_lane"]:
            yield (n, bytes(first*(n-1))+x.to_bytes(first,"little"),
                   bytes(second*(n-1))+y.to_bytes(second,"little"))
        return
    size, width = spec["count"], row["width"]
    start = 0 if width == size else width-1
    require(len(raw) == 6*size and 0 < width <= size and start == row["rotation"],
            "conversion rotation")
    rotated = raw[6*start:] + raw[:6*start]
    require(digest(rotated) == row["ordered_sha256"], "conversion pass")
    # Deinterleave once for the whole pass. The lengths include a final short call.
    x, y = _columns(rotated,first)
    for j in range(0,size,width):
        n = min(width,size-j)
        yield n, x[first*j:first*(j+n)], y[second*j:second*(j+n)]


def _threshold(row, method):
    n, lane, seal, dot, l2 = row
    if lane == "endpoint":
        a, b = [0]*n, [0]*n
        if n > 1:
            a[0], b[0] = 0x4000, 0x4200
        a[-1], b[-1] = 0x3800, 0xbc00
    else:
        a, b = [0x3c00]*n, [0x4000]*n
        if lane != "base":
            require(type(lane) is int and n-n%16 <= lane < n, "threshold residue")
            a[lane], b[lane] = 0x4400, 0x3c00
    data = _half(a+b)
    require(digest(data) == seal, "threshold inputs")
    return n, data, pack("<I", dot if method == "dot_f32" else l2)


def _generate(source, row):
    key, kind = row["fixture"], row["kind"]
    fixtures = source["fixtures"]
    if kind in ("conversion","edge"):
        yield from _conversion(row, source["conversions"][key], source["binaries"][key])
    elif kind == "reduction":
        spec = fixtures["reductions"][key]
        yield len(spec["a"]), _half(spec["a"] + spec["b"]), pack("<I", spec["routes"][row["route"]])
    elif kind == "threshold":
        for specimen in fixtures["thresholds"]:
            yield _threshold(specimen, key)
    elif kind == "arithmetic":
        cases = fixtures["arithmetic"][key]
        for lanes in row["lanes"]:
            *inputs, result = zip(*(cases[j] for j in lanes), strict=True)
            yield len(lanes), b"".join(map(_half,inputs)), _half(result)
    elif kind == "division":
        for indices in row["blocks"]:
            blocks = [fixtures[key]["blocks"][i] for i in indices]
            a,b,y = [_half([word for block in blocks for word in block[field]])
                     for field in ("a","b","expected")]
            yield 32*len(blocks), a+b, y
    else:
        require(kind == "vdp" and row["held"] is True, "unassigned numerical fixture")
        for a,b in fixtures[key]["inputs"]:
            yield len(a), _half(a+b), None


def _division(n, inputs):
    """Independently predict the full-block 0x9D/0x9F tests, never the scalar tail."""
    words = unpack(f"<{2*n}H", inputs)
    for i in range(0,n-31,32):
        slow = (any(x == 0x8000 or x & 0x7fff >= 0x7c00 for x in words[i:i+32]) or
                any(y & 0x7fff == 0 or y & 0x7fff >= 0x7c00 for y in words[n+i:n+i+32]))
        yield "slow" if slow else "fast"


def vectors(source, row):
    """Expected (element count, argument bytes, output bytes or held control)."""
    method = row["op"].split(".")[1]
    stride = 2 if method == "to_f32" else 6 if method == "fma" else 4
    reduce = method in ("dot_f32","l2_squared_f32")
    out = 4 if method == "to_f32" else 2
    count = 0
    for n, data, result in _generate(source,row):
        require(0 < n <= 200_000 and len(data) == n*stride and
                (result is None or len(result) == (4 if reduce else n*out)), "numerical vector size")
        if "events" in row:
            require(list(_division(n,data)) == row["events"][count], "division block predictions")
        count += 1
        yield n, data, result
    require(count == row["count"], "numerical vector count")
