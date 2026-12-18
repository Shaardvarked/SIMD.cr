"""Gate B exact direct fixtures, bound to the sealed startup image for each mode."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import digest, require
from live_image import FLAGS
from direct import COUNT, GP as GPR, SNAP, VEC as VECTOR, check_mxcsr_mask
from prerequisites import OBLIGATIONS, _seal

CSRS = (0x1f80,0x5f80)
BINARY = {"add","sub","mul","div"}


# The commissioned raw ABI layout. Its ordered hashes must match Gate B even on held hosts.
def widths(op):
    method = op[5:]
    if method == "to_f32":
        return (4, 2)
    if method == "from_f32":
        return (2, 4)
    if method in ("dot_f32", "l2_squared_f32"):
        return (2, 2)
    return (2,)*(4 if method == "fma" else 3)


def reduction(op):
    return op[5:] in ("dot_f32", "l2_squared_f32")


def destination(op, rem, word):
    """Independent delegation, before the compiler chooses a call or inlining."""
    kind, method = op.split("_", 1)
    if kind == "fp16":
        if method in BINARY or method in ("to_f32", "from_f32"):
            if rem >= 8 and word & 0x800008 == 0x800008:
                return op+"_avx2_f16c"
            if method in BINARY and rem >= 4 and word & 0x800001 == 0x800001:
                return op+"_f16c_128"
    elif method in BINARY or method in ("fma", "from_f32"):
        if rem >= 8:
            if method == "fma" and word & 0x208 == 0x208:
                return op+"_avx2_fma"
            return op+"_avx2"
        if rem >= 4 and method != "from_f32":
            return op+"_sse2"


def seed(index):
    require(index in (0,1), "unknown seed")
    return bytes((17+41*i+91*index) & 255 for i in range(224))


def state(raw, expected, csr, host_mask):
    """FX layout follows FXSAVE64. Only validated canonical records reach this point."""
    require(len(raw) == SNAP, "short sample")
    fcw, fsw, ftw = struct.unpack_from("<HHB",raw)
    mxcsr, mask = struct.unpack_from("<II",raw,24)
    require(fcw == 0x37f, "x87 control word")
    require(not fsw & 0x40, "x87 stack fault")
    require(not fsw & 0x3800, "x87 TOP")
    # W4 direct fixtures start with FNINIT and use no x87 arithmetic.
    require(fsw == 0, "unexpected x87 status")
    require(not ftw, "x87 tags")
    require(mask == host_mask, "MXCSR capability")
    require(mxcsr & ~63 == csr, "MXCSR control")
    require(raw[576:584] == bytes(8), "RSP change")
    require(raw[584:] == (1).to_bytes(8,"little"), "DF changed")
    for j, name in enumerate(GPR):
        require(raw[512+8*j:520+8*j] == expected[8*j:8*j+8], "changed "+name)
    for j, name in enumerate(VECTOR):
        require(raw[256+16*j:272+16*j] == expected[64+16*j:80+16*j], "changed "+name)
    return mxcsr


def canonical_samples(blob, index, csr, host_mask, *, results=None, status=None):
    count = COUNT if status is None else 1
    require(len(blob)==count*SNAP*2, "incorrect consecutive count")
    require(results is None or len(results)==count, "missing reduction result")
    require(status is None or (csr==0x1f80 and 0<=status<64), "numerical control")
    require(csr in CSRS, "unsupported control seed")
    check_mxcsr_mask(host_mask,csr)
    expected = seed(index)
    start = csr
    for k in range(count):
        pos = k*2*SNAP
        before, after = blob[pos:pos+SNAP],blob[pos+SNAP:pos+2*SNAP]
        require(state(before,expected,csr,host_mask)==start, "dirty or discontinuous MXCSR entry")
        start = state(after,expected,csr,host_mask)
        if status is not None:
            require(start==0x1f80 | status, "wrong numerical status")
        if results is not None:
            require(struct.unpack_from("<I",after,160)[0]==results[k], "wrong reduction bits")


def normalize_rsp(raw, count):
    """Validate raw corresponding stack addresses before removing them from storage."""
    require(count in (1, COUNT) and len(raw) == 2*count*SNAP, "incorrect consecutive count")
    result = bytearray(raw)
    start, = struct.unpack_from("<Q", raw, 576)
    require(start and start % 16 == 0, "RSP alignment")
    for pos in range(576,len(raw),SNAP):
        require(struct.unpack_from("<Q",raw,pos)[0] == start, "RSP change")
        result[pos:pos+8] = bytes(8)
    return bytes(result)


def _ordinary(fmt, method, n, alias):
    """Small dyadic values stay exact under either MXCSR rounding direction.

    Aliased arguments must share one physical input. Keep the result distinct
    from that input, even when every source is the destination.
    """
    def vector(pair):
        def word(x):
            if fmt == "fp16":
                return int.from_bytes(struct.pack("<e", x), "little")
            bits = int.from_bytes(struct.pack("<f", x), "little")
            require(not bits & 0xffff, "inexact ABI input")
            return bits >> 16
        return ([word(pair[0]), word(pair[1])] * ((n+1)//2))[:n]

    operands = [(4, 8), (1, 2)]
    if method == "div":
        operands = [(2, 8), (4, 2)]
    elif method == "mul":
        operands = [(2, 4), (4, 8)]
    elif method == "fma":
        operands = [(2, 4), (4, 8), (1, 2)]
    shared = next((x for i,x in enumerate(operands) if alias & (1 << i)), None)
    pairs = [shared if alias & (1 << i) else x for i,x in enumerate(operands)]
    def result(a, b, c=0):
        return {"add":a+b, "sub":a-b, "mul":a*b, "div":a/b, "fma":a*b+c}[method]
    expected = vector([result(*vs) for vs in zip(*pairs, strict=True)])
    if shared:
        require(all(a != b for a,b in zip(expected,vector(shared),strict=True)), "silent aliased output")
    return [vector(x) for x in pairs], expected


def lanes(case):
    """Raw exact fixtures, with the same oracle under both control seeds."""
    op,n,kind,alias = (case[k] for k in ("op","length","fixture","alias"))
    require(type(n) is int and 0 < n <= 1119, "direct length")
    fmt,method = op.split("_",1)
    one,two = (0x3c00,0x4000) if fmt=="fp16" else (0x3f80,0x4000)
    inputs = [[one]*n for _ in range(len(widths(op))-int(not reduction(op)))]
    result = None
    events = []
    if kind in ("fast","slow","mixed"):
        require(op=="fp16_div" and n==(64 if kind=="mixed" else 32) and alias==0, "division shape")
        if kind!="fast":
            inputs[0][n-32] = 0x8000
        out = list(inputs[0])
        events = [kind] if kind!="mixed" else ["fast","slow"]
    elif kind=="alias-two":
        require(method=="div" and alias==2 and fmt=="fp16", "alias division")
        inputs[0]=[two]*n
        out=[two]*n
    else:
        require(kind=="unit","fixture")
        if method=="to_f32":
            out=[0x3f800000]*n
        elif method=="from_f32":
            inputs[0]=[0x3f800000]*n
            out=[one]*n
        elif reduction(op):
            if method=="l2_squared_f32":
                inputs[0]=[two]*n
            result=struct.unpack("<I",struct.pack("<f",n))[0]
            out=None
        else:
            inputs,out=_ordinary(fmt,method,n,alias)
    if kind=="unit" and case.get("name")=="fp16_div_avx512fp16":
        events=["fast"]*(n//32)
    return inputs,out,result,events


def aliases(op):
    if reduction(op) or op.endswith(("to_f32","from_f32")):
        return (0,)
    return tuple(range(8 if op.endswith("_fma") else 4))


def packed(words, width):
    return b"".join(v.to_bytes(width,"little") for v in words).hex()


def layout(case):
    op = case["op"]
    ins,out,result,events = lanes(case)
    require(case["alias"] in aliases(op), "invalid direct alias")
    arg = ins if out is None else [[0xaaaa]*case["length"], *ins]
    ids = list(range(len(arg)))
    for k,words in enumerate(ins):
        if case["alias"] & (1<<k):
            ids[k+1] = 0
            require(arg[0][0]==0xaaaa or arg[0]==words, "alias data disagreement")
            arg[0] = words
    # One red guard at each end of every allocation, identical before/after.
    cells = {}
    for k,(words,width) in enumerate(zip(arg,widths(op),strict=True)):
        if ids[k]!=k:
            continue
        prefix,suffix = "a5"*16, "5a"*16
        before = prefix+packed(words,width)+suffix
        after = prefix+packed(out,width)+suffix if not k and out is not None else before
        cells[str(k)] = dict(before=before,after=after)
    return dict(alias_ids=ids,cells=cells,result=result,events=events)

HEADER = struct.Struct("<10I4B")
ROW = struct.Struct("<2I4B")


def inputs(gate_b,mode):
    if gate_b.is_file():
        import baseline_inputs
        data = baseline_inputs.direct(gate_b,mode)
    else:
        frozen = (gate_b/"obligations/obligations.json.gz").read_bytes()
        require(digest(frozen) == OBLIGATIONS, "direct obligation seal")
        name = "abi/23-"+mode+".json.gz"
        blob = (gate_b/name).read_bytes()
        require(digest(blob) == json.loads(gzip.decompress(frozen))["sources"][name], "ABI source")
        data = json.loads(gzip.decompress(blob))
    require(data["identity"] == "baseline/H1/23/"+mode and data["native"] is False and
            data["seeds"] == [[i,csr] for i in (0,1) for csr in CSRS], "direct fixture identity")
    return data


def groups(data, scope, proof, assignment):
    """Re-key the frozen logical groups to the native symbols, bytes and CPU word."""
    require(data["identity"] == "baseline/H1/23/"+proof["mode"], "ABI mode")
    words = {mask:(raw,eff) for mask,raw,eff in assignment["features"]}
    active = assignment["modes"][proof["mode"]]["assigned"]
    code = {(a,len(s)//2):s for a,k,s in proof["live"] if k == "code"}
    seen, hashes = set(), {}
    for uid, ob in sorted(scope.items()):
        if ob["key"][6] != "direct_abi":
            continue
        coord = ob["coordinates"]
        target = data["targets"][coord["object"]]
        entry = proof["objects"][target["symbol"]]
        loc = entry["linked"]
        start = loc["start"]
        body = bytes.fromhex(code[start,loc["end"]-start])
        widths4 = list(widths(target["op"]))
        arity = len(widths4)+1
        widths4.extend([0]*(4-len(widths4)))
        require(entry["key"] == coord["object"] and ob["key"][4] == target["name"]
                and coord["repetitions"] == COUNT and len(coord["indices"]) == ob["count"]
                and widths4 == target["driver_widths"] and len(target["args"]) == arity
                and 0 < len(body) <= 65536 and 0 < ob["count"] <= 256, "direct signature")
        raw, effective = words[ob["mask"]]
        index, csr = coord["seed"]
        required = target["required"] | sum(1 << FLAGS.index(k.upper()) for k in ob["needs"])
        require(0 < required < 2**32, "empty direct permission")
        cases, fixtures = [], []
        for j in coord["indices"]:
            key = coord["object"], j, index, csr
            require(0 <= j < len(target["cases"]) and key not in seen, "direct ordinal")
            seen.add(key)
            case = dict(op=target["op"],name=target["name"],
                        **dict(zip(data["case_fields"],target["cases"][j],strict=True)))
            require((case["mask"],case["target"],case["host"]) ==
                    (ob["mask"],coord["delegate"],ob["key"][5]), "direct grouping")
            fixture = target["name"],case["length"],case["fixture"],case["alias"]
            if fixture not in hashes:
                hashes[fixture] = _seal(layout(case))
            fixtures.append(hashes[fixture])
            if uid in active:
                require(required & effective == required and
                        destination(case["op"],case["rem"],effective) == case["target"],
                        "ineligible direct entry or delegated tail "+case["name"])
                cases.append((j,case))
        require(_seal(fixtures) == coord["layouts"], "direct operand layouts")
        if cases:
            header = HEADER.pack(0x32444257, raw,effective,start,len(body),required,arity,len(cases),
                                 index,csr,*widths4)
            yield uid, ob["mask"], header+body, cases, (index,csr)
    require(len(seen) == 4*sum(len(v["cases"]) for v in data["targets"].values()),
            "incomplete direct program")


def payload(prefix,cases):
    packet = bytearray(prefix)
    for j,case in cases:
        v = layout(case)
        ids = v["alias_ids"]
        packet += ROW.pack(j,case["length"],*ids,*([0]*(4-len(ids))))
        for cell in v["cells"].values():
            packet += bytes.fromhex(cell["before"])
    return bytes(packet)


def grade(blob,cases,seed_control,*,host_mask):
    """Every descriptor has separate storage. Check the physical aliases and all guard bytes."""
    require(cases and len(blob) >= 4, "missing direct host mask")
    require(struct.unpack_from("<I",blob)[0] == host_mask, "standalone MXCSR capability")
    observed = sha256()
    pos = 4
    for j, case in cases:
        v = layout(case)
        spans = []
        require(blob[pos:pos+4] == struct.pack("<I",j), "direct sequence order")
        pos += 4
        raw = blob[pos:pos+2*COUNT*SNAP]
        pos += len(raw)
        result = v["result"]
        canonical_samples(normalize_rsp(raw,COUNT),*seed_control,host_mask,
                          results=None if result is None else [result]*COUNT)
        # Compare only assigned physical fields. Exclude addresses, FXSAVE
        # padding, volatile registers and the machine-specific capability mask.
        observed.update(struct.pack("<I", j))
        for offset in range(0,len(raw),SNAP):
            observed.update(raw[offset:offset+5] + raw[offset+24:offset+28])
            observed.update(raw[offset+256:offset+416] + raw[offset+512:offset+576])
            observed.update(raw[offset+584:offset+592])
            if result is not None and offset % (2*SNAP):
                observed.update(raw[offset+160:offset+164])
        for i in range(COUNT):
            require(len(blob) >= pos+32, "direct pointer count")
            ptrs = struct.unpack_from("<4Q",blob,pos)
            pos += 32
            require(not any(ptrs[len(v["alias_ids"]):]), "extra direct pointer")
            for k, (width,owner) in enumerate(zip(widths(case["op"]),v["alias_ids"],strict=True)):
                p = ptrs[k]
                require(p > 16 and p == ptrs[owner] and p % 64 == (i%2)*width,
                        "direct pointer placement")
                if k != owner:
                    continue
                cell = bytes.fromhex(v["cells"][str(k)]["after"])
                require(blob[pos:pos+len(cell)] == cell, "direct operands, output or guard bytes")
                observed.update(blob[pos:pos+len(cell)])
                spans.append((p-16,p-16+len(cell)))
                pos += len(cell)
        spans.sort()
        require(all(a[1] <= b[0] for a,b in zip(spans,spans[1:])) and spans[-1][1] < 2**64,
                "overlap between independent direct cells")
    require(pos == len(blob), "trailing direct results")
    return dict(sequences=len(cases),calls=len(cases)*COUNT, path_witness=False,
                observed=observed.hexdigest())
