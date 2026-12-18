"""Supplemental W4N3 pre-trace status and lane probes, independent of W4N2.

Prepare the source via build_observers, then bind plans to approved image
digests. Requests include only operation coordinates and inputs. The extra
rows never replace a frozen obligation or attest to internal path execution.
"""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from struct import pack

from inventory import digest, encode, require
from live_image import features
import numerical_flags
import numerical_samples as wire
from public_observer import bits, select

SOURCE = "tools/probes/win64_unwind/w4c/numeric_status.cr"
SHA = "57ce40650616f20059e675d24b138798fdaa6d788193649cc98d7b32b4addae3"
LENGTHS = (8,9,16,17,24,25,31,33,527)
MASKS = (None,"f16c","avx2")


def source():
    data = Path(__file__).with_name("numeric_status.cr").read_bytes().replace(b"\r\n",b"\n")
    require(digest(data) == SHA, "pre-trace observer source")
    return {SOURCE:data}


def _vectors(catalog, active):
    # Keep both ends. An exceptional word at n-1 can miss all vector lanes.
    for row in catalog["streams"].values():
        if row["kind"] != "edge" or row["required"] & ~active:
            continue
        op = row["op"]
        widths = (2,4) if op.endswith("to_f32") else (4,2)
        spec = catalog["conversions"][row["fixture"]]
        for n,x,y in spec["ordered_last_lane"]:
            for i in (0,n-1):
                def placed(value, size):
                    return bytes(i*size) + value.to_bytes(size,"little") + bytes((n-i-1)*size)
                yield op,row["backend"],n,placed(x,widths[0]),placed(y,widths[1])
    if active & bits("AVX2 AVX512") != bits("AVX2 AVX512"):
        return
    # Use exact signed integers in every lane, with ties/sNaNs inserted
    # independently in the first full block, generated eight and final tail.
    edges = catalog["conversions"]["fp16-narrow"]["ordered_last_lane"]
    # Two successive binary16 midpoints around one. Even ties in both
    # directions and a one-ULP binary32 perturbation above the first tie.
    words = sorted({(x,y) for _,x,y in edges} | {
        (0x3f801000,0x3c00), (0x3f801001,0x3c01), (0xbf803000,0xbc02)})
    for n in LENGTHS:
        values = [(-1)**j * (j+1) for j in range(n)]
        original = b"".join(pack("<f",v) for v in values)
        expected = b"".join(pack("<e",v) for v in values)
        yield "FP16.from_f32","AVX512",n,original,expected
        residue = n - n%16
        lanes = sorted({0,n-1,*range(residue,min(n,residue+8))})
        for i in lanes:
            for x,y in words:
                data = original[:4*i] + pack("<I",x) + original[4*i+4:]
                want = expected[:2*i] + pack("<H",y) + expected[2*i+2:]
                yield "FP16.from_f32","AVX512",n,data,want


def _rows(catalog, active):
    j = -1
    for j,(op,tier,n,data,want) in enumerate(_vectors(catalog,active)):
        route = select(catalog["table"],op,tier,n,active)
        query = wire.COMMAND.pack(j,wire.OPS.index(op),wire.TIERS.index(tier),n) + data
        flags = numerical_flags.conversion(op,route,active,data)
        yield query,wire.ROUTES.index(route),flags,want
    if active & bits("AVX2 AVX512 FMA") != bits("AVX2 AVX512 FMA"):
        return
    # One exceptional operand at a time. With all other inputs equal
    # to one, neither reduction has an unrelated inexact operation.
    for op in ("FP16.dot_f32","FP16.l2_squared_f32","BF16.l2_squared_f32"):
        route = select(catalog["table"],op,"AVX512",17,active)
        require(route == "avx512","unexpected wide reduction route")
        one, inf, quiet = (0x3c00,0x7c00,0x200) if op.startswith("FP16") else (0x3f80,0x7f80,0x40)
        for lane in (0,15,16):
            for word, flags in ((inf,0),(inf|quiet,0),(inf|1,numerical_flags.INVALID)):
                inputs = [one]*34
                inputs[lane] = word
                j += 1
                cmd = wire.COMMAND.pack(j,wire.OPS.index(op),wire.TIERS.index("AVX512"),17)
                want = pack("<I",0x7f800000 if word == inf else 0x7fc00000)
                yield cmd+pack("<34H",*inputs),wire.ROUTES.index(route),flags,want


def occurrence_digest(counts):
    """Commit to each ordinal-free input and its complete multiplicity."""
    seal = sha256()
    for key,count in sorted(counts.items()):
        require(type(key) is bytes and len(key)==32 and 0<count<=1_000_000,
                "invalid status occurrence")
        seal.update(key+pack("<I",count))
    return seal.hexdigest()


def plan(catalog, cpu, mode, image):
    require(mode in catalog["refs"] and re.fullmatch("[a-f0-9]{64}",image), "status image")
    batches = {}
    for mask in MASKS:
        raw,active = features(cpu,mask)
        if mask == "f16c" and raw & bits("AVX2 AVX512 F16C") != bits("AVX2 AVX512 F16C"):
            continue
        if mask == "avx2" and not raw & bits("AVX2"):
            continue
        queries, expected = sha256(), sha256()
        occurrences = Counter()
        count = 0
        for query,route,flags,want in _rows(catalog,active):
            queries.update(query)
            occurrences[sha256(query[4:]).digest()] += 1
            expected.update(bytes((route,flags)) + want)
            count += 1
        require(0 < count <= 1_000_000, "status row count")
        occurrence_seal = occurrence_digest(occurrences)
        for trace in (False,True):
            name = f"{mask or 'unset'}/{int(trace)}"
            batches[name] = dict(trace=trace,mask=mask,hardware=raw,active=active,count=count,
                                 queries=queries.hexdigest(),expected=expected.hexdigest(),
                                 occurrences=occurrence_seal)
    return dict(schema="w4-status-3", batches=batches, observer=SHA, image=image,
                cpu=cpu, mode=mode, manifest=catalog["checks"]["manifest"],
                qualification_credit=False)


def request(catalog, schedule, batch):
    group = schedule["batches"][batch]
    payload = b"".join(row[0] for row in _rows(catalog,group["active"]))
    require(digest(payload) == group["queries"], "pre-trace input drift")
    return b"W4N3"+pack("<I",group["count"])+payload


def grade(catalog, schedule, batch, launch, record, raw, *, rows=None):
    """Read one supervisor-bound response against the independently sealed plan."""
    token = wire.token(schedule,batch,launch)
    require(encode(record) == encode(dict(token=token,pid=record["pid"],created=record["created"],
                                          status=0,output=digest(raw),error=digest(b""))),
            "pre-trace child receipt")
    header = wire._header(schedule,batch,launch,record["pid"],record["created"])
    stream = BytesIO(raw)
    require(stream.readline(len(header)+1).replace(b"\r\n",b"\n") == b"W4N3"+header[4:],
            "pre-trace identity")
    group = schedule["batches"][batch]
    observations, inputs, bits_seen = sha256(), sha256(), sha256()
    count = 0
    for query,route,flags,want in _rows(catalog,group["active"]):
        output,_ = wire._read(stream,{"op":wire.OPS[query[4]]},query,route if group["trace"] else 255,
                              want,None,flags=flags)
        inputs.update(query)
        # _read checks conversions exactly and reduction NaNs by class.
        # Keep the actual payload in the independent trace parity check.
        observations.update(bytes((route,flags))+want)
        bits_seen.update(output)
        if rows is not None:
            # The ordinal shifts when a second VM schedules additional CPU-specific cases.
            rows.setdefault(sha256(query[4:]).digest(),[]).append(sha256(output).digest())
        count += 1
    require(not stream.read(1) and count == group["count"] and inputs.hexdigest() == group["queries"]
            and observations.hexdigest() == group["expected"], "pre-trace response extent or digest")
    return bits_seen.hexdigest()


def observe(catalog, schedule, launch, root, pids, *, executable=None, observed=None):
    """Replay the entire batch set. A prepared supervisor may also collect it."""
    import baseline_observe as supervisor
    if executable is not None:
        root.mkdir()
    values = {}
    # JSON object order is not process chronology. Recycled PIDs must be
    # checked in the original unmasked, F16C-masked, AVX2-masked order.
    order = [f"{mask or 'unset'}/{trace}" for mask in MASKS for trace in (0,1)]
    require(schedule["batches"].keys() <= set(order), "unknown pre-trace batch")
    for key in order:
        if key not in schedule["batches"]:
            continue
        group = schedule["batches"][key]
        folder = root/key.replace("/","-")
        if executable is not None:
            child = dict(key=key,image=schedule["image"],mask=group["mask"],trace=group["trace"])
            supervisor.launch(executable,folder,child,wire.token(schedule,key,launch),
                              request(catalog,schedule,key),[],"W4_NUMERIC_LAUNCH",600)
        record,raw = supervisor.read(folder)
        mask = group["mask"] or "unset"
        rows = {} if observed is not None and not group["trace"] else None
        result = grade(catalog,schedule,key,launch,record,raw,rows=rows)
        if rows is not None:
            observed[mask] = rows
        require(record["created"] > pids.get(record["pid"],0), "pre-trace process reuse")
        pids[record["pid"]] = record["created"]
        require(values.setdefault(mask,result)==result,"pre-trace parity")
    require({p.name for p in root.iterdir()} == {k.replace("/","-") for k in schedule["batches"]},
            "pre-trace process set")
    return dict(plan=digest(encode(schedule)), values=values, qualification_credit=False)
