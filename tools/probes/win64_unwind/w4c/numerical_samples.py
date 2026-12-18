"""Typed W4N2 and W4N3 request writer and grader. No process launch or qualification credit.

The supervisor owns the child, its image, PID and creation time. Pass the
result of token() as W4_NUMERIC_LAUNCH and use the same independent launch
challenge when grading. The W4N2 observer reports values and MXCSR controls.
Only W4N3 establishes pre-trace status. Neither proves internal path execution.
"""
from hashlib import sha256
from pathlib import Path
import re
from struct import Struct, pack, unpack
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import digest, encode, require
import numerical_plan
import numerical_flags
from numerical_vectors import vectors
from public_observer import OPS

COMMAND = Struct("<IBBI")
STATUS = Struct("<BII")
CLEAN = 0x1f80
TIERS = ("Auto","Scalar","SSE2","AVX2","AVX512")
ROUTES = ("scalar","sse2","f16c_128","avx2","avx2_fma","avx2_f16c",
          "avx2_f16c_fma","avx512","avx512bf16","avx512fp16")


def token(plan, batch, launch):
    require(batch in plan["batches"] and type(launch) is str and re.fullmatch("[a-f0-9]{64}",launch),
            "numerical launch challenge")
    return digest(encode([plan,batch,launch]))


def _header(plan, batch, launch, pid, created):
    require(type(pid) is int and 0 < pid < 2**32 and type(created) is int and 0 < created < 2**64,
            "numerical process identity")
    b = plan["batches"][batch]
    fields = ("W4N2",token(plan,batch,launch),pid,created,b["hardware"],b["active"],b["mask"] or "-",
              str(b["trace"]).lower())
    return ("\t".join(map(str,fields))+"\n").encode("ascii")


def _requests(catalog, plan, batch):
    """Reconstruct all eligible streams, including short final calls routed to scalar."""
    b = plan["batches"][batch]
    active = b["active"]
    require(plan["manifest"] == catalog["checks"]["manifest"] and type(b["trace"]) is bool and
            0 < b["count"] <= 1_000_000, "numerical batch")
    expected = []
    for row in catalog["streams"].values():
        if row["mask"] == b["mask"] and not row["required"] & ~active:
            uid,_ = numerical_plan._obligation(catalog,plan["mode"],row,b["trace"],False)
            expected.append([uid,row["id"]])
    require(expected == b["streams"], "numerical stream order or eligibility")
    ordinal = 0
    for uid, ident in expected:
        row = catalog["streams"][ident]
        op, tier = OPS.index(row["op"]), TIERS.index(row["backend"])
        routes = {}
        for n, data, want in vectors(catalog,row):
            if n not in routes:
                suffix = numerical_plan.route(catalog,row,n,active)
                routes[n] = ROUTES.index(suffix) if b["trace"] else 255
            yield uid, row, COMMAND.pack(ordinal,op,tier,n)+data, routes[n], want
            ordinal += 1
    require(ordinal == b["count"], "numerical request count")


def write(stream, catalog, plan, batch, *, pre_trace=False):
    stream.write((b"W4N3" if pre_trace else b"W4N2")+pack("<I",plan["batches"][batch]["count"]))
    for _,_,query,_,_ in _requests(catalog,plan,batch):
        stream.write(query)


def _value(row, want, data):
    """Conversions are always bit-exact. Arithmetic allows quiet NaN payload differences."""
    if want is None:
        require(row["kind"] == "vdp" and len(data) == 4, "VDP control word")
        return int.from_bytes(data,"little")
    if want == data:
        return
    family, method = row["op"].split(".")
    require(len(want) == len(data) and method not in ("to_f32","from_f32"),
            "wrong conversion or result extent")
    if method in ("dot_f32","l2_squared_f32"):
        layout, inf, quiet = "<I", 0x7f800000, 0x400000
    else:
        layout = f"<{len(data)//2}H"
        inf, quiet = (0x7c00,0x200) if family == "FP16" else (0x7f80,0x40)
    for j,(x,y) in enumerate(zip(unpack(layout,want),unpack(layout,data),strict=True)):
        if x & (inf+2*quiet-1) > inf:
            require(y & (inf|quiet) == inf|quiet, f"expected quiet NaN lane {j}")
        else:
            require(x == y, f"wrong numerical result lane {j} expected {x:#x} observed {y:#x}")


def _read(stream, row, query, route, want, paired, *, flags, status=None):
    """A status observation always has an exact six-bit prediction."""
    require(type(flags) is int and 0 <= flags < 64, "missing or invalid numerical sticky flags")
    return _read_w4n2(stream,row,query,route,want,paired,flags=flags,status=status)


def _read_w4n2(stream, row, query, route, want, paired, *, flags, status):
    """Only the legacy value observer may have unmodelled exception flags."""
    require(stream.read(len(query)) == query, "numerical coordinates or operands")
    data = stream.read(STATUS.size)
    require(len(data) == STATUS.size, "short numerical status")
    observed, before, after = STATUS.unpack(data)
    require(observed == route and before == CLEAN and after & 0xffffffc0 == CLEAN,
            "numerical route or MXCSR controls")
    require(flags is None or after == CLEAN | flags,
            f"numerical sticky flags {after & 63:#x} expected {flags!r}")
    if status is not None:
        status.update(data[1:])
    count = 4 if want is None else len(want)
    actual = stream.read(count)
    if paired is not None:
        require(paired.read(count) == actual, "numerical paired bits")
    return actual, _value(row,want,actual)


def grade(stream, catalog, plan, batch, *, launch, pid, created, exit_status, stderr, paired=None,
          diagnostics=None, pre_trace=False):
    """Optional paired input contains previously graded result bytes in exact call order."""
    require(type(exit_status) is int and exit_status == 0 and stderr == b"", "numerical process failure")
    header = _header(plan,batch,launch,pid,created)
    if pre_trace:
        header = b"W4N3"+header[4:]
    read = _read if pre_trace else _read_w4n2
    require(stream.readline(len(header)+1) in (header,header[:-1]+b"\r\n"), "numerical header")
    reports = {}
    active = plan["batches"][batch]["active"]
    for uid,row,query,route,want in _requests(catalog,plan,batch):
        if uid not in reports:
            reports[uid] = dict(calls=0)
            raw = sha256()
            status, operands, routes = sha256(), sha256(), sha256()
            checked = 0
            delegation = None
            calibration = []
        state = reports[uid]
        try:
            n, = unpack("<I", query[6:10])
            suffix = row["last_route"] if n == row.get("last_n") else row["route"]
            if (suffix == "avx512" and row["op"] in ("FP16.from_f32","FP16.to_f32")
                    and n%16 >= 8):
                mask = numerical_flags.F16C_AVX2
                delegation = "avx2_f16c" if active & mask == mask else "integer"
            flags = numerical_flags.expected(row,suffix,active,query)
            data,word = read(stream,row,query,route,want,paired,flags=flags,status=status)
            # Ordinals have already been checked. Other eligible streams can
            # shift the first ordinal on a different host.
            operands.update(query[4:])
            routes.update(bytes([ROUTES.index(suffix)]))
            checked += flags is not None
        except ValueError as exc:
            raise ValueError(f"{row['id']} call {state['calls']}: {exc}") from exc
        raw.update(data)
        if word is not None:
            calibration.append(word)
        state["calls"] += 1
        if state["calls"] == row["count"]:
            state["raw"] = raw.hexdigest()
            if calibration:
                hypotheses = catalog["fixtures"]["vdp_calibration"]["hypotheses"]
                matches = [name for name,words in hypotheses.items() if words == calibration]
                require(len(matches) == 1, "unresolved VDP calibration")
                state.update(held=True,hypothesis=matches[0],words=calibration)
            if diagnostics is not None:
                require(uid not in diagnostics, "duplicate numerical observation")
                diagnostics[uid] = dict(state, status=status.hexdigest(), operands=operands.hexdigest(),
                                        routes=routes.hexdigest(), flag_checks=checked, delegation=delegation)
    require(stream.read(1) == b"" and (paired is None or paired.read(1) == b""), "extra numerical output")
    return reports
