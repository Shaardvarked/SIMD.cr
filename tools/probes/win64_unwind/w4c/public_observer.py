"""Baseline public observer grading adapted from Gate B. Dispatch is predicted before reading child output."""
from itertools import product
import re
import struct

from inventory import require
from live_image import FLAGS, MASKS, features

METHODS = ("to_f32", "from_f32", "dot_f32", "l2_squared_f32", "add", "sub", "mul", "div", "fma")
OPS = tuple(f"{family}.{op}" for family, op in product(("FP16", "BF16"), METHODS))
BACKENDS = ("Auto", "Scalar", "SSE2", "SSE41", "AVX2", "AVX512", "NEON", "SVE")
TIER = dict(Auto=4, Scalar=0, SSE2=1, SSE41=2, AVX2=3, AVX512=4)
LIMITS = dict(Auto="", Scalar="", SSE2="SSE2", SSE41="SSE2 SSSE3 SSE41",
              AVX2="AVX2", AVX512="AVX2 AVX512")


def bits(names):
    return sum(1 << FLAGS.index(k) for k in names.split())


def lengths():
    # Include all threshold neighbours for the prerequisite reduction sweeps.
    sizes = {0, 1, 2, 3, 44, 77, 515, 1031, 1055, 1073, 1119, *range(34), *range(496,544)}
    for w in (4,8,16,32):
        sizes.update((w-1,w,w+1,2*w-1,2*w+1))
        sizes.update(range(2*w, 3*w))
        for t in (64,128,256,512):
            sizes.add(t-1)
            sizes.update(t+k*w+r for k, r in product(range(4), (0,1,3,w-1)))
    return sorted(sizes)


def select(table, op, backend, n, word):
    require(op in OPS and backend in BACKENDS and type(n) is int, "invalid public coordinates")
    if backend not in TIER or word & bits(LIMITS[backend]) != bits(LIMITS[backend]) or n < 0:
        return "reject"
    if n == 0:
        return "empty"
    for suffix, tier, minimum, required in table["routes"][op]:
        if tier <= TIER[backend] and word & required == required and (backend != "Auto" or n >= minimum):
            return suffix
    return "scalar"


def trace_line(op, backend, n, suffix):
    return f"simd: {op} n={n} backend={backend} ran={suffix} done=-"


def dispatch(table, word, trace, op, backend, n):
    suffix = select(table, op, backend, n, word)
    status = suffix if suffix in ("reject", "empty") else "ok"
    event = trace_line(op, backend, n, suffix) if trace and status == "ok" else "-"
    return [status, event]


def header(line, mask, trace, *, pid, launch, creation, cpu):
    require(type(pid) is int and 0 < pid < 2**32 and type(creation) is int and 0 < creation < 2**64,
            "observer process identity")
    require(type(launch) is str and re.fullmatch("[a-f0-9]{64}",launch), "observer challenge")
    hardware, live = features(cpu, mask)
    vendor = struct.unpack("<3I",cpu["vendor"].encode("ascii"))
    raw = ",".join(map(str,[*vendor,cpu["signature"],*cpu["cpuid"]]))
    expected = ["W4PUBLIC2",raw,hardware,live,mask or "-",str(trace).lower(),pid,creation,"win32",launch]
    require(line == "\t".join(map(str,expected)), "observer header")
    return dict(hardware=hardware, live=live, mask=mask, trace=trace, pid=pid, creation=creation, launch=launch)


def check_trace(rows, table, live, trace, cases):
    require(len(rows) == len(cases) + 1 and rows[-1] == "END", "public observation completeness")
    for line, args in zip(rows[:-1], cases, strict=True):
        op, backend, length = args
        expected = [op, backend, str(length), *dispatch(table,live,trace,*args)]
        if line.split("\t") != expected:
            raise ValueError(f"public observation {line} expected {expected}")


def validation_ids():
    """Exact Slice coordinates in call order, derived independently of the child output."""
    def cases(op):
        method = op.split(".")[1]
        reduce = method in ("dot_f32","l2_squared_f32")
        convert = method in ("to_f32","from_f32")
        argc = 2 if reduce or convert else 4 if method=="fma" else 3
        ds = 4 if method=="to_f32" else 2
        ss = 4 if method=="from_f32" else 2
        near = [128,128+ss,512,1024]
        distant = [512,1024,1536,2048]

        def key(n,offsets,reason="ok",*,sizes=None,ro=False,backend="Auto"):
            return ":".join((str(n), ",".join(map(str,offsets)), ",".join(map(str,sizes or [n]*4)),
                             str(ro).lower(),backend,reason))

        neg = [-1,8,8,8]
        yield key(8,near,"unsupported SIMD backend for this CPU/OS: SVE",sizes=neg,ro=True,backend="SVE")
        yield key(8,near,"length must be non-negative",sizes=neg,ro=True)
        yield key(8,near,"length mismatch",sizes=[8,7,8,8],ro=True)
        yield key(0,near)
        if not reduce:
            for n in (0,8):
                yield key(n,near,"destination slice is read-only",ro=True)
        for n in (8,44):
            yield key(n,distant)
            yield key(n,[512+ds,1024+ss,1538,2050])
            if argc>2:
                yield key(n,[512,1024,1026,1028])
                for alias in range(1,1<<(argc-1)):
                    yield key(n,[512]+[512 if alias & (1<<j) else at for j,at in enumerate(distant[1:])])
            for i,sign,delta in product(range(1,argc),(-1,1),(-2,0,2)):
                offset = sign*(n*(ss if sign<0 else ds)+delta)
                loc = distant.copy()
                loc[0] += -offset % ss
                loc[i] = loc[0]+offset
                error = "ok"
                if delta<0 and not reduce:
                    error = ("overlapping destination and source are not supported" if convert else
                             "partial overlap with destination is not supported")
                yield key(n,loc,error)
            if argc==2:
                yield key(n,[512,512,1536,2048],"overlapping destination and source are not supported"
                          if convert else "ok")

    result = {op:list(cases(op)) for op in OPS}
    require(sum(map(len,result.values()))==644 and all(len(set(v))==len(v) for v in result.values()),
            "validation case membership")
    return result


def validation_rows():
    """Keep the frozen IDs, extending exact multiply/divide aliases with destination bytes."""
    words = {"FP16.mul":0x4400, "FP16.div":0x3c00, "BF16.mul":0x4080, "BF16.div":0x3f80}
    for op, keys in validation_ids().items():
        for key in keys:
            row = op+"\t"+key
            if op in words:
                count, positions, _, _, _, result = key.split(":",5)
                dst, a, b, _ = positions.split(",")
                n = int(count)
                if n and result == "ok" and dst in (a,b):
                    row += "\t"+"0040"*n+"\t"+struct.pack("<H",words[op]).hex()*n
            yield row


def calibrations():
    return [dict(boundary=b,status=86,access="read",mask=None,trace=False,platform="win32")
            for b in ("start","end")]


def guard_status(boundary, status, stdout, expected):
    require(boundary in ("start","end"), "unguarded orientation")
    if expected is None:
        # The child exits through its exception handler only on a read at this address.
        hit = re.fullmatch(r"CALIBRATE\t(start|end)\tread\t([1-9][0-9]{0,19})\t([1-9][0-9]{0,19})\n",stdout)
        require(type(status) is int and status==86 and hit and hit[1]==boundary, "guard calibration")
        edge, fault = int(hit[2]), int(hit[3])
        require(0<edge<1<<64 and edge%4096==0 and fault==edge-int(boundary=="start"),
                "guard calibration address")
        return dict(edge=edge,fault=fault,access="read")
    require(type(status) is int and status == 0 and stdout == f"PASS {boundary} {expected} guarded calls\n", "guard result")


def assigned_runs():
    for cal in calibrations():
        yield "calibrate-"+cal["boundary"], cal["mask"], cal["trace"]
    yield "validation-list", None, False
    for mask in MASKS:
        yield "matrix", mask, False
        yield "matrix", mask, True
        yield "guard-start", mask, False
        yield "guard-end", mask, False
    yield "stderr", None, True


def evaluate(table, cases, assignment, stdout, stderr, *, pid, launch, creation, cpu, status):
    kind, mask, trace = assignment
    require(assignment in assigned_runs(), "unassigned process")
    first, sep, content = stdout.partition("\n")
    require(sep and content.endswith("\n"), "incomplete child output")
    row = header(first,mask,trace,pid=pid,launch=launch,creation=creation,cpu=cpu)
    if kind.startswith("calibrate-"):
        boundary = kind.removeprefix("calibrate-")
        require(mask is None and trace is False and not stderr, "calibration child")
        fields = guard_status(boundary,status,content,None)
        return dict(row,guard=boundary,records=1,**fields)
    require(type(status) is int and status==0, f"public process failed {status}")
    if kind == "validation-list":
        rows = list(validation_rows())
        require(not stderr and content == "\n".join(rows)+"\nPASS 18 roots 644 slice checks\n",
                "validation observer")
        return dict(row,records=len(rows))
    if kind == "stderr":
        expected = dispatch(table,row["live"],True,"FP16.add","Auto",44)[1]
        require(content == "END\n" and stderr == expected+"\n", "default trace sink")
        return dict(row,records=1,stderr=stderr)
    require(not stderr, "unexpected stderr")
    if kind == "matrix":
        check_trace(content[:-1].split("\n"),table,row["live"],trace,cases)
        return dict(row,records=len(cases))
    boundary = kind.removeprefix("guard-")
    valid = sum(select(table,OPS[0],backend,1,row["live"]) != "reject" for backend in TIER)
    expected = len(OPS)*valid*(len(lengths())-1)
    guard_status(boundary,0,content,expected)
    return dict(row,guard=boundary,result=content,records=expected)
