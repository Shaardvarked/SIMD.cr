"""Disjoint public path trials. Every trial needs two fresh processes.

Launch binding and artifact provenance remain the caller's responsibility.
No child receives the expected site list, route or numerical result.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import re
from struct import pack, unpack

import baseline_plan
from inventory import digest, encode, require
from live_image import features
from numerical_samples import _value
from numerical_vectors import vectors
from path_plan import LIMIT, OPS, ROOTS, SIBLING, check_events, predict

TIERS = ("Auto","AVX2","AVX512")


@dataclass(frozen=True)
class Trial:
    key: str
    op: str
    backend: str
    mask: str | None
    trace: bool
    raw: int
    active: int
    n: int
    data: bytes
    want: bytes
    suffix: str
    events: tuple

    def request(self):
        return pack("<4sBBI",b"PTH1",OPS.index(self.op),TIERS.index(self.backend),self.n)+self.data


@lru_cache(maxsize=128)
def _sample(op,n):
    # Mixed exact integers keep the reduction checks bit-exact. Narrowing
    # includes tie/round-up/down, a negative and half-subnormal boundaries.
    if op=="FP16.from_f32":
        lane = (1.,-2.,1.+2**-11,1.+3*2**-11,2**-24,2**-25,65504.,-0.)
        # Commission at most one set of edge cases. Every subsequent
        # position has its own signed value, including the generated
        # eight and the scalar tail of the 527-element case.
        values = [lane[i] if i < len(lane) else (-1)**i*(i+1) for i in range(n)]
        return pack(f"<{n}f",*values),pack(f"<{n}e",*values)
    if op=="FP16.to_f32":
        values = [(-1 if i%2 else 1)*(1+i) for i in range(n)]
        return pack(f"<{n}e",*values),pack(f"<{n}f",*values)
    if op=="FP16.dot_f32":
        a = [2+2*(i%2) for i in range(n)]
        return pack(f"<{2*n}e",*a,*([1]*n)),pack("<f",sum(a))
    require(op in ("FP16.add","FP16.div"),"path arithmetic")
    if op=="FP16.add":
        # Every sum is a distinct even integer, exact through n=1119.
        a = [(-1)**i*(i+1) for i in range(n)]
        b = [(-1)**i*(i+3) for i in range(n)]
        return pack(f"<{2*n}e",*a,*b),pack(f"<{n}e",*(x+y for x,y in zip(a,b)))
    values = [4+4*(i%2) for i in range(n)]
    return pack(f"<{2*n}e",*values,*([2]*n)),pack(f"<{n}e",*(x/2 for x in values))


def _trial(bound, catalog, pair, key, name, tier, mask, trace, n, sample=None):
    raw,active = pair
    op, = (op for op in OPS if name.startswith(op.lower().replace(".","_")+"_"))
    data,want = sample if sample is not None else _sample(op,n)
    suffix,events = predict(bound,catalog["table"],active,op,tier,n,data)
    require(op.lower().replace(".","_")+"_"+suffix == name,"unexpected public target")
    return Trial(key,op,tier,mask,trace,raw,active,n,data,want,suffix,tuple(events))


def plan(bound,catalog,scope,cpu):
    """Frozen group IDs stay distinct, including plain/traced and division streams."""
    rows,held = {},{}
    for uid,r in scope.items():
        experiment,side,mode,probe,target,path,kind,_ = r["key"]
        if kind not in ("public","witness") or target not in ROOTS:
            continue
        require((experiment,side,mode,probe)==("baseline","H1",bound["mode"],"half_float"),
                "path scope identity")
        mask, coord = r["mask"],r["coordinates"]
        pair = features(cpu,mask)
        missing = baseline_plan.eligibility(r,{mask:pair})
        if missing:
            held[uid] = missing
            continue
        if path.startswith("division-"):
            stream = catalog["streams"][coord["stream"]]
            trials = [_trial(bound,catalog,pair,f"{uid}/{j}",target,stream["backend"],
                             mask,coord["trace"],n,(data,want))
                      for j,(n,data,want) in enumerate(vectors(catalog,stream))]
        else:
            trials = [_trial(bound,catalog,pair,uid,target,coord["backend"],
                             mask,coord["trace"],coord["n"])]
        require(len(trials)==r["count"] and all(t.suffix==r["route"] for t in trials),
                "path cardinality or route")
        rows[uid] = trials
    return rows,held


def _narrow_grid(n):
    # The first eight *remainder* lanes take the generated or delegated path.
    # Label every other lane with an exact integer. Keep frozen trials separate.
    start = n - n%16
    values = [(-1)**i*(i+1) for i in range(n)]
    data = pack(f"<{n}f",*values)
    want = pack(f"<{n}e",*values)
    # Above a tie, negative tie, subnormal, underflow tie, negative zero,
    # both overflow signs and a signaling NaN. All eight half words differ.
    edge = pack("<8I",0x3f801001,0xbf803000,0x33800000,0x33000000,
                0x80000000,0x477ff000,0xc77ff000,0x7f800001)
    result = pack("<8H",0x3c01,0xbc02,1,0,0x8000,0x7c00,0xfc00,0x7e00)
    return (data[:4*start]+edge+data[4*(start+8):],
            want[:2*start]+result+want[2*(start+8):])


def pilot_grid(bound,catalog,cpu):
    """Supplement the fixed cases. These cases are never credited to existing IDs."""
    for trace in (False,True):
        for name,tier,mask,lengths in (
            (ROOTS[0],"Auto",None,(4,5,6,7)), (ROOTS[0],"Auto","avx2",(8,9)),
            *((ROOTS[1],"AVX512",mask,(9,16,17,23,24,25,31,33,527)) for mask in (None,"f16c")),
            *((ROOTS[2],"AVX512",mask,(8,9,16,17,23,24,25,31,33,527)) for mask in (None,"f16c")),
            *((name,"AVX2",mask,(7,8,9,63,64,65,72,73,80,81,88,89,129))
              for name,mask in ((ROOTS[3],None),(SIBLING,"fma")))):
            pair = features(cpu,mask)
            for n in lengths:
                sample = None
                if name=="fp16_from_f32_avx512" and n%16>=8:
                    sample = _narrow_grid(n)
                elif n==64:
                    stream = catalog["streams"][name+"/reduction/four-accumulators/64"]
                    (length,data,want), = vectors(catalog,stream)
                    require(length==64 and stream["mask"]==mask,"dot discriminator")
                    sample = data,want
                key = f"grid/{bound['mode']}/{name}/{mask}/{n}/{int(trace)}"
                yield _trial(bound,catalog,pair,key,name,tier,mask,trace,n,sample)


def _header(trial,child,count):
    mask = trial.mask or "-"
    route = trial.suffix if trial.trace else "-"
    return ("\t".join(map(str,["W4PATH1",child["launch"],child["pid"],child["created"],
                               trial.raw,trial.active,mask,str(trial.trace).lower(),route,count]))).encode()


def grade(trial,supervised,responses):
    """Bind the independently authorized plain/marked processes to their exact replies."""
    require(supervised.keys()==responses.keys()=={"plain","marked"},"missing path child")
    for field in ("image","launch"):
        hashes = [child[field] for child in supervised.values()]
        require(all(re.fullmatch("[a-f0-9]{64}",h) for h in hashes) and len(set(hashes))==2,
                "path "+field)
    plain,marked = supervised["plain"],supervised["marked"]
    require(plain["pid"]!=marked["pid"] or plain["created"]<marked["created"],"reused process identity")
    results = {}
    for role,child in supervised.items():
        buf = responses[role]
        require(all(type(child[k]) is int and child[k]>0 for k in ("pid","created"))
                and type(child["status"]) is int and child["status"]==0 and child["stderr"]==b""
                and child["stdout"]==digest(buf) and child["request"]==digest(trial.request()),
                "path process receipt")
        events = trial.events if role=="marked" else ()
        header,sep,body = buf.partition(b"\n")
        expected = _header(trial,child,len(events))
        require(sep and header in (expected,expected+b"\r"),"path header, features, route or count")
        stop = len(trial.data)+len(trial.want)
        require(body.startswith(trial.data) and len(body)==stop+4*len(events),"path operands or extent")
        result = body[len(trial.data):stop]
        _value(dict(op=trial.op),trial.want,result)
        results[role] = result
        if role=="marked":
            require(len(events)<=LIMIT,"path log overflow")
            order = list(unpack(f"<{len(events)}I",body[stop:]))
            counts = {str(i):n for i,n in Counter(events).items()}
            check_events(order,counts,list(events))
    require(results["plain"]==results["marked"],"path result disagreement")
    return dict(key=trial.key,order=order,counts=counts,output=digest(results["plain"]),
                route=trial.suffix,qualification_credit=False)


def observe(trial, root, approved, challenge, executables=None):
    """Run/replay one assigned pair after external build and host admission.

    approved binds both executable SHA-256 values and the reviewed mapping.
    A fresh supervisor challenge comes from the sealed launch schedule.
    No executable argument means replay. Never accept expected events from
    a child or an archived receipt.
    """
    import baseline_observe as supervisor

    roles = ("plain","marked")
    require(approved.keys()=={"plain","marked","mapping"} and
            len(set(approved.values()))==3 and
            all(re.fullmatch("[a-f0-9]{64}",h) for h in (*approved.values(),challenge)),
            "unapproved path artifacts")
    packet = trial.request()
    if executables is not None:
        require(executables.keys()==set(roles),"incomplete path pair")
        root.mkdir()
    responses,children = {},{}
    for role in roles:
        desc = dict(key=trial.key,role=role,mask=trial.mask,trace=trial.trace,
                    request=digest(packet),image=approved[role],mapping=approved["mapping"],
                    raw=trial.raw,active=trial.active)
        token = digest(encode([challenge,desc]))
        if executables is not None:
            supervisor.launch(executables[role],root/role,desc,token,packet,[],
                              "W4_PATH_LAUNCH",60)
        record,buf = supervisor.read(root/role)
        require(encode(record)==encode(dict(pid=record["pid"],created=record["created"],
                        token=token,status=0,error=digest(b""),output=digest(buf))),
                "path supervisor seal")
        children[role] = dict(pid=record["pid"],created=record["created"],launch=token,
                              image=desc["image"],request=desc["request"],status=0,
                              stdout=record["output"],stderr=b"")
        responses[role] = buf
    require({p.name for p in root.iterdir()}==set(roles), "extra path observations")
    return grade(trial,children,responses)
