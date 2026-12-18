"""H1 field-level tables from supervised observations and archived replay.

Only the startup image receives OS queries. Keep addresses in the CSV, but
compare observations across VMs using source identities and relative offsets.
"""
import csv
import gzip
from hashlib import sha256
from io import StringIO

import baseline_observe
from inventory import decode, digest, encode, require
from recovery_plan import save
from w1c_frames import FIELDS, HEADER, RESPONSE, mask


def _fields(bits):
    return " ".join(name for i,name in enumerate(FIELDS) if bits & (1 << i))


def vectors(proof, seal, response):
    """Resolve every two-seed result by its request ID, independent of response order."""
    require(len(response) >= HEADER.size, "missing recovery header")
    ranges, count, _ = HEADER.unpack_from(response)
    require(ranges == len(proof["live"]) and len(response) == HEADER.size + count*RESPONSE.size,
            "recovery response extent")
    samples = {uid:(a,b) for uid,a,b in RESPONSE.iter_unpack(response[HEADER.size:])}
    require(len(samples) == count, "duplicate recovery sample")
    for name, body in sorted(proof["objects"].items()):
        base = body["linked"]["start"]
        damaged = []
        states = []
        challenged = False
        for index,(pc,kind,sid,parent,extent,wrong) in enumerate(body["cases"]):
            key = encode([seal, body["key"], pc, kind, sid, parent])
            expected = mask(wrong,FIELDS)
            uid = int.from_bytes(sha256(key).digest()[:8],"little")
            actual = samples.pop(uid,None)
            require(actual == (expected,expected), f"recovery sample {name} at {pc:#x} state {sid}")
            states.append([pc-base,kind,sid,parent,extent,*actual])
            if expected:
                damaged.append([index,pc,kind,sid,parent,extent,expected,*actual])
            if body["saves"] and not challenged and kind=="instruction" and pc==base+body["prologue"]:
                extra = int.from_bytes(sha256(key+b"/dirty").digest()[:8],"little")
                require(samples.pop(extra,None)==(0,0), "missing all-save control "+name)
                challenged = True
        require(states and challenged == bool(body["saves"]), "incomplete recovery vector "+name)
        yield name, body, digest(encode(states)), damaged
    require(not samples, "unmapped recovery result")


def write(out,root,job,scopes,values,*,preflight=None,observations=None,replay=False,on_vector=None):
    """Write or verify the table of every clean body and each wrong state."""
    baseline, failures = StringIO(), StringIO()
    summary, detail = (csv.writer(stream,lineterminator="\n") for stream in (baseline,failures))
    identity = "run attempt lane mode startup_sha256 seal symbol body_key start_rva".split()
    summary.writerow(identity+"cases late_cleanups wrong_pcs wrong_states status observed_sha256".split())
    detail.writerow(identity+"case_index pc_rva offset bytes kind state parent outgoing expected seed_a seed_b fields".split())
    if preflight is None:
        preflight = decode((root/"preflight.json").read_bytes())
    if observations is None:
        observations = root/"observations"
    require(preflight["images"]["modes"].keys() == scopes.keys(), "recovery mode set")
    for mode, scope in scopes.items():
        row = preflight["images"]["modes"][mode]
        raw = gzip.decompress((root/"sealed"/mode/"startup.json.gz").read_bytes())
        require(digest(raw) == row["predictions"]["startup"], "changed startup predictions")
        proof = decode(raw)
        record, stream = baseline_observe.read(observations/mode/"recovery")
        require(digest(stream)==record["output"], "changed OS response")
        payload = stream[baseline_observe.IDENTITY.size:]
        groups = {v["key"][4]:uid for uid,v in scope.items() if v["key"][5:] == ["recovery","synthetic","cases"]}
        require(groups.keys() == proof["objects"].keys(), "incomplete recovery groups")
        for name,body,observed,wrong in vectors(proof,row["seal"],payload):
            uid = groups[name]
            require(scope[uid]["count"] == len(body["cases"]), "recovery group length")
            if on_vector is not None:
                on_vector(mode,name,body,wrong)
            values[uid] = digest(encode([scope[uid]["expected"],observed]))
            base = body["linked"]["start"]
            ctx = job["context"]
            prefix = [ctx["run"],ctx["attempt"],job["job"],mode,proof["image"],row["seal"],
                      name,body["key"],hex(base)]
            status = "reproduced" if wrong else "static_only" if body["late"] else "clean"
            summary.writerow(prefix+[len(body["cases"]),len(body["late"]),len({r[1] for r in wrong}),
                                     len(wrong),status,observed])
            code = dict(body["code"])
            for index,pc,kind,sid,parent,extent,want,a,b in wrong:
                detail.writerow(prefix+[index,hex(pc),hex(pc-base),code[pc],kind,sid,parent,extent,
                                        hex(want),hex(a),hex(b),_fields(want)])
    return {name:save(out/name,stream.getvalue().encode(),replay)
            for name,stream in (("w4-baseline.csv",baseline),("w4-failures.csv",failures))}
