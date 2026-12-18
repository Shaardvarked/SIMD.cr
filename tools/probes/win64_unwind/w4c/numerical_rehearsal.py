"""Synthetic W4N2 process replies. Compares all graded raw stream digests to Gate B."""
import gzip
import json
from pathlib import Path
from struct import pack
import sys
from tempfile import TemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_plan
import cpu
from inventory import digest, encode, require
import numerical_plan
import numerical_flags
import numerical_samples as samples


def reply(out, catalog, plan, key, reference, launch, pid, created):
    """No image or machine code is loaded. The answers come from the saved oracle."""
    batch = plan["batches"][key]
    out.write(samples._header(plan,key,launch,pid,created))
    words = iter(reference["bf16_dot_f32_avx512bf16/vdp/vdp_calibration/64"]["words"])
    for _,row,query,route,want in samples._requests(catalog,plan,key):
        out.write(query)
        n = int.from_bytes(query[6:10],"little")
        suffix = row.get("last_route") if n == row.get("last_n") else row["route"]
        flags = numerical_flags.expected(row,suffix,batch["active"],query)
        out.write(samples.STATUS.pack(route,0x1f80,0x1f80 | (flags or 0)))
        out.write(want if want is not None else pack("<I",next(words)))


def rehearse(gate_b):
    catalog = numerical_plan.load(gate_b)
    raw = (gate_b/"numeric/value-twins.json").read_bytes()
    require(digest(raw) == catalog["checks"]["rehearsal"], "numerical reference controls")
    reference = json.loads(raw)["results"]
    scopes = baseline_plan.manifest(gate_b)
    simulated = cpu.inventory("GenuineIntel",1,[7,0x38081200,1,0xc0030020,0,0x800000,32,0xe6])
    assignment = baseline_plan.assign(scopes,dict(allocation="0"*32,cpu=simulated),
                                      dict(profile="fixture",stack={},job="fixture",context={}))
    for mode,scope in scopes.items():
        # Use the previously verified linked Gate B fixture as a positive twin.
        blob = (gate_b/f"linked/23-{mode}/predictions.json.gz").read_bytes()
        fixture = json.loads(gzip.decompress(blob))
        proof = dict(mode=mode, assignment=digest(encode(assignment)), objects=fixture["objects"],
                     role="startup", image=digest(blob))
        plan = numerical_plan.plan(catalog,scope,proof,assignment)
        require(not plan["held_host_cap"], "unexpected hardware hold on synthetic full host")
        print("fixture",mode,len(plan["entries"]),"targets",len(plan["pending_division_witness"]),"witness holds")
    # All modes have identical logical inputs, with distinct image bindings.
    results = {False:{},True:{}}
    for pid,(key,batch) in enumerate(plan["batches"].items(),1):
        launch = digest(encode(["simulation",key]))
        with TemporaryFile() as out:
            created = 2**40 + pid
            reply(out,catalog,plan,key,reference,launch,pid,created)
            out.seek(0)
            records = samples.grade(out,catalog,plan,key,launch=launch,pid=pid,created=created,
                                    exit_status=0,stderr=b"")
        for uid,ident in batch["streams"]:
            results[batch["trace"]][ident] = records[uid]
    for trace,raw in results.items():
        require(encode(raw) == encode(reference), "Gate B W4N1 replay mismatch")
        print("synthetic W4N2",trace,len(raw),"groups",sum(r["calls"] for r in raw.values()),"calls")
    print("No native credit")


if __name__ == "__main__":
    rehearse(Path(sys.argv[1]))
