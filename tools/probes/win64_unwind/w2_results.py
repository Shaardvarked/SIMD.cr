"""Reconcile W2 OS observations with the predictions sealed for one linked image."""
from hashlib import sha256
from pathlib import Path
import sys
import gzip
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
from w1a_binary import require
from w1a_build import digest,write

ORDER=("rip","rsp","rbx","rbp","rsi","rdi","r12","r13","r14","r15",
       "xmm6","xmm7","xmm8","xmm9","xmm10","xmm11","xmm12","xmm13","xmm14","xmm15")


def failures(report,seal,records):
    # Reconstruct IDs directly from the serialized state graph, independently
    # of the request builder. Only genuinely different observations enter the ledger.
    actual={}
    seen=set()
    for key,first,second in records:
        require(key not in seen and first==second and 0<=first<1<<len(ORDER),
                "duplicate observation or poison-dependent difference")
        seen.add(key)
        if first:
            actual[key]=first
    predicted={}
    for name,b in report["bodies"].items():
        start=b["linked"]["start"]
        for pc,kind,state,parent,extent,wrong in b["cases"]:
            if not wrong:continue
            raw=f"{seal}\0{name}\0{pc}/{kind}/{state}/{parent}".encode()
            key=int.from_bytes(sha256(raw).digest()[:8],"little")
            require(key not in predicted and b["identity"] and name in report["defects"] and
                    pc-start in report["defects"][name]["pcs"],"unclassified failure")
            predicted[key]=(name,pc,pc-start,kind,state,parent,wrong)
    require(predicted and predicted.keys()==actual.keys(),"missing, displaced or extra wrong caller")
    rows=[]
    for key,(name,pc,offset,kind,state,parent,wanted) in predicted.items():
        observed=[field for i,field in enumerate(ORDER) if actual[key] & (1<<i)]
        require(set(wanted)==set(observed) and len(wanted)==len(observed),"different caller fields")
        rows.append(dict(id=f"{key:016x}",target=name,rva=pc,offset=offset,kind=kind,
                         state=state,parent=parent,expected=sorted(wanted),observed=sorted(observed),
                         mask=actual[key],passes=2))
    return sorted(rows,key=lambda row:row["id"])


def verify(folder,report,row,*,create=False,role="baseline"):
    with gzip.open(folder/"native.json.gz") as src:
        rows=failures(report,row["seal"],json.load(src))
    result=dict(role=role,mode=row["mode"],probe="distances",image_sha256=row["image_sha256"],
                case_sha256=row["seal"],native_sha256=digest(folder/"native.json.gz"),
                reason=report["prediction_reason"],failures=rows)
    path=folder/"differences.json"
    if create:
        require(not path.exists(),"reused W2 ledger")
        write(path,result)
    else:
        require(json.loads(path.read_bytes())==result,"different failure ledger")
    return rows
