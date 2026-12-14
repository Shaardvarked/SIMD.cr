"""Independent read-back of Win64 test receipts. Never executes a measured program."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import w1b
from w1b_receipts import verify_matrix
import w1c
import w1c_frames
from w1a_binary import require
from w1a_build import digest, write

HERE=Path(__file__).resolve().parent


def unique(items):
    d=dict(items)
    require(len(d)==len(items),"duplicate JSON key")
    return d


def read(f):
    return json.loads(f.read_bytes(),object_pairs_hook=unique)


def payload(folder):
    return {p.relative_to(folder).as_posix():digest(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name!="files.json" and (p.suffix==".json" or p.name.endswith(".json.gz"))}


def index(folder):
    files=payload(folder)
    require(files and not (folder/"files.json").exists(),"empty or reused artifact")
    write(folder/"files.json",files)
    print("files_sha256="+digest(folder/"files.json"))


def unpack(archive,folder,expected,listing):
    require(digest(archive)==expected.removeprefix("sha256:"),"archive digest")
    folder.mkdir(parents=True,exist_ok=False)
    with ZipFile(archive) as z:
        names=[i.filename for i in z.infolist() if not i.is_dir()]
        require(len(names)==len(set(names)) and "files.json" in names,"duplicate or missing path")
        require(hashlib.sha256(z.read("files.json")).hexdigest()==listing,"file listing digest")
        listed=json.loads(z.read("files.json"),object_pairs_hook=unique)
        require(listed and set(names)==set(listed)|{"files.json"},"wrong payload paths")
        for n in names:
            p=PurePosixPath(n)
            require(p.parts and not p.is_absolute() and ".." not in p.parts and p.as_posix()==n
                    and "\\" not in n and ":" not in n and n.endswith((".json",".json.gz")),
                    "invalid payload path")
            raw=z.read(n)
            require(n=="files.json" or hashlib.sha256(raw).hexdigest()==listed[n],"file hash "+n)
            dest=folder/n
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open("xb") as fp:
                fp.write(raw)
    require(payload(folder)==listed,"extraction mismatch")


def inventory(summary,role,keys,binding):
    require(all(summary.get(k)==v for k,v in binding.items()),"wrong source, environment or role")
    flag={"strict":"--ci-default-gate","commission":"--commission"}[role]
    argv=summary["invocation"]
    require(flag in argv and "--native" in argv and
            not any(opt.startswith(("--probe","--report-only")) for opt in argv),"filtered invocation")
    require(summary["native"] is True and summary["status"]=="complete" and not summary["errors"]
            and summary["expected"]==keys and sorted(summary["rows"])==sorted(keys),"incomplete matrix")
    for k in keys:
        row=summary["rows"][k]
        require(not row["holds"] and not row["defects"] and row["mode"]+"/"+row["probe"]==k,
                "held or incorrect row "+k)


def strict(folder,role,job=None):
    schema,keys=w1c.requirements(role)
    bind=w1c.binding(role,job)
    summary=read(folder/"summary.json")
    inventory(summary,role,keys,bind)
    if role=="commission":
        require(bind["tree"]==schema["qualification_tree"],"wrong commissioning library")
    probes={p:tuple(v) for p,v in schema["probes"].items()}
    totals=verify_matrix(folder,summary,schema["roles"][role],probes)
    require(totals==summary["totals"] and totals["wrong_pcs"]==totals["late"]==0,"wrong totals")
    expected={"summary.json"}
    native=Counter()
    for key in keys:
        path=folder/key
        row=summary["rows"][key]
        mode,probe=key.split("/")
        inputs=read(path/"inputs.json")
        link=inputs["link"]
        require(link["helpers"]==2 and (link["crystal_objects"]>1)==mode.startswith("M")
                and link["options"]==(["/OPT:REF","/OPT:ICF"] if mode=="M3" else []),"wrong linker mode")
        cmd=inputs["command"]
        require(cmd[1]=="build" and cmd[2].replace("\\","/").endswith("/w1c_probe.cr")
                and cmd[3:cmd.index("--link-flags")]==["-Dw1b_"+probe,"--verbose",*w1b.MODES[mode]],
                "changed Crystal build command")
        with gzip.open(path/"cases.json.gz") as stream:
            detail=json.load(stream,object_pairs_hook=unique)
        require(set(detail["routes"])==set(w1b.contracts()["roots"][probe]) and
                {n for n,b in detail["bodies"].items() if b["identity"]}==w1b.expected(probe),
                "wrong kernel identities")
        w1b.check_routes(probe,mode,row["compiler"],detail["routes"],detail["bodies"])
        checked=w1c_frames.verify(path,detail,row)
        require(checked["passes"]==schema["poison_passes"] and
                sorted(checked["controls"])==sorted(schema["frame_control_masks"]),"control masks")
        for controls in checked["controls"].values():
            require({k:v["expected"] for k,v in controls.items()}==schema["controls"],"control requirements")
        native.update(checked["counts"])
        expected.update(key+"/"+f for f in ("cases.json.gz","native.json.gz","inputs.json","result.json","observer.json"))
        expected.add(key+"-observer/compile.json")
    require(native["instruction"]+native["post_call"]+native["noreturn"]==totals["cases"]
            and native["noreturn"] and native["adversarial"] and native["leaf"] and native["framed"],
            "incomplete native case coverage")
    if role=="commission":
        import w1c_abi as abi
        import w1c_public as public
        spec=schema["direct_abi"]
        require(list(abi.LAYOUTS)==list(public.LAYOUTS)==schema["execution_modes"] and
                list(public.MASKS)==schema["public_masks"] and len(abi.KERNELS)==spec["targets"] and
                len(abi.CONTROLS)==spec["controls"] and
                sum(n.startswith("unbalanced_") for n in abi.ENTRIES)==spec["guards"] and
                all(seq.count(seq[0])==spec["repeat_first"] for n,seq in abi.SEQUENCES.items()
                    if n.startswith("cosine_parts")),"unreviewed execution inventory")
        direct=abi.verify(folder/"abi")
        calls=public.verify(folder/"public")
        require(direct["revision"]==calls["revision"]==bind["source_sha"] and
                direct["run_id"]==calls["run_id"]==bind["run_id"] and
                direct["compiler"]==calls["compiler"]==summary["compiler"],"mixed execution run")
        expected.update(("abi/summary.json","public/summary.json"))
        for mode in schema["execution_modes"]:
            d=direct["modes"][mode]
            p=calls["modes"][mode]
            require(d["entries"]==spec["entries"] and set(abi.CONTROLS)<=d["controls"].keys()
                    and d["targets"]+len(d["held"])==spec["targets"],"missing ABI elements")
            require(abi.capabilities(d["machine"])==sum(1<<i for i,bit in
                    enumerate((public.AVX2,public.FMA,public.POPCNT,public.AVX512,public.VPOP))
                    if p["hardware"]&bit),"CPU exposure differs across harnesses")
            for component in ("abi","public"):
                inp=read(folder/component/mode/"inputs.json")
                require(inp["link"]["linker"]["sha256"]==read(folder/mode/"codegen/inputs.json")["link"]["linker"]["sha256"]
                        and PureWindowsPath(inp["commands"][-1][0])==PureWindowsPath(summary["compiler"]["path"]),
                        "mixed execution toolchain")
            expected.update("abi/"+mode+"/"+n for n in ("inputs.json","mapping.json","runs.json"))
            expected.update("public/"+mode+"/"+n for n in ("inputs.json","result.json","cases.json.gz",*p["files"]))
            native.update(direct_entries=d["executed"],direct_samples=d["samples"],
                          direct_unavailable=len(d["held"]),public_calls=p["calls"],public_processes=p["processes"])
    return validation(folder,role,bind,expected,dict(native))


def validation(folder,role,bind,expected,counts):
    hashes=payload(folder)
    hashes.pop("validation_receipt.json",None)
    require(set(hashes)==expected,"unexpected or missing evidence files: "+str(sorted(set(hashes)^expected)[:5]))
    return dict(**bind,expect_mode=role,validator_sha256=w1c.normalized(Path(__file__)),
                summary_sha256=hashes["summary.json"],checked_probe_receipt_hashes=hashes,
                counts=counts,verdict="pass")


def paired(requirements, assignments):
    """Combine predeclared role pairs on compatible hosts, never by case count."""
    seen=set()
    for host in assignments:
        scheduled=host["assigned"]
        require(scheduled and len(scheduled)==len(set(scheduled)),"empty or duplicate assignments")
        rows={}
        for record in host["rows"]:
            key=(record["role"],record["mode"],record["probe"],record["target"],
                 record["check_kind"],record["case_id"])
            require(key not in rows and key in requirements and record["pair_id"]==host["pair_id"],
                    "duplicate or foreign observation")
            rows[key]=record
            if key not in scheduled:
                require(record["status"]=="held_host_cap","unassigned positive observation")
        for key in scheduled:
            other=("candidate" if key[0]=="baseline" else "baseline",*key[1:])
            require(key not in seen,"duplicate assigned observation")
            require(key in rows and other in scheduled and other in rows
                    and key[0] in ("baseline","candidate"),"missing host pair")
            status,bits=requirements[key]
            require(status=="pass" or (status=="expected_fail" and key[0]=="baseline" and bits),
                    "invalid exception")
            require((rows[key]["status"],rows[key]["bits"])==(status,bits),"failed assigned row")
            seen.add(key)
    require(seen and seen==set(requirements),"missing required coverage")


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--expect",choices=["strict","commission"])
    parser.add_argument("--index",action="store_true")
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--digest")
    parser.add_argument("--listing")
    parser.add_argument("--job")
    args=parser.parse_args()
    d=args.folder
    if args.index:
        index(d)
        return
    require(args.expect,"missing expected role")
    if args.archive:
        require(args.job and args.digest and args.listing,"missing upstream binding")
        unpack(args.archive,d,args.digest,args.listing)
    target=d/"validation_receipt.json"
    if not args.archive:
        require(not target.exists() and not args.job,"stale or unexpected validator receipt")
    result=strict(d,args.expect,args.job)
    if args.archive:
        require(read(target)==result,"receipt mismatch")
    else:
        write(target,result)
    print(args.expect,"verified",result["counts"])


if __name__=="__main__":
    main()
