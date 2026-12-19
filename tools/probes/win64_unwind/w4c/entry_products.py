"""R9 full product set, fresh H1 work sites and private runtime staging."""
import gzip
from pathlib import Path
import shutil

import iced_x86 as ix

import commission_observers
import controls
import entry_scope
import guards
import inventory as inv
from inventory import decode, digest, encode, require
import path_plan
import public_process
import supplement_build as images
import supplement_inputs
from w1a_binary import Image

REFERENCE = "8b3dc4f0a2a9e41736331f40c6cd911ba55c58eafd80374da904bd28051c4645"
FILE = Path(__file__).with_name("entry-products.json")
FAMILIES = ("public","values")


def reference():
    raw = FILE.read_bytes()
    require(digest(raw)==REFERENCE,"entry product reference")
    ref = decode(raw)
    require(ref["source"]==inv.SOURCE and ref["scope_members"]==entry_scope.MEMBERS and
            ref["qualification_credit"] is ref["execution_authorized"] is False and
            all(controls.sha(FILE.parent/name)==value for name,value in ref["fixtures"].items()),
            "entry input fixture drift")
    return ref


def build(folder, record, pins, *, side=None):
    folder.mkdir()
    commission_observers.build(folder,record,pins,side=side)
    public_process.commission(folder/"observers",record,side=side)
    (folder/"guard").mkdir()
    shutil.copyfile(folder.parent/"controls/guards"/guards.BINARY,folder/"guard"/guards.BINARY)


def check_products(folder, ref):
    members = images.members(folder)
    short = {k:v for k,v in members.items() if k.startswith(("paths/","status/"))}
    require(len(members)==78 and digest(encode(members))==ref["build_products"] and
            digest(encode(short))==ref["supplemental"], "changed entry products")


def verify(folder, ref, pins, *, trial=None):
    check_products(folder,ref)
    report = commission_observers.inspect_build(folder,trial=trial)
    require(report["observer_images"]==ref["all_images"] and
            controls.sha(folder.parent/"controls/guards"/guards.BINARY)==ref["all_images"]["guard/S1"],
            "uncommissioned observer or guard control")
    modes = images.observer_proofs(folder,report,ref,pins)
    for name in ref["all_images"]:
        role,mode = name.split("/")
        if role not in (*FAMILIES,"guard"):
            continue
        exe = (folder/"guard"/guards.BINARY if role=="guard" else
               folder/"observers"/role/mode/public_process.EXE)
        names = images._imports(exe)
        system = images.SYSTEM if mode in ("S1","S2") else images.SYSTEM|{"shell32.dll","ole32.dll"}
        require(names==system|pins["guard_runtime"].keys(),"entry observer dependencies "+name)
        modes[mode]["imports"][role] = sorted(names)
    check_products(folder,ref)
    return dict(reference=digest(encode(ref)),products=ref["build_products"],commission=digest(encode(report)),
                modes=modes,runtime=images.runtime("marked",pins))


def _work(mode, bound, proof, pe, expected):
    """Resolve frozen PCs against this image. The reference hashes omit relocated call operands."""
    bodies = {v["key"]:v for v in proof["objects"].values()}
    require(len(bodies)==len(proof["objects"]) and proof["mode"]==mode,"ambiguous work identity")
    texts,addresses = {},set()
    for name,kernel in bound["kernels"].items():
        body = bodies[kernel["object"]]
        delegates = {i:k for k,i in kernel["delegates"].items()}
        exits,edges = set(),set()
        for i,row in bound["sites"].items():
            if row["name"]!=name:
                continue
            ins,_ = path_plan._instruction(body,row["pc"],pe)
            addresses.add(ins.ip)
            phase = row["phase"]
            if i==kernel["return"]:
                require(phase=="return" and ins.mnemonic==ix.Mnemonic.RET,"work terminal")
                exits.add(ins.ip)
            elif i in delegates:
                target = bodies[bound["kernels"][delegates[i]]["object"]]
                require(ins.near_branch_target==target["linked"]["start"] and
                        ((ins.is_jmp_short_or_near and phase=="delegate-tails") or
                         (ins.is_call_near and phase=="delegate-calls")), "work transfer")
                edges.add(i)
                if ins.is_jmp_short_or_near:
                    exits.add(ins.ip)
            else:
                texts[str(i)] = "call" if ins.is_call_near else str(ins)
        require(edges==delegates.keys() and exits==set(body["exits"]),"missing work edge or exit")
    require(len(addresses)==len(bound["sites"]) and digest(encode(texts))==expected,
            "changed work instructions")


def bind_paths(root, ref):
    """Use only the original site descriptors. Never inherit a previous observation."""
    _,bounds = supplement_inputs.load()
    return check_work(root,ref,bounds)


def check_work(root, ref, bounds):
    """Check transfers, exits and all marker instructions against the current startup images."""
    require(bounds.keys()==ref["work"].keys()==set(controls.MODES), "work mode set")
    for mode,bound in bounds.items():
        path = root/"controls/layouts/startup"/mode/"probe.exe"
        proof = decode(gzip.decompress((root/"sealed"/mode/"startup.json.gz").read_bytes()))
        source = proof["pilot"]["source"] if "pilot" in proof else inv.SOURCE
        require(source==ref["source"] and proof["role"]=="startup" and
                proof["image"]==controls.sha(path),"work image identity")
        _work(mode,bound,proof,Image(path),ref["work"][mode])
    return bounds


def _baseline_files(ref, pins):
    for name,value in pins["guard_runtime"].items():
        yield "runtime/"+name,name,value
    for family in FAMILIES:
        for mode in controls.MODES:
            prefix = f"{family}/{mode}"
            yield prefix+"/"+public_process.EXE,None,ref["all_images"][prefix]
            for name,value in pins["guard_runtime"].items():
                yield prefix+"/"+name,name,value


def check_stage(root, ref, pins):
    expected = {key:sha for key,_,sha in _baseline_files(ref,pins)}
    require(images.members(root/"baseline")==expected,"changed H1 observer runtime")
    images.check_stage(root/"supplement",ref,pins)
    require({p.name for p in root.iterdir()}=={"baseline","supplement"},"entry runtime members")


def stage(folder, root, distribution, ref, pins):
    check_products(folder,ref)
    root.mkdir()
    images.stage_observers(folder,root/"supplement",distribution,ref,pins)
    for key,dll,sha in _baseline_files(ref,pins):
        src = distribution/dll if dll else folder/"observers"/key
        require(src.is_file() and not src.is_symlink() and controls.sha(src)==sha,"unreviewed "+key)
        dest = root/"baseline"/key
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
    check_stage(root,ref,pins)
