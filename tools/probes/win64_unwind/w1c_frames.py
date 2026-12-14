"""Bind W1b states to an in-image Win64 caller-recovery observer."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import struct
import subprocess

from w1a_binary import Image, require
from w1a_build import HERE, TARGET, clean_env, record, digest, verify_inputs, write
from w1b_graph import Graph, catalog
from w1b_frame import analyze, Frame, call_region
from w1b_image import Linked

REGS = ("rbx","rbp","rsi","rdi","r12","r13","r14","r15",*(f"xmm{x}" for x in range(6,16)))
FIELDS = ("rip","rsp",*REGS)
REQUEST = struct.Struct("<Q28I")
RESPONSE = struct.Struct("<QII")
HEADER = struct.Struct("<III")
ALL = (1<<18)-1
FIXTURES = ("leaf","simple","late","tail","all","home","fifth","outside")


def mask(names, order):
    require(len(names)==len(set(names)) and set(names)<=set(order), "unrecognized fields")
    return sum(1 << order.index(n) for n in names)


def compile_observer(directory):
    directory.mkdir(parents=True,exist_ok=False)
    objects, commands = [], []
    for src,obj in (("w1c_check.c","w1a_check.obj"), ("w1c_controls.s","controls.obj")):
        target = directory/obj
        cmd = ["clang","--target="+TARGET,"-c",str(HERE/src),"-o",str(target)]
        if src.endswith(".c"):
            cmd += ["-D_CRT_SECURE_NO_WARNINGS","-fms-runtime-lib=dll","-O1",
                    "-fno-stack-protector","-mno-avx","-Wall","-Werror"]
        subprocess.run(cmd,check=True,timeout=60,env=clean_env())
        objects.append(target)
        commands.append(cmd)
    write(directory/"compile.json",commands)
    return objects


def fixture_layout(receipt, control):
    index,sections = catalog([control])
    require(set(index)=={"w1c_"+n for n in FIXTURES}, "changed assembly fixture set")
    linked = Linked(receipt["image"]["path"],receipt["map"]["path"],sections,index)
    layouts = {}
    for name in FIXTURES:
        g = Graph(index["w1c_"+name])
        frame = Frame(g)
        layout = linked.verify(g,frame)
        if name in ("home","fifth","outside"):
            try:
                call_region(frame,56,32 if name=="home" else 40,g.start+9)
            except ValueError as err:
                require(name!="outside" and "live rbx save overwrite" in str(err), "unexpected home failure")
            else:
                require(name=="outside","missing home-area control")
        else:
            model = analyze(g,index)
            expected = {3:("rip","rsp","rsi")} if name=="late" else {}
            require(model["bad"]==expected, "wrong control prediction "+name)
        layouts[name]=layout
    return layouts


def controls():
    # These seeds and expected results are specified independently of the
    # compiler's unwind records and the driver's physical register helper.
    result = {}
    def put(label,name,off,depth,slots,dirty=(),extent=0,expected=0,perturb=0,swap=False):
        require(label not in result, "duplicate fixture name")
        result[label]=(name,off,depth,slots,dirty,extent,expected,perturb,swap)
    put("leaf","leaf",0,0,{})
    for name in ("simple","tail","late"):
        put(name+".body",name,1,8,{"rsi":8},["rsi"])
        put(name+".pop",name,2,8,{"rsi":8},["rsi"])
        put(name+".exit",name,3,0,{},expected=19 if name=="late" else 0)
    for name,dist,extent in (("home",40,32),("fifth",24,40),("outside",16,40)):
        put(name+".before",name,9,56,{"rbx":dist},["rbx"])
        put(name+".return",name,14,56,{"rbx":dist},["rbx"],extent,0 if name=="outside" else 4)
    slots = dict(zip(REGS,(8,16,24,32,40,48,56,64,232,216,200,184,168,152,136,120,104,88)))
    put("all.entry","all",0,0,{})
    put("all.partial","all",1,8,{"rbx":8},["rbx"])
    put("all.body","all",82,232,slots,REGS)
    put("all.teardown","all",153,64,dict(list(slots.items())[:8]),REGS[:8])
    put("all.swap","all",82,232,slots,REGS,expected=(1<<7)|(1<<8),swap=True)
    for i,field in enumerate(FIELDS):
        put("delta."+field,"all",82,232,slots,REGS,expected=1<<i,perturb=1<<i)
    return result


def prepare(directory, receipt, report, gate, control):
    image=Image(receipt["image"]["path"])
    fixtures=fixture_layout(receipt,control)
    ranges={}
    def include(rva,raw,code):
        key=(rva,int(code))
        require(raw and ranges.setdefault(key,raw)==raw, "conflicting live range")
    for item in gate["ranges"]:
        include(item["rva"],bytes.fromhex(item["hex"]),True)
    locations=[b["linked"] for group in ("bodies","helpers") for b in report[group].values()]
    for loc in [*locations,*fixtures.values()]:
        start,end,info = loc["start"],loc["end"],loc["unwind"]
        raw = image.read(start,end-start,code=True)
        require(hashlib.sha256(raw).hexdigest()==loc["code_sha256"],"unbound linked code")
        include(start,raw,True)
        if info:
            require(image.frames[start][:2]==(end,info), "wrong runtime range")
            pdata = image.frames[start][2]
            header=image.read(info,4)
            require(header[0]==1 and header[3]==0,"unsupported runtime metadata")
            include(info,image.read(info,4+4*((header[2]+1)//2)),False)
            include(pdata,image.read(pdata,12),False)
            loc["pdata"]=pdata
        for _,kind,name,rva in loc["references"]:
            if kind.startswith("constant"):
                size=int(kind[8:])
                if name.endswith("::COUNT_TAIL_MASK"):
                    # Compare the loader-relocated pointer relative to the module.
                    require(size==8,"invalid mask reference")
                    target=int.from_bytes(image.read(rva,size),"little")-image.base
                    include(rva,struct.pack("<Q",target),2)
                    lanes=32 if "AVX2" in name else 16
                    include(target,image.read(target,13+2*lanes),False)
                else:
                    include(rva,image.read(rva,size),False)
    # Table contents are immutable image data too.
    for b in report["bodies"].values():
        loc=b["linked"]
        tables=sorted(b["targets"].items(), key=lambda x:int(x[0]))
        targets=[r[3] for r in loc["references"] if r[1]=="dispatch"]
        for (_,entries),rva in zip(tables,targets,strict=True):
            include(rva,image.read(rva,len(entries)*4),False)
    report["fixtures"]=fixtures
    report["startup"]=gate
    binary=bytearray()
    for (rva,tag),raw in sorted(ranges.items()):
        binary+=HEADER.pack(tag,rva,len(raw))+raw
    report["live"]={"ranges":len(ranges),"sha256":hashlib.sha256(binary).hexdigest()}
    return len(ranges),binary


def save_offsets(b):
    result={}
    if b["frame"]:
        for op in b["frame"]["operations"]:
            if op["op"] in (0,4,5):
                name=("rax","rcx","rdx","rbx","rsp","rbp","rsi","rdi", "r8","r9","r10","r11","r12","r13","r14","r15")[op["info"]]
            elif op["op"] in (8,9):
                name="xmm"+str(op["info"])
            else:
                continue
            result[name]=op["offset"]
    require(result.keys()==b["saves"].keys(), "save metadata mismatch")
    return result


class Batch:
    def __init__(self, seal, *, fixtures=False):
        self.seal=seal
        self.fixtures=fixtures
        self.rows=bytearray()
        self.expected={}
        self.labels={}
        self.counts=Counter()
        self.room=512

    def append(self, prefix, loc, pc, depth, slots, dirty, extent, wanted, *, kind, perturb=0, swap=False):
        require(0<=depth<=7680 and 0<=extent<=depth and pc>=loc["start"] and pc<loc["end"],
                "case outside supported frame")
        require(set(dirty)<=slots.keys() and all(0 < s <= depth for s in slots.values()),
                "dirty or released save")
        # Reserve both directions, including a full repeated unwind, caller
        # home/stack arguments and the outer return address.
        self.room=max(self.room,depth+512)
        code=int.from_bytes(hashlib.sha256(prefix).digest()[:8],"little")
        require(code and code not in self.expected,"duplicate case ID")
        self.expected[code]=wanted
        self.counts[kind]+=1
        self.counts["framed" if loc["unwind"] else "leaf"]+=1
        self.rows+=REQUEST.pack(code,loc["start"],loc["end"],loc["unwind"] or 0,loc.get("pdata",0),
                                pc,depth,mask(dirty,REGS),extent,perturb,int(swap),
                                *(slots.get(n,0) for n in REGS))
        return code

    def check(self, records):
        require(len(records)==len(self.expected)>0, "missing or extra response")
        seen=set()
        for code,a,b in records:
            require(code in self.expected and code not in seen,"unknown or duplicate response ID")
            seen.add(code)
            want=self.expected[code]
            require((a,b)==(want,want),
                    f"wrong native fields for {self.labels.get(code,hex(code))}: {a:#x}/{b:#x}, expected {want:#x}")

    def execute(self,exe,sha,ranges,count,masked=False,archive=None):
        header=HEADER.pack(count,len(self.expected),(self.room+15)&~15)
        mode="--check-controls" if self.fixtures else "--check-frames"
        stream=b"W1C00001"+sha.encode("ascii")+header+ranges+self.rows
        run=subprocess.run([exe,mode],input=stream,capture_output=True,timeout=150,
                           env=clean_env("all" if masked else None),cwd=exe.parent)
        require(run.returncode==0 and not run.stderr,
                f"{mode} exited {run.returncode}: {run.stderr[:400]!r}")
        require(run.stdout[:12]==header and len(run.stdout)==12+16*len(self.expected),
                "incomplete or inconsistent live response")
        records=list(RESPONSE.iter_unpack(run.stdout[12:]))
        if archive is not None:
            # Keep the original observations even when prediction and OS disagree.
            with gzip.GzipFile(str(archive),"wb",compresslevel=4,mtime=0) as stream:
                stream.write(json.dumps(records,separators=(",",":")).encode())
        self.check(records)
        return records


def batches(report,seal):
    real,fixture=Batch(seal),Batch(seal,fixtures=True)
    for name,b in sorted(report["bodies"].items()):
        loc=b["linked"]
        start=loc["start"]
        offsets=save_offsets(b)
        origin=(seal+"\0"+name+"\0").encode()
        pro=b["frame"]["prologue"] if b["frame"] else 0
        challenge=False
        for pc,kind,sid,parent,extent,wrong in b["cases"]:
            depth,dirty,*_=b["states"][sid]
            slots={n:-s for n,s in b["saves"].items() if offsets[n]<=pc-start and -s<=depth}
            prefix=origin+f"{pc}/{kind}/{sid}/{parent}".encode()
            real.append(prefix,loc,pc,depth,slots,dirty,extent,mask(wrong,FIELDS),kind=kind)
            if not challenge and slots and pc==start+pro and kind=="instruction":
                real.append(prefix+b"/all-saves",loc,pc,depth,slots,list(slots),0,0,kind="adversarial")
                challenge=True
        require(challenge==bool(offsets),"missing body save challenge")
    for label,(name,off,depth,slots,dirty,extent,wanted,perturb,swap) in controls().items():
        loc=report["fixtures"][name]
        key=fixture.append((seal+"/fixture/"+label).encode(),loc,loc["start"]+off,depth,slots,dirty,
                           extent,wanted,kind="control",perturb=perturb,swap=swap)
        fixture.labels[key]=label
    return real,fixture


def run(directory,receipt,report,seal,number,raw):
    exe=Path(receipt["image"]["path"])
    sha=report["image_sha256"]
    require(sha==receipt["image"]["sha256"] and digest(directory/"cases.json.gz")==seal,
            "image or seal changed")
    verify_inputs(receipt)
    real,fixture=batches(report,seal)
    require(report["live"]==dict(ranges=number,sha256=hashlib.sha256(raw).hexdigest()),"live seal")
    results={}
    for key,masked in (("clear",False),("all",True)):
        controls_seen=fixture.execute(exe,sha,raw,number,masked)
        results[key]={fixture.labels[code]:dict(id=code,expected=fixture.expected[code],observed=[a,b],
                                                 status="pass") for code,a,b in controls_seen}
    target=directory/"native.json.gz"
    real.execute(exe,sha,raw,number,archive=target)
    verify_inputs(receipt)
    result=dict(image_sha256=sha,case_sha256=seal,native_sha256=digest(target),
                live=report["live"],controls=results,counts=dict(real.counts),passes=2)
    write(directory/"observer.json",result)
    return result


def verify(directory,report,row):
    result=json.loads((directory/"observer.json").read_bytes())
    archive=directory/"native.json.gz"
    require(result["image_sha256"]==row["image_sha256"] and result["case_sha256"]==row["seal"]
            and result["native_sha256"]==digest(archive) and result["live"]==report["live"]
            and result["passes"]==2,"unbound native receipt")
    real,fixture=batches(report,row["seal"])
    require(result["counts"]==dict(real.counts),"wrong native counts")
    require(set(result["controls"])=={"clear","all"},"missing startup mask")
    for entries in result["controls"].values():
        require(set(entries)==set(controls()),"missing control")
        for code,name in fixture.labels.items():
            want=fixture.expected[code]
            require(entries[name]==dict(id=code,expected=want,observed=[want,want],status="pass"),
                    "wrong control receipt "+name)
    with gzip.open(archive) as stream:
        real.check(json.load(stream))
    return result
