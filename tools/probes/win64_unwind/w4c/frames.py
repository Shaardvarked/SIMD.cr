"""Observe only the synthetic Win64 frames in a dedicated C executable."""
import os
import re
import struct
from pathlib import Path, PureWindowsPath
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "w4b")]
from inventory import decode, digest, encode, require
from w1a_binary import Image
from w1a_build import clean_env
from recovery_wire import check_packet, check_response, wire
from w1c_frames import FIELDS
from process_identity import creation_time

IDENTITY = struct.Struct("<IIQ64s")

UNITS = {
    "observer.obj": "w4c/observer.c",
    "w1a_check.obj": "w1c_check.c",
    "w1c_controls.obj": "w1c_controls.s",
    "abi_shim.obj": "w4b/abi_shim.s",
    "calibration.obj": "w4b/calibration.s",
}
PRODUCTS = (*UNITS, "observer.exe", "observer.map")
MASKS = {"plain": None, "masked": "all"}
CASES = {"calibration": 290, "legacy": 41}
INVOCATION = ["observer.exe", "--check-controls"]


def build_plan(base):
    commands = []
    for obj, source in UNITS.items():
        command = ["clang.exe", "--target=x86_64-pc-windows-msvc", "-c", str(base/source), "-o", obj]
        if source.endswith(".c"):
            command += ["-D_CRT_SECURE_NO_WARNINGS", "-fms-runtime-lib=dll", "-O1",
                        "-fno-stack-protector", "-mno-avx", "-Wall", "-Werror"]
        commands.append(command)
    commands.append(["link.exe", "/NOLOGO", "/MACHINE:X64", "/SUBSYSTEM:CONSOLE",
                     "/DYNAMICBASE", "/NXCOMPAT", "/OPT:NOREF", "/OPT:NOICF", "/INCREMENTAL:NO",
                     "/MAP:observer.map", "/OUT:observer.exe", *UNITS, "bcrypt.lib", "kernel32.lib"])
    return commands


def predict(root):
    from calibration import predict as derive
    proof, batches = derive(root)
    require(set(batches)==set(CASES), "frame assignments")
    image = Image(root/"observer.exe")
    requests = {}
    for name, batch in batches.items():
        require(batch.fixtures and len(batch.expected)==CASES[name], "incomplete frame controls")
        if name=="legacy":
            isolated = {batch.labels[k]: v for k,v in batch.expected.items()
                        if batch.labels[k].startswith("delta.")}
            require(isolated == {"delta."+field:1<<i for i,field in enumerate(FIELDS)}
                    and len(isolated)==20, "incomplete isolated controls")
        packet = wire(proof, batch, image)
        check_packet(packet, proof, batch, image)
        requests[name] = packet
    return proof, batches, requests


def assignment(root, base, proof, batches, requests, launches):
    require(set(launches)==set(CASES) and all(set(v)==set(MASKS) for v in launches.values()),
            "incorrect frame variant list")
    ids = [v for variants in launches.values() for v in variants.values()]
    require(len(set(ids))==len(ids) and all(re.fullmatch("[0-9a-f]{64}",v) for v in ids),
            "invalid frame launch identifiers")
    sources = {name:digest((HERE.parent/name).read_bytes().replace(b"\r\n",b"\n"))
               for name in (*UNITS.values(),"w1_image.h")}
    return dict(schema="w4-standalone-frames-2",launches=launches,commands=build_plan(base),sources=sources,
                products={name:digest((root/name).read_bytes()) for name in PRODUCTS},
                argv=INVOCATION, masks=MASKS, proof=digest(encode(proof)),
                requests={n:digest(raw) for n,raw in requests.items()},
                expected={n:[[key, v, v] for key,v in batch.expected.items()]
                          for n,batch in batches.items()})


def run(root):
    require(sys.platform=="win32" and not root.exists(), "expected fresh Windows frame directory")
    root.mkdir()
    base = HERE.parent
    for command in build_plan(base):
        subprocess.run(command, cwd=root, env=clean_env(), check=True, timeout=90)
    proof, batches, requests = predict(root)
    launches = {name:{v:os.urandom(32).hex() for v in MASKS} for name in CASES}
    plan = assignment(root, base, proof, batches, requests, launches)
    (root/"predictions.json").write_bytes(encode(proof))
    for name, payload in requests.items():
        (root/(name+".bin")).write_bytes(payload)
    (root/"plan.json").write_bytes(encode(plan))
    print("Standalone frame plan", digest(encode(plan)), flush=True)
    exe = root/"observer.exe"
    for name in CASES:
        packet = requests[name]
        for variant, mask in MASKS.items():
            require(digest(exe.read_bytes())==proof["image"], "observer changed before launch")
            env = dict(clean_env(mask),W4_FRAME_LAUNCH=launches[name][variant])
            proc = subprocess.Popen([str(exe), *INVOCATION[1:]], cwd=root, env=env,
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                stdout, stderr = proc.communicate(packet,timeout=150)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise
            result = dict(assignment=digest(encode(plan)),group=name,variant=variant,
                          pid=proc.pid,creation=creation_time(proc),exit=proc.returncode,out=stdout.hex(),err=stderr.hex())
            (root/(name+"-"+variant+".json")).write_bytes(encode(result))
            grade(result,plan,proof,batches[name],name,variant)
    return verify(root)


def grade(result, plan, proof, batch, name, variant):
    pid = result["pid"]
    require(type(pid) is int and 0<pid<2**32, "invalid observer process")
    created = result["creation"]
    require(type(created) is int and 0<created<2**64, "invalid observer creation time")
    out = bytes.fromhex(result["out"])
    header = IDENTITY.pack(pid, int(MASKS[variant]=="all"), created, plan["launches"][name][variant].encode())
    require(out.startswith(header), "frame launch, mask or process mismatch")
    expected = dict(assignment=digest(encode(plan)),group=name,variant=variant,pid=pid,creation=created,
                    exit=0,out=out.hex(),err="")
    require(encode(result)==encode(expected), "wrong observer identity, status or diagnostic")
    check_response(proof,batch,out[IDENTITY.size:])


def verify(root):
    names = {*PRODUCTS, "predictions.json", "plan.json", *(n+".bin" for n in CASES),
             *(n+"-"+m+".json" for n in CASES for m in MASKS)}
    require({p.name for p in root.iterdir()}==names and
            all(p.is_file() and not p.is_symlink() for p in root.iterdir()), "observer file set")
    proof, batches, requests = predict(root)
    recorded = decode((root/"plan.json").read_bytes())
    base = PureWindowsPath(recorded["commands"][0][3]).parents[1]
    require(base.is_absolute() and ".." not in base.parts and
            base.parts[-3:]==("tools","probes","win64_unwind"), "wrong observer source")
    plan = assignment(root,base,proof,batches,requests,recorded["launches"])
    require(encode(recorded)==encode(plan) and (root/"predictions.json").read_bytes()==encode(proof),
            "observer plan drift")
    processes = {}
    for name in CASES:
        payload = requests[name]
        require((root/(name+".bin")).read_bytes()==payload, "changed observer request")
        for variant in MASKS:
            data = (root/(name+"-"+variant+".json")).read_bytes()
            result = decode(data)
            grade(result,plan,proof,batches[name],name,variant)
            require(result["creation"]>processes.get(result["pid"],0), "reused observer process")
            processes[result["pid"]] = result["creation"]
    return dict(plan=digest(encode(plan)),image=proof["image"],states=CASES,masks=list(MASKS),
                seeds=2,isolated_fields=20,launches=len(CASES)*len(MASKS))
