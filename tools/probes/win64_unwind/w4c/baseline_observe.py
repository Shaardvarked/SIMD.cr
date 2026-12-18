"""Supervise sealed W4 frame, initialized-image and direct ABI launches."""
from collections import Counter
import gzip
import os
from pathlib import Path
import re
import secrets
import shutil
from struct import Struct
import subprocess
import sys
import zlib

sys.path.insert(0,str(Path(__file__).resolve().parent))
import baseline_abi as abi
import live_image
from inventory import decode, digest, encode, require
from process_identity import creation_time
from recovery_plan import load_batches, save
from recovery_wire import check_response
from w1a_build import clean_env

IDENTITY = Struct("<IIQQ64s")
LIMIT = 96*1024**2
FLAGS = {1:"--check-controls", 2:"--check-frames", 3:"--check-initialization", 4:"--check-direct"}


def program(root, mode, row, gate_b, scope, assignment):
    proof,batches = load_batches(root,row)
    require(proof["assignment"] == digest(encode(assignment)) and mode == proof["mode"] and
            proof["image"] == proof["runtime"]["image"], "launch assignment drift")
    runtime = proof["runtime"]
    words = {m:(raw,active) for m,raw,active in assignment["features"]}

    def child(key, phase, mask, trace, packet, detail=None):
        raw,effective = words[mask]
        return (dict(key=key, phase=phase, mode=mode, seal=row["seal"], mask=mask, trace=trace,
                     image=row["image"], raw=raw, effective=effective, request=digest(packet)),
                packet, proof, detail)

    for name in ("legacy","calibration"):
        for mask in (None,"all"):
            yield child(name+("-masked" if mask else ""),1,mask,False,(root/(name+".bin")).read_bytes(),
                        batches[name])
    for trace in (False,True):
        yield child("trace" if trace else "plain",3,None,trace,live_image.request(runtime,trace))
    yield child("recovery",2,None,False,(root/"recovery.bin").read_bytes(),batches["recovery"])
    data = abi.inputs(gate_b,mode)
    init = live_image.request(runtime)
    for key,mask,prefix,cases,seed in abi.groups(data,scope,proof,assignment):
        yield child(key,4,mask,False,init+abi.payload(prefix,cases),(cases,seed))


def prepare(root, modes, gate_b, scopes, assignment):
    result = {}
    for mode,row in modes.items():
        launches = [desc for desc,*_ in program(root/mode,mode,row,gate_b,scopes[mode],assignment)]
        require(len({d["key"] for d in launches}) == len(launches), "duplicate launch")
        result[mode] = launches
    return result


def launch(exe, root, child, token, packet, args, variable, timeout):
    require(sys.platform == "win32" and digest(exe.read_bytes()) == child["image"], "native observer drift")
    env = clean_env(child["mask"])
    env[variable] = token
    if child["trace"]:
        env["SIMD_TRACE_DISPATCH"] = "1"
    cmd = [str(exe.resolve()), *args]
    root.mkdir()
    with subprocess.Popen(cmd, cwd=exe.parent, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            raw,err = proc.communicate(packet,timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            raw,err = proc.communicate()
            (root/"timeout.bin").write_bytes(raw)
            (root/"error.bin").write_bytes(err)
            raise
        record = dict(pid=proc.pid, created=creation_time(proc), token=token, status=proc.returncode,
                      output=digest(raw), error=digest(err))
    (root/"process.json").write_bytes(encode(record))
    (root/"stream.gz").write_bytes(gzip.compress(raw,compresslevel=1,mtime=0))
    if err:
        (root/"error.bin").write_bytes(err)
    require(not proc.returncode and not err and digest(exe.read_bytes()) == child["image"],
            f"observer {child['key']} failed, exit {proc.returncode}")


def read(folder):
    require(folder.is_dir() and not folder.is_symlink() and
            {p.name for p in folder.iterdir()} == {"process.json","stream.gz"} and
            all(p.is_file() and not p.is_symlink() for p in folder.iterdir()), "observer files")
    path = folder/"stream.gz"
    require(path.stat().st_size <= LIMIT, "oversize response")
    reader = zlib.decompressobj(31)
    raw = reader.decompress(path.read_bytes(),LIMIT+1)
    require(reader.eof and not reader.unused_data and len(raw) <= LIMIT, "trailing or short stream")
    return decode((folder/"process.json").read_bytes()),raw


def grade(child,token,record,raw,proof,detail,*,host_mask=None):
    require(len(raw) >= IDENTITY.size, "short process record")
    pid,phase,created,base,echo = IDENTITY.unpack_from(raw)
    require(phase == child["phase"] and pid and created and base and not base%65536 and
            base < 2**64-proof["runtime"]["size"] and echo == token.encode("ascii") and
            encode(record) == encode(dict(pid=pid,created=created,token=token,status=0,
                                         output=digest(raw),error=digest(b""))), "process binding")
    data = raw[IDENTITY.size:]
    if phase in (1,2):
        check_response(proof,detail,data)
        return dict(rows=len(detail.expected), wrong=sum(v != 0 for v in detail.expected.values()))
    n = live_image.REPLY.size
    require(len(data) >= 2*n, "missing runtime sample")
    live = live_image.check(proof["runtime"],data[:n],data[-n:],base=base,
                            traced=child["trace"],raw=child["raw"],effective=child["effective"])
    if phase == 3:
        require(len(data) == 2*n, "trailing initializer data")
        # Remove process-local addresses after live_image.check has validated them.
        tables = [{name:v["sha256"] for name,v in live[phase]["tables"].items()}
                  for phase in ("post_init","post_batch")]
        return dict(initialization=digest(encode([child["trace"],tables])))
    require(phase == 4 and not child["trace"], "unexpected direct role")
    return dict(runtime=digest(encode(live)),**abi.grade(data[n:-n],*detail,host_mask=host_mask))


def _launches(path,programs,preflight,collect,challenge=None):
    if challenge is not None:
        require(re.fullmatch("[0-9a-f]{64}",challenge), "invalid published launch challenge")
        challenges = {m:[digest(encode([challenge,preflight,m,j])) for j in range(len(group))]
                      for m,group in programs.items()}
    elif collect:
        challenges = {m:[secrets.token_hex(32) for _ in group] for m,group in programs.items()}
    else:
        challenges = decode(path.read_bytes())["challenges"]
    flat = [v for group in challenges.values() for v in group]
    require(set(challenges) == set(programs) and all(
        len(group) == len(challenges[m]) for m,group in programs.items())
        and len(flat) == len(set(flat)) and all(re.fullmatch("[0-9a-f]{64}",v) for v in flat),
        "launch challenge inventory")
    serialized = encode(dict(preflight=preflight,programs=programs,challenges=challenges))
    seal = save(path,serialized,not collect)
    if collect and challenge is None:
        with open(os.environ["GITHUB_OUTPUT"],"a",encoding="utf-8") as f:
            print("baseline_launches="+seal,file=f)
    return seal,challenges


def observe(out, prepared, plan, gate_b, scopes, assignment, *, host_mask, runtime=None, layouts=None,
            diagnostics=None, challenge=None, pids=None):
    """The native caller supplies only the private runtime of this job's fresh build."""
    collect = runtime is not None
    programs = plan["programs"]
    if collect:
        out.mkdir()
    require(out.is_dir() and not out.is_symlink(), "observer directory")
    seal,challenges = _launches(out/"launches.json",programs,digest(encode(plan)),collect,challenge)
    last, results = {} if pids is None else pids, {}
    def check_runtime():
        if collect:
            for name,sha in plan["public"]["runtime"].items():
                path = runtime/name
                require(not path.is_symlink() and digest(path.read_bytes()) == sha, "runtime changed "+name)

    for mode,row in plan["images"]["modes"].items():
        check_runtime()
        folder = out/mode
        if collect:
            folder.mkdir()
            exe = runtime/(mode+".exe")
            require(not exe.exists() and not exe.is_symlink(), "unexpected runtime member")
            shutil.copyfile(layouts/"startup"/mode/"probe.exe",exe)
        require(folder.is_dir() and not folder.is_symlink(), "observer mode directory")
        actual = program(prepared/mode,mode,row,gate_b,scopes[mode],assignment)
        summary = Counter()
        for (child,packet,proof,detail), expected, nonce in zip(
                actual, programs[mode], challenges[mode], strict=True):
            require(encode(child) == encode(expected), "launch no longer matches preflight")
            token = digest(encode([seal,child,nonce]))
            root = folder/child["key"]
            if collect:
                args = [FLAGS[child["phase"]]]
                if child["phase"] >= 3:
                    args.append(child["image"])
                launch(exe,root,child,token,packet,args,"W4_BASELINE_LAUNCH",180)
            record,raw = read(root)
            checked = grade(child,token,record,raw,proof,detail,host_mask=host_mask)
            if diagnostics is not None and child["phase"] >= 3:
                diagnostics.child(mode,child,checked)
            require(record["created"] > last.get(record["pid"],0), "reused observer process")
            last[record["pid"]] = record["created"]
            summary.update(calls=checked.get("calls",0), launches=1)
            if child["phase"] == 2:
                summary.update(checked)
        require({p.name for p in folder.iterdir()} == {d["key"] for d in programs[mode]},
                "observer membership")
        if collect and challenge is not None:
            require(not exe.is_symlink() and digest(exe.read_bytes()) == row["image"],
                    "startup runtime changed during entry")
            exe.unlink()
        check_runtime()
        results[mode] = dict(summary)
    require({p.name for p in out.iterdir()} == set(programs)|{"launches.json"} and
            digest((out/"launches.json").read_bytes()) == seal, "observer archive")
    return dict(modes=results,seal=seal,qualification_credit=False)
