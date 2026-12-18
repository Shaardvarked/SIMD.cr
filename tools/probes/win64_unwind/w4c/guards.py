"""Two supervised Windows guard calibrations. No public or direct SIMD calls."""
import json
import os
from pathlib import Path, PureWindowsPath as Win
import re
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
from cpu import validate as validate_cpu
from inventory import ROOT, decode, digest, encode, require
from w1a_binary import Image
from w1a_build import clean_env
from process_identity import creation_time

BOUNDARIES = ("start","end")
SOURCE = "tools/probes/win64_unwind/w4c/guards.cr"
SUPPORT = "spec/support/guard_page.cr"
BINARY = "guards.exe"


def _runtime(image):
    # Crystal copies the two dependencies alongside the executable. Keep
    # them in the per-build scratch directory and retain only their hashes.
    expected = json.loads((HERE/"w4_manifest.json").read_bytes())["guard_runtime"]
    require(set(expected)=={"gc.dll","iconv-2.dll"} and
            {p.name for p in image.parent.iterdir()}=={BINARY,*expected},
            "guard runtime file set")
    for name, signature in expected.items():
        library = image.parent/name
        require(library.is_file() and not library.is_symlink()
                and digest(library.read_bytes())==signature, "guard runtime drift "+name)
    return expected


def _sources():
    # Compile these exact LF bytes in an isolated source tree. The public
    # dispatch probe and library sources are deliberately outside this tree.
    return {s:(ROOT/s).read_bytes().replace(b"\r\n",b"\n") for s in (SOURCE,SUPPORT)}


def _compiler():
    profiles = json.loads((HERE/"w4_manifest.json").read_bytes())["profiles"]
    compiler, = {v["stack"]["crystal_sha256"] for v in profiles.values()}
    return compiler


def _command(compiler, image):
    return [str(compiler),"build",SOURCE,"--release","--no-debug","--link-flags","/Brepro","-o",str(image)]


def _build(image, sources):
    compiler = Path(shutil.which("crystal.exe")).resolve(strict=True)
    require(digest(compiler.read_bytes())==_compiler(),"unreviewed guard compiler")
    cmd = _command(compiler,image)
    # The compiler embeds cache paths. Reuse the recipe, never a prior cache.
    work = Path(os.environ["RUNNER_TEMP"]).resolve(strict=True)/"w4-guards"
    work.mkdir()
    try:
        for name,content in sources.items():
            path = work/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(content)
        env = dict(clean_env(),CRYSTAL_CACHE_DIR=str(work/"cache"))
        subprocess.run(cmd,cwd=work,env=env,check=True,timeout=600)
    finally:
        shutil.rmtree(work)
    return cmd


def commission(root):
    """Retain the guard image alone, without launching the fault controls."""
    root.mkdir()
    with TemporaryDirectory(prefix="w4-guard-runtime-") as tmp:
        image = Path(tmp)/BINARY
        _build(image,_sources())
        _runtime(image)
        shutil.copyfile(image,root/BINARY)


def _launch(image, boundary, nonce):
    args = [str(image),"--calibrate-"+boundary]
    env = dict(clean_env(),W4_PUBLIC_LAUNCH=nonce)
    with subprocess.Popen(args,cwd=image.parent,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,env=env) as proc:
        timeout = False
        try:
            stdout,stderr = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            timeout = True
            proc.kill()
            stdout,stderr = proc.communicate()
        return dict(command=args,pid=proc.pid,creation=creation_time(proc),exit=proc.returncode,
                    timeout=timeout,stdout=stdout.hex(),stderr=stderr.hex())


def _grade(row, image, boundary, nonce, cpu):
    require(set(row)=={"command","pid","creation","exit","timeout","stdout","stderr"} and
            row["command"]==[image,"--calibrate-"+boundary] and row["timeout"] is False and
            type(row["exit"]) is int and row["exit"]==86 and row["stderr"]=="","guard child status")
    require(type(row["pid"]) is int and 0<row["pid"]<2**32 and
            type(row["creation"]) is int and 0<row["creation"]<2**64,"guard child identity")
    vendor = struct.unpack("<3I",cpu["vendor"].encode("ascii"))
    raw = ",".join(map(str,[*vendor,cpu["signature"],*cpu["cpuid"]]))
    header = f"W4GUARD1\t{raw}\t-\tfalse\t{row['pid']}\t{row['creation']}\twin32\t{nonce}"
    stdout = bytes.fromhex(row["stdout"])
    require(stdout.hex()==row["stdout"],"noncanonical guard output")
    first, sep, content = stdout.partition(b"\n")
    eol = b"\r\n" if first.endswith(b"\r") else b"\n"
    require(first+sep==header.encode()+eol,"guard child header")
    hit = re.fullmatch(rb"CALIBRATE\t"+boundary.encode()+rb"\tread\t([1-9]\d{0,19})\t([1-9]\d{0,19})"+eol,
                       content)
    require(hit,"guard direction or access")
    edge,fault = map(int,hit.groups())
    require(edge<2**64 and edge%4096==0 and fault==edge-int(boundary=="start"),"guard fault address")
    return dict(boundary=boundary,access="read",edge=edge,fault=fault,exit=row["exit"],
                pid=row["pid"],creation=row["creation"],launch=nonce,platform="win32")


def _identity(cmd, binary, launches, cpu):
    return dict(schema="w4-guard-control-1",command=cmd,compiler=_compiler(),image=binary,
                runtime=json.loads((HERE/"w4_manifest.json").read_bytes())["guard_runtime"],
                sources={s:digest(b) for s,b in _sources().items()},launches=launches,
                cpu=cpu,mask=None,trace=False,boundaries=list(BOUNDARIES))


def run(root: Path, cpu: dict, *, expected_image=None):
    require(sys.platform=="win32","guard controls require Windows")
    validate_cpu(cpu)
    root = root.resolve()
    root.mkdir()
    with TemporaryDirectory(prefix="w4-guard-runtime-") as tmp:
        image = Path(tmp)/BINARY
        cmd = _build(image,_sources())
        binary = digest(Image(image).data)
        if expected_image is not None:
            require(binary==expected_image, "uncommissioned guard image")
        launches = [os.urandom(32).hex() for _ in BOUNDARIES]
        manifest = _identity(cmd,binary,launches,cpu)
        (root/"manifest.json").write_bytes(encode(manifest))
        shutil.copyfile(image, root/BINARY)
        for boundary,nonce in zip(BOUNDARIES,launches,strict=True):
            require(digest(image.read_bytes())==binary,"guard executable changed")
            _runtime(image)
            row = _launch(image,boundary,nonce)
            (root/(boundary+".json")).write_bytes(encode(row))
            _grade(row,str(image),boundary,nonce,cpu)
    return verify(root,cpu)


def verify(root: Path, cpu: dict):
    """Recheck archived output against the separately supplied CPU inventory."""
    validate_cpu(cpu)
    require(not root.is_symlink() and {p.name for p in root.iterdir()}==
            {BINARY,"manifest.json","start.json","end.json"} and
            all(p.is_file() and not p.is_symlink() and p.stat().st_size>0 for p in root.iterdir()),
            "guard file set")
    raw = (root/"manifest.json").read_bytes()
    data = decode(raw)
    cmd, launches = data["command"], data["launches"]
    compiler, image = Win(cmd[0]), Win(cmd[-1])
    require(compiler.is_absolute() and compiler.name.lower()=="crystal.exe" and
            image.is_absolute() and image.name==BINARY and cmd==_command(compiler,image),
            "guard build command")
    require(type(launches) is list and len(launches)==len(set(launches))==2 and
            all(re.fullmatch("[0-9a-f]{64}",n) for n in launches),"guard launch assignment")
    binary = digest(Image(root/BINARY).data)
    require(encode(_identity(cmd,binary,launches,cpu))==raw,"guard build identity")
    reports = []
    for boundary,nonce in zip(BOUNDARIES,launches,strict=True):
        row = decode((root/(boundary+".json")).read_bytes())
        reports.append(_grade(row,str(image),boundary,nonce,cpu))
    a,b = reports
    require(a["pid"]!=b["pid"] or a["creation"]<b["creation"],"reused guard process")
    return dict(manifest=digest(raw),image=binary,calibrations=reports)
