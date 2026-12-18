"""Single-use public children and exact replay of the preassigned observer streams."""
from pathlib import PureWindowsPath
import gzip
import os
import re
import subprocess
import sys

from inventory import decode, digest, encode, require
from process_identity import creation_time
from public_observer import evaluate
from w1a_build import clean_env


def _challenge(seal, mode, image, index, spec):
    return digest(encode([seal, mode, image, index, spec]))


def _launch(exe, spec, challenge, packet):
    require(sys.platform == "win32", "public observation requires Windows")
    env = dict(clean_env(spec["mask"]), W4_PUBLIC_LAUNCH=challenge)
    if spec["trace"]:
        env["SIMD_TRACE_DISPATCH"] = "1"
    cmd = [str(exe), *spec["arguments"]]
    with subprocess.Popen(cmd, cwd=exe.parent, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        timeout = False
        try:
            stdout, stderr = child.communicate(packet, timeout=300)
        except subprocess.TimeoutExpired:
            timeout = True
            child.kill()
            stdout, stderr = child.communicate()
        receipt = dict(command=cmd, stdin=digest(packet), pid=child.pid, creation=creation_time(child),
                       status=child.returncode, timeout=timeout, stdout=digest(stdout), stderr=stderr.hex())
    return receipt, stdout


def _text(data):
    if b"\r" in data:
        require(b"\r" not in data.replace(b"\r\n", b"") and b"\n" not in data.replace(b"\r\n", b""),
                "inconsistent public line endings")
        data = data.replace(b"\r\n", b"\n")
    return data.decode("ascii")


def _grade(receipt, stdout, *, command, packet, spec, table, cases, challenge, cpu):
    require(set(receipt) == {"command","stdin","pid","creation","status","timeout","stdout","stderr"}
            and receipt["command"] == command and receipt["stdin"] == digest(packet)
            and receipt["timeout"] is False and receipt["stdout"] == digest(stdout),
            "public child receipt")
    err = bytes.fromhex(receipt["stderr"])
    require(receipt["stderr"] == err.hex(), "public stderr encoding")
    request = spec["kind"], spec["mask"], spec["trace"]
    row = evaluate(table, cases, request, _text(stdout), _text(err), cpu=cpu, pid=receipt["pid"],
                   status=receipt["status"], creation=receipt["creation"], launch=challenge)
    require(row["records"] == spec["records"], "public child record count")
    return row


def _seal(out, layout, prepared, challenge=None):
    path = out/"prelaunch.json"
    if prepared is not None:
        nonce = os.urandom(32).hex() if challenge is None else challenge
        path.write_bytes(encode(dict(layout=layout, root=str(prepared), nonce=nonce)))
    raw = path.read_bytes()
    record = decode(raw)
    require(set(record) == {"layout","root","nonce"} and record["layout"] == layout
            and (challenge is None or record["nonce"] == challenge)
            and re.fullmatch("[a-f0-9]{64}",record["nonce"]), "public prelaunch seal")
    root = PureWindowsPath(record["root"])
    require(root.is_absolute() and str(root) == record["root"] and ".." not in root.parts,
            "public capture path")
    return digest(raw), root


def _read_output(path):
    limit = 16*1024*1024
    require(path.stat().st_size <= limit, "oversized public archive")
    with gzip.open(path, "rb") as stream:
        raw = stream.read(limit+1)
    require(len(raw) <= limit, "oversized public stdout")
    return raw


def _matches(exe,image):
    return exe.is_file() and not exe.is_symlink() and digest(exe.read_bytes()) == image


def execute(out, layout, assignment, table, cpu, cases, stream, *, prepared=None, diagnostics=None,
            challenge=None, pids=None):
    capture = prepared is not None
    require(digest(stream) == assignment["stdin"] and digest(encode(assignment)) == layout["assignment"],
            "public input stream")
    seal, root = _seal(out, layout, prepared, challenge)
    processes, rows = {} if pids is None else pids, {}
    for mode, plan in assignment["modes"].items():
        folder = out/mode
        if capture:
            folder.mkdir()
        expected = set()
        image = layout["images"][mode]
        rows[mode] = []
        for index, spec in enumerate(plan["launches"]):
            packet = stream if spec["kind"] == "matrix" else b""
            token = _challenge(seal, mode, image, index, spec)
            name = f"{index:02d}-{spec['kind']}"
            info, data = folder/(name+".json"), folder/(name+".gz")
            expected.update((info.name, data.name))
            if capture:
                exe = prepared/mode/"public.exe"
                require(_matches(exe,image), "public image changed before launch")
                receipt, raw = _launch(exe, spec, token, packet)
                unchanged = _matches(exe,image)
                info.write_bytes(encode(receipt))
                data.write_bytes(gzip.compress(raw, compresslevel=4, mtime=0))
            else:
                receipt, raw = decode(info.read_bytes()), _read_output(data)
            command = [str(root/mode/"public.exe"), *spec["arguments"]]
            row = _grade(receipt, raw, command=command, packet=packet, spec=spec, table=table,
                         cases=cases, challenge=token, cpu=cpu)
            if diagnostics is not None:
                diagnostics.public(mode,spec,row,_text(raw).partition("\n")[2],table)
            if capture:
                require(unchanged, "public image changed during launch")
            pid = row["pid"]
            require(processes.get(pid, 0) < row["creation"], "reused public child")
            processes[pid] = row["creation"]
            rows[mode].append(dict(row, receipt=digest(encode(receipt)), expected=spec["expected"]))
        require(folder.is_dir() and not folder.is_symlink() and {f.name for f in folder.iterdir()} == expected
                and all(f.is_file() and not f.is_symlink() for f in folder.iterdir()), "public process files")
    result = dict(seal=seal, processes=rows, held=assignment["held"], qualification_credit=False)
    summary = out/"observation.json"
    if capture:
        summary.write_bytes(encode(result))
    require(summary.read_bytes() == encode(result) and (out/"prelaunch.json").is_file()
            and digest((out/"prelaunch.json").read_bytes()) == seal
            and {f.name for f in out.iterdir()} == {"layouts", "prelaunch.json", "observation.json", *rows}
            and not any(f.is_symlink() for f in out.iterdir()), "public observation membership")
    return result
