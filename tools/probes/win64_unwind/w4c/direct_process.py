"""Bind one Windows direct stream to the plan committed before Popen."""
import hashlib
import os
from pathlib import Path
import re
import struct
import subprocess

import cpu
from inventory import decode, digest, encode, require
from process_identity import creation_time

# identity.c writes the child PID, creation time, W4Cpu and the two digests
# through the same pipe as the samples. The child hashes that entire stream.
HEADER = struct.Struct("<8sIIQ12IQ64s64s")
CHECKSUM = hashlib.sha256().digest_size


def binding(assignment, hardware, challenge):
    cpu.validate(hardware)
    require(all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)
                for x in (assignment, challenge)), "invalid direct launch binding")
    return dict(schema="w4-direct-1", assignment=assignment, challenge=challenge, cpu=hardware)


def verify(root: Path, plan, preflight):
    """Use the caller's reconstructed plan and the separate producer output."""
    require(digest(plan) == preflight and (root / "plan.json").read_bytes() == plan,
            "direct preflight changed")
    spec = decode(plan)
    image = spec["inputs"]["direct.exe"]
    host = spec["launch"]["cpu"]
    stream = (root / "result.bin").read_bytes()
    receipt = decode((root / "process.json").read_bytes())
    pid, created = receipt["pid"], receipt["creation"]
    require(type(pid) is int and 0 < pid < 2**32 and type(created) is int and 0 < created < 2**64,
            "invalid direct process identity")
    expected = dict(plan=preflight, pid=pid, creation=created, exit=0, err="", result=digest(stream))
    require(encode(receipt) == encode(expected), "direct process receipt")
    vendor = struct.unpack("<3I", host["vendor"].encode("ascii"))
    cpuid = host["cpuid"]
    header = HEADER.pack(b"W4DIRECT", pid, 0, created, *vendor, host["signature"],
                         *cpuid[:7], 0, cpuid[7], preflight.encode("ascii"), image.encode("ascii"))
    require(stream.startswith(header), "direct launch, image, process or hardware mismatch")
    require(len(stream) > HEADER.size + CHECKSUM and
            hashlib.sha256(stream[:-CHECKSUM]).digest() == stream[-CHECKSUM:],
            "direct child stream checksum")
    return stream[HEADER.size:-CHECKSUM], expected


def execute(root: Path, plan: bytes):
    from w1a_build import clean_env
    preflight = digest(plan)
    exe = root / "direct.exe"
    image = decode(plan)["inputs"]["direct.exe"]
    (root / "plan.json").write_bytes(plan)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print("direct_plan=" + preflight, file=output)
    print("Preflight standalone ABI", preflight, flush=True)
    require(digest(exe.read_bytes()) == image, "image changed")
    with subprocess.Popen([str(exe.resolve())], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          cwd=root, stdin=subprocess.PIPE, env=clean_env()) as child:
        try:
            out, err = child.communicate((preflight + image).encode("ascii"), timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            child.communicate()
            raise
        receipt = dict(plan=preflight, pid=child.pid, creation=creation_time(child),
                       exit=child.returncode, err=err.hex(), result=digest(out))
        (root / "result.bin").write_bytes(out)
        (root / "process.json").write_bytes(encode(receipt))
    return preflight
