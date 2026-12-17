"""Supervise one ordered plain/traced comparison, or verify its sealed output offline."""
import gzip
import re
import secrets
import subprocess
import sys
import zlib

from inventory import decode, digest, encode, require
from process_identity import creation_time
from prerequisite_build import private_runtime
import prerequisite_stream as wire
from w1a_build import clean_env


def seal(plan, builds, challenges):
    require(challenges.keys() == plan["launches"].keys() and
            all(isinstance(c, str) and re.fullmatch("[0-9a-f]{64}", c) for c in challenges.values())
            and len(set(challenges.values())) == len(challenges), "incomplete or reused pair challenge")
    assignment = digest(encode(plan))
    launches = {}
    for key, row in plan["launches"].items():
        proof = builds[row["build"]]
        launches[key] = dict(assignment=assignment, key=key, challenge=challenges[key],
                             build=digest(encode(proof)), image=proof["companion"]["image"], **row["process"])
    return launches


def _execute(directory, image, launch):
    require(sys.platform == "win32", "pair child requires Windows")
    directory.mkdir(parents=True)
    expected = launch["image"]
    seal_hash = digest(encode(launch))
    env = clean_env(launch["mask"])
    if launch["trace"]:
        env["SIMD_TRACE_DISPATCH"] = "1"
    data = (seal_hash+expected).encode("ascii")
    with subprocess.Popen([str(image.resolve()), launch["side"]], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=image.parent) as proc:
        try:
            raw, error = proc.communicate(data, timeout=600)
        except subprocess.TimeoutExpired:
            proc.kill()
            raw, error = proc.communicate()
            (directory/"timeout.bin").write_bytes(raw)
            (directory/"error.bin").write_bytes(error)
            raise
        receipt = dict(seal=seal_hash, pid=proc.pid, created=creation_time(proc),
                       status=proc.returncode, output=digest(raw), error=digest(error))
    (directory/"process.json").write_bytes(encode(receipt))
    (directory/"stream.gz").write_bytes(gzip.compress(raw, compresslevel=1, mtime=0))
    if error:
        (directory/"error.bin").write_bytes(error)
    require(not proc.returncode and not error, f"pair child {launch['key']} failed, exit {proc.returncode}")


def _payload(path):
    require(path.stat().st_size <= wire.MAX_STREAM, "oversized pair archive")
    reader = zlib.decompressobj(31)
    result = reader.decompress(path.read_bytes(), wire.MAX_STREAM+1)
    require(reader.eof and not reader.unused_data and len(result) <= wire.MAX_STREAM,
            "pair stream compression or extent")
    return result


def read(directory, launch, cpu, reference):
    require({p.name for p in directory.iterdir()} == {"process.json","stream.gz"}, "pair process members")
    payload = _payload(directory/"stream.gz")
    row = decode((directory/"process.json").read_bytes())
    token = digest(encode(launch))
    expected = dict(seal=token, pid=row["pid"], created=row["created"], status=0,
                    output=digest(payload), error=digest(b""))
    require(encode(row) == encode(expected), "pair process receipt")
    streams = wire.grade(payload, launch, cpu, token, launch["image"], row["pid"], row["created"], reference)
    return dict(**row, streams=streams)


def run(out, plan, builds, reference, *, prepared=None):
    collect = prepared is not None
    file = out/"launches.json"
    if collect:
        challenges = {key:secrets.token_hex(32) for key in plan["launches"]}
        manifest = seal(plan, builds, challenges)
        with file.open("xb") as stream:
            stream.write(encode(manifest))
    else:
        archived = decode(file.read_bytes())
        manifest = seal(plan, builds, {key:v["challenge"] for key,v in archived.items()})
    require(file.read_bytes() == encode(manifest), "pair launch seals changed")
    observations, pids, parity = {}, {}, {}
    for key, row in plan["launches"].items():
        launch = manifest[key]
        directory = out/"processes"/key
        if collect:
            runtime = prepared/row["build"]
            image = private_runtime(runtime, plan["runtime"], launch["image"])
            _execute(directory, image, launch)
            private_runtime(runtime, plan["runtime"], launch["image"])
        graded = read(directory, launch, plan["cpu"], reference)
        created, pid = graded["created"], graded["pid"]
        require(created > pids.get(pid, 0), "reused or reversed pair process")
        pids[pid] = created
        wire.compare(parity, key.split("/")[1], launch, graded["streams"])
        observations[key] = dict(**graded, cases=row["cases"])
    require(file.read_bytes() == encode(manifest), "changed pair launch list")
    return observations
