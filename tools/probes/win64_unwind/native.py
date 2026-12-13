"""Native Windows half of check_win64_unwind.py. Requires Clang and the Windows SDK."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def build(crystal, prefix, anchor):
    for source in ("controls.s", "check.c"):
        subprocess.run(["clang", "-c", HERE / source, "-o", source + ".obj",
                        *(["-DANCHOR=" + anchor, "-fms-runtime-lib=dll"] if source.endswith(".c") else [])],
                       cwd=prefix.parent, check=True)
    subprocess.run([crystal, "build", HERE / "probe.cr", "--release", "--no-debug",
                    "--single-module", "--emit", "obj", "--link-flags",
                    "check.c.obj controls.s.obj /OPT:NOICF /OPT:NOREF",
                    *(["-Dadjacent_probe"] if prefix.name == "adjacent" else []),
                    "-o", prefix.with_suffix(".exe")], cwd=prefix.parent, check=True)


def verify(prefix, data, regs):
    rows, keys = [], []
    for name, f in data.items():
        slots = [f["saves"].get(r, 0) for r in regs]
        for path in f["paths"]:
            for s in path["states"]:
                mask = sum(1 << regs.index(r) for r in s["pending"])
                row = [f["delta"], s["pc"], int(f["leaf"]), s["depth"], mask, s["raw"], *slots]
                rows.append(" ".join(map(str, row)))
                keys.append((name, path["exit"], s["pc"]))
    exe = prefix.with_suffix(".exe")
    run = subprocess.run([exe], input="\n".join(rows) + "\n", text=True, stdout=subprocess.PIPE, check=True)
    results = list(map(int, run.stdout.splitlines()))
    if len(results) != len(rows) or not rows:
        raise ValueError("incomplete Windows context checks")
    mismatches = {str(key): result for key, result in zip(keys, results) if result}
    report = dict(image_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(), boundaries=len(keys),
                  bits=["RIP", "RSP", *regs], mismatches=mismatches)
    prefix.with_suffix(".native.json").write_text(json.dumps(report, indent=2) + "\n")
    print(prefix.name, "native boundaries:", len(keys), "mismatches:", len(mismatches))
    if mismatches:
        print("First mismatch:", next(iter(mismatches.items())))
    return len(mismatches)
