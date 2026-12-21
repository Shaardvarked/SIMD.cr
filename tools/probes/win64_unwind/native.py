"""Native Windows half of check_win64_unwind.py. Requires Clang and the Windows SDK."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def build(crystal, prefix, anchor, entry=HERE / "probe.cr"):
    objects = []
    for source in ("controls.s", "check.c"):
        obj = prefix.parent / (source + ".obj")
        objects.append(str(obj.resolve()))
        subprocess.run(["clang", "-c", HERE / source, "-o", obj,
                        *(["-DANCHOR=" + anchor, "-D_CRT_SECURE_NO_WARNINGS", "-fms-runtime-lib=dll"]
                          if source.endswith(".c") else [])],
                       cwd=prefix.parent, check=True)
    # Crystal invokes the linker from its cache directory.
    subprocess.run([crystal, "build", entry, "--release", "--no-debug",
                    "--single-module", "--emit", "obj", "--link-flags",
                    subprocess.list2cmdline(objects + ["/OPT:NOICF", "/OPT:NOREF"]),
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
    run = subprocess.run([exe], input="\n".join(rows) + "\n", text=True, capture_output=True)
    if run.stderr:
        print(run.stderr, end="")
    run.check_returncode()
    results = list(map(int, run.stdout.splitlines()))
    if len(results) != len(rows) or not rows:
        raise ValueError("incomplete Windows context checks")
    mismatches = {str(key): result for key, result in zip(keys, results) if result}
    report = dict(image_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(), boundaries=len(keys),
                  bits=["RIP", "RSP", *regs], mismatches=mismatches)
    if mismatches:
        report["first_mismatch"] = dict(boundary=next(iter(mismatches)), differences=run.stderr.splitlines())
    prefix.with_suffix(".native.json").write_text(json.dumps(report, indent=2) + "\n")
    print(prefix.name, "native boundaries:", len(keys), "mismatches:", len(mismatches))
    if mismatches:
        print("First mismatch:", next(iter(mismatches.items())))
    return len(mismatches)
