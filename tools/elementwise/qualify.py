"""V2 of the paired pilot. One immutable schedule and ten independent collections.

Run once on each required native host. The decision here is timing only.
Keep the code generation, architecture and ABI evidence in the review.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot
from replay import read

TRIALS = ("adv1", "avx2", "avx512")
ROLES = {"base": (0, 0), "base-extra": (0, 0), "trial": (1, 1),
         "trial-extra": (1, 1), "comparison": (0, 1)}
RUNS = (1, 2)
FLAGS = ["build", "tools/elementwise/pilot.cr", "-o"]


def require(test, error):
    if not test:
        raise ValueError(error)


def grid(trial):
    if trial == "adv1":
        return tuple(product(("mul_i32", "mul_u32"), (1, 2, 3, 4, 5, 8, 9, 16, 33, 255, 1024, 16384),
                             (0, 8), ("default",)))
    lengths = (8, 9, 16, 32, 64, 16384) if trial == "avx2" else (16, 17, 32, 64, 16384)
    add = tuple(product(("add",), lengths, (8,), (trial, "default")))
    extra = tuple(product(("shift_left_u32_7", "rotate_left_u32_7", "clamp"), (8, 9), (8,), ("avx2",)))
    return add + extra if trial == "avx2" else add


def category(trial, case):
    op, n, _, form = case
    if trial == "adv1":
        return "primary" if n == 4 else "protected" if n in (1, 2, 3, 16384) else "sample"
    if form == "default" or op != "add":
        return "sample"
    return "primary" if n == (8 if trial == "avx2" else 16) else "protected"


def route(trial, case, side, features):
    op, n, _, form = case
    flags = set(features.split(" | "))
    if trial == "adv1":
        require("NEON" in flags, "requires native NEON")
        return "neon" if side == 1 and n >= 4 else "scalar"
    require("AVX2" in flags, "requires AVX2")
    wide = {"AVX512", "BMI2", "POPCNT"} <= flags
    if form == "avx512":
        require(wide, "AVX-512 fallback cannot qualify")
        return "avx512"
    if form == "default" and wide and n >= 64 and flags.intersection(("AVXVNNI", "AVX512FP16")):
        return "avx512"
    return "avx2"


def cases_for(trial, role):
    return tuple(c for c in grid(trial) if role == "comparison" or category(trial, c) == "primary")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(trial, roots, compiler, blocks, us):
    machine = platform.machine().lower()
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    elif platform.system() == "Linux":
        cpu = next((x for x in Path("/proc/cpuinfo").read_text().splitlines()
                    if x.startswith(("model name", "CPU part"))), machine)
    features = subprocess.check_output([compiler, "eval", 'require "./src/simd/core"; puts SIMD::CPU.features'],
                                       cwd=roots[0], text=True).strip()
    return dict(version=2, trial=trial, system=platform.system(), platform=platform.platform(),
                arch=machine, cpu=cpu, features=features, mask=os.getenv("SIMD_DISABLE_FEATURES", ""),
                compiler=compiler, crystal=subprocess.check_output([compiler, "--version"], text=True),
                blocks=blocks, us=us, flags=["--release"], sources=[pilot.manifest(root) for root in roots],
                order=list(pilot.ORDER), builds=list(pilot.BUILDS),
                driver={name: digest(pilot.HERE / name) for name in ("pilot.py", "replay.py", "qualify.py")})


def verify_plan(plan, roots):
    t = plan["trial"]
    require(t in TRIALS and plan["version"] == 2 and plan["flags"] == ["--release"]
            and plan["builds"] == list(pilot.BUILDS) and plan["order"] == list(pilot.ORDER)
            and plan["blocks"] > 0 and plan["us"] >= 50 and not plan["mask"], "invalid schedule")
    if t == "adv1":
        require(plan["arch"] in ("arm64", "aarch64") and plan["system"] in ("Darwin", "Linux"),
                "requires Apple Silicon or native Linux ARM64")
    else:
        require(plan["arch"] in ("amd64", "x86_64") and plan["system"] == "Windows", "requires Windows x64")
    require(plan["sources"] == [pilot.manifest(root) for root in roots] and
            plan["sources"][0] != plan["sources"][1], "source or worker mismatch")
    require(plan["driver"] == {n: digest(pilot.HERE / n) for n in ("pilot.py", "replay.py", "qualify.py")},
            "driver changed")
    for c in grid(t):
        for side in range(2):
            route(t, c, side, plan["features"])


def declaration(plan, run, role):
    sides = ROLES[role]
    t = plan["trial"]
    routes = {pilot.label(c): [route(t, c, s, plan["features"]) for s in sides] for c in cases_for(t, role)}
    return dict(run=run, role=role, sources=[pilot.fingerprint(plan["sources"][s]) for s in sides],
                plan=hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
                features=plan["features"], routes=routes)


def collect(out, plan, roots):
    # Finish both controls for both sources in both runs before evaluating gains.
    for role, run in product(ROLES, RUNS):
        folder = out / f"{run}-{role}"
        folder.mkdir()
        meta = declaration(plan, run, role)
        cases = cases_for(plan["trial"], role)
        declared = {c: meta["routes"][pilot.label(c)] for c in cases}
        print(folder.name, flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            a, b = [pilot.snapshot(roots[s], work / side) for s, side in zip(ROLES[role], "AB")]
            require([pilot.fingerprint(pilot.manifest(x, x / "tools/elementwise")) for x in (a, b)]
                    == meta["sources"], "inputs changed during collection")
            args = SimpleNamespace(base=a, candidate=b, crystal=plan["compiler"], work=work,
                                   mode="release", blocks=plan["blocks"], us=plan["us"], out=folder,
                                   inject=role.endswith("-extra"))
            pilot.collect(args, cases, meta, declared)
        meta["pairs_sha256"] = digest(folder / "pairs.csv.gz")
        (folder / "results.json").write_text(json.dumps(meta, indent=2) + "\n")


def validate(plan, run, role, meta):
    for key, val in declaration(plan, run, role).items():
        require(meta[key] == val, f"unexpected {key} for {run}-{role}")
    binary = "pilot.exe" if plan["system"] == "Windows" else "pilot"
    for build, side in product(pilot.BUILDS, "AB"):
        info = meta[f"build{build}"][side]
        require(info["cmd"] == [plan["compiler"], *FLAGS, binary, *plan["flags"]]
                and re.fullmatch("[0-9a-f]{64}", info["sha256"]), "invalid build")
        require(len(info["clock"]) == plan["blocks"] and
                all(c["features"] == plan["features"] for c in info["clock"]), "feature drift")


def unique_sample(data, seen):
    canonical = sorted(row for rows in data.values() for row in rows)
    token = hashlib.sha256(json.dumps(canonical).encode()).digest()
    require(token not in seen, "repeat of a complete sample")
    seen.add(token)


def verdict(plan, reports):
    reasons = []
    for role in ROLES:
        control = role != "comparison"
        for case in cases_for(plan["trial"], role):
            name = pilot.label(case)
            pair = [reports[f"{run}-{role}"][name] for run in RUNS]
            label = f"{role} {name}"
            if control:
                for run, row in zip(RUNS, pair):
                    if row.get("raw", [2])[0] <= 1:
                        reasons.append(f"{label} run {run} injection undetected")
                    lo, hi = row["ci95"]
                    if not .96 <= lo <= 1 <= hi <= 1.04:
                        reasons.append(f"{label} run {run} control outside tolerance")
            else:
                kind = category(plan["trial"], case)
                if all(r["ci95"][0] > 1 for r in pair):
                    reasons.append(label + " confirmed regression")
                if kind == "primary" and any(r["ci95"][1] >= 1 for r in pair):
                    reasons.append(label + " unconfirmed gain")
                if kind == "protected" and any(r["ci95"][1] > 1.04 for r in pair):
                    reasons.append(label + " protected uncertainty")
            for group in pair[0]["groups"]:
                if (all(r["groups"][group][0] > 1.04 for r in pair)
                        or control and all(r["groups"][group][1] < .96 for r in pair)):
                    reasons.append(f"{label} repeated bias {group}")
    return reasons


def replay(out, roots):
    plan = json.loads((out / "schedule.json").read_text())
    verify_plan(plan, roots)
    reports, seen = {}, set()
    folders = {x.name for x in out.iterdir() if x.is_dir()}
    require(folders == {f"{r}-{role}" for r, role in product(RUNS, ROLES)}, "missing or extra samples")
    for run, role in product(RUNS, ROLES):
        folder = out / f"{run}-{role}"
        meta = json.loads((folder / "results.json").read_text())
        validate(plan, run, role, meta)
        path = folder / "pairs.csv.gz"
        require(digest(path) == meta["pairs_sha256"], "changed raw rows")
        data = read(path)
        unique_sample(data, seen)
        cases = cases_for(plan["trial"], role)
        require(set(data) == set(cases), "wrong collection grid")
        report = reports[folder.name] = {}
        for case in cases:
            name = pilot.label(case)
            extra = role.endswith("-extra")
            routes = meta["routes"][name]
            result = pilot.summarize(case, data[case], plan["blocks"], extra, extra, routes)
            if extra:
                result["raw"] = pilot.summarize(case, data[case], plan["blocks"], True, False, routes)["ci95"]
            report[name] = result
    reasons = verdict(plan, reports)
    decision = dict(timing="Hold" if reasons else "Pass", reasons=reasons, reports=reports)
    summary = out / "timing.json"
    if summary.exists():
        require(json.loads(summary.read_text()) == decision, "cannot reproduce decision")
    else:
        summary.write_text(json.dumps(decision, indent=2) + "\n")
    print(decision["timing"], len(reasons), "holds", *reasons[:8], sep="\n")
    return not reasons


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", choices=(*TRIALS, "replay"))
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--blocks", type=int, required=False, default=11)
    p.add_argument("--us", type=int, default=500)
    a = p.parse_args()
    roots = (a.base.resolve(), a.candidate.resolve())
    if a.trial != "replay":
        require(not os.getenv("CRYSTAL_OPTS") and not os.getenv("SIMD_TRACE_DISPATCH"), "unexpected flags")
        plan = describe(a.trial, roots, shutil.which("crystal"), a.blocks, a.us)
        verify_plan(plan, roots)
        a.out.mkdir(parents=True)
        (a.out / "schedule.json").write_text(json.dumps(plan, indent=2) + "\n")
        collect(a.out, plan, roots)
    if not replay(a.out, roots):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
