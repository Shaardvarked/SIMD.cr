"""Public A/A grid, sensitivity control and two-tree A/B comparison.
Use roots containing src/ and this same driver against both. Native only.
Ratios are candidate time / baseline time. Intervals describe individual
cases on this run, without a simultaneous guarantee across the grid.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from itertools import product
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
CASES = tuple(product(("add", "select_bits"), (1, 2, 4, 8, 16, 33, 16384),
                      (0, 8), ("default", "runtime")))
TARGET = ("add", 8, 8, "default")
EXTRA = tuple(product(("mul_i32", "mul_u32", "clamp"), (1, 2, 3, 4, 8, 16, 33, 16384),
                      (0, 8), ("default",)))
GRIDS = {"target": (TARGET,), "grid": CASES, "extra": EXTRA}
DRIVER = ("pilot.cr", "comparison.cr", "arena.cr")
ORDER = ("AB", "BA", "BA", "AB") * 2
BUILDS = (1, 2, 3)
FIELDS = ("op", "n", "offset", "form", "build", "duration", "round", "order",
          "calls", "a_calls", "b_calls", "a_ns", "b_ns", "a_route", "b_route")


def label(case):
    return " ".join(map(str, case))


def durations(case):
    return (1, 2) if case[1] <= 16 else (1,)


def floor_ns(case):
    return 500_000 if case[1] >= 16384 else 50_000


def interval(builds):
    # A restart includes both orders and durations. Keep those correlated
    # observations together and resample restarts within each sampled build.
    rng = random.Random(42)
    samples = sorted(
        median(median(rng.choices(blocks, k=len(blocks)))
               for blocks in rng.choices(builds, k=len(builds)))
        for _ in range(2001))
    return [samples[50], samples[1950]]


def summarize(case, rows, blocks, inject=False, per_call=False, expected_routes=None):
    expected = set(product(BUILDS, durations(case), range(len(ORDER) * blocks)))
    groups = defaultdict(list)
    counts = {}
    routes = set()
    for row in rows:
        op, n, offset, form, build, d, rnd, order, reps, a, b, ta, tb, ra, rb = row
        key = (build, d, rnd)
        block = rnd // len(ORDER)
        extra = reps // 20 if inject and (expected_routes or case == TARGET) else 0
        if (case != (op, n, offset, form) or key not in expected or order != ORDER[rnd % len(ORDER)]
                or a != reps or b != reps + extra or min(ta, tb) < floor_ns(case)
                or reps <= 0 or reps % (20*d)
                or counts.setdefault((build, block), reps // d) * d != reps
                or (expected_routes and (ra, rb) != tuple(expected_routes))
                or not expected_routes and ra != rb or ra not in ("scalar", "neon", "sse2", "sse41", "avx2", "avx512")):
            raise ValueError(f"bad pair {row}")
        expected.remove(key)
        routes.add(ra)
        groups[build, block, order, d].append((tb / b) / (ta / a) if per_call else tb / ta)
    if expected or len(routes) != 1:
        raise ValueError(f"incomplete pairs or changed route for {case}")
    # Equal weight per order and duration within a restart. Report them
    # separately too, so order or duration effects remain visible.
    cells = tuple(product(("AB", "BA"), durations(case)))
    med = {k: median(v) for k, v in groups.items()}
    scores = {f"{order}-{d}": median(median(med[i, j, order, d] for j in range(blocks))
                                      for i in BUILDS) for order, d in cells}
    builds = [[median(med[i, j, order, d] for order, d in cells)
               for j in range(blocks)] for i in BUILDS]
    ratios = list(map(median, builds))
    lo, hi = interval(builds)
    report = dict(ratio=median(ratios), ci95=[lo, hi], build_ratios=ratios, scores=scores,
                blocks=blocks * len(BUILDS),
                blocks_slower=sum(x > 1 for values in builds for x in values),
                blocks_faster=sum(x < 1 for values in builds for x in values),
                result="slower" if lo > 1 else "faster" if hi < 1 else "uncertain")

    if expected_routes:
        # Identical seed and nested sampling units for every grouping.
        subsets = {f"{o}-{d}": [(o, d)] for o, d in cells}
        if len(durations(case)) > 1:
            subsets.update({o: [c for c in cells if c[0] == o] for o in ("AB", "BA")})
        subsets.update({str(d): [c for c in cells if c[1] == d] for d in durations(case)})
        report["groups"] = {key: interval([
            [median(med[i, j, o, d] for o, d in subset) for j in range(blocks)]
            for i in BUILDS]) for key, subset in subsets.items()}
    return report


def analyze(cases, data, blocks, inject=False):
    if set(data) != set(cases):
        raise ValueError("missing or unexpected cases")
    report = {label(c): summarize(c, data[c], blocks, inject) for c in cases}
    if inject:
        report[label(TARGET)]["per_call"] = summarize(TARGET, data[TARGET], blocks, True, True)
    return report


def control_ok(target, inject):
    # A 4% tolerance applies only to the known-null control. The injected
    # nominal time must also increase before normalizing for the extra work.
    if inject:
        if target["result"] != "slower":
            return False
        target = target["per_call"]
    lo, hi = target["ci95"]
    return lo >= .96 and hi <= 1.04


@contextmanager
def worker(binary, meta, routes=None):
    with subprocess.Popen([binary, "v2" if routes else "Auto"], text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        if routes:
            meta["features"] = proc.stdout.readline().strip()
        meta["empty_ns"], meta["step_ns"], meta["mean_ns"] = map(float, proc.stdout.readline().split())

        def run(case, reps, nominal=None):
            print(label(case), reps, (nominal or reps) // 2 + 1, *([routes[case]] if routes else []), file=proc.stdin, flush=True)
            ns, actual, route = proc.stdout.readline().split()
            return int(ns), int(actual), route

        yield run
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"{binary} failed")


def snapshot(root, dest):
    shutil.copytree(root / "src", dest / "src")
    driver = dest / "tools" / "elementwise"
    driver.mkdir(parents=True)
    for name in DRIVER:
        shutil.copy2(HERE / name, driver)
    return dest


def manifest(root, driver=HERE):
    files = {p.relative_to(root).as_posix(): p for p in (root / "src").rglob("*.cr")}
    files.update({f"tools/elementwise/{name}": driver / name for name in DRIVER})
    return {path: hashlib.sha256(p.read_bytes()).hexdigest() for path, p in files.items()}


def fingerprint(files):
    digest = hashlib.sha256()
    for path, sha in sorted(files.items()):
        digest.update(path.encode())
        digest.update(bytes.fromhex(sha))
    return digest.hexdigest()


def compile_side(root, dest, compiler, mode):
    shutil.copytree(root, dest)
    binary = dest / ("pilot.exe" if os.name == "nt" else "pilot")
    cmd = [compiler, "build", "tools/elementwise/pilot.cr", "-o", binary.name]
    if mode != "debug":
        cmd.append("--release")
    if mode == "mixed":
        cmd.append("--debug")
    start = time.monotonic()
    subprocess.run(cmd, check=True, cwd=dest, env=dict(os.environ, CRYSTAL_CACHE_DIR=str(dest / "cache")))
    return binary, dict(cmd=cmd, seconds=time.monotonic() - start,
                        sha256=hashlib.sha256(binary.read_bytes()).hexdigest())


def calibrate(run, case, us, order):
    # Recalibrate both workers after each restart. Give long inputs room
    # for faster execution after warm-up while enforcing the raw time floor.
    target = max(us * 1000, 2 * floor_ns(case))
    reps = 20
    for _ in range(9):
        fastest = min(run[s](case, reps)[0] for s in order)
        if fastest >= target:
            return reps
        reps *= min(32, max(2, target // max(1, fastest)))
        order = order[::-1]
    raise RuntimeError(f"warm-up failed for {case}")


def schedule(case, parity):
    scales = durations(case)
    for index, order in enumerate(ORDER):
        for d in scales if (index + parity) % 2 == 0 else reversed(scales):
            yield index, order, d


def measure_block(run, case, build, block, reps, inject, meta, expected_routes=None):
    # A descheduled calibration can underestimate the iterations needed.
    # Never select individual fast or slow pairs. Remeasure both orders
    # and durations as a unit, with a finite limit and a visible record.
    for _ in range(3):
        rows = []
        for index, order, d in schedule(case, build + block):
            count = d * reps
            extra = count // 20 if inject and (expected_routes or case == TARGET) else 0
            pair = {s: run[s](case, count + (extra if s == "B" else 0), count) for s in order}
            ta, a, ra = pair["A"]
            tb, b, rb = pair["B"]
            mismatch = (ra, rb) != tuple(expected_routes) if expected_routes else ra != rb
            if a != count or b != count + extra or mismatch or min(ta, tb) <= 0:
                raise ValueError(f"invalid worker response: {pair}")
            rnd = block * len(ORDER) + index
            rows.append((*case, build, d, rnd, order, count, a, b, ta, tb, ra, rb))
        shortest = min(min(row[11:13]) for row in rows)
        if shortest >= floor_ns(case):
            return rows
        meta.setdefault("short_blocks", []).append(dict(
            case=label(case), build=build, block=block, reps=reps, shortest_ns=shortest))
        reps *= 2
    raise RuntimeError(f"short brackets after three attempts for {case}")


def collect(args, cases, meta, declared=None):
    results = defaultdict(list)
    with gzip.open(args.out / "pairs.csv.gz", "wt", newline="") as raw:
        writer = csv.writer(raw)
        writer.writerow(FIELDS)
        for build in BUILDS:
            print("build", build, len(cases), "cases", flush=True)
            binaries = {}
            metadata = {}
            for side in ("AB" if build % 2 else "BA"):
                root = args.candidate if side == "B" and args.candidate else args.base
                dest = args.work / f"build-{build}-{side}"
                binaries[side], metadata[side] = compile_side(root, dest, args.crystal, args.mode)
            meta["build" + str(build)] = metadata
            rng = random.Random(42 + build)
            for block in range(args.blocks):
                with ExitStack() as stack:
                    run = {}
                    parity = build + block
                    first = "AB" if parity % 2 == 0 else "BA"
                    for side in first:
                        clock = {}
                        routes = {c: declared[c]["AB".index(side)] for c in cases} if declared else None
                        run[side] = stack.enter_context(worker(binaries[side], clock, routes))
                        if declared and clock["features"] != meta["features"]:
                            raise ValueError("unexpected worker CPU features")
                        metadata[side].setdefault("clock", []).append(clock)
                    ordered = list(cases)
                    rng.shuffle(ordered)
                    for case in ordered:
                        reps = calibrate(run, case, args.us, first)
                        batch = measure_block(run, case, build, block, reps, args.inject, meta, declared[case] if declared else None)
                        for row in batch:
                            ra, rb = row[-2:]
                            route = meta["routes"].setdefault(label(case), [ra, rb])
                            if route != [ra, rb]:
                                raise RuntimeError(f"route changed for {case}")
                            writer.writerow(row)
                            results[case].append(row)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--base", required=True, type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--candidate", type=Path)
    group.add_argument("--inject", action="store_true", help="5%% extra work on one case only")
    p.add_argument("--crystal", default="crystal")
    p.add_argument("--mode", choices=("release", "debug", "mixed"), default="release")
    grid = p.add_mutually_exclusive_group()
    grid.add_argument("--extra", action="store_true", help="separate mul and clamp grid")
    grid.add_argument("--target-only", action="store_true", help="single predeclared control target")
    p.add_argument("--blocks", type=int, default=9, help="fixed number of eight-pair blocks per duration")
    p.add_argument("--us", type=int, default=500)
    p.add_argument("--work", type=Path, help="retain builds in this new directory")
    args = p.parse_args()
    if args.inject and args.extra:
        p.error("injection requires the declared target")
    if args.blocks < 1:
        p.error("need at least one block")
    if args.us < 50:
        p.error("minimum bracket is 50 us")
    args.crystal = shutil.which(args.crystal)
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    grid_name = "extra" if args.extra else "target" if args.inject or args.target_only else "grid"
    cases = GRIDS[grid_name]
    meta = dict(os=platform.platform(), crystal=subprocess.check_output(
        [args.crystal, "--version"], text=True), mask=os.getenv("SIMD_DISABLE_FEATURES"),
        blocks=args.blocks, warmup_us=args.us, mode=args.mode, injection=args.inject)
    meta["comparison"] = "injected" if args.inject else "candidate" if args.candidate else "identical"
    meta["grid"] = grid_name
    meta["routes"] = {}
    with ExitStack() as stack:
        if args.work:
            args.work = args.work.resolve()
            args.work.mkdir(parents=True)
        else:
            args.work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        args.base = snapshot(args.base, args.work / "base")
        if args.candidate:
            args.candidate = snapshot(args.candidate, args.work / "candidate")
        for side, folder in (("A", args.base), ("B", args.candidate or args.base)):
            files = manifest(folder, folder / "tools" / "elementwise")
            meta[side + "_files"] = files
            meta[side + "_sources"] = fingerprint(files)
        if args.candidate and meta["A_sources"] == meta["B_sources"]:
            p.error("identical inputs, omit --candidate for an A/A run")
        pairs = collect(args, cases, meta)
        meta["pairs_sha256"] = hashlib.sha256((args.out / "pairs.csv.gz").read_bytes()).hexdigest()
        report = analyze(cases, pairs, args.blocks, args.inject)
        meta.update(seconds=time.monotonic() - start, cases=report)
        (args.out / "results.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(Counter(r["result"] for r in report.values()), report.get(label(TARGET), {}), flush=True)
        if not args.candidate and TARGET in cases and not control_ok(report[label(TARGET)], args.inject):
            raise SystemExit("pilot control failed")


if __name__ == "__main__":
    main()
