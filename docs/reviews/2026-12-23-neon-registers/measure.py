"""Rebuild the two six-slot arm64 experiments on macOS. Run in a fresh directory."""
from collections import defaultdict
import csv
from hashlib import sha256
import os
from pathlib import Path
import platform
from random import Random
import re
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
NAMES = ("NS", "NC", "NP", "DS", "DC", "DP")
CODES = "0123456789ab"
# Digest of each linked 59-word block, including the eleven trailing NOPs.
BLOCKS = {
    # (outer save source, outer load destination, inner load destination)
    (25, 25, 25): "c6487f1de6bfb242de2ea31c95398a9853111ce622e1827a185c5daf0019e5e7",
    (25, 25, 14): "0c25d9fb3c969e2eae395144e16f9180ba3efb471291bd638d2567a6869cf8f5",
    (13, 13, 25): "51e24df6f548106233b05d53fbbd91bae69a48d20dc3578547840bd529b73818",
    (13, 13, 14): "70b473e9af5b9fd8f392bc3de0497809f53e44ca86b3f4a1b64a047954c37a81",
    (13, 25, 14): "455c54158867b329edddf2ca7093d12f4617f77be581170dad8d035f95c56f1a",
    (25, 13, 14): "b9532c00ba32b6b11db928eadcd59daa673dc5d037d06f34856c948e6755d995",
}
ORDERS = {
    "inner": (77001, "4adf7f816bf702b0d4c41ea3d45ece5c63ce2e5ebe127a8fadf4d2614eaa39b4"),
    "outer": (80001, "ffa342154ba08961ad6aa7675e86287241f9967a6d537c96f4912285189ca22b"),
}


def balanced(labels, seed):
    """Each label appears in each position and before each other label once."""
    rng = Random(937105 + seed)
    n = len(labels)
    shuffled = rng.sample(labels, n)
    offsets = [(j + 1) // 2 if j % 2 else -j // 2 for j in range(n)]
    return [[shuffled[(i + j) % n] for j in offsets] for i in rng.sample(range(n), n)]


def schedule(test):
    first, expected = ORDERS[test]
    jobs = []
    for block in range(4):
        for i, order in enumerate(balanced("012345", first + 6 * block)):
            for j, image in enumerate(order):
                codes = balanced(CODES, first + block * 36 + i * 6 + j)
                jobs.append((first + 6 * block + i, int(image), "".join(map("".join, codes))))
    plan = "".join(f"{n},{b},{codes}\n" for n, b, codes in jobs)
    assert sha256(plan.encode()).hexdigest() == expected, "schedule differs from archived order"
    return jobs


def registers(test, name):
    dest = 25 if name[0] == "N" else 13
    changed = name[1] == "P"
    if test == "inner":
        return dest, dest, 14 if changed else 25
    other = 13 if dest == 25 else 25
    return other if changed else dest, dest, 14


def names(i):
    return NAMES[i:] + NAMES[:i]


def verify(exe, layout):
    symbols = subprocess.check_output(["xcrun", "nm", "-n", exe], text=True)
    pcs = [int(pc, 16) for pc in re.findall(r"^([a-f0-9]+) T _slot[0-5]$", symbols, re.M)]
    dump = subprocess.check_output(["xcrun", "otool", "-t", exe], text=True)
    body = bytearray()
    for row in dump.splitlines():
        words = row.split()
        if not words or not re.fullmatch("[0-9a-f]{16}", words[0]):
            continue
        assert int(words[0], 16) == pcs[0] + len(body)
        for word in words[1:]:
            body.extend(int(word, 16).to_bytes(4, "little"))
    assert pcs == [pcs[0] + 236 * i for i in range(6)] and len(body) > 6 * 236
    for i, regs in enumerate(layout):
        start = i * 236
        assert sha256(body[start:start + 236]).hexdigest() == BLOCKS[regs], (exe, i)
    return pcs, sha256(body[6 * 236:]).hexdigest()


def build(dest):
    cc = ["cc", "-arch", "arm64"]
    driver = dest / "driver.o"
    subprocess.run([*cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-c", HERE / "within.c", "-o", driver], check=True)
    common = None
    for test in ORDERS:
        for image in range(6):
            exe = dest / test / "bin" / str(image) / "pairs"
            exe.parent.mkdir(parents=True)
            layout = [registers(test, v) for v in names(image)]
            objects = []
            for i, (store, load, inner) in enumerate(layout):
                obj = dest / f"{i}-{store}-{load}-{inner}.o"
                if not obj.exists():
                    subprocess.run([*cc, "-c", HERE / "stack-pairs.S", f"-D_pairs=_slot{i}",
                                    f"-DOUTER_SAVE=x{store}", f"-DOUTER_REG=x{load}",
                                    f"-DINNER_DEST=x{inner}", "-o", obj], check=True)
                objects.append(obj)
            subprocess.run([*cc, *objects, driver, "-o", exe], check=True)
            signature = verify(exe, layout)
            if common is None:
                common = signature
            assert signature == common, "slot addresses or driver changed"
    print("Verified 72 blocks and identical driver code. First slot", hex(common[0][0]), flush=True)


def summarize(raw, test, seed, image, codes):
    groups = defaultdict(list)
    with raw.open(newline="") as f:
        rows = csv.reader(f)
        assert next(rows) == ["code", "result", "instructions", "cycles"]
        for char, fields in zip(codes, rows, strict=True):
            code, result, ins, cycles = map(int, fields)
            assert code == CODES.index(char) and min(ins, cycles) > 0
            slot = code % 6
            program = names(image)[slot]
            value = 3 if code < 6 else 11
            final = value if program[0] == "N" else 3
            assert result == 1_000_000 + (value << 32) + (final << 40)
            groups[code].append((ins / 1_000_000, cycles / 1_000_000))
    assert len(groups) == 12
    for code, readings in groups.items():
        assert len(readings) == 12
        slot = code % 6
        ins, cycles = map(median, zip(*readings, strict=True))
        yield test, seed, "E" if code < 6 else "V", image, slot, names(image)[slot], ins, cycles


def run(dest):
    plans = {test: schedule(test) for test in ORDERS}
    dest.mkdir()
    build(dest)
    keep = ("HOME", "PATH", "LANG", "LOGNAME", "TMPDIR", "USER")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env["LC_ALL"] = "C"
    results = []
    for test, jobs in plans.items():
        for seed, image, codes in jobs:
            cwd = dest / test
            raw = cwd / f"{seed}-{image}.csv"
            with raw.open("xb") as stream, raw.with_suffix(".stderr").open("xb") as log:
                subprocess.run([f"bin/{image}/pairs", codes], cwd=cwd, env=env,
                               stdout=stream, stderr=log, check=True)
            assert not raw.with_suffix(".stderr").stat().st_size
            results.extend(summarize(raw, test, seed, image, codes))
        print(test, "verified", len(jobs), "processes", flush=True)
    with (dest / "nested.csv").open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["test", "round", "values", "image", "slot", "program", "instructions", "cycles"])
        writer.writerows(sorted(results))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("Use python3 -IB measure.py NEW_DIRECTORY")
    if (sys.platform, platform.machine()) != ("darwin", "arm64"):
        raise SystemExit("Running the native test requires arm64 macOS")
    run(Path(sys.argv[1]).resolve())
