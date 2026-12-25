#!/usr/bin/env python3
"""Measure the macOS ARM64 build budgets in docs/ELEMENTWISE-PLAN.md.

Example with a candidate checkout and two baseline revisions
    python3 -I tools/elementwise/budget.py /tmp/builds --candidate . --base 835faa5
Each input accepts a revision or checkout path. Omit --candidate for a baseline
run. Output must be a new directory. In inputs.json, crystal_sources_version
2 identifies crystal_sources_sha256 over .cr and .crfrag files under src,
spec and tools/elementwise. Unversioned fingerprints covered .cr files only.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic_ns

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
SIZE = "/opt/homebrew/opt/llvm/bin/llvm-size"


def output(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def snapshot(source, dest):
    if Path(source).is_dir():
        tree = Path(source).resolve()
        for name in ("src", "spec", "tools", "examples", "docs"):
            shutil.copytree(tree / name, dest / name, ignore=shutil.ignore_patterns(".local-elementwise", "__pycache__"))
        for name in ("README.md", "shard.yml", "shard.lock", "CHANGELOG.md"):
            shutil.copy(tree / name, dest)
        revision = str(tree)
    else:
        revision = output("git", "rev-parse", "--verify", source + "^{commit}", cwd=ROOT)
        dest.mkdir()
        archive = subprocess.check_output(["git", "archive", revision], cwd=ROOT)
        subprocess.run(["tar", "-xf", "-", "-C", dest], input=archive, check=True)
    # Every revision gets the same consumer, each with its own spec suite.
    (dest / "tools/elementwise").mkdir(exist_ok=True)
    for name in ("consumer.cr", "inventory.cr"):
        shutil.copy(TOOLS / name, dest / "tools/elementwise")
    digest = hashlib.sha256()
    for folder in ("src", "spec", "tools/elementwise"):
        for path in sorted((dest / folder).rglob("*")):
            if path.suffix not in (".cr", ".crfrag") or not path.is_file():
                continue
            digest.update(str(path.relative_to(dest)).encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"revision": revision, "crystal_sources_version": 2, "crystal_sources_sha256": digest.hexdigest()}


def object_size(path):
    total = 0
    for line in output(SIZE, "-A", path).splitlines():
        fields = line.split()
        if fields and (fields[0] in (".text", ".rodata") or fields[0].startswith((".text.", ".rodata."))):
            total += int(fields[1])
    if not total:
        raise ValueError(f"Missing ELF code and constant sections in {path}")
    return total


def tasks():
    yield "spec", ["spec", "--warnings", "all", "--error-on-warnings", "--error-trace"]
    for arch in ("arm64", "x86_64"):
        for mode in ("debug", "release"):
            for form in ("omitted", "runtime"):
                args = ["build", "tools/elementwise/consumer.cr", "-o", "consumer"]
                if mode == "release":
                    args.append("--release")
                if form == "runtime":
                    args.append("-Delementwise_runtime")
                if arch == "x86_64":
                    args.extend(["--cross-compile", "--target", "x86_64-unknown-linux-gnu"])
                yield f"{arch}-{mode}-{form}", args


def measure(tree, env, task, args, log):
    with TemporaryDirectory(dir=tree.parent) as scratch, log.open("wb") as stream:
        local = dict(env, TMPDIR=scratch, CRYSTAL_CACHE_DIR=f"{scratch}/cache")
        begin = monotonic_ns()
        result = subprocess.run(
            ["crystal", *args], cwd=tree, env=local,
            stdout=stream, stderr=subprocess.STDOUT,
        )
        metrics = {"ns": monotonic_ns() - begin}
        if result.returncode:
            raise RuntimeError(f"{task} failed, see {log}")
        if task.startswith("x86_64-"):
            metrics["bytes"] = object_size(tree / "consumer.o")
        elif task.startswith("arm64-"):
            metrics["bytes"] = (tree / "consumer").stat().st_size
        return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--candidate")
    parser.add_argument("--base", default="835faa5")
    parser.add_argument("--task", action="append", choices=list(dict(tasks())),
                        help="recheck only the named task (repeatable). Omit for the full budget.")
    options = parser.parse_args()
    selected = {k: args for k, args in tasks() if not options.task or k in options.task}
    sources = {"base": options.base, "reference": "d58a4d1"}
    if options.candidate:
        sources["candidate"] = options.candidate
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CRYSTAL_", "SIMD_"))}
    env["PATH"] = "/opt/homebrew/bin:" + env["PATH"]
    env["MACOSX_DEPLOYMENT_TARGET"] = "26.0"
    compiler = output("crystal", "--version", env=env)
    if "aarch64-apple-" not in compiler:
        parser.error("expected native macOS ARM64 compiler")
    options.out.mkdir(parents=True)
    with TemporaryDirectory(dir="/tmp") as work:
        trees = {label: Path(work) / str(i) for i, label in enumerate(sources)}
        inputs = {k: snapshot(v, trees[k]) for k, v in sources.items()}
        info = dict(compiler=compiler, llvm_size=output(SIZE, "--version"),
                    sources=inputs, tasks=selected, deployment="26.0")
        (options.out / "inputs.json").write_text(json.dumps(info, indent=2) + "\n")
        data = {}
        with (options.out / "runs.jsonl").open("w") as rows:
            # Rotate the first build. With three inputs each occupies
            # each position once for every task, including the cold suite.
            order = list(trees)
            for run in range(1, 4):
                for task, args in selected.items():
                    for label in order:
                        tree = trees[label]
                        log = options.out / f"{run}-{task}-{label}.log"
                        result = measure(tree, env, task, args, log)
                        row = dict(run=run, task=task, source=label, **result)
                        print(json.dumps(row), file=rows, flush=True)
                        print(run, task, label, result, flush=True)
                        for metric, value in result.items():
                            data.setdefault(f"{task}-{metric}", {}).setdefault(label, []).append(value)
                order = order[1:] + order[:1]
        medians = {key: {k: median(v) for k, v in samples.items()} for key, samples in data.items()}
        failures = [key for key, values in medians.items() if options.candidate and
                    10 * values["candidate"] > 11 * min(values["base"], values["reference"])]
        summary = dict(medians=medians, over_budget=failures)
        (options.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if failures:
            raise SystemExit(f"Over budget: {', '.join(failures)}")


if __name__ == "__main__":
    main()
