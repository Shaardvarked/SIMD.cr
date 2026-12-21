"""Build timing observers on Windows. Only the pinned verifier and controller may launch them."""

import json
import os
from pathlib import Path
import shutil
import subprocess

import capture
import controls
from inventory import require
import pilot_sources
import timing_sources as sources
import pilot_timing as timing
import supplement_build as products
from w1a_build import clean_env, link_manifest, record

ENTRY = "tools/probes/win64_unwind/w4c/pilot_timing.cr"
EXE = "time.exe"
MAP = "time.map"


def modules(mode):
    opt = "o0" if mode in ("M1", "S4") else "o3"
    stems = ["_main"]
    if mode.startswith("M"):
        stems += ["P-ilotT-iming", "S-I-M-D-5858F-P-16", "S-I-M-D-5858H-alfF-loatD-etail"]
    # The last input always owns HalfFloatDetail, including in single-module modes.
    return [f"{name}.{opt}.obj" for name in stems]


def images(root):
    return {s: {m: root / s / m / EXE for m in sources.modes(s)} for s in sources.TREES}


def _command(compiler, mode, folder):
    flags = ["/Brepro", "/MAP:" + str(folder / MAP), *capture._options(mode)]
    return [
        str(compiler),
        "build",
        ENTRY,
        "--verbose",
        *capture.MODES[mode],
        "--link-flags",
        subprocess.list2cmdline(flags),
        "-o",
        str(folder / EXE),
    ]


def _mode(side, mode, work, folder, target, compiler, pins):
    folder.mkdir()
    image, table, cache = folder / EXE, folder / MAP, folder / "cache"
    result = subprocess.run(
        _command(compiler, mode, folder),
        cwd=work,
        env=dict(clean_env(), CRYSTAL_CACHE_DIR=str(cache)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    require(result.returncode == 0, "timing compilation failed " + result.stdout[-1200:])
    link, inputs = link_manifest(
        result.stdout,
        cache,
        "M3" if mode == "M3" else "S1",
        [],
        image,
        table,
        True,
        debug=mode not in ("S1", "M3"),
        multi=mode.startswith("M"),
    )
    capture.check_driver(link, mode, inputs, ["/Brepro"], record(image), record(table))
    stack = pins["profiles"][timing.PROFILE]["stack"]
    for kind, field in (("cl", "cl_sha256"), ("linker", "link_sha256")):
        require(link[kind]["sha256"] == stack[field], "changed timing tool " + kind)
    for name, expected in products.runtime("marked", pins).items():
        require(controls.sha(folder / name) == expected, "timing runtime drift " + name)
    objects = {p.name: p for p in inputs}
    names = modules(mode)
    require(len(objects) == len(inputs) and objects.keys() >= set(names), "timing module names")
    timing.check_module(objects[names[-1]], side, mode)
    target.mkdir(parents=True)
    for file in (image, table, *(objects[name] for name in names)):
        shutil.copyfile(file, target / file.name)


def build(root):
    pins = json.loads(controls.PINS.read_bytes())
    compiler = products.installed(pins, timing.PROFILE) / "crystal.exe"
    root.mkdir(parents=True)
    for side in sources.TREES:
        # A fixed, fresh directory is needed because Crystal embeds cache paths in .rdata.
        # Reuse the original pilot path only after removing its predecessor.
        stem = "pilot" if side == "original" else side
        scratch = Path(os.environ["RUNNER_TEMP"]).resolve(strict=True) / ("w4-time-" + stem)
        scratch.mkdir()
        try:
            tree = (
                sources.original(scratch) if side == "original"
                else pilot_sources.export(scratch, side=side)
            )
            require(tree == sources.TREES[side], "timing source")
            work = scratch / "p-g/G"
            entry = work / ENTRY
            entry.parent.mkdir(parents=True)
            entry.write_bytes(timing.OBSERVER.read_bytes().replace(b"\r\n", b"\n"))
            for mode in sources.modes(side):
                print("Building timing observer", side, mode, flush=True)
                _mode(side, mode, work, scratch / mode, root / side / mode, compiler, pins)
        finally:
            shutil.rmtree(scratch)


def verify(root):
    from pilot_timing_link import inspect

    listing = products.members(root)
    expected = {
        f"{side}/{mode}/{name}"
        for side in sources.TREES
        for mode in sources.modes(side)
        for name in (EXE, MAP, *modules(mode))
    }
    require(listing.keys() == expected, "timing product roster")
    pins = json.loads(controls.PINS.read_bytes())
    result = {}
    for side, modes in images(root).items():
        result[side] = {}
        for mode, image in modes.items():
            objs = [image.parent / name for name in modules(mode)]
            timing.check_module(objs[-1], side, mode)
            inspect(image, image.parent / MAP, objs, mode, pins)
            result[side][mode] = listing[f"{side}/{mode}/{EXE}"]
    sources.verify(result)
    return result


def stage(root, dest):
    """Stage in private scratch after the caller verifies all products against commissioning."""
    pins = json.loads(controls.PINS.read_bytes())
    dist = products.installed(pins, timing.PROFILE)
    runtime = products.runtime("marked", pins)
    dest.mkdir(parents=True)
    expected = {}
    for side, modes in images(root).items():
        for mode, image in modes.items():
            folder = dest / side / mode
            folder.mkdir(parents=True)
            for name, sha in {EXE: controls.sha(image), **runtime}.items():
                source = image if name == EXE else dist / name
                require(not source.is_symlink() and source.is_file(), "timing runtime member")
                shutil.copyfile(source, folder / name)
                expected[f"{side}/{mode}/{name}"] = sha
    require(products.members(dest) == expected, "private timing runtime drift")
    return images(dest)
