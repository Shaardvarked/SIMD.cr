"""Build the paired observers for layout review only. No staging, launches or approvals."""
import json
from pathlib import Path, PureWindowsPath as Win
from tempfile import TemporaryDirectory

import controls
from inventory import require
import libraries
import pair_sources
import prerequisite_build as links
import prerequisite_observer as observer


def _matrix():
    for experiment, sides in pair_sources.PAIRS.items():
        for mode in controls.MODES:
            for side in sides:
                yield experiment, mode, side


def build(out, record):
    seals = links.harness()
    out.mkdir()
    with TemporaryDirectory(prefix="w4-prerequisite-") as tmp:
        parent = Path(tmp).resolve()
        pair_sources.exports(parent)
        sources = {(experiment, side): links.install_harness(parent/experiment/side, seals)
                   for experiment, sides in pair_sources.PAIRS.items() for side in sides}
        for experiment, mode, side in _matrix():
            print("Building paired observer", experiment, mode, side, flush=True)
            links.capture_image(out/experiment/mode/side/"companion", sources[experiment, side],
                                mode, "companion", record["stack"])


def _members(root, names):
    require(root.is_dir() and not root.is_symlink() and {p.name for p in root.iterdir()} == set(names),
            "paired observer directory "+root.name)


def review(out, record):
    """Reconstruct every fingerprint from the COFF, PE, map and ordered link evidence."""
    stack = record["stack"]
    pins = json.loads(controls.PINS.read_bytes())
    imports = pins["crystal_imports"].get(stack["crystal_sha256"])
    require(imports and imports.keys() == libraries.IMPORTS, "unknown paired compiler imports")
    _members(out, pair_sources.PAIRS)
    for experiment, sides in pair_sources.PAIRS.items():
        _members(out/experiment, controls.MODES)
        for mode in controls.MODES:
            _members(out/experiment/mode, sides)
    proofs, caches, roots, images = {}, set(), set(), {}
    common = None
    for experiment, mode, side in _matrix():
        key = f"{experiment}/{mode}/{side}"
        _members(out/key, {"companion"})
        folder = out/key/"companion"
        require(not folder.is_symlink() and not any(p.is_symlink() for p in folder.rglob("*")),
                "linked pair archive member")
        image, _, objects, build = links.read(folder, "companion", mode, stack)
        source = Win(build["source_root"])
        roots.add(source.parents[1])
        require(len(roots) == 1 and source.parts[-2:] == (experiment, side), "wrong observer export "+key)
        cache = Win(build["cache"]).parent
        require(cache not in caches, "reused paired observer cache "+key)
        caches.add(cache)
        # P belongs to both experiments. Equal bytes are fine for that exact mode and side.
        require(images.setdefault(build["image"], (mode, side)) == (mode, side), "reused observer image "+key)
        libs = build["libraries"]
        require(all(libs.get(name) == sha for name, sha in imports.items()) and
                (common is None or libs == common), "paired observer library drift "+key)
        common = libs
        proofs[key] = dict(observer.verify(folder, image, objects, side), build=build)
    return proofs
