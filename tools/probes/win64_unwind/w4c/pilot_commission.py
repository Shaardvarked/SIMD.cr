"""Reproducible H1 and pilot builds. Only the inventory helper may run on Windows."""

from contextlib import contextmanager
import json
from pathlib import Path, PureWindowsPath
import shutil
from tempfile import TemporaryDirectory

import capture
import commission_observers as observers
import controls
import entry_products
import gate_driver
import guards
from inventory import MEMBER, digest, encode, require
import layout
import path_wrappers
from pilot_sources import commissioning as sources
import public_process
import status_linked
import supplement_build as products

TAG = "[w4-pilot-build]"
MESSAGE = "[w4-build-only] [w4-observers] " + TAG
SCHEMA = "w4-pilot-commission-1"


def requested(message):
    if TAG not in message.casefold():
        return False
    require(message == MESSAGE, "expected exact pilot build-only request")
    return True


def admit(record, pins):
    ref = entry_products.reference()
    require(record["context"]["event"] == "push", "pilot builds require a push")
    identity = controls.admit(record, record["context"], record["job"], pins)
    require(
        identity["profile"] == ref["profile"] and identity["stack"] == ref["stack"],
        "pilot commissioning profile",
    )
    return ref


@contextmanager
def isolated_layout(side):
    # Keep each source export and its runtime outside the public artifact.
    with TemporaryDirectory(prefix="wd-") as scratch:
        temp = Path(scratch).resolve()
        require(sources.export(temp / side, side=side) == sources.SIDES[side], "layout source")
        harness = temp / side / "p-g/G/tools/probes/win64_unwind"
        shutil.copytree(capture.HARNESS, harness)
        runtime = temp / "runtime"
        runtime.mkdir()
        yield harness, runtime


def check_paths(folder, layouts, side, caches):
    for key in layouts["images"]:
        command = json.loads((folder / key / "inputs.json").read_bytes())
        cache = PureWindowsPath(command["link"]["cwd"]).parent
        path = PureWindowsPath(command["command"][2])
        expected = (
            side,
            "p-g",
            "G",
            "tools",
            "probes",
            "win64_unwind",
            *Path(capture.ROLES[key.split("/")[0]]).parts,
        )
        require(
            cache not in caches and path.parts[-len(expected) :] == expected,
            "source or cache " + key,
        )
        caches.add(cache)


def build(out, record, pins):
    admit(record, pins)
    for side in sources.SIDES:
        print("Building", side, sources.SIDES[side], flush=True)
        folder = out / side
        images = folder / "images"
        images.mkdir(parents=True)
        observers.build(images, record, pins, side=side)
        public_process.commission(images / "observers", record, side=side)
        guards.commission(images / "guard")
        with isolated_layout(side) as (harness, runtime):
            capture.build(folder / "layouts", runtime=runtime, source=harness)
            require(products.members(runtime) == pins["guard_runtime"], "layout runtime drift")


def check_images(actual, reference):
    require(actual.keys() == reference.keys(), "pilot image families")
    guard = reference["guard/S1"]
    require(
        set(actual.values()) & set(reference.values()) == {guard} and actual["guard/S1"] == guard,
        "changed guard or reused observer image",
    )


def _observers(root, side, fixture, ref, pins):
    trial = fixture["paths"] if side == "pilot" else None
    report = observers.inspect_build(root, trial=trial)
    listing = products.members(root)
    require(len(listing) == 78, "incomplete observer products")
    if side == "H1":
        entry_products.check_products(root, ref)
        require(report["observer_images"] == ref["all_images"], "H1 observer image drift")
    else:
        check_images(report["observer_images"], ref["all_images"])
    for mode in controls.MODES:
        path_wrappers.verify(root / "paths" / mode, report["path_proofs"][mode])
        status = status_linked.verify(
            root / "status" / mode / public_process.EXE, mode, report["status_sites"][mode]
        )
        require(len(status["operations"]) == 18, "incomplete pre-trace sites")
    for name in report["observer_images"]:
        role, mode = name.split("/")
        if role in ("public", "values"):
            image = root / "observers" / role / mode / public_process.EXE
        elif role == "guard":
            image = root / "guard" / guards.BINARY
        else:
            image = products._location(root, mode, "marked" if role == "companion" else role)
        system = (
            products.SYSTEM if mode in ("S1", "S2") else products.SYSTEM | {"shell32.dll", "ole32.dll"}
        )
        runtime = (
            products.runtime("marked", pins)
            if role in ("plain", "companion")
            else pins["guard_runtime"]
        )
        require(products._imports(image) == system | runtime.keys(), "observer imports " + name)
    return dict(products=listing, report=report)


def check_layouts(report, side, fixture, profile):
    helpers = gate_driver.helper_fingerprint(report)
    require(helpers == profile["baseline_images"]["helpers"], "startup helper change")
    signatures = {}
    for mode in controls.MODES:
        for role in layout.ROLES:
            key = role + "/" + mode
            bodies = report["images"][key]["bodies"]
            shapes = {n: bodies[n]["shape"] for n in layout.TARGETS}
            signatures[key] = digest(encode(shapes))
            require(
                signatures[key] == fixture["shapes"][side][mode],
                "wrong " + side + " code or unwind " + key,
            )
    return dict(helpers=helpers, targets=signatures, libraries=report["libraries"])


def inspect(root, record):
    pins = json.loads(controls.PINS.read_bytes())
    ref = admit(record, pins)
    fixture = sources.fixture()
    sources.verify()
    require(
        {p.name for p in root.iterdir()} == {MEMBER, "files.json", *sources.SIDES}
        and (root / MEMBER).read_bytes() == encode(record),
        "paired build members",
    )
    results = {}
    caches = set()
    for side in sources.SIDES:
        folder = root / side
        require({p.name for p in folder.iterdir()} == {"images", "layouts"}, "paired side members")
        images = _observers(folder / "images", side, fixture, ref, pins)
        layouts = layout.verify(folder / "layouts", stack=record["stack"], baseline=True)
        check_paths(folder / "layouts", layouts, side, caches)
        contract = check_layouts(layouts, side, fixture, pins["profiles"][ref["profile"]])
        require(
            all(
                contract["libraries"][name] == sha
                for name, sha in pins["crystal_imports"][record["stack"]["crystal_sha256"]].items()
            ),
            "layout imports",
        )
        results[side] = dict(source=sources.SIDES[side], **images, **contract)
    require(results["H1"]["libraries"] == results["pilot"]["libraries"], "different side libraries")
    return dict(inventory=record, matched_profile=True, fixture=sources.SHA, sides=results)


def differences(first, repeat):
    require(first["fixture"] == repeat["fixture"] == sources.SHA, "pilot fixture")
    require(first["sides"].keys() == repeat["sides"].keys() == sources.SIDES.keys(), "pilot sides")
    changed = []
    for side in sources.SIDES:
        a, b = first["sides"][side], repeat["sides"][side]
        if encode(a) != encode(b):
            changed.append(side)
    return changed
