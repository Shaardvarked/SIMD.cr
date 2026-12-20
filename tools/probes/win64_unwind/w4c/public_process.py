"""Prepare and grade the Windows H1 public observer. No CLI or qualification credit.

This executable observes Slice semantics, selection traces and guard pages.
Internal work paths and the ordinary consumer require distinct observations.
A separate review must pin the exact builds before any executable may launch.
"""
from collections import defaultdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import json
import os
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import controls
import inventory as inv
import numerical_plan
import pair_sources
import public_observer as observer
from capture import MODES
from inventory import decode, digest, encode, require
from positions import INDEX
from prerequisites import OBLIGATIONS
from w1a_binary import Image
from w1a_build import clean_env

SOURCE = "tools/probes/win64_unwind/w4c/public_validation.cr"
VALUE_SOURCE = "tools/probes/win64_unwind/w4c/numeric_calls.cr"
SUPPORT = "spec/support/guard_page.cr"
EXE = "public.exe"
KINDS = {"slice", "calibrate-start", "calibrate-end", "guard-start", "guard-end", "matrix", "stderr"}


def _sources():
    return {k:(inv.ROOT/k).read_bytes().replace(b"\r\n", b"\n") for k in (SOURCE, SUPPORT)}


def value_source():
    data = (inv.ROOT/VALUE_SOURCE).read_bytes().replace(b"\r\n", b"\n")
    require(digest(data) == numerical_plan.W4N2_OBSERVER, "unreviewed numerical observer")
    return data


def _cases():
    return list(product(observer.OPS, observer.BACKENDS, observer.lengths()))


def _input():
    return "".join(f"{op}\t{backend}\t{n}\n" for op, backend, n in _cases()).encode()


def _source(root, manifest, key):
    raw = (root/key).read_bytes()
    require(digest(raw) == manifest["sources"][key], "public source " + key)
    return json.loads(raw)


def declaration(root, manifest):
    p = _source(root, manifest, "public/public-cases.json")
    fields = ("roots","route_input","backends","masks","validation","lengths","trace","cases")
    return dict({k:p[k] for k in fields},
                guard={k:p["guard"][k] for k in ("positive","calibrations")})


def _frozen(root):
    if root.is_file():
        import baseline_inputs
        manifest, table, p = baseline_inputs.public(root)
    else:
        packet = (root/"obligations/obligations.json.gz").read_bytes()
        require(digest(packet) == OBLIGATIONS, "Gate B public obligations")
        manifest = json.loads(gzip.decompress(packet))
        require(manifest["index"] == INDEX, "public static identity")
        table = _source(root, manifest, "public/routes.json")["G"]
        p = declaration(root, manifest)
    require(table["tree"] == inv.SOURCE and tuple(p["roots"]) == observer.OPS
            and set(table["routes"]) == set(observer.OPS) and p["route_input"] == "G"
            and tuple(p["backends"]) == observer.BACKENDS and tuple(p["masks"]) == observer.MASKS
            and p["validation"] == observer.validation_ids() and p["lengths"] == observer.lengths()
            and p["guard"]["positive"] == p["lengths"][1:]
            and p["guard"]["calibrations"] == observer.calibrations()
            and p["trace"] == [False, True] and p["cases"] == len(_cases())*len(p["masks"])*2,
            "public assignment disagreement")
    return manifest, table


def _intervals(table, cpu):
    """Host-specific Gate B stream values. Unsupported guard routes execute zero cases."""
    result = {}
    for mask in observer.MASKS:
        live = observer.features(cpu, mask)[1]
        for guards in (False, True):
            sizes = observer.lengths()[int(guards):]
            segments = []
            for op in observer.OPS:
                cuts = {1, *(n for _, _, n, _ in table["routes"][op])}
                starts = sorted({0, *(sizes.index(n) for n in cuts)})
                for backend in observer.BACKENDS:
                    for lo, hi in zip(starts, starts[1:]+[len(sizes)], strict=True):
                        route = observer.select(table, op, backend, sizes[lo], live)
                        require(route == observer.select(table, op, backend, sizes[hi-1], live),
                                "nonconstant public route")
                        segments.append((op, backend, lo, hi, route))
            result[mask, guards] = segments
    return result


def _schedule(rows, intervals):
    bins = defaultdict(dict)
    for uid, row in rows.items():
        kind = row["key"][5]
        if kind not in KINDS:
            continue
        name = "validation-list" if kind == "slice" else kind
        key = name, row["mask"], row["coordinates"].get("trace", False)
        bins[key][uid] = row
    assignments = []
    for kind, mask, trace in observer.assigned_runs():
        group = bins.pop((kind, mask, trace), {})
        reason = "incomplete public schedule " + kind
        require(len(group) == (18 if kind == "validation-list" else 1), reason)
        argv = ["--"+kind]
        records = sum(row["count"] for row in group.values())
        guards = kind.startswith("guard-")
        if guards:
            argv.extend(map(str, observer.lengths()[1:]))
            # The frozen guard count assumes a full host. Qualify only the
            # actual supported backends, leaving cross-host coverage open.
            records = sum(hi-lo for _,_,lo,hi,suffix in intervals[mask, True] if suffix != "reject")
        values = {uid:row["expected"] for uid,row in group.items()}
        if guards or kind == "matrix":
            uid, = values
            # Gate B hashes canonical JSON without a trailing line terminator.
            values[uid] = digest(encode([values[uid], intervals[mask, guards]])[:-1])
        assignments.append(dict(kind=kind, mask=mask, trace=trace, expected=values,
                                arguments=argv, records=records))
    require(not bins and len(assignments) == 68, "unexpected public schedule")
    return assignments


def _build_plan(inventory, sources, pins):
    require(inventory["context"]["source"] == inv.SOURCE, "public source tree")
    modes = {mode:dict(flags=list(flags)) for mode, flags in MODES.items()}
    modes["M3"]["flags"].extend(["--link-flags", "/OPT:REF /OPT:ICF"])
    return dict(runtime=pins["guard_runtime"], compiler=inventory["stack"]["crystal_sha256"],
                sources={name:digest(body) for name,body in sources.items()}, modes=modes)


def _assignment(gate_b, inventory):
    pins = json.loads(controls.PINS.read_bytes())
    controls.admit(inventory, inventory["context"], inventory["job"], pins)
    build = _build_plan(inventory, _sources(), pins)
    manifest, table = _frozen(gate_b)
    intervals = _intervals(table, inventory["cpu"])
    for mode, spec in build["modes"].items():
        spec["launches"] = _schedule(manifest["scopes"]["baseline/23/"+mode], intervals)
    assignment = dict(schema="w4-public-observer-2", source=inv.SOURCE, inventory=digest(encode(inventory)),
                      obligations=OBLIGATIONS, stdin=digest(_input()), **build,
                      held=["target dispatch witnesses", "instrumented path markers", "delegation chains",
                            "ordinary image correspondence", "cross-host interval coverage"],
                      qualification_credit=False)
    return assignment, table


def plan(gate_b, inventory):
    return _assignment(gate_b, inventory)[0]


def verify_host(inventory):
    require(sys.platform == "win32" and os.environ.get("GITHUB_JOB") == inventory["job"]
            and os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted"
            and os.environ.get("RUNNER_ARCH") == "X64" and inv.actions_context() == inventory["context"]
            and inv.stack.collect() == inventory["stack"], "public native host")
    with TemporaryDirectory(prefix="w4-public-cpu-") as scratch:
        require(inv.cpu.collect(Path(scratch)) == inventory["cpu"], "public native CPU")


def _images(root, runtime):
    members = {EXE, *runtime}
    require(root.is_dir() and not root.is_symlink()
            and {p.name for p in root.iterdir()} == set(MODES), "public layout membership")
    images = {}
    for mode in MODES:
        folder = root/mode
        require(folder.is_dir() and not folder.is_symlink()
                and {p.name for p in folder.iterdir()} == members,
                "public layout files")
        for item in folder.iterdir():
            require(item.is_file() and not item.is_symlink(), "public layout file type")
            if item.name != EXE:
                require(digest(item.read_bytes()) == runtime[item.name], "public runtime drift")
        Image(folder/EXE)
        images[mode] = digest((folder/EXE).read_bytes())
    return images


def observer_layout(root, assignment, *, prepared):
    return dict(assignment=digest(encode(assignment)),
                images=_images(root, assignment["runtime"] if prepared else {}))


def review_builds(out):
    """Read every PE as data and retain whole-file hashes, including debug and timestamp bytes."""
    require(out.is_dir() and not out.is_symlink() and {p.name for p in out.iterdir()} == {"public","values"},
            "expected both H1 observer families")
    public = _images(out/"public", {})
    values = _images(out/"values", {})
    require(set(public.values()).isdisjoint(values.values()), "shared H1 observer images")
    return dict(public_images=public, value_images=values)


def commission(out, record, *, side=None):
    """Build with the staging recipe. Never copy runtime libraries to the build-only archive."""
    pins = json.loads(controls.PINS.read_bytes())
    require(record["stack"]["crystal_sha256"] in pins["crystal_imports"], "unknown H1 compiler")
    out.mkdir(parents=True)
    for family, sources, entry in (("public", _sources(), SOURCE),
                                    ("values", {VALUE_SOURCE:value_source()}, VALUE_SOURCE)):
        build_observers(out/family, record, _build_plan(record, sources, pins), sources, entry, prepared=False, side=side)
    return review_builds(out)


def prepare(out, gate_b, inventory):
    """Build seven isolated candidates without launching any. The seal needs external review."""
    assignment = plan(gate_b, inventory)
    build_observers(out,inventory,assignment,_sources(),SOURCE)
    layout = observer_layout(out, assignment, prepared=True)
    return dict(prepared=str(out), assignment=layout["assignment"], seal=digest(encode(layout)))


def _command(compiler, entry, flags, target):
    # Keep the shared linker setting separate from mode-specific options.
    args = list(flags)
    if "--link-flags" in args:
        args[args.index("--link-flags")+1] += " /Brepro"
    else:
        args.extend(["--link-flags", "/Brepro"])
    return [str(compiler), "build", entry, *args, "-o", str(target)]


def export_observer(root,side):
    if side is None:
        pair_sources.exports(root)
    else:
        from pilot_sources import commissioning
        commissioning.export(root,side=side)
    return root/"p-g/G"


def build_observers(out, inventory, assignment, sources, entry, *, prepared=True, side=None):
    """Build one family of public Crystal observers from a checked source export."""
    require(not prepared or side is None,"pilot export is build-only")
    verify_host(inventory)
    compiler = Path(shutil.which("crystal.exe")).resolve(strict=True)
    require(digest(compiler.read_bytes()) == assignment["compiler"], "public compiler")
    out = out.absolute()
    out.mkdir(parents=True, exist_ok=False)
    # Crystal embeds cache paths in .rdata. A fresh, fixed path per family
    # lets the two hosted allocations compare all bytes without normalization.
    root = Path(os.environ["RUNNER_TEMP"]).resolve(strict=True)/("w4-"+Path(entry).stem)
    root.mkdir()
    try:
        work = export_observer(root,side)
        for name, data in sources.items():
            require(digest(data) == assignment["sources"][name], "public source drift")
            (work/name).parent.mkdir(parents=True, exist_ok=True)
            (work/name).write_bytes(data)
        for mode, spec in assignment["modes"].items():
            print("Building observer", entry, mode, flush=True)
            folder = root/mode
            folder.mkdir()
            env = dict(clean_env(), CRYSTAL_CACHE_DIR=str(root/"cache"/mode))
            subprocess.run(_command(compiler, entry, spec["flags"], folder/EXE),
                           cwd=work, env=env, timeout=600, check=True)
            # The prepared tree is private to the allocation. Drop PDBs, logs
            # and intermediates. Runtime DLLs never enter the capture.
            (out/mode).mkdir()
            for name, expected in assignment["runtime"].items():
                require(controls.sha(folder/name) == expected, "public runtime drift at build")
                if prepared:
                    shutil.copyfile(folder/name, out/mode/name)
            shutil.copyfile(folder/EXE, out/mode/EXE)
    finally:
        shutil.rmtree(root)


def _admit(root, assignment, approved, *, prepared=False):
    require(type(approved) is dict and set(approved) == {"prepared", "assignment", "seal"}
            and approved["assignment"] == digest(encode(assignment)), "missing public assignment review")
    layout = observer_layout(root, assignment, prepared=prepared)
    require(digest(encode(layout)) == approved["seal"], "unreviewed public layouts")
    return layout


def collect(out, gate_b, inventory, approved=None, *, diagnostics=None, challenge=None, pids=None):
    """Capture only after approval of this assignment and these exact seven images."""
    from public_capture import execute
    assignment, table = _assignment(gate_b, inventory)
    require(approved and approved.get("prepared"), "missing reviewed public layouts")
    prepared = Path(approved["prepared"])
    _admit(prepared, assignment, approved, prepared=True)
    verify_host(inventory)
    out = out.absolute()
    out.mkdir(parents=True, exist_ok=False)
    for mode in MODES:
        (out/"layouts"/mode).mkdir(parents=True)
        shutil.copyfile(prepared/mode/EXE, out/"layouts"/mode/EXE)
    layout = _admit(out/"layouts", assignment, approved)
    result = execute(out, layout, assignment, table, inventory["cpu"], _cases(), _input(),
                     prepared=prepared, diagnostics=diagnostics, challenge=challenge, pids=pids)
    _admit(prepared, assignment, approved, prepared=True)
    _admit(out/"layouts", assignment, approved)
    return result


def replay(out, gate_b, inventory, approved=None, *, diagnostics=None, challenge=None, pids=None):
    """Reconstruct the frozen schedule and grade every archived process without native execution."""
    from public_capture import execute
    assignment, table = _assignment(gate_b, inventory)
    layout = _admit(out/"layouts", assignment, approved)
    return execute(out, layout, assignment, table, inventory["cpu"], _cases(), _input(),
                   diagnostics=diagnostics, challenge=challenge, pids=pids)
