"""Win64 W1b static qualification. No program is launched or unwound."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import iced_x86 as ix
from w1a_binary import EXECUTE, require
from w1a_build import clean_env, digest, link_manifest, record, verify_inputs, write, HERE, TARGET
from w1b_calls import Calls, contracts
from w1b_frame import analyze, Frame, LABEL
from w1b_graph import Graph, catalog, decode, wide, ROOT_PREFIX
from w1b_identity import expected, identity, verify_inventory
from w1b_image import Linked
from w1b_receipts import verify_matrix

MODES = {"S1": ["--release", "--no-debug"], "S2": ["--release"],
         "S3": ["--release", "--debug"], "S4": ["-O0", "--single-module", "--debug"],
         "M1": [], "M2": ["-O3"], "M3": ["-O3", "--no-debug"]}
CHALLENGES = {"fp": ["--release", "--no-debug", "--frame-pointers", "always"],
              "v3": ["--release", "--no-debug", "--mcpu", "x86-64-v3"]}
PROBES = {"distances": (17,26), "adjacent": (14,17), "codegen": (176,215)}


def build(directory, probe, mode, crystal, native, *, helpers=()):
    require(probe in PROBES and mode in {**MODES, **CHALLENGES}, "unknown selector")
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    cache = directory / "cache"
    cache.mkdir()
    exe, mapfile = directory / "probe.exe", directory / "probe.map"
    opts = {**MODES, **CHALLENGES}[mode].copy()
    multi = mode.startswith("M")
    helpers = list(helpers)
    if native or multi or helpers:
        opts += ["--link-flags", subprocess.list2cmdline(
            list(map(str,helpers)) + (["bcrypt.lib"] if helpers else []) +
            ["/MAP:"+str(mapfile)] + (["/OPT:REF","/OPT:ICF"] if mode=="M3" else []))]
    else:
        opts += ["--cross-compile"]
        if "--single-module" not in opts:
            opts += ["--single-module"]
    cmd = [crystal, "build", str(HERE/("w1c_probe.cr" if helpers else "w1b_probe.cr")), "-Dw1b_"+probe, "--verbose",
           *([] if native else ["--target", TARGET]), *opts, "-o", str(exe)]
    env = dict(clean_env(), CRYSTAL_CACHE_DIR=str(cache))
    run = subprocess.run(cmd, env=env, cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = run.stdout.decode(errors="replace")
    (directory/"build.log").write_bytes(run.stdout)
    if (multi or helpers) and not native:
        require(run.returncode and "Could not execute linker: " in log and "cl.exe" in log,
                "expected missing MSVC on cross host")
    else:
        require(run.returncode == 0, "build failed: " + log[-500:])
    if native or multi or helpers:
        link, paths = link_manifest(log, cache, "M3" if mode=="M3" else "S1", helpers, exe, mapfile,
                                    native, debug=mode in {"S2","S3","S4","M1","M2"}, multi=multi)
    else:
        paths = list(directory.rglob("*.obj"))
        require(len(paths)==1, "missing or repeated cross object")
        link = None
    receipt = dict(command=cmd, probe=probe, mode=mode, native=native, link=link,
                   inputs=[record(p) for p in paths]+(link["responses"] if link else [])+
                          (link.get("library_files",[]) if link else []))
    if helpers:
        receipt.update(objects=list(map(str,paths)))
        paths = paths[:-len(helpers)]
    if native:
        receipt.update(image=record(exe), map=record(mapfile))
        verify_inputs(receipt)
    write(directory/"inputs.json", receipt)
    return paths, receipt


def root_set(probe, index, *, frozen=False):
    require(probe in PROBES, "unknown selector " + probe)
    roots = set(contracts()["roots"][probe])
    require(len(roots)==PROBES[probe][0], "wrong root manifest size")
    if frozen:
        require(probe=="distances", "frozen replay requires distances")
        roots = {n for n in roots if not n.endswith("_u64") and not n.startswith(
            ("probe_tanimoto_", "probe_l2_f", "probe_cosine_distance"))}
        require(len(roots)==9, "wrong historical roots")
    actual = {n for n in index if n.startswith(ROOT_PREFIX)}
    require(actual == roots, f"root set mismatch: {sorted(actual ^ roots)}")
    return roots


def inventory(index, sections, probe, mode, *, frozen=False):
    roots = root_set(probe, index, frozen=frozen)
    kernels = expected(probe)
    require(len(kernels)==PROBES[probe][1], "wrong kernel inventory size")
    selected = [name for name in index if name.startswith(("*SIMD::X86::AVX2::","*SIMD::X86::AVX512::"))
                or (name.startswith("*SIMD::X86::Distances::") and "_avx" in name.split("<")[0])]
    verify_inventory(probe, selected, mode=mode)
    calls = Calls(index)
    scope, routes = {}, {}
    for root in sorted(roots):
        todo, seen = [root], set()
        while todo:
            name = todo.pop()
            if name in seen:
                continue
            seen.add(name)
            if name not in scope:
                try:
                    scope[name] = calls.body(name)
                except ValueError as err:
                    raise ValueError(f"{name}: {err}") from err
            g = scope[name]
            todo.extend(n for n in (*g.calls.values(),*g.tails.values()) if n.startswith("*SIMD::"))
        routes[root] = sorted(seen & kernels)
    require(kernels <= scope.keys(), f"missing reachable kernels: {sorted(kernels-scope.keys())}")
    # Independently inventory wide instructions even outside SIMD namespaces.
    # Each framed code extent comes from .pdata, not a displayed section label.
    other = {}
    callers = defaultdict(set)
    for name, sym in index.items():
        sec = sym.section
        if name in scope:
            g = scope[name]
            for pc,target in {**g.calls,**g.tails}.items():
                if target in kernels:
                    callers[target].add((sec,pc+1))
            continue
        last = sec.frames[sym.offset][0] if sym.offset in sec.frames else sym.limit()
        code = sec.data[sym.offset:last]
        extra = [i.ip-sym.offset for i in ix.Decoder(64, code, ip=sym.offset) if wide(i)]
        if extra:
            other[name] = extra
    for sec in sections:
        if sec.flags & EXECUTE:
            for field,(kind,ref) in sec.relocs.items():
                n = decode(ref.name)
                if n in kernels:
                    require(kind==4 and (sec,field) in callers[n], "unaccounted incoming edge "+n)
    require(mode=="v3" or not other, f"unclassified wide bodies: {list(other)[:5]}")
    return roots, kernels, scope, routes, calls, other


def state_key(s):
    return (s.depth,tuple(sorted(LABEL[r] for r in s.dirty)),s.aliases,s.spills,s.x87)


def check_routes(probe, mode, version, routes, bodies, *, frozen=False):
    # Ordered target identities and table entries guard against permutations
    # even when two typed kernels have byte-identical assembly.
    locks = json.loads((HERE / "w1b_routes.json").read_text())[probe]
    kernels = sorted(expected(probe))
    for root, targets in routes.items():
        require(targets == [kernels[i] for i in locks["routes"][root]], "wrong routes for " + root)
    if frozen or mode == "v3":
        return
    calls = {}
    tables = {}
    for n,b in bodies.items():
        require(b["identity"] or not b["wide"], "unexpected wide wrapper " + n)
        calls[n] = sorted((int(pc)-b["start"],kind,t) for kind in ("calls","tails")
                          for pc,t in b[kind].items() if t.startswith("*SIMD::"))
        if b["targets"]:
            tables[n] = sorted((int(pc)-b["start"],[x-b["start"] for x in targets])
                               for pc,targets in b["targets"].items())
    data = json.dumps([calls,tables], sort_keys=True, separators=(",",":")).encode()
    actual = hashlib.sha256(data).hexdigest()
    require(actual == locks["edges"][version+"/"+mode], "unexpected call or table layout " + actual)
    if mode.startswith("M"):
        require(any(bodies[n]["object"] != bodies[t]["object"] for n in calls
                    for _,_,t in calls[n]), "missing cross-module edge")


def seal(g, model, start):
    # Each row is addressed by (image digest, logical body, range,
    # offset, kind, state ID). Each distinct inherited state at a
    # call return remains separate from the ordinary instruction case.
    states, rows = {}, []
    for pc,s,kind,wrong,extent,origin in model["cases"]:
        key = state_key(s)
        state = states.setdefault(key,len(states))
        # Distinct argument states can converge once volatile registers
        # and the outgoing slots are invalidated by the same call.
        parent = states[state_key(origin)] if origin is not None else None
        rows.append((start + pc-g.start, kind, state, parent, extent, wrong))
    require(len({r[:4] for r in rows})==len(rows), "duplicate case key")
    # A case plus the path through this state graph determines the
    # originating edge and all reachable exits without unrolling loops.
    indices = {(pc,s):j for j,(pc,s,k,*_) in enumerate(model["cases"]) if k=="instruction"}
    edges = [[j+1] if dst is None else [indices[pair] for pair in dst]
             for j,dst in enumerate(model["successors"])]
    require(len(edges)==len(rows), "missing case successors")
    return dict(states=list(states), cases=rows, successors=edges)


def inspect(paths, probe, mode, version, *, image=None, mapfile=None, frozen=False, baseline=False):
    index, sections = catalog(paths)
    roots, kernels, scope, routes, calls, other = inventory(index, sections, probe, mode, frozen=frozen)
    linked = Linked(image, mapfile, sections, index) if image else None
    summary = Counter()
    holds, bodies, defects = {}, {}, {}
    for name,g in sorted(scope.items()):
        try:
            data = identity(probe,g.sym,g.reached,mode=mode,compiler=version,
                            baseline=baseline) if name in kernels else None
            model = analyze(g,index,calls=calls)
            frame = model["frame"]
            placement = linked.verify(g,frame) if linked else None
            start = placement["start"] if linked else g.start
            cases = seal(g,model,start)
            summary.update(bodies=1, instructions=len(g.reached), tables=len(g.tables),
                           exits=len(g.exits), calls=len(g.calls), leaves=int(not g.frame),
                           cases=len(cases["cases"]), post_calls=sum(k!='instruction' for _,k,*_ in cases["cases"]),
                           kernels=int(bool(data)), late=len(model["issues"]), wrong_pcs=len(model["bad"]),
                           wrong_cases=sum(bool(r[-1]) for r in cases["cases"]), roots=int(name in roots))
            if model["issues"] or model["bad"]:
                defects[name] = dict(late=model["issues"], pcs=sorted(model["bad"]))
            bodies[name] = dict(object=g.section.path.name, section=g.section.index, storage=g.sym.storage,
                start=g.start, end=g.end, linked=placement, identity=data, frame=frame.info,
                saves={LABEL[r]:slot for r,slot in frame.saves.items()}, depth=frame.depth,
                code_end=g.code_end, call_lengths={pc:g.ins[pc].len for pc in g.calls},
                padding=g.padding, exits=sorted(g.exits), calls=g.calls, noreturn=sorted(g.noreturn),
                tails=g.tails, targets={pc:list(t.targets) for pc,t in g.tables.items()},
                wide=[i.ip-g.start for i in g.reached if wide(i)], **cases)
        except (ValueError, KeyError) as e:
            if mode!="v3":
                raise ValueError(f"{name}: {e}") from e
            holds[name] = str(e)
    check_routes(probe, mode, version, routes, bodies, frozen=frozen)
    # Every body consulted for a pointer contract, argument extent or
    # forwarded read participates in the link proof, even outside SIMD.
    forwarded = calls.forwarded()
    if mode in MODES and not frozen:
        fingerprint = hashlib.sha256(json.dumps(forwarded,sort_keys=True).encode()).hexdigest()
        require(fingerprint == contracts()["forwarded"]["/".join((version,mode,probe))],
                "unexpected forwarded helper code " + fingerprint)
    helpers = {}
    for name in sorted(calls.cache.keys() - scope.keys()):
        g = calls.cache[name]
        helpers[name] = dict(object=g.section.path.name, section=g.section.index, start=g.start, end=g.end,
                             linked=linked.verify(g,Frame(g)) if linked else None)
    if mode in MODES:
        require(not holds and summary["kernels"]==len(kernels) and summary["roots"]==len(roots),
                "incomplete mandatory coverage")
        require(summary["post_calls"]>=summary["calls"], "missing post-call cases")
        require(probe=="distances" or not defects, "strict probe regression")
    return dict(probe=probe, mode=mode, compiler=version, objects=len(paths),
                prediction_reason="Unrecognized epilog applies the full unwind record after stack release",
                image_sha256=digest(image) if image else None, totals=dict(summary),
                routes=routes, defects=defects, holds=holds, external_wide=other,
                helper_bounds=[[n,pc,reg,*extent] for (n,pc,reg),extent in sorted(calls.bounds.items())],
                helper_contracts=forwarded, helpers=helpers, bodies=bodies)


def emit(folder, report):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/"cases.json.gz"
    with gzip.GzipFile(str(target), "wb", compresslevel=5, mtime=0) as out:
        out.write(json.dumps(report, separators=(",",":"),sort_keys=True).encode())
    row = {k:v for k,v in report.items() if k not in ("bodies","helpers","routes","helper_bounds","helper_contracts","fixtures","startup")}
    row["helpers"] = len(report["helpers"])
    row["seal"] = digest(target)
    row["bounds"] = len(report["helper_bounds"])
    row["linked"] = report["image_sha256"] is not None
    write(folder/"result.json", row)
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--crystal", default="crystal")
    p.add_argument("--native", action="store_true", help="static analysis of real MSVC images on Windows")
    p.add_argument("--challenges", action="store_true", help="also record excluded fp and v3 cross-builds")
    args = p.parse_args(argv)
    require(args.native == (os.name=="nt"), "select --native only on Windows")
    require(not args.native or platform.machine().lower()=="amd64" and not args.challenges, "expected Windows x64")
    dest = args.out.resolve()
    dest.mkdir(parents=True)
    crystal = shutil.which(args.crystal)
    version = subprocess.check_output([crystal,"--version"],text=True)
    major = re.search(r"LLVM: (\d+)",version)[1]
    modes = {**MODES,**(CHALLENGES if args.challenges else {})}
    summary = dict(status="held", host=platform.platform(), native=args.native,
                   revision=os.getenv("GITHUB_SHA"), run_id=os.getenv("GITHUB_RUN_ID"),
                   sources={p.name:digest(p) for pattern in ("w1*.py","w1b*.json","w1b*.cr","distances.cr")
                            for p in sorted(HERE.glob(pattern))},
                   crystal=version, compiler=record(Path(crystal)), iced=importlib.metadata.version("iced-x86"),
                   rows={}, errors={})
    for mode in modes:
        for probe in PROBES:
            key = mode+"/"+probe
            folder = dest/key
            try:
                paths, receipt = build(folder, probe, mode, crystal, args.native)
                kwargs = dict(image=receipt["image"]["path"],mapfile=receipt["map"]["path"]) if args.native else {}
                report = inspect(paths, probe, mode, major, **kwargs)
                if args.native:
                    verify_inputs(receipt)
                row = emit(folder,report)
                row["inputs_sha256"] = digest(folder/"inputs.json")
                summary["rows"][key] = row
                print(key, row["totals"], "challenge holds", len(row["holds"]),flush=True)
            except (ValueError, KeyError, OSError, subprocess.SubprocessError) as err:
                summary["errors"][key] = str(err)
                print(key, "HELD", str(err)[:800],flush=True)
            write(dest/"summary.json", summary)
    if not summary["errors"] and len(summary["rows"])==len(modes)*len(PROBES):
        summary["verified"] = verify_matrix(dest, summary, modes, PROBES)
        summary["status"]="static_complete"
    write(dest/"summary.json",summary)
    return int(summary["status"]!="static_complete")


if __name__ == "__main__":
    sys.exit(main())
