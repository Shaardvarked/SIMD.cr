"""Run only the W1a Win64 image-mapping experiment, never W1b or qualification.

python -I tools/probes/win64_unwind/w1a.py --native C:\\temp\\w1a-run
python3 -I tools/probes/win64_unwind/w1a.py --offline /tmp/w1a-run
"""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w1a_map
import w1a_live
from w1a_binary import require
from w1a_build import HERE, MODES, PILOTS, build, digest, record, verify_inputs, write


def tools(native, crystal):
    commands = [crystal, "clang", "llvm-objdump"]
    if not native:
        commands += ["llvm-nm", "llvm-dlltool", "lld-link"]
    result = {}
    for cmd in commands:
        path = shutil.which(cmd)
        require(path, f"missing tool: {cmd}")
        # Keep the lld-link entry point intact, even when it is a symlink.
        version = subprocess.check_output([path, "--version"], text=True, errors="replace") if cmd != "llvm-dlltool" else None
        result[cmd] = dict(path=path, sha256=digest(path), version=version and version.strip())
    return result


def sources():
    # Keep each attempt attributable even when the W1a files are untracked.
    root = HERE.parents[2]
    sources = sorted((root / "src").rglob("*.cr"))
    require(sources, "missing library sources")
    h = hashlib.sha256()
    for path in sources:
        h.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(bytes.fromhex(digest(path)))
    return dict(crystal_files=len(sources), library_sha256=h.hexdigest(),
                probe=[record(p) for p in sorted(HERE.glob("w1a*")) if p.is_file()])


def headers(path):
    if path is None:
        zig = shutil.which("zig")
        if zig:
            path = Path(zig).resolve().parents[1] / "lib/zig/libc/include/any-windows-any"
    require(path and (path / "windows.h").is_file() and (path / "bcrypt.h").is_file(),
            "offline capture needs --windows-headers DIR containing the MinGW headers")
    return path.resolve()


def rejected(label, reason, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except ValueError as exc:
        require(reason in str(exc), f"{label} rejected for an unrelated reason: {exc}")
        return str(exc)
    raise ValueError(f"negative control accepted: {label}")


def compare_controls(probe, ordinary):
    # Move the addresses of a pilot and its referenced targets together
    # by rebasing both the code and its referenced targets. Compare the real
    # pair first, then perturb one operand and one decoded save independently.
    moved = copy.deepcopy(ordinary)
    pilot = moved["pilots"][PILOTS[0]]
    for key in ("rva", "end", "interior", "unwind_rva", "pdata_rva"):
        pilot[key] += 4096
    for ref in pilot["calls"] + pilot["data"]:
        ref["instruction"] += 4096
        ref["target"] += 4096
    w1a_map.compare(probe, moved)
    mutated = copy.deepcopy(ordinary)
    row = mutated["pilots"][PILOTS[0]]
    code = bytearray.fromhex(row["code_hex"])
    code[0] ^= 1
    row["code_hex"] = code.hex()
    operand = rejected("changed pilot", "changed instructions", w1a_map.compare, probe, mutated)
    mutated = copy.deepcopy(ordinary)
    row = mutated["pilots"][PILOTS[1]]
    save = next((op for op in row["unwind"]["operations"] if op["op"] in (4, 5, 8, 9)), None)
    require(save and save["payload"], "no pilot save suitable for the changed-offset control")
    payload = bytearray.fromhex(save["payload"])
    payload[0] ^= 1
    save["payload"] = payload.hex()
    unwind = rejected("changed save", "changed unwind", w1a_map.compare, probe, mutated)
    return dict(moved="matched", instruction=operand, save_offset=unwind)


def cross_pair(retained, folded, builds):
    # This negative must still work when checking only the two pilot
    # addresses would accept either image. Verify the linked layout first.
    keep, fold = (builds[m] for m in ("retention", "S1"))
    pilots = {n: keep["pilots"][n]["rva"] for n in PILOTS}
    require(all(fold["pilots"][n]["rva"] == pilots[n] for n in PILOTS),
            "swapped maps require identical pilot RVAs")
    moved = [n for n in w1a_map.TWINS if keep["controls"][n] != fold["controls"][n]]
    require(moved, "swapped maps require a changed twin edge")
    # Verify the receipt separately from the real control edges. Keep the
    # expected hash when substituting a different file.
    checks = {}
    for a, b in ((retained, folded), (folded, retained)):
        wrong = copy.deepcopy(a)
        wrong["map"]["path"] = b["map"]["path"]
        receipt = rejected("swapped map receipt", "stale map", verify_inputs, wrong)
        # This check deliberately ignores the build receipt. Apply the
        # supplied map's alias rules to the actual image's two call sites.
        try:
            w1a_map.prove_controls(a["image"]["path"], b["map"]["path"], a["objects"], mode=b["mode"])
        except ValueError as exc:
            require(str(exc) in {f"wrong linked edge or map address for {n}" for n in moved},
                    f"swapped map rejected for an unrelated reason: {exc}")
            checks[a["mode"]] = dict(receipt=receipt, independent_mapping=str(exc),
                                     matched_pilot_rvas=pilots, changed_twins=moved)
        else:
            raise ValueError("accepted swapped image and map")
    return checks


def configuration(folder, mode, args):
    receipts, proofs = {}, {}
    for side in ("probe", "ordinary"):
        directory = folder / side
        receipt = build(directory, mode, side == "probe", args.crystal, args.native, args.windows_headers)
        receipts[side] = receipt
        proof = w1a_map.prove(receipt["image"]["path"], receipt["map"]["path"], receipt["objects"],
                              mode=mode, instrumented=receipt["instrumented"])
        require(proof["image_sha256"] == receipt["image"]["sha256"], "image changed during proof")
        verify_inputs(receipt)
        write(directory / "proof.json", proof)
        proofs[side] = proof

    probe, ordinary = proofs["probe"], proofs["ordinary"]
    comparison = w1a_map.compare(probe, ordinary)
    comparison["controls"] = compare_controls(probe, ordinary)
    gate = w1a_live.startup(receipts["probe"])
    request, expected = w1a_live.protocol(probe, gate)
    write(folder / "startup.json", gate)
    write(folder / "comparison.json", comparison)
    (folder / "live-request.txt").write_text(request, encoding="ascii")
    result = dict(mode=mode, status="offline_verified", native="unmeasured",
                  link_receipts={s: record(folder / s / "link.json") for s in proofs},
                  proof_files={s: record(folder / s / "proof.json") for s in proofs},
                  images={s: receipts[s]["image"]["sha256"] for s in proofs},
                  crystal_objects={s: receipts[s]["link"]["crystal_objects"] for s in proofs},
                  pilots={n: {k: p[k] for k in ("storage", "rva", "end", "interior", "unwind_rva")}
                          for n, p in probe["pilots"].items()},
                  controls={n: c["rva"] for n, c in probe["controls"].items()},
                  comparison=comparison, expected_live=expected)
    if args.native:
        result["native"] = {s: w1a_live.execute(receipts[s], proofs[s], gate) for s in proofs}
        result["status"] = "native_verified"
    return result, receipts["probe"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--native", action="store_true", help="Windows x64 with MSVC and Windows SDK")
    group.add_argument("--offline", action="store_true", help="compile and link non-runnable fixtures only")
    ap.add_argument("output", type=Path, help="new directory, never reused")
    ap.add_argument("--crystal", default="crystal")
    ap.add_argument("--windows-headers", type=Path, help="offline MinGW headers (default: Homebrew Zig)")
    args = ap.parse_args(argv)
    out = args.output.resolve()
    if out.exists():
        ap.error("output must be a new directory")
    out.mkdir(parents=True)
    summary = dict(native_requested=args.native, status="held", host=platform.platform(),
                   python=sys.version, builds={}, errors={})
    receipts = {}
    try:
        if args.native:
            require(os.name == "nt" and platform.machine().lower() in ("amd64", "x86_64"),
                    "native W1a requires Windows x64")
            summary["sdk"] = {key: os.environ.get(key) for key in
                              ("WindowsSdkDir", "WindowsSDKVersion", "VCToolsInstallDir")}
        else:
            require(os.name != "nt" and not shutil.which("cl.exe"),
                    "offline W1a expects a non-Windows host without cl.exe")
            args.windows_headers = headers(args.windows_headers)
            summary["windows_headers"] = str(args.windows_headers)
        summary["tools"] = tools(args.native, args.crystal)
        args.crystal = summary["tools"][args.crystal]["path"]
        summary["sources"] = sources()
        for mode in MODES:
            try:
                print(f"Checking {mode}", flush=True)
                row, receipts[mode] = configuration(out / "link inputs" / mode, mode, args)
                summary["builds"][mode] = row
                print(mode, row["status"], row["crystal_objects"])
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                summary["errors"][mode] = str(exc)
                print(mode, "held:", exc, file=sys.stderr)
            write(out / "summary.json", summary)
        if not summary["errors"]:
            require(sources() == summary["sources"], "library or probe sources changed during run")
            summary["swapped_maps"] = cross_pair(receipts["retention"], receipts["S1"], summary["builds"])
            summary["status"] = "passed" if args.native else "offline_verified_native_held"
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        summary["errors"]["experiment"] = str(exc)
        print(exc, file=sys.stderr)
    finally:
        write(out / "summary.json", summary)
    print(summary["status"], out / "summary.json")
    return int(summary["status"] == "held")


if __name__ == "__main__":
    sys.exit(main())
