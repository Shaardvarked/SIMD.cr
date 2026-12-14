"""Bounded frame-mode startup and Windows live-image checks. No unwinding."""
import hashlib
from pathlib import Path
import re
import struct
import subprocess

from w1a_binary import Image, PublicMap, i32, read_coff, require
from w1a_build import PILOTS, clean_env, verify_inputs
from w1a_map import decode


def startup_import(image, public, target, address, native):
    # The CRT and Windows services are trusted only after resolving this
    # linked call through the import thunk to the named service.
    providers = {"malloc": {"api-ms-win-crt-heap-l1-1-0.dll", "ucrtbase.dll", "msvcrt.dll"},
                 "WideCharToMultiByte": {"kernel32.dll"}}
    require(target in providers, "unexpected startup call " + target)
    thunk = image.read(address, 6, code=True)
    require(thunk[:2] == b"\xff\x25", f"wrong startup thunk for {target} at {address:#x}")
    slot = address + 6 + i32(thunk, 2)
    names = {target: address, "__imp_" + target: slot}
    require(any(n in public.rows for n in names), "missing startup import in map: " + target)
    for name, rva in names.items():
        if name in public.rows:
            require(public.public_row(name)[0] == rva, "wrong startup map target for " + name)
    dll, symbol = image.import_name(slot)
    allowed = providers[target] if native else {"w1a_offline_only.dll"}
    require(symbol == target and dll.casefold() in allowed,
            f"wrong startup import for {target}: {dll}!{symbol}")
    return dict(dll=dll, symbol=symbol, slot=slot, thunk=thunk.hex())


def startup(receipt):
    """Follow Crystal's UTF-8 argv setup to the early C exit on --check-frames.

    Trust OS/CRT startup and its argument helpers. Hold on application-level
    constructors, wide code or an unfamiliar call before reaching w1a_start.
    """
    image = Image(receipt["image"]["path"])
    public = PublicMap(receipt["map"]["path"], image)
    symbols = {}
    for obj in map(Path, receipt["objects"]):
        data = obj.read_bytes()
        if b".CRT$X" in data or obj.name.startswith(("_main", "w1a_check")):
            for sec in read_coff(obj):
                require(not sec.name.startswith(".CRT$X"), "unreviewed eager initializer")
                for s in sec.symbols:
                    if s.function and s.name in ("wmain", "main", "w1a_start"):
                        require(s.name not in symbols, "duplicate startup symbol")
                        symbols[s.name] = s
    require(set(symbols) == {"wmain", "main", "w1a_start"}, "missing startup symbol")
    visited, calls, ranges, thunks = set(), [], [], {}
    pending = ["wmain"]
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        sym = symbols[name]
        sec = sym.section
        start = public.address(sym)
        length = sec.frames[sym.offset][0] - sym.offset
        require(image.frames[start][0] == start + length, "startup range mismatch")
        seq = decode("llvm-objdump", image, start, length)
        pcs, seen = [start], set()
        while pcs:
            pc = pcs.pop()
            if pc in seen:
                continue
            seen.add(pc)
            op = seq.get(pc)
            require(op and not op.op.startswith(("v", "k", "<")) and
                    not re.search(r"%[yz]mm", op.args), f"unsupported startup instruction at {pc:#x}")
            off = sym.offset + pc - start
            original = sec.data[off:off+len(op.raw)]
            if op.op == "callq":
                rel = sec.relocs.get(off + 1)
                require(rel and rel[0] == 4 and original == b"\xe8" + bytes(4)
                        and op.raw[0] == 0xe8, "unproven startup call")
                target = rel[1].name
                address = op.end + i32(op.raw, 1)
                calls.append(dict(caller=name, rva=pc, target=target, target_rva=address))
                if target in ("main", "w1a_start"):
                    require(target != name and address == public.address(symbols[target]),
                            "wrong startup target")
                    if target == "main":
                        pending.append(target)
                    # Frame mode terminates in the driver and cannot fall through.
                    continue
                service = startup_import(image, public, target, address, receipt["native"])
                calls[-1]["service"] = service
                thunks[address] = service["thunk"]
            else:
                require(original == op.raw, "unverified startup operand")
            if op.op.startswith("j"):
                require(op.args.startswith("0x"), "indirect startup jump")
                pcs.append(int(op.args, 16) - image.base)
            if op.op != "jmp":
                require(not op.op.startswith(("ret", "int3", "ud2")), "early startup return")
                pcs.append(op.end)
        # Bind exactly the reached byte ranges, excluding the normal-mode path.
        for pc in sorted(seen):
            raw = seq[pc].raw
            if ranges and ranges[-1]["rva"] + len(ranges[-1]["hex"]) // 2 == pc:
                ranges[-1]["hex"] += raw.hex()
            else:
                ranges.append(dict(kind="code", rva=pc, hex=raw.hex()))
    require(any(c["target"] == "w1a_start" for c in calls), "frame driver unreachable")
    ranges.extend(dict(kind="code", rva=pc, hex=raw) for pc, raw in thunks.items())
    return {"calls": calls, "ranges": ranges}


def protocol(proof, gate):
    """Serialize bounded reads and form an exact, ordered two-pilot receipt."""
    ranges = proof["ranges"] + gate["ranges"]
    indexed = {(r["kind"], r["rva"]): r["hex"] for r in ranges}
    require(set(proof["pilots"]) == set(PILOTS), "incomplete live pilots")
    expected, lookups = [], []
    for name in PILOTS:
        row = proof["pilots"][name]
        start, end, info, pc = (row[k] for k in ("rva", "end", "unwind_rva", "interior"))
        require(0 < start < pc < end <= 0xffffffff and 0 < info < 2**32, "bad pilot boundaries")
        require(len(row["code_hex"]) == 2 * (end - start)
                and indexed.get(("code", start)) == row["code_hex"]
                and indexed.get(("unwind", info)) == row["unwind_hex"]
                and indexed.get(("pdata", row["pdata_rva"])) == struct.pack("<III", start, end, info).hex(),
                "unbound live code or unwind range")
        lookups.append(f"{name} {start} {end} {info} {pc}")
        expected.append("lookup " + lookups[-1])
    chunks = []
    for r in ranges:
        raw = bytes.fromhex(r["hex"])
        kind = r["kind"]
        require(kind in ("code", "unwind", "pdata", "data") and raw and
                0 < r["rva"] < r["rva"] + len(raw) <= 2**32, "bad live range")
        # The measured sites use relative displacements. No relocation
        # masking is permitted. Any differing loaded byte holds this build.
        tag = "X" if kind == "code" else "R"
        chunks.extend(f"{tag} {r['rva'] + i} {raw[i:i+512].hex()}" for i in range(0, len(raw), 512))
    require(0 < len(chunks) <= 65536 and re.fullmatch("[0-9a-f]{64}", proof["image_sha256"]),
            "bad live manifest")
    header = f"W1A1 {proof['image_sha256']} {len(chunks)}"
    message = "\n".join([header, *chunks, *lookups]) + "\n"
    return message, expected + [header + " controls=4"]


def execute(receipt, proof, gate):
    require(receipt["native"] and proof["image_sha256"] == receipt["image"]["sha256"],
            "native execution requires the original MSVC image")
    verify_inputs(receipt)
    exe = Path(receipt["image"]["path"])
    results = {}
    if receipt["instrumented"]:
        request, expected = protocol(proof, gate)
        results["request_sha256"] = hashlib.sha256(request.encode("ascii")).hexdigest()
        for mask in (None, "all"):
            p = subprocess.run([exe, "--check-frames"], input=request, text=True, capture_output=True,
                               cwd=exe.parent, env=clean_env(mask), timeout=60)
            require(p.returncode == 0 and not p.stderr and p.stdout.splitlines() == expected,
                    f"frame check ({mask}) failed: {p.returncode} {p.stderr} {p.stdout[:256]}")
            results[mask or "unmasked"] = p.stdout.splitlines()
        # Wrong digest must be rejected before the first range or lookup.
        digest = proof["image_sha256"]
        wrong = ("1" if digest.startswith("0") else "0") + digest[1:]
        p = subprocess.run([exe, "--check-frames"], input=f"W1A1 {wrong} 1\n", text=True,
                           cwd=exe.parent, env=clean_env(), capture_output=True, timeout=60)
        require(p.returncode == 10 and not p.stdout, "failed stale-image control")
        results["wrong_digest_exit"] = p.returncode
    # Smoke test only. Real vector-path coverage is a separate W1c obligation.
    p = subprocess.run([exe, "--normal", "257"], text=True, capture_output=True, timeout=60,
                       cwd=exe.parent, env=clean_env("fma"))
    require(p.returncode == 0 and not p.stderr and p.stdout.splitlines() in
            (["normal 257 AVX2"], ["normal 257 Scalar"]), f"normal-mode failure: {p.stderr} {p.stdout}")
    results["normal"] = p.stdout.strip()
    verify_inputs(receipt)
    return results
