"""Run the Windows x64 direct-call observer on the unchanged W1b consumer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import iced_x86 as ix
import w1c
from w1a_binary import require
from w1a_build import (HERE, OPTIONS, TARGET, clean_env, digest, link_manifest,
                       record, verify_inputs, write)
from w1b import MODES, check_routes, root_set
from w1b_calls import Calls
from w1b_frame import Frame, NONVOL, analyze
from w1b_graph import Graph, catalog, wide
from w1b_identity import expected, identity
from w1b_image import Linked

N = 576
LAYOUTS = ("S1", "M3")
BASELINE_LAYOUTS = tuple(MODES)
DEBUG_LINKS = {"S2", "S3", "S4", "M1", "M2"}
SPILL_MODES = {"S3", "S4", "M1"}
X87_MODES = {"S4", "M1", "M2", "M3"}
LEAK_MODES = {"M2", "M3"}
REGISTERS = "rbx rbp rsi rdi r12 r13 r14 r15".split() + [f"xmm{i}" for i in range(6, 16)]
CONTROLS = (["fault_" + r for r in REGISTERS] +
            "fault_df fault_mxcsr fault_fcw fault_stack fault_leak fault_wrapped "
            "balanced intact transparent saving setter".split())
KERNELS = {n.split("::")[-1].split("<")[0]: n for n in sorted(expected("distances"))}


def layouts(baseline):
    return BASELINE_LAYOUTS if baseline else LAYOUTS


def link_policy(mode):
    require(mode in MODES, "unknown direct ABI mode")
    return "M3" if mode == "M3" else "S1"


def features(method):
    mask = 1  # AVX2 including enabled XMM and YMM state
    if method.endswith("_fma"):
        mask |= 2
    if method.endswith("_popcnt"):
        mask |= 4
    if "avx512" in method:
        mask |= 8
        if method.startswith(("bit_set_counts", "hamming_bits")):
            mask |= 16
    return mask


def registry():
    entries, sequences = {}, {}
    for name in KERNELS:
        kind = 2 if "_f32" in name else 3 if "_f64" in name else 1
        parts = 3 if "cosine" in name else 2 if name.startswith("bit_set") else 1
        order = []
        for part in range(parts):
            symbol = "abi_" + name + (f"_part{part}" if parts > 1 else "")
            entries[symbol] = (features(name), kind, int(parts > 1), name, part)
            order += [symbol] * (16 if parts == 3 and part == 0 else 2)
        sequences[name] = order
        if parts == 3:
            unguarded = "unbalanced_" + name + "_part0"
            entries[unguarded] = (features(name), kind, 0, name, 0)
            sequences[unguarded] = [unguarded]
    for symbol in CONTROLS:
        entries[symbol] = (0, 0, 0, None, None)
        sequences[symbol] = [symbol]
    require(len(KERNELS) == 26 and sum(k.startswith("abi_") for k in entries) == 40, "wrong ABI inventory")
    return entries, sequences


ENTRIES, SEQUENCES = registry()


def header():
    return ("".join(f"extern void {n}(void);\n" for n in ENTRIES) + "static const Item items[] = {\n"
            + "".join("    {%s,%d,%d,%d},\n" % (name, *row[:3]) for name, row in ENTRIES.items())
            + "};\n")


def shape(g):
    return ["call" if i.ip in g.calls else "jmp" if i.ip in g.tails else str(i) for i in g.reached]


def spilled_call(mode, target, part, unguarded):
    """Reviewed Crystal 1.22 LLVM 15/23 local-spill sequences.

    All offsets are measured from RSP after allocation. Arguments are
    forwarded unchanged and the result slot follows the constant index.
    Slots at 0..31 belong to the callee and never hold a live local.
    """
    cosine = "cosine_parts" in target
    counts = "bit_set_counts" in target
    guard = cosine and not part and not unguarded
    narrow = not (counts or "hamming" in target)
    length = "r8d" if narrow else "r8"
    if mode == "S4":
        depth = (120 if guard else 104) if cosine else (104 if counts else 88)
        first = 48 if cosine and not guard else 56
    else:
        depth = 88 if cosine else 72 if counts else 56 if mode == "S3" else 40
        first = 56 if cosine and not guard else 48

    def slot(offset):
        require(32 <= offset < depth, "spill outside direct frame")
        return f"[rsp+{offset:X}h]"

    def arguments(at):
        return [("rcx", slot(at)), ("rdx", slot(at-8)), (length, slot(at-12 if narrow else at-16))]

    ops = [f"sub rsp,{depth:X}h"]
    if mode == "S3":
        for reg, mem in arguments(first):
            ops.extend([f"mov {mem},{reg}", f"mov {reg},{mem}"])
    elif mode == "S4" or cosine or counts:
        args = list(reversed(arguments(first)))
        ops.extend(f"mov {mem},{reg}" for reg, mem in args)
        scratch = ("eax" if narrow else "rax") if mode == "S4" else length
        for reg, mem in args:
            ops.append(f"mov {scratch if reg == length else reg},{mem}")
        if mode == "S4":
            for reg, mem in arguments(depth - (16 if guard else 8)):
                ops.extend([f"mov {mem},{scratch if reg == length else reg}", f"mov {reg},{mem}"])
    ops.append("call")
    if cosine:
        result = 56 if (mode == "M1" and guard) or (mode == "S4" and not guard) else 64
        third = f"qword ptr {slot(result+16)}"
        ops.append(f"fstp {third}" if mode in X87_MODES else f"movsd {third},xmm2")
        ops.extend([f"movsd qword ptr {slot(result+8)},xmm1", f"movsd qword ptr {slot(result)},xmm0",
                    f"movsd xmm0,qword ptr {slot(result+part*8)}"])
        if guard:
            held = slot(56 if mode == "S3" else depth-8)
            ops.extend([f"movsd qword ptr {held},xmm0", f"movsd xmm0,qword ptr {held}"])
    elif counts:
        result = 64 if mode == "S4" else 56
        ops.extend([f"mov {slot(result+8)},rdx", f"mov {slot(result)},rax", f"mov rax,{slot(result+part*8)}"])
    else:
        ops.append("nop")
    return depth, [*ops, f"add rsp,{depth:X}h", "ret"]


def adapter_shape(mode, name, target, part):
    """Return the expected allocation and full sequence, including negative controls."""
    require(mode in MODES, "unknown adapter mode")
    unguarded = name.startswith("unbalanced_")
    cosine = "cosine_parts" in target
    if mode in SPILL_MODES:
        return spilled_call(mode, target, part, unguarded)
    if (not part and not cosine) or (unguarded and mode in LEAK_MODES):
        return 0, ["jmp"]
    return 40, call_shape(target, part, cosine and mode in X87_MODES)


def transparent(g, frame, target, part=0, x87=False, mode=None):
    """A complete linear instruction allow-list includes the tuple selection."""
    require(not frame.saves and not frame.fp, "nonvolatile save masks corruption")
    edges = list(g.calls.values()) + list(g.tails.values())
    require(len(edges) == 1, "intervening helper")
    require(edges == [target], "wrong direct target")
    ops = shape(g)
    if mode is not None:
        depth, approved = adapter_shape(mode, g.name, target, part)
        require(frame.depth == depth and ops == approved,
                f"unexpected adapter instruction or result selection {ops}")
    if g.tails:
        require(not x87, "unconsumed x87 return")
        require(not frame.depth and part == 0 and ops == ["jmp"], "ineligible direct tail")
        return
    if mode is None:
        require(frame.depth == 40 and ops == call_shape(target, part, x87),
                f"unexpected adapter instruction or result selection {ops}")


def call_shape(target, part, x87):
    select = []
    if "cosine_parts" in target:
        if x87:
            select = (["fstp qword ptr [rsp+20h]", "movsd xmm0,qword ptr [rsp+20h]"] if part == 2
                      else ["fstp st(0)"] + (["movaps xmm0,xmm1"] if part else []))
        else:
            select = [f"movaps xmm0,xmm{part}"] if part else ["nop"]
    elif part:
        select = ["mov rax,rdx"]
    return ["sub rsp,28h", "call", *select, "add rsp,28h", "ret"]


def check_adapter(g, frame, target, part, x87, rejection, mode=None):
    try:
        transparent(g, frame, target, part, x87, mode)
    except ValueError as e:
        require(rejection and str(e) == rejection, f"unexpected adapter rejection for {g.name}: {e}")
    else:
        require(not rejection, f"missed adapter negative {g.name}")


def place(linked, graph, frame):
    return dict(linked.verify(graph, frame), object=graph.section.path.name,
                section=graph.section.index, offset=graph.start, storage=graph.sym.storage)


def shim(linked, sym):
    # The shim has one intentional indirect call. Its descriptor is bound
    # to the expected live fun address by the C process before entering it.
    sec, start = sym.section, sym.offset
    record = sec.frames[start]
    end = record[0]
    raw = sec.data[start:end]
    ops = list(ix.Decoder(64, raw, ip=start))
    require(ops and all(not i.is_invalid for i in ops) and not any(start <= r < end for r in sec.relocs),
            "unexpected shim relocation or encoding")
    require(sum(i.flow_control == ix.FlowControl.INDIRECT_CALL for i in ops) == 1
            and not any(i.flow_control == ix.FlowControl.CALL for i in ops)
            and sum(i.mnemonic == ix.Mnemonic.FXSAVE64 for i in ops) == 3
            and sum(i.mnemonic == ix.Mnemonic.FXRSTOR64 for i in ops) == 1,
            "wrong shim call or FP snapshots")
    g = SimpleNamespace(sym=sym, frame=record, raw=raw, name=sym.name, end=end, section=sec,
                        start=start, ins={i.ip: i for i in ops}, calls={}, relocations={}, tables={})
    frame = Frame(g)
    require(set(frame.saves) == NONVOL and frame.depth == 824, "incomplete shim host preservation")
    return place(linked, g, frame)


def mapping(paths, image, mapfile, version, mode, *, baseline=False):
    index, sections = catalog(paths)
    linked = Linked(image, mapfile, sections, index)
    calls = Calls(index)
    roots = root_set("distances", index)
    kernels = set(KERNELS.values())
    routes, public, bodies = {}, {}, {}
    for root in sorted(roots):
        todo, seen = [root], set()
        while todo:
            name = todo.pop()
            if name in seen:
                continue
            seen.add(name)
            g = calls.body(name)
            if name not in public:
                row = identity("distances", g.sym, g.reached, mode=mode, compiler=version,
                               baseline=baseline) if name in kernels else None
                frame = analyze(g, index, calls=calls)["frame"] if row else Frame(g)
                public[name] = place(linked, g, frame)
                bodies[name] = dict(identity=row, start=g.start, object=g.section.path.name,
                                    wide=any(wide(i) for i in g.reached), calls=g.calls, tails=g.tails,
                                    targets={pc:list(t.targets) for pc,t in g.tables.items()})
            todo.extend(n for n in (*g.calls.values(), *g.tails.values()) if n.startswith("*SIMD::"))
        routes[root] = sorted(seen & kernels)
    check_routes("distances", mode, version, routes, bodies)
    require(kernels <= public.keys(), "detached direct target")
    require({k for k in index if k.startswith(("abi_", "unbalanced_"))} == set(ENTRIES)-set(CONTROLS),
            "extra or missing direct entry")
    adapters = {}
    for symbol, (_, _, _, method, part) in ENTRIES.items():
        g = calls.body(symbol)
        frame = Frame(g)
        rejection = None
        if method:
            target = KERNELS[method]
            x87 = bool(calls.result(target))
            require(x87 == (mode in X87_MODES and method.startswith("cosine_")), "unexpected tuple ABI")
            if symbol.startswith("unbalanced_") and mode in LEAK_MODES:
                rejection = "unconsumed x87 return"
            check_adapter(g, frame, target, part, x87, rejection, mode)
            if not rejection:
                analyze(g, index, calls=calls)
        elif symbol in ("saving", "setter", "transparent"):
            rejection = {"saving":"nonvolatile save masks corruption", "setter":"intervening helper"}.get(symbol)
            check_adapter(g, frame, "intact" if symbol == "setter" else "fault_r12", 0, False, rejection)
            if symbol == "saving":
                require(list(g.calls.values()) == ["fault_r12"] and set(frame.saves) == {ix.Register.R12},
                        "wrong masking control")
            if symbol == "setter":
                require(list(g.calls.values()) == ["intact", "w1c_store"] and not frame.saves, "wrong helper control")
        adapters[symbol] = dict(place(linked, g, frame), rejection=rejection,
                                ops=shape(g), saves=len(frame.saves), method=method, part=part)
    store = calls.body("w1c_store")
    require(shape(store) == ["mov dword ptr [rcx],1", "ret"], "wrong setter fixture")
    return dict(adapters=adapters, public=public, routes=routes, setter_helper=place(linked, store, Frame(store)),
                shim=shim(linked, index["w1c_sequence"]))


def capabilities(raw):
    c1, b7, c7, state = raw
    require(all(type(v) is int and 0 <= v < 1 << 32 for v in raw), "invalid feature vector")
    available = 4 if c1 & 0x800000 else 0
    if (c1 & 0x18000000) == 0x18000000 and state & 6 == 6 and b7 & 32:
        available |= 1
        if c1 & 0x1000:
            available |= 2
        if state & 0xe6 == 0xe6 and b7 & 0xc0030000 == 0xc0030000:
            available |= 8
            if c7 & 0x5000 == 0x5000:
                available |= 16
    return available


def packed(value, fmt="d"):
    return int.from_bytes(struct.pack("<" + fmt, value), "little")


def oracle(method, part):
    if method.startswith("bit_set"):
        return 592, 8, (2*N, 6*N)[part]
    if method.startswith("hamming"):
        return 592, 8, (4*N if method.startswith("hamming_bits") else N)
    if method.startswith("cosine"):
        return 160, 8, packed((2*N, N, 4*N)[part])
    size = 4 if "_f32" in method else 8
    return 160, size, packed(2*N if method.startswith("dot") else N, "f" if size == 4 else "d")


def number(raw, offset, size=8):
    return int.from_bytes(raw[offset:offset+size], "little")


def differences(before, after):
    require(len(before) == len(after) == 608, "truncated snapshot")
    for i in range(8):
        require(number(before, 512+8*i) == 0x30517293b4d5f600+i, "bad GPR seed")
    for i in range(6, 16):
        seed = 0x0123456789abc000+i
        require(number(before, 160+16*i, 16) == seed | ((seed ^ (2**64-1)) << 64), "bad XMM seed")
    rsp = number(before, 576)
    require(rsp == 0 and not number(before, 584) & 0x400, "bad relative RSP or DF seed")
    require(number(before, 0, 2) == 0x37f and not number(before, 2, 2) & 0x3840
            and not before[4] and number(before, 24, 4) & 0xffc0 == 0x1f80, "bad FP seed")
    slots = [(512+8*i, 8) for i in range(8)] + [(160+16*i, 16) for i in range(6, 16)]
    fields = [reg for reg, (off, size) in zip(REGISTERS, slots)
              if before[off:off+size] != after[off:off+size]]
    for name, offset, size, mask in (
        ("rsp", 576, 8, 2**64-1), ("df", 584, 8, 0x400), ("mxcsr", 24, 4, 0xffc0),
        ("fcw", 0, 2, 0xffff), ("ftw", 4, 1, 255), ("sf", 2, 2, 64), ("top", 2, 2, 0x3800)
    ):
        if (number(before, offset, size) ^ number(after, offset, size)) & mask:
            fields.append(name)
    return fields


def check_pair(symbol, mode, before, after):
    found = differences(before, after)
    _, _, _, method, part = ENTRIES[symbol]
    wanted = []
    if method:
        offset, size, result = oracle(method, part)
        require(number(after, offset, size) == result, f"{symbol}: unexpected arithmetic result")
    if symbol == "fault_leak" or symbol.startswith("unbalanced_") and mode in LEAK_MODES:
        wanted = ["ftw", "top"]
        require(after[4] == 128 and number(after, 2, 2) & 0x3800 == 0x3800, "wrong one-slot leak")
    elif symbol == "fault_wrapped":
        wanted = ["ftw"]
        require(after[4] == 255, "wrong wrapped x87 tag")
    elif symbol == "fault_stack":
        wanted = ["sf", "top"]
    elif symbol.startswith("fault_"):
        wanted = [symbol[6:]]
    elif symbol == "transparent":
        wanted = ["r12"]
    require(found == wanted, f"{symbol}: first differences {found}, expected {wanted}")
    return found


def arguments(order, proof):
    return [f"{list(ENTRIES).index(n)}:{proof['adapters'][n]['start']}" for n in order]


def invoke(exe, image_hash, order, proof):
    nonce = secrets.token_hex(16)
    args = [str(exe), image_hash, nonce, *arguments(order, proof)]
    run = subprocess.run(args, cwd=exe.parent, env=clean_env(), timeout=30,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    require(run.returncode == 0 and not run.stderr, f"ABI process failed {order[:1]} ({run.returncode}) "
            + run.stderr.decode(errors="replace")[-500:])
    return dict(nonce=nonce, image=image_hash, lines=run.stdout.decode("ascii").splitlines())


def host(row, image_hash, nonces):
    nonce = row["nonce"]
    require(re.fullmatch("[a-f0-9]{32}", nonce) and nonce not in nonces and row["image"] == image_hash,
            "stale or duplicate ABI process")
    nonces.add(nonce)
    tokens = row["lines"][0].split()
    require(tokens[:2] == ["HOST", nonce] and len(tokens) == 6, "wrong ABI process response")
    return [int(v, 16) for v in tokens[2:]]


def validate_runs(runs, proof, image_hash, mode, nonces):
    machine = host(runs["cpu"], image_hash, nonces)
    require(len(runs["cpu"]["lines"]) == 1, "unexpected startup events")
    enabled = capabilities(machine)
    wanted = {"cpu"}
    count, executed, tested, missing, controls = 0, set(), set(), {}, {}
    for label, order in SEQUENCES.items():
        mask, kind, whole = ENTRIES[order[0]][:3]
        if mask & ~enabled:
            if label in KERNELS:
                missing[label] = [f for k,f in enumerate(("AVX2","FMA","POPCNT","AVX512","VPOPCNT"))
                                  if mask & ~enabled & (1 << k)]
            continue
        wanted.add(label)
        require(label in runs, "missing supported sequence " + label)
        row = runs[label]
        require(host(row, image_hash, nonces) == machine, "changed features")
        lines = row["lines"][1:]
        require(len(lines) == len(order) + whole, "missing or extra ABI call")
        if whole:
            goal = packed(1.0/3 if kind == 1 else 1.0)
            require(lines[-1] == f"PUBLIC {goal:x}", "public tuple oracle mismatch")
        for i, (name, expected_arg, line) in enumerate(zip(order, arguments(order, proof), lines)):
            values = line.split()
            require(len(values) == 6 and values[:2] == ["CALL", str(i)] and ":".join(values[2:4]) == expected_arg,
                    "wrong ABI entry, order or live address")
            before, after = (bytes.fromhex(v) for v in values[4:])
            diff = check_pair(name, mode, before, after)
            if label in KERNELS:
                executed.add(name)
                tested.add(label)
                count += 1
            else:
                controls[name] = diff
    require(set(runs) == wanted, "extra or ineligible ABI execution")
    return dict(machine=machine, features=enabled, entries=40, executed=len(executed), samples=count,
                targets=len(tested), held=missing, controls=controls, status="hardware-limited" if missing else "complete")


def build(folder, mode, crystal):
    folder.mkdir(parents=True)
    cache = folder / "cache"
    cache.mkdir()
    env = dict(clean_env(), CRYSTAL_CACHE_DIR=str(cache))
    (folder/"w1c_abi_entries.h").write_text(header(), encoding="ascii")
    commands, helpers = [], []
    clang = Path(shutil.which("clang")).resolve(strict=True)
    for source in ("w1c_abi_shim.s", "w1c_abi_driver.c"):
        obj = folder / (source + ".obj")
        helpers.append(obj)
        flags = ["-fms-runtime-lib=dll", "-D_CRT_SECURE_NO_WARNINGS", "-ffunction-sections", "-O1",
                 "-funwind-tables", "-mno-avx", "-fno-stack-protector", "-I", str(folder)] if source.endswith(".c") else []
        cmd = [str(clang), "--target="+TARGET, *flags, "-c", str(HERE/source), "-o", str(obj)]
        commands.append(cmd)
        subprocess.run(cmd, cwd=folder, env=env, check=True, timeout=120)
    exe, mp = folder/"abi.exe", folder/"abi.map"
    opts = [*map(str, helpers), "bcrypt.lib", "/MAP:"+str(mp), *OPTIONS[link_policy(mode)]]
    cmd = [str(crystal), "build", str(HERE/"w1c_abi.cr"), "--verbose", *MODES[mode],
           "--link-flags", subprocess.list2cmdline(opts), "-o", str(exe)]
    commands.append(cmd)
    run = subprocess.run(cmd, cwd=folder, env=env, timeout=480, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (folder/"build.log").write_bytes(run.stdout)
    require(run.returncode == 0, "failed Crystal link: " + run.stdout.decode(errors="replace")[-800:])
    link, objects = link_manifest(run.stdout.decode(errors="replace"), cache, link_policy(mode), helpers,
                                  exe, mp, True, debug=mode in DEBUG_LINKS, multi=mode.startswith("M"))
    receipt = dict(link=link, mode=mode, commands=commands, clang=record(clang), image=record(exe),
                   map=record(mp), header=record(folder/"w1c_abi_entries.h"),
                   inputs=[record(p) for p in objects]+link["responses"]+link["library_files"])
    verify_inputs(receipt)
    write(folder/"inputs.json", receipt)
    return objects, exe, mp, receipt


def measure(folder, mode, crystal, version, *, baseline=False):
    objects, exe, mp, receipt = build(folder, mode, crystal)
    proof = mapping(objects, exe, mp, version, mode, baseline=baseline)
    write(folder/"mapping.json", proof)
    image_hash = receipt["image"]["sha256"]
    runs = {"cpu": invoke(exe, image_hash, [], proof)}
    available = capabilities(host(runs["cpu"], image_hash, set()))
    for label, order in SEQUENCES.items():
        if not ENTRIES[order[0]][0] & ~available:
            runs[label] = invoke(exe, image_hash, order, proof)
    write(folder/"runs.json", runs)
    verify_inputs(receipt)


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate receipt key")
        return obj
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def sources():
    paths = sorted(HERE.glob("w1c_abi*")) + [HERE/n for n in ("distances.cr", "w1_image.h", "w1b_inventory.json")]
    return {p.name:hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths if p.is_file()}


def verify_mapping(proof, mode, version):
    public, entries = proof["public"], proof["adapters"]
    require(set(entries) == set(ENTRIES), "wrong direct adapter inventory")
    require(set(KERNELS.values()) <= public.keys(), "incomplete public targets")
    controls = {**entries, "w1c_store":proof["setter_helper"]}
    all_rows = [*public.values(), *controls.values(), proof["shim"]]
    require(len({r["start"] for r in all_rows}) == len(all_rows), "unexpected ABI folding")
    for r in all_rows:
        require(0 < r["start"] < r["end"] <= 2**32 and re.fullmatch("[0-9a-f]{64}", r["code_sha256"]),
                "bad ABI mapping range")
    routes = {}
    for root in root_set("distances", public):
        work, seen = [root], set()
        while work:
            name = work.pop()
            if name in seen:
                continue
            seen.add(name)
            for _, kind, target, address in public[name]["references"]:
                if kind in ("call", "tail") and target.startswith("*SIMD::"):
                    require(target in public and public[target]["start"] == address, "wrong public edge")
                    work.append(target)
        routes[root] = sorted(set(KERNELS.values()) & seen)
    require(routes == proof["routes"], "stale public routes")
    check_routes("distances", mode, version, routes, {}, frozen=True)
    for name, (_, _, _, method, part) in ENTRIES.items():
        row = entries[name]
        require((method, part) == (row["method"], row["part"]), "wrong direct entry label")
        if method:
            target = KERNELS[method]
            refs = row["references"]
            require(len(refs) == 1 and list(refs[0][2:]) == [target, public[target]["start"]], "wrong direct edge")
            depth, approved = adapter_shape(mode, name, target, part)
            negative = mode in LEAK_MODES and name.startswith("unbalanced_")
            require(row["saves"] == 0 and row["rejection"] == ("unconsumed x87 return" if negative else None),
                    "wrong adapter disposition")
            require(row["ops"] == approved and bool(row["unwind"]) == bool(depth)
                    and refs[0][1] == ("call" if depth else "tail"), "unexpected direct instruction sequence")
        else:
            reason = {"saving":"nonvolatile save masks corruption", "setter":"intervening helper"}.get(name)
            require(row["rejection"] == reason and row["saves"] == int(name == "saving"), "wrong shim control")
            wanted = {"transparent":["fault_r12"], "saving":["fault_r12"], "setter":["intact","w1c_store"]}
            require([(r[2], r[3]) for r in row["references"]] ==
                    [(n, controls[n]["start"]) for n in wanted.get(name, [])], "wrong shim control edge")


def review(folder, mode, version, nonces):
    local = folder/mode
    inputs, proof, runs = [read(local/name) for name in ("inputs.json", "mapping.json", "runs.json")]
    link = inputs["link"]
    cmd = inputs["commands"][-1]
    require(cmd[1] == "build" and cmd[2].replace("\\", "/").endswith("/w1c_abi.cr")
            and cmd[3:-4] == ["--verbose", *MODES[mode]] and cmd[-4] == "--link-flags" and cmd[-2] == "-o",
            "wrong ABI build command")
    debug = [s.upper() for s in link["args"] if s.upper().startswith("/DEBUG")]
    require(debug == (["/DEBUG:FULL"] if mode in DEBUG_LINKS else []), "wrong ABI debug link")
    require(inputs["mode"] == mode and link["helpers"] == 2 and link["options"] == OPTIONS[link_policy(mode)]
            and (link["crystal_objects"] == 1 if mode.startswith("S") else link["crystal_objects"] > 1),
            "wrong ABI link mode")
    require(len(inputs["inputs"]) == link["crystal_objects"]+2+len(link["responses"])+len(link["library_files"])
            and all(re.fullmatch("[0-9a-f]{64}", r["sha256"]) for r in inputs["inputs"]),
            "missing ABI input hashes")
    verify_mapping(proof, mode, version)
    result = validate_runs(runs, proof, inputs["image"]["sha256"], mode, nonces)
    result.update(image=inputs["image"]["sha256"], map=inputs["map"]["sha256"],
                  receipts={n:digest(local/n) for n in ("inputs.json", "mapping.json", "runs.json")})
    return result


def verify(folder, baseline=False, *, role=None):
    """Recompute every supported call and control from portable JSON receipts."""
    folder = Path(folder)
    summary = read(folder/"summary.json")
    require(summary["sources"] == sources() and summary["native"] is True, "wrong ABI harness")
    role = role or ("baseline" if baseline else "commission")
    require(summary["binding"]["role"] == role and set(summary["modes"]) == set(layouts(baseline)),
            "wrong ABI role or mode inventory")
    version = summary["version"]
    require(version in ("15", "23") and "LLVM: "+version in summary["crystal"], "wrong ABI toolchain")
    nonces = set()
    computed = {mode:review(folder, mode, version, nonces) for mode in layouts(baseline)}
    require(summary["modes"] == computed, "incorrect ABI summary")
    require(len({tuple(r["machine"]) for r in computed.values()}) == 1
            and len({r["image"] for r in computed.values()}) == len(computed), "mixed or repeated ABI images")
    status = "hardware-limited" if any(row["held"] for row in computed.values()) else "complete"
    require(summary["status"] == status, "wrong ABI status")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--native", action="store_true", required=True)
    parser.add_argument("--crystal", default="crystal")
    parser.add_argument("--role", choices=w1c.DISTANCE_ROLES, help="require all seven direct ABI layouts")
    args = parser.parse_args()
    require(os.name == "nt" and platform.machine().lower() == "amd64", "requires Windows x64")
    folder = args.out.resolve()
    folder.mkdir(parents=True)
    crystal = Path(shutil.which(args.crystal)).resolve(strict=True)
    banner = subprocess.check_output([str(crystal), "--version"], env=clean_env(), text=True)
    version = re.search(r"LLVM: (\d+)", banner)[1]
    require(version in ("15", "23"), "unreviewed ABI toolchain")
    summary = dict(native=True, version=version, crystal=banner, compiler=record(crystal), sources=sources(),
                   binding=w1c.binding(args.role or "commission"),
                   status="failed", modes={})
    nonces = set()
    try:
        for mode in layouts(args.role):
            measure(folder/mode, mode, crystal, version, baseline=args.role=="baseline")
            row = review(folder, mode, version, nonces)
            summary["modes"][mode] = row
            print(f"{mode} measured {row['executed']}/40 adapters and {row['targets']}/26 targets")
        summary["status"] = "hardware-limited" if any(r["held"] for r in summary["modes"].values()) else "complete"
        write(folder/"summary.json", summary)
        verify(folder, baseline=bool(args.role),role=args.role)
    except Exception as e:
        summary.update(status="failed", error=str(e))
        write(folder/"summary.json", summary)
        raise


if __name__ == "__main__":
    main()
