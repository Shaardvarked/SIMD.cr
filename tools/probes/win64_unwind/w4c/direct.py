"""Standalone Win64 shim calibration, independent of the Crystal and H1 images."""
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
B = HERE.parent / "w4b"
sys.path[:0] = [str(HERE), str(HERE.parent), str(B)]
from inventory import decode, digest, encode, require
from image_reloc import check_relocations
from w1a_binary import EXECUTE, Image, PublicMap, read_coff, i32
from w1a_build import clean_env
from w1a_map import unwind_record

# Gate B, abi/shim.obj. Only this relocation-free fixture byte stream, symbol
# layout and unwind programs may supply addresses for the standalone launcher.
TEXT = "c875fbe66c82470d2544f86be248c310ada0f937d8c0114b2c3a23355df6bdbf"
TABLE = "506b5792906cc3a0a591c4a3202b73d2812c59990b6ab63ace7df3b2864c1fe5"
OBSERVER = "a6149c9ba7b653a2e035564ea7cc9cf0ffdc8d0acb64c225e0236f3b68e75e40"
FRAMES = {"w4_sequence": OBSERVER, "w4_status": OBSERVER,
          "w4_masked": "ca597edec8824b80598d69b8e7ce361dc2e8254188fc8771c3d097e4c7ac1d1e"}
GP = "rbx rbp rsi rdi r12 r13 r14 r15".split()
VEC = ["xmm" + str(i) for i in range(6, 16)]
FIXTURES = ["w4_" + n for n in ("one", "df", "reset", "leak", "underflow", "fcw")] + [
    "w4_bad_" + n for n in GP + VEC] + ["w4_masked", "w4_exposed"]
CASES = [(n, i, csr) for n in FIXTURES for i in (0, 1) for csr in (0x1f80, 0x5f80)]
SNAP, COUNT = 592, 16
SOURCES = (B / "abi_shim.s", B / "abi_driver.c", B / "abi_driver.h", HERE / "direct.c")
CFLAGS = ["-O1", "-D_CRT_SECURE_NO_WARNINGS", "-fms-runtime-lib=dll", "-fno-stack-protector",
          "-mno-avx", "-Wall", "-Werror"]
CLANG = ["clang.exe", "--target=x86_64-pc-windows-msvc", "-c"]
BUILD = [[*CLANG, "abi_shim.s", "-o", "abi_shim.obj"],
         *[[*CLANG, *CFLAGS, name + ".c", "-o", name + ".obj"] for name in ("abi_driver", "direct")],
         ["cl.exe", "/nologo", "/MD", "direct.obj", "abi_driver.obj", "abi_shim.obj", "/Fedirect.exe",
          "/link", "/MAP:direct.map", "/INCREMENTAL:NO", "/OPT:NOREF", "/OPT:NOICF"]]
FILES = [p.name for p in SOURCES] + ["abi_shim.obj", "abi_driver.obj", "direct.obj", "shim.h",
                                      "direct.map", "direct.exe"]


def _section(path):
    sec, = [s for s in read_coff(path) if s.flags & EXECUTE and s.size]
    require(sec.name == ".text", "unexpected executable section")
    return sec


def _shim(root):
    sec = _section(root / "abi_shim.obj")
    require(not sec.relocs and digest(sec.data) == TEXT, "unexpected observer code")
    symbols = sorted(sec.symbols, key=lambda s: s.offset)
    table = [[s.name, s.offset, s.limit() - s.offset] for s in symbols]
    require(all(s.function and s.storage == 2 for s in symbols) and digest(encode(table)) == TABLE,
            "unexpected shim symbols")
    offsets = {n: o for n, o, _ in table}
    require(set(sec.frames) == {offsets[n] for n in FRAMES}, "unexpected observer frames")
    for s in symbols:
        if s.name in FRAMES:
            end, xdata, pos = sec.frames[s.offset]
            require(end == s.limit() and digest(unwind_record(xdata.data[pos:])[0]) == FRAMES[s.name],
                    "observer unwind program")
    return sec, {n: (o, size) for n, o, size in table}


def _header(raw, table):
    lines = ["static const unsigned char expected[] = {"]
    for i in range(0, len(raw), 32):
        lines.append(",".join(map(str, raw[i:i+32])) + ",")
    lines.append("};")
    for name, (offset, size) in table.items():
        key = name[3:].upper()
        lines.extend([f"#define {key}_OFFSET {offset}", f"#define {key}_SIZE {size}"])
    lines.append("static const struct { unsigned offset, size; } fixtures[] = {")
    lines.extend("{%d,%d}," % table[name] for name in FIXTURES)
    return ("\n".join(lines) + "\n};\n").encode()


def _mapping(root, sec):
    image = Image(root / "direct.exe")
    public = PublicMap(root / "direct.map", image)
    entries = {s.name: public.address(s) for s in sec.symbols}
    base = entries["w4_sequence"]
    require(all(entries[s.name] == base + s.offset for s in sec.symbols)
            and image.read(base, sec.size, code=True) == sec.data, "linked shim bytes or offsets")
    live = [(base, "code", sec.size)]
    require({r for r, (end, _, _) in image.frames.items() if r < base + sec.size and end > base}
            == {base + o for o in sec.frames}, "unexpected linked shim frame")
    for off, (end, xdata, pos) in sec.frames.items():
        limit, unwind, pdata = image.frames[base + off]
        raw = unwind_record(xdata.data[pos:])[0]
        require(limit == base + end and unwind % 4 == 0 and image.read(unwind, len(raw)) == raw,
                "linked shim unwind")
        live.extend([(unwind, "unwind", len(raw)), (pdata, "pdata", 12)])
    # The two C paths must reach the named sequence and status entries.
    driver = _section(root / "abi_driver.obj")
    starts = {s.name: public.address(s) for s in driver.symbols if s.storage == 2 and s.function}
    require(set(starts) == {"w4_sample", "w4_observe"}, "unexpected driver endpoints")
    origin, = {starts[s.name] - s.offset for s in driver.symbols if s.name in starts}
    data = bytearray(image.read(origin, driver.size, code=True))
    live.append((origin, "driver", driver.size))
    calls = []
    for pos, (kind, dest) in driver.relocs.items():
        require(kind == 4 and i32(driver.data, pos) == 0, "unexpected driver relocation")
        address = origin + pos + 4 + i32(data, pos)
        if dest.section is driver:
            require(address == origin + dest.offset, "driver internal target")
        else:
            require(dest.name in ("w4_sequence", "w4_status") and address == entries[dest.name],
                    "driver shim target")
            calls.append(dest.name)
        data[pos:pos+4] = bytes(4)
    require(data == driver.data and sorted(calls) == ["w4_sequence", "w4_status"], "driver code")
    check_relocations(image, live)
    return {**entries, **starts}


def expected(name, seed, csr, i, after):
    """All assigned fields at each call boundary. Address and mask are checked separately."""
    result = bytearray(SNAP)
    done = i + int(after)
    fcw, fsw, tags = 0x37f, 0, 0
    if name == "w4_leak":
        fsw = ((-done & 7) << 11) | (0x41 if done > 8 else 0)
        tags = 256 - (256 >> min(done, 8))
    elif name == "w4_underflow":
        fsw = ((done & 7) << 11) | (0x41 if done else 0)
    elif name == "w4_fcw" and done:
        fcw = 0x77f
    if name == "w4_reset" and done:
        csr = 0x1f80
    if name == "w4_invalid" and after:
        csr |= 1
    if name == "w4_one" and after:
        struct.pack_into("<I", result, 160, 0x3f800000)
    struct.pack_into("<HHB", result, 0, fcw, fsw, tags)
    struct.pack_into("<I", result, 24, csr)
    initial = bytes((17 + 41*j + 91*seed) & 255 for j in range(224))
    result[512:576], result[256:416] = initial[:64], initial[64:]
    for j, reg in enumerate(GP):
        if name == "w4_bad_" + reg or (name == "w4_exposed" and reg == "r12"):
            value, = struct.unpack_from("<Q", initial, j * 8)
            struct.pack_into("<Q", result, 512 + j*8, value + done)
    for j, reg in enumerate(VEC):
        if name == "w4_bad_" + reg and done:
            result[256+j*16:272+j*16] = bytes(16)
    struct.pack_into("<q", result, 584, -1 if name == "w4_df" and after else 1)
    return result


def _expectations(case, count):
    return b"".join(expected(*case, i, after) for i in range(count) for after in (False, True))


def _samples(data, case, count, mask):
    require(len(data) == count*2*SNAP, "incomplete sequence")
    rsp, = struct.unpack_from("<Q", data, 576)
    require(rsp and not rsp % 16, "invalid raw RSP")
    for k in range(count*2):
        row = bytearray(data[k*SNAP:(k+1)*SNAP])
        require(struct.unpack_from("<Q", row, 576)[0] == rsp, "RSP change")
        require(struct.unpack_from("<I", row, 28)[0] == mask and not case[2] & ~(mask or 0xffbf),
                "MXCSR capability")
        row[576:584], row[28:32] = bytes(8), bytes(4)
        # Preserve the sticky invalid bit, stack fault and TOP. C0..C3 are
        # unassigned on these x87 operations.
        fsw, = struct.unpack_from("<H", row, 2)
        struct.pack_into("<H", row, 2, fsw & 0x3841)
        require(row == expected(*case, k//2, k % 2), f"wrong {case} snapshot {k}")


def _echoes():
    for arity in range(3, 7):
        for i in range(COUNT):
            args = [((0xd0a00000 | i << 8 | j) << 32) |
                    (77 if j == arity - 1 else 0xdead0000 + i*16 + j) for j in range(1, 6)]
            yield struct.pack("<6Q", *args, 8)


def _prefix():
    data = struct.pack("<3Q", 0xd0a0000400000011, 0xd0a0000500000006, 8)
    for skip in (False, True):
        for i in range(COUNT):
            data += struct.pack("<4H", 0xa55a, 0x3c00 if skip and i == 0 else 0x4000, 0xa55a, 0x4000)
    return data + b"".join(_echoes())


STATUS = ("w4_invalid", 1, 0x1f80)
CHECKS = struct.pack("<5I", 5, 5, 0, 0x1fa0, 8)


def _sequence_header(table, name, seed, csr):
    return struct.pack("<9I", table[name][0], seed, csr, 2, 1, 6, 0x1f80, 0, 0x1f80)


def _results(blob, table):
    require(len(blob) >= len(CHECKS) + 2*SNAP + 4, "missing status or host mask")
    require(blob[:len(CHECKS)] == CHECKS, "isolated call or dirty host restoration")
    pos = len(CHECKS)
    # Independent preflight FXSAVE64. AMD64 APM Vol. 1 (24592) defines
    # MXCSR.MM at bit 17. Compare every complete dword, including this bit.
    mask, = struct.unpack_from("<I", blob, len(blob)-4)
    require(not mask & ~0x2ffff, "reserved MXCSR mask")
    require(not (0x5f80 | 0x1fa0 | 0x1f81) & ~(mask or 0xffbf), "unsupported MXCSR state")
    _samples(blob[pos:pos+2*SNAP], STATUS, 1, mask)
    pos += 2*SNAP
    prefix = _prefix()
    require(blob[pos:pos+len(prefix)] == prefix, "descriptor echo, alignment or alias canary")
    pos += len(prefix)
    for name, seed, csr in CASES:
        want = _sequence_header(table, name, seed, csr)
        require(blob[pos:pos+len(want)] == want, "driver admission or host restoration " + name)
        pos += len(want)
        size = 2 * COUNT * SNAP
        _samples(blob[pos:pos+size], (name, seed, csr), COUNT, mask)
        pos += size
    require(len(blob) == pos + 4, "unexpected observation length")
    return dict(sequences=len(CASES), calls=len(CASES)*COUNT, status=1,
                echoes=4*COUNT, aliases=2*COUNT, mask=mask, observations=digest(blob))


def _plan(root):
    for source in SOURCES:
        require((root / source.name).read_bytes() == source.read_bytes().replace(b"\r\n", b"\n"),
                "wrong source " + source.name)
    sec, table = _shim(root)
    require((root / "shim.h").read_bytes() == _header(sec.data, table), "unexpected descriptors")
    plan = dict(stage="standalone-calibration", commands=BUILD, invocation=["direct.exe"],
                mask="independent preflight FXSAVE64[28:32] as uint32 trailer",
                inputs={n: digest((root / n).read_bytes()) for n in FILES},
                rvas=_mapping(root, sec), status=digest(CHECKS + _expectations(STATUS, 1)),
                echo_alias=digest(_prefix()), sequence=[
                    [*case, _sequence_header(table, *case).hex(), digest(_expectations(case, COUNT))]
                    for case in CASES])
    return encode(plan), table


def _process(data, plan, blob):
    pid = decode(data)["pid"]
    require(type(pid) is int and 0 < pid < 2**32, "invalid observer process")
    require(data == encode(dict(plan=digest(plan), pid=pid, exit=0, err="", result=digest(blob))),
            "process receipt")


def verify(root: Path):
    files = set(FILES) | {"plan.json", "result.bin", "process.json"}
    require({p.name for p in root.iterdir()} == files and
            all(p.is_file() and not p.is_symlink() and p.stat().st_size for p in root.iterdir()),
            "standalone ABI archive")
    plan, table = _plan(root)
    require((root / "plan.json").read_bytes() == plan, "preflight changed")
    blob = (root / "result.bin").read_bytes()
    _process((root / "process.json").read_bytes(), plan, blob)
    return dict(plan=digest(plan), image=digest((root / "direct.exe").read_bytes()), **_results(blob, table))


def run(root: Path):
    require(sys.platform == "win32", "native controls require Windows")
    root.mkdir()
    for source in SOURCES:
        (root / source.name).write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))
    for i, argv in enumerate(BUILD):
        subprocess.run(argv, cwd=root, env=clean_env(), timeout=60, check=True)
        if i == 0:
            sec, table = _shim(root)
            (root / "shim.h").write_bytes(_header(sec.data, table))
    plan, _ = _plan(root)
    (root / "plan.json").write_bytes(plan)
    print("Preflight standalone ABI", digest(plan), flush=True)
    exe = root / "direct.exe"
    require(digest(exe.read_bytes()) == decode(plan)["inputs"]["direct.exe"], "image changed")
    with subprocess.Popen([str(exe.resolve())], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          cwd=root, stdin=subprocess.DEVNULL, env=clean_env()) as child:
        try:
            out, err = child.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            child.communicate()
            raise
        if out:
            (root / "result.bin").write_bytes(out)
        receipt = encode(dict(plan=digest(plan), pid=child.pid, exit=child.returncode,
                              err=err.hex(), result=digest(out)))
        (root / "process.json").write_bytes(receipt)
        _process(receipt, plan, out)
    return verify(root)
