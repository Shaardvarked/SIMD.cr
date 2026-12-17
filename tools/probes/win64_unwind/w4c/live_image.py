"""Gate C initialized image protocol. Only a paired start/end receipt verifies a batch."""
from pathlib import Path
from struct import Struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inventory
from inventory import digest, encode, require
from live_bind import TABLES, bind

# The observer returns the complete SIMD::CPU::Feature word, including bits
# outside W4. Admission's tier names alone cannot recover the full word.
FLAGS = ("SSE2 SSSE3 SSE41 AVX2 POPCNT AVX512 NEON AVX512VNNI AVXVNNI FMA AVX512VBMI "
         "AVX512POPCNT DOTPROD I8MM SVE SVE2 BMI2 AVX512CD AVX512VBMI2 PCLMULQDQ "
         "VPCLMULQDQ GFNI PMULL F16C AVX512BF16 AVX512FP16 FP16 BF16 SME SME_F64F64 SME2").split()
MASKS = (None, "avx512fp16", "avx512bf16", "avx512", "fma", "f16c", "avx512,f16c",
         "avx2", "avx2,f16c", "avx512fp16,f16c", "sse2", "ssse3", "sse41", "all",
         "avx512,fma", "fma,f16c")


def features(cpu, mask=None):
    """Reconstruct hardware and masked words in the reviewed Windows x64 layout."""
    inventory.cpu.validate(cpu)
    require(mask in MASKS, "unassigned feature mask")
    _, ecx, _, b7, c7, _, a71, _ = cpu["cpuid"]
    active = {name.upper() for name in cpu["features"]}

    def pick(value, mapping):
        active.update(name for bit, name in mapping.items() if value & (1 << bit))

    pick(ecx, {1:"PCLMULQDQ", 23:"POPCNT"})
    pick(b7, {8:"BMI2"})
    pick(c7, {8:"GFNI"})
    if "AVX2" in active:
        pick(a71, {4:"AVXVNNI"})
        if "PCLMULQDQ" in active:
            pick(c7, {10:"VPCLMULQDQ"})
    if "AVX512" in active:
        pick(b7, {28:"AVX512CD"})
        pick(c7, {1:"AVX512VBMI", 6:"AVX512VBMI2", 11:"AVX512VNNI"})
        if c7 & 0x5000 == 0x5000:
            active.add("AVX512POPCNT")

    def word():
        return sum(1 << FLAGS.index(k) for k in active)

    raw = word()
    for token in mask.split(",") if mask else ():
        if token == "all":
            active.clear()
        elif token == "sse2":
            active.intersection_update({"POPCNT", "BMI2"})
        else:
            active.discard(token.upper())
            if token in ("avx2", "avx512", "fma"):
                active.difference_update(k for k in FLAGS if k.startswith("AVX512"))
            if token == "avx2":
                active.difference_update(("FMA", "AVXVNNI", "VPCLMULQDQ"))
            if token == "ssse3":
                active.discard("SSE41")
    return raw, word()


INITIAL = Struct("<IIIIQ160s64s")
REQUEST = Struct("<9I32s160s64s1024s")
REPLY = Struct("<10IQQQ32s160s64s")
MAGIC = 0x314c3457


def _addresses(plan):
    return tuple(plan["tables"][k]["rva"] for k in TABLES)


def _tables(plan, values, phase):
    result = {}
    for name, value in zip(TABLES, values, strict=True):
        table = plan["tables"][name]
        require(value.hex() == table["expected"] and digest(value) == table["sha256"],
                phase+" table "+name)
        result[name] = dict(rva=table["rva"], bytes=value.hex(), sha256=digest(value))
    return result


def _origin(plan, actual, base):
    require(0 < actual < 2**64-plan["size"] and actual % 65536 == 0
            and (base is None or actual == base), "initialized image base")


def initialization_request(plan):
    return Struct("<II").pack(*_addresses(plan))


def check_initialization(plan, reply, *, raw, effective, base=None):
    """The original w4b/startup.c supplies only the first table sample."""
    require(len(reply) == INITIAL.size, "initialization extent")
    magic, hw, active, size, origin, *values = INITIAL.unpack(reply)
    require((magic, hw, active, size) == (0x34494e49, raw, effective, plan["size"]),
            "initialization header")
    _origin(plan, origin, base)
    return dict(base=origin, post_init=_tables(plan, values, "post_init"), batch_verified=False)


def _token(plan, traced):
    require(type(traced) is bool, "trace flag")
    return bytes.fromhex(digest(encode([plan, traced])))


def request(plan, traced=False):
    sink = plan["callback"]
    code = bytes.fromhex(sink["code"])
    require(0 < len(code) <= 1024 and digest(code) == sink["sha256"], "trace code")
    values = tuple(bytes.fromhex(plan["tables"][k]["expected"]) for k in TABLES)
    require(tuple(map(len, values)) == (160, 64), "constant table sizes")
    _tables(plan, values, "request")
    return REQUEST.pack(MAGIC, plan["size"], *_addresses(plan), sink["slot"], sink["width"],
                        sink["entry"], len(code), traced, _token(plan, traced), *values, code)


def check(plan, before, after, *, traced=False, base=None, raw, effective):
    """The launcher verifies the process, image, exit status and whole output length."""
    sink = plan["callback"]
    token = _token(plan, traced)
    rows = {}
    for phase, name, payload in ((1, "post_init", before), (2, "post_batch", after)):
        require(isinstance(payload, bytes) and len(payload) == REPLY.size, name+" live extent")
        row = REPLY.unpack(payload)
        require(row[:10] == (MAGIC, phase, raw, effective, plan["size"], *_addresses(plan),
                             sink["slot"], sink["width"], sink["entry"]) and row[13] == token,
                name+" live header")
        origin, target, context = row[10:13]
        _origin(plan, origin, base)
        base = origin
        require(target == (origin+sink["entry"] if traced else 0) and context == 0,
                name+" dispatch callback")
        rows[name] = dict(target=target, context=context, tables=_tables(plan, row[14:], name))
    return dict(base=base, image=plan["image"], trace=traced, token=token.hex(), **rows)
