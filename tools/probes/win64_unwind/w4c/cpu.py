"""Windows x64 W4 capability inventory and offline evidence checks."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys


FP16 = tuple(f"fp16_{op}_avx512fp16" for op in ("add", "sub", "mul", "div", "fma"))


def inventory(vendor, signature, cpuid):
    """Derive the W4b admission features from the observer's raw register order."""
    if (type(vendor) is not str or len(vendor) != 12 or not vendor.isascii()
            or not vendor.isprintable() or not vendor.strip()):
        raise ValueError("invalid CPUID vendor")
    if (type(cpuid) is not list or len(cpuid) != 8
            or any(type(n) is not int or not 0 <= n < 2**32 for n in [signature, *cpuid[:7]])
            or type(cpuid[7]) is not int or not 0 <= cpuid[7] < 2**64):
        raise ValueError("invalid CPUID registers")
    maximum, c1, max7, b7, c7, d7, a71, xcr0 = cpuid
    if maximum < 1 or (maximum < 7 and (max7 | b7 | c7 | d7)) or (max7 < 1 and a71):
        raise ValueError("unavailable CPUID leaf")
    if not c1 & (1 << 27) and xcr0:
        raise ValueError("XCR0 without OSXSAVE")

    # Windows must save XMM/YMM for AVX and also opmask and ZMM for AVX-512.
    avx = c1 & 0x18000000 == 0x18000000 and xcr0 & 0x06 == 0x06
    avx2 = avx and b7 & (1 << 5)
    wide = avx2 and b7 & 0xc0030000 == 0xc0030000 and xcr0 & 0xe0 == 0xe0
    flags = {
        "sse2": True,  # x64 baseline
        "ssse3": c1 & (1 << 9),
        "sse41": c1 & (1 << 19),
        "avx2": avx2,
        "f16c": avx and c1 & (1 << 29),
        "fma": avx and c1 & (1 << 12),
        "avx512": wide,
        "avx512bf16": wide and a71 & (1 << 5),
        "avx512fp16": wide and d7 & (1 << 23),
    }
    return dict(vendor=vendor, signature=signature, cpuid=cpuid,
                features=[name for name, enabled in flags.items() if enabled],
                missing_fp16=[] if flags["avx512fp16"] else list(FP16))


def validate(row):
    if type(row) is not dict or set(row) != {"vendor", "signature", "cpuid", "features", "missing_fp16"}:
        raise ValueError("invalid CPU inventory fields")
    if row != inventory(row["vendor"], row["signature"], row["cpuid"]):
        raise ValueError("CPU inventory disagrees with CPUID")


def collect(work: Path) -> dict:
    """Build in a fresh caller-owned directory using the initialized x64 MSVC shell."""
    if sys.platform != "win32" or any(work.iterdir()):
        raise ValueError("CPU inventory requires Windows and an empty build directory")
    if any(os.environ.get(key) for key in ("CL", "_CL_", "LINK", "_LINK_")):
        raise ValueError("unexpected MSVC compiler or linker overrides")
    source = Path(__file__).resolve().with_suffix(".c")
    subprocess.run(["cl.exe", "/nologo", "/W4", "/WX", "/TC", str(source), "/Fe:cpu.exe"],
                   cwd=work, check=True)
    result = subprocess.run([str(work.resolve() / "cpu.exe")], cwd=work, check=True,
                            stdout=subprocess.PIPE)
    vendor, signature, raw = json.loads(result.stdout)
    return inventory(struct.pack("<3I", *vendor).decode("ascii"), signature, raw)
