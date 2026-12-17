"""Exercise live_image.h on a host compiler using synthetic pages, never Windows executables."""
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live_image as live
from test_live_image import fixture

SOURCE = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    struct { unsigned VirtualSize; } Misc;
    unsigned VirtualAddress, Characteristics;
} IMAGE_SECTION_HEADER;
enum { IMAGE_SCN_MEM_READ = 1, IMAGE_SCN_MEM_WRITE = 2,
       IMAGE_SCN_MEM_EXECUTE = 4, IMAGE_SCN_MEM_DISCARDABLE = 8 };
static struct {
    struct { unsigned NumberOfSections; } FileHeader;
    struct { unsigned SizeOfImage; } OptionalHeader;
    IMAGE_SECTION_HEADER pages[2];
} image = { {2}, {0x4000}, {{{0x1000}, 0x1000, 5}, {{0x1000}, 0x3000, 3}} };
#define nt (&image)
#define IMAGE_FIRST_SECTION(header) ((header)->pages)
static unsigned char storage[65536+0x4000], *base;
static int contains(unsigned rva, unsigned size, int executable) {
    return executable && rva >= 0x1000 && rva < 0x2000 && size && size <= 0x2000-rva;
}
#include "live_image.h"

int main(int argc, char **argv) {
    if (argc != 2) return 90;
    base = storage+((65536-((uintptr_t)storage%65536))%65536);
    base[0x1010] = 0x90;
    base[0x1011] = 0xc3;
    if (fread(base+0x3010, 160, 1, stdin) != 1 || fread(base+0x30c0, 64, 1, stdin) != 1)
        return 91;
    if (getenv("SIMD_TRACE_DISPATCH")) {
        uint64_t target = (uintptr_t)(base+0x1010);
        memcpy(base+0x3000, &target, sizeof target);
    }
    unsigned offset = (unsigned)strtoul(argv[1], NULL, 10);
    if (offset >= 0x4000) return 92;
    W4Live live;
    int status = w4_live_start(&live, 9, 1);
    if (status) return status;
    if (offset) base[offset] ^= 1;
    if (fwrite("abc",3,1,stdout) != 1) return 93;
    return w4_live_end(&live);
}
"""


def rehearse(exe):
    trials = 0
    for width in (8, 16):
        plan = fixture(width)
        tables = b"".join(bytes.fromhex(t["expected"]) for t in plan["tables"].values())
        for traced in (False, True):
            env = dict(os.environ)
            env.pop("SIMD_TRACE_DISPATCH", None)
            if traced:
                env["SIMD_TRACE_DISPATCH"] = "1"
            wire = live.request(plan, traced)

            def run(status, *, offset=0, payload=wire):
                nonlocal trials
                trials += 1
                child = subprocess.run([exe, str(offset)], input=tables+payload, env=env, stdout=subprocess.PIPE)
                if child.returncode != status:
                    raise ValueError((width,traced,offset,child.returncode,status))
                if status in (71, 72, 73) and child.stdout:
                    raise ValueError("accepted malformed request")
                if status == 0:
                    data = child.stdout
                    n = live.REPLY.size
                    if data[n:-n] != b"abc":
                        raise ValueError("live framing")
                    live.check(plan, data[:n], data[-n:], raw=9, effective=1, traced=traced)

            run(0)
            run(71, payload=wire[:-1])
            run(71, payload=live.request(plan, not traced))
            for field, value, error in ((2, 0x1000, 72), (3, 0x3010, 73), (5, 12, 71),
                                        (6, 0x3000, 72), (7, 1025, 72)):
                changed = bytearray(wire)
                struct.pack_into("<I", changed, field*4, value)
                run(error, payload=changed)
            for at, error in ((0x3010,75), (0x30ff,75), (0x3000,76), (0x1010,76),
                              (0x3008,76 if width == 16 else 0)):
                run(error, offset=at)
            for at,error in ((68,75), (292,76)):
                changed = bytearray(wire)
                changed[at] ^= 1
                run(error, payload=changed)
    return trials


if __name__ == "__main__":
    with TemporaryDirectory(prefix="w4-live-") as tmp:
        path = Path(tmp)
        exe = path / "rehearsal"
        source = path / "rehearsal.c"
        source.write_text(SOURCE)
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-I", HERE, source, "-o", exe], cwd=path, check=True)
        print("W4 live host rehearsal passed", rehearse(exe), "synthetic trials")
