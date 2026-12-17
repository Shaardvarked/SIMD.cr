"""Paired live samples, including ASLR and full host feature words."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_image as live
from inventory import cpu, digest
from live_bind import constants


def fixture(width=16):
    tables = {name:dict(rva=rva, expected=data.hex(), sha256=digest(data))
              for (name,data),rva in zip(constants().items(), (0x3010,0x30c0), strict=True)}
    code = b"\x90\xc3"
    callback = dict(slot=0x3000, width=width, entry=0x1010, code=code.hex(), sha256=digest(code))
    return dict(size=0x4000, tables=tables, callback=callback, image="b"*64)


class Features(unittest.TestCase):
    def test_full_host_word(self):
        # All x86 bits, including the ones irrelevant to W4 dispatch.
        host = cpu.inventory("GenuineIntel", 1, [7,0xffffffff,1,0xffffffff,0xffffffff,
                                                 0xffffffff,0xffffffff,0xe6])
        active = set(range(26)) - {6,12,13,14,15,22}
        word = lambda bits: sum(1 << i for i in bits)
        wide = {5,7,10,11,17,18,24,25}
        for mask, keep in ((None,active), ("f16c",active-{23}), ("all",set()), ("ssse3",active-{1,2}),
                           ("sse2",{4,16}), ("avx512fp16",active-{25}), ("avx512",active-wide),
                           ("fma,f16c",active-wide-{9,23}), ("avx2",active-wide-{3,8,9,20})):
            with self.subTest(mask=mask):
                self.assertEqual(live.features(host, mask), (word(active),word(keep)))
        with self.assertRaisesRegex(ValueError, "mask"):
            live.features(host, "unchecked")
        host["features"].remove("fma")
        with self.assertRaisesRegex(ValueError, "CPUID"):
            live.features(host)

    def test_no_saved_state(self):
        host = cpu.inventory("AuthenticAMD", 1, [7,0x38001000,1,0xc0030020,0,1<<23,1<<5,0])
        self.assertEqual(live.features(host), (1,1))
        host = cpu.inventory("AuthenticAMD", 1, [7,0x38001000,1,0xc0030020,0,1<<23,1<<5,6])
        self.assertEqual(live.features(host, "fma"), (0x800209, 0x800009))


class LiveImage(unittest.TestCase):
    base = 0x140000000

    def replies(self, plan, traced):
        msg = live.request(plan, traced)
        self.assertEqual(len(msg), 1316)
        header = struct.unpack_from("<9I", msg)
        width = plan["callback"]["width"]
        self.assertEqual(header, (0x314c3457, 0x4000, 0x3010, 0x30c0, 0x3000, width,
                                  0x1010, 2, int(traced)))
        token, tables = msg[36:68], msg[68:292]
        self.assertEqual(tables, b"".join(constants().values()))
        self.assertEqual(msg[292:], bytes.fromhex("90c3")+bytes(1022))
        target = self.base+0x1010 if traced else 0
        return [struct.pack("<10IQQQ", header[0], phase, 9, 1, *header[1:7],
                            self.base, target, 0) + token + tables for phase in (1, 2)]

    def test_samples(self):
        for traced in (False, True):
            for width in (8, 16):
                plan = fixture(width)
                rows = self.replies(plan, traced)
                def check(samples):
                    return live.check(plan, *samples, traced=traced, base=self.base, raw=9, effective=1)
                got = check(rows)
                self.assertEqual(got["post_init"], got["post_batch"])
                self.assertEqual(got["post_batch"]["target"], self.base+0x1010 if traced else 0)
                for phase in (0, 1):
                    for off in (*range(0,40,4), 40, 48, 56, 64, 96, 255, 256, 319):
                        msg = bytearray(rows[phase])
                        msg[off] ^= 1
                        bad = list(rows)
                        bad[phase] = bytes(msg)
                        with self.subTest(traced=traced, width=width, phase=phase, off=off), self.assertRaises(ValueError):
                            check(bad)
                for bad in (rows[::-1], rows[:1]*2, [rows[0], b""], [rows[0]+b"x", rows[1]]):
                    with self.assertRaises(ValueError):
                        check(bad)
                with self.assertRaisesRegex(ValueError, "header"):
                    live.check(plan,*rows,traced=not traced,raw=9,effective=1)
                plan["image"] = "c"*64
                with self.assertRaisesRegex(ValueError, "header"):
                    check(rows)

    def test_legacy_phase_is_partial(self):
        plan = fixture()
        request = live.initialization_request(plan)
        self.assertEqual(request, struct.pack("<II", 0x3010, 0x30c0))
        reply = struct.pack("<IIIIQ", 0x34494e49,9,1,0x4000,self.base) + b"".join(constants().values())
        self.assertFalse(live.check_initialization(plan,reply,raw=9,effective=1)["batch_verified"])
        for off in (0,4,8,12,16,24,184):
            bad = bytearray(reply)
            bad[off] ^= 1
            with self.subTest(off=off), self.assertRaises(ValueError):
                live.check_initialization(plan,bad,raw=9,effective=1)
        with self.assertRaisesRegex(ValueError, "extent"):
            live.check(plan,reply,reply,raw=9,effective=1)
