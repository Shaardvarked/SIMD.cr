"""Linked GetProcessTimes setup, including the exact Decision 109 alias."""
from pathlib import Path
from struct import pack
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import process_times
from w1a_binary import EXECUTE, READ, Image, Section

# From the first path pair. Both LEAs reference RBP + 0x90.
ALIAS = "488d4de0 48894c2420 488d9590000000 4c8d8590000000 4c8d4dd8 4889c1"
DIRECT = "4c8d4508 4c8d4d10 488d4d18 48894c2420 4889ea 4889c1"
SAVED = "4c8d4608 4c8d4e10 488d4e18 48894c2420 4889c1 4889f2"
SPILL = ("488b9548010000 4c8b8548010000 4983c008 4c8b8d48010000 4983c110 "
         "4c8b9548010000 4983c218 4889c1 4c89542420")


def image(args, *, prefix=b"", copies=1, dll="KERNEL32.dll"):
    # Genuine rel32 calls and RIP-relative import thunks. Supply only the
    # import names, which the integration checks recover from real PE files.
    pe = Image.__new__(Image)
    pe.frames = {}
    raw = bytearray()
    def relative(opcode, target):
        raw.extend(opcode)
        raw.extend(pack("<i",target-len(raw)-4))
    for _ in range(copies):
        start = len(raw)
        raw.extend(prefix)
        relative(b"\xe8",256)
        raw.extend(bytes.fromhex(args))
        relative(b"\xe8",262)
        raw.append(0xc3)
        pe.frames[start] = (len(raw),0,0)
    raw.extend(bytes(256-len(raw)))
    relative(b"\xff\x25",512)
    relative(b"\xff\x25",520)
    pe.sections = {1:Section(Path(),1,".text",READ|EXECUTE,len(raw),bytes(raw),0)}
    pe.import_name = lambda slot: (dll,{512:"GetCurrentProcess",520:"GetProcessTimes"}[slot])
    return pe


class ProcessTimes(unittest.TestCase):
    def test_original_alias_and_touching_slots(self):
        # Moving the exit pointer by one FILETIME suffices. Moving it by
        # four bytes still leaves the upper half of the creation time exposed.
        def at(offset):
            return image(ALIAS.replace("4c8d8590","4c8d85"+offset))
        self.assertEqual(process_times.verify(at("98"))["offsets"],[144,152,-40,-32])
        for offset in ("90","94","8c"):
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError,"overlapping"):
                process_times.verify(at(offset))

    def test_optimized_and_spilled_array_bases(self):
        for args in (DIRECT,SAVED,SPILL):
            with self.subTest(args=args):
                self.assertEqual(process_times.verify(image(args))["offsets"],[0,8,16,24])

    def test_each_destination_and_origin(self):
        for args in (DIRECT.replace("4508","4500"),SAVED.replace("4e10","4e08"),
                     SPILL.replace("c218","c210"),SPILL.replace("c110","c10c")):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError,"overlapping"):
                process_times.verify(image(args))
        for args in (SPILL.replace("8548","8550"),DIRECT.replace("4508","4608"),
                     DIRECT.replace("2420","2428"),DIRECT.replace("4889c1","4889d1"),
                     DIRECT.replace("4889ea","89ea"),DIRECT.replace("48894c2420","")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                process_times.verify(image(args))

    def test_call_identity_and_control_flow(self):
        for bad in (image(DIRECT,copies=0),image(DIRECT,copies=2),image(DIRECT,dll="other.dll"),
                    image(DIRECT,prefix=b"\x75\x05"),image("eb00 "+DIRECT)):
            with self.assertRaises(ValueError):
                process_times.verify(bad)
