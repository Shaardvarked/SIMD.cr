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


def image(args, *, prefix=b"", copies=1, dll="KERNEL32.dll", frame=128, alloc=512,
          disp=0, pointer="4889c8c3", read=None, result="85c0 7400", extra=None):
    # Genuine rel32 calls, a stack frame and RIP-relative import thunks.
    pe = Image.__new__(Image)
    pe.frames = {}
    raw = bytearray()

    def relative(opcode, target):
        raw.extend(opcode)
        raw.extend(pack("<i", target - len(raw) - 4))

    for _ in range(copies):
        start = len(raw)
        raw.extend(bytes.fromhex("55 4881ec") + pack("<I", alloc))
        raw.extend(bytes.fromhex("488dac24") + pack("<i", frame))
        load = "488b4500"
        if args.startswith("488d4de0"):
            load = "488b8590000000"
        if args.startswith(("4c8d46", "488b95")):
            raw.extend(bytes.fromhex("488d8d") + pack("<i", disp))
            relative(b"\xe8", 512)
            if args.startswith("4c8d46"):
                raw.extend(bytes.fromhex("4889c6"))
                load = "8b06 8b4e04"
            else:
                raw.extend(bytes.fromhex("48898548010000"))
                load = "488b8d48010000 8b01 8b4904"
        raw.extend(prefix)
        relative(b"\xe8", 544)
        raw.extend(bytes.fromhex(args))
        relative(b"\xe8", 550)
        post = bytes.fromhex(load if read is None else read) + b"\xc3"
        raw.extend(bytes.fromhex(result))
        raw[-1] = len(post)
        raw.extend(post)
        relative(bytes.fromhex("488d0d"), 768)
        relative(b"\xe8", 576)
        pe.frames[start] = (len(raw), 0, 0)
    if extra:
        relative(*extra)
    raw.extend(bytes(512 - len(raw)))
    raw.extend(bytes.fromhex(pointer))
    raw.extend(bytes(544 - len(raw)))
    relative(b"\xff\x25", 640)
    relative(b"\xff\x25", 648)
    raw.extend(bytes(576 - len(raw)))
    raw.append(0xcc)
    pe.frames[576] = (577, 0, 0)
    message = bytes(12) + b"GetProcessTimes failed\0"
    pe.sections = {1: Section(Path(), 1, ".text", READ | EXECUTE, len(raw), bytes(raw), 0),
                   2: Section(Path(), 2, ".rdata", READ, len(message), message, 768)}
    pe.import_name = lambda slot: (dll, {640: "GetCurrentProcess", 648: "GetProcessTimes"}[slot])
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

    def test_resolved_frame_bounds(self):
        for args in (DIRECT, SAVED, SPILL):
            for frame in (40, 39):
                with self.subTest(args=args, frame=frame):
                    if frame == 40:
                        process_times.verify(image(args, frame=frame))
                    else:
                        with self.assertRaisesRegex(ValueError, "call area"):
                            process_times.verify(image(args, frame=frame))
        for invalid in (image(DIRECT, alloc=159), image(DIRECT, prefix=bytes.fromhex("31ed")),
                        image(SAVED, disp=-96), image(SPILL, disp=360),
                        image(SPILL, disp=328), image(SPILL, alloc=455),
                        image(SAVED, pointer="488d4108 c3")):
            with self.assertRaisesRegex(ValueError, "FILETIME"):
                process_times.verify(invalid)

    def test_readback_and_failure_arm(self):
        process_times.verify(image(DIRECT, result="83f800 7400"))
        for bad in (image(DIRECT, read="488b4508"), image(DIRECT, result="85c0 7500"),
                    image(DIRECT, result="85c9 7400"), image(SAVED, read="8b06 8b4e0c"),
                    image(SPILL, read="488b8d50010000 8b01 8b4904")):
            with self.assertRaisesRegex(ValueError, "FILETIME|GetProcessTimes"):
                process_times.verify(bad)

    def test_failure_handler(self):
        missing = image(DIRECT)
        del missing.frames[576]
        wrong = image(DIRECT)
        wrong.sections[2].data = wrong.sections[2].data.replace(b"failed", b"passed")
        for pe in (missing, wrong):
            with self.assertRaisesRegex(ValueError, "failure branch"):
                process_times.verify(pe)

    def test_intervening_mask_selection(self):
        mask = "4885f6 488d0500000000 480f45c6 "
        process_times.verify(image(DIRECT, read=mask + "488b4500"))
        for read in (mask + "488b4508", mask.replace("488d05", "488d2d") + "488b4500",
                     mask + "48894500 488b4500"):
            with self.assertRaisesRegex(ValueError, "FILETIME"):
                process_times.verify(image(DIRECT, read=read))

    def test_alternate_calls_outside_frames(self):
        process_times.verify(image(DIRECT, extra=(b"\xe8", 544)))
        for extra in ((b"\xe8", 550), (b"\xe9", 550), (b"\xff\x15", 648)):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "GetProcessTimes"):
                process_times.verify(image(DIRECT, extra=extra))
        unframed = image(DIRECT)
        unframed.frames.clear()
        with self.assertRaisesRegex(ValueError, "frameless"):
            process_times.verify(unframed)
