"""Direct Windows control reader. No native images needed."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direct as d


def samples(case, count, mask=0xffff):
    blob = bytearray(d._expectations(case, count))
    for pos in range(0, len(blob), d.SNAP):
        struct.pack_into("<I", blob, pos+28, mask)
        struct.pack_into("<Q", blob, pos+576, 0x80000)
    return blob


class Direct(unittest.TestCase):
    def stream(self, mask):
        self.assertEqual((len(d.CASES), len(set(d.CASES))), (104, 104))
        table = {name: (100*i, 8) for i, name in enumerate(d.FIXTURES, 1)}
        blob = bytearray(d.CHECKS)
        blob.extend(samples(d.STATUS, 1, mask))
        start = len(blob)
        blob.extend(d._prefix())
        sequence = len(blob)
        for case in d.CASES:
            blob.extend(d._sequence_header(table, *case))
            blob.extend(samples(case, 16, mask))
        blob.extend(struct.pack("<I", mask))
        return blob, table, start, sequence

    def test_controls(self):
        blob, table, start, sequence = self.stream(0xffff)
        self.assertEqual(d._results(blob, table)["calls"], 1664)
        for pos in (0, len(d.CHECKS)+d.SNAP+24, start, start+25, start+153,
                    sequence-1, sequence, sequence+7*4, len(blob)-5):
            blob[pos] ^= 1
            with self.assertRaises(ValueError):
                d._results(blob, table)
            blob[pos] ^= 1
        with self.assertRaisesRegex(ValueError, "incomplete sequence"):
            d._results(blob[:-d.SNAP-4] + blob[-4:], table)

    def test_independent_full_width_mask(self):
        # The Windows allocation reported bit 17 in all 3,330 saves.
        blob, table, _, sequence = self.stream(0x2ffff)
        self.assertEqual(d._results(blob, table)["mask"], 0x2ffff)
        for pos in (20+28, sequence+36+28, len(blob)-4-d.SNAP+28, len(blob)-4):
            blob[pos+2] ^= 2
            with self.assertRaisesRegex(ValueError, "MXCSR capability"):
                d._results(blob, table)
            blob[pos+2] ^= 2
        for mask in (0x1ffff, 0x4ffff, 0x8000ffff, 0x1f80):
            blob[-4:] = struct.pack("<I", mask)
            with self.assertRaisesRegex(ValueError, "reserved MXCSR mask|unsupported MXCSR"):
                d._results(blob, table)

    def test_required_corruption(self):
        # A good observation in place of a deliberate fault must never pass.
        good = samples(("w4_masked", 1, 0x5f80), 16)
        d._samples(good, ("w4_masked", 1, 0x5f80), 16, 0xffff)
        for name in set(d.FIXTURES) - {"w4_masked"}:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "snapshot 1$"):
                d._samples(good, (name, 1, 0x5f80), 16, 0xffff)
        self.assertEqual(struct.unpack_from("<HHB", d.expected("w4_leak", 0, 0x1f80, 8, True)),
                         (0x37f, 0x3841, 0xff))
        self.assertEqual(struct.unpack_from("<HHB", d.expected("w4_underflow", 0, 0x1f80, 0, True)),
                         (0x37f, 0x841, 0))

    def test_preservation_to_last_call(self):
        case = ("w4_one", 0, 0x1f80)
        raw = samples(case, 16)
        for offset in (0, 2, 4, 24, 28, 160, 256, 415, 512, 575, 576, 584):
            pos = len(raw) - d.SNAP + offset
            raw[pos] ^= 1
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                d._samples(raw, case, 16, 0xffff)
            raw[pos] ^= 1

    def test_process(self):
        row = dict(plan=d.digest(b"job"), pid=11, exit=0, err="", result=d.digest(b"raw"))
        d._process(d.encode(row), b"job", b"raw")
        for change in (dict(pid=True), dict(pid=0), dict(pid=2**32), dict(exit=1),
                       dict(err="ff"), dict(result="a"*64), dict(plan="b"*64)):
            with self.assertRaises(ValueError):
                d._process(d.encode({**row, **change}), b"job", b"raw")
