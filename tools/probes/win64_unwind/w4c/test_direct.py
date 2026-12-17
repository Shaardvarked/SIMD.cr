"""Direct Windows control reader. No native images needed."""
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direct as d
import baseline_abi as abi
import launcher
from w1a_binary import EXECUTE, READ, Image, PublicMap, Section, Symbol


def samples(case, count, mask=0xffff):
    blob = bytearray(d._expectations(case, count))
    for pos in range(0, len(blob), d.SNAP):
        struct.pack_into("<I", blob, pos+28, mask)
        struct.pack_into("<Q", blob, pos+576, 0x80000)
    return blob


class DriverMapping(unittest.TestCase):
    def setUp(self):
        # Two callers and a private helper, all saving rbx. Keep the two
        # shim leaves distinct so a call to the wrong endpoint is visible.
        caller = bytes.fromhex("53 e8 00000000 5b c3")
        code = caller + bytes.fromhex("53 5b c3") + caller
        driver = Section(Path("abi_driver.obj"), 1, ".text", READ|EXECUTE, len(code), code)
        shim = Section(Path("abi_shim.obj"), 1, ".text", READ|EXECUTE, 2, b"\xc3\xc3")
        info = Section(driver.path, 2, ".xdata", READ, 24, bytes.fromhex("0101010001300000")*3)
        image, public = Image.__new__(Image), PublicMap.__new__(PublicMap)
        image.size = 0x4000
        image.frames, public.rows, public.image = {}, {}, image
        linked = bytearray(code.ljust(32, b"\x90")+shim.data)
        pdata = bytearray()
        for i, (name, at, end) in enumerate((("w4_sample",0,8), ("prepare",8,11), ("w4_observe",11,19))):
            driver.symbols.append(Symbol(name, driver, at, 3 if i == 1 else 2, True))
            driver.frames[at] = (end, info, 8*i)
            image.frames[0x1000+at] = (0x1000+end, 0x2000+8*i, 0x3000+12*i)
            pdata += struct.pack("<III", 0x1000+at, 0x1000+end, 0x2000+8*i)
            if i != 1:
                public.rows[name] = [(1, at, 0x1000+at, "f abi_driver.obj")]
        for i, (name, field) in enumerate((("w4_sequence",13), ("w4_status",2))):
            shim.symbols.append(Symbol(name, shim, i, 2, True))
            public.rows[name] = [(1, 32+i, 0x1020+i, "f abi_shim.obj")]
            driver.relocs[field] = (4, Symbol(name, None, 0, 2, True))
            struct.pack_into("<i", linked, field, 32+i-field-4)
        image.sections = {
            1: Section(None, 1, ".text", READ|EXECUTE, len(linked), linked, 0x1000),
            2: Section(None, 2, ".rdata", READ, 24, bytearray(info.data), 0x2000),
            3: Section(None, 3, ".pdata", READ, len(pdata), pdata, 0x3000),
        }
        self.image, self.public, self.driver, self.shim = image, public, driver, shim
        self.assertEqual(self.mapping(), dict(w4_sequence=0x1020, w4_status=0x1021,
                                              w4_sample=0x1000, w4_observe=0x100b))

    def mapping(self, relocations=b""):
        with patch.object(d, "Image", return_value=self.image), patch.object(
                d, "PublicMap", return_value=self.public), patch.object(
                d, "_section", return_value=self.driver), patch.object(
                launcher, "verify", return_value={}), patch("image_reloc.directory", return_value=relocations):
            return d._mapping(Path(), self.shim)

    def test_driver_unwind_records(self):
        for start, (end, unwind, pdata) in list(self.image.frames.items()):
            with self.subTest(start=start), patch.dict(self.image.frames, {start:(end-1, unwind, pdata)}):
                with self.assertRaisesRegex(ValueError, "linked unwind mismatch"):
                    self.mapping()
            data = self.image.sections[2].data
            data[unwind-0x2000+5] ^= 0x10
            with self.subTest(unwind=unwind), self.assertRaisesRegex(ValueError, "linked unwind mismatch"):
                self.mapping()
            data[unwind-0x2000+5] ^= 0x10

    def test_driver_call_owners(self):
        # Swapping both calls in the COFF and PE preserves the set of targets.
        refs = self.driver.relocs
        refs[2], refs[13] = refs[13], refs[2]
        for pos, dest in ((2, 32), (13, 33)):
            struct.pack_into("<i", self.image.sections[1].data, pos, dest-pos-4)
        with self.assertRaisesRegex(ValueError, "driver shim targets"):
            self.mapping()

    def test_driver_loader_writes(self):
        for base, kind in ((0x2000, "xdata"), (0x3000, "pdata")):
            reloc = struct.pack("<IIHH", base, 12, 0xa008, 0)
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "base relocation into "+kind):
                self.mapping(reloc)


class Direct(unittest.TestCase):
    def test_h1_mask_agrees_with_independent_process_sample(self):
        case = ("base", 1, 0x5f80)
        def check(raw, mask):
            abi.canonical_samples(abi.normalize_rsp(raw,d.COUNT), 1, 0x5f80, mask)
        for mask in (0,0xffbf,0xffff,0x2ffff):
            raw = samples(case,d.COUNT,mask)
            check(raw,mask)
            changed = 0xffbf if not mask else 0
            with self.assertRaisesRegex(ValueError,"MXCSR capability"):
                check(raw,changed)
            for i in (0,1,2*d.COUNT-1):
                pos = i*d.SNAP+28
                struct.pack_into("<I",raw,pos,changed)
                with self.subTest(mask=mask,i=i), self.assertRaisesRegex(ValueError,"MXCSR capability"):
                    check(raw,mask)
                struct.pack_into("<I",raw,pos,mask)
        for mask in (0x8002ffff,0x1ffff,0x1f80):
            with self.subTest(mask=mask), self.assertRaisesRegex(ValueError,"reserved MXCSR mask|unsupported MXCSR"):
                check(samples(case,d.COUNT,mask),mask)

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
