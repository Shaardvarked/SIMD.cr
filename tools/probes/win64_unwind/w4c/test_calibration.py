"""Assembly fixture tests without launching a compiler, linker or observer."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibration as c
from w1a_binary import EXECUTE, READ, Image, PublicMap, Section, Symbol


def calibration_section():
    # Six reviewed bodies in calibration.s. The two fork arms deliberately
    # point at distinct external leaves. REL32 addends are zero in the COFF.
    push = "0101010001600000"
    save = "010903000968020004620000"
    items = (
        ("tail_clean", "5631f6c5f8775ee900000000", push),
        ("tail_late", "5631f65ec5f877e900000000", push),
        ("xmm_clean", "4883ec380f297424200f57f60f28742420c5f8774883c438c3", save),
        ("xmm_late", "4883ec380f297424200f57f60f287424204883c438c5f877c3", save),
        ("two_late", "5685c974095ec5f877e900000000c5f8775ee900000000", push),
        ("two_clean", "5685c97409c5f8775ee900000000c5f8775ee900000000", push),
    )
    path = Path("calibration.obj")
    text = Section(path, 1, ".text", READ | EXECUTE, 0, b"")
    info = Section(path, 2, ".xdata", READ, 0, b"")
    for name, body, record in items:
        sym = Symbol("w4_" + name, text, len(text.data), 2, True)
        text.symbols.append(sym)
        text.data += bytes.fromhex(body)
        text.frames[sym.offset] = (len(text.data), info, len(info.data))
        info.data += bytes.fromhex(record)
    text.size, info.size = len(text.data), len(info.data)
    for offset in (8, 20, 84, 93, 107, 116):
        name = "w1c_simple" if offset in (93, 116) else "w1c_leaf"
        text.relocs[offset] = (4, Symbol(name, None, 0, 2, True))
    return text


def mapped(text):
    """Minimal parsed PE and public map with a section crossing no other inputs."""
    image = Image.__new__(Image)
    public = PublicMap.__new__(PublicMap)
    public.rows, public.image = {}, image
    image.data = bytearray(256)
    struct.pack_into("<H", image.data, 20, 200)
    struct.pack_into("<I", image.data, 132, 6)
    image.size = 0x4000
    linked = bytearray(text.data)
    targets = {"w1c_leaf": 0x1100, "w1c_simple": 0x1102}
    for field, (_, ref) in text.relocs.items():
        struct.pack_into("<i", linked, field, targets[ref.name] - (0x1000 + field + 4))
    for name, target in targets.items():
        public.rows[name] = [(1, target - 0x1000, target, "w1c_controls.obj")]
    for sym in text.symbols:
        public.rows[sym.name] = [(1, sym.offset, 0x1000 + sym.offset, "f calibration.obj")]
    image.frames = {}
    table = bytearray()
    for pc, (end, info, offset) in text.frames.items():
        image.frames[0x1000 + pc] = (0x1000 + end, 0x2000 + offset, 0x3000 + len(table))
        table += struct.pack("<III", 0x1000 + pc, 0x1000 + end, 0x2000 + offset)
    image.sections = {
        1: Section(None, 1, ".text", READ | EXECUTE, 512, linked, 0x1000),
        2: Section(None, 2, ".rdata", READ, info.size, bytearray(info.data), 0x2000),
        3: Section(None, 3, ".pdata", READ, len(table), table, 0x3000),
    }
    return image, public


class CalibrationTests(unittest.TestCase):
    def test_boundaries(self):
        sec = calibration_section()
        self.assertEqual(c._shape(sec), c.ASSEMBLY["calibration"])
        index = {s.name:s for s in sec.symbols}
        rows = {name:c._calibration(sym, index)["cases"] for name, sym in index.items()}
        self.assertEqual(sum(map(len, rows.values())), 42)
        self.assertEqual({(name, row[0]):c.frames.mask(row[-1], c.frames.FIELDS)
                          for name, cases in rows.items() for row in cases if row[-1]},
                         {("w4_xmm_late", 21):1027, ("w4_two_late", 6):19, ("w4_tail_late", 4):19})
        sec.relocs[93], sec.relocs[84] = sec.relocs[84], sec.relocs[93]
        self.assertNotEqual(c._shape(sec), c.ASSEMBLY["calibration"])

    def test_link_rejections(self):
        sec = calibration_section()
        image, public = mapped(sec)
        loc, live = c._bind(image, public, {"calibration":sec})
        self.assertEqual(len(live), 13)
        self.assertEqual(loc["w4_tail_late"]["pdata"], 0x300c)
        for section, at, message in ((1, 16, "changed linked code"), (1, 93, "external relocation"),
                                     (2, 0, "linked unwind mismatch")):
            with self.subTest(reason=message):
                image, public = mapped(sec)
                image.sections[section].data[at] ^= 2
                with self.assertRaisesRegex(ValueError, message):
                    c._bind(image, public, {"calibration":sec})

    def test_incomplete_assignment(self):
        with self.assertRaisesRegex(ValueError, "Gate B states"):
            c._batches({"cases":{}})
