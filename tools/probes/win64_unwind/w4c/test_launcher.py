"""Direct launcher correspondence on small in-memory COFF and PE twins."""
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import launcher
import helper_imports
from w1a_binary import EXECUTE, READ, Image, PublicMap, Section, Symbol


def fixture():
    image = Image.__new__(Image)
    public = PublicMap.__new__(PublicMap)
    public.rows, public.image = {}, image
    image.data = bytearray(256)
    struct.pack_into("<H", image.data, 20, 200)
    struct.pack_into("<I", image.data, 132, 6)
    image.size = 0x4000
    path = Path("direct.obj")
    shim = Section(Path("abi_shim.obj"), 1, ".text", READ | EXECUTE, 8, b"abcdefgh")
    shim.symbols = [Symbol("w4_one", shim, 0, 2, True)]
    literals = Section(path, 2, ".rdata", READ, 16, shim.data + struct.pack("<II", 0, 8))
    literals.symbols = [Symbol("expected", literals, 0, 3, False),
                        Symbol("fixtures", literals, 8, 3, False)]
    # sub rsp,228h; fxsave64 [rsp+32]; mov eax,[rsp+60]
    code = bytearray.fromhex("4881ec28020000 480fae442420 8b44243c")
    text = Section(path, 1, ".text", READ | EXECUTE, 0, b"")
    text.symbols = [Symbol("main", text, 0, 2, True)]
    public.rows["main"] = [(1, 0, 0x1000, "f direct.obj")]
    for sym in literals.symbols:
        code += bytes.fromhex("488d0d00000000")
        text.relocs[len(code)-4] = (4, sym)
        public.rows[sym.name] = [(2, 8+sym.offset, 0x2008+sym.offset, "direct.obj")]
    for i, name in enumerate(("w4_sample", "w4_observe", "w4_sequence", "w4_sequence")):
        code += bytes.fromhex("e800000000")
        text.relocs[len(code)-4] = (4, Symbol(name, None, 0, 2, True))
        owner = "abi_shim.obj" if name == "w4_sequence" else "abi_driver.obj"
        public.rows.setdefault(name, [(1, 256+i, 0x1100+i, "f " + owner)])
    code += bytes.fromhex("4881c428020000c3")
    text.data, text.size = code, len(code)
    info = Section(path, 3, ".xdata", READ, 8, bytes.fromhex("0107020007014500"))
    text.frames[0] = (len(code), info, 0)
    image.frames = {0x1000: (0x1000+len(code), 0x2000, 0x3000)}
    pdata = struct.pack("<III", 0x1000, 0x1000+len(code), 0x2000)
    linked = bytearray(code)
    image.sections = {
        1: Section(None, 1, ".text", READ | EXECUTE, 512, linked, 0x1000),
        2: Section(None, 2, ".rdata", READ, 24, bytearray(info.data + literals.data), 0x2000),
        3: Section(None, 3, ".pdata", READ, 12, pdata, 0x3000),
    }
    for at, (kind, dest) in text.relocs.items():
        struct.pack_into("<i", linked, at, public.public_row(dest.name)[0] - (0x1000 + at + kind))
    return text, image, public, shim


def verify(text, image, public, shim):
    with patch.object(launcher, "read_coff", return_value=[text]), patch.object(Path, "is_file", return_value=False):
        return launcher.verify(Path(), image, public, shim, ["w4_one"])


class LauncherTests(unittest.TestCase):
    def test_link(self):
        text, image, public, shim = fixture()
        self.assertEqual(verify(text, image, public, shim), {"main": 0x1000})
        for section, at, reason in ((1, 7, "changed linked code"), (1, 32, "external relocation"),
                                    (2, 0, "linked unwind"), (2, 8, "changed literal")):
            with self.subTest(reason=reason):
                text, image, public, shim = fixture()
                image.sections[section].data[at] ^= 1
                with self.assertRaisesRegex(ValueError, reason):
                    verify(text, image, public, shim)

    def test_independent_mask(self):
        # Even matching code cannot replace the mask sample or read MXCSR itself.
        for at, reason in ((7, "FXSAVE64"), (16, "MXCSR_MASK")):
            with self.subTest(reason=reason):
                text, image, public, shim = fixture()
                text.data[at] ^= 8 if at == 7 else 4
                image.sections[1].data[at] = text.data[at]
                with self.assertRaisesRegex(ValueError, reason):
                    verify(text, image, public, shim)

    def test_each_sequence_call_must_reach_the_entry(self):
        for index in (0, 1):
            text, image, public, shim = fixture()
            verify(text, image, public, shim)
            fields = [f for f, (_, dest) in text.relocs.items() if dest.name == "w4_sequence"]
            self.assertEqual(len(fields), 2)
            field = fields[index]
            text.data[field] += 1
            image.sections[1].data[field] += 1
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "helper addend"):
                verify(text, image, public, shim)

    def test_shim_offsets_only_for_address_taking(self):
        for offset in (4, 7, 5):
            text, image, public, shim = fixture()
            # Replace a sequence call with LEA in this focused operand test.
            entry = public.public_row("w4_sequence")[0]
            for name, delta in (("w4_status",4),("w4_echo",7)):
                public.rows[name] = [(1, entry+delta-0x1000, entry+delta, "f abi_shim.obj")]
            dest = next(d for _,d in text.relocs.values() if d.name == "w4_sequence")
            text.data = bytes.fromhex("488d05")+struct.pack("<i", offset)+b"\xc3"
            text.frames, text.size, text.relocs = {}, len(text.data), {3:(4,dest)}
            image.sections[1].data[:8] = text.data
            struct.pack_into("<i", image.sections[1].data, 3, entry+offset-0x1007)
            check = helper_imports.verify
            if offset in (4, 7):
                check(public, {text:0x1000}, startup=False)
            else:
                with self.assertRaisesRegex(ValueError, "shim address"):
                    check(public, {text:0x1000}, startup=False)

    def test_missing_sequence_call(self):
        text, image, public, shim = fixture()
        # One remaining correct call does not cover the other fixture.
        field = next(f for f, (_,d) in text.relocs.items() if d.name == "w4_sequence")
        text.data[field-1] = image.sections[1].data[field-1] = 0xe9
        with self.assertRaisesRegex(ValueError, "launcher calls w4_sequence"):
            verify(text, image, public, shim)

    def test_missing_sample_call(self):
        text, image, public, shim = fixture()
        text.data[31] = image.sections[1].data[31] = 0xe9  # jmp
        with self.assertRaisesRegex(ValueError, "launcher calls w4_sample"):
            verify(text, image, public, shim)

    def test_static_map(self):
        for offset, owner, reason in ((9, "direct.obj", "launcher placement"),
                                      (8, "other.obj", "wrong map owner")):
            with self.subTest(reason=reason):
                text, image, public, shim = fixture()
                public.rows["expected"] = [(2, offset, 0x2000+offset, owner)]
                with self.assertRaisesRegex(ValueError, reason):
                    verify(text, image, public, shim)

    def test_private_rows_are_opt_in(self):
        _, image, _, _ = fixture()
        image.base = 0x140000000
        data = (b"Preferred load address is 0000000140000000\n"
                b" 0001:00000000 main 0000000140001000 f direct.obj\n"
                b" Static symbols\n"
                b" 0002:00000008 expected 0000000140002008 direct.obj\n")
        with patch.object(Path, "read_bytes", return_value=data):
            self.assertEqual(set(PublicMap("direct.map", image).rows), {"main"})
            full = PublicMap("direct.map", image, include_static=True)
            self.assertEqual(full.public_row("expected"), (0x2008, "direct.obj"))

    def test_loader_fixup(self):
        for base, offset, kind in ((0x1000, 7, "code"), (0x2000, 10, "literal")):
            with self.subTest(kind=kind):
                text, image, public, shim = fixture()
                reloc = struct.pack("<IIHH", base, 12, 0xa000 | offset, 0)
                image.sections[4] = Section(None, 4, ".reloc", READ, 12, reloc, 0x3100)
                struct.pack_into("<II", image.data, 176, 0x3100, 12)
                with self.assertRaisesRegex(ValueError, "base relocation into " + kind):
                    verify(text, image, public, shim)

    def test_table_identity(self):
        for at, name in ((0, "expected"), (8, "fixtures")):
            with self.subTest(table=name):
                text, image, public, shim = fixture()
                literals = next(iter(text.relocs.values()))[1].section
                literals.data = bytearray(literals.data)
                literals.data[at] ^= 1
                image.sections[2].data[8+at] ^= 1
                with self.assertRaisesRegex(ValueError, "launcher table " + name):
                    verify(text, image, public, shim)
