"""Small offline triples of H1 object, captured COFF, and linked MSVC bytes."""
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import production
from w1a_binary import EXECUTE, READ, WRITE, Image, PublicMap, Section, Symbol


class Production(unittest.TestCase):
    def setUp(self):
        # The reviewed root calls the additional static fallback via REL32.
        self.root = "probe_fp16_to_f32"
        owner = Path("_main.o3.obj")
        self.code = Section(owner, 1, ".text", EXECUTE|READ, 9, b"\x53\xe8"+bytes(4)+b"\x5b\xc3\xc3")
        self.main = Symbol(self.root, self.code, 0, 2, True)
        self.fallback = Symbol("fallback", self.code, 8, 3, True)
        self.code.symbols = [self.main, self.fallback]
        self.code.relocs[2] = (4, self.fallback)
        self.info = Section(owner, 2, ".xdata", READ, 8, bytes.fromhex("0101010001300000"))
        self.code.frames[0] = (8, self.info, 0)
        self.symbols = {s.name: s for s in self.code.symbols}
        self.exports = {}
        self.frozen = {name: production._body(s, self.exports) for name,s in self.symbols.items()}
        self.image = Image.__new__(Image)
        self.image.frames = {4096: (4104, 8192, 12288)}
        self.text = Section(owner, 1, ".text", EXECUTE|READ, 9,
                            b"\x53\xe8"+struct.pack("<i", 2)+b"\x5b\xc3\xc3", 4096)
        self.image.sections = {1: self.text, 2: Section(owner, 2, ".rdata", READ, 8, self.info.data, 8192)}
        self.image.size = 16384
        self.public = PublicMap.__new__(PublicMap)
        self.public.image = self.image
        self.public.rows = {n: [(1, s.offset, 4096+s.offset, "f   "+owner.name)]
                            for n,s in self.symbols.items()}
        self.reviewed = {self.root: dict(start=4096, length=8)}
        rows = self.inspect()
        self.assertEqual(rows[self.root], dict(start=4096, length=8, framed=True, internal=1,
                                              outside=0, sites=[], unresolved=0))
        self.assertFalse(rows["fallback"]["framed"])

    def inspect(self, relocations=b"", *, ranges=None):
        with patch("image_reloc.directory", return_value=relocations):
            return production._inspect(self.public, self.symbols, self.frozen, self.reviewed,
                                       self.exports, ranges=ranges)

    def test_changed_link_or_displacement(self):
        for pos, why in ((8, "linked production code"), (2, "internal destination")):
            changed = bytearray(self.text.data)
            changed[pos] ^= 1
            with patch.object(self.text, "data", bytes(changed)), self.assertRaisesRegex(ValueError, why):
                self.inspect()

    def test_consistent_wrong_object_and_image(self):
        self.code.data = b"\x55"+self.code.data[1:]
        self.text.data = b"\x55"+self.text.data[1:]
        with self.assertRaisesRegex(ValueError, "COFF differs"):
            self.inspect()

    def test_internal_reference_cannot_be_relabelled_external(self):
        self.code.relocs[2] = (4, Symbol("external", None, 0, 2, False))
        with self.assertRaisesRegex(ValueError, "COFF differs"):
            self.inspect()
        self.frozen[self.root] = production._body(self.main, self.exports)
        with self.assertRaisesRegex(ValueError, "missing or ambiguous definition"):
            self.inspect()
        self.exports["external"] = [Symbol("external", self.code, 8, 2, True)]
        self.public.rows["external"] = [(1, 8, 4104, "f   _main.o3.obj")]
        row = self.inspect()[self.root]
        self.assertEqual((row["internal"], row["unresolved"]), (0, 1))
        self.assertEqual(row["sites"], [dict(field=2, kind="external_code", symbol="external",
                                            owner="_main.o3.obj", rva=4104)])
        self.text.data = self.text.data[:2]+struct.pack("<i", 1)+self.text.data[6:]
        with self.assertRaisesRegex(ValueError, "wrong named destination"):
            self.inspect()

    def external(self, code, *, offset=0, framed=False):
        # A distinct external contribution. The COFF symbol, MAP and caller
        # all agree even when the symbol moves inside the first instruction.
        owner = Path("external.obj")
        sec = Section(owner, 1, ".text", EXECUTE|READ, len(code), code)
        dest = Symbol("external", sec, offset, 2, True)
        sec.symbols = [dest]
        self.exports["external"] = [dest]
        self.public.rows["external"] = [(3, offset, 6144+offset, "f   external.obj")]
        self.image.sections[3] = Section(owner, 3, ".text", EXECUTE|READ, len(code), code, 6144)
        self.code.relocs[2] = (4, Symbol("external", None, 0, 2, False))
        self.frozen[self.root] = production._body(self.main, self.exports)
        self.text.data = self.text.data[:2]+struct.pack("<i", 6144+offset-4102)+self.text.data[6:]
        if framed:
            info = Section(owner, 2, ".xdata", READ, 8, bytes.fromhex("0104010004420000"))
            sec.frames[0] = (len(code), info, 0)
            self.image.sections[4] = Section(owner, 4, ".rdata", READ, 8, info.data, 8200)
            self.image.frames[6144] = (6144+len(code), 8200, 12300)
        return sec

    def test_external_runtime_entry(self):
        code = bytes.fromhex("4883ec28 4883c428 c3")
        self.external(code, framed=True)
        self.assertEqual(self.inspect()[self.root]["sites"][0]["rva"], 6144)
        for offset in (1, 4):
            self.external(code, offset=offset, framed=True)
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "inside runtime"):
                self.inspect()

    def test_external_metadata_and_code(self):
        code = bytes.fromhex("4883ec28 4883c428 c3")
        sec = self.external(code, framed=True)
        self.inspect()
        self.image.sections[3].data = bytes.fromhex("4883ec38")+code[4:]
        with self.assertRaisesRegex(ValueError, "external entry code"):
            self.inspect()
        self.image.sections[3].data = code
        with self.assertRaisesRegex(ValueError, "base relocation into external"):
            self.inspect(struct.pack("<IIHH", 4096, 12, 0xa800, 0))
        self.image.sections[4].data = bytes.fromhex("0104010004320000")
        with self.assertRaisesRegex(ValueError, "linked unwind"):
            self.inspect()
        sec.frames.clear()
        with self.assertRaisesRegex(ValueError, "unexpected leaf frame"):
            self.inspect()

    def test_external_stack_access_after_prologue(self):
        code = bytes.fromhex("4883ec28 8b542424 4883c428 c3")
        self.external(code, framed=True)
        ranges = []
        self.inspect(ranges=ranges)
        self.assertIn((6144, "external code", len(code)), ranges)
        # An image-only change turns a local load into a fifth argument
        # at entry RSP+40 without changing the frame or call destination.
        image = self.image.sections[3]
        with patch.object(image, "data", code[:7]+b"\x50"+code[8:]), self.assertRaisesRegex(
                ValueError, "changed external body"):
            self.inspect()
        with self.assertRaisesRegex(ValueError, "base relocation into external code"):
            self.inspect(struct.pack("<IIHH", 4096, 12, 0xa807, 0))
        self.inspect()

    def test_external_body_relocation(self):
        code = bytes.fromhex("4883ec28 e800000000 4883c428 c3")
        sec = self.external(code, framed=True)
        sec.relocs[5] = (4, Symbol("fallback", None, 0, 2, True))
        image = self.image.sections[3]
        def relocate(rva):
            image.data = code[:5]+struct.pack("<i", rva-(6144+9))+code[9:]
        relocate(4104)
        self.inspect()
        relocate(4096)
        with self.assertRaisesRegex(ValueError, "external relocation fallback"):
            self.inspect()
        relocate(4104)
        self.inspect()

    def test_external_leaf_boundaries(self):
        # Both +1 (mov eax,ecx) and +3 (ret) decode if started there.
        # The preceding unframed return and its alignment are valid.
        code = bytes.fromhex("89d0 c3 6690 4889c8 c3")
        self.external(code, offset=5)
        self.assertEqual(self.inspect()[self.root]["sites"][0]["rva"], 6149)
        for offset, reason in ((3, "padding"), (6, "instruction boundary"), (8, "fallthrough")):
            self.external(code, offset=offset)
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, reason):
                self.inspect()

    def test_external_leaf_requires_independent_boundaries(self):
        code = bytes.fromhex("c3 4889c8 c3")
        sec = self.external(code, offset=1)
        self.inspect()
        for text in (sec, self.image.sections[3]):
            with patch.object(text, "data", b"\x48"+code[1:]), self.assertRaisesRegex(
                    ValueError, "instruction boundary"):
                self.inspect()
        for op in ("53", "4889cb"):
            self.external(bytes.fromhex(op+" c3"))
            with self.assertRaisesRegex(ValueError, "external leaf writes saved state"):
                self.inspect()

    def test_external_branch_across_return(self):
        # The next leaf occupies [4,8). Both contributions must independently
        # permit a branch away, a branch past the body or a tail jump to +4.
        leaf = bytes.fromhex("4889c8 c3")
        for prefix in ("7500 c3 90", "7506 c3 90", "9090 eb00"):
            sec = self.external(bytes.fromhex(prefix)+leaf, offset=4)
            self.inspect()
        for prefix in ("7502 c3 90", "7503 c3 90", "eb03 c3 90", "eb05 6690"):
            for text in (sec, self.image.sections[3]):
                with self.subTest(prefix=prefix, section=text.index), patch.object(
                        text, "data", bytes.fromhex(prefix)+leaf), self.assertRaisesRegex(
                            ValueError, "branch into external body"):
                    self.inspect()

    def test_external_branch_relocation(self):
        # The unlinked jump has a zero addend. Its same-section target,
        # independently of the linked target, must be the entry or outside.
        code = bytes.fromhex("e9 00000000 c3 90 4889c8 c3")
        sec = self.external(code, offset=7)
        self.image.sections[3].data = code[:1]+struct.pack("<i", 2)+code[5:]
        sec.relocs[1] = (4, sec.symbols[0])
        self.inspect()
        for target, addend in ((7, 1), (8, 0)):
            sec.relocs[1] = (4, Symbol("target", sec, target, 3, True))
            sec.data = code[:1]+struct.pack("<i", addend)+code[5:]
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "branch into external"):
                self.inspect()

    def test_external_leaf_must_not_span_frame(self):
        self.external(bytes.fromhex("4889c8 c3"))
        self.inspect()
        self.image.frames[6147] = (6148, 8192, 12300)
        with self.assertRaisesRegex(ValueError, "overlaps runtime"):
            self.inspect()

    def test_changed_unwind_and_false_leaf(self):
        self.image.sections[2].data = bytes.fromhex("0101010001500000")
        with self.assertRaisesRegex(ValueError, "linked unwind"):
            self.inspect()
        self.info.data = self.image.sections[2].data
        with self.assertRaisesRegex(ValueError, "COFF differs"):
            self.inspect()
        self.frozen[self.root] = production._body(self.main, self.exports)
        self.image.frames[4104] = (4105, 8192, 12300)
        with self.assertRaisesRegex(ValueError, "leaf frame"):
            self.inspect()

    def test_static_map_spelling_owner_and_scope(self):
        self.public.rows[".66.allback"] = self.public.rows["fallback"]
        with self.assertRaisesRegex(ValueError, "ambiguous production map"):
            self.inspect()
        del self.public.rows[".66.allback"]
        self.public.rows["fallback"] = [(1, 8, 4104, "f   other.obj")]
        with self.assertRaisesRegex(ValueError, "map owner"):
            self.inspect()
        del self.public.rows["fallback"]
        with self.assertRaisesRegex(ValueError, "missing or ambiguous"):
            self.inspect()

    def test_reviewed_interval_and_loader_fixup(self):
        for page in (4096, 8192, 12288):
            with self.assertRaisesRegex(ValueError, "unexpected base relocation"):
                self.inspect(struct.pack("<IIHH", page, 12, 0xa000, 0))
        self.reviewed[self.root]["length"] -= 1
        with self.assertRaisesRegex(ValueError, "reviewed target"):
            self.inspect()

    def data_fixture(self, before, after, name, data, linked, *, writable=False, addend=0):
        # Give the relocated operand a single leaf body with no unrelated fixups.
        field = len(before)
        code = before+struct.pack("<i", addend)+after
        self.code.data, self.code.size = code, len(code)
        self.code.frames = {}
        self.code.symbols = [self.main]
        flags = READ|WRITE if writable else READ
        sec = Section(self.code.path, 2, ".bss" if writable else ".rdata", flags, len(linked), data)
        self.code.relocs = {field: (4, Symbol(name, sec, 0, 3, False))}
        self.symbols = {self.root: self.main}
        self.reviewed[self.root]["length"] = len(code)
        self.image.frames = {}
        self.text.data = before+struct.pack("<i", 4096+addend-field-4)+after
        self.text.size = len(code)
        self.image.sections[2] = Section(sec.path, 2, sec.name, flags, len(linked), linked, 8192)
        if name != ".rdata":
            self.public.rows[name] = [(2, 0, 8192, sec.path.name)]
        return sec

    def test_mutable_target_accounts_for_trailing_immediate(self):
        # TEST byte ptr [rip+disp32],1 uses next IP, one byte past the REL32 field.
        self.data_fixture(b"\xf6\x05", b"\x01\xc3", "features", b"", bytes(4),
                          writable=True, addend=-1)
        self.frozen = {self.root: production._body(self.main, self.exports)}
        body = self.inspect()[self.root]
        self.assertEqual((body["outside"], body["unresolved"]), (1, 1))
        self.assertEqual(body["sites"][0]["kind"], "mutable_data")
        self.assertEqual(body["sites"][0]["rva"], 8192)
        # Runtime content is deliberately beyond the static observation.
        self.image.sections[2].data = bytes.fromhex("ffffffff")
        self.assertEqual(self.inspect()[self.root], body)
        self.text.data = self.text.data[:2]+struct.pack("<i", 4090)+self.text.data[6:]
        with self.assertRaisesRegex(ValueError, "named destination"):
            self.inspect()

    def test_literal_frozen_contents_and_loader_writes(self):
        name = "Proc(SIMD::CPU::DispatchEvent, Nil):type_id"
        sec = self.data_fixture(b"\x8b\x05", b"\xc3", name, b"abcd", b"abcd")
        self.frozen = {self.root: production._body(self.main, self.exports)}
        body = self.inspect()[self.root]
        self.assertEqual(body["unresolved"], 0)
        self.assertEqual(body["sites"][0]["sha256"], production.digest(b"abcd"))
        with self.assertRaisesRegex(ValueError, "unexpected base relocation"):
            self.inspect(struct.pack("<IIHH", 4096, 12, 0xafff, 0))
        self.image.base = 0x140000000
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"probe.map"
            line = f" 0002:00000000   {name}  0000000140002000   _main.o3.obj\n"
            for n in (1, 2):
                path.write_text("Preferred load address is 0000000140000000\n"+line*n)
                public = production._map(path, self.image, self.frozen)
                if n == 1:
                    self.assertEqual(public.public_row(name)[0], 8192)
                else:
                    with self.assertRaisesRegex(ValueError, "ambiguous"):
                        public.public_row(name)
        self.image.sections[2].data = b"abcd"[::-1]
        with self.assertRaisesRegex(ValueError, "literal"):
            self.inspect()
        sec.data = self.image.sections[2].data
        with self.assertRaisesRegex(ValueError, "COFF differs"):
            self.inspect()

    def test_jump_table_checks_ordered_destinations(self):
        # Two-way switch and three returns at offsets 23, 24 and 25.
        sec = self.data_fixture(bytes.fromhex("83f901 7714 89c8 4c8d15"),
                                bytes.fromhex("49630482 4c01d0 ffe0 c3 c3 c3"), ".rdata",
                                struct.pack("<ii", 27, 32), struct.pack("<ii", 23-4096, 24-4096))
        sec.relocs = {0: (4, self.main), 4: (4, self.main)}
        self.frozen = {self.root: production._body(self.main, self.exports)}
        self.assertEqual(self.inspect()[self.root]["sites"][0]["kind"], "jump_table")
        self.image.sections[2].data = struct.pack("<ii", 24-4096, 23-4096)
        with self.assertRaisesRegex(ValueError, "wrong production jump table"):
            self.inspect()
        sec.data = struct.pack("<ii", 28, 31)
        with self.assertRaisesRegex(ValueError, "COFF differs"):
            self.inspect()

    def test_inventory_object_and_receipt_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"inventory").mkdir()
            (folder/"inventory"/"w4-inventory.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "frozen H1 inventory"):
                production._inventory(folder)
            (folder/"probe.obj").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "wrong frozen object"):
                production._reference(folder, {self.root: dict(object="probe.obj", object_sha256="0"*64)})
            (folder/"inputs.json").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed layout receipt"):
                production._capture(folder, "ordinary", "S1", {}, {}, {}, dict(receipt="0"*64))


if __name__ == "__main__":
    unittest.main()
