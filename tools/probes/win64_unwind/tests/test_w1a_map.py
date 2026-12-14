"""Offline W1a proof controls. Never run the Windows images produced here."""
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from w1a_binary import COMDAT, EXECUTE, READ, Image, PublicMap, Section, Symbol
from w1a import cross_pair
from w1a_build import PILOTS, record
from w1a_live import startup_import
from w1a_map import Instruction, Proof, ROOTS, compare, prove_controls, unwind_record


def tool(name, package):
    return shutil.which(name) or shutil.which(name, path=f"/opt/homebrew/opt/{package}/bin")


CLANG = tool("clang", "llvm")
OBJDUMP = tool("llvm-objdump", "llvm")
LINK = tool("lld-link", "lld@22")


def changed_image(source, rva, payload):
    image = Image(source)
    section, = [s for s in image.sections.values() if s.rva <= rva < s.rva + s.size]
    data = bytearray(image.data)
    pos = data.index(section.data) + rva - section.rva
    data[pos:pos + len(payload)] = payload
    path = source.with_suffix(".changed.exe")
    path.write_bytes(data)
    return path


@unittest.skipUnless(CLANG and OBJDUMP and LINK, "needs clang, llvm-objdump and lld-link")
class RealControlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix="W1a maps ")
        cls.addClassCleanup(temp.cleanup)
        root = cls.root = Path(temp.name)
        cls.objects = []
        for stem in ("w1a_entry", "w1a_controls"):
            obj = root / (stem + ".obj")
            subprocess.run([CLANG, "--target=x86_64-pc-windows-msvc", "-O1", "-ffunction-sections",
                            "-funwind-tables", "-fno-stack-protector", "-c", HERE / (stem + ".c"),
                            "-o", obj], check=True)
            cls.objects.append(obj)
        for mode, opts in (("S1", ["ref", "icf"]), ("retention", ["noref", "noicf"])):
            subprocess.run([LINK, "/entry:w1a_entry", "/subsystem:console", "/nodefaultlib",
                            "/out:" + mode + ".exe", "/map:" + mode + ".map",
                            *("/opt:" + flag for flag in opts), *cls.objects], check=True, cwd=root)

    def check(self, mode="S1", *, image=None, link_map=None):
        return prove_controls(image or self.root / (mode + ".exe"),
                              link_map or self.root / (mode + ".map"),
                              self.objects, mode=mode, objdump=OBJDUMP)

    def modified_map(self, *omit, conflict=None):
        path = self.root / "modified.map"
        public = (self.root / "S1.map").read_text().split("Static symbols")[0]
        lines = [line for line in public.splitlines() if not set(line.split()).intersection(omit)]
        if conflict:
            different = next(line for line in lines if "different" in line.split())
            lines.append(different.replace("different", conflict))
        path.write_text("\n".join(lines) + "\n")
        return path

    def test_real_comdats_and_private_walk(self):
        keep = self.check("retention")
        folded = self.check(link_map=self.modified_map())
        self.assertEqual(len({keep[n]["rva"] for n in ("twin_a", "twin_b", "different", "unused")}), 4)
        self.assertTrue(folded["unused"]["removed"])
        a, b = folded["twin_a"], folded["twin_b"]
        self.assertNotEqual(a["section"], b["section"])
        self.assertNotEqual(a["edges"][0]["instruction"], b["edges"][0]["instruction"])
        self.assertEqual(a["rva"], b["rva"])
        self.assertNotEqual(a["rva"], folded["different"]["rva"])
        self.assertEqual(folded["hidden"]["storage"], "static")
        self.assertEqual(folded["hidden"]["edges"][0]["source"], "bridge")
        self.assertEqual(folded["hidden"]["data"][0]["width"], 16)

    def test_aliases_and_each_live_displacement(self):
        for twin in ("twin_a", "twin_b"):
            with self.subTest(twin=twin):
                link_map = self.modified_map(twin)
                folded = self.check(link_map=link_map)
                self.assertFalse(folded[twin]["mapped"])
                pc = folded[twin]["edges"][0]["instruction"]
                delta = folded["different"]["rva"] - pc - 5
                image = changed_image(self.root / "S1.exe", pc + 1, struct.pack("<i", delta))
                with self.assertRaisesRegex(ValueError, "wrong linked edge or map address for " + twin):
                    self.check(image=image, link_map=link_map)
                with self.assertRaisesRegex(ValueError, "wrong linked edge or map address for " + twin):
                    self.check(link_map=self.modified_map(twin, conflict=twin))
        with self.assertRaisesRegex(ValueError, "missing folded leader"):
            self.check(link_map=self.modified_map("twin_a", "twin_b"))

    def test_stale_map_fails_without_receipt(self):
        keep = self.check("retention")
        folded = self.check()
        self.assertEqual(keep["hidden"]["rva"], folded["hidden"]["rva"])
        for image, other in (("S1", "retention"), ("retention", "S1")):
            with self.assertRaisesRegex(ValueError, "wrong linked edge or map address for twin_b"):
                self.check(image, link_map=self.root / (other + ".map"))

    def test_swaps_require_matching_addresses_and_a_specific_edge(self):
        # Two real fixed addresses stand in for the Crystal pilots in this
        # control-only link. The runner checks both actual Crystal RVAs.
        builds, receipts = {}, []
        for mode in ("retention", "S1"):
            c = self.check(mode)
            fixed = dict(zip(PILOTS, (c["bridge"], c["hidden"])))
            builds[mode] = dict(pilots=fixed, controls={k: v["rva"] for k, v in c.items()})
            receipts.append(dict(mode=mode, inputs=[], objects=self.objects,
                                 image=record(self.root / (mode + ".exe")),
                                 map=record(self.root / (mode + ".map"))))
        for omit in ("twin_a", "twin_b"):
            receipts[1]["map"] = record(self.modified_map(omit))
            checks = cross_pair(*receipts, builds)
            self.assertEqual(set(checks), {"S1", "retention"})
            for r in checks.values():
                self.assertEqual(r["receipt"], "stale map")
                self.assertEqual(r["independent_mapping"], "wrong linked edge or map address for twin_b")
        with patch("w1a_map.prove_controls", side_effect=ValueError("wrong map owner")):
            with self.assertRaisesRegex(ValueError, "unrelated reason"):
                cross_pair(*receipts, builds)
        builds["S1"]["pilots"][PILOTS[0]]["rva"] += 32
        with self.assertRaisesRegex(ValueError, "identical pilot"):
            cross_pair(*receipts, builds)

    def test_constant_data_displacement_and_last_byte(self):
        hidden = self.check()["hidden"]
        ref, = hidden["data"]
        self.assertEqual(ref["hex"], struct.pack("<IIII", 101, 103, 107, 109).hex())
        image = self.root / "S1.exe"
        for where, payload in ((ref["target"] + 15, b"\x01"),
                               (hidden["rva"] + ref["field"], struct.pack("<i", ref["target"] + 4
                                - hidden["rva"] - ref["field"] - 4))):
            with self.assertRaisesRegex(ValueError, "constant bytes differ for table"):
                self.check(image=changed_image(image, where, payload))

    def test_referenced_unwind_and_range(self):
        hidden = self.check()["hidden"]
        source = self.root / "S1.exe"
        with self.assertRaisesRegex(ValueError, "unwind record mismatch for hidden"):
            self.check(image=changed_image(source, hidden["unwind_rva"], b"\x09"))
        with self.assertRaisesRegex(ValueError, "wrong target range for hidden"):
            self.check(image=changed_image(source, hidden["pdata_rva"] + 4,
                                           struct.pack("<I", hidden["end"] - 1)))


class StartupTest(unittest.TestCase):
    def test_call_thunk_and_import_identity(self):
        image = Image.__new__(Image)
        code = b"\xff\x25" + struct.pack("<i", 0x2080 - 0x1006) + b"\x90" * 16
        data = bytearray(256)
        struct.pack_into("<5I", data, 0, 0x2040, 0, 0, 0x2050, 0x2080)
        struct.pack_into("<Q", data, 0x40, 0x20a0)
        struct.pack_into("<Q", data, 0x80, 0x20a0)
        data[0x50:0x5d] = b"ucrtbase.dll\0"
        data[0xa2:0xa9] = b"malloc\0"
        image.imports = (0x2000, 40)
        image.sections = {1: Section(Path("test"), 1, ".text", READ | EXECUTE, len(code), code, 0x1000),
                          2: Section(Path("test"), 2, ".rdata", READ, len(data), data, 0x2000)}
        public = PublicMap.__new__(PublicMap)
        public.image = image
        public.rows = {"malloc": [(1, 0, 0x1000, "crt")], "__imp_malloc": [(2, 128, 0x2080, "crt")]}
        check = lambda pc: startup_import(image, public, "malloc", pc, True)
        self.assertEqual(check(0x1000)["slot"], 0x2080)
        with self.assertRaisesRegex(ValueError, "wrong startup thunk"):
            check(0x1006)
        public.rows["malloc"] = [(1, 6, 0x1006, "crt")]
        with self.assertRaisesRegex(ValueError, "wrong startup map target"):
            check(0x1000)
        del public.rows["malloc"]
        self.assertEqual(check(0x1000)["symbol"], "malloc")
        data[0xa2:0xa9] = b"calloc\0"
        with self.assertRaisesRegex(ValueError, "wrong startup import"):
            check(0x1000)
        data[0xa2:0xa9] = b"malloc\0"
        data[0x50:0x5d] = b"otherlib.dll\0"
        with self.assertRaisesRegex(ValueError, "wrong startup import"):
            check(0x1000)


class OperandTest(unittest.TestCase):
    @staticmethod
    def sample(start, target, *, payload=2, reg=0x10, operand="K"):
        # movsd disp32(%rip),%xmm0 with an image-specific displacement.
        code = bytes([0xf2, 0x0f, reg, 5]) + struct.pack("<i", target - start - 8)
        unwind = bytes([1, 8, 2, 0, 8, 0x68, payload, 0])
        row = dict(rva=start, code_hex=code.hex(), symbol="example", calls=[], tables=[],
                   instructions=[dict(offset=0, op="movsd")], unwind_hex=unwind.hex(),
                   unwind=unwind_record(unwind)[1],
                   data=[dict(symbol=operand, addend=0, field=4, relocation=4, input_addend=0, width=8,
                              writable=False, target=target, instruction=start)])
        return dict(mode="S1", instrumented=start == 0x1000, pilots={name: row for name in ROOTS})

    def test_normalize_only_verified_layout(self):
        left = self.sample(0x1000, 0x3000)
        right = self.sample(0x2000, 0x5200)
        self.assertEqual(compare(left, right)["matched"], list(ROOTS))
        for kw in (dict(reg=0x11), dict(operand="other")):
            with self.assertRaisesRegex(ValueError, "changed instructions or references"):
                compare(left, self.sample(0x2000, 0x5200, **kw))
        with self.assertRaisesRegex(ValueError, "changed unwind record"):
            compare(left, self.sample(0x2000, 0x5200, payload=3))
        right["pilots"]["dot_f32_avx2"]["data"][0]["target"] += 1
        with self.assertRaisesRegex(ValueError, "relocation disagrees"):
            compare(left, right)

    def test_truncated_operand_slot(self):
        with self.assertRaisesRegex(ValueError, "slot count"):
            unwind_record(bytes([1, 8, 1, 0, 8, 0x68, 2, 0]))

    def test_narrow_load_requires_whole_folded_constant(self):
        proof = Proof.__new__(Proof)
        literal = bytes.fromhex("00003043000030450000000000000000")
        section = Section(Path("input.obj"), 4, ".rdata", READ | COMDAT | 0x40,
                          len(literal), literal, selection=2)
        sym = Symbol("__xmm@" + literal[::-1].hex(), section, 0, 2, False)
        proof.image = Image.__new__(Image)
        pe = Section(Path("a.exe"), 2, ".rdata", READ, 32, literal + bytes(16), 0x2000)
        proof.image.sections = {2: pe}
        proof.bases, proof.ranges, proof.defs = {}, {}, {sym.name: [sym]}
        proof.public = PublicMap.__new__(PublicMap)
        proof.public.image, proof.public.rows = proof.image, {}
        seq = [Instruction(0x1000, b"", "movq", "(%rip), %xmm1")]
        ref = proof.data(sym, 0, 0x2000, seq, 0)
        self.assertEqual(ref["width"], 8)
        self.assertEqual(ref["hex"], literal.hex())
        with self.assertRaisesRegex(ValueError, "constant address mismatch"):
            proof.data(sym, 0, 0x2001, seq, 0)
        pe.data = literal * 2
        with self.assertRaisesRegex(ValueError, "expected one equivalent constant"):
            proof.data(sym, 0, 0x2000, seq, 0)
        proof.public.rows[sym.name] = [(2, 16, 0x2010, "input.obj")]
        with self.assertRaisesRegex(ValueError, "constant address mismatch"):
            proof.data(sym, 0, 0x2000, seq, 0)
        pe.data = literal[:15] + b"\x01" + bytes(16)
        proof.public.rows[sym.name] = [(2, 0, 0x2000, "input.obj")]
        with self.assertRaisesRegex(ValueError, "constant bytes differ"):
            proof.data(sym, 0, 0x2000, seq, 0)

    def test_both_dispatch_table_locations(self):
        proof = Proof.__new__(Proof)
        code = Section(Path("caller.obj"), 1, ".text", 0, 64, b"")
        data = Section(Path("caller.obj"), 2, ".rdata", READ, 32, b"")
        caller = Symbol("caller", code, 0, 2, True)
        seq = [Instruction(0x1000 + 4*i, b"", "cmpl", "$0x7, %eax") for i in range(8)]
        proof.bases = {code: 0x1000}
        proof.image = Image.__new__(Image)
        proof.image.sections = {2: Section(Path("a.exe"), 2, ".rdata", READ, 32, b"", 0x3000)}
        for target in (0x1020, 0x3000):
            with self.subTest(target=target):
                raw = b"".join(struct.pack("<i", ins.pc - target) for ins in seq)
                code.data = bytes(32) + raw
                data.relocs = {j: (4, caller) for j in range(0, 32, 4)}
                data.data = b"".join(struct.pack("<i", j * 2 + 4) for j in range(0, 32, 4))
                ref = (data, 0) if target == 0x3000 else None
                proof.immutable = lambda *_: raw
                table = proof.jump_table(ref, caller, target, seq, seq[1])
                self.assertEqual(table["targets"], [i.pc for i in seq])
                raw = raw[:28] + struct.pack("<i", 0x1001 - target)
                with self.assertRaisesRegex(ValueError, "wrong relocated table entry 7"):
                    proof.jump_table(ref, caller, target, seq, seq[1])
                code.data = bytes(32) + raw
                data.data = data.data[:28] + struct.pack("<i", 33)
                with self.assertRaisesRegex(ValueError, "invalid table target"):
                    proof.jump_table(ref, caller, target, seq, seq[1])
