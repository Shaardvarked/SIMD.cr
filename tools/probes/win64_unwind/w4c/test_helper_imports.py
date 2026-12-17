"""Two import forms with real PE name and relocation records."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_launcher import fixture
import helper_imports
from w1a_binary import READ, Section, Symbol


def linked(fn="BCryptHashData", dll="bcrypt.dll", *, jump=True):
    text, image, public, _ = fixture()
    image.imports = 0x2040, 40
    data = image.sections[2]
    data.size = 512
    data.data.extend(bytes(data.size - len(data.data)))
    struct.pack_into("<IIIII", data.data, 0x40, 0x2090, 0, 0, 0x20d0, 0x20a0)
    for off in (0x90, 0xa0):
        struct.pack_into("<Q", data.data, off, 0x2110)
    data.data[0xd0:0xd0+len(dll)] = dll.encode()
    data.data[0x112:0x112+len(fn)] = fn.encode()
    public.rows["__imp_"+fn] = [(2, 0xa0, 0x20a0, "lib:"+dll)]
    if jump:
        code = image.sections[1].data
        code.extend(bytes(512-len(code)))
        struct.pack_into("<2si", code, 0x130, b"\xff\x25", 0x20a0-0x1136)
        public.rows[fn] = [(1, 0x130, 0x1130, "f lib:"+dll)]
    name = fn if jump else "__imp_"+fn
    prefix = b"\xe8" if jump else b"\xff\x15"
    field = len(prefix)
    text.data = bytearray(prefix + bytes(4) + b"\xc3")
    text.size = len(text.data)
    text.frames = {}
    text.relocs = {field:(4,Symbol(name,None,0,2,True))}
    caller = image.sections[1].data
    caller[:text.size] = text.data
    struct.pack_into("<i", caller, field, public.public_row(name)[0] - (0x1000 + field + 4))
    return public, {text:0x1000}


class Imports(unittest.TestCase):
    def test_slot_and_jump(self):
        for jump in (True, False):
            for off in (0xd0, 0x112):
                public, sections = linked(jump=jump)
                helper_imports.verify(public, sections, startup=False)
                public.image.sections[2].data[off] ^= 1
                with self.assertRaisesRegex(ValueError, "wrong imported function or DLL"):
                    helper_imports.verify(public, sections, startup=False)

    def test_owner_is_independent_of_map(self):
        for dll in ("other.dll", "W1A_OFFLINE_ONLY.dll"):
            with self.assertRaisesRegex(ValueError, "unapproved helper import"):
                helper_imports.verify(*linked(dll=dll), startup=False)
        for startup in (False, True):
            case = linked("RtlVirtualUnwind", "NTDLL.dll" if startup else "KERNEL32.dll", jump=False)
            helper_imports.verify(*case, startup=startup)
            with self.assertRaisesRegex(ValueError, "unapproved helper import"):
                helper_imports.verify(*case, startup=not startup)

    def test_entry_and_map(self):
        for offset, reason in ((0x130, "unexpected import jump"), (0x132, "wrong import slot")):
            public, sections = linked()
            public.image.sections[1].data[offset] ^= 1
            with self.assertRaisesRegex(ValueError, reason):
                helper_imports.verify(public, sections, startup=False)
        public, sections = linked()
        text, = sections
        text.data[1] = 1
        with self.assertRaisesRegex(ValueError, "unexpected helper addend"):
            helper_imports.verify(public, sections, startup=False)
        text.data[1] = 0
        public.rows["__imp_BCryptHashData"] *= 2
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            helper_imports.verify(public, sections, startup=False)

    def test_actual_instruction_end_for_slot_and_stub(self):
        for jump in (False, True):
            public, sections = linked(jump=jump)
            helper_imports.verify(public, sections, startup=False)
            text, = sections
            field, = text.relocs
            _, dest = text.relocs[field]
            target = public.public_row(dest.name)[0]
            # The nominal COFF equation still holds, but the CPU uses the
            # end of the instruction and there is no trailing immediate.
            text.relocs[field] = (5, dest)
            struct.pack_into("<i", public.image.sections[1].data, field, target - (0x1000+field+5))
            with self.subTest(jump=jump), self.assertRaisesRegex(ValueError, "helper REL32"):
                helper_imports.verify(public, sections, startup=False)

    def test_operand_identity_and_coverage(self):
        for field in (0, 1, 3, 6):
            public, sections = linked(jump=False)
            text, = sections
            text.relocs = {field:text.relocs[2]}
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "helper relocation"):
                helper_imports.verify(public, sections, startup=False)
        public, sections = linked(jump=False)
        text, = sections
        text.relocs.clear()
        with self.assertRaisesRegex(ValueError, "helper relocation"):
            helper_imports.verify(public, sections, startup=False)

    def test_trailing_data_immediate(self):
        # A byte compare takes its RIP base after the final imm8. The
        # compiler can account for that byte in the addend or the kind.
        for kind, addend in ((4, -1), (5, 0), (6, 0), (4, 0)):
            text, image, public, _ = fixture()
            data = Section(text.path, 2, ".rdata", READ, 1, b"\x7f")
            text.relocs = {2:(kind, Symbol("flag", data, 0, 3, False))}
            text.data = b"\x80\x3d" + struct.pack("<i", addend) + b"\x01\xc3"
            text.size, text.frames = len(text.data), {}
            code = image.sections[1].data
            code[:text.size] = text.data
            struct.pack_into("<i", code, 2, 0x2008+addend-(0x1002+kind))
            if (kind, addend) in ((4,-1), (5,0)):
                helper_imports.verify(public, {text:0x1000}, startup=False)
            else:
                with self.assertRaisesRegex(ValueError, "helper REL32|helper data operand"):
                    helper_imports.verify(public, {text:0x1000}, startup=False)

    def test_loader_fixups(self):
        for page, offset in ((0x1000, 0x135), (0x2000, 0x9a)):
            public, sections = linked()
            image = public.image
            block = struct.pack("<IIHH", page, 12, 0xa000 | offset, 0)
            image.sections[4] = Section(None, 4, ".reloc", READ, 12, block, 0x3100)
            struct.pack_into("<II", image.data, 176, 0x3100, 12)
            with self.assertRaisesRegex(ValueError, "base relocation into import"):
                helper_imports.verify(public, sections, startup=False)
