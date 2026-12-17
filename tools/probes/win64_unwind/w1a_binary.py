"""Small AMD64 COFF and PE32+ readers for W1a. Public map symbols by default."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
import re
import struct


EXECUTE, READ, WRITE = 0x20000000, 0x40000000, 0x80000000
COMDAT, RELOC_OVERFLOW = 0x1000, 0x1000000


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def span(data, offset, size):
    require(0 <= offset <= offset + size <= len(data), f"truncated bytes at {offset:#x}+{size:#x}")
    return data[offset:offset + size]


def unpack(fmt, data, offset):
    layout = struct.Struct("<" + fmt)
    return layout.unpack(span(data, offset, layout.size))


def i32(data, offset):
    return unpack("i", data, offset)[0]


@dataclass(eq=False)
class Section:
    path: Path
    index: int
    name: str
    flags: int
    size: int
    data: bytes
    rva: int = 0
    selection: int = 0
    symbols: list = field(default_factory=list)
    relocs: dict = field(default_factory=dict)
    frames: dict = field(default_factory=dict)

    def describe(self):
        return dict(object=str(self.path), section=self.index, section_name=self.name)


@dataclass(eq=False)
class Symbol:
    name: str
    section: Section | None
    offset: int
    storage: int
    function: bool

    def describe(self):
        return dict(**self.section.describe(), symbol=self.name, offset=self.offset,
                    storage={2: "external", 3: "static"}[self.storage])

    def limit(self):
        return min((s.offset for s in self.section.symbols if s.offset > self.offset
                    and (s.function or not self.function)), default=self.section.size)


def read_coff(path):
    """Index by input section number, including same-named COMDAT sections."""
    path = Path(path).resolve()
    data = path.read_bytes()
    machine, count, _, table, num, optional = unpack("HHIIIH", data, 0)
    require(machine == 0x8664 and count and table and num and not optional, f"expected x64 COFF: {path}")
    strings = table + 18 * num
    names = span(data, strings, unpack("I", data, strings)[0])

    def name_at(offset):
        end = names.find(b"\0", offset)
        require(4 <= offset < end, f"invalid COFF name in {path}")
        return names[offset:end].decode("utf-8")

    sections, records = {}, []
    for index in range(1, count + 1):
        raw, size, pos, rel, nrel, flags = unpack("8s8xIII4xH2xI", data, 20 + 40 * (index - 1))
        name = raw.rstrip(b"\0").decode("ascii")
        if name.startswith("/"):
            name = name_at(int(name[1:]))
        require(not flags & RELOC_OVERFLOW, f"unsupported COFF relocation overflow: {path}")
        sections[index] = Section(path, index, name, flags, size, span(data, pos, size) if pos else b"")
        records.append((sections[index], span(data, rel, nrel * 10)))

    symbols = {}
    i = 0
    while i < num:
        pos = table + 18 * i
        raw, offset, index, typ, storage, aux = unpack("8sIhHBB", data, pos)
        name = (name_at(unpack("I", raw, 4)[0]) if raw[:4] == bytes(4)
                else raw.rstrip(b"\0").decode("utf-8"))
        require(index <= count and i + aux < num, f"invalid symbol {name}")
        section = sections.get(index)
        sym = symbols[i] = Symbol(name, section, offset, storage, typ == 0x20)
        if section is not None and storage in (2, 3):
            if aux and storage == 3 and name == section.name:
                section.selection = data[pos + 18 + 14]
            else:
                section.symbols.append(sym)
        i += aux + 1

    for section, raw in records:
        for offset, index, kind in struct.iter_unpack("<IIH", raw):
            require(index in symbols and offset not in section.relocs and offset < section.size,
                    f"invalid {section.name} relocation at {offset:#x}")
            section.relocs[offset] = (kind, symbols[index])
        if section.name == ".pdata":
            # Do not infer the unwind range from the next printed disassembly label.
            for i in range(0, section.size, 12):
                fields = []
                for off in (i, i + 4, i + 8):
                    kind, sym = section.relocs.get(off, (None, None))
                    require(kind == 3 and sym.section, "expected ADDR32NB in .pdata")
                    fields.append((sym.section, sym.offset + unpack("I", section.data, off)[0]))
                (code, start), (last, end), (info, offset) = fields
                require(code is last and code.flags & EXECUTE and start < end <= code.size
                        and start not in code.frames and info.name == ".xdata",
                        f"bad input runtime function at {path}:{start:#x}")
                code.frames[start] = (end, info, offset)
    return list(sections.values())


class Image:
    def __init__(self, path):
        self.path = path = Path(path).resolve()
        data = self.data = path.read_bytes()
        pe = unpack("I", data, 60)[0]
        magic, machine, count, optional = unpack("4sHH12xH", data, pe)
        header = pe + 24
        require(data[:2] == b"MZ" and magic == b"PE\0\0" and machine == 0x8664 and count
                and optional >= 144 and unpack("H", data, header)[0] == 0x20B
                and unpack("I", data, header + 108)[0] >= 4, "expected x64 PE32+")
        self.base = unpack("Q", data, header + 24)[0]
        self.size = unpack("I", data, header + 56)[0]
        self.imports = unpack("II", data, header + 120)
        self.sections = {}
        for i in range(count):
            raw, size, start, length, pos, flags = unpack("8sIIII12xI", data, header + optional + 40 * i)
            require(start + size <= self.size, "PE section outside image")
            self.sections[i + 1] = Section(path, i + 1, raw.rstrip(b"\0").decode("ascii"),
                                           flags, size, span(data, pos, length), start)
        address, size = unpack("II", data, header + 136)
        require(size and size % 12 == 0, "invalid PE exception directory")
        self.frames = {}
        last = 0
        for i, (start, end, unwind) in enumerate(struct.iter_unpack("<III", self.read(address, size))):
            require(last <= start < end, f"overlapping or unsorted runtime function at {start:#x}")
            self.frames[start] = (end, unwind, address + 12 * i)
            last = end

    def section(self, rva, size, *, code=False, writable=False):
        matches = [s for s in self.sections.values() if s.rva <= rva < rva + size <= s.rva + s.size]
        require(len(matches) == 1, f"PE bounds at {rva:#x}+{size:#x}")
        section, = matches
        flags = READ | (EXECUTE if code else 0) | (WRITE if writable else 0)
        require(section.flags & (EXECUTE | READ | WRITE | 0x02000000) == flags,
                f"wrong PE section permissions at {rva:#x}")
        return section

    def read(self, rva, size, *, code=False):
        s = self.section(rva, size, code=code)
        return span(s.data, rva - s.rva, size)

    def import_name(self, slot):
        """Resolve an AMD64 IAT slot using its on-disk lookup table."""
        def string(rva):
            s = self.section(rva, 1)
            start = rva - s.rva
            end = s.data.find(b"\0", start, min(s.size, start + 512))
            require(end > start, "invalid import name")
            return s.data[start:end].decode("ascii")

        start, length = self.imports
        require(start and length >= 20 and slot % 8 == 0, "invalid import directory or slot")
        data = self.read(start, length)
        matches = []
        for off in range(0, length, 20):
            lookup, stamp, chain, name, iat = unpack("IIIII", data, off)
            if not (lookup or stamp or chain or name or iat):
                break
            require(iat and lookup and name, "unsupported import descriptor")
            if slot < iat:
                continue
            for delta in range(0, min(slot - iat + 1, 65536 * 8), 8):
                entry, = unpack("Q", self.read(lookup + delta, 8), 0)
                if not entry:
                    break
                if iat + delta == slot:
                    require(entry < 2**32 and self.read(slot, 8) == struct.pack("<Q", entry),
                            "unsupported bound or ordinal startup import")
                    matches.append((string(name), string(entry + 2)))
        else:
            raise ValueError("unterminated import directory")
        require(len(matches) == 1, "unresolved or ambiguous startup import")
        return matches[0]


class PublicMap:
    def __init__(self, path, image, *, include_static=False):
        data = Path(path).read_bytes()
        text = data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig",
                           errors="replace")
        if not include_static:
            text = re.split(r"(?im)^\s*Static symbols\s*$", text)[0]
        base = re.findall(r"Preferred load address is\s+([\da-fA-F]+)", text)
        require(len(base) == 1 and int(base[0], 16) == image.base, "map base disagrees with image")
        self.image = image
        self.rows = {}
        for index, offset, name, address, owner in re.findall(
                r"(?im)^[ \t]*([a-f\d]{4}):([a-f\d]{8})[ \t]+(\S+)[ \t]+([a-f\d]{8,16})[ \t]+([^\r\n]+)", text):
            if int(index, 16):
                self.rows.setdefault(name, []).append((int(index, 16), int(offset, 16),
                                                       int(address, 16) - image.base, owner.strip()))

    def public_row(self, name):
        rows = self.rows.get(name, [])
        require(len(rows) == 1, f"missing or ambiguous public map symbol: {name}")
        (index, offset, rva, owner), = rows
        section = self.image.sections.get(index)
        require(section and offset < section.size and section.rva + offset == rva,
                f"map section offset disagrees with address: {name}")
        return rva, owner

    def address(self, sym, *, optional=False, aliases=()):
        if optional and sym.name not in self.rows:
            return None
        rva, owner = self.public_row(sym.name)
        # Microsoft LINK inserts optional 'f'/'i' markers before the object.
        owner = re.sub(r"^(?:[fi]\s+)+", "", owner)
        owners = {s.section.path.name.casefold() for s in (sym, *aliases)}
        require(PureWindowsPath(owner).name.casefold() in owners,
                f"wrong map owner for {sym.name}: {owner}")
        return rva
