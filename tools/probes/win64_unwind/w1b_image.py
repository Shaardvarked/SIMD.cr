"""Match the W1b graphs to their own linked images without private map rows."""
from collections import defaultdict
from hashlib import sha256

import iced_x86 as ix

from w1a_binary import COMDAT, EXECUTE, WRITE, Image, PublicMap, i32, require, span, unpack
from w1b_graph import decode


class Linked:
    def __init__(self, image, map_path, sections, index):
        self.image = Image(image)
        self.public = PublicMap(map_path, self.image)
        self.index = index
        self.base = {}
        self.data = defaultdict(list)
        self.owners = {}
        for sec in sections:
            for s in sec.symbols:
                if s.storage == 2:
                    self.data[s.name].append(s)
        self.seen = {}

    def place(self, sec, base):
        require(self.base.setdefault(sec, base) == base,
                f"inconsistent linked section: {sec.path.name} {sec.name} {sec.index}")

    def address(self, sym):
        sec = sym.section
        if sec not in self.base:
            roots = [s for s in sec.symbols if s.storage == 2 and s.name in self.public.rows]
            require(roots, "unplaced private section " + sec.path.name + " " + sec.name)
            root = roots[0]
            self.place(sec, self.public.address(root) - root.offset)
        addr = self.base[sec] + sym.offset
        if sym.storage == 2:
            require(self.public.address(sym) == addr, "wrong public address " + sym.name)
        return addr

    def data_ref(self, operand, ref, off, addr):
        if ref.section is None:
            defs = self.data.get(ref.name, [])
            require(len(defs) == 1, "unresolved data " + ref.name)
            ref = defs[0]
        sec = ref.section
        loc = ref.offset + off
        size = ix.MemorySizeExt.size(operand.memory_size)
        if operand.mnemonic == ix.Mnemonic.LEA:
            if ref.name == ".rdata":
                tag, count, _ = unpack("III", sec.data, loc)
                if tag == 1:
                    size = count + 13
                    require(span(sec.data, loc, size)[-1] == 0, "unterminated constant")
                else:
                    size = 64
                    require(span(sec.data, loc, size) == bytes(32) + b"\xff"*32,
                            "wrong count tail mask")
            else:
                size = ref.limit()-loc
        require(size > 0 and 0 <= loc <= sec.size-size and not sec.flags & EXECUTE,
                f"bad data range for {ref.name}: {loc} + {size} of {sec.size}")
        writable = bool(sec.flags & WRITE)
        self.image.section(addr, size, writable=writable)
        if writable:
            require(self.address(ref) + off == addr, "wrong writable target " + ref.name)
        else:
            if sec.flags & COMDAT:
                require(sec.selection == 2 and loc == 0 and not sec.relocs,
                        "unsupported read-only COMDAT " + ref.name)
                size = sec.size
                if ref.name in self.public.rows:
                    require(self.public.public_row(ref.name)[0] == addr, "wrong folded address " + ref.name)
                else:
                    require(addr % size == 0, "misaligned folded literal")
            self.place(sec, addr-loc)
            if decode(ref.name).endswith("::COUNT_TAIL_MASK") and loc in sec.relocs:
                kind, string = sec.relocs[loc]
                require(kind == 1 and size == 8 and string.section is sec, "bad mask pointer")
                offset = string.offset + unpack("Q", sec.data, loc)[0]
                linked = unpack("Q", self.image.read(addr,8), 0)[0] - self.image.base
                require(linked == self.base[sec]+offset, "redirected mask pointer")
                lanes = 32 if "AVX2" in ref.name else 16
                data = span(sec.data, offset, 13+2*lanes)
                require(data[12:] == bytes(lanes)+b"\xff"*lanes+b"\0" and
                        data == self.image.read(linked, len(data)), "changed count mask")
                return size, False
            require(not any(loc <= x < loc+size for x in sec.relocs), "relocated literal")
            require(self.image.read(addr, size) == span(sec.data, loc, size),
                    f"changed constant {ref.name} at {addr:#x}")
        return size, writable

    def verify(self, g, frame):
        start = self.address(g.sym)
        base = start - g.start
        end = base + g.end
        # For a leaf the bytes between its last reachable instruction
        # and the next symbol are input alignment, outside its live range.
        if not g.frame:
            end = base + g.reached[-1].next_ip
        raw = self.image.read(start, end-start, code=True)
        normalized = bytearray(raw)
        origins = {t.origin:t for t in g.tables.values()}
        refs = []
        for pc, (field, ref) in g.relocations.items():
            op = g.ins[pc]
            pos = field - g.start
            # COFF REL32 is relative to the end of the field. The CPU
            # uses the next instruction, including any trailing immediate.
            addend = i32(g.raw, pos) + op.next_ip - (field + 4)
            target = base + op.next_ip + i32(raw, pos)
            normalized[pos:pos+4] = g.raw[pos:pos+4]
            name = decode(ref.name)
            if pc in g.calls or pc in g.tails:
                if name in self.index:
                    expected = self.address(self.index[name])
                else:
                    require(name in ("memcpy", "memset", "memmove", "GC_malloc", "GC_malloc_atomic"), "unknown external call " + name)
                    expected = self.public.public_row(ref.name)[0]
                require(target == expected and not start <= target < end,
                        "redirected or internal external transfer " + name)
                self.image.section(target, 1, code=True)
                kind = "tail" if pc in g.tails else "call"
            elif pc in origins:
                t = origins[pc]
                self.place(t.section, target-t.offset)
                kind = "dispatch"
            else:
                count, write = self.data_ref(op, ref, addend, target)
                kind = ("writable" if write else "constant") + str(count)
            refs.append((pc-g.start, kind, name, target))
        require(normalized == g.raw[:len(raw)], "changed non-relocation code bytes")
        for t in g.tables.values():
            address = self.base[t.section]+t.offset
            raw_table = self.image.read(address, len(t.targets)*4, code=t.section is g.section)
            require(all(address+i32(raw_table, j*4) == base+dest for j,dest in enumerate(t.targets)),
                    "changed linked table target")
        if g.frame:
            entry = self.image.frames.get(start)
            require(entry and entry[0] == end and entry[1] % 4 == 0, "linked runtime range mismatch")
            require(self.image.read(entry[1],len(frame.record)) == frame.record, "linked unwind mismatch")
            require(unpack("III", self.image.read(entry[2],12), 0) == (start,end,entry[1]), "bad linked pdata")
        else:
            require(not any(a < end and b > start for a,(b,_,_) in self.image.frames.items()),
                    "unexpected leaf unwind entry")
        require(start not in self.seen, "unexplained folded function " + g.name)
        self.seen[start] = g.name
        return dict(start=start, end=end, unwind=self.image.frames[start][1] if g.frame else None,
                    code_sha256=sha256(raw).hexdigest(), references=refs)
