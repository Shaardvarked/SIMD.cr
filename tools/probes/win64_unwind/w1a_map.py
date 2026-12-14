"""Offline W1a proof for the two optimized Crystal routes and their controls.

Only function starts in the public map are roots. Follow COFF-named edges
in the linked code, including the traced path. Compare the PE to its own
object set before comparing the two consumers. This is not a general x64
analyzer. Unsupported input and code shapes must hold the experiment.
"""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import re
import subprocess

from w1a_binary import (COMDAT, EXECUTE, READ, WRITE, Image, PublicMap, i32,
                        read_coff, require, span, unpack)

ROOTS = {"dot_f32_avx2": "probe_dot_f32", "bit_set_counts_avx2": "probe_jaccard_bits"}
TWINS = ("twin_a", "twin_b")
LEAVES = (*TWINS, "different", "unused")
SIMD = ".2A.SIMD.3A..3A."
DISTANCES = SIMD + "X86.3A..3A.Distances.3A..3A."


def unique(values, name):
    values = list(values)
    require(len(values) == 1, f"expected one {name}, got {len(values)}")
    return values[0]


def unwind_record(data):
    """Version 1 without handlers. Preserve operand slots in their original order."""
    version, prologue, count, frame = unpack("BBBB", data, 0)
    require(version == 1, f"unsupported unwind version or flags {version:#x}")
    record = span(data, 0, 4 + 4 * ((count + 1) // 2))
    ops = []
    i, previous = 0, prologue
    while i < count:
        pos = 4 + 2 * i
        offset, opcode = record[pos:pos + 2]
        op, info = opcode & 15, opcode >> 4
        extra = {0: 0, 1: 1 + info, 2: 0, 3: 0, 4: 1, 5: 2, 8: 1, 9: 2}.get(op)
        require(offset <= previous and extra is not None and extra <= 2 and i + extra < count,
                "invalid unwind operation or slot count")
        ops.append(dict(offset=offset, op=op, info=info, payload=record[pos+2:pos+2+2*extra].hex()))
        i += 1 + extra
        previous = offset
    return record, dict(version=1, flags=0, prologue=prologue, frame=frame, operations=ops)


@dataclass
class Instruction:
    pc: int
    raw: bytes
    op: str
    args: str

    @property
    def end(self):
        return self.pc + len(self.raw)


def decode(objdump, image, rva, size):
    # Start afresh at the exact RVA. Disassembly from the beginning of .text
    # can lose synchronization across embedded data or alignment bytes.
    start = image.base + rva
    text = subprocess.check_output([objdump, "-d", f"--start-address={start:#x}",
                                    f"--stop-address={start + size:#x}", image.path],
                                   encoding="utf-8", errors="replace", timeout=30)
    rows = {}
    for match in re.finditer(r"(?im)^\s*([a-f\d]+):[ \t]+((?:[a-f\d]{2}[ \t]+)+)(\S+)([^\n]*)", text):
        pc = int(match[1], 16) - image.base
        args = match[4].split("#")[0].split("<")[0].strip()
        rows[pc] = Instruction(pc, bytes.fromhex(match[2]), match[3], args)
    return rows


def table_shape(seq):
    if len(seq) != 4:
        return False
    lea, load, add, jump = seq
    if [i.op for i in seq] != ["leaq", "movslq", "addq", "jmpq"]:
        return False
    base = lea.args.split(", ")[-1]
    reg = jump.args.removeprefix("*")
    return (re.fullmatch(r"\(" + base + r",%\w+,4\), " + reg, load.args)
            and add.args == f"{base}, {reg}" and jump.args == "*" + reg)


def data_width(sym, offset, seq, i):
    ins = seq[i]
    if ins.op != "leaq":
        widths = {"movl": 4, "movq": 8, "movsd": 8, "movdqa": 16,
                  "movapd": 16, "cmpl": 4, "cmpq": 8, "testb": 1, "testl": 4}
        require(ins.op in widths, f"unknown data access {ins.op} at {ins.pc:#x}")
        return widths[ins.op]
    if sym.name.endswith(("::LUT_POPCNT_4BIT_32", "::MASK_0F_32")):
        # S1 uses the LEA result. M3 passes it in RCX to the identity
        # helper verified below and may copy the result out of RAX.
        require(i + 2 < len(seq), "truncated array access")
        base = ins.args.split(", ")[-1]
        if seq[i+1].op == "callq":
            require(base == "%rcx", "unexpected StaticArray pointer argument")
            base = "%rax"
            if seq[i+2].op == "movq" and seq[i+2].args.startswith("%rax, "):
                base = seq[i+2].args.split(", ")[-1]
        dest = "%ymm8" if "LUT_POPCNT" in sym.name else "%ymm9"
        require(any(op.op == "vmovdqu" and op.args == f"({base}), {dest}" for op in seq[i+1:i+9]),
                "expected a 32-byte load from the referenced array")
        return 32
    if sym.name == "table":
        require(i > 0 and i + 1 < len(seq) and seq[i-1].op == "andl"
                and seq[i-1].args.startswith("$0x3, ") and seq[i+1].op == "addl"
                and seq[i+1].args.startswith("(" + ins.args.split(", ")[-1] + ","),
                "unbounded control data table")
        index = seq[i+1].args.split(",")[1]
        require(index.startswith("%r") and seq[i-1].args.endswith(("%e" + index[2:], index + "d"))
                and ",4)" in seq[i+1].args, "unexpected control table index")
        return 16
    require(sym.name == ".rdata", f"unknown LEA target {sym.name}")
    # Crystal string literal, including object header and trailing NUL.
    tag, count, chars = unpack("III", sym.section.data, offset)
    require(tag == 1 and chars <= count and span(sym.section.data, offset + 12 + count, 1) == b"\0",
            f"unknown read-only literal at {offset:#x}")
    return count + 13


class Proof:
    def __init__(self, image, map_file, objects, mode, objdump):
        require(mode in ("S1", "M3", "retention"), f"unknown mode {mode}")
        self.mode = mode
        self.objdump = objdump
        self.image = Image(image)
        self.public = PublicMap(map_file, self.image)
        self.defs = defaultdict(list)
        self.sections = [s for obj in objects for s in read_coff(obj)]
        for section in self.sections:
            for sym in section.symbols:
                self.defs[sym.name].append(sym)
        self.bases = {}
        self.ranges = {}
        self.checked = {}

    def definition(self, name):
        return unique(self.defs.get(name, ()), f"COFF definition of {name}")

    def immutable(self, kind, rva, size):
        value = self.image.read(rva, size, code=kind == "code")
        self.ranges[rva, size] = dict(kind=kind, rva=rva, hex=value.hex())
        return value

    def place(self, section, base):
        # Every placement is scoped to this image and this exact input
        # section. Never propagate an anchor across modules or COMDATs.
        self.image.section(base, section.size, code=bool(section.flags & EXECUTE),
                           writable=bool(section.flags & WRITE))
        require(self.bases.setdefault(section, base) == base,
                f"conflicting placement of {section.path.name} section {section.index} ({section.name})")

    def bind(self, sym, address):
        if sym.storage == 2:
            mapped = self.public.address(sym, optional=sym.name in TWINS and self.mode != "retention")
            if mapped is None:
                peer = next(n for n in TWINS if n != sym.name)
                mapped = self.public.address(self.definition(peer), optional=True)
                require(mapped is not None, "missing folded leader")
            require(mapped == address, f"wrong linked edge or map address for {sym.name}")
        else:
            require(sym.storage == 3, f"invalid target storage: {sym.name}")
        self.place(sym.section, address - sym.offset)

    def data(self, sym, addend, target, seq, i):
        s = sym.section
        offset = sym.offset + addend
        width = data_width(sym, offset, seq, i)
        limit = s.size if sym.name == s.name else sym.limit()
        require(sym.offset <= offset and offset + width <= limit and not s.flags & EXECUTE,
                f"input data bounds for {sym.name}")
        writable = bool(s.flags & WRITE)
        self.image.section(target, width, writable=writable)
        base = target - offset
        size = width
        if writable:
            # Check writable locations against an independent public in
            # the very same .bss/.data. Do not assert pre-startup values.
            anchor = next((a for a in s.symbols if a.storage == 2 and a.name in self.public.rows), None)
            require(anchor and self.public.address(anchor) == base + anchor.offset,
                    f"writable target does not match input section: {sym.name}")
        elif s.flags & COMDAT:
            # Check the *whole* encoded constant, even for a narrow movq
            # from a 16-byte XMM literal. A partial byte match cannot fold.
            match = re.fullmatch(r"__(?:real@([a-fA-F0-9]{16})|xmm@([a-fA-F0-9]{32}))", sym.name)
            require(match and offset == sym.offset == 0 and s.selection == 2
                    and bytes.fromhex(match[1] or match[2])[::-1] == s.data
                    and all(other.section.data == s.data and other.offset == 0
                            and other.section.flags == s.flags and not other.section.relocs
                            for other in self.defs[sym.name]), f"non-equivalent data alias for {sym.name}")
            size = s.size
            address = self.public.address(sym, optional=True, aliases=self.defs[sym.name])
            if address is None:
                address = unique((sec.rva + m.start() for sec in self.image.sections.values()
                                  if sec.flags & READ and not sec.flags & (EXECUTE | WRITE)
                                  for m in re.finditer(re.escape(s.data), sec.data[:sec.size])
                                  if (sec.rva + m.start()) % size == 0), f"equivalent constant {sym.name}")
            require(address == target and target % size == 0, f"constant address mismatch for {sym.name}")
        elif sym.storage == 2:
            self.bind(sym, target - addend)
        self.place(s, base)
        row = dict(**sym.describe(), target=target, addend=addend, width=width, writable=writable)
        if not writable:
            require(s.flags & READ and s.flags & 0x40 and not any(
                offset <= off < offset + size for off in s.relocs), "unresolved data payload")
            value = self.immutable("data", target, size)
            require(span(s.data, offset, size) == value, f"constant bytes differ for {sym.name}")
            row["hex"] = value.hex()
            row["mapped"] = sym.name in self.public.rows
        return row

    def jump_table(self, sym, start, table, code, origin):
        # The two W1a dispatches use the eight backend values 0..7.
        require(any(i.op in ("cmpl", "cmpq") and i.args.startswith("$0x7, ")
                    for i in code if i.pc < origin.pc), "missing eight-entry dispatch bound")
        size = 8 * 4
        if sym:
            section, off = sym
            require(section.name == ".rdata" and 0 <= off <= section.size - size
                    and not section.flags & (EXECUTE | WRITE), "bad dispatch data section")
            self.place(section, table - off)
            raw = self.immutable("data", table, size)
        else:
            section, off = start.section, table - self.bases[start.section]
            raw = self.immutable("code", table, size)
        targets = []
        for j in range(0, size, 4):
            value = i32(section.data, off + j)
            if sym:
                kind, ref = section.relocs.get(off + j, (None, None))
                require(kind == 4 and ref.section is start.section, "missing table REL32 to caller code")
                expected = self.bases[start.section] + ref.offset + value - (j + 4)
            else:
                require(off + j not in section.relocs, "unexpected in-code table relocation")
                expected = table + value
            actual = table + i32(raw, j)
            require(actual == expected, f"wrong relocated table entry {j // 4}")
            require(any(i.pc == actual and i.op != "int3" and not i.op.startswith("nop") for i in code),
                    f"invalid table target at {actual:#x}")
            targets.append(actual)
        return dict(**section.describe(), offset=off, width=size, target=table, targets=targets,
                    instruction=origin.pc, jump=code[code.index(origin) + 3].pc)

    def frame(self, sym, rva):
        expected = sym.section.frames.get(sym.offset)
        linked = self.image.frames.get(rva)
        if not expected:
            require(sym.name in LEAVES and not any(begin <= rva < last
                    for begin, (last, _, _) in self.image.frames.items()), f"missing input frame for {sym.name}")
            return dict(end=rva + sym.limit() - sym.offset, unwind_rva=None)
        last, info, off = expected
        require(linked and linked[0] - rva == last - sym.offset, f"runtime range mismatch for {sym.name}")
        end, xdata, pdata = linked
        raw, fields = unwind_record(info.data[off:])
        require(xdata % 4 == 0 and raw == self.immutable("unwind", xdata, len(raw)),
                f"unwind record mismatch for {sym.name}")
        self.place(info, xdata - off)
        self.immutable("pdata", pdata, 12)
        return dict(end=end, unwind_rva=xdata, unwind_hex=raw.hex(), unwind=fields,
                    pdata_rva=pdata, unwind_input=dict(**info.describe(), offset=off))

    def instructions(self, rva, raw):
        decoded = decode(self.objdump, self.image, rva, len(raw))
        pc, end = rva, rva + len(raw)
        seq = []
        while pc < end:
            ins = decoded.get(pc)
            require(ins and ins.op != "<unknown>" and ins.raw == span(raw, pc - rva, len(ins.raw)),
                    f"cannot decode PE instruction at {pc:#x}")
            seq.append(ins)
            pc = ins.end
            if ins.op == "jmpq":
                require(table_shape(seq[-4:]), f"unknown indirect jump at {ins.pc:#x}")
                lea = seq[-4]
                target = lea.end + i32(lea.raw, len(lea.raw) - 4)
                if rva <= target < end:
                    require(pc <= target and target + 32 == end, f"unknown embedded table at {target:#x}")
                    end = target
        require(pc == end, f"incomplete disassembly at {pc:#x}")
        return seq

    def body(self, sym, rva):
        self.bind(sym, rva)
        if sym in self.checked:
            return self.checked[sym]
        row = dict(**sym.describe(), rva=rva, **self.frame(sym, rva))
        raw = self.immutable("code", rva, row["end"] - rva)
        seq = self.instructions(rva, raw)
        section = sym.section
        original = span(section.data, sym.offset, len(raw))
        linked = bytearray(raw)
        relocs = {off - sym.offset: rel for off, rel in section.relocs.items()
                  if sym.offset <= off < sym.offset + len(raw)}
        if sym.storage == 3 and not any(s.storage == 2 for s in section.symbols):
            # A private COMDAT behind a bridge may have no mapped anchor
            # at all. Refuse a second body indistinguishable at this stage.
            for start, (end, _, _) in self.image.frames.items():
                if start != rva and end - start == len(raw):
                    candidate = bytearray(self.image.read(start, len(raw), code=True))
                    for field in relocs:
                        candidate[field:field+4] = original[field:field+4]
                    require(candidate != original, f"ambiguous private body for {sym.name}")
        edges, refs, tables = [], [], []
        for i, ins in enumerate(seq):
            direct = ins.raw[0] in (0xE8, 0xE9)
            rip = "(%rip)" in ins.args
            if not (direct or rip):
                continue
            field = ins.end - rva - 4
            if rip and ins.args.startswith("$"):
                # For LLVM's cmpq/testb ...(%rip), the imm8 follows disp32.
                require(ins.op in ("testb", "cmpq") and len(ins.raw) >= 6 and ins.raw[-6] & 0xc7 == 5,
                        f"unknown RIP-relative immediate at {ins.pc:#x}")
                field -= 1
            target = ins.end + i32(raw, field)
            table = rip and table_shape(seq[i:i+4])
            if field not in relocs:
                if table:
                    require(rva <= target and target + 32 == row["end"], "missing LEA table relocation")
                    tables.append(self.jump_table(None, sym, target, seq, ins))
                else:
                    require(direct and ins.raw[0] == 0xe9 and rva <= target < row["end"],
                            f"missing COFF relocation at {ins.pc:#x}")
                continue
            kind, ref = relocs.pop(field)
            require(4 <= kind <= 9, f"unsupported relocation {kind} at {ins.pc:#x}")
            dest = ref if ref.section else self.definition(ref.name)
            addend = i32(original, field) + ins.end - (rva + field + kind)
            if direct:
                require(addend == 0 and dest.function and len(ins.raw) == 5,
                        f"not a direct function edge at {ins.pc:#x}")
                self.bind(dest, target)
                self.image.section(target, 1, code=True)
                # Outgoing helpers outside the pilot routes terminate at the
                # checked map/section boundary. Their own callees are out of scope.
                self.match_target(dest, target)
                proof = dict(**dest.describe(), target=target, addend=addend, op=ins.op,
                             source=sym.name, source_object=str(section.path))
                edges.append(proof)
            elif table:
                proof = self.jump_table((dest.section, dest.offset + addend), sym, target, seq, ins)
                proof.update(symbol=dest.name, addend=addend)
                tables.append(proof)
            else:
                if (dest.name.endswith(("::LUT_POPCNT_4BIT_32", "::MASK_0F_32"))
                        and i + 1 < len(seq) and seq[i+1].op == "callq"):
                    helper = relocs.get(seq[i+1].pc - rva + 1)
                    require(helper and "StaticArray.28.UInt8.2C..20.32." in helper[1].name
                            and "to_unsafe" in helper[1].name, "wrong StaticArray helper")
                proof = self.data(dest, addend, target, seq, i)
                refs.append(proof)
            proof.update(instruction=ins.pc, field=field, relocation=kind,
                         input_addend=i32(original, field))
            linked[field:field+4] = original[field:field+4]
        require(not relocs, f"unchecked relocation in {sym.name} at {next(iter(relocs), 0):#x}")
        require(original == linked, f"instruction bytes differ for {sym.name}")
        self.check_paths(seq, edges, tables)
        prologue = row.get("unwind", {}).get("prologue", 0)
        interior = next((i.pc for i in seq[1:] if i.pc >= rva + prologue), None)
        require(interior, "no interior instruction after the prologue")
        row.update(code_hex=raw.hex(), interior=interior, calls=edges, data=refs, tables=tables,
                   instructions=[dict(offset=i.pc-rva, op=i.op, args=i.args) for i in seq])
        self.checked[sym] = row
        return row

    def match_target(self, sym, target):
        s = sym.section
        expected = s.frames.get(sym.offset)
        if expected:
            end = expected[0]
            require(self.image.frames.get(target, (None,))[0] == target + end - sym.offset,
                    f"wrong target range for {sym.name}")
        else:
            end = sym.limit()
        obj = span(s.data, sym.offset, end - sym.offset)
        pe = bytearray(self.immutable("code", target, len(obj)))
        if "StaticArray.28.UInt8.2C..20.32." in sym.name and "to_unsafe" in sym.name:
            require(pe.startswith(bytes.fromhex("4889c8c3")), "expected identity StaticArray helper")
        for off, (kind, _) in s.relocs.items():
            if sym.offset <= off < end:
                require(4 <= kind <= 9 and off + 4 <= end, f"unsupported helper relocation for {sym.name}")
                n = off - sym.offset
                pe[n:n+4] = obj[n:n+4]
        require(obj == pe, f"wrong target bytes for {sym.name}")

    def check_paths(self, seq, edges, tables):
        # Reachability of the required sites, without assuming any CPU tier.
        branches = {t["jump"]: t["targets"] for t in tables}
        external = {e["instruction"] for e in edges}
        by_pc = {i.pc: i for i in seq}
        pending, visited = [seq[0].pc], set()
        while pending:
            pc = pending.pop()
            if pc in visited:
                continue
            visited.add(pc)
            ins = by_pc.get(pc)
            require(ins is not None, f"invalid branch destination {pc:#x}")
            if pc in branches:
                pending.extend(branches[pc])
            elif ins.op.startswith("j") and pc not in external:
                require(ins.args.startswith("0x"), f"unresolved jump at {pc:#x}")
                pending.append(int(ins.args, 16) - self.image.base)
            if ins.op not in ("retq", "jmp", "jmpq", "int3", "ud2") and ins.end in by_pc:
                pending.append(ins.end)
        require(external <= visited, f"unreachable direct calls at {sorted(external - visited)}")

    def incoming(self, caller, callee):
        """Check the exact entry-side call without analyzing runtime startup."""
        source = self.definition(caller)
        s = source.section
        require(source.storage == 2 or s in self.bases, f"unmapped private caller {caller}")
        start = self.public.address(source) if source.storage == 2 else self.bases[s] + source.offset
        self.bind(source, start)
        limit = s.frames[source.offset][0] if source.offset in s.frames else source.limit()
        if source.offset in s.frames:
            require(self.image.frames.get(start, (None,))[0] == start + limit - source.offset,
                    f"entry caller range mismatch for {caller}")
        decoded = decode(self.objdump, self.image, start, limit - source.offset)
        slots = [(off, kind) for off, (kind, ref) in s.relocs.items()
                 if source.offset <= off < limit and ref.name == callee]
        require(slots, f"missing input edge from {caller} to {callee}")
        edges = []
        for off, kind in slots:
            pc = start + off - 1 - source.offset
            raw = self.immutable("code", pc, 5)
            require(kind == 4 and s.data[off-1:off+4] == b"\xe8" + bytes(4) and raw[0] == 0xe8
                    and pc in decoded and decoded[pc].op == "callq",
                    f"missing direct call from {caller} to {callee}")
            target = pc + 5 + i32(raw, 1)
            self.bind(self.definition(callee), target)
            edges.append(dict(**source.describe(), instruction=pc, target=target, callee=callee,
                              relocation=kind, field=off - source.offset))
        return edges

    def route(self, pilot, name):
        root = self.definition(name)
        require(root.storage == 2 and root.function, f"missing public function {name}")
        method = SIMD + name.removeprefix("probe_") + ".3A.backend."
        traced = SIMD + pilot.removesuffix("_avx2") + "_traced."
        target = unique((self.definition(n) for n in self.defs
                         if n.startswith(DISTANCES + pilot + ".3C.")), pilot)
        if self.mode == "S1":
            require(target.storage == 3, f"ordinary S1 pilot is not static: {pilot}")
        pending = [(root, self.public.address(root), [])]
        routes = []
        while pending:
            sym, address, path = pending.pop()
            body = self.body(sym, address)
            if sym is target:
                routes.append(path)
                continue
            for edge in body["calls"]:
                dest = edge["symbol"]
                if dest == target.name or dest.startswith((traced, method)):
                    require(len(path) < 3, f"unexpected route cycle to {pilot}")
                    pending.append((self.definition(dest), edge["target"], path + [edge]))
        require({any(e["symbol"].startswith(traced) for e in path) for path in routes} == {True, False},
                f"missing traced or ordinary route to {pilot}")
        sites = {(e["source_object"], e["instruction"]) for path in routes for e in path[-1:]}
        # All alternate direct callers must be accounted for, including
        # one present in COFF but lost from the selected route walk.
        all_sites = set()
        for s in self.sections:
            if s.flags & EXECUTE:
                for off, (_, ref) in s.relocs.items():
                    if ref.name == target.name:
                        require(s in self.bases, f"unmapped alternate caller to {pilot}")
                        all_sites.add((str(s.path), self.bases[s] + off - 1))
        require(sites == all_sites, f"unaccounted caller to {pilot}")
        if self.mode == "M3":
            require(root.section.path != target.section.path and all(
                path[-1]["source_object"] != str(target.section.path) for path in routes),
                f"missing cross-object edge to {pilot}")
        row = self.checked[target]
        require(row["unwind"]["operations"], f"unframed pilot {pilot}")
        return dict(**row, root=name, edges=[path[-1] for path in routes], routes=routes,
                    root_calls=self.incoming("__crystal_main", name))

    def controls(self, entry):
        root = self.definition(entry)
        require(root.storage == 2, "missing public controls entry")
        row = self.body(root, self.public.address(root))
        result = {entry: row}
        for name in ("bridge", *TWINS, "different", "hidden"):
            parent = result["bridge"] if name == "hidden" else row
            edge = unique((e for e in parent["calls"] if e["symbol"] == name), f"live {name} edge")
            require(edge["op"] == "callq", f"expected a direct call to {name}")
            symbol = self.definition(name)
            require(symbol.storage == (3 if name == "hidden" else 2), f"wrong linkage of {name}")
            result[name] = dict(**self.body(symbol, edge["target"]), edges=[edge])
        leaves = [self.definition(name) for name in LEAVES]
        require(len({s.section for s in leaves}) == len(LEAVES) and all(
            s.function and s.storage == 2 and s.section.flags & COMDAT and s.section.selection == 1
            and not s.section.relocs and s.offset == 0 and s.section.path != root.section.path
            for s in leaves), "expected separate eligible control COMDATs")
        a, b, distinct, unused = leaves
        require(a.section.data == b.section.data and len({s.section.data for s in leaves}) == 3,
                "wrong COMDAT control contents")
        require(not any(ref.name == "unused" for sec in self.sections if sec.flags & (READ | EXECUTE)
                        for _, ref in sec.relocs.values()), "unused control has a live input reference")
        aa, bb, dd = [result[n]["rva"] for n in (*TWINS, "different")]
        require(dd not in (aa, bb), "merged distinct control")
        if self.mode == "retention":
            address = self.public.address(unused)
            require(len({aa, bb, dd, address}) == 4, "retention control unexpectedly merged")
            result["unused"] = self.body(unused, address)
        else:
            require(aa == bb and any(n in self.public.rows for n in TWINS), "missing folded leader")
            require("unused" not in self.public.rows, "unused control present in folding map")
            # Look for residual aligned copies, excluding any interior bytes
            # of unrelated framed functions.
            alignment = 1 << max(0, ((unused.section.flags >> 20) & 15) - 1)
            for section in self.image.sections.values():
                if section.flags & EXECUTE:
                    for m in re.finditer(re.escape(unused.section.data), section.data[:section.size]):
                        pc = section.rva + m.start()
                        require(pc % alignment or any(b < pc < end for b, (end, _, _) in self.image.frames.items()),
                                f"possible residual unused control at {pc:#x}")
            result["unused"] = dict(**unused.describe(), rva=None, removed=True)
        for sym in leaves:
            result[sym.name].update(comdat=sym.section.selection, mapped=sym.name in self.public.rows)
        return result


def prove_controls(image, map_file, objects, *, mode, objdump="llvm-objdump", entry="w1a_entry"):
    """Evaluate control edges independently of the build receipt or Crystal."""
    return Proof(image, map_file, objects, mode, objdump).controls(entry)


def prove(image, map_file, objects, *, mode, instrumented=True, objdump="llvm-objdump"):
    proof = Proof(image, map_file, objects, mode, objdump)
    pilots = {name: proof.route(name, root) for name, root in ROOTS.items()}
    wrappers = [row for sym, row in proof.checked.items() if not sym.name.startswith(DISTANCES)]
    controls = {}
    if instrumented:
        controls = proof.controls("w1a_entry")
        controls["w1a_entry"]["root_calls"] = proof.incoming("w1a_start", "w1a_entry")
        require(controls["hidden"]["data"], "missing private control data")
    else:
        require(not any(n in proof.defs for n in ("w1a_start", "w1a_entry", *LEAVES)),
                "instrumentation found in comparison")
    return dict(mode=mode, instrumented=instrumented, image_sha256=hashlib.sha256(proof.image.data).hexdigest(),
                pilots=pilots, wrappers=wrappers, controls=controls, ranges=list(proof.ranges.values()),
                contributions=[dict(**s.describe(), rva=base, size=s.size) for s, base in proof.bases.items()])


def normalized(row):
    # Compare encoded instructions, not disassembler spellings. Internal
    # branches retain their relative displacements. Only the resolved REL32
    # fields are replaced by the semantics already verified in each image.
    raw = bytearray.fromhex(row["code_hex"])
    identities = []
    require(not row["tables"], "unexpected dispatch table inside pilot")
    for ref in row["calls"] + row["data"]:
        off = ref["field"]
        ins = next(i for i in row["instructions"] if i["offset"] == ref["instruction"] - row["rva"])
        require(row["rva"] + off + ref["relocation"] + i32(raw, off) - ref["input_addend"]
                == ref["target"] - ref["addend"], "relocation disagrees with verified operand")
        raw[off:off+4] = bytes(4)
        identities.append((off, ins["op"], ref["symbol"], ref["addend"],
                           ref.get("width"), ref.get("writable"), ref.get("hex")))
    return raw, identities


def compare(left, right):
    require(left["mode"] == right["mode"] and left["instrumented"] != right["instrumented"],
            "expected matched probe and comparison consumers")
    require(set(left["pilots"]) == set(right["pilots"]) == set(ROOTS), "incomplete matched pilot set")
    for pilot in ROOTS:
        a, b = left["pilots"][pilot], right["pilots"][pilot]
        require(a["symbol"] == b["symbol"] and normalized(a) == normalized(b),
                f"changed instructions or references in {pilot}")
        require(a["unwind_hex"] == b["unwind_hex"] and a["unwind"] == b["unwind"],
                f"changed unwind record in {pilot}")
    return dict(mode=left["mode"], matched=list(ROOTS))
