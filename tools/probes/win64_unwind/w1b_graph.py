"""W1b COFF graph. Coordinates are offsets in a specific input section."""
from collections import defaultdict, deque
from dataclasses import dataclass
import re

import iced_x86 as ix
from iced_x86 import FlowControl as F, Mnemonic as M, OpKind as K, Register as R
from w1a_binary import EXECUTE, READ, WRITE, i32, read_coff, require, span

INFO = ix.InstructionInfoFactory()
BRANCH = (F.UNCONDITIONAL_BRANCH, F.CONDITIONAL_BRANCH)
CALL = (F.CALL, F.INDIRECT_CALL)
ROOT_PREFIX = ("check_", "probe_")
VOLATILE = frozenset([R.RAX, R.RCX, R.RDX, R.R8, R.R9, R.R10, R.R11])


def decode(name):
    return re.sub(r"\.([0-9A-F]{2})\.", lambda m: chr(int(m[1], 16)), name)


def full(reg):
    return ix.RegisterExt.full_register(reg)


def signed(value):
    return value - (1 << 64) if value >= (1 << 63) else value


def writes(ins):
    if ins.mnemonic == M.VZEROUPPER:
        return set()
    return {full(r.register) for r in INFO.info(ins).used_registers()
            if ix.OpAccess.WRITE <= r.access <= ix.OpAccess.READ_COND_WRITE}


def wide(ins):
    return ins.mnemonic in (M.VZEROUPPER, M.VZEROALL) or any(
        R.YMM0 <= reg <= R.ZMM31 for reg in (ins.op0_register, ins.op1_register, ins.op2_register))


def padding(i):
    return i.mnemonic in (M.NOP, M.INT3) or (i.mnemonic == M.XCHG and i.op0_register == i.op1_register == R.AX)


@dataclass
class Table:
    section: object
    offset: int
    origin: int
    index: int
    targets: tuple
    jump: int


class Graph:
    def __init__(self, sym, limit=None):
        self.sym, self.section, self.start = sym, sym.section, sym.offset
        self.name = decode(sym.name)
        self.frame = self.section.frames.get(self.start)
        self.end = self.frame[0] if self.frame else (limit if limit is not None else sym.limit())
        require(self.start < self.end <= self.section.size, "bad function extent")
        self.raw = span(self.section.data, self.start, self.end - self.start)
        self.ins, self.tables, self.calls, self.tails = {}, {}, {}, {}
        self.edges, self.relocations = {}, {}
        self.traps, self.exits, self.noreturn = set(), set(), set()
        self.disassemble()
        self.walk()
        if self.tables:
            self.bounds()

    def disassemble(self):
        end = self.end
        sequence = []
        decoder = ix.Decoder(64, self.raw, ip=self.start)
        for op in decoder:
            if op.ip >= end:
                break
            require(not op.is_invalid and op.next_ip <= end, f"invalid instruction at {op.ip:#x}")
            self.ins[op.ip] = op
            sequence.append(op)
            offsets = decoder.get_constant_offsets(op)
            for field in range(op.ip, op.next_ip):
                if field not in self.section.relocs:
                    continue
                kind, sym = self.section.relocs[field]
                require(kind == 4 and field + 4 <= op.next_ip and (
                    (op.is_ip_rel_memory_operand and offsets.displacement_size == 4 and
                     field == op.ip + offsets.displacement_offset) or
                    (op.flow_control in (*BRANCH, F.CALL) and offsets.immediate_size == 4 and
                     field == op.ip + offsets.immediate_offset)), f"unclassified relocation at {op.ip:#x}: {op}")
                require(op.ip not in self.relocations, "multiple relocated operands")
                self.relocations[op.ip] = (field, sym)
            if op.flow_control == F.INDIRECT_BRANCH:
                require(len(sequence) >= 4, "truncated table sequence")
                lea, load, add, jump = sequence[-4:]
                require(lea.mnemonic == M.LEA and lea.is_ip_rel_memory_operand
                        and load.mnemonic == M.MOVSXD and load.memory_base == lea.op0_register
                        and load.memory_index_scale == 4 and load.memory_index != R.NONE
                        and ix.RegisterExt.size(load.memory_index) == ix.RegisterExt.size(lea.op0_register) == 8
                        and not load.memory_displacement and ix.MemorySizeExt.size(load.memory_size) == 4
                        and add.mnemonic == M.ADD and add.op1_register == lea.op0_register
                        and jump.op0_register == add.op0_register == load.op0_register != R.NONE
                        and load.op0_register != lea.op0_register != load.memory_index
                        and ix.RegisterExt.size(load.op0_register) == 8, f"unknown indirect jump at {op.ip:#x}")
                if lea.ip not in self.relocations:
                    start = lea.ip_rel_memory_address
                    require(op.next_ip <= start < end, "embedded table out of range")
                    end = start
                self.tables[op.ip] = (lea, load)
        self.code_end = end
        require(sequence and sequence[-1].next_ip == end, "incomplete disassembly")
        for op in sequence:
            pc = op.ip
            flow = op.flow_control
            edge = []
            if flow == F.CALL or (flow in BRANCH and pc in self.relocations):
                require(pc in self.relocations and flow != F.CONDITIONAL_BRANCH,
                        f"missing call relocation at {pc:#x}")
                field, sym = self.relocations[pc]
                name = decode(sym.name)
                require(i32(self.section.data, field) == 0 and name != self.name,
                        f"wrong call addend or self transfer at {pc:#x}")
                if flow == F.CALL:
                    self.calls[pc] = name
                    if name.endswith(":NoReturn") or name == "__crystal_raise_overflow":
                        self.noreturn.add(pc)
                else:
                    self.tails[pc] = name
                    self.exits.add(pc)
            elif flow == F.INDIRECT_CALL:
                require(self.name.startswith("*SIMD::") and ("_traced<" in self.name or
                        self.name.startswith(("*SIMD::trace_", "*SIMD::CPU::trace_dispatch<")))
                        and op.op0_kind == K.REGISTER and any("dispatch_sink" in decode(ref.name)
                        for _, ref in self.relocations.values()),
                        f"unknown indirect call at {pc:#x}")
                self.calls[pc] = "<runtime trace callback>"
            elif flow in BRANCH:
                edge.append(op.near_branch_target)
            elif flow == F.RETURN:
                require(op.mnemonic == M.RET and op.len == 1, "unsupported return")
                self.exits.add(pc)
            elif flow == F.INDIRECT_BRANCH:
                pass  # Resolved after proving the selector bound.
            elif op.mnemonic in (M.INT3, M.UD2):
                self.traps.add(pc)
            else:
                require(flow == F.NEXT, f"unsupported instruction {op}")
            if flow in CALL:
                require(op.next_ip in self.ins, f"return PC outside function at {pc:#x}")
            if flow in (*CALL, F.CONDITIONAL_BRANCH, F.NEXT) and pc not in self.noreturn:
                edge.append(op.next_ip)
            self.edges[pc] = tuple(edge)

    def resolve(self, pc, count):
        lea, load = self.tables[pc]
        require(1 < count <= 256, f"invalid table size {count}")
        if lea.ip in self.relocations:
            field, ref = self.relocations[lea.ip]
            sec = ref.section
            start = ref.offset + i32(self.section.data, field)
            require(sec and sec.name == ".rdata" and sec.flags & READ and not sec.flags & (EXECUTE | WRITE),
                    "bad table section")
        else:
            sec, start = self.section, lea.ip_rel_memory_address
            require(start == self.code_end and start + 4 * count == self.end, "bad embedded table extent")
        require(start >= 0 and start % 4 == 0 and start + 4 * count <= sec.size, "truncated jump table")
        targets = []
        for at in range(start, start + 4 * count, 4):
            disp = i32(sec.data, at)
            if sec is self.section:
                require(at not in sec.relocs, "relocation inside local table")
                target = start + disp
            else:
                kind, ref = sec.relocs.get(at, (None, None))
                require(kind == 4 and ref.section is self.section, "wrong table relocation")
                target = ref.offset + disp - (at - start + 4)
            require(target in self.ins and not padding(self.ins[target]), f"bad table destination {target:#x}")
            targets.append(target)
        self.tables[pc] = Table(sec, start, lea.ip, load.memory_index, tuple(targets), pc)
        self.edges[pc] = tuple(dict.fromkeys(targets))

    def walk(self):
        # Forward facts are intersected at every merge, including loop
        # headers and successors discovered through earlier dispatches.
        entry = {self.start: {}}
        work = deque([self.start])
        prev = {i.next_ip:i for i in self.ins.values()}
        direct = {op.near_branch_target for op in self.ins.values() if op.flow_control in BRANCH}
        while work:
            pc = work.popleft()
            op = self.ins[pc]
            facts = entry[pc].copy()
            if pc in self.tables:
                row = self.tables[pc]
                if not isinstance(row, Table):
                    lea, load = row
                    count = entry[lea.ip].get(full(load.memory_index))
                    require(count, f"unbounded table index at {pc:#x}")
                    self.resolve(pc, count)
            if self.tables:
                for reg in writes(op) | (VOLATILE if pc in self.calls else set()):
                    facts.pop(reg, None)
                    facts.pop(-reg, None)
                # A comparison of ECX does not constrain the high half
                # of RCX. Track architectural zero-extension separately.
                if (op.op0_kind == K.REGISTER and R.EAX <= op.op0_register <= R.R15D and
                        full(op.op0_register) in writes(op) and op.mnemonic in
                        (M.MOV, M.MOVZX, M.LEA, M.ADD, M.SUB, M.DEC, M.INC, M.AND, M.XOR)):
                    facts[-full(op.op0_register)] = True
                if op.mnemonic in (M.MOV, M.MOVZX, M.MOVSXD) and op.op1_kind == K.REGISTER:
                    src = full(op.op1_register)
                    if (src in entry[pc] and op.op0_kind == K.REGISTER and
                            ix.RegisterExt.size(op.op0_register) >= 4 and ix.RegisterExt.size(op.op1_register) >= 4):
                        bound = entry[pc][src]
                        if bound > 0 or ix.RegisterExt.size(op.op1_register) == 4:
                            facts[full(op.op0_register)] = abs(bound)
            for dest in self.edges[pc]:
                require(dest in self.ins and dest != pc, f"unknown successor at {pc:#x} to {dest:#x}")
                branch = op.flow_control in BRANCH and dest == op.near_branch_target
                # LLVM also uses a real single-byte NOP as the return
                # site of a call immediately before a shared epilog.
                if branch and padding(self.ins[dest]):
                    require(dest in prev and (prev[dest].ip in self.calls or
                            (prev[dest].ip in self.tails and self.ins[self.ins[dest].next_ip].mnemonic == M.ADD))
                            and self.ins[dest].len == 1
                            and self.ins[dest].mnemonic == M.NOP, f"branch into padding at {dest:#x}")
                out = facts
                if self.tables and op.mnemonic in (M.JA, M.JBE) and ((op.mnemonic == M.JA) != branch):
                    cmp = prev.get(pc)
                    if cmp and cmp.mnemonic == M.CMP and cmp.op0_kind == K.REGISTER and K.IMMEDIATE8 <= cmp.op1_kind <= K.IMMEDIATE32TO64:
                        require(pc not in direct, "branch bypasses table comparison")
                        reg = full(cmp.op0_register)
                        size = ix.RegisterExt.size(cmp.op0_register)
                        if size < 4:
                            raise ValueError("narrow dispatch comparison")
                        bound = cmp.immediate(1) + 1
                        out = {**facts, reg: bound if size == 8 or facts.get(-reg) else -bound}
                        copy = prev.get(cmp.ip)
                        if (copy and copy.mnemonic == M.MOV and copy.op1_register == cmp.op0_register
                                and copy.op0_kind == K.REGISTER and cmp.ip not in direct):
                            out[full(copy.op0_register)] = cmp.immediate(1) + 1
                if dest in entry:
                    merged = {k:v for k,v in out.items() if entry[dest].get(k) == v}
                    if merged == entry[dest]:
                        continue
                    out = merged
                entry[dest] = out
                work.append(dest)
        self.facts = entry
        self.reached = [i for pc,i in self.ins.items() if pc in entry]
        self.padding = []
        for pc, op in self.ins.items():
            if pc not in entry:
                require(padding(op), f"unexplained bytes at {pc:#x}: {op}")
                self.padding.append(pc)
        require(not self.traps.intersection(entry), "unexplained reachable trap")
        require(self.exits or self.noreturn, "no exit")

    def bounds(self):
        pred = defaultdict(set)
        for pc, tos in self.edges.items():
            for target in tos:
                pred[target].add(pc)
        for table in self.tables.values():
            require(isinstance(table, Table) and
                    self.facts[table.origin].get(full(table.index)) == len(table.targets), "unproven dispatch bound")
            pc = table.origin
            for _ in range(3):
                dest = self.ins[pc].next_ip
                require(pred[dest] == {pc}, "branch bypasses dispatch setup")
                pc = dest
            require(pc == table.jump, "non-contiguous dispatch")


def catalog(objects):
    index, sections = {}, []
    for path in objects:
        for sec in read_coff(path):
            sections.append(sec)
            if not sec.flags & EXECUTE or not sec.size:
                continue
            for sym in sec.symbols:
                if sym.function and not sym.name.startswith("$ehgcr_"):
                    name = decode(sym.name)
                    require(name not in index, "duplicate function identity " + name)
                    index[name] = sym
    return index, sections
