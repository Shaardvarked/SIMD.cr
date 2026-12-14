"""Path-sensitive Win64 frame checks. Stack coordinates are relative to entry RSP."""
from collections import defaultdict, deque
from functools import lru_cache
from typing import NamedTuple

import iced_x86 as ix
from iced_x86 import Mnemonic as M, OpKind as K, Register as R

from w1a_binary import require
from w1a_map import unwind_record
from w1b_graph import INFO, VOLATILE, full, signed, writes

GPRS = (R.RBX, R.RBP, R.RSI, R.RDI, R.R12, R.R13, R.R14, R.R15)
XMMS = tuple(range(R.ZMM6, R.ZMM15 + 1))
NONVOL = frozenset(GPRS + XMMS)
ARGS = (R.RCX, R.RDX, R.R8, R.R9)
MOVES = {M.MOV, M.MOVAPD, M.MOVAPS, M.MOVDQA, M.MOVDQU, M.MOVUPS,
         M.VMOVAPS, M.VMOVAPD, M.VMOVDQA, M.VMOVDQU, M.VMOVUPS}
LABEL = {r: ('xmm' + str(r-R.ZMM0) if r in XMMS else ix.Formatter(ix.FormatterSyntax.INTEL).format_register(r))
         for r in NONVOL}


def width(reg):
    return 16 if reg in XMMS else 8


def overlaps(a, size, b, count):
    return a < b + count and b < a + size


class Frame:
    def __init__(self, g):
        self.saves, self.pushes = {}, []
        self.depth = self.alloc = self.prologue = self.base = 0
        self.fp = None
        self.record, self.info = b"", None
        if not g.frame:
            require(not g.calls, "call without unwind metadata")
            return
        _, sec, offset = g.frame
        require(offset % 4 == 0 and offset + 4 <= sec.size, "bad unwind record offset")
        self.record, self.info = unwind_record(sec.data[offset:])
        self.prologue = end = self.info["prologue"]
        require(g.start + end in g.ins and end > 0, "invalid prologue size")
        operations = list(reversed(self.info["operations"]))
        require(operations and operations[-1]["offset"] == end, "unwind end mismatch")
        ins = [op for pc,op in g.ins.items() if pc < g.start + end]
        require(len(ins) == len(operations), "unmatched prologue instruction")
        for i, entry in zip(ins, operations):
            require(i.next_ip - g.start == entry["offset"], "unwind order or code offset mismatch")
            code, val = entry["op"], entry["info"]
            value = int.from_bytes(bytes.fromhex(entry["payload"]), 'little')
            if i.mnemonic == M.PUSH:
                reg = i.op0_register
                if reg == R.RAX and code == 2 and val == 0 and not self.alloc:
                    self.alloc = 8
                    self.depth += 8
                    continue
                require(code == 0 and reg in GPRS and reg == R.RAX + val and not self.alloc, "push mismatch")
                self.depth += 8
                self.pushes.append(reg)
                self.save(reg, -self.depth)
            elif i.mnemonic == M.SUB and i.op0_register == R.RSP:
                size = i.immediate(1)
                require(size > 0 and not self.alloc and size % 8 == 0 and
                        ((code == 2 and size == val * 8 + 8) or
                         (code == 1 and val in (0, 1) and size == value * (8 if not val else 1))),
                        "stack allocation mismatch")
                self.alloc = size
                self.depth += size
            elif i.mnemonic in (M.LEA, M.MOV) and i.op0_register == R.RBP:
                require(code == 3 and not val and self.fp is None and R.RBP in self.pushes and
                        ((i.mnemonic == M.LEA and i.memory_base == R.RSP and not i.memory_index) or
                         (i.mnemonic == M.MOV and i.op1_register == R.RSP)), "bad frame base")
                self.fp = R.RBP
                self.base = signed(i.memory_displacement) if i.mnemonic == M.LEA else 0
                require(0 <= self.base <= self.depth and self.base % 16 == 0 and
                        self.info["frame"] == 5 + self.base, "wrong frame register offset")
            else:
                reg = full(i.op1_register)
                require(i.mnemonic in MOVES and i.op0_kind == K.MEMORY and reg in NONVOL and
                        i.memory_base in (R.RSP, self.fp) and not i.memory_index and not i.has_op_mask and
                        ix.MemorySizeExt.size(i.memory_size) == width(reg), "unsupported prologue save")
                slot = signed(i.memory_displacement) + (self.base if i.memory_base == self.fp else 0)
                num = reg - (R.ZMM0 if reg in XMMS else R.RAX)
                require(code in ((8,9) if reg in XMMS else (4,5)) and num == val and
                        slot == value * (1 if code % 2 else width(reg)) and slot % width(reg) == 0 and
                        0 <= slot <= self.alloc - width(reg), "save offset, width or register mismatch")
                self.save(reg, slot-self.depth)
        require(bool(self.info["frame"]) == bool(self.fp), "frame register mismatch")
        require(not (g.calls or set(XMMS).intersection(self.saves)) or self.depth % 16 == 8, "unaligned frame")

    def save(self, reg, slot):
        require(reg not in self.saves and all(not overlaps(slot, width(reg), p, width(r))
                for r, p in self.saves.items()), "overlapping or repeated save")
        self.saves[reg] = slot


class State(NamedTuple):
    depth: int = 0
    dirty: frozenset = frozenset()
    aliases: tuple = ()
    spills: tuple = ()
    x87: int = 0


def pack(d):
    return tuple(sorted(d.items()))


def stack_access(i, regs):
    base, index = full(i.memory_base), full(i.memory_index)
    if base not in regs and index not in regs:
        return None
    require(regs.get(base) is not None and not i.memory_index and i.memory_base == base,
            f"unbounded stack alias at {i.ip:#x}: {i}")
    return regs[base] + signed(i.memory_displacement)


def check_access(frame, depth, addr, size, context, write=True):
    require(size > 0 and addr >= -depth, f"out of frame {context}")
    if write:
        require(not overlaps(addr, size, 0, 8), f"return address overwrite {context}")
        for reg, pos in frame.saves.items():
            require(not overlaps(addr, size, pos, width(reg)),
                    f"live {LABEL[reg]} save overwrite {context}")


def registers(i, aliases, spills, addr, changed, write, size):
    # Track pointer copies through full-width moves and local slots.
    dst = i.op0_register
    result = None
    uncertain = False
    partial = full(dst) in aliases and full(dst) in changed and ix.RegisterExt.size(dst) < 4
    for k in range(i.op_count):
        if i.op_kind(k) != K.REGISTER or full(i.op_register(k)) not in aliases:
            continue
        if k == 0 and full(dst) in changed and INFO.info(i).op0_access == ix.OpAccess.WRITE:
            continue
        if i.mnemonic == M.XOR and dst == i.op1_register:
            continue
        if aliases[full(i.op_register(k))] is None and ix.RegisterExt.size(i.op_register(k)) < 4:
            continue
        if i.mnemonic == M.MOV and k == 1 and ix.RegisterExt.size(i.op_register(k)) == 8:
            uncertain = aliases[full(i.op_register(k))] is None
            continue
        require(aliases[full(i.op_register(k))] is not None, f"use of partially clobbered alias {i}")
        require((i.mnemonic == M.MOV and k == 1) or i.mnemonic in (M.CMP, M.TEST)
                or (i.mnemonic in (M.ADD, M.SUB) and k == 0 and dst in aliases and
                    K.IMMEDIATE8 <= i.op1_kind <= K.IMMEDIATE32TO64),
                f"unsupported stack alias operation at {i.ip:#x}: {i}")
    if i.mnemonic == M.LEA and addr is not None:
        require(ix.RegisterExt.size(dst) == 8, "truncated stack pointer alias")
        result = addr
    elif i.mnemonic == M.MOV:
        if i.op1_kind == K.REGISTER and aliases.get(full(i.op1_register)) is not None:
            require(ix.RegisterExt.size(i.op1_register) == 8, "partial stack pointer copy")
            result = aliases[i.op1_register]
        elif i.op1_kind == K.MEMORY and addr in spills:
            require(size == 8, "truncated spilled stack alias")
            result = spills[addr]
            uncertain = result is None
    elif i.mnemonic in (M.ADD, M.SUB) and dst in aliases and K.IMMEDIATE8 <= i.op1_kind <= K.IMMEDIATE32TO64:
        result = aliases[dst] + signed(i.immediate(1)) * (1 if i.mnemonic == M.ADD else -1)
    if write and addr is not None:
        for slot in list(spills):
            if overlaps(addr, size, slot, 8):
                require(addr <= slot and slot + 8 <= addr + size, "partial stack alias overwrite")
                del spills[slot]
    for reg in changed:
        aliases.pop(reg, None)
    if partial:
        aliases[full(dst)] = None
    if result is not None or uncertain:
        if i.op0_kind == K.REGISTER:
            aliases[dst] = result
        else:
            require(addr is not None and size == 8, "stack pointer escaped through store")
            spills[addr] = result


def is_add(op):
    return op.mnemonic == M.ADD and op.op0_register == R.RSP and K.IMMEDIATE8 <= op.op1_kind <= K.IMMEDIATE32TO64


def epilog(g, pc):
    """Recognize the supported Win64 suffix from every instruction start."""
    op = g.ins[pc]
    adjust = 0
    if is_add(op):
        raw = g.section.data[pc:op.next_ip]
        require(raw.startswith((b"\x48\x83\xc4", b"\x48\x81\xc4")), "unknown stack adjustment")
        adjust = op.immediate(1)
        pc = op.next_ip
    pops = []
    while pc in g.ins and g.ins[pc].mnemonic == M.POP:
        op = g.ins[pc]
        pops.append(op.op0_register)
        pc = op.next_ip
    if pc in g.exits:
        return adjust, pops
    return None


def call_region(frame, depth, extent, pc):
    require(depth % 16 == 8 and extent >= 32 and extent % 8 == 0 and extent <= depth,
            f"call alignment or home area at {pc:#x}")
    check_access(frame, depth, -depth, extent, f"outgoing area at {pc:#x}")


def outcomes(g, frame, state, pc, after=None):
    # The prologue is independently matched at instruction ends. Outside
    # recognized epilogs Windows applies every completed unwind operation.
    recognized = epilog(g, pc)
    if recognized is not None:
        add, pops = recognized
        require(add + 8 * len(pops) == state.depth and state.dirty <= set(pops),
                f"false epilog at {pc:#x}")
        return ()
    if pc - g.start < frame.prologue or state.depth == frame.depth:
        return ()
    if frame.fp and frame.fp in state.dirty:
        return ()
    return ("rip", "rsp", *sorted(LABEL[r] for r in frame.saves))


def analyze(g, index, *, calls=None):
    frame = Frame(g)
    end = g.start + frame.prologue
    states = defaultdict(set)
    queue = deque([(g.start, State())])
    cases, bad, issues = [], {}, set()
    successors = []
    escaped = set()
    while queue:
        pc, state = queue.popleft()
        if state in states[pc]:
            continue
        states[pc].add(state)
        require(len(states[pc]) < 256, "unbounded frame states")
        i = g.ins[pc]
        depth, dirty, aliases, spills, fp = state
        aliases, spills = dict(aliases), dict(spills)
        aliases[R.RSP] = -depth
        pro = pc < end
        changed = writes(i)
        step = i.mnemonic
        if ix.CpuidFeature.FPU in i.cpuid_features():
            require((step in (M.FLD, M.FSTP) and i.op0_kind == K.MEMORY) or
                    (step == M.FSTP and i.op0_register == R.ST0), "unsupported x87 operation")
        post = pc in g.calls
        wrong = outcomes(g, frame, state, pc)
        if wrong:
            bad[pc - g.start] = wrong
        cases.append((pc, state, 'instruction', wrong, 0, None))
        if pro:
            if step == M.PUSH:
                depth += 8
            elif step == M.SUB:
                depth += frame.alloc
            elif frame.fp and i.op0_register == frame.fp:
                aliases[frame.fp] = frame.base - depth
                dirty = dirty | {frame.fp}
        elif is_add(i):
            require(depth == frame.depth and frame.alloc and i.immediate(1) == frame.alloc,
                    "wrong stack adjustment")
            depth -= frame.alloc
        elif step == M.POP:
            reg = i.op0_register
            require((reg in frame.pushes and frame.saves[reg] == -depth) or
                    (reg in VOLATILE and frame.alloc == 8 and depth == frame.depth), "pop mismatch")
            depth -= 8
            dirty = dirty - {reg}
            aliases.pop(reg, None)
        elif pc in g.exits:
            require(not depth and not dirty, f"live state at exit {pc:#x}")
            tail_fp = calls.result(g.tails[pc]) if calls and pc in g.tails else 0
            require(fp + tail_fp == (calls.result(g.name) if calls else 0), "x87 return ownership mismatch")
        elif post:
            extent = calls.extent(g, pc) if calls else 32
            call_region(frame, depth, extent, pc)
            require(not fp, "x87 value across call")
            returned = None
            for reg in ARGS:
                if reg in aliases:
                    escaped.add((pc, LABEL.get(reg, reg), aliases[reg]))
                    require(calls is not None, "unbounded stack escape")
                    calls.escape(g, pc, reg, aliases[reg], frame, depth)
                    if reg == R.RCX and "#to_unsafe:Pointer" in g.calls[pc]:
                        returned = aliases[reg]
            for slot in list(spills):
                if slot < extent-depth:
                    if slot >= 32-depth:
                        require(calls is not None, "stack pointer escaped in arguments")
                        calls.escape(g, pc, slot+depth, spills[slot], frame, depth)
                    del spills[slot]
            for reg in VOLATILE:
                aliases.pop(reg, None)
            if returned is not None:
                aliases[R.RAX] = returned
            if calls:
                fp = calls.result(g.calls[pc])
        else:
            require(R.RSP not in changed, f"unexpected stack change at {pc:#x}: {i}")
            if depth != frame.depth:
                require(step == M.VZEROUPPER and i.next_ip in g.exits, f"illegal teardown at {pc:#x}: {i}")
                issues.add(pc - g.start)
            address = None
            write = False
            size = ix.MemorySizeExt.size(i.memory_size)
            if K.MEMORY in (i.op0_kind, i.op1_kind, i.op2_kind, i.op3_kind):
                if i.memory_index and i.memory_base in aliases:
                    from w1b_calls import reduction
                    address = reduction(g, frame, i, aliases)
                else:
                    address = stack_access(i, aliases)
                if address is not None and step != M.LEA:
                    write = any(ix.OpAccess.WRITE <= m.access <= ix.OpAccess.READ_COND_WRITE
                                for m in INFO.info(i).used_memory())
                    check_access(frame, depth, address, size, f"at {pc:#x}: {i}", write)
            for reg in changed & NONVOL:
                require(reg in frame.saves, f"unsaved register write {LABEL[reg]} at {pc:#x}: {i}")
                if (step in MOVES and address is not None and not write and
                        any(overlaps(address, size, pos, width(r)) for r,pos in frame.saves.items())):
                    require(address == frame.saves[reg] and width(reg) == size and not i.has_op_mask,
                            "mismatched reload")
                    dirty = dirty - {reg}
                else:
                    dirty = dirty | {reg}
            if step in (M.FLD, M.FSTP):
                fp += 1 if step == M.FLD else -1
                require(0 <= fp <= 8, "x87 depth mismatch")
            registers(i, aliases, spills, address, changed, write, size)
        aliases.pop(R.RSP, None)
        new = State(depth, dirty, pack(aliases), pack(spills), fp)
        dests = [(target,new) for target in g.edges[pc]]
        successors.append(None if post else dests)
        if post:
            successors.append(dests)
            post_wrong = outcomes(g, frame, new, i.next_ip, pc)
            cases.append((i.next_ip, new, 'noreturn' if pc in g.noreturn else 'post_call', post_wrong, extent, state))
        for target in g.edges[pc]:
            queue.append((target, new))
    require(len(states) == len(g.reached), "incomplete state walk")
    return dict(cases=cases, successors=successors, bad=bad, issues=sorted(issues), frame=frame, escaped=escaped)
