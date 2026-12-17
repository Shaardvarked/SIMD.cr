"""Per-instruction transfers and supported Win64 recovery at a linked PC.

Stack addresses in abstract states are signed offsets from entry RSP. Share
the low-level alias and call contracts with W1b. Do not call its case walker
or rely on recorded state identifiers, field predictions or edges.
"""
import iced_x86 as ix
from iced_x86 import Mnemonic as M, OpKind as K, Register as R

from w1a_binary import require
from w1b_frame import (ARGS, GPRS, LABEL, MOVES, NONVOL, call_region, check_access,
                       is_add, overlaps, pack, registers, stack_access, width)
from w1b_graph import INFO, VOLATILE, writes


def _inverse(frame, state):
    """Apply the ordered unwind slots when teardown already moved RSP."""
    require(frame.info and not frame.fp and 0 <= state.depth < frame.depth,
            "unsupported partial recovery")
    base = rsp = -state.depth
    # Poison every released location, including an already popped register.
    slots = {(off, width(r)):r for r,off in frame.saves.items() if off >= base}
    lost = []
    for op in frame.info["operations"]:
        kind, number = op["op"], op["info"]
        arg = int.from_bytes(bytes.fromhex(op["payload"]), "little")
        if kind == 1:
            rsp += arg * (1 if number else 8)
        elif kind == 2:
            rsp += number * 8 + 8
        else:
            require(kind in (0, 4, 5, 8, 9), "unsupported inverse operation")
            reg = (R.ZMM0 if kind in (8, 9) else R.RAX) + number
            # A pushed register is popped at the running RSP. SAVE offsets
            # always use the frame base from the start of the inverse walk.
            slot = rsp if kind == 0 else base + arg * (1 if kind % 2 else width(reg))
            if slots.get((slot, width(reg))) != reg:
                lost.append(LABEL[reg])
            if kind == 0:
                rsp += 8
    require(rsp == frame.depth-state.depth, "inverse stack extent")
    return ["rip", "rsp", *sorted(lost)]


def fields(link, pc, state):
    """Try the documented epilogue suffix before applying the unwind record."""
    frame = link.frame
    if pc < link.start + frame.prologue:
        return []
    depth = state.depth
    dirty = set(state.dirty)
    op = link.ins[pc]
    if is_add(op):
        require(link.raw(op).startswith((b"\x48\x83\xc4", b"\x48\x81\xc4")),
                "unsupported stack adjustment encoding")
        depth -= op.immediate(1)
        op = link.ins[op.next_ip]
    while op.mnemonic == M.POP:
        require(op.op0_kind == K.REGISTER and (op.op0_register in GPRS or op.op0_register in VOLATILE),
                "unsupported teardown pop")
        dirty.discard(op.op0_register)
        depth -= 8
        op = link.ins[op.next_ip]
    if op.ip in link.exits:
        require(depth == 0 and not dirty, "unclean recognized epilogue")
        return []
    if state.depth == frame.depth:
        return []
    return _inverse(frame, state)


def after_call(graph, frame, calls, pc, before):
    """Compute extent and kill all volatile aliases and overwritten slots."""
    extent = calls.extent(graph, pc)
    call_region(frame, before.depth, extent, pc)
    require(not before.x87, "outstanding x87 before call")
    regs = dict(before.aliases)
    saved = {reg: v for reg, v in regs.items() if reg not in VOLATILE}
    callee = graph.calls[pc]
    for reg, addr in regs.items():
        if reg in ARGS:
            calls.escape(graph, pc, reg, addr, frame, before.depth)
            if reg == R.RCX and "#to_unsafe:Pointer" in callee:
                require(addr is not None and callee in calls.checked, "unverified receiver return")
                saved[R.RAX] = addr
    spills = {}
    for slot, address in before.spills:
        offset = slot + before.depth
        if offset >= extent:
            spills[slot] = address
        elif offset >= 32:
            calls.escape(graph, pc, offset, address, frame, before.depth)
    # W4 H1 has no three-Float64 tuple result in any route.
    require(calls.result(callee) == 0, "unsupported x87 call result")
    return before._replace(aliases=pack(saved), spills=pack(spills)), extent


def effect(link, op, before):
    frame = link.frame
    if op.ip < link.start + frame.prologue:
        # Frame has already matched each instruction with its ordered slot.
        if op.mnemonic == M.PUSH:
            return before._replace(depth=before.depth + 8)
        if op.mnemonic == M.SUB:
            return before._replace(depth=before.depth + frame.alloc)
        return before
    if is_add(op):
        require(op.immediate(1) == frame.alloc and before.depth == frame.depth and frame.alloc,
                "stack adjustment mismatch")
        return before._replace(depth=before.depth-frame.alloc)

    aliases = dict(before.aliases)
    if op.mnemonic == M.POP:
        reg = op.op0_register
        require((reg in frame.pushes and frame.saves[reg] == -before.depth) or
                (reg in VOLATILE and frame.alloc == 8 and before.depth == frame.depth),
                "stack pop mismatch")
        aliases.pop(reg, None)
        return before._replace(depth=before.depth-8, dirty=before.dirty-{reg}, aliases=pack(aliases))

    changed = writes(op)
    require(R.RSP not in changed and ix.CpuidFeature.FPU not in op.cpuid_features(),
            "unsupported stack or x87 operation")
    require(before.depth == frame.depth or op.mnemonic == M.VZEROUPPER and op.next_ip in link.exits,
            "unexpected instruction during teardown")
    aliases[R.RSP] = -before.depth
    spills = dict(before.spills)
    size = ix.MemorySizeExt.size(op.memory_size)
    addr = None
    write = False
    if K.MEMORY in (op.op0_kind, op.op1_kind, op.op2_kind, op.op3_kind):
        addr = stack_access(op, aliases)
        if addr is not None and op.mnemonic != M.LEA:
            write = any(ix.OpAccess.WRITE <= m.access <= ix.OpAccess.READ_COND_WRITE
                        for m in INFO.info(op).used_memory())
            check_access(frame, before.depth, addr, size, "linked stack operand", write)
    dirty = before.dirty
    for reg in NONVOL & changed:
        require(reg in frame.saves, "unsaved linked register write")
        if op.mnemonic in MOVES and not write and addr is not None and any(
                overlaps(addr, size, slot, width(r)) for r, slot in frame.saves.items()):
            require(addr == frame.saves[reg] and size == width(reg) and not op.has_op_mask,
                    "mismatched reload")
            dirty -= {reg}
        else:
            dirty |= {reg}
    registers(op, aliases, spills, addr, changed, write, size)
    del aliases[R.RSP]
    return before._replace(dirty=dirty, aliases=pack(aliases), spills=pack(spills))
