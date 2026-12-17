"""Prove the source of indirect call targets in the reviewed Win64 dispatch bodies."""
from collections import defaultdict

import iced_x86 as ix
from iced_x86 import FlowControl as F, Mnemonic as M, OpKind as K, Register as R

from w1a_binary import require
from w1b_frame import overlaps
from w1b_graph import Graph, INFO, VOLATILE, writes


def _stack_store(g, pred, op):
    """Allow the outlined trace event's outgoing stores through a copy of RSP."""
    require(op.op0_kind == K.MEMORY and not op.memory_index, "unknown trace stack write")
    reg = op.memory_base
    pc = op.ip
    while reg != R.RSP:
        require(len(pred[pc]) == 1 and pred[pc][0] < pc, "unknown trace stack alias")
        pc = pred[pc][0]
        prev = g.ins[pc]
        if prev.mnemonic == M.MOV and prev.op0_kind == K.MEMORY and prev.memory_base == reg:
            continue
        require(prev.mnemonic == M.MOV and prev.op0_register == reg and prev.op1_register == R.RSP,
                "unknown trace stack alias")
        break
    return op.memory_displacement


def _sources(g, pc, loads):
    """Every incoming path must supply a full-width load of the sink's code pointer.

    Follow register copies and spills back through the outlined trace function.
    The constructor uses a hidden result buffer above the saved pointer and
    five arguments including that buffer. Its Win64 nonvolatiles survive.
    """
    pred = defaultdict(list)
    for src, dests in g.edges.items():
        for dest in dests:
            pred[dest].append(src)
    work = [(pc, g.ins[pc].op0_register, None)]
    seen, roots = set(), set()
    while work:
        item = work.pop()
        if item in seen:
            continue
        seen.add(item)
        at, reg, slot = item
        require(at != g.start and pred[at], "unresolved dispatch callback")
        for src in pred[at]:
            op = g.ins[src]
            if src in g.calls:
                require(g.calls[src].startswith("*SIMD::CPU::DispatchEvent::new<")
                        and reg not in VOLATILE, "callback clobbered by call")
                if slot is not None:
                    # The outlined spill shape places the event buffer LEA
                    # immediately before the constructor call.
                    prev = g.ins[pred[src][0]] if len(pred[src]) == 1 else None
                    require(prev and prev.mnemonic == M.LEA and prev.op0_register == R.RCX
                            and prev.memory_base == R.RSP and not prev.memory_index
                            and 40 <= slot <= prev.memory_displacement-8, "callback spill at call")
            elif slot is not None:
                require(R.RSP not in writes(op), "callback frame change")
                if any(ix.OpAccess.WRITE <= m.access <= ix.OpAccess.READ_COND_WRITE
                       for m in INFO.info(op).used_memory()):
                    offset = _stack_store(g, pred, op)
                    width = ix.MemorySizeExt.size(op.memory_size)
                    if overlaps(offset, width, slot, 8):
                        require(offset == slot and width == 8 and op.code == ix.Code.MOV_RM64_R64,
                                "callback spill overwrite")
                        work.append((src, op.op1_register, None))
                        continue
            elif reg in writes(op):
                require(op.mnemonic == M.MOV and op.op0_register == reg and
                        ix.RegisterExt.size(reg) == 8, "callback register overwrite")
                if src in loads:
                    roots.add(src)
                elif op.op1_kind == K.REGISTER:
                    work.append((src, op.op1_register, None))
                else:
                    require(op.memory_base == R.RSP and not op.memory_index, "callback source")
                    work.append((src, None, op.memory_displacement))
                continue
            work.append((src, reg, slot))
    require(roots, "missing dispatch load")
    return sorted(roots)


def callbacks(image, symbols, bodies, name, rva, width):
    sites = []
    for label, body in bodies.items():
        refs = {s["field"]:s for s in body["sites"] if s["symbol"] == name}
        if not refs:
            continue
        g = Graph(symbols[label])
        base = body["start"]-g.start
        loads = set()
        for pc, (field, dest) in g.relocations.items():
            if dest.name != name:
                continue
            ref = refs.pop(field-g.start)
            require(ref["kind"] == "mutable_data" and ref["rva"] in range(rva, rva+width, 8),
                    "wrong dispatch slot")
            op = g.ins[pc]
            linked = ix.Decoder(64, image.read(base+pc, op.len, code=True), ip=base+pc).decode()
            require(linked.code == op.code and linked.is_ip_rel_memory_operand
                    and linked.ip_rel_memory_address == ref["rva"], "dispatch load displacement")
            if ref["rva"] == rva and op.code == ix.Code.MOV_R64_RM64:
                loads.add(pc)
        require(not refs, "unmatched dispatch access")
        for pc in sorted(g.calls):
            if g.ins[pc].flow_control == F.INDIRECT_CALL:
                sites.append(dict(name=label, rva=base+pc,
                                  loads=[base+src for src in _sources(g, pc, loads)]))
    require(sites and len({s["rva"] for s in sites}) == len(sites), "dispatch site coverage")
    return sorted(sites, key=lambda s:s["rva"])
