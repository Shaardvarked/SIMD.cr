"""Check the four FILETIME destinations in linked W4 diagnostic observers.

This is a structural check of the observed Win64 call sequences. It cannot
establish the live timestamp. The supervisor still checks that independently.
"""
import iced_x86 as ix

from inventory import require
from w1a_binary import i32

R, K, C = ix.Register, ix.OpKind, ix.Code
BASES = (R.RSP, R.RBP, R.RBX, R.RSI, R.RDI, R.R12, R.R13, R.R14, R.R15)


def _slot(op):
    require(op.memory_base in BASES and op.memory_index == R.NONE
            and op.segment_prefix == R.NONE, "unexpected FILETIME addressing")
    offset = op.memory_displacement
    return op.memory_base, offset - (1 << 64) if offset >= 1 << 63 else offset


def _outputs(ops):
    """Track full-width pointers from GetCurrentProcess to GetProcessTimes.

    Optimized code can keep the array pointer in a nonvolatile register.
    Debug builds reload one spill. Only relative separation is proved here.
    """
    process = object()
    regs = {r: (r, 0) for r in BASES}
    regs[R.RAX] = process
    fifth = None
    for op in ops:
        dst, src = op.op0_register, op.op1_register
        if op.code == C.MOV_RM64_R64 and op.op0_kind == K.MEMORY:
            require(_slot(op) == (R.RSP, 32) and fifth is None and src in regs,
                    "GetProcessTimes fifth argument")
            fifth = regs[src]
            continue
        require(dst != R.NONE and dst not in BASES, "unexpected FILETIME destination")
        if op.code == C.LEA_R64_M:
            regs[dst] = _slot(op)
        elif op.code == C.MOV_R64_RM64 and op.op1_kind == K.MEMORY:
            # Keep a loaded pointer distinct from the address of its spill.
            slot = _slot(op)
            require(fifth is None and (slot[0] == R.RBP or (slot[0] == R.RSP and slot[1] >= 40)),
                    "unexpected FILETIME spill")
            regs[dst] = (slot, 0)
        elif op.code in (C.MOV_RM64_R64, C.MOV_R64_RM64) and src in regs:
            regs[dst] = regs[src]
        elif op.code == C.ADD_RM64_IMM8 and dst in regs and regs[dst] is not process:
            base, offset = regs[dst]
            regs[dst] = (base, offset + op.immediate8to64)
        else:
            raise ValueError("unsupported GetProcessTimes argument setup")
    args = [regs.get(r) for r in (R.RDX, R.R8, R.R9)] + [fifth]
    require(regs.get(R.RCX) is process and all(isinstance(arg, tuple) for arg in args),
            "incomplete GetProcessTimes arguments")
    base = args[0][0]
    require(all(origin == base for origin, _ in args), "unrelated FILETIME bases")
    offsets = [offset for _, offset in args]
    require(base != R.RSP or min(offsets) >= 40, "FILETIME overlaps call area")
    ordered = sorted(offsets)
    require(all(b - a >= 8 for a, b in zip(ordered, ordered[1:])), "overlapping FILETIME outputs")
    return offsets


def verify(image):
    """Require one call via the KERNEL32 import thunk in a runtime function."""
    targets = {}

    def imported(op):
        addr = op.near_branch_target
        if addr not in targets:
            raw = image.read(addr, 6, code=True)
            targets[addr] = None
            if raw[:2] == b"\xff\x25":
                dll, name = image.import_name(addr + 6 + i32(raw, 2))
                if dll.lower() == "kernel32.dll":
                    targets[addr] = name
        return targets[addr]

    calls = []
    for start, (end, _, _) in image.frames.items():
        raw = image.read(start, end - start, code=True)
        if b"\xe8" not in raw:
            continue
        body = list(ix.Decoder(64, raw, ip=start))
        previous = None
        for i, op in enumerate(body):
            if not op.is_call_near:
                continue
            if imported(op) == "GetProcessTimes":
                require(previous is not None and imported(body[previous]) == "GetCurrentProcess",
                        "missing GetCurrentProcess before GetProcessTimes")
                first = body[previous].ip
                require(not any(j.op0_kind == K.NEAR_BRANCH64 and first < j.near_branch_target < op.next_ip
                                for j in body), "branch into GetProcessTimes setup")
                calls.append(dict(call=op.ip, offsets=_outputs(body[previous + 1:i])))
            previous = i
    require(len(calls) == 1, "expected one GetProcessTimes call")
    return calls[0]
