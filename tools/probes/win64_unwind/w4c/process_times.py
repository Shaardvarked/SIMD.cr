"""Check the four FILETIME destinations in linked W4 diagnostic observers.

This is a structural check of the observed Win64 call sequences. It cannot
establish the live timestamp. The supervisor still checks that independently.
"""
import re

import iced_x86 as ix

from inventory import require
from w1a_binary import EXECUTE, i32

R, K, C = ix.Register, ix.OpKind, ix.Code
BASES = (R.RSP, R.RBP, R.RBX, R.RSI, R.RDI, R.R12, R.R13, R.R14, R.R15)
# Complete observed StaticArray#to_unsafe bodies. All return RCX in RAX.
TO_UNSAFE = (
    bytes.fromhex("4889c8 c3"),
    bytes.fromhex("50 4889c8 48890424 59 c3"),
    bytes.fromhex("4883ec10 48890c24 48894c2408 488b0424 4883c410 c3"),
)


def _slot(op, allowed=BASES):
    require(op.memory_base in allowed and op.memory_index == R.NONE
            and op.segment_prefix == R.NONE, "unexpected FILETIME addressing")
    offset = op.memory_displacement
    return op.memory_base, offset - (1 << 64) if offset >= 1 << 63 else offset


def _outputs(ops):
    """Track full-width pointers from GetCurrentProcess to GetProcessTimes.

    Optimized code can keep the array pointer in a nonvolatile register.
    Debug builds reload one spill. Resolve either origin in _layout.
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
            require(fifth is None and slot[0] in (R.RSP, R.RBP),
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
    ordered = sorted(offsets)
    require(all(b - a >= 8 for a, b in zip(ordered, ordered[1:])), "overlapping FILETIME outputs")
    return base, offsets


def _layout(image, body, current, base, offsets):
    """Resolve every address relative to the RSP at the call, inside SUB's locals."""
    n = next((j for j, op in enumerate(body[:current]) if op.code != C.PUSH_R64), current)
    sub = body[n]
    require(sub.code in (C.SUB_RM64_IMM8, C.SUB_RM64_IMM32) and sub.op0_register == R.RSP,
            "missing FILETIME frame allocation")
    limit = sub.immediate(1)
    require(40 <= limit < 1 << 31, "invalid FILETIME frame allocation")
    frame = {R.RSP: 0}
    n += 1
    fp = body[n]
    if fp.code == C.LEA_R64_M and fp.op0_register == R.RBP:
        frame[R.RBP] = _slot(fp, (R.RSP,))[1]
        n += 1
    info = ix.InstructionInfoFactory()
    for op in body[n:current]:
        if not op.is_call_near and not op.is_call_near_indirect:
            require(not op.is_invalid and not any(ix.RegisterExt.full_register(r.register) in frame
                    and r.access >= ix.OpAccess.WRITE for r in info.info(op).used_registers()),
                    "changed FILETIME stack base")

    def local(slot):
        reg, offset = slot
        require(reg in frame, "unproved FILETIME stack base")
        return frame[reg] + offset

    first = current
    spill = None
    if base in (R.RBP, R.RSP):
        origin = local((base, 0))
    else:
        first -= 3
        require(first >= n, "missing FILETIME array origin")
        addr, call, save = body[first:current]
        require(addr.code == C.LEA_R64_M and addr.op0_register == R.RCX and call.is_call_near
                and any(image.read(call.near_branch_target, len(code), code=True) == code
                        for code in TO_UNSAFE),
                "unproved FILETIME array origin")
        origin = local(_slot(addr))
        require(save.code == C.MOV_RM64_R64 and save.op1_register == R.RAX
                and (_slot(save) if save.op0_kind == K.MEMORY else save.op0_register) == base,
                "unproved FILETIME array pointer")
        if isinstance(base, tuple):
            spill = local(base)
            require(40 <= spill <= limit - 8, "FILETIME spill outside locals")
    for offset in offsets:
        slot = origin + offset
        require(40 <= slot <= limit - 8, "FILETIME outside locals or overlaps call area")
        require(spill is None or abs(slot - spill) >= 8, "FILETIME overlaps pointer spill")
    return first


def _success(image, body, at):
    """Match the zero BOOL arm's exception message and call, then follow success."""
    index = {op.ip: i for i, op in enumerate(body)}
    require(at + 3 < len(body), "missing GetProcessTimes result check")
    test, branch = body[at + 1:at + 3]
    require(test.op0_register == R.EAX and (
        (test.code == C.TEST_RM32_R32 and test.op1_register == R.EAX)
        or (test.code == C.CMP_RM32_IMM8 and test.immediate8to32 == 0))
        and branch.mnemonic in (ix.Mnemonic.JE, ix.Mnemonic.JNE)
        and branch.near_branch_target in index, "GetProcessTimes result check")
    failure, success = index[branch.near_branch_target], at + 3
    if branch.mnemonic == ix.Mnemonic.JNE:
        failure, success = success, failure
    if body[success].is_jmp_short_or_near:
        success = index.get(body[success].near_branch_target, -1)
    error = body[failure]
    message = b"GetProcessTimes failed\0"
    require(error.code == C.LEA_R64_M and error.op0_register == R.RCX
            and error.is_ip_rel_memory_operand
            and image.read(error.ip_rel_memory_address + 12, len(message)) == message
            and failure + 1 < len(body) and body[failure + 1].is_call_near
            and body[failure + 1].near_branch_target in image.frames,
            "GetProcessTimes failure branch")
    require(0 <= success < len(body), "missing FILETIME success branch")
    return body[success:success + 10]


def _readback(ops, base, creation):
    """Require a 64-bit load or both 32-bit loads of the creation FILETIME."""
    # Some observers select a default mask string before reading FILETIME.
    # Only permit the observed register-only selection and disjoint spill.
    if len(ops) >= 3 and ops[0].code == C.TEST_RM64_R64:
        _, addr, select = ops[:3]
        reg = addr.op0_register
        require(addr.code == C.LEA_R64_M and addr.is_ip_rel_memory_operand
                and reg not in (R.RSP, R.RBP, base) and select.code == C.CMOVNE_R64_RM64
                and select.op0_register == reg and select.op1_kind == K.REGISTER,
                "unexpected FILETIME readback prefix")
        ops = ops[3:]
        if ops and ops[0].code == C.MOV_RM64_R64 and ops[0].op0_kind == K.MEMORY:
            store = ops.pop(0)
            require(base == R.RSP and store.op1_register == reg
                    and abs(_slot(store, (R.RSP,))[1] - creation) >= 8, "overwritten FILETIME")
    if isinstance(base, tuple):
        require(ops and ops[0].code == C.MOV_R64_RM64 and ops[0].op1_kind == K.MEMORY
                and _slot(ops[0]) == base and ops[0].op0_register not in (R.RSP, R.RBP),
                "wrong FILETIME readback spill")
        base = ops.pop(0).op0_register

    def reads(index, offset, code=C.MOV_R32_RM32):
        return (index < len(ops) and ops[index].code == code and ops[index].op1_kind == K.MEMORY
                and _slot(ops[index], (base,))[1] == creation + offset)

    if reads(0, 0, C.MOV_R64_RM64):
        return
    if reads(0, 0):
        require(ix.RegisterExt.full_register(ops[0].op0_register) != base and reads(1, 4),
                "wrong FILETIME high word")
        return
    # Older status observers load the high half first and call the u64 shift helper.
    require(base in (R.RBP, R.RSP) and reads(0, 4) and ops[0].op0_register in (R.EAX, R.ECX),
            "wrong FILETIME creation readback")
    j = 1
    if ops[0].op0_register == R.EAX:
        require(len(ops) > 1 and ops[1].code == C.MOV_RM32_R32 and ops[1].op0_register == R.ECX
                and ops[1].op1_register == R.EAX, "wrong FILETIME high word")
        j += 1
    require(len(ops) > j + 2
            and ops[j].code == C.MOV_R32_IMM32 and ops[j].op0_register == R.EDX
            and ops[j].immediate32 == 32 and ops[j + 1].is_call_near and reads(j + 2, 0),
            "wrong FILETIME creation readback")


def _site(image):
    """Include frameless code in the census. Accept only the observed E8 -> FF25 form."""
    def sites(pattern, size):
        for section in image.sections.values():
            if section.flags & EXECUTE:
                data = section.data[:section.size]
                for match in re.finditer(pattern, data):
                    pos = match.start()
                    if pos + size <= len(data):
                        ip = section.rva + pos
                        disp = pos + size - 4
                        yield ip, data[disp - 1], ip + size + i32(data, disp)

    thunks = {}
    for ip, opcode, slot in sites(rb"(?=\xff[\x15\x25])", 6):
        try:
            dll, name = image.import_name(slot)
        except ValueError:
            continue  # Byte matches include non-import RIP-relative transfers.
        if name == "GetProcessTimes":
            require(dll.lower() == "kernel32.dll" and opcode == 0x25
                    and name not in thunks.values(), "unexpected GetProcessTimes import or indirect call")
        if opcode == 0x25 and dll.lower() == "kernel32.dll":
            thunks[ip] = name
    calls = [(ip, opcode) for ip, opcode, dest in sites(rb"[\xe8\xe9]", 5)
             if thunks.get(dest) == "GetProcessTimes"]
    require(len(calls) == 1 and calls[0][1] == 0xe8, "expected one GetProcessTimes call")
    return calls[0][0], thunks


def verify(image):
    """Require one framed call to GetProcessTimes with checked setup and result."""
    ip, thunks = _site(image)
    for start, (end, _, _) in image.frames.items():
        if start <= ip < end:
            body = list(ix.Decoder(64, image.read(start, end - start, code=True), ip=start))
            at = next((i for i, op in enumerate(body) if op.ip == ip and op.is_call_near), None)
            require(at is not None, "GetProcessTimes call boundary")
            current = next((i for i in reversed(range(at)) if body[i].is_call_near), None)
            require(current is not None and thunks.get(body[current].near_branch_target) == "GetCurrentProcess",
                    "missing GetCurrentProcess before GetProcessTimes")
            base, offsets = _outputs(body[current + 1:at])
            first = _layout(image, body, current, base, offsets)
            require(not any(j.op0_kind == K.NEAR_BRANCH64
                            and body[first].ip < j.near_branch_target <= body[at].next_ip
                            for j in body), "branch into GetProcessTimes setup")
            _readback(_success(image, body, at), base, offsets[0])
            return dict(call=ip, offsets=offsets)
    raise ValueError("frameless GetProcessTimes call")
