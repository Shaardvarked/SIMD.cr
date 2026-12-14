"""Checked call footprints, local pointer contracts and x87 ownership for W1b."""
import hashlib
import json
from pathlib import Path
from functools import lru_cache

import iced_x86 as ix
from iced_x86 import Mnemonic as M, Register as R

from w1a_binary import require
from w1b_graph import Graph, INFO, signed, full, writes, decode
from w1b_frame import Frame, check_access, ARGS, MOVES


@lru_cache(maxsize=1)
def contracts():
    return json.loads(Path(__file__).with_name("w1b_contracts.json").read_text())


def fingerprint(g):
    # Retain local branches, operand widths, slots, all code bytes and
    # relocation identities. The offsets of unrelated literals can move.
    h = hashlib.sha256()
    for i in g.reached:
        raw = bytearray(g.section.data[i.ip:i.next_ip])
        if i.ip in g.relocations:
            field, sym = g.relocations[i.ip]
            if sym.name == ".rdata":
                raw[field-i.ip:field-i.ip+4] = bytes(4)
            h.update(decode(sym.name).encode() + b"\0")
        h.update(raw)
    return h.hexdigest()


def bound(g, kind):
    key = fingerprint(g)
    require(key in contracts().get(kind, []), f"unreviewed {kind} contract for {g.name}: {key}")
    return key


def reduction(g, frame, ins, aliases):
    # In check_sum, remainder masking reduces the lane count modulo
    # 32 Float32 or 16 Float64 values. LLVM 15 masks the lane. LLVM 23
    # also uses a guarded loop over complete 32-byte groups. Lock the
    # complete instruction sequence including the loop preconditions.
    require(g.name in ("check_sum_Float32", "check_sum_Float64"), "unbounded indexed stack access")
    bound(g, "sum")
    require(ins.memory_base in (R.RSP, frame.fp) and ins.mnemonic != M.LEA,
            "unexpected reduction stack address")
    base = aliases[ins.memory_base] + signed(ins.memory_displacement)
    array = (32 if frame.fp else 48) - frame.depth
    size = ix.MemorySizeExt.size(ins.memory_size)
    require(array <= base < array + 128 and size in (4, 8, 16), "unknown reduction access")
    check_access(frame, frame.depth, array, 128, "reduction array")
    return base


def reads_argument(g, register, calls, visited=()):
    # An old stack pointer may still be present in an unused argument
    # register. Check every entry path up to its first overwrite.
    work, seen = [g.start], set()
    while work:
        pc = work.pop()
        if pc in seen:
            continue
        seen.add(pc)
        i = g.ins[pc]
        if any(full(r.register) == register and r.access != ix.OpAccess.WRITE
               for r in INFO.info(i).used_registers()):
            return True
        if pc in g.calls or pc in g.tails:
            dest = g.calls.get(pc) or g.tails[pc]
            if dest not in calls.index or dest in visited or len(visited) >= 8:
                return True
            if reads_argument(calls.body(dest), register, calls, (*visited, g.name)):
                return True
            continue
        if register not in writes(i):
            work.extend(g.edges[pc])
    return False


def incoming(g):
    # Incoming stack slots start at entry RSP+40. Inspect actual accesses
    # at the callee. Count the full final eight-byte slot, even for a byte.
    frame = Frame(g)
    extent = 32
    for i in g.reached:
        if i.mnemonic == M.LEA or i.memory_base not in (R.RSP, frame.fp):
            continue
        coord = signed(i.memory_displacement) - frame.depth
        if i.memory_base == frame.fp:
            coord += frame.base
        if coord >= 40:
            require(not i.memory_index, "unbounded incoming stack argument")
            extent = max(extent, (coord - 8 + ix.MemorySizeExt.size(i.memory_size) + 7) & ~7)
    return extent


class Calls:
    def __init__(self, index):
        self.index = index
        self.cache = {}
        self.extents = {}
        self.x87 = {}
        self.bounds = {}
        self.reads = {}
        self.checked = {}

    def body(self, name):
        if name not in self.cache:
            require(name in self.index, "unknown helper " + name)
            self.cache[name] = Graph(self.index[name])
        return self.cache[name]

    def result(self, name):
        if name not in self.x87:
            self.x87[name] = 0
            if name.endswith(":Tuple(Float64, Float64, Float64)"):
                body = self.body(name)
                self.x87[name] = int(any(i.mnemonic == M.FLD for i in body.reached) or
                                     any(self.result(n) for n in body.tails.values()))
        return self.x87[name]

    def extent(self, g, pc):
        name = g.calls[pc]
        if name == "<runtime trace callback>":
            # DispatchSink takes an event with six fields. Capturing
            # closures also receive a context pointer as their first arg.
            prior = [i for i in g.reached if i.ip < pc][-16:]
            prior.reverse()
            for op in prior:
                if op.ip in g.calls:
                    break
                if op.memory_base == R.RSP and op.memory_displacement == 48 and op.op0_kind == ix.OpKind.MEMORY:
                    return 56
                if (op.mnemonic == M.MOV and op.op1_register == R.RSP and
                        any(t.memory_base == op.op0_register and t.memory_displacement == 48
                            for t in prior if t.ip > op.ip)):
                    return 56
            return 48
        if name not in self.extents:
            if name in ("memcpy", "memset", "memmove", "__crystal_raise_overflow"):
                size = 32
            else:
                size = incoming(self.body(name))
            self.extents[name] = size
        return self.extents[name]

    def escape(self, g, pc, reg, addr, frame, depth):
        name = g.calls[pc]
        if name == "__crystal_raise_overflow":
            return
        if name == "memcpy" and reg == R.RCX and g.name.startswith("check_sum_Float"):
            self.checked[g.name] = bound(g, "sum")
            size = 128
        else:
            helper = self.body(name)
            if (name,reg) not in self.reads:
                self.reads[name,reg] = reads_argument(helper, reg, self)
            if not self.reads[name,reg]:
                return
            # Only accept the reviewed, non-escaping helper implementations.
            # Bound the full receiver, including forwarding via static-array
            # and Slice accessors. A base-address check alone is insufficient.
            if reg == R.RCX and name.startswith("*Slice("):
                kind, size = "slice", 16
            elif reg == R.RCX and name.startswith(("*StaticArray(Float32, 32)", "*StaticArray(Float64, 16)")):
                kind, size = "array", 128
            elif reg == R.RCX and name.startswith("*SIMD::CPU::DispatchEvent"):
                kind, size = "event", 40
            elif reg == R.RCX and name.startswith("*Pointer(Float") and "#copy_from<" in name:
                self.checked[g.name] = bound(g, "remainder")
                kind, size = "copy", 128
            elif reg == R.R8 and "::sum_sse2<Pointer(Float" in name:
                kind, size = "out", 128
            elif reg == R.R9 and "::sum_" in name and name.startswith("*SIMD::X86::"):
                kind, size = "out", 4 if "Float32" in name else 8
            else:
                raise ValueError(f"unbounded escape to {name} via {reg} from {g.name}")
            if name not in self.checked:
                self.checked[name] = bound(helper, kind)
        check_access(frame, depth, addr, size, "forwarded to " + name)
        require(-depth+self.extent(g,pc) <= addr and addr+size <= 0, f"helper overlaps call area {name}")
        self.bounds[g.name,pc,reg] = (addr, size)
