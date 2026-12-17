"""Reconstruct the executable graph at linked RVAs after production._inspect.

Keep the two coordinate systems separate. COFF identifies the call symbols,
switch bounds and frame contract. Recover targets and instruction intervals
from the PE and check them against the COFF before walking any states.
"""
import struct

import iced_x86 as ix
from iced_x86 import FlowControl as F, Mnemonic as M

from w1a_binary import i32, require
from w1a_map import unwind_record
from w1b_frame import Frame
from w1b_graph import padding


def _metadata(image, graph, frame, start, end):
    require(not frame.fp, "unsupported frame register")
    unwind, pdata = None, 0
    if graph.frame:
        runtime = image.frames.get(start)
        require(runtime and runtime[0] == end, "linked runtime extent")
        _, unwind, pdata = runtime
        require(image.read(pdata, 12) == struct.pack("<III", start, end, unwind),
                "linked runtime record")
        actual = image.read(unwind, len(frame.record))
        require(actual == frame.record and unwind_record(actual)[1] == frame.info,
                "linked recovery program")
    else:
        # The enclosing verifier also checks leaf ranges against neighboring frames.
        require(start not in image.frames and not graph.calls, "invalid unframed function")
    return dict(start=start, end=end, unwind=unwind, pdata=pdata)


def _switch(image, graph, instructions, delta, pc):
    table = graph.tables.get(pc-delta)
    require(table is not None, "unresolved linked switch")
    lea = instructions[table.origin+delta]
    base = lea.ip_rel_memory_address
    data = image.read(base, 4*len(table.targets), code=table.section is graph.section)
    targets = tuple(base + i32(data, pos) for pos in range(0, len(data), 4))
    require(targets == tuple(p+delta for p in table.targets), "linked switch slots")
    return tuple(dict.fromkeys(targets))


class LinkedGraph:
    def __init__(self, image, graph, bodies):
        row = bodies[graph.name]
        self.start = row["start"]
        self.end = self.start + row["length"]
        self.delta = self.start - graph.start
        require(graph.end + self.delta == self.end, "linked recovery extent")
        self.frame = Frame(graph)
        self.linked = _metadata(image, graph, self.frame, self.start, self.end)
        self.data = image.read(self.start, graph.code_end-graph.start, code=True)
        self.ins, self.edges, self.calls, self.tails = {}, {}, {}, {}
        self.exits, self.cold = set(), set()
        external = {s["field"]:s["rva"] for s in row["sites"] if s["kind"] == "external_code"}
        decoder = ix.Decoder(64, self.data, ip=self.start)
        for op in decoder:
            pc = op.ip
            at = pc - self.delta
            original = graph.ins.get(at)
            require(not op.is_invalid and original and op.len == original.len and op.code == original.code,
                    "linked instruction boundary")
            self.ins[pc] = op
            flow = op.flow_control
            if flow == F.CALL or (flow == F.UNCONDITIONAL_BRANCH and at in graph.relocations):
                field, _ = graph.relocations[at]
                name = graph.calls[at] if flow == F.CALL else graph.tails[at]
                target = bodies[name]["start"] if name in bodies else external.get(field-graph.start)
                require(target == op.near_branch_target and not self.start <= target < self.end,
                        "linked call or tail destination")
                if flow == F.CALL:
                    self.calls[pc] = name
                    if name == "__crystal_raise_overflow" or name.endswith(":NoReturn"):
                        self.cold.add(pc)
                else:
                    self.tails[pc] = name
                    self.exits.add(pc)
            elif flow == F.INDIRECT_CALL:
                require(graph.calls.get(at) == "<runtime trace callback>", "unknown indirect call")
                self.calls[pc] = graph.calls[at]
            elif flow == F.RETURN:
                require(op.mnemonic == M.RET and op.len == 1, "unexpected linked return")
                self.exits.add(pc)

            if pc in self.exits or pc in self.cold or op.mnemonic in (M.INT3, M.UD2):
                edges = ()
            elif flow == F.INDIRECT_BRANCH:
                edges = _switch(image, graph, self.ins, self.delta, pc)
            elif flow == F.CONDITIONAL_BRANCH:
                edges = (op.near_branch_target, op.next_ip)
            elif flow == F.UNCONDITIONAL_BRANCH:
                edges = (op.near_branch_target,)
            else:
                require(flow in (F.NEXT, F.CALL, F.INDIRECT_CALL), "unsupported linked transfer")
                edges = (op.next_ip,)
            require(edges == tuple(p+self.delta for p in graph.edges[at]), "linked edge mismatch")
            self.edges[pc] = edges
        require(len(self.ins) == len(graph.ins) and all(self.ins[pc].next_ip in self.ins for pc in self.calls),
                "incomplete linked instructions or post-call PCs")
        require(self.exits == {p+self.delta for p in graph.exits} and
                self.cold == {p+self.delta for p in graph.noreturn}, "linked exits or cold transfers")
        self.reachable = {op.ip + self.delta for op in graph.reached}
        require(all(p in self.reachable or padding(op) for p, op in self.ins.items()),
                "unexplained linked instruction")

    def raw(self, op):
        return self.data[op.ip-self.start:op.next_ip-self.start]
