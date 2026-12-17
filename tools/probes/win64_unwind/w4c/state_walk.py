"""Gate C linked predictions. Derivation has no access to producer graphs."""
from collections import Counter, deque
import gzip
import json
from pathlib import Path
import sys

from iced_x86 import Mnemonic as M

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from inventory import digest, encode
import positions
import prerequisites
from state_effects import after_call, effect, fields
from state_graph import LinkedGraph
from w1a_binary import EXECUTE, require
from w1b_calls import Calls
from w1b_frame import LABEL, State
from w1b_graph import decode
from w1c_frames import save_offsets


def _functions(symbols, exports):
    """Include private and external receiver bodies for ABI argument bounds."""
    sections = {s.section for s in symbols.values()}
    sections.update(s.section for group in exports.values() for s in group if s.function)
    result = {}
    for section in sections:
        if not section.flags & EXECUTE:
            continue
        for s in section.symbols:
            if s.function and not s.name.startswith("$ehgcr_"):
                name = decode(s.name)
                require(name not in result, "duplicate recovery symbol "+name)
                result[name] = s
    require(all(result.get(k) is s for k,s in symbols.items()), "wrong recovery function set")
    return result


def _walk(graph, link, calls):
    """Breadth-first numbering preserves the frozen Gate A case indices.

    Queue abstract states from linked edges, never observation vertices.
    Two calls returning to the same continuation can have distinct incoming
    states even when the call kills the last difference between them.
    """
    queue = deque([(link.start, State())])
    indices, states, code, late = {}, {}, {}, set()
    visits = Counter()
    rows, pending = [], []

    def add(pc, kind, state, parent=None, extent=0):
        sid = states.setdefault(state, len(states))
        if pc not in code:
            code[pc] = link.raw(link.ins[pc]).hex()
        rows.append([pc, kind, sid, parent, extent, fields(link, pc, state)])
        return sid

    while queue:
        pc, state = queue.popleft()
        if (pc, state) in indices:
            continue
        indices[pc, state] = len(rows)
        visits[pc] += 1
        require(visits[pc] < 256, "unbounded recovery states")
        op = link.ins[pc]
        sid = add(pc, "instruction", state)
        if pc in link.exits:
            require(not state.depth and not state.dirty and not state.x87, "live linked exit state")
            after = state
        elif pc in link.calls:
            after, extent = after_call(graph, link.frame, calls, pc-link.delta, state)
            # The dedicated return-PC observation exists even for a call
            # that never returns and has no machine successor.
            pending.append(None)
            add(op.next_ip, "noreturn" if pc in link.cold else "post_call", after, sid, extent)
        else:
            after = effect(link, op, state)
            if op.mnemonic == M.VZEROUPPER and state.depth != link.frame.depth:
                late.add(pc)
        targets = [(dest, after) for dest in link.edges[pc]]
        pending.append(targets)
        queue.extend(targets)

    require(visits.keys() == link.reachable, "incomplete linked traversal")
    successors = [[i+1] if edges is None else [indices[edge] for edge in edges]
                  for i,edges in enumerate(pending)]
    saved = {LABEL[r]:slot for r,slot in link.frame.saves.items()}
    offsets = save_offsets(dict(frame=link.frame.info, saves=saved))
    values = [[s.depth, sorted(LABEL[r] for r in s.dirty), list(map(list, s.aliases)),
               list(map(list, s.spills)), s.x87] for s in states]
    return dict(linked=link.linked, code=[[pc, code[pc]] for pc in sorted(code)],
                depth=link.frame.depth, prologue=link.frame.prologue, save_offsets=offsets,
                saves=saved, unwind=link.frame.record.hex(), cases=rows, states=values,
                successors=successors, exits=sorted(link.exits), late=sorted(late))


def derive(image, symbols, bodies, exports):
    """Use verified COFF + PE inputs only, before opening A or B case archives."""
    require(bodies and symbols.keys() == bodies.keys(), "incomplete prediction scope")
    calls = Calls(_functions(symbols, exports))
    verified = set(symbols)
    result = {}
    for name in sorted(symbols):
        try:
            graph = calls.body(name)
            link = LinkedGraph(image, graph, bodies)
            verified.update(link.calls.values())
            verified.update(link.tails.values())
            result[name] = _walk(graph, link, calls)
        except ValueError as error:
            raise ValueError(f"{name} recovery: {error}") from error
    # reads_argument can inspect forwarded calls recursively. Every graph
    # consulted by Calls.body must have passed production's image comparison.
    unbound = calls.cache.keys() - verified
    require(not unbound, "unverified recovery callees "+repr(sorted(unbound)))
    return result


def projection(prediction):
    cases = prediction["cases"]
    start = prediction["linked"]["start"]
    predecessors = [[] for _ in cases]
    for i, targets in enumerate(prediction["successors"]):
        for j in targets:
            predecessors[j].append(i)
    observations, mismatches = [], []
    for i, (pc, kind, _, parent, _, wrong) in enumerate(cases):
        if wrong:
            mismatches.append(i)
        if kind != "instruction":
            origin, = predecessors[i]
            call, tag, before = cases[origin][:3]
            require(tag == "instruction" and parent == before, "incorrect return origin")
            observations.append([i, origin, call-start, pc-start])
    return dict(predecessors=predecessors, observations=observations, mismatches=mismatches)


def compare(prediction, reference, origin, name):
    """Compare every projected row including clean cases, not only totals."""
    delta = prediction["linked"]["start"] - origin
    cases = [[pc+delta, *rest] for pc,*rest in reference["cases"]]
    for key, expected in (("cases", cases), ("states", reference["states"]),
                          ("successors", reference["successors"]), ("saves", reference["saves"])):
        require(encode(prediction[key]) == encode(expected), "recovery "+key+" mismatch "+name)


def _archive(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, "wrong recovery archive "+path.name)
    return json.loads(gzip.decompress(data))


def reconcile(predictions, obligations, discovery_gz_path, expected_discovery_sha256, gate_b):
    """Check A's index and full discovery, then the separately linked B fixture.

    M2 and M3 each contain twelve detached scalar loops. Their complete cases
    are in B and their projections in A, outside dispatch discovery.
    """
    ledger = _archive(discovery_gz_path, expected_discovery_sha256)
    mode = ledger["mode"]
    manifest = _archive(gate_b/"obligations/obligations.json.gz", prerequisites.OBLIGATIONS)
    require(manifest["index"] == positions.INDEX, "recovery Gate A index")
    path = "linked/23-"+mode+"/predictions.json.gz"
    fixture = _archive(gate_b/path, manifest["sources"][path])
    require(fixture["static"] == expected_discovery_sha256 and fixture["native"] is False
            and fixture["mode"] == mode, "wrong recovery fixture")
    projected = {n for n,(_,obj) in obligations.items() if obj["role"] != "uncalled scalar"}
    require(predictions.keys() == obligations.keys() == fixture["objects"].keys()
            and projected == ledger["bodies"].keys(), "recovery inventory mismatch")
    for name, pred in predictions.items():
        key, obj = obligations[name]
        require(encode(projection(pred)) == encode(obj["cases"]), "recovery case indices "+name)
        if name in projected:
            body = ledger["bodies"][name]
            require(body["depth"] == pred["depth"] and body["start"] == obj["identity"][-1],
                    "recovery frame or start "+name)
            compare(pred, body, body["start"], name)
        linked = fixture["objects"][name]
        base = linked["linked"]["start"]
        compare(pred, linked, base, name)
        shift = pred["linked"]["start"]-base
        require(key == linked["key"] and pred["unwind"] == linked["unwind"]
                and pred["exits"] == [p+shift for p in linked["exits"]]
                and pred["late"] == [p+shift for p in linked["late"]], "recovery fixture metadata "+name)
    for name, pred in predictions.items():
        pred["key"] = obligations[name][0]
