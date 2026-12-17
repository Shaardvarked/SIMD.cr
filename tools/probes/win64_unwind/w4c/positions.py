"""Join the frozen Gate A positions and observation owners to verified image ranges."""
from collections import Counter
import gzip
import json

import iced_x86 as ix
from inventory import SOURCE, digest, require
from w1b_graph import Graph


INDEX = "84de609e3b28b3472561982b941dbf2c6dfbe6a86317c13bce95a2b1a9d4ca5f"


def index(h1, inventory):
    raw = (h1/"inventory/index.json").read_bytes()
    require(digest(raw) == INDEX, "unexpected Gate A index")
    data = json.loads(raw)
    require(data["csv"] == inventory and data["identity"]["source"] == SOURCE
            and data["native"] is False, "wrong static baseline")
    return data["rows"]


def load(h1, mode, records, rows):
    key = "baseline/H1/23/"+mode
    entry = records[key]
    raw = (h1/"inventory"/(key+".json.gz")).read_bytes()
    require(digest(raw) == entry["sha256"] and entry["holds"] == entry["entry_holds"] == 0,
            "wrong or held Gate A row")
    frozen = json.loads(gzip.decompress(raw))
    objects = frozen["objects"]
    require(frozen["image"] == key and frozen["native"] is False
            and len(objects) == len(rows) == len({r["link_key"] for r in rows.values()}),
            "wrong Gate A function set")
    result = {}
    for name, r in rows.items():
        uid = r["link_key"]
        obj = objects[uid]
        require(obj["identity"] == [*key.split("/"), r["object"], r["object_sha256"],
                                    int(r["section"]), name, int(r["section_offset"])]
                and obj["role"] == r["role"] and obj["storage"] == int(r["storage"])
                and not any(obj["holds"].values()), "Gate A body identity "+name)
        result[name] = (uid, obj)
    return result


def _check(g, linked, checks, cases, start):
    # Graph has already rejected unknown unreachable bytes and non-instruction
    # destinations. Include return PCs even in padding after cold calls.
    calls = {pc-g.start:op.next_ip-g.start for pc, op in g.ins.items() if pc in g.calls}
    points = {pc-g.start for pc in g.ins if pc not in g.padding} | set(calls.values())
    require(checks["retention"] == [0] and checks["unwind"] == sorted(points)
            and sorted(checks["relocation"]) == sorted(pc-g.start for pc in g.relocations)
            and sorted(checks["table"]) == sorted([pc-g.start,i] for pc,t in g.tables.items()
                                                  for i in range(len(t.targets))),
            "wrong Gate A positions "+g.name)
    require(checks["call"] == [[pc, end] for pc,end in sorted(calls.items())],
            "wrong Gate A calls "+g.name)
    require({pc for pc,_ in checks["exit"]} == {pc-g.start for pc in g.exits},
            "wrong Gate A exits "+g.name)
    for pc, pred in checks["exit"]:
        if pred is not None:
            require(pc+g.start in g.edges[pred+g.start], "exit predecessor "+g.name)

    # Decode the actual RIP-relative fields again at the linked RVAs. A
    # register-indirect callback has no relocation and needs separate evidence.
    decoder = ix.Decoder(64, linked, ip=start)
    actual = {}
    indirect = []
    for pc, op in g.ins.items():
        ins = decoder.decode()
        require(not ins.is_invalid and ins.ip == start+pc-g.start and ins.code == op.code
                and ins.len == op.len, "linked instruction boundary "+g.name)
        if ins.flow_control in (ix.FlowControl.CALL, ix.FlowControl.INDIRECT_CALL):
            actual[ins.ip-start] = ins.next_ip-start
            if ins.flow_control == ix.FlowControl.INDIRECT_CALL:
                indirect.append(ins.ip)
    require(calls == actual and all(end+g.start in g.ins for end in calls.values()),
            "linked return PC outside body "+g.name)

    predecessors = cases["predecessors"]
    require(isinstance(predecessors, list) and predecessors, "missing case predecessors "+g.name)
    count = len(predecessors)

    def valid_indices(indices):
        return (isinstance(indices, list) and all(type(i) is int and 0 <= i < count for i in indices)
                and len(indices) == len(set(indices)))

    # Loops can have back edges. Only call observations follow their parent in the ledger.
    require(all(valid_indices(row) for row in predecessors), "invalid case predecessors "+g.name)
    require(valid_indices(cases["mismatches"]), "invalid case mismatches "+g.name)
    owners = {}
    for child, parent, pc, end in cases["observations"]:
        require(all(type(i) is int for i in (child, parent, pc, end)) and 0 <= parent < child < count
                and child not in owners and predecessors[child] == [parent]
                and calls.get(pc) == end, "wrong call observation owner "+g.name)
        owners[child] = pc
    require(set(owners.values()) == calls.keys(), "missing call observation "+g.name)
    return dict(unwind_positions=len(points), call_sites=len(calls), observations=len(owners),
                cases=count, predicted_wrong=len(cases["mismatches"]),
                indirect=indirect)


def bind(image, symbols, bodies, obligations):
    """Keep per-case indices in the authenticated ledger, bind their base and key here."""
    totals = Counter()
    for name, body in bodies.items():
        uid, obj = obligations[name]
        raw = image.read(body["start"], body["length"], code=True)
        proof = _check(Graph(symbols[name]), raw, obj["checks"], obj["cases"], body["start"])
        body["positions"] = dict(link_key=uid, **proof)
        totals.update({k: len(v) if k == "indirect" else v for k,v in proof.items()})
    return totals
