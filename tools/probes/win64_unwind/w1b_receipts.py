"""Read back sealed static cases. These checks never accept OS execution results."""
from collections import Counter
import gzip
import json
from pathlib import Path

from w1a_binary import require
from w1a_build import digest


def check_graph(body):
    rows, states, edges = body["cases"], body["states"], body["successors"]
    place = body["linked"]
    start = place["start"] if place else body["start"]
    end = place["end"] if place else body["end"]
    shift = start - body["start"]
    calls = {int(k)+shift:v for k,v in body["call_lengths"].items()}
    exits = {pc+shift for pc in body["exits"]}
    no_return = {pc+shift for pc in body["noreturn"]}
    require(set(calls) == {int(k)+shift for k in body["calls"]} and no_return <= calls.keys(),
            "inconsistent call inventory")
    require(rows and rows[0][:3] == [start,"instruction",0] and states[0] == [0,[],[],[],0],
            "invalid entry state")
    require(len(rows) == len(edges) == len({tuple(row[:4]) for row in rows}),
            "missing or duplicate cases")
    require({row[2] for row in rows} == set(range(len(states))), "bad state IDs")
    seen, work, reached, wrong = set(), [0], set(), set()
    post = 0
    while work:
        j = work.pop()
        if j in seen:
            continue
        require(0 <= j < len(rows), "unknown successor")
        seen.add(j)
        pc,kind,state,parent,extent,fields = rows[j]
        require(start <= pc < end and states[state][0] <= body["depth"], "case outside frame")
        if kind == "instruction":
            reached.add(pc)
            require(parent is None and not extent, "ordinary case has call footprint")
            if pc in calls:
                require(edges[j] == [j+1] and j+1 < len(rows), "missing post-call state")
                child = rows[j+1]
                require(child[0] == pc+calls[pc] and child[3] == state and
                        child[1] == ("noreturn" if pc in no_return else "post_call"),
                        "wrong post-call identity")
            else:
                require(bool(edges[j]) == (pc not in exits), "missing successor or false exit")
        else:
            post += 1
            require(j and edges[j-1] == [j] and rows[j-1][0] in calls and
                    rows[j-1][1]=="instruction" and 32 <= extent <= states[state][0] and extent%8 == 0,
                    "unexpected call state")
            require((kind=="post_call" and len(edges[j])==1 and rows[edges[j][0]][:3]==[pc,"instruction",state])
                    or (kind=="noreturn" and not edges[j]), "invalid return state")
        if fields:
            require(fields == ["rip","rsp",*sorted(body["saves"])] and
                    states[state][0] < body["depth"] and pc not in exits, "wrong predicted fields")
            wrong.add(pc-start)
        work.extend(edges[j])
    require(len(seen)==len(rows) and exits | set(calls) <= reached, "missing case or exit")
    return wrong, post, len(reached)


def verify_row(folder, key, row, native):
    require(not row["holds"] and row["linked"] == native, "held or unlinked row")
    require(digest(folder/"inputs.json") == row["inputs_sha256"], "input receipt digest")
    inputs = json.loads((folder/"inputs.json").read_bytes())
    require(inputs["native"] == native and inputs["mode"]+"/"+inputs["probe"]==key,
            "input identity")
    if native:
        require(inputs["image"]["sha256"] == row["image_sha256"] and
                inputs["link"]["crystal_objects"] == row["objects"], "image or module count")
    saved = json.loads((folder/"result.json").read_bytes())
    require(saved == {k:v for k,v in row.items() if k!="inputs_sha256"}, "row and summary differ")
    archive = folder/"cases.json.gz"
    require(digest(archive) == row["seal"], "case seal")
    with gzip.open(archive) as src:
        report = json.load(src)
    for k in ("probe","mode","compiler","objects","image_sha256","totals","holds","defects","external_wide"):
        require(report[k] == row[k], "sealed row changed " + k)
    require(report["mode"]+"/"+report["probe"] == key and not report["external_wide"], "case identity")
    bodies = report["bodies"]
    helpers = report["helpers"]
    require(len(helpers) == row["helpers"] and len(report["helper_bounds"]) == row["bounds"]
            and set(report["helper_contracts"]) <= bodies.keys() | helpers.keys(),
            "unmapped helper")
    require(all(bool(b["linked"]) == native for b in (*bodies.values(),*helpers.values())),
            "incomplete link coverage")
    counts = Counter(bodies=len(bodies), roots=len(report["routes"]))
    for n,b in bodies.items():
        wrong,post,instructions = check_graph(b)
        defect = report["defects"].get(n,{})
        require(sorted(wrong)==defect.get("pcs",[]), "shifted prediction " + n)
        counts.update(instructions=instructions, cases=len(b["cases"]), post_calls=post,
                      kernels=int(bool(b["identity"])), exits=len(b["exits"]), calls=len(b["calls"]),
                      tables=len(b["targets"]), leaves=int(b["frame"] is None),
                      wrong_pcs=len(wrong), wrong_cases=sum(bool(r[-1]) for r in b["cases"]),
                      late=len(defect.get("late",[])))
    require(dict(counts)==report["totals"] and report["defects"].keys() <= bodies.keys(),
            "case counts or extra defect")
    return counts


def verify_matrix(folder, summary, modes, probes):
    required = {m+"/"+p for m in modes for p in probes}
    require(not summary["errors"] and set(summary["rows"]) == required, "incomplete matrix")
    totals = Counter()
    for key in sorted(required):
        row = summary["rows"][key]
        if row["mode"] in ("fp","v3"):
            require(not summary["native"] and row["mode"]+"/"+row["probe"] == key, "unexpected challenge")
            continue
        counts = verify_row(folder/key,key,row,summary["native"])
        require((counts["roots"],counts["kernels"]) == probes[row["probe"]], "probe counts")
        totals.update(counts)
    return dict(totals)
