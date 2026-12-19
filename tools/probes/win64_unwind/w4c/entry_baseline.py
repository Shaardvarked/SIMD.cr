"""Prospective H1 entry. Seal linked states before launch and replay original bytes.

This component accounts for ABI and W4N2 targets and the supporting Gate B
rows. The path and strict pre-trace observers have separate schedules.
"""
from collections import Counter
import re

import baseline_plan
import baseline_evidence
import baseline_inputs
import baseline_observe
import baseline_results
import baseline_static_fixture
import correspondence
import cpu
import entry_scope
import entry_public
from inventory import LANES, decode, digest, encode, require
import path_plan
from prerequisites import COMMON
import public_observer
import public_process
import value_process

INPUT = baseline_inputs.PATH
MODES = public_process.MODES
EXCLUSION = "unexecuted edges require separate proof"


def _held(rows, host):
    """Unsupported VDP controls are the only permitted hardware hold."""
    cpu.validate(host)
    flags = set(host["features"])
    require(set(COMMON) <= flags, "ineligible entry CPU")
    return {uid:["avx512bf16"] for uid,row in rows.items()
            if row["key"][5] == "vdp" and "avx512bf16" not in flags}


def seal(root, layouts, record, original, images, *, replay, scopes=None, fixture=baseline_static_fixture.PATH):
    """Derive all state vectors from the verified ordinary and startup products."""
    if scopes is None:
        scopes = entry_scope.scopes()
    assignment = baseline_plan.assign(scopes,record,original)
    for mode, scope in scopes.items():
        require(_held(scope,record["cpu"]) == assignment["modes"][mode]["held_host_cap"],
                "missing eligible H1 assignment")
    folder = root/"sealed"
    predictions = baseline_plan.seal(folder,root/"controls/layouts",layouts,fixture,
                                     INPUT,scopes,assignment,replay=replay)
    plan = baseline_plan.preflight(folder,predictions,INPUT,scopes,assignment,record,targeted=True)
    for mode in MODES:
        direct = {uid for uid,row in scopes[mode].items() if row["key"][6] == "direct_abi"}
        require({child["key"] for child in plan["programs"][mode] if child["phase"] == 4} == direct,
                "entry ABI launch set")
    products = "images/observers"
    reviewed = public_process.review_builds(root/products)
    for label, family in (("public_images","public"),("value_images","values")):
        require(reviewed[label] == {m:images[family+"/"+m] for m in MODES},
                "entry observer differs from commissioned image")
    plan.update(assignment=assignment,**reviewed)
    plan["correspondence"] = correspondence.verify(root,plan=plan,products=products)
    # Canonical ordering also fixes physical launch order after a JSON round trip.
    return decode(encode(plan))


def _exits(body, wrong):
    """Join each wrong CSV case to its cleanup and terminal offset in the sealed CFG."""
    base = body["linked"]["start"]
    sites = {}
    for index, *_ in wrong:
        visited = set()
        state, cleanup = index, None
        while True:
            require(state not in visited and 0 <= state < len(body["cases"]), "invalid recovery edge")
            visited.add(state)
            pc = body["cases"][state][0]
            if pc in body["late"]:
                require(cleanup is None, "multiple late cleanups on one exit")
                cleanup = pc
            edges = body["successors"][state]
            if not edges:
                require(pc in body["exits"] and cleanup is not None, "unexplained recovery failure")
                sites.setdefault((cleanup-base,pc-base),[]).append(index)
                break
            require(len(edges) == 1, "ambiguous recovery exit")
            state, = edges
    return [[site,exit_pc,ids] for (site,exit_pc),ids in sorted(sites.items())]


class _Recovery:
    """Count checked requests, including all-save probes, apart from leaf simulation."""

    def __init__(self):
        self.counts = {m:Counter() for m in MODES}
        self.pilots = {m:{} for m in MODES}
        self.affected = {m:{} for m in MODES}

    def body(self, mode, name, body, wrong):
        count = self.counts[mode]
        framed = bool(body["linked"]["unwind"])
        require(framed or not (body["saves"] or wrong), "unframed recovery failure")
        count["framed" if framed else "simulated"] += len(body["cases"])
        count.update(perturbations=int(bool(body["saves"])), bodies=1, wrong_states=len(wrong),
                     wrong_pcs=len({case[1] for case in wrong}), late=len(body["late"]))
        exits = _exits(body,wrong)
        if exits:
            self.affected[mode][name] = exits
        target = name.partition("<")[0].removeprefix("*SIMD::HalfFloatDetail::")
        if target in path_plan.PILOTS:
            base = body["linked"]["start"]
            require(target not in self.pilots[mode] and
                    [base+site for site,_,_ in exits] == body["late"],
                    "pilot recovery does not reproduce the affected shape")
            self.pilots[mode][target] = dict(exits=[pc-base for pc in body["exits"]],
                late=[pc-base for pc in body["late"]],wrong_states=len(wrong))

    def finish(self, modes, *, edited=False):
        for mode, counts in self.counts.items():
            counts["os_requests"] = counts["framed"]+counts["perturbations"]
            require(self.pilots[mode].keys() == set(path_plan.PILOTS) and
                    counts["os_requests"]+counts["simulated"] == modes[mode]["rows"] and
                    counts["wrong_states"] == modes[mode]["wrong"], "incomplete native recovery")
        for target in path_plan.PILOTS:
            if edited:
                require(all(not p[target]["wrong_states"] and not p[target]["late"]
                            for p in self.pilots.values()), "uncorrected pilot "+target)
            else:
                require(any(p[target]["wrong_states"] for p in self.pilots.values()),
                        "no native reproduction for "+target)
        return dict(counts=self.counts,pilots=self.pilots,affected=self.affected)


class _Evidence(baseline_evidence.Evidence):
    """Keep the full public matrix and stderr checks apart from the 4,140 assigned IDs."""

    def __init__(self, scopes, host):
        super().__init__(scopes,host)
        self.extra = {}
        self.matrix = {}
        self.segments = None

    def public(self, mode, spec, result, content, table):
        if spec["kind"] not in ("matrix","stderr"):
            return super().public(mode,spec,result,content,table)
        uid, = spec["expected"]
        require(uid not in self.extra and uid not in self.scopes[mode], "duplicate additional public row")
        route = spec["expected"][uid]
        if spec["kind"] == "stderr":
            route = public_observer.select(table,"FP16.add","Auto",44,result["live"])
            content = result["stderr"]
        raw = content.encode("ascii")
        output = digest(raw)
        if spec["kind"]=="matrix" and output not in self.matrix:
            if self.segments is None:
                self.segments = public_process._intervals(table,self.cpu)
            self.matrix[output] = entry_public.matrix_hashes(raw,self.segments[spec["mask"],False])
        self.extra[uid] = dict(route=route,records=result["records"],output=output)


def _children(root, plan, record, challenge, stage, pids, evidence, direct):
    collect = stage is not None
    def nonce(label):
        return digest(encode([challenge,label]))

    out = root/"baseline"
    if collect:
        out.mkdir()
        runtime = stage/"runtime"
        require({p.name:digest(p.read_bytes()) for p in runtime.iterdir()} == plan["public"]["runtime"],
                "unreviewed startup runtime")
    replies = baseline_observe.observe(out/"observations",root/"sealed",plan,INPUT,
        baseline_plan.manifest(INPUT),plan["assignment"],host_mask=direct["mask"],
        layouts=root/"controls/layouts",runtime=runtime if collect else None,
        diagnostics=evidence,challenge=nonce("startup"),pids=pids)
    public = dict(images=plan["public_images"],assignment=digest(encode(plan["public"])))
    approval = dict(prepared=str(stage/"public") if collect else None,
                    assignment=public["assignment"],seal=digest(encode(public)))
    run = public_process.collect if collect else public_process.replay
    run(out/"public",INPUT,record,approval,diagnostics=evidence,challenge=nonce("public"),pids=pids)
    values = dict(images=plan["value_images"],assignment=digest(encode(value_process.assignment_for(plan)[0])))
    value_process.run(out/"values",plan,INPUT,values,prepared=stage/"values" if collect else None,
                      diagnostics=evidence.numerical,challenge=nonce("values"),pids=pids,scopes=evidence.scopes)
    return replies


def _account(evidence, assignment, modes, direct, rows):
    # finish consumes its diagnostics. Preserve the original W4N2 evidence for
    # exact comparison with the separately observed W4N3 stream.
    numerical = {u:dict(v) for u,v in evidence.numerical.items() if rows[u]["key"][6]=="numerical"}
    result = evidence.finish(assignment,modes,direct)
    held = {uid:reason for part in assignment["modes"].values()
            for uid,reason in part["held_host_cap"].items()}
    for uid,row in rows.items():
        kind = baseline_evidence.classification(row)
        if kind == "checked":
            # These IDs bind the entire per-mode vectors validated by recovery_plan
            # and check_response. The case groups below also commit both actual seeds.
            result["values"][uid] = row["expected"]
        elif kind == "exclusions":
            held[uid] = [EXCLUSION]
    standalone = dict(challenge=direct["challenge"],stream=direct["process"]["result"])
    return dict(result,cpu=evidence.cpu,held=held,public_extra=evidence.extra,numerical=numerical,
                standalone=standalone,matrix=evidence.matrix)


def observe(root, plan, record, challenge, *, stage=None, pids=None, scopes=None, edited=False):
    """Use a private prepared stage only on Windows. Replay never launches executables."""
    require(re.fullmatch("[0-9a-f]{64}",challenge) and
            (root/"sealed/assignment.json").read_bytes() == encode(plan["assignment"]) and
            plan["assignment"]["inventory"] == digest(encode(record)), "unbound entry launch")
    if scopes is None:
        scopes = entry_scope.scopes()
    evidence = _Evidence(scopes,record["cpu"])
    direct = decode((root/"controls/fixtures.json").read_bytes())["direct"]
    replies = _children(root,plan,record,challenge,stage,{} if pids is None else pids,evidence,direct)
    rows = {u:r for scope in scopes.values() for u,r in scope.items()}
    result = _account(evidence,plan["assignment"],plan["images"]["modes"],direct,rows)
    out = root/"baseline"
    recovery = _Recovery()
    tables = baseline_results.write(out,root,plan["assignment"],scopes,result["values"],preflight=plan,
        observations=out/"observations",replay=stage is None,on_vector=recovery.body)
    require(not out.is_symlink() and all(not p.is_symlink() for p in out.iterdir()) and
            {p.name for p in out.iterdir()} == tables.keys()|{"observations","public","values"},
            "unexpected baseline evidence")
    result.update(recovery=recovery.finish(replies["modes"],edited=edited),tables=tables,launches=replies)
    _validate(result,rows)
    return result


def _validate(result, rows):
    """An entry result is built in memory after replay, never read as a producer assertion."""
    required = {u for u,r in rows.items() if r["key"][6] not in ("public","witness")}
    held = _held(rows,result["cpu"])
    held.update({u:[EXCLUSION] for u,r in rows.items() if r["key"][5]=="exclusions"})
    numerical = {u for u,r in rows.items() if r["key"][6]=="numerical"}
    vdp = {u for u,r in rows.items() if r["key"][5]=="vdp" and u not in held}
    require(result["held"] == held and result["qualification_credit"] is False and
            result["values"].keys() == required-held.keys()-result["intervals"].keys() and
            result["numerical"].keys() == numerical and result["vdp"].keys() == vdp and
            result["statuses"].keys() == numerical | vdp, "incomplete baseline IDs")

    for uid, observation in result["numerical"].items():
        state = dict(observation)
        flags = [state.pop("delegation"),state.pop("status")]
        require(state["calls"] == rows[uid]["count"] == state["flag_checks"] and
                flags == result["statuses"][uid] and
                digest(encode([rows[uid]["expected"],state])) == result["values"][uid],
                "inconsistent numerical evidence")
    for uid, calibration in result["vdp"].items():
        require(all(result["cpu"][k] == calibration[k] for k in ("vendor","signature")),
                "VDP host identity")
    require(len({v["hypothesis"] for v in result["vdp"].values()}) <= 1,
            "inconsistent VDP calibration across modes")
    require(sum(rows[u]["count"] for u in numerical|vdp) == result["status_checks"],
            "missing numerical observations")
    return entry_public.check(rows,result)


def compare(results, *, scopes=None):
    """Check the two complete replays before comparing any common occurrences."""
    require(results.keys() == set(LANES), "entry requires both producers")
    if scopes is None:
        scopes = entry_scope.scopes()
    rows = {uid:row for scope in scopes.values() for uid,row in scope.items()}
    public = [_validate(results[lane],rows) for lane in LANES]
    a,b = (results[lane] for lane in LANES)
    require(a["launches"]["seal"] != b["launches"]["seal"], "shared baseline challenge")
    for key in ("challenge","stream"):
        require(a["standalone"][key]!=b["standalone"][key],"reused standalone "+key)
    require(a["recovery"] == b["recovery"], "recovery disagreement")
    require(a["numerical"] == b["numerical"], "W4N2 disagreement")
    common = a["values"].keys() & b["values"].keys()
    compared = 0
    for uid in common:
        if uid in a["vdp"]:
            # VDP hypotheses are scoped to a vendor and signature.
            if any(a["cpu"][k] != b["cpu"][k] for k in ("vendor","signature")):
                continue
            require(a["vdp"][uid] == b["vdp"][uid], "VDP calibration disagreement")
        require(a["values"][uid] == b["values"][uid] and
                a["statuses"].get(uid) == b["statuses"].get(uid), "baseline disagreement "+uid)
        compared += 1
    matched = Counter()
    for key in ("intervals","public_extra"):
        for uid, left in a[key].items():
            right = b[key][uid]
            if left["route"] == right["route"]:
                require(left == right, "same-route public disagreement "+uid)
                matched[key] += 1
    return dict(compared=compared, common_public=dict(matched),public_overlap=entry_public.compare(*public),
                recovery=a["recovery"],
                numerical_calls=sum(item["calls"] for item in a["numerical"].values()),
                held={lane:result["held"] for lane,result in results.items()},
                qualification_credit=False)
