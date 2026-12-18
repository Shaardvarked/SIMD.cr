"""Reconcile the frozen H1 schedule without editing its keys or admitting a synthetic CPU."""
from collections import Counter, defaultdict
import baseline_abi
import live_image
import public_observer
import public_process
from inventory import digest, encode, require


def _names(word):
    return {k.lower() for i,k in enumerate(live_image.FLAGS) if word & (1 << i)}


def eligibility(case, words):
    raw, active = map(_names, words[case["mask"]])
    missing = set(case["needs"])-active
    missing.update("hardware-"+k for k in set(case["hardware"])-raw)
    missing.update("without-"+k for k in set(case["without"]) & active)
    return sorted(missing)


def entry_contracts(routes):
    return {op.lower().replace(".", "_")+"_"+suffix:
            (op, suffix, _names(required) | {"sse2"})
            for op, rows in routes["routes"].items() for suffix, _, _, required in rows}


def contract(row, entries):
    """CPU predicates for entry and the additional positive and negative path predicates."""
    target = row["key"][4]
    op, route, needs = entries[target]
    declared = set(row["needs"])
    # The frozen numerical table omits the x64 SSE2 floor where implicit.
    require(row["route"] == route and needs <= declared | {"sse2"}, "entry prerequisites "+target)
    delegate = row["coordinates"].get("delegate")
    if delegate:
        require(entries[delegate][0] == op and entries[delegate][2] <= declared,
                "delegated prerequisites "+target)
    require(not set(row["without"]) & (declared | needs), "incompatible path predicates")
    return dict(entry=sorted(needs), path=sorted(declared-needs), without=row["without"])


def validate(scopes, table, cpu):
    """Check the executable entry contract independently of the frozen assignment fields."""
    words = {m:live_image.features(cpu,m) for m in live_image.MASKS}
    entries = entry_contracts(table)
    for scope in scopes.values():
        for row in scope.values():
            if row["route"] in ("","scalar","matrix"):
                continue
            spec = contract(row,entries)
            if not eligibility(row, words):
                word = words[row["mask"]][1]
                require(set(spec["entry"]) <= _names(word), "unsupported live entry")
                coord = row["coordinates"]
                if "backend" in coord and "n" in coord:
                    op = entries[row["key"][4]][0]
                    route = public_observer.select(table,op,coord["backend"],coord["n"],word)
                    require(route == row["route"], "public entry route "+str(row["key"]))


def _counterparts(scope, data):
    """Pair equivalent short-tail descriptors but never transfer the missing host's observation."""
    ordinary = {(row["key"][4],row["key"][7]): (uid,row) for uid,row in scope.items()
                if row["key"][5:7] == ["ordinary","direct_abi"]}
    host = data["case_fields"].index("host")
    for uid, row in scope.items():
        if row["key"][5:7] != ["hardware-without-fma","direct_abi"]:
            continue
        target = row["key"][4]
        desc = row["coordinates"]
        require(target=="bf16_fma_avx512bf16" and row["without"] == ["fma"], "unreviewed BF16 path")
        if desc["delegate"] == "bf16_fma_avx2":
            continue
        twin, ref = ordinary[target,row["key"][7]]
        other = ref["coordinates"]
        require(row["mask"] == ref["mask"] and row["count"] == ref["count"] and
                row["needs"] == ref["needs"] and not ref["without"] and
                {**desc,"indices":other["indices"]} == other, "different short-tail inputs")
        cases = data["targets"][desc["object"]]["cases"]
        for i,j in zip(desc["indices"],other["indices"],strict=True):
            a,b = cases[i],cases[j]
            require(a[host] == "hardware-without-fma" and b[host] == "ordinary"
                    and a[:host]+a[host+1:] == b[:host]+b[host+1:], "different short-tail descriptors")
        yield uid, twin


def _intervals(table, cpus):
    """Use real masks for observations. The full model supplies missing route expectations only."""
    segments = {slot:public_process._intervals(table, cpu) for slot,cpu in cpus.items()}
    # Index the effective words once. Simulated suffixes below never own rows.
    effective = {mask:[live_image.features(cpu,mask)[1] for cpu in cpus.values()]
                 for mask in live_image.MASKS}
    groups = {}
    for mask in live_image.MASKS:
        for guards in (False,True):
            candidates = {slot:rows[mask,guards] for slot,rows in segments.items()}
            sizes = public_observer.lengths()[int(guards):]
            samples = []
            missing = Counter()
            for column in zip(*candidates.values(),strict=True):
                op,tier,lo,hi,_ = column[0]
                require(all(x[:4] == (op,tier,lo,hi) for x in column), "incompatible route intervals")
                owners = defaultdict(list)
                for slot,(_,_,_,_,suffix) in zip(candidates,column,strict=True):
                    if not guards or suffix!="reject":
                        owners[suffix].append(slot)
                # Test the effect of adding each absent extension while retaining
                # all other *effective* bits and respecting the mask cascade.
                potential = set(owners)
                disabled = set(mask.split(",")) if mask else set()
                for word in effective[mask]:
                    if word & public_observer.bits("AVX512"):
                        for extra in ("AVX512FP16","AVX512BF16"):
                            if extra.lower() not in disabled:
                                extension = word | public_observer.bits(extra)
                                route = public_observer.select(table,op,tier,sizes[lo],extension)
                                if not guards or route != "reject":
                                    potential.add(route)
                for suffix in sorted(potential):
                    count = 2 if suffix.startswith("avx2") else 1
                    if len(owners[suffix]) < count:
                        missing[suffix] += 1
                    samples.append([op,tier,lo,hi,suffix,count,owners[suffix]])
            groups[mask,guards] = dict(lengths=sizes, intervals=samples, deficits=dict(missing),
                bindings={slot:segment for slot,segment in candidates.items()})
    return groups


def contributors(coverage, order):
    """Only the first required distinct seats per route advance its quota."""
    return {slot for group in coverage["groups"].values()
            for *_, quota, owners in group["intervals"]
            for slot in sorted(owners,key=order)[:quota]}


def reconcile(gate_b, expected, rows, tickets):
    """Join interval summaries, CPU availability and proof obligations after complete lane replay."""
    scopes = defaultdict(dict)
    for uid,row in expected.items():
        scopes[row['key'][2]][uid] = row
    _, table = public_process._frozen(gate_b)
    cpus = {slot:tickets[slot]["inventory"]["cpu"] for slot in rows}
    groups = _intervals(table,cpus)
    coverage, mapping, counterparts, fallback = {}, {}, {}, {}
    for mode, scope in scopes.items():
        data = baseline_abi.inputs(gate_b,mode)
        counterparts.update(_counterparts(scope,data))
        for uid, row in scope.items():
            if row["hosts"] == "per dispatch interval":
                guard = row["key"][5].startswith("guard-")
                group = groups[row["mask"],guard]
                key = (row["mask"] or "unset")+("/guard" if guard else "/matrix")
                mapping[uid] = key
                if key not in coverage:
                    coverage[key] = {k:v for k,v in group.items() if k!="bindings"}
                for slot,lane in rows.items():
                    seen = lane["diagnostics"]["intervals"][uid]
                    signature = digest(encode([row["expected"],group["bindings"][slot]])[:-1])
                    require(seen["route"] == signature, "wrong interval signature")
            if row["without"] == ["fma"] and row["key"][4] == "bf16_fma_avx512bf16":
                fallback[uid] = {s:r["held_host_cap"].get(uid,[]) for s,r in rows.items()}
    return dict(groups=coverage,interval_keys=mapping, equivalent_descriptors=counterparts,
                bf16_without_fma=fallback, qualification_credit=False,
                evidence="Matrix disposition and trace, guard totals only. Internal paths remain held.")
