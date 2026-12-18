"""Work oracle for the H1 pilots, sibling and FP16 addition/division chains.

Read *verified* linked proof records. Gate B work sites identify instructions
inside the body, never RVAs in a different executable. A path companion does
not supply recovery, preservation or numerical status evidence.
"""
from collections import Counter
from pathlib import Path
import sys

import iced_x86 as ix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import decode, digest, require
from numerical_vectors import _division
from public_observer import bits, select

WORK_SITES = "c7122b5451dca0026293e8ce3729a24a3210de80b1e97db4bd2198e85711e4c9"
OPS = ("FP16.to_f32", "FP16.from_f32", "FP16.dot_f32", "FP16.add", "FP16.div")
PILOTS = ("fp16_to_f32_f16c_128", "fp16_to_f32_avx512", "fp16_from_f32_avx512",
          "fp16_dot_f32_avx2_f16c_fma")
SIBLING = "fp16_dot_f32_avx2_f16c"
ROOTS = PILOTS + (SIBLING, "fp16_add_avx512fp16", "fp16_div_avx512fp16")
LIMIT = 4096


def load(root):
    raw = (root/"public/work-sites.json").read_bytes()
    require(digest(raw) == WORK_SITES, "changed Gate B work catalog")
    return decode(raw)


def _instruction(body, pc, pe):
    address = body["linked"]["start"] + pc
    raw = bytes.fromhex(dict(body["code"]).get(address, ""))
    ins = ix.Decoder(64, raw, ip=address).decode()
    require(not ins.is_invalid and ins.len == len(raw)
            and pe.read(address, len(raw), code=True) == raw, "missing linked work instruction")
    return ins, raw


def bind(work, proof, pe):
    """Resolve the closed delegation set and attach a terminal to each return."""
    mode = proof["mode"]
    image = work["baseline/H1/23/"+mode]
    bodies = {v["key"]:v for v in proof["objects"].values()}
    require(len(bodies) == len(proof["objects"]), "duplicate proof identity")
    kernels, sites = {}, {}
    queue = list(ROOTS)
    for name in queue:
        if name in kernels:
            continue
        target = image["kernels"][name]
        kernel = dict(target)
        kernels[name] = kernel
        queue.extend(target["delegates"])
        body = bodies[target["object"]]
        start = body["linked"]["start"]
        delegates = {v:k for k,v in kernel["delegates"].items()}
        tails = set()
        for i, row in enumerate(image["sites"],1):
            if row["object"] != kernel["object"]:
                continue
            ins, raw = _instruction(body,row["pc"],pe)
            phase = row["phase"]
            if i in delegates:
                dest = image["kernels"][delegates[i]]["object"]
                require(ins.near_branch_target == bodies[dest]["linked"]["start"] and
                        ((phase == "delegate-tails" and ins.is_jmp_short_or_near)
                         or (phase == "delegate-calls" and ins.is_call_near)), "delegation destination")
                if phase == "delegate-tails":
                    tails.add(ins.ip)
            elif ins.is_call_near:
                require(phase=="scalar" and row["instruction"].startswith("call "), "scalar helper")
            else:
                require(str(ins) == row["instruction"], "changed work site")
            sites[i] = dict(name=name,pc=row["pc"],phase=phase,raw=raw.hex(),rva=ins.ip)
        returns = set(body["exits"]) - tails
        require(tails <= set(body["exits"]) and len(returns) == 1, "ambiguous kernel exit")
        address, = returns
        ins, raw = _instruction(body,address-start,pe)
        require(ins.mnemonic == ix.Mnemonic.RET, "unexpected terminal")
        i = len(image["sites"])+len(kernels)
        kernel["return"] = i
        sites[i] = dict(name=name,pc=address-start,phase="return",raw=raw.hex(),rva=address)
    require(len({v["rva"] for v in sites.values()}) == len(sites), "ambiguous machine marker")
    return dict(mode=mode,source_image=proof["image"],kernels=kernels,sites=sites)


def _target(base, rem, word):
    if rem >= 8 and word & bits("F16C AVX2") == bits("F16C AVX2"):
        return base+"_avx2_f16c"
    if base in ("fp16_add","fp16_div") and rem >= 4 and word & bits("F16C SSE2") == bits("F16C SSE2"):
        return base+"_f16c_128"


def predict(bound, routes, word, op, backend, n, data):
    """Use physical word after masking, positive disjoint input and Gate B thresholds."""
    require(type(n) is int and 0<n<=1119 and op in OPS, "unsupported path case")
    require(len(data)==n*(2 if op=="FP16.to_f32" else 4), "path operand extent")
    suffix = select(routes, op, backend, n, word)
    base = op.lower().replace(".","_")
    key = base+"_"+suffix
    require(key in ROOTS, "unassigned or ineligible root")
    events, returns, visited = [], [], set()
    while True:
        require(key not in visited, "cyclic transfer")
        visited.add(key)
        kernel = bound["kernels"][key]
        events.append(kernel["entry"])
        blocks, rem = divmod(n,kernel["width"])
        if kernel["threshold"] and n >= kernel["threshold"]:
            four, blocks = divmod(blocks,4)
            events.extend([kernel["four"]]*four)
        if key == "fp16_div_avx512fp16":
            for choice in _division(n,data):
                events.extend((kernel["one"],kernel[choice]))
        else:
            events.extend([kernel["one"]]*blocks)
        dest = _target(base,rem,word) if op != "FP16.dot_f32" else None
        if dest:
            require(dest in kernel["delegates"], "unproved path destination")
            site = kernel["delegates"][dest]
            events.append(site)
            if bound["sites"][site]["phase"] == "delegate-calls":
                returns.append(kernel["return"])
            key,n = dest,rem
            continue
        if "generated" in kernel:
            width,site = kernel["generated"]
            generated,rem = divmod(rem,width)
            events.extend([site]*generated)
        events.extend([kernel["residual"]]*rem)
        events.append(kernel["return"])
        events.extend(reversed(returns))
        break
    require(len(events)<=LIMIT and all(i in bound["sites"] for i in events), "event plan extent")
    return suffix,events


def check_events(actual, counts, expected):
    require(type(actual) is list and 0<len(actual)<=LIMIT and
            all(type(i) is int and i>0 for i in actual), "path event extent")
    require(type(counts) is dict and all(type(v) is int for v in counts.values())
            and counts == {str(i):n for i,n in Counter(actual).items()}, "path event counts")
    require(actual == expected, "ordered path events")
