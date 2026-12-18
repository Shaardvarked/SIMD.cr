"""Offline comparison of H1 ordinary, startup and observer PE images.

Run after authenticated baseline replay. This check consumes its rederived
seals, never executes archive bytes and cannot grant execution credit.
"""
from collections import Counter
from dataclasses import replace
import gzip
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import correspondence_graph as graph
from image_reloc import check_relocations
from inventory import decode, digest, encode, require
from layout import Image, MODES, TARGETS


def _bodies(image, proof, helpers):
    names, bodies = {}, {}
    for name, record in proof["objects"].items():
        linked = record["linked"]
        start,end = linked["start"],linked["end"]
        require(start not in names, "ambiguous source body")
        body = graph.decode(image,start,end)
        require(body.unwind.hex() == record["unwind"], "source unwind disagreement")
        names[start], bodies[start] = name,body
    require(TARGETS <= set(names.values()), "incomplete H1 source")
    if helpers is not None:
        graph.initializers(image,proof,names,bodies,helpers)
    return names, bodies


def _pair_sites(source, candidate):
    require(source.signature == candidate.signature, "different code or unwind")
    for a,b in zip(source.sites,candidate.sites,strict=True):
        require((a.offset,a.kind,a.width)==(b.offset,b.kind,b.width), "different operand site")
        yield a,b


def _binding(forward, reverse, src, dest):
    require(forward.setdefault(src,dest)==dest and reverse.setdefault(dest,src)==src,
            "inconsistent linked identity")


def _external(image, original, expected, actual, frames, role, mode):
    """Compare the landing body. Its own dependencies are outside this proof."""
    at = actual
    if expected.unwind:
        require(at in image.frames, "external target is not a function entry")
        end = image.frames[at][0]
    else:
        require(graph.leaf(image,frames,at,len(expected.code)), "external leaf landing")
        end = at+len(expected.code)
    body = graph.decode(image,at,end)
    code = expected.code
    if role in graph.CLASS_IDS and mode=="S3":
        # Unoptimized conversion helpers store a class ID in a stack local.
        # Keep these consumers held for type review, including the error
        # allocation that stores the exception class in [rdi].
        if len(code) in (31,32,33):
            for old,new in graph.CLASS_IDS[role].items():
                prefix = bytes.fromhex("c744240c")
                before = prefix+old.to_bytes(4,"little")
                if code.count(before)==1:
                    code = code.replace(before,prefix+new.to_bytes(4,"little"))
                    break
        if len(code)==81 and code[45:51]==bytes.fromhex("c70725000000"):
            changed = {"public":0x28, "values":0x26}[role]
            code = code[:47]+bytes([changed])+code[48:]
    require((code,expected.unwind)==body.signature,
            f"external target differs at {original:#x} in {role}/{mode}")
    return body, "external" if code==expected.code else "class_id"


def _census(names, ordinary, mapped, incoming, *, fused=()):
    """Retain each caller's entire sequence, even across operation boundaries.

    LLVM 23 S1/S2 inline a group of FP16 wrappers into one observer.
    Their first choices are interleaved with the previous operation's
    two fallbacks. This layout constraint detects drift. It cannot prove
    execution of a particular selector, so inlined roots stay held.
    """
    kernels = {s:n for s,n in names.items() if n in TARGETS and not n.startswith("probe_")}
    def group(calls, targets):
        result = Counter()
        for entries in calls.values():
            seq = tuple(targets[dst] for _,dst in sorted(entries) if dst in targets)
            if seq:
                result[seq] += 1
        return result
    expected = group({s:[(i.offset,i.target) for i in v.sites if i.kind!="data"]
                      for s,v in ordinary.items()},kernels)
    if fused:
        sequence, pending = [], ()
        for method in fused:
            prefix = "::fp16_"+method+"_"
            options = [seq for seq,n in expected.items() if n and len(seq)==3
                       and all(prefix in name for name in seq)]
            require(len(options)==1,"ambiguous inlined wrapper sequence")
            seq, = options
            expected[seq] -= 1
            sequence.extend((seq[0],*pending))
            pending = seq[1:]
        expected[tuple(sequence)+pending] += 1
    observed = group(incoming,{mapped[s].start:n for s,n in kernels.items()})
    require(observed == expected, "different inbound kernel calls")
    return sum(len(key)*n for key,n in observed.items())


def _references(original, proof):
    literals, external, boundaries = {}, {}, {}
    names, ordinary = _bodies(original,proof,external)
    for start,kind,data in proof["live"]:
        if kind=="literal":
            value = bytes.fromhex(data)
            require(original.read(start,len(value))==value, "ordinary literal")
            literals[start] = value
        if kind=="code" and start not in names:
            external[start] = graph.decode(original,start,start+len(data)//2)
    for s,n in names.items():
        boundaries[s] = {ip for ip,_ in proof["objects"][n]["code"]} if n in proof["objects"] else set()
    return names,ordinary,literals,external,boundaries


def _options(image, mode, role, startup, names, ordinary):
    hold = set()
    options = {}
    incoming = {}
    if startup is not None:
        separate = any(n.endswith(":const_init") for n in names.values())
        other, fixed = _bodies(image,startup,{} if separate else None)
        anchors = {name:s for s,name in other.items()}
        require(set(anchors)==set(names.values()), "different startup inventory")
        for s,name in names.items():
            t = anchors[name]
            options[s] = {t:fixed[t]}
    else:
        if mode == "S3":
            # Dispatch sink class ID, inlined only in this particular leaf.
            at, = (s for s,n in names.items() if n=="*SIMD::CPU::trace?:Bool")
            body = ordinary[at]
            require(body.code[12:17] == bytes.fromhex("b87d030000"), "trace class reference")
            revised = graph.CLASS_IDS[role][0x37d].to_bytes(4,"little")
            ordinary[at] = replace(body,code=body.code[:13]+revised+body.code[17:])
            hold.add("observer-specific Crystal class IDs")
        index, incoming = graph.catalog(image,ordinary)
        for s,name in names.items():
            if name.startswith("probe_") or (mode in ("S1","S2") and "_traced<" in name):
                hold.add("observer-specific probe roots")
                if "_traced<" in name:
                    hold.add("inlined dispatch and traced wrapper correspondence")
                continue
            options[s] = dict(index[ordinary[s].signature])
            require(options[s], f"missing {role}/{mode} body {name}")
    return options,hold,incoming


def _resolve(options, ordinary, literals, boundaries, image, role, mode):
    # Reject candidates with a wrong literal or table before solving for
    # duplicate wrapper signatures. Relative operands are always re-read.
    for s, choices in options.items():
        for t, body in list(choices.items()):
            try:
                for a,b in _pair_sites(ordinary[s],body):
                    if a.kind == "data":
                        graph.check_site(image,a,b,literals,boundaries[s],s,t,role,mode)
            except ValueError:
                if len(choices)==1:
                    raise
                del choices[t]
    return graph.constrain(options,ordinary)


def _compare(original, proof, image, mode, role, startup=None):
    names,ordinary,literals,external,boundaries = _references(original,proof)
    options,hold,incoming = _options(image,mode,role,startup,names,ordinary)
    mapped = _resolve(options,ordinary,literals,boundaries,image,role,mode)
    if startup is None and any(not v.unwind for v in mapped.values()):
        hold.add("unsymbolized leaf boundaries")
    if not any(n.endswith(":const_init") for n in names.values()):
        hold.add("inlined table initializer semantics")
    end = 0
    for body in sorted(mapped.values(),key=lambda b:b.start):
        require(body.start>=end, "overlapping observer bodies")
        end = body.start+len(body.code)
    unresolved = [names[s] for s in options if s not in mapped]
    if unresolved:
        hold.add("ambiguous auxiliary or wrapper bodies")
    for s,name in names.items():
        if "::HalfFloatDetail::" in name or ":backend<" in name or ("_traced<" in name and s in options):
            require(s in mapped, f"unresolved {role}/{mode} body {name}")
    counts = Counter()
    if startup is None:
        fused = ()
        if mode in ("S1","S2"):
            fused = ("to_f32","from_f32","dot_f32","l2_squared_f32")
            if role == "values":
                fused += ("add",)
        counts["incoming_kernel_sites"] = _census(names,ordinary,mapped,incoming,fused=fused)
    frames = sorted(image.frames)
    fields, reverse, data, alias = {}, {}, {}, {}
    ranges, checked = [], []
    for s, body in sorted(mapped.items()):
        _binding(fields,reverse,s,body.start)
        ranges.extend(graph.code_ranges(image,body))
        counts["framed" if body.unwind else "leaf"] += 1
        name = names[s]
        if name.endswith(":const_init"):
            counts["initializer"] += 1
        elif "::HalfFloatDetail::" in name:
            counts["framed_detail" if body.unwind else "leaf_detail"] += 1
        elif ":backend<" in name or "_traced<" in name:
            counts["dispatch_bodies"] += 1
        for a,b in _pair_sites(ordinary[s],body):
            if a.kind=="data":
                kind = graph.check_site(image,a,b,literals,boundaries[s],s,body.start,role,mode)
                if kind=="mutable":
                    _binding(data,alias,a.target,b.target)
                    hold.add("live writable state")
                else:
                    ranges.append((b.target,kind,len(literals[a.target])))
            else:
                _binding(fields,reverse,a.target,b.target)
                if a.target in mapped:
                    require(mapped[a.target].start==b.target, "wrong callee")
                    kind = "internal"
                    if "::HalfFloatDetail::" in name and "::HalfFloatDetail::" in names[a.target]:
                        counts["detail_to_detail"] += 1
                elif a.target in external:
                    callee,kind = _external(image,a.target,external[a.target],b.target,frames,role,mode)
                    ranges.extend(graph.code_ranges(image,callee))
                    hold.add("external callee dependencies")
                else:
                    require(a.target in options and b.target in options[a.target],
                            "unknown linked callee")
                    kind = "ambiguous"
            if kind=="class_id":
                hold.add("observer-specific Crystal class IDs")
            counts[kind] += 1
            checked.append((name,a.offset,a.kind,b.target,kind))
    entries = {names[s]:v.start for s,v in mapped.items()}
    tables = graph.tables(image,proof,entries,data,ranges,startup)
    check_relocations(image,ranges)
    return dict(counts=dict(counts), held=sorted(hold), ambiguous=sorted(unresolved),
                sites=digest(encode(checked)), entries=entries, tables=tables)


def verify(root, *, plan=None, products=""):
    """Compare an authenticated lane or its prelaunch builds against sealed predictions."""
    read = root.read if isinstance(root,ZipFile) else lambda key:(root/key).read_bytes()
    if plan is None:
        plan = decode(read("preflight.json"))
    images = {}
    with TemporaryDirectory(prefix="w4-pe-") as tmp:
        def load(name, expected):
            raw = read(name)
            require(digest(raw)==expected, "image differs from preflight")
            path = Path(tmp)/"image.bin"
            path.write_bytes(raw)
            return Image(path)
        for mode in MODES:
            seals = plan["images"]["modes"][mode]
            pair = {}
            for role in ("ordinary","startup"):
                raw = gzip.decompress(read(f"sealed/{mode}/{role}.json.gz"))
                require(digest(raw)==seals["predictions"][role], "unreviewed image prediction")
                proof = decode(raw)
                require(proof["mode"]==mode and proof["role"]==role, "wrong reference")
                pair[role] = load(f"controls/layouts/{role}/{mode}/probe.exe",proof["image"]),proof
            ordinary,proof = pair["ordinary"]
            startup,receipt = pair["startup"]
            images[mode] = {"startup":_compare(ordinary,proof,startup,mode,"startup",receipt)}
            for role,label in (("public","public_images"),("values","value_images")):
                folder = f"{products}/{role}" if products else f"{role}/layouts"
                image = load(f"{folder}/{mode}/public.exe",plan[label][mode])
                images[mode][role] = _compare(ordinary,proof,image,mode,role)
    return dict(images=images,qualification_credit=False,complete=False)
