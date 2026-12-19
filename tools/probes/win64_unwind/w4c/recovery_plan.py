"""Derive and seal complete image-specific W1C00001 inputs before any observation."""
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
import gzip
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent/"w4b")]
import calibration
import baseline_static_fixture as fixture
import layout
import pair_static_fixture
import positions
import production
from inventory import decode, digest, encode, require
from image_reloc import check_relocations
from recovery_wire import check_packet, wire
from w1a_live import startup
from w1a_map import unwind_record
from w1c_frames import Batch, FIELDS, mask, save_offsets


def _area(body, index):
    """Only the post-call state gets poisoned. Both rows must reserve the same room."""
    _, kind, sid, _, size, _ = body["cases"][index]
    require(type(size) is int, "call extent")
    if kind != "instruction":
        require(kind in ("post_call", "noreturn") and size >= 32 and size % 8 == 0, "post-call extent")
        return size
    require(not size, "pre-call overwrite")
    edges = body["successors"][index]
    after = [body["cases"][i] for i in edges if body["cases"][i][1] != "instruction"]
    if not after:
        return 0
    require(len(edges) == 1 and after[0][3] == sid, "post-call predecessor")
    return after[0][4]


def requests(predictions, seal):
    """Construct the wire order from semantic states, including clean and cold cases."""
    batch = Batch(seal)
    for name, b in sorted(predictions.items()):
        loc = b["linked"]
        meta = unwind_record(bytes.fromhex(b["unwind"]))[1] if b["unwind"] else None
        offsets = save_offsets(dict(frame=meta, saves=b["saves"]))
        require(offsets == b["save_offsets"] and (meta["prologue"] if meta else 0) == b["prologue"],
                "linked save timing")
        challenged = False
        for i, (pc, kind, sid, parent, extent, wrong) in enumerate(b["cases"]):
            depth, dirty, *_ = b["states"][sid]
            slots = {r:-s for r,s in b["saves"].items() if offsets[r] <= pc-loc["start"] and -s <= depth}
            room = _area(b, i)
            require(room <= depth and all(d+room <= depth for d in slots.values()),
                    "outgoing area overlaps save")
            key = encode([seal, b["key"], pc, kind, sid, parent])
            uid = batch.append(key, loc, pc, depth, slots, dirty, extent, mask(wrong,FIELDS), kind=kind)
            batch.labels[uid] = (name, i, kind)
            if slots and not challenged and kind == "instruction" and pc == loc["start"]+b["prologue"]:
                uid = batch.append(key+b"/dirty", loc, pc, depth, slots, list(slots), 0, 0, kind="adversarial")
                batch.labels[uid] = (name, i, "adversarial")
                challenged = True
        require(challenged == bool(offsets), "missing all-save perturbation")
    return batch


def live_ranges(image, ranges):
    """Include actual code and unwind bytes, private literals and ordered switch tables."""
    kinds = {"external code":"code", "external xdata":"xdata", "external pdata":"pdata",
             "jump_table":"literal"}
    check_relocations(image, ranges)
    rows = []
    for addr, label, size in sorted(set(ranges)):
        kind = kinds.get(label, label)
        require(kind in ("code","pdata","xdata","literal","switch"), "unknown frame range")
        rows.append([addr, kind, image.read(addr, size, code=kind=="code").hex()])
    return rows


def embedded(folder, public, reviewed, ranges):
    """Resolve the actual early exit and embedded controls, never standalone addresses."""
    inputs = decode((folder/"inputs.json").read_bytes())["inputs"]
    sections = {}
    # W1a needs original COFF owner names. Only restore names under a private scratch root.
    with TemporaryDirectory(prefix="w4-entry-") as tmp:
        objects = []
        for i, ref in enumerate(inputs):
            name = PureWindowsPath(ref["path"]).name
            obj = folder/f"objects/{i:04d}.obj"
            data = obj.read_bytes()
            require(digest(data) == ref["sha256"] and b".CRT$X" not in data, "eager initializer or input drift")
            if not (name.startswith("_main.") or name == "w1a_check.obj" or
                    name in {stem+".obj" for stem in calibration.ASSEMBLY}):
                continue
            path = Path(tmp)/name
            require(not path.exists(), "duplicate startup object")
            shutil.copyfile(obj,path)
            objects.append(path)
            if path.stem in calibration.ASSEMBLY:
                sections[path.stem] = calibration._text(path)
        require(sections.keys() == calibration.ASSEMBLY.keys(), "embedded assembly inventory")
        gate = startup(dict(image=dict(path=folder/"probe.exe"), map=dict(path=folder/"probe.map"),
                            objects=objects, native=True))
    for item in gate["ranges"]:
        ranges.append((item["rva"], "code", len(item["hex"])//2))
    locations, _ = calibration.bind(public.image, public, sections)
    for name, row in reviewed["bodies"].items():
        if "/" not in name:
            continue
        addr = row["start"]
        ranges.append((addr, "code", row["length"]))
        if addr in public.image.frames:
            end, info, pdata = public.image.frames[addr]
            header = public.image.read(info, 4)
            require(end == addr+row["length"] and header[0] == 1, "helper runtime record")
            ranges.extend(((info, "xdata", 4+4*((header[2]+1)//2)), (pdata, "pdata", 12)))
    return dict(gate=gate, **calibration.assignments(sections,locations))


def _coverage(objects, helpers, batches, obligations):
    """A synthetic obligation is an indivisible vector, not just one representative PC."""
    actual = {(name, "recovery", "synthetic", "cases"):len(b["cases"]) for name,b in objects.items()}
    actual["image","recovery","synthetic","perturbations"] = batches["recovery"].counts["adversarial"]
    for name, row in helpers["cases"].items():
        actual[name,"calibration","synthetic","cases"] = len(row["cases"])
    for name in helpers["legacy"]:
        actual[name,"legacy","control","both-seeds"] = 1
    required = {tuple(v["key"][4:]): v["count"] for v in obligations.values()
                if v["key"][6] == "synthetic" or v["key"][5] == "legacy"}
    require(actual == required, "Gate B synthetic coverage")


def derive(folder, reviewed, h1, gate_b, mode, rows, index, assignment):
    """Read both verified consumers and derive all states before loading Gate A's graphs."""
    import live_image
    import state_walk
    fixed = index["baseline/H1/23/"+mode]
    projected = fixture.mode(h1,mode,fixed,rows) if h1.is_file() else None
    frozen = (pair_static_fixture.dependencies(projected) if projected is not None
              else production._reference(h1/"static-23"/mode, rows))
    pending = {}
    for role in layout.ROLES:
        key = role+"/"+mode
        root = folder/key
        receipt = reviewed["images"][key]
        public, symbols, exports, bodies, ranges = production.linked_capture(
            root, role, mode, rows, frozen, receipt, projected=projected)
        objects = state_walk.derive(public.image, symbols, bodies, exports)
        live = live_image.bind(root, public.image, public, symbols, bodies)
        helpers = embedded(root,public,receipt,ranges) if role == "startup" else None
        proof = dict(schema="w4-image-prediction-1", assignment=assignment, source=positions.INDEX,
                     inventory=production.INVENTORY, mode=mode, role=role, image=receipt["image"],
                     map=receipt["map"], inputs=receipt["receipt"], objects=objects,
                     runtime=live, live=live_ranges(public.image,ranges), helpers=helpers)
        if "pilot" in fixed:
            proof["pilot"] = fixed["pilot"]
        pending[role] = public.image, symbols, bodies, proof

    if projected is None:
        ledger = positions.load(h1,mode,index,rows)
    for role,(image,symbols,bodies,proof) in pending.items():
        if projected is None:
            state_walk.reconcile(proof["objects"], ledger, h1/"static-23"/mode/"discovery.json.gz",
                                 fixed["dependencies"]["ledger"], gate_b)
        else:
            ledger = fixture.reconcile(proof["objects"], projected, rows)
        totals = positions.bind(image,symbols,bodies,ledger)
        require(set(proof["objects"]) == set(bodies) and all(
            obj["key"] == ledger[name][0] and len(obj["cases"]) == bodies[name]["positions"]["cases"]
            for name,obj in proof["objects"].items()), "case inventory drift")
        require(sorted(s["rva"] for s in proof["runtime"]["callback"]["sites"]) == sorted(
            pc for b in bodies.values() for pc in b["positions"]["indirect"]), "indirect call coverage")
        proof.update(static=fixed["sha256"], ledger=fixed["dependencies"]["ledger"],
                     positions=dict(totals), mapping=digest(encode(bodies)))
    return {role:(image,proof) for role,(image,_,_,proof) in pending.items()}


def save(path, raw, replay):
    if replay:
        require(path.is_file() and not path.is_symlink() and path.read_bytes() == raw,
                "changed sealed "+path.name)
    else:
        with path.open("xb") as handle:
            handle.write(raw)
    return digest(raw)


def seal_mode(out, pair, obligations, replay=False):
    """Persist both predictions. Only startup has a frame reader and gets launch packets."""
    if not replay:
        out.mkdir()
    require(out.is_dir() and not out.is_symlink(), "prediction directory")
    hashes, files = {}, {}
    for role in layout.ROLES:
        _, proof = pair[role]
        raw = encode(proof)
        hashes[role] = digest(raw)
        path = out/(role+".json.gz")
        if replay:
            # Gzip implementations can differ across producer and reader.
            require(path.is_file() and not path.is_symlink(), "prediction file")
            with gzip.open(path,"rb") as f:
                require(f.read(len(raw)+1) == raw, "prediction contents "+role)
            files[path.name] = digest(path.read_bytes())
        else:
            files[path.name] = save(path,gzip.compress(raw,compresslevel=4,mtime=0),False)
    image, proof = pair["startup"]
    seal = digest(encode(hashes))
    helpers = proof["helpers"]
    batches = calibration._batches(dict(**helpers, prediction=seal))
    batches["recovery"] = requests(proof["objects"],seal)
    _coverage(proof["objects"],helpers,batches,obligations)
    counts = {}
    for name, batch in batches.items():
        packet = wire(proof,batch,image)
        check_packet(packet,proof,batch,image)
        path = out/(name+".bin")
        files[path.name] = save(path,packet,replay)
        counts[name] = dict(requests=len(batch.expected), wrong=sum(bool(m) for m in batch.expected.values()),
                            kinds=dict(batch.counts))
    require(counts["recovery"]["wrong"] == proof["positions"]["predicted_wrong"],
            "prediction and packet mismatch")
    require({p.name for p in out.iterdir()} == files.keys(), "prediction file set")
    return dict(seal=seal, predictions=hashes, files=files, counts=counts,
                mode=proof["mode"], image=proof["image"], positions=proof["positions"])


def load_batches(root, row):
    """Recreate the observer's key map from the pre-launch bytes, with no OS input."""
    require({f.name for f in root.iterdir()} == row["files"].keys() and all(
        f.is_file() and not f.is_symlink() and digest(f.read_bytes()) == row["files"][f.name]
        for f in root.iterdir()), "changed prediction directory")
    require(row["seal"] == digest(encode(row["predictions"])), "prediction seal")
    raw = gzip.decompress((root/"startup.json.gz").read_bytes())
    require(digest(raw) == row["predictions"]["startup"], "startup prediction digest")
    p = decode(raw)
    require(p["image"] == row["image"] and p["mode"] == row["mode"] and p["role"] == "startup",
            "startup binding")
    batches = calibration._batches(dict(**p["helpers"], prediction=row["seal"]))
    batches["recovery"] = requests(p["objects"],row["seal"])
    for name, batch in batches.items():
        require((root/(name+".bin")).read_bytes() == wire(p,batch), "pre-launch request drift")
    return p, batches
