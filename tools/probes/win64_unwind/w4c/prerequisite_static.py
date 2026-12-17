"""Compare both ordinary consumers with their own Gate A prediction, prior to launches."""
import csv
import gzip
import json

from inventory import digest, encode, require
import layout
import pair_static_fixture as fixture
import positions
import production
import state_walk

INDEX = "7a8c40ff16ae870d2a4dc101b385afe236107b7b32e902bf630a3d78ec35c476"


def inventory(gate_a, experiment):
    if gate_a.is_file():
        return fixture.inventory(gate_a, INDEX, experiment)
    folder = gate_a/"inventory"
    raw = (folder/"index.json").read_bytes()
    require(digest(raw) == INDEX, "unexpected prerequisite Gate A inventory")
    index = json.loads(raw)
    data = (folder/"w4-inventory.csv").read_bytes()
    require(digest(data) == index["inventory"] and index["native"] is False, "pair Gate A CSV")
    rows = {}
    for r in csv.DictReader(data.decode().splitlines()):
        if r["compiler"] != "23" or r["experiment"] != experiment or r["mode"] not in layout.MODES:
            continue
        group = rows.setdefault((r["side"], r["mode"]), {})
        meta = {k: r[k] for k in ("object","object_sha256","section","section_offset","role","storage","link_key")}
        require(group.setdefault(r["symbol"], meta) == meta, "pair symbol identity")
    return index["rows"], rows


def kernels(frozen):
    return {name: body for name, body in frozen.items()
            if name.startswith(("*SIMD::HalfFloatDetail::fp16_dot_f32_avx",
                                "*SIMD::HalfFloatDetail::fp16_l2_squared_f32_avx"))}


def _archive(path, expected):
    raw = path.read_bytes()
    require(digest(raw) == expected, "pair prediction digest "+path.name)
    return json.loads(gzip.decompress(raw))


def _references(gate_a, prefix, mode, item, rows):
    key = prefix+"/23/"+mode
    ledger = _archive(gate_a/"inventory"/(key+".json.gz"), item["sha256"])
    require(ledger["image"] == key and ledger["native"] is False
            and item["holds"] == item["entry_holds"] == 0, "wrong or held pair prediction")
    base = gate_a/prefix/"static-23"/mode
    deps = ledger["dependencies"]
    discovery = _archive(base/"discovery.json.gz", deps["ledger"])["bodies"]
    scalars = _archive(base/"uncalled.json.gz", deps["scalars"])
    require(not discovery.keys() & scalars.keys() and discovery.keys() | scalars.keys() == rows.keys()
            and {r["link_key"] for r in rows.values()} == ledger["objects"].keys()
            and len(ledger["objects"]) == len(rows), "pair prediction scope")
    result = {}
    for name, meta in rows.items():
        uid = meta["link_key"]
        body = ledger["objects"][uid]
        require(body["identity"] == [*key.split("/"), meta["object"], meta["object_sha256"],
                                      int(meta["section"]), name, int(meta["section_offset"])],
                "wrong pair observation owner")
        ref = discovery[name] if name in discovery else scalars[name]
        require(ref["start"] == int(meta["section_offset"]), "wrong pair start "+name)
        result[name] = body, ref
    return result


def _join(gate_a, prefix, mode, item, rows, predictions, projected=None):
    require(predictions.keys() == rows.keys(), "pair prediction set")
    frozen = _references(gate_a, prefix, mode, item, rows) if projected is None else None
    obligations = {}
    for name, pred in predictions.items():
        uid = rows[name]["link_key"]
        if frozen is not None:
            body, ref = frozen[name]
            require(encode(state_walk.projection(pred)) == encode(body["cases"])
                    and pred["depth"] == ref["depth"], "wrong pair state relation "+name)
            state_walk.compare(pred, ref, ref["start"], name)
        else:
            body = fixture.obligation(projected[name], pred, name)
        # The paired index predates H1's detailed position schema. Its unwind
        # obligation is the entry, and its exits are simple PC offsets. Walk
        # every instruction and cold return PC from the checked prediction.
        checks = body["checks"]
        require(checks["unwind"] == [0], "unknown prerequisite position schema")
        base_pc = pred["linked"]["start"]
        expanded = dict(checks, exit=[[pc, None] for pc in checks["exit"]],
                        unwind=[pc-base_pc for pc, _ in pred["code"]])
        obligations[name] = (uid, dict(cases=body["cases"], checks=expanded))
    return obligations


def ordinary(folder, image, objects, mode, gate_a, prefix, item, rows):
    projected = None
    if gate_a.is_file():
        projected = fixture.mode(gate_a, INDEX, prefix, mode, item, rows)
        expected = fixture.dependencies(projected)
    else:
        expected = production._reference(gate_a/prefix/"static-23"/mode, rows)
    require(len(kernels(expected)) == 6, "pair reduction scope")
    public = production._map(folder/"probe.map", image, expected)
    refs = json.loads((folder/"inputs.json").read_bytes())["inputs"]
    symbols, exports = production._objects(folder, refs, rows, mode, public, expected)
    if projected is not None:
        expected = fixture.authenticate(projected, symbols, exports)
    reviewed = layout.inspect(image, public, objects, False, "--no-debug" not in layout.MODES[mode])
    bodies = production._inspect(public, symbols, expected, reviewed, exports)
    predictions = state_walk.derive(image, symbols, bodies, exports)
    obligations = _join(gate_a, prefix, mode, item, rows, predictions, projected)
    counts = positions.bind(image, symbols, bodies, obligations)
    return dict(counts=dict(counts), predictions=digest(encode(predictions)),
                mapping=digest(encode(bodies)), ledger=item["sha256"]), kernels(expected)


def companion_reference(mode, ordinary):
    """Freeze the one program-specific literal without consulting the submitted companion."""
    # Crystal 1.22.3 numbers types per program. Separate cross-builds of all
    # four sides give 0x469 in the Gate A consumer and 0x46a in the revised
    # numeric observer. Optimized single-module kernels fold this operand.
    require(mode in layout.MODES and len(ordinary) == 6 and kernels(ordinary) == ordinary,
            "paired kernel reference scope")
    result = {}
    for name, body in ordinary.items():
        refs = list(body.refs)
        ids = [i for i, ref in enumerate(refs) if ref.name == "Float32.class:type_id"]
        require(len(ids) == int(mode in ("S4", "M1", "M2", "M3")), "paired Float32 type ID count")
        for i in ids:
            ref = refs[i]
            require(ref.kind == "literal" and ref.offset == 0 and ref.external == mode.startswith("M")
                    and ref.content == (0x469).to_bytes(4, "little"), "ordinary Float32 type ID")
            refs[i] = ref._replace(content=(0x46a).to_bytes(4, "little"))
        result[name] = body._replace(refs=tuple(refs))
    return result


def companion_kernels(folder, image, mode, rows, ordinary):
    expected = companion_reference(mode, ordinary)
    public = production._map(folder/"probe.map", image, expected)
    refs = json.loads((folder/"inputs.json").read_bytes())["inputs"]
    symbols, exports = production._objects(folder, refs, {n:rows[n] for n in expected}, mode, public, expected)
    reviewed = {n: dict(start=public.address(sym), length=len(expected[n].code)) for n,sym in symbols.items()}
    return production._inspect(public, symbols, expected, reviewed, exports)
