"""Paired H1/pilot producer. Launch only after publication of both complete schedules."""

from pathlib import Path
import secrets
import shutil
from tempfile import TemporaryDirectory

import capture
import controls
import entry_campaign
import entry_products
import gate_archive
import guards
import inventory as inv
from inventory import decode, encode, require
import layout
import libraries
import pilot_admission as admission
from pilot_admission import SIDES
import pilot_commission
import pilot_compare
import pilot_plan
import pilot_products
import public_process
from recovery_plan import save
import supplement_build as images


def prepare(root, registered, inventory_dir, lane):
    record = decode((inventory_dir / inv.MEMBER).read_bytes())
    context = inv.actions_context()
    admission.check_approval(registered, context)
    inv.validate(record, context, lane)
    root.mkdir()
    save(root / inv.MEMBER, encode(record), False)
    original, pins = admission.admit(registered, context, lane, record)
    public_process.verify_host(record)
    images.installed(pins, original["profile"])

    # The legacy standalone shim, guard and W3 controls describe this VM once.
    # Both fresh builds get their own exported sources, caches and startup images.
    shared = root / "H1/controls"
    for side in SIDES:
        folder = root / side
        folder.mkdir()
        with pilot_commission.isolated_layout(side) as (source, runtime):
            if side == "H1":
                guard = pilot_products.reference(side)["all_images"]["guard/S1"]
                links = controls.collect(
                    shared,
                    inventory_dir,
                    runtime=runtime,
                    source=source,
                    strict_dir=runtime.parent / "strict",
                    guard_image=guard,
                )
            else:
                dest = folder / "controls"
                (dest / "guards").mkdir(parents=True)
                for name in ("fixtures.json", "guards/" + guards.BINARY):
                    shutil.copyfile(shared / name, dest / name)
                capture.build(dest / "layouts", runtime=runtime, source=source)
                libraries.layouts(links, dest / "layouts")
            require(
                images.members(runtime) == pins["guard_runtime"],
                "unapproved startup runtime",
            )
        pilot_products.build(folder / "images", record, pins, side)
    public_process.verify_host(record)


def _layouts(root, record, original, pins, outputs):
    shared = root / "H1/controls"
    other = root / "pilot/controls"
    left, checks = entry_campaign._controls(shared, record, original, pins, outputs)
    require(
        {p.name for p in other.iterdir()} == {"fixtures.json", "guards", "layouts"}
        and {p.name for p in (other / "guards").iterdir()} == {guards.BINARY}
        and all(
            controls.sha(shared / k) == controls.sha(other / k)
            for k in ("fixtures.json", "guards/" + guards.BINARY)
        ),
        "different VM controls",
    )
    right = layout.verify(other / "layouts", stack=record["stack"], baseline=True)
    require(left["libraries"] == right["libraries"], "different paired link inputs")
    return {"H1": left, "pilot": right}, checks


def _reconstruct(root, registered, record, original, pins, nonce, outputs, *, replay):
    reports, checks = _layouts(root, record, original, pins, outputs)
    caches, plans = set(), {}
    for side in SIDES:
        folder = root / side
        layout_proof = pilot_plan.check_layouts(
            folder / "controls/layouts",
            reports[side],
            side,
            pins["profiles"][original["profile"]],
            caches,
        )
        plans[side] = pilot_plan.schedule(
            folder,
            side,
            reports[side],
            registered,
            record,
            original,
            pins,
            nonce,
            dict(checks, layout=layout_proof),
            replay=replay,
        )
    return pilot_plan.bind(registered, record, original, nonce, plans)


def seal(root, registered, lane, outputs):
    record = decode((root / inv.MEMBER).read_bytes())
    original, pins = admission.authorize(registered, inv.actions_context(), lane, record)
    pair = _reconstruct(
        root,
        registered,
        record,
        original,
        pins,
        secrets.token_hex(32),
        outputs,
        replay=False,
    )
    public_process.verify_host(record)
    out = root / "preflight.json"
    save(out, pair.preflight, False)
    return out


def _finish(root, pair, archive, metadata, *, stage=None, observed=None):
    replay = stage is None
    sealed = decode(pair.preflight)
    before = save(root / "preflight.json", pair.preflight, True)
    published = admission.publication(archive, metadata, sealed)
    save(root / "publication.json", encode(metadata), replay)
    pids, outcomes = {}, {}
    for side in SIDES:
        folder = root / side
        ref = pilot_products.reference(side)
        plan = pair.schedules[side]
        challenge = pilot_plan.challenge(published, side, plan)
        result = entry_campaign._observe(
            folder,
            plan,
            sealed["sides"][side],
            challenge,
            None if replay else stage / side,
            None if observed is None else observed.setdefault(side, {}),
            pids=pids,
            ref=ref,
            scopes=pilot_plan.scopes(side),
            edited=side == "pilot",
        )
        outcomes[side] = dict(result, challenge=challenge, source=SIDES[side])
        entry_products.check_products(folder / "images", ref)
        require(
            {p.name for p in folder.iterdir()} == {"controls", "images", "sealed", "baseline", "responses"},
            "unexpected paired side members",
        )
    save(root / "preflight.json", pair.preflight, True)
    matched = pilot_compare.within(outcomes, sealed["sides"])
    summary = dict(
        matched=matched,
        schema=admission.RESULT,
        preflight=before,
        challenge=published,
        nonce=sealed["nonce"],
        artifact_id=metadata["id"],
        status="pending_review",
        qualification_credit=False,
        sides=outcomes,
    )
    save(root / "summary.json", encode(summary), replay)
    expected = {
        inv.MEMBER,
        "preflight.json",
        "publication.json",
        "summary.json",
        *SIDES,
    }
    require(
        {p.name for p in root.iterdir()} == expected | ({"files.json"} if replay else set()),
        "paired archive members",
    )
    files = images.members(root)
    files.pop("files.json", None)
    require(not any(k.lower().endswith(".dll") for k in files), "private runtime in archive")
    save(root / "files.json", encode(files), replay)
    return summary


def _ready(root, registered, context, lane, outputs):
    record = decode((root / inv.MEMBER).read_bytes())
    original, pins = admission.authorize(registered, context, lane, record)
    nonce = decode((root / "preflight.json").read_bytes())["nonce"]
    pair = _reconstruct(root, registered, record, original, pins, nonce, outputs, replay=True)
    return record, pins, original, pair


def collect(root, registered, lane, archive, metadata, outputs):
    record, pins, original, pair = _ready(root, registered, inv.actions_context(), lane, outputs)
    public_process.verify_host(record)
    with TemporaryDirectory(prefix="wd-") as tmp:
        stage = Path(tmp)
        distribution = images.installed(pins, original["profile"])
        for side in SIDES:
            entry_products.stage(
                root / side / "images",
                stage / side,
                distribution,
                pilot_products.reference(side),
                pins,
            )
        summary = _finish(root, pair, archive, metadata, stage=stage)
        for side in SIDES:
            entry_products.check_stage(stage / side, pilot_products.reference(side), pins)
    public_process.verify_host(record)
    return entry_campaign._receipt(root, summary)


def replay_lane(
    root,
    registered,
    context,
    lane,
    publication,
    metadata,
    capture_zip,
    expected,
    producer,
    outputs,
):
    """Grade the complete within-VM pair even if the other allocation was ineligible."""
    gate_archive.extract(capture_zip, root, expected, producer["listing"])
    _, _, _, pair = _ready(root, registered, context, lane, outputs)
    observed = {}
    summary = _finish(root, pair, publication, metadata, observed=observed)
    require(
        encode(producer) == encode(entry_campaign._receipt(root, summary)),
        "changed pilot receipt",
    )
    return pair, summary, observed
