"""Build, publish, observe, then independently replay a complete cost session."""

from pathlib import Path
import secrets
from tempfile import TemporaryDirectory

import diagnostic
import entry_campaign
import gate_archive
from gate_policy import seal as digest
import inventory as inv
from inventory import decode, encode, require
import timing_calibration as timing
import pilot_timing_build as build
import timing_calibration_result as reader
import pilot_timing_run as supervisor
import public_process
from recovery_plan import save
import supplement_admission
from supplement_build import members
import timing_admission as admission


def _checks(root, registered, record):
    images = build.verify(root / "timing")
    require(
        images == registered["policy"]["contract"]["commission"]["images"],
        "uncommissioned timing product",
    )
    return dict(
        assignment=digest([registered, record]),
        direct_plan=digest(images),
        controls_listing=digest(members(root / "timing")),
    )


def prepare(root, registered, inventory_dir, lane):
    context = inv.actions_context()
    admission.check_approval(registered, context)
    record = decode((inventory_dir / inv.MEMBER).read_bytes())
    shortage = admission.capacity(registered, context, lane, record)
    public_process.verify_host(record)
    root.mkdir()
    save(root / inv.MEMBER, encode(record), False)
    if shortage:
        signature = save(root / "capacity.json", encode(shortage), False)
        raise ValueError("timing capacity unavailable " + signature)
    build.build(root / "timing")
    public_process.verify_host(record)
    diagnostic._outputs(_checks(root, registered, record))


def _preflight(root, registered, context, lane, outputs, nonce):
    admission.check_approval(registered, context)
    record = decode((root / inv.MEMBER).read_bytes())
    require(
        not admission.capacity(registered, context, lane, record),
        "ineligible timing allocation",
    )
    require(
        encode(_checks(root, registered, record)) == encode(outputs),
        "changed timing commitments",
    )
    schedule = timing.schedule(
        cpu=record["cpu"],
        stack=record["stack"],
        allocation=record["allocation"],
        images=registered["policy"]["contract"]["commission"]["images"],
        nonce=nonce,
    )
    return dict(
        schema="w4-calibration-preflight-1",
        registration=digest(registered),
        inventory=record,
        commitments=outputs,
        schedule=decode(schedule.preflight),
        qualification_credit=False,
    )


def seal(root, registered, lane, outputs):
    before = _preflight(
        root, registered, inv.actions_context(), lane, outputs, secrets.token_hex(32)
    )
    public_process.verify_host(before["inventory"])
    path = root / "preflight.json"
    save(path, encode(before), False)
    return path


def _births(plan, children, births):
    # Use actual launch order, never JSON sort order. PIDs can be recycled.
    expected = [key for seats in plan.groups().values() for key in seats]
    require(set(expected) == children.keys() == births.keys(), "timing birth roster")
    seen = {}
    previous = 0
    for key in expected:
        pid, instant = children[key]["pid"], births[key]
        require(
            type(instant) is int and seen.get(pid, 0) < instant < 2**64,
            "timing creation time",
        )
        # Distinct PIDs may share a clock tick. The supervisor starts each
        # child synchronously, so a reversal leaves the launch order unproven.
        require(instant >= previous, "timing launch order")
        previous = instant
        seen[pid] = instant


def _session(before, challenge):
    # The published plan fixes every workload and the byte identities before
    # observation. Only the nonce changes to bind each packet to its upload.
    plan = before["schedule"]
    ctx = {key: plan[key] for key in ("cpu", "stack", "allocation", "images")}
    ctx["nonce"] = digest([plan["nonce"], challenge])
    schedule = timing.schedule(**ctx)
    require(
        encode(dict(plan, nonce=ctx["nonce"])) == schedule.preflight,
        "changed published schedule",
    )
    return ctx, schedule


def _run(root, schedule):
    destination = root / "session"
    destination.mkdir()
    save(destination / "preflight.json", schedule.preflight, False)
    with TemporaryDirectory(prefix="w4-calibration-") as tmp:
        rt = Path(tmp) / "bin"
        images = build.stage(root / "timing", rt)
        staged = members(rt)
        births = supervisor.run(schedule, images, destination)
        require(staged == members(rt), "timing runtime changed")
    save(root / "births.json", encode(births), False)


def _finish(root, registered, context, lane, archive, meta, outputs, *, replay):
    path = root / "preflight.json"
    nonce = decode(path.read_bytes())["schedule"]["nonce"]
    before = _preflight(root, registered, context, lane, outputs, nonce)
    sealed = save(path, encode(before), True)
    challenge = admission.publication(archive, meta, before)
    save(root / "publication.json", encode(meta), replay)
    ctx, schedule = _session(before, challenge)
    if not replay:
        public_process.verify_host(before["inventory"])
        _run(root, schedule)
        public_process.verify_host(before["inventory"])
        require(
            _checks(root, registered, before["inventory"]) == outputs,
            "post-observation drift",
        )
        save(path, encode(before), True)
    session = root / "session"
    files = {p.name: p.read_bytes() for p in session.iterdir()}
    seal = reader.seal(files)
    births = decode((root / "births.json").read_bytes())
    _births(schedule, decode(files["children.json"]), births)
    result = reader.replay(ctx, files, seal)
    summary = dict(
        schema="w4-calibration-result-1",
        preflight=sealed,
        challenge=challenge,
        births=digest(births),
        result=result,
        qualification_credit=False,
    )
    save(root / "summary.json", encode(summary), replay)
    expected = {
        inv.MEMBER,
        "timing",
        "preflight.json",
        "publication.json",
        "session",
        "births.json",
        "summary.json",
    }
    require(
        {p.name for p in root.iterdir()}
        == expected | ({"files.json"} if replay else set()),
        "unexpected timing archive members",
    )
    listing = members(root)
    listing.pop("files.json", None)
    save(root / "files.json", encode(listing), replay)
    return summary, (ctx, files, seal)


def collect(root, registered, lane, archive, metadata, outputs):
    summary, _ = _finish(
        root,
        registered,
        inv.actions_context(),
        lane,
        archive,
        metadata,
        outputs,
        replay=False,
    )
    return entry_campaign._receipt(root, summary)


def replay_lane(
    root,
    registered,
    context,
    lane,
    preflight,
    metadata,
    archive,
    expected,
    producer,
    earlier,
):
    gate_archive.extract(archive, root, expected, producer["listing"])
    summary, session = _finish(
        root, registered, context, lane, preflight, metadata, earlier, replay=True
    )
    require(
        encode(producer) == encode(entry_campaign._receipt(root, summary)),
        "changed timing receipt",
    )
    return summary, session


def compare(registered, replays, jobs):
    receipts = {}
    sessions = []
    for lane in inv.LANES:
        summary, session = replays[lane]
        receipts[lane] = dict(
            jobs[lane],
            challenge=summary["challenge"],
            nonce=session[0]["nonce"],
            allocation=session[0]["allocation"],
        )
        sessions.append(session)
    supplement_admission.pair(registered, receipts)
    return dict(
        schema="w4-calibration-review-1",
        registration=digest(registered),
        receipts=receipts,
        status="pending_review",
        cost=reader.compare(sessions),
        qualification_credit=False,
    )
