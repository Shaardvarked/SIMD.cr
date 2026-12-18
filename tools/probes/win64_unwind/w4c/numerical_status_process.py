"""Optional W4N3 build, collection and replay. No policy authorizes a new job here.

The calling admission reader must supply the verified inventory, reviewed
image-set digest, and a trusted commitment for replay. The output is held
because status probes cannot attest to internal path execution.
"""
import re
import secrets
import shutil

from inventory import decode, digest, encode, require
import numerical_plan
import numerical_status as status
import public_process as public
from recovery_plan import save


def _assignment(gate_b, record):
    baseline = public.plan(gate_b,record)
    return dict(baseline, schema="w4-status-companion-3",
                sources={status.SOURCE:status.SHA},
                modes={m:dict(flags=row["flags"]) for m,row in baseline["modes"].items()})


def prepare(folder, gate_b, record, *, prepared=True):
    assignment = _assignment(gate_b,record)
    public.build_observers(folder,record,assignment,status.source(),status.SOURCE,prepared=prepared)
    layout = public.observer_layout(folder,assignment,prepared=prepared)
    return digest(encode(layout["images"]))


def run(root, gate_b, record, approved, *, prepared=None, publish=None, commitment=None):
    """Publish the exact schedule hash outside the archive before observing.

    Collection requires a returning publish callback which confirms persistence
    of the digest. Replay instead requires the already published commitment.
    """
    collect = prepared is not None
    layout = root/"layouts"
    assignment = _assignment(gate_b,record)
    if collect:
        require(callable(publish) and commitment is None, "missing preflight publisher")
        public.verify_host(record)
        binding = public.observer_layout(prepared,assignment,prepared=True)
        require(digest(encode(binding["images"])) == approved, "unreviewed status images")
        root.mkdir()
        for mode in assignment["modes"]:
            (layout/mode).mkdir(parents=True)
            shutil.copyfile(prepared/mode/public.EXE,layout/mode/public.EXE)
    else:
        require(publish is None and commitment is not None, "missing external preflight")
    captured = public.observer_layout(layout,assignment,prepared=False)
    require(digest(encode(captured["images"])) == approved, "status image approval")
    catalog = numerical_plan.load(gate_b)
    schedules = {mode:status.plan(catalog,record["cpu"],mode,image)
                 for mode,image in captured["images"].items()}
    seal = root/"preflight.json"
    nonce = secrets.token_hex(32) if collect else decode(seal.read_bytes())["nonce"]
    require(type(nonce) is str and re.fullmatch("[0-9a-f]{64}",nonce), "status preflight nonce")
    encoded = encode(dict(nonce=nonce,layouts=captured,plans=schedules,qualification_credit=False))
    launch = save(seal,encoded,not collect)
    require((publish(launch) if collect else commitment) == launch, "status preflight commitment")
    if collect:
        require(public.observer_layout(prepared,assignment,prepared=True) == captured, "status layout drift")
    pids = {}
    results = {mode:status.observe(catalog,schedule,launch,root/mode,pids,
                                   executable=prepared/mode/public.EXE if collect else None)
               for mode,schedule in schedules.items()}
    require(public.observer_layout(layout,assignment,prepared=False) == captured and
            (not collect or public.observer_layout(prepared,assignment,prepared=True) == captured),
            "status layout changed")
    save(seal,encoded,True)
    summary = dict(preflight=launch, results=results, status="held", qualification_credit=False)
    save(root/"summary.json",encode(summary),not collect)
    require({p.name for p in root.iterdir()} == {"preflight.json","summary.json","layouts",*schedules},
            "status directory membership")
    return summary
