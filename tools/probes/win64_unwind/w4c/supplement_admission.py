"""Pre-job inputs and independent pre-observation publication for the diagnostic pair.

The workflow must deliver registration and publication metadata independently.
Its reviewed contract must also be pinned in the profile before allocation.
"""
import json
import re
from zipfile import ZipFile

import baseline_inputs
import controls
import gate_policy
import inventory as inv
from inventory import digest, encode, require
import supplement_build as images
import supplement_inputs

REQUIRED = ("avx2","f16c","fma","avx512")


def contract(reference,pins):
    profile = reference["profile"]
    return dict(schema="w4-diagnostic-1",source=inv.SOURCE,profile=profile,
                controls=pins["profiles"][profile]["native_controls_review"],
                products=images.PRODUCTS,review=reference["review"],
                runtime=images.runtime("marked",pins),pcre_library=images.PCRE_LIB,
                inputs=supplement_inputs.SHA,baseline=controls.sha(baseline_inputs.PATH),
                features=list(REQUIRED),qualification_credit=False)


def registration(context):
    """Before inventory. Derive again from the independently selected checkout on replay."""
    require(context["event"]=="push" and type(context["attempt"]) is int and context["attempt"]==1,
            "initial diagnostic push only")
    reference,_ = supplement_inputs.load()
    pins = json.loads(controls.PINS.read_bytes())
    checkout = {k:v for k,v in context.items() if k not in ("run","attempt")}
    policy = dict(checkout=checkout,contract=contract(reference,pins),manifest=gate_policy.seal(pins))
    return dict(policy=policy,roster=gate_policy.register(policy,context))


def admit(registered, context, lane, record):
    """Reconstruction also works on retained builds. It does not allow process launch."""
    require(encode(registered)==encode(registration(context)),"changed diagnostic registration")
    policy = registered["policy"]
    pins = json.loads(controls.PINS.read_bytes())
    original = controls.admit(record,context,lane,pins)
    require(original["manifest"]==policy["manifest"] and original["profile"]==policy["contract"]["profile"]
            and set(REQUIRED)<=set(record["cpu"]["features"]),"unsupported diagnostic host")
    return original,pins


def marker(policy, message, parent, tree):
    """One empty approval commit binds the prior checkout and reviewed contract."""
    previous = dict(policy,checkout=dict(policy["checkout"],head=parent))
    require(re.fullmatch("[0-9a-f]{40}",parent) and tree==policy["checkout"]["tree"]
            and message=="[w4-diagnostic] "+gate_policy.seal(previous),"unapproved diagnostic push")


def check_approval(registered, context):
    """Check approval on Linux before allocating Windows jobs, then on every consumer."""
    require(encode(registered)==encode(registration(context)),"changed campaign registration")
    pins = json.loads(controls.PINS.read_bytes())
    profile = pins["profiles"][registered["policy"]["contract"]["profile"]]
    require(profile.get("diagnostic_approval")==gate_policy.seal(registered["policy"]["contract"]),
            "no diagnostic execution approval")
    checkout = inv.checkout(context["head"],context["event"])
    require(encode(checkout)==encode(registered["policy"]["checkout"]),"diagnostic checkout")
    marker(registered["policy"],inv.git("log","-1","--format=%B"),inv.git("log","-1","--format=%P"),
           inv.git("rev-parse","HEAD^1^{tree}"))


def authorize(registered, context, lane, record):
    """Separate from reconstruction so a build or a simulation cannot authorize itself."""
    check_approval(registered,context)
    return admit(registered,context,lane,record)


def publication(archive, metadata, preflight):
    """Bind a single independently retrieved upload to the exact bytes sealed before launch.

    Both producer and replay need the archive and its external identity, not
    an embedded digest from an observation. The caller verifies provider provenance.
    """
    record = preflight["inventory"]
    context = record["context"]
    lane = record["job"]
    ident = metadata["id"]
    require(type(ident) is int and ident>0,"preflight artifact id")
    expected = dict(id=ident,run=context["run"],attempt=context["attempt"],job=lane,
                    name=f"w4-preflight-{lane}-{context['attempt']}",head=context["head"],
                    repository=context["repository"],sha256=controls.sha(archive))
    require(encode(metadata)==encode(expected),"preflight artifact identity")
    sealed = encode(preflight)
    with ZipFile(archive) as z:
        items = z.infolist()
        require(len(items)==1 and items[0].filename=="preflight.json"
                and items[0].file_size==len(sealed) and not items[0].flag_bits & 1
                and items[0].external_attr >> 28 in (0,8)
                and z.read(items[0])==sealed,"external preflight content")
    return digest(encode([expected,digest(sealed)]))


def pair(registration, receipts):
    """Require distinct successful Windows jobs and publications in one attempt."""
    require(receipts.keys()==set(inv.LANES),"incomplete producer pair")
    for lane,row in receipts.items():
        seat = registration["roster"]["slots"][lane]
        require(row["job"]==lane and row["conclusion"]=="success"
                and all(type(row[k]) is int and row[k]>0 for k in ("runner_id","job_id","artifact_id"))
                and type(row["allocation"]) is str and re.fullmatch("[a-f0-9]{32}",row["allocation"])
                and row["context"]==gate_policy.context(registration["policy"],seat),
                "diagnostic producer identity")
    for key in ("runner_id","job_id","artifact_id","allocation","challenge","nonce"):
        require(len({r[key] for r in receipts.values()})==len(receipts),"reused diagnostic "+key)
