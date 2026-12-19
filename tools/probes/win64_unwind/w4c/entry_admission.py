"""R9 only. Registration, CPU admission and the separate owner approval boundary."""
import json
import re

import controls
import entry_products as products
import gate_policy
import inventory as inv
from inventory import encode, require
import prerequisites
import supplement_build as images
from supplement_admission import publication


def manifest():
    return json.loads(controls.PINS.read_bytes())


def contract(pins):
    ref = products.reference()
    profile = pins["profiles"][ref["profile"]]
    require(gate_policy.seal(profile["stack"])==ref["stack"],"uncommissioned entry profile")
    return dict(schema="w4-entry-contract-1",source=inv.SOURCE,profile=ref["profile"],stack=ref["stack"],
                reference=products.REFERENCE,products=ref["build_products"],review=ref["review"],
                controls=profile["native_controls_review"],helpers=profile["baseline_images"]["helpers"],
                runtime=images.runtime("marked",pins),pcre_library=images.PCRE_LIB,
                scope=ref["scope"],members=ref["scope_members"],obligations=prerequisites.OBLIGATIONS,
                prerequisites=ref["prerequisites"],features=list(prerequisites.COMMON),
                lanes=list(inv.LANES),qualification_credit=False)


def registration(context):
    return register(context,contract)


def register(context,build_contract):
    require(context["event"]=="push" and type(context["attempt"]) is int and context["attempt"]==1
            and type(context["run"]) is int and context["run"]>0 and context["source"]==inv.SOURCE and
            context["branch"]==inv.BRANCH and context["repository"]==inv.REPOSITORY,"initial entry push only")
    pins = manifest()
    checkout = {k:v for k,v in context.items() if k not in ("run","attempt")}
    policy = dict(checkout=checkout,contract=build_contract(pins),manifest=gate_policy.seal(pins))
    return dict(policy=policy,roster=gate_policy.register(policy,context))


def admit(registered, context, lane, record):
    require(encode(registered)==encode(registration(context)),"changed entry registration")
    return admit_host(registered["policy"],context,lane,record)


def admit_host(policy, context, lane, record):
    pins = manifest()
    original = controls.admit(record,context,lane,pins)
    require(original["manifest"]==policy["manifest"] and original["profile"]==policy["contract"]["profile"]
            and set(prerequisites.COMMON)<=set(record["cpu"]["features"]),"unsupported entry host")
    return original,pins


def marker(policy, message, parent, tree):
    previous = dict(policy,checkout=dict(policy["checkout"],head=parent))
    require(re.fullmatch("[0-9a-f]{40}",parent) and tree==policy["checkout"]["tree"] and
            message=="[w4-entry] "+gate_policy.seal(previous),"unapproved entry push")


def check_approval(registered, context):
    require(encode(registered)==encode(registration(context)),"changed entry registration")
    policy = registered["policy"]
    pins = manifest()
    profile = pins["profiles"][policy["contract"]["profile"]]
    require(profile.get("entry_approval")==gate_policy.seal(policy["contract"]),"no entry execution approval")
    require(encode(inv.checkout(context["head"],context["event"]))==encode(policy["checkout"]),"entry checkout")
    marker(policy,inv.git("log","-1","--format=%B"),inv.git("log","-1","--format=%P"),
           inv.git("rev-parse","HEAD^1^{tree}"))


def authorize(registered, context, lane, record):
    check_approval(registered,context)
    return admit(registered,context,lane,record)
