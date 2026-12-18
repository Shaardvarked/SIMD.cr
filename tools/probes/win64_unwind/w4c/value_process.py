"""W4N2 companion only. Public values cannot stand in for internal route witnesses."""
from io import BytesIO
import os
from pathlib import Path
import secrets
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from inventory import ROOT, decode, digest, encode, require
import baseline_observe as supervisor
import numerical_plan
import numerical_samples as wire
import public_process as public
from recovery_plan import save

SOURCE = public.VALUE_SOURCE


def _definition(public_plan):
    data = public.value_source()
    return dict(public_plan, schema="w4-value-companion-2", sources={SOURCE:digest(data)},
                modes={m:dict(flags=row["flags"]) for m,row in public_plan["modes"].items()}), data


def assignment_for(plan):
    assignment, data = _definition(plan["public"])
    require(plan["numerical"].keys() == assignment["modes"].keys() and
            all(row["observer_source"] == assignment["sources"][SOURCE] for row in plan["numerical"].values()),
            "unreviewed numerical assignment")
    return assignment, data


def _program(root,plan,images,collect,challenge=None):
    path = root/"prelaunch.json"
    nonce = challenge
    if nonce is None:
        nonce = secrets.token_hex(32) if collect else decode(path.read_bytes())["nonce"]
    require(type(nonce) is str and len(nonce) == 64 and bytes.fromhex(nonce).hex() == nonce,
            "numerical nonce")
    seal = save(path,encode(dict(nonce=nonce,images=images,preflight=digest(encode(plan)))),not collect)
    for mode,row in plan["numerical"].items():
        for name,group in row["batches"].items():
            launch = digest(encode([seal,mode,name]))
            yield mode,row,name,group,launch


def prepare(folder,public_plan,record):
    assignment,source = _definition(public_plan)
    public.build_observers(folder,record,assignment,{SOURCE:source},SOURCE)
    return public.observer_layout(folder,assignment,prepared=True)


def run(root,plan,gate_b,binding,*,prepared=None,diagnostics=None,challenge=None,pids=None,scopes=None):
    assignment,_ = assignment_for(plan)
    catalog = numerical_plan.load(gate_b)
    images = root/"layouts"
    collect = prepared is not None
    if not collect:
        prepared = images
    if collect:
        root.mkdir()
        for mode in plan["numerical"]:
            (images/mode).mkdir(parents=True)
            shutil.copyfile(prepared/mode/public.EXE,images/mode/public.EXE)
    require(public.observer_layout(prepared,assignment,prepared=collect) == binding and
            public.observer_layout(images,assignment,prepared=False) == binding, "unreviewed numerical images")
    reports, parity = {}, {}
    if pids is None:
        pids = {}
    measured = {}
    previous = None
    for mode,row,name,group,launch in _program(root,plan,binding,collect,challenge):
        if previous != mode:
            inputs = catalog if scopes is None else numerical_plan.subset(catalog,scopes[mode],mode)
            previous = mode
        key = mode+"-"+name.replace("/","-")
        folder = root/key
        token = wire.token(row,name,launch)
        if collect:
            packet = BytesIO()
            wire.write(packet,inputs,row,name)
            spec = dict(image=binding["images"][mode],mask=group["mask"],trace=group["trace"],key=key)
            supervisor.launch(prepared/mode/public.EXE,folder,spec,token,packet.getvalue(),
                              [],"W4_NUMERIC_LAUNCH",600)
        info,raw = supervisor.read(folder)
        pid,created = info["pid"],info["created"]
        require(encode(info)==encode(dict(token=token,pid=pid,created=created,status=0,
                                          output=digest(raw),error=digest(b""))), "value process")
        grades = wire.grade(BytesIO(raw),inputs,row,name,launch=launch,pid=pid,created=created,
                            exit_status=0,stderr=b"",diagnostics=measured)
        require(created > pids.get(pid,0), "reused value process")
        pids[pid] = created
        for uid,stream in group["streams"]:
            value = measured[uid]
            plain = (mode,stream)
            require(parity.setdefault(plain,value) == value, "plain/trace value or MXCSR divergence")
        reports[key] = grades
    require(public.observer_layout(prepared,assignment,prepared=collect) == binding, "changed numerical builds")
    save(root/"summary.json",encode(reports),not collect)
    require({f.name for f in root.iterdir()} == reports.keys()|{"layouts","prelaunch.json","summary.json"},
            "numerical members")
    if diagnostics is not None:
        require(not diagnostics.keys() & measured.keys(), "duplicate numerical observations")
        diagnostics.update(measured)
    return digest(encode(reports))
