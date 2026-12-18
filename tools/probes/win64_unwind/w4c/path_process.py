"""One admitted W4 path mode. No native policy or qualification decision here.

The caller binds the verified H1 inputs, host, mapping and two linked images,
publishes the complete preflight with a fresh nonce before any launch, and
supplies that commitment as challenge. Replay regenerates the same schedule
from those trusted inputs. Never deserialize a schedule from an observation.
"""
from dataclasses import dataclass
import re

from inventory import decode, digest, encode, require
import path_observer as observer
from path_plan import ROOTS

ROLES = ("plain","marked")


@dataclass(frozen=True)
class Schedule:
    _encoded: bytes
    trials: tuple

    @property
    def seal(self):
        # Hand the publisher a fresh JSON value. No mutable alias into this plan.
        return decode(self._encoded)


def _sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}",value)


def _descriptor(t):
    return dict(key=t.key,op=t.op,backend=t.backend,mask=t.mask,trace=t.trace,n=t.n,
                raw=t.raw,active=t.active,request=digest(t.request()),
                expected=digest(t.want),route=t.suffix,events=list(t.events))


def plan(bound, catalog, scope, cpu, approved):
    """Keep frozen groups (including many-call streams) separate from the grid."""
    require(approved.keys()=={*ROLES,"mapping"} and all(map(_sha,approved.values()))
            and len(set(approved.values()))==3,"path artifact identities")
    rows,held = observer.plan(bound,catalog,scope,cpu)
    expected = {uid for uid,row in scope.items()
                if row["key"][4] in ROOTS and row["key"][6] in ("public","witness")}
    require(rows and rows.keys().isdisjoint(held) and (rows.keys() | held.keys())==expected,
            "incomplete path assignment")
    assigned = {uid:[t.key for t in rows[uid]] for uid in sorted(rows)}
    grid = tuple(observer.pilot_grid(bound,catalog,cpu))
    trials = tuple(t for uid in assigned for t in rows[uid])+grid
    require(grid and all(len(keys)==scope[uid]["count"]>0 for uid,keys in assigned.items())
            and len({t.key for t in trials})==len(trials),"path trial roster")
    seal = dict(schema="w4-path-1",mode=bound["mode"],
                binding=digest(encode(bound)),scope=digest(encode(scope)),
                manifest=catalog["checks"]["manifest"],cpu=cpu,approved=approved,
                assigned=assigned,held=held,grid=[t.key for t in grid],
                trials=[_descriptor(t) for t in trials],qualification_credit=False)
    return Schedule(encode(seal),trials)


def _roster(root, trials):
    require(root.is_dir() and not root.is_symlink(),"path observation root")
    folders = list(root.iterdir())
    require({p.name for p in folders}=={f"{i:04d}" for i in range(len(trials))},
            "path trial directories")
    for folder in folders:
        require(folder.is_dir() and not folder.is_symlink() and
                {p.name for p in folder.iterdir()}==set(ROLES),"path trial roles")
        for role in ROLES:
            child = folder/role
            require(child.is_dir() and not child.is_symlink() and
                    all(p.is_file() and not p.is_symlink() for p in child.iterdir()),
                    "path process folder")


def _identities(folder, pids, tokens):
    # observe() has already matched these records to both independent wire
    # headers and validated the status, stderr and launch challenges.
    children = {}
    for role in ROLES:
        record = decode((folder/role/"process.json").read_bytes())
        pid,created,token = record["pid"],record["created"],record["token"]
        require(type(pid) is int and 0<pid<2**32 and type(created) is int
                and pids.get(pid,0)<created<2**64,"path process identity or reuse")
        require(token not in tokens,"repeated path launch token")
        pids[pid] = created
        tokens.add(token)
        children[role] = record
    return children


def observe(plan, root, challenge, *, executables=None, pids=None):
    """Collect in a new directory, or replay an exact roster with no executable.

    Pass the same pid -> creation time dictionary across modes on one VM.
    The role names are plain and marked, even when the file is companion.exe.
    """
    seal = plan.seal
    require(_sha(challenge) and encode([_descriptor(t) for t in plan.trials])==encode(seal["trials"]),
            "path challenge or trial drift")
    approved = seal["approved"]
    subject = digest(encode(seal))
    if executables is not None:
        require(executables.keys()==set(ROLES) and all(
            not path.is_symlink() and digest(path.read_bytes())==approved[role]
            for role,path in executables.items()),"path executable identity")
        root.mkdir()
    else:
        _roster(root,plan.trials)
    if pids is None:
        pids = {}
    tokens,results,parity = set(),{},{}
    for i,t in enumerate(plan.trials):
        folder = root/f"{i:04d}"
        nonce = digest(encode([challenge,subject,i]))
        checked = observer.observe(t,folder,approved,nonce,executables)
        require(checked["key"]==t.key and checked["qualification_credit"] is False,
                "path result binding")
        # Repeated requests include the independently traced and untraced
        # counterparts. Check the observed bits even for permitted NaN classes.
        group = (t.mask,t.request())
        value = (checked["output"],checked["order"],checked["route"])
        require(parity.setdefault(group,value)==value,"path trace or repetition disagreement")
        results[t.key] = dict(checked,children=_identities(folder,pids,tokens))
    if executables is not None:
        _roster(root,plan.trials)
    return dict(mode=seal["mode"],plan=subject,assigned=seal["assigned"],held=seal["held"],
                grid=seal["grid"],results=results,qualification_credit=False)
