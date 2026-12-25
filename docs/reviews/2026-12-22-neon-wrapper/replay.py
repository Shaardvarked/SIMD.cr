"""Recompute the archive without building a library or executing timed workloads.

From this directory run python3 -IB replay.py. Optional argument selects
the evidence directory if the script is kept next to the project report.
Requires Python 3.10 or newer and enabled assertions.
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
import csv
import math
import os
import re
import subprocess
import sys

if not __debug__:
    raise RuntimeError("Python assertions must be enabled")
if len(sys.argv)>2:
    raise SystemExit("Usage: replay.py [study_directory]")
work=Path(sys.argv[1] if len(sys.argv)>1 else ".").resolve()
os.chdir(work)

def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()

def backend_listing(mode):
    body=Path('asm/'+mode+'.asm').read_text()
    match=re.search(r'^[a-f0-9]+ <_\*SIMD::ARM::NEON::last_mismatch.*>:$',body,re.M)
    assert match
    block=body[match.start():].split('\n\n',1)[0].splitlines()[1:]
    return [re.sub(r'0x1[0-9a-f]{8}', 'address',line.split(':',1)[1]).split(' <')[0] for line in block if ':' in line]

def audit_inputs():
    for s in ('','_s'):
        kernel=backend_listing('base'+s)
        assert len(kernel)==51 and kernel==backend_listing('leaf'+s)

    known={}
    for manifest in ("freeze.sha256","bin.sha256","extended.sha256","diagnostics.sha256"):
        for row in Path(manifest).read_text().splitlines():
            code,name=row.split(maxsplit=1)
            assert known.setdefault(name,code)==code
            t=Path(name)
            if t.parts[0] in ("bin","objects") and not Path(t.parts[0]).exists():
                continue
            assert digest(t)==code,name
    for stage in stages:
        for row in Path(stage+".sha256").read_text().splitlines():
            code,name=row.split(maxsplit=1)
            assert code==known[name],(stage,name)
    modes=Path("screen.run").read_text().split()[2:]
    log=Path("build.log").read_text().splitlines()
    for m in modes:
        i=log.index(m+" "+known["bin/"+m])
        assert log[i+1:i+3]==[
            "PASS layouts_and_differences=979050 direct_and_paired_both_orders=3916200 trace_cases=24 NEON="+x+" page=16384"
            for x in ("true","false")
        ]
    first=Path('pilot.cases').read_text()
    assert first==Path('screen.cases').read_text()
    long=Path('pilotlong.cases').read_text()
    assert long==Path('screenlong.cases').read_text()
    assert len(first.splitlines())==len(long.splitlines())==50
    for f,s in zip(first.splitlines(),long.splitlines(),strict=True):
        p,k=f.rsplit(',',1)
        assert s==p+','+str(2*int(k))
    assert digest('source.tar')=='7e81357bdd08615cceacc5503bca022b8612dcfc574fb4a9a46794e49c81262c'
    print("Frozen inputs agree. Confirmed both oracle log records for",len(modes),"binaries.")

def reproduce(script,args,out,rc=0,log=None):
    p=subprocess.run([sys.executable,"-IB",script,*args],capture_output=True)
    assert p.returncode==rc,(script,p.returncode,p.stderr.decode())
    assert p.stdout==Path(out).read_bytes(),("output differs",out)
    if log:
        assert p.stderr==Path(log).read_bytes(),("diagnostics differ",log)
    else:
        assert not p.stderr,p.stderr

def field(values,name):
    return [float(values[name+'_'+s]) for s in ('lo','med','hi')]

def label(key,r):
    # Independent decision check using the published limits. A rounded
    # observation too close to a decision threshold should stop this check.
    lo,mid,hi=field(r,'ratio')
    cl,cm,ch=field(r,'control')
    dl,dm,dh=field(r,'delta')
    assert lo<=mid<=hi and cl<=cm<=ch and dl<=dm<=dh
    n,x,y,d,layout,both,loops=key
    assert both==0
    if cl<.95 or ch>1.05:
        return ['noisy']*3
    protect='pass' if hi<=1.05 else ('hold' if lo<=1.05 else 'regression')
    wrapper=split=protect
    hot=layout==0 and (
        (n==16384 and (x,y) in ((0,0),(131,133)) and d==3)
        or (n==256 and x==y==0 and 15<=d<=17))
    short=n==16384 and d==3 and layout<2 and (x,y) in ((8,8),(0,8),(3,5))
    if hot and protect=='pass':
        assert .95 not in (lo,hi)
        wrapper='gain' if hi<.95 else ('hold' if lo<.95 else 'insufficient')
    if short:
        assert .8 not in (lo,hi) and -.5 not in (dl,dh)
        split='gain' if hi<.8 and dh<-.5 else ('hold' if lo<.8 and dl<-.5 else 'insufficient')
    return [protect,wrapper,split]

def equal(x,s):
    assert f'{x:.8f}'==s,(x,s)

def audit_stage(stage):
    seed,rounds,*modes=Path(stage+'.run').read_text().split()
    seed,rounds=int(seed),int(rounds)
    keys={tuple(map(int,r.split(','))) for r in Path(stage+'.cases').read_text().splitlines()}
    obs=defaultdict(list)
    for i in range(seed,seed+rounds):
        orders=set()
        for m in modes:
            raw=defaultdict(dict)
            with (Path(stage)/f'{i}-{m}.csv').open() as handle:
                reader=csv.reader(handle)
                assert next(reader)==['n','x','y','d','layout','both','loops','sample','ns']
                for line in reader:
                    key=tuple(map(int,line[:-2]))
                    idx,value=int(line[-2]),float(line[-1])
                    assert idx not in raw[key] and 0<value and math.isfinite(value)
                    raw[key][idx]=value
            assert set(raw)==keys
            orders.add(tuple(raw))
            for k,v in raw.items():
                assert set(v)==set(range(7))
                obs[k,m].append(sorted(v.values())[3])
        assert len(orders)==1
    expected={(k,m) for k in keys for m in modes if m not in ('base','base_s')}
    noise=0
    with open(stage+'.csv') as f:
        for r in csv.DictReader(f):
            key=tuple(int(r[k]) for k in 'n x y d layout both loops'.split())
            name=r['mode']
            expected.remove((key,name))
            suffix='_s' if name.endswith('_s') else ''
            assert r['base']=='base'+suffix
            ref=obs[key,'base'+suffix]
            a=obs[key,name]
            b=obs[key,'copy'+suffix]
            equal(median(a),r['test_ns'])
            equal(median(ref),r['base_ns'])
            equal(median(x/y for x,y in zip(a,ref,strict=True)),r['ratio_med'])
            equal(median(x-y for x,y in zip(a,ref,strict=True)),r['delta_med'])
            equal(median(x/y for x,y in zip(b,ref,strict=True)),r['control_med'])
            assert int(r['wins'])==sum(x<y for x,y in zip(a,ref,strict=True))
            labels=label(key,r)
            assert [r[s] for s in ['protect','wrapper','split']]==labels
            noise+=int(name=='copy'+suffix and labels[0]=='noisy')
    assert not expected
    print(stage,rounds*len(keys)*len(modes)*7,"samples,",noise,"noisy of",2*len(keys),"controls")
    return noise

stages=['pilot','pilotlong']
if Path('screenlong.csv').is_file():
    stages.append('screenlong')
elif Path("screenlong").exists():
    raise RuntimeError("Missing screen result")
audit_inputs()
reproduce('assembly.py',[],'assembly.csv',log='assembly.log')
print("Assembly and interpreter output matched.")
for stage in stages:
    fail=audit_stage(stage)
    code=2 if (stage.startswith("pilot") and fail) else 0
    reproduce("assess.py",[stage],stage+".csv",code,stage+".summary")
    if Path(stage+"-contrasts.csv").is_file():
        reproduce("compare.py",[stage],stage+"-contrasts.csv")
        reproduce("summary.py",[stage],stage+"-summary.txt")
        reproduce("interactions.py",[stage],stage+"-interactions.csv")
    if stage=="pilot":
        assert fail>0
    if stage=="pilotlong":
        assert (fail==0)==('screenlong' in stages)
reproduce("render.py",[],"TABLES.md")
reproduce("distribution.py",[],"distribution.csv")
reproduce("paired.py",[],"paired.csv",log="paired.log")
reproduce("windows.py",[],"windows.log")
for manifest in ("transfer-plan/freeze.sha256","transfer.sha256"):
    for line in Path(manifest).read_text().splitlines():
        sha,name=line.split(maxsplit=1)
        if name.startswith("bin/") and not Path('bin').exists():
            assert line in Path("freeze.sha256").read_text().splitlines()
        else:
            assert digest(name)==sha
reproduce("transfer-plan/analyze.py",[],"transfer.csv",log="transfer.summary")
print("All 144 additional caller and boundary jobs matched.",flush=True)
for part in ("offsets","placement"):
    subprocess.run([sys.executable,"-IB",part+"/replay.py"],check=True)
subprocess.run([sys.executable,"-IB","verify-logs.py"],check=True)
print("Reproduced all recorded stages and decision columns. No benchmark executed.")
