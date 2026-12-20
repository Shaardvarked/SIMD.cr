"""Build and check Windows observers without executing them or archiving DLLs."""
import os
from pathlib import Path
import shutil
import subprocess

import iced_x86 as ix

import capture
import controls
import guards
from inventory import digest, encode, require
import numerical_status
import path_instrument
import path_linked
import path_sites
import process_times
import public_process
from w1a_build import clean_env, link_manifest, record
from w1a_binary import Image

ROLES = ("plain","companion")
FILES = {"crystal.obj","mapping.json"} | {role+ext for role in ROLES for ext in (".obj",".exe",".map")}


def _relink(args, folder, module, role):
    """Change only the module and output names. The replacement already contains the logger."""
    require(role in ROLES and module.parent!=folder,"invalid relink")
    replacements = {module.name:str(folder/(role+".obj")), str(folder/"logger.obj"):None,
                    "/Fe"+str(folder/"probe.exe"):"/Fe"+str(folder/(role+".exe")),
                    "/MAP:"+str(folder/"probe.map"):"/MAP:"+str(folder/(role+".map"))}
    require(all(args.count(name)==1 for name in replacements),"ambiguous observer relink")
    revised = (replacements.get(arg,arg) for arg in args)
    return [arg for arg in revised if arg is not None]


def _mode(folder, mode, plan, work, tools, pins):
    folder.mkdir()
    cache = folder/"cache"
    env = dict(clean_env(),CRYSTAL_CACHE_DIR=str(cache))
    logger = path_instrument._assemble(folder,"logger",path_sites.sources()["path_log.s"].decode(),
                                       tools["clang"])
    image,table = folder/"probe.exe",folder/"probe.map"
    support = [str(logger),"/Brepro"]
    flags = [*support,"/MAP:"+str(table),*capture._options(mode)]
    multi = mode.startswith("M")
    command = [tools["crystal"],"build",path_sites.ENTRY,"--verbose",*capture.MODES[mode]]
    if not multi:
        command.extend(["--emit","asm"])
    command.extend(["--link-flags",subprocess.list2cmdline(flags),"-o",str(image)])
    build = subprocess.run(command,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                           encoding="utf-8",errors="replace",timeout=600)
    require(build.returncode==0,"path link failed: "+build.stdout[-1200:])
    link,inputs = link_manifest(build.stdout,cache,"M3" if mode=="M3" else "S1",[logger],image,table,
                                True,debug=mode not in ("S1","M3"),multi=multi)
    objects = inputs[:-1]
    capture.check_driver(link,mode,objects,support,record(image),record(table))
    require(Path(link["driver"])==tools["cl"],"path MSVC driver")
    for name,expected in pins["guard_runtime"].items():
        require(controls.sha(folder/name)==expected,"path runtime drift")
    if multi:
        # --emit asm would collapse the modules. Match the native compiler's
        # separate HalfFloatDetail object before using the reviewed template.
        module, = (p for p in objects if "H-alfF-loatD-etail" in p.name)
        source = plan["module"]
    else:
        module, = objects
        source = (folder/"probe.s").read_text(encoding="utf-8")
    path_sites.check_module(module,plan)
    shutil.copyfile(module,folder/"crystal.obj")
    path_sites.assemble(folder,mode,plan,source,tools["clang"])
    for role in ROLES:
        args = _relink(link["args"],folder,module,role)
        rsp = folder/(role+".rsp")
        rsp.write_bytes(subprocess.list2cmdline(args).encode("utf-16"))
        subprocess.run([tools["cl"],"@"+str(rsp)],cwd=link["cwd"],env=env,timeout=180,check=True)


def build(out, inventory, pins, *, side=None):
    sources = numerical_status.source()
    assignment = public_process._build_plan(inventory,sources,pins)
    public_process.build_observers(out/"status",inventory,assignment,sources,numerical_status.SOURCE,
                                   prepared=False, side=side)
    public_process.verify_host(inventory)
    tools = {n:Path(shutil.which(n+".exe")).resolve(strict=True) for n in ("crystal","cl","clang")}
    require(all(controls.sha(p)==inventory["stack"][n+"_sha256"] for n,p in tools.items()),
            "observer tool drift")
    root = Path(os.environ["RUNNER_TEMP"]).resolve(strict=True)/"w4-path_calls"
    root.mkdir()
    try:
        work = public_process.export_observer(root,side)
        entry = work/path_sites.ENTRY
        entry.parent.mkdir(parents=True)
        entry.write_bytes(path_sites.sources()["path_calls.cr"])
        if side == "pilot":
            from pilot_sources import commissioning
            plans = commissioning.fixture()["paths"]["modes"]
        else:
            plans = path_sites.manifest()
        for mode,plan in plans.items():
            print("Linking unmarked and marked path images",mode,flush=True)
            folder = root/mode
            _mode(folder,mode,plan,work,tools,pins)
            target = out/"paths"/mode
            target.mkdir(parents=True)
            for name in FILES:
                shutil.copyfile(folder/name,target/name)
    finally:
        shutil.rmtree(root)


def _status_sites(image, mode):
    """Structural discovery only. A store does not attest to execution or its timing."""
    store,load = ix.Mnemonic.STMXCSR,ix.Mnemonic.LDMXCSR
    samples,outer,targets = [],[],set()
    require(b"W4N3" in image.data,"missing status protocol")
    for start,(end,_,_) in image.frames.items():
        raw = image.read(start,end-start,code=True)
        if b"\x0f\xae" not in raw:
            continue
        body = list(ix.Decoder(64,raw,ip=start))
        ops = [ins for ins in body if ins.mnemonic in (store,load)]
        if [ins.mnemonic for ins in ops]==[store,load,store,store,load]:
            outer.append([ins.ip for ins in ops])
        for addr,ins in zip(body,body[1:]):
            if (addr.mnemonic==ix.Mnemonic.LEA and addr.is_ip_rel_memory_operand
                    and ins.mnemonic==store and ins.memory_base==addr.op0_register
                    and ins.memory_index==ix.Register.NONE and ins.memory_displacement==0):
                image.section(addr.ip_rel_memory_address,4,writable=True)
                targets.add(addr.ip_rel_memory_address)
                samples.append(ins.ip)
    expected = 18 if mode in ("S1","S2") else 1
    require(len(targets)==1 and len(samples)==expected and len(outer)==1,"linked status sites")
    return dict(outer=outer[0],samples=samples,storage=targets.pop(),qualification_credit=False)


def inspect(out, *, trial=None):
    images = {"status/"+mode:value for mode,value in public_process._images(out/"status",{}).items()}
    status, times = {}, {}
    for mode in capture.MODES:
        image = Image(out/"status"/mode/public_process.EXE)
        status[mode] = _status_sites(image,mode)
        times["status/"+mode] = process_times.verify(image)
    paths = out/"paths"
    plans = path_sites.manifest() if trial is None else trial["modes"]
    require(not paths.is_symlink() and {p.name for p in paths.iterdir()}==plans.keys(),"path modes")
    proofs = {}
    for mode,plan in plans.items():
        folder = paths/mode
        require(not folder.is_symlink() and {p.name for p in folder.iterdir()}==FILES
                and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),"path members")
        path_sites.check_module(folder/"crystal.obj",plan)
        mapping = path_sites.verify(folder,mode,plan)
        require((folder/"mapping.json").read_bytes()==encode(mapping),"changed path mapping")
        proof = path_linked.verify(folder,mapping)
        proofs[mode] = dict(proof,mapping=digest(encode(mapping)),module=controls.sha(folder/"crystal.obj"))
        for role in ROLES:
            images[role+"/"+mode] = proof["roles"][role]["image"]
            times[role+"/"+mode] = process_times.verify(Image(folder/(role+".exe")))
    require(len(set(images.values()))==len(images),"shared observer executable")
    fixture = path_sites.SHA if trial is None else digest(encode(trial))
    return dict(observer_images=images,path_proofs=proofs,status_source=numerical_status.SHA,
                status_sites=status,path_fixture=fixture,process_times=times)


def inspect_build(out, *, trial=None):
    """Build-only extension. Never change the approved diagnostic product set."""
    report = inspect(out) if trial is None else inspect(out, trial=trial)
    images, times = report["observer_images"], report["process_times"]
    families = public_process.review_builds(out/"observers")
    for family, key in (("public","public_images"), ("values","value_images")):
        for mode in capture.MODES:
            name = family+"/"+mode
            image = Image(out/"observers"/family/mode/public_process.EXE)
            images[name] = families[key][mode]
            times[name] = process_times.verify(image)
    folder = out/"guard"
    guard = folder/guards.BINARY
    require(folder.is_dir() and not folder.is_symlink() and set(folder.iterdir())=={guard}
            and guard.is_file() and not guard.is_symlink(), "guard build members")
    image = Image(guard)
    images["guard/S1"] = digest(image.data)
    times["guard/S1"] = process_times.verify(image)
    require(len(set(images.values()))==len(images)==5*len(capture.MODES)+1
            and images.keys()==times.keys(), "incomplete or shared observer set")
    for name,site in times.items():
        offsets = site["offsets"]
        require(len(offsets)==4 and offsets==[offsets[0]+8*i for i in range(4)],
                "unexpected FILETIME array "+name)
    return report
