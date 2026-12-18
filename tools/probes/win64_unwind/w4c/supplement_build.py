"""Check both supplemental observer families and stage their private runtime."""
import json
from pathlib import Path
import shutil
import struct

import commission_observers
import controls
from inventory import digest, encode, require
import libraries
import numerical_status
import path_wrappers
import supplement_inputs
from w1a_binary import Image, unpack

PRODUCTS = "d5aba70fe94ae388de0cb360ccf7aed1847a6cb49f8e875642a521233873b29a"
PCRE = "8974b987310b9b1e0761ae46c5f2bdaaa8687f7db35e67a2f60e276b9fa58169"
PCRE_LIB = "2225a663b3d3afb6fe426d099e1dba8e7f882a6fe8f1c231a5caba6dfb367269"
SYSTEM = {"kernel32.dll","ntdll.dll","advapi32.dll","vcruntime140.dll","dbghelp.dll"} | {
    f"api-ms-win-crt-{part}-l1-1-0.dll" for part in ("runtime","heap","string","locale","math","stdio")}
FILES = {"plain":"plain.exe","marked":"companion.exe","status":"public.exe"}


def runtime(role, pins):
    require(role in FILES,"unknown observer role")
    return {**pins["guard_runtime"],**({} if role=="status" else {"pcre2-8.dll":PCRE})}


def installed(pins, profile):
    libraries.preflight(pins,profile)
    directory = Path(shutil.which("crystal.exe")).resolve(strict=True).parent
    lib = directory/"lib/pcre2-8-dynamic.lib"
    require(lib.resolve(strict=True)==lib and controls.sha(lib)==PCRE_LIB,"PCRE2 import library")
    return directory


def _imports(path):
    """Enumerate ordinary DLL descriptors in the pinned PE. No delay loads."""
    image = Image(path)
    header = unpack("I",image.data,60)[0]+24
    require(unpack("I",image.data,header+108)[0]>=14 and
            unpack("II",image.data,header+112+13*8)==(0,0),"observer delay imports")
    table = image.read(*image.imports)
    require(len(table)>=40 and len(table)%20==0 and table[-20:]==bytes(20),"import terminator")
    names = set()
    for lookup,_,_,address,slot in struct.iter_unpack("<IIIII",table[:-20]):
        require(lookup and address and slot,"incomplete DLL descriptor")
        section = image.section(address,1)
        pos = address-section.rva
        name,zero,_ = section.data[pos:min(pos+128,section.size)].partition(b"\0")
        key = name.decode("ascii").lower()
        require(key and zero and key not in names,"ambiguous DLL name")
        names.add(key)
    return names


def _location(folder, mode, role):
    return folder/("status" if role=="status" else "paths")/mode/FILES[role]


def members(folder):
    require(folder.is_dir() and not folder.is_symlink(),"missing observer directory")
    listing = {}
    for p in folder.rglob("*"):
        require(not p.is_symlink() and not (hasattr(p,"is_junction") and p.is_junction()),
                "linked observer path")
        if not p.is_dir():
            require(p.is_file(),"observer file type")
            listing[p.relative_to(folder).as_posix()] = controls.sha(p)
    return listing


def check_products(folder):
    require({p.name for p in folder.iterdir()}=={"paths","status"} and
            digest(encode(members(folder)))==PRODUCTS,"changed commissioned inputs")


def verify(folder):
    """Reconstruct all proofs from bytes, including code outside the marker projection."""
    check_products(folder)
    reference,_ = supplement_inputs.load()
    pins = json.loads(controls.PINS.read_bytes())
    built = commission_observers.inspect(folder)
    proofs = observer_proofs(folder,built,reference,pins)
    check_products(folder)
    return dict(products=PRODUCTS,commission=digest(encode(built)),modes=proofs,
                runtime=runtime("marked",pins),executed=False,qualification_credit=False)


def observer_proofs(folder, built, reference, pins):
    """Shared structural proofs. Each campaign separately pins its complete product set."""
    import status_linked
    numerical_status.source()
    require(digest(encode(reference["status_images"]))==reference["status_set"] and
            built["status_source"]==reference["status_source"] and
            built["path_fixture"]==reference["fixture"],"observer source identity")
    proofs = {}
    for mode,pair in reference["path_pairs"].items():
        entry = built["path_proofs"][mode]
        require(entry["mapping"]==pair["mapping"],"path mapping identity")
        dependencies = {}
        for role in FILES:
            expected = reference["status_images"][mode] if role=="status" else pair[role]
            key = ("companion" if role=="marked" else role)+"/"+mode
            require(built["observer_images"][key]==expected,"observer image identity")
            names = _imports(_location(folder,mode,role))
            system = SYSTEM if mode in ("S1","S2") else SYSTEM|{"shell32.dll","ole32.dll"}
            require(names==system|runtime(role,pins).keys(),"observer dependency set")
            dependencies[role] = sorted(names)
        proofs[mode] = dict(imports=dependencies,
            wrappers=path_wrappers.verify(folder/"paths"/mode,entry),
            status=status_linked.verify(_location(folder,mode,"status"),mode,built["status_sites"][mode]))
    return proofs


def _files(reference, mode, role, pins):
    image = reference["status_images"][mode] if role=="status" else reference["path_pairs"][mode][role]
    return {FILES[role]:image,**runtime(role,pins)}


def check_mode(root, mode, reference, pins):
    expected = {f"{role}/{name}":sha for role in FILES
                for name,sha in _files(reference,mode,role,pins).items()}
    require(members(root/mode)==expected,"changed private observer runtime")


def check_stage(root, reference, pins):
    """Exact private DLL set for each program. Never add these DLLs to archives."""
    require(not root.is_symlink() and {p.name for p in root.iterdir()}==set(controls.MODES),
            "runtime mode set")
    for mode in controls.MODES:
        check_mode(root,mode,reference,pins)


def stage(folder, root, distribution, reference, pins):
    check_products(folder)
    stage_observers(folder,root,distribution,reference,pins)


def stage_observers(folder, root, distribution, reference, pins):
    root.mkdir()
    for mode in controls.MODES:
        for role,exe in FILES.items():
            dest = root/mode/role
            dest.mkdir(parents=True)
            for name,sha in _files(reference,mode,role,pins).items():
                src = _location(folder,mode,role) if name==exe else distribution/name
                require(src.is_file() and not src.is_symlink() and controls.sha(src)==sha,
                        "unreviewed runtime input "+name)
                shutil.copyfile(src,dest/name)
    check_stage(root,reference,pins)
