"""Capture and replay the approved ordinary and numeric links in disjoint pair workspaces."""
from pathlib import Path, PureWindowsPath as Win
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import capture
import layout
import libraries
from inventory import decode, digest, encode, require
from w1a_build import TARGET, clean_env, link_manifest, record

HERE = Path(__file__).resolve().parent
RELATIVE = "tools/probes/win64_unwind"
GATE_B = {
    "numeric_prerequisite.cr": "938ef016a9d3efb7dcaf3669c7b95362433120889d8233533a9cd6402de8876f",
    "numeric_widen.cr": "9c92d02840a73ed241413f44cd26d30753aeec9921ce18db5ad07b90232168eb",
}
# The Gate C observer preserves the Gate B numeric inputs and status intervals.
# Only the rejection checks and their per-call trace evidence were revised.
COMPANION = {
    **GATE_B,
    "numeric_prerequisite.cr": "585cc8a85787deac49f8b1f7e7fef33e9bdaa08d66bd27052c45ffd139ea1084",
}


def harness():
    names = ["w1b_probe.cr", "half_float.cr", "w1_image.h", "w4c/w4_cpu.h",
             "w4c/prerequisite_identity.c", "w4c/prerequisite/entry.cr",
             *["w4c/prerequisite/"+name for name in COMPANION]]
    result = {name: digest((HERE.parent/name).read_bytes().replace(b"\r\n", b"\n")) for name in names}
    require(all(result["w4c/prerequisite/"+name] == sha for name, sha in COMPANION.items()),
            "Gate C prerequisite companion changed")
    return result


def install(side_root, seals, selector):
    for name, sha in selector["inputs"].items():
        if name.startswith("src/"):
            require(digest((side_root/name).read_bytes()) == sha, "pair selection source drift")
    return install_harness(side_root, seals)


def install_harness(side_root, seals):
    """Stage the checked-in harness against an already exported source tree."""
    source = side_root/RELATIVE
    for name, sha in seals.items():
        # Gate B resolves ../../../../src relative to tools/probes/win64_unwind/<dir>.
        path = source/(name.removeprefix("w4c/") if name.startswith("w4c/prerequisite/") else name)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = (HERE.parent/name).read_bytes().replace(b"\r\n", b"\n")
        require(digest(data) == sha, "changed pair harness")
        with path.open("xb") as stream:
            stream.write(data)
    return source


def commands(work, source, mode, crystal, clang):
    if clang is None:
        return capture.commands(work, mode, "ordinary", crystal, None, source)
    helper = work/"identity.obj"
    cmd = [str(clang), "--target="+TARGET, "-c", str(source/"w4c/prerequisite_identity.c"),
           "-o", str(helper), "-D_CRT_SECURE_NO_WARNINGS", "-fms-runtime-lib=dll", "-O1",
           "-fno-stack-protector", "-mno-avx", "-Wall", "-Werror"]
    flags = [str(helper), "bcrypt.lib", "/MAP:"+str(work/"probe.map"), *capture._options(mode)]
    return ([str(crystal), "build", str(source/"prerequisite/entry.cr"), "--verbose",
             *capture.MODES[mode], "--link-flags", subprocess.list2cmdline(flags),
             "-o", str(work/"probe.exe")], [cmd])


def _compile(dest, source, mode, role, work, stack):
    crystal = Path(shutil.which("crystal.exe")).resolve(strict=True)
    clang = Path(shutil.which("clang.exe")).resolve(strict=True) if role == "companion" else None
    require(capture.digest(crystal) == stack["crystal_sha256"]
            and (not clang or capture.digest(clang) == stack["clang_sha256"]), "pair compiler drift")
    command, helpers = commands(work, source, mode, crystal, clang)
    cache = work/"cache"
    cache.mkdir()
    env = dict(clean_env(), CRYSTAL_CACHE_DIR=str(cache))
    for key in ("CRYSTAL_PATH", "CRYSTAL_EXEC_PATH", "CRYSTAL_LIBRARY_PATH"):
        env.pop(key, None)
    for helper in helpers:
        subprocess.run(helper, cwd=work, env=env, timeout=60, check=True)
    log = work/"build.log"
    with log.open("xb") as f:
        subprocess.run(command, cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT,
                       timeout=600, check=True)
    image, mapping = work/"probe.exe", work/"probe.map"
    link, objects = link_manifest(log.read_text(encoding="utf-8", errors="replace"), cache,
                                  "M3" if mode == "M3" else "S1", [work/"identity.obj"] if clang else [],
                                  image, mapping, True, debug=mode not in ("S1","M3"), multi=mode.startswith("M"))
    row = dict(mode=mode, role=role, command=command, helper_commands=helpers, link=link,
               inputs=[record(p) for p in objects], image=record(image), map=record(mapping), log=record(log))
    for key, name in (("image","probe.exe"), ("map","probe.map"), ("log","build.log")):
        capture._save(dest, work, name, row[key])
    for i, ref in enumerate(row["inputs"]):
        capture._save(dest, work, f"objects/{i:04d}.obj", ref)
    for i, ref in enumerate(link["responses"]):
        capture._save(dest, work, f"responses/{i:04d}.rsp", ref)
    (dest/"inputs.json").write_bytes(encode(row))


def private_runtime(folder, runtime, image, *, source=None):
    """Stage only the two pinned libraries and this build's image, outside the capture."""
    require(set(runtime) == {"gc.dll", "iconv-2.dll"}, "unexpected pair runtime")
    expected = dict(runtime, **{"probe.exe":image})
    if source is not None:
        folder.mkdir(parents=True)
        for name in expected:
            item = source/name
            require(item.is_file() and not item.is_symlink(), "missing pair dependency "+name)
            shutil.copyfile(item, folder/name)
    require(not folder.is_symlink() and {p.name for p in folder.iterdir()} == expected.keys(),
            "unexpected pair runtime files")
    for name, sha in expected.items():
        item = folder/name
        require(item.is_file() and not item.is_symlink() and capture.digest(item) == sha,
                "changed pair runtime "+name)
    return folder/"probe.exe"


def capture_image(dest, source, mode, role, stack, *, stage=None):
    """Retain link inputs only. A measurement additionally stages a private runtime."""
    require(sys.platform == "win32", "pair builds require Windows")
    dest.mkdir(parents=True)
    with TemporaryDirectory(prefix="w4-pair-build-") as temp:
        work = Path(temp).resolve()
        try:
            _compile(dest, source, mode, role, work, stack)
            if stage is not None:
                prepared, runtime = stage
                private_runtime(prepared, runtime, capture.digest(dest/"probe.exe"), source=work)
        except Exception:
            capture._diagnostics(dest/"failed", work, "ordinary")
            raise


def build(root, source, mode, stack, prepared, runtime):
    capture_image(root/"ordinary", source, mode, "ordinary", stack)
    capture_image(root/"companion", source, mode, "companion", stack, stage=(prepared, runtime))


def _recipe(row, mode, role, stack):
    command, helper, link = row["command"], row["helper_commands"], row["link"]
    source = Win(command[2])
    root = source.parents[1] if role == "companion" else source.parent
    crystal = Win(command[0])
    clang = Win(helper[0][0]) if role == "companion" else None
    work = Win(row["image"]["path"]).parent
    require(root.is_absolute() and ".." not in root.parts and root.parts[-3:] == Win(RELATIVE).parts
            and work.is_absolute() and ".." not in work.parts and Win(row["log"]["path"]) == work/"build.log"
            and Win(row["image"]["path"]) == work/"probe.exe" and Win(row["map"]["path"]) == work/"probe.map"
            and (not clang or (clang.is_absolute() and clang.name.lower() == "clang.exe"))
            and commands(work, root, mode, crystal, clang) == (command, helper), "pair command")
    objects = [Win(x["path"]) for x in row["inputs"]]
    cwd = Win(link["cwd"])
    count = link["crystal_objects"]
    support = [work/"identity.obj"] if clang else []
    require(type(count) is int and (count > 1 if mode.startswith("M") else count == 1)
            and cwd.parent == work/"cache" and len(set(objects)) == len(objects) == count+len(support)
            and all(path.parent == cwd and path.suffix == ".obj" for path in objects[:count])
            and objects[0].name == ("_main.o0.obj" if mode in ("S4","M1") else "_main.o3.obj")
            and objects[count:] == support and type(link["helpers"]) is int and link["helpers"] == len(support)
            and [Win(r["path"]) for r in link["responses"]] in ([], [cwd/"linker_args.txt"]),
            "pair object ownership")
    capture.check_driver(link, mode, objects[:count], list(map(str, support)),
                         row["image"], row["map"])
    libraries._strict_tools(link, {"cl.exe":link["cl"], "link.exe":link["linker"]}, stack)
    require(Win(link["driver"]).parents[3].name == stack["msvc"]
            and Win(link["sdk_paths"][0]).parents[1].name == stack["sdk"], "pair SDK or MSVC drift")
    return libraries._links(row, bool(clang))


def read(folder, role, mode, stack):
    raw = (folder/"inputs.json").read_bytes()
    row = decode(raw)
    require(row["mode"] == mode and row["role"] == role, "pair build role")
    libs = _recipe(row, mode, role, stack)
    link = row["link"]
    files = {folder/"inputs.json"}
    for key, name in (("image","probe.exe"), ("map","probe.map"), ("log","build.log")):
        layout._check(row[key], folder/name)
        files.add(folder/name)
    objects, responses = [], []
    for i, ref in enumerate(row["inputs"]):
        path = folder/f"objects/{i:04d}.obj"
        layout._check(ref, path)
        files.add(path)
        objects.append((Win(ref["path"]).name, path))
    for i, ref in enumerate(link["responses"]):
        path = folder/f"responses/{i:04d}.rsp"
        layout._check(ref, path)
        files.add(path)
        responses.append(path)
    require({p for p in folder.rglob("*") if p.is_file()} == files, "unexpected link member")
    layout._driver((folder/"build.log").read_text(encoding="utf-8", errors="replace"), link, responses)
    image = layout.Image(folder/"probe.exe")
    public = layout.PublicMap(folder/"probe.map", image)
    entry = layout.unpack("I", image.data, layout.unpack("I", image.data, 60)[0]+40)[0]
    require(entry == public.public_row("wmainCRTStartup")[0]
            and b"w1a_offline_only.dll" not in image.data.lower(), "pair startup")
    image.section(entry, 1, code=True)
    source = Win(row["command"][2]).parents[1 if role == "companion" else 0]
    return image, public, objects, dict(receipt=digest(raw), image=row["image"]["sha256"],
                                        source_root=str(source.parents[2]),
                                        libraries=libs, cache=link["cwd"], entry=entry)
