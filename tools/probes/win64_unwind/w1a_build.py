"""Isolated, auditable Crystal links for the W1a image-mapping experiment."""
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess

from w1a_binary import require

HERE = Path(__file__).resolve().parent
MODES = {"retention": ["--release", "--no-debug", "--emit", "obj"],
         "S1": ["--release", "--no-debug"], "M3": ["-O3", "--no-debug"]}
OPTIONS = {"retention": ["/OPT:NOREF", "/OPT:NOICF"], "S1": [],
           "M3": ["/OPT:REF", "/OPT:ICF"]}
PILOTS = ("dot_f32_avx2", "bit_set_counts_avx2")
TARGET = "x86_64-pc-windows-msvc"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def record(path):
    return {"path": str(path.resolve()), "sha256": digest(path)}


def verify_inputs(receipt):
    for item in receipt["inputs"]:
        require(digest(item["path"]) == item["sha256"], "stale link input: " + item["path"])
    for key in ("image", "map"):
        item = receipt[key]
        require(digest(item["path"]) == item["sha256"], "stale " + key)


def split_windows(line):
    """Decode the quoting in Crystal's cl.exe command and response files."""
    words = []
    i = 0
    while i < len(line):
        if line[i].isspace():
            i += 1
            continue
        word = []
        quoted = False
        while i < len(line) and (quoted or not line[i].isspace()):
            start = i
            while i < len(line) and line[i] == "\\":
                i += 1
            slashes = i - start
            if i < len(line) and line[i] == '"':
                word.append("\\" * (slashes // 2))
                if slashes % 2:
                    word.append('"')
                else:
                    quoted = not quoted
            else:
                word.append("\\" * slashes)
                if i == len(line) or (not quoted and line[i].isspace()):
                    break
                word.append(line[i])
            i += 1
        require(not quoted, "unbalanced Windows quotes")
        words.append("".join(word))
    return words


def expand(args, cwd, responses, stack=()):
    for arg in args:
        if not arg.startswith("@"):
            yield arg
            continue
        path = (cwd / arg[1:]).resolve()
        require(path not in stack and len(stack) < 8, "recursive linker response file")
        raw = path.read_bytes()
        responses.append(record(path))
        encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        yield from expand(split_windows(raw.decode(encoding)), cwd, responses, stack + (path,))


def linker_identity(link):
    # VS 18 can return 1100 for the help query alone. All actual Crystal
    # builds must still exit zero. Verify the identity before accepting help.
    query = subprocess.run([link, "/?"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           env=clean_env(), timeout=30)
    output = query.stdout.decode(errors="replace").strip()
    banner = output.partition("\n")[0].strip()
    require(query.returncode in (0, 1100) and
            re.fullmatch(r"Microsoft \(R\) Incremental Linker Version \d+(?:\.\d+)+", banner)
            and not re.search(r"(?i)\berror LNK\d+", output),
            f"unexpected Microsoft LINK help response ({query.returncode}): {output[:300]}")
    return dict(linker=record(link), linker_version=banner, linker_help_exit=query.returncode)


def link_manifest(log, cache, mode, helpers, image, map_file, native, *, debug=False, multi=None):
    # Ordered cl.exe inputs are authoritative. Cache enumeration is an
    # independent completeness check, never the source of the link order.
    commands = [split_windows(line) for line in log.splitlines()
                if re.match(r'(?i)^\s*(?:"[^"]*cl\.exe"|cl\.exe)\s+', line)]
    require(len(commands) == 1, "expected one verbose cl.exe invocation")
    compiler, *args = commands[0]
    require(PureWindowsPath(compiler).name.lower() == "cl.exe", "unexpected compiler")
    mains = list(cache.rglob("_main*.obj"))
    require(len(mains) == 1, "cannot identify unique Crystal cache directory")
    cwd = mains[0].parent
    responses = []
    args = list(expand(args, cwd, responses))
    upper = [s.upper() for s in args]
    require(upper.count("/LINK") == 1, "expected one /link")
    pos = upper.index("/LINK")
    before, after = args[:pos], args[pos + 1:]
    require([x for x in before if x.upper().startswith("/FE")] == ["/Fe" + str(image)],
            "unexpected output path")
    require(not any(s.upper().startswith(("/MAP", "/OPT:", "-MAP", "-OPT:")) for s in before),
            "linker flags before /link")
    require([s for s in after if s.upper().startswith("/MAP")] == ["/MAP:" + str(map_file)],
            "wrong or missing /MAP")
    options = [s.upper() for s in after if s.upper().startswith("/OPT:")]
    require([s for s in upper if s.startswith("/DEBUG")] == (["/DEBUG:FULL"] if debug else [])
            and options == OPTIONS[mode] and not any(
        s.upper().startswith(("/PDB:", "/FORCE", "-DEBUG", "-OPT:", "-MAP", "-FORCE"))
        for s in after), "unverified linker options")
    if native:
        require([s for s in upper if s.startswith("/ENTRY:")] == ["/ENTRY:WMAINCRTSTARTUP"],
                "unexpected Windows startup path")
    objects = [(cwd / s).resolve() for s in before if s.lower().endswith(".obj")]
    require(len(objects) == len(set(objects)) and set(objects) == set(cache.rglob("*.obj")),
            "cache and ordered Crystal objects disagree")
    if multi is None:
        multi = mode == "M3"
    require(len(objects) > 1 if multi else len(objects) == 1, "wrong Crystal module count")
    support = [Path(s) for s in after if s.lower().endswith(".obj")]
    require(support == helpers and all(p.is_absolute() for p in support),
            "absolute helper objects missing or out of order after /link")
    libs = [s for s in after if s.lower().endswith(".lib")]
    result = dict(driver=compiler, cwd=str(cwd), args=args, responses=responses, options=options,
                  crystal_objects=len(objects), helpers=len(helpers), libraries=libs)
    if native:
        cl = Path(shutil.which(compiler) or compiler).resolve(strict=True)
        link = cl.with_name("link.exe")
        result.update(cl=record(cl), **linker_identity(link))
        search = [cwd, *(Path(x[9:]) for x in after if x.upper().startswith("/LIBPATH:")),
                  *(Path(x) for x in os.environ.get("LIB", "").split(";") if x)]
        paths = [next((d / name for d in search if (d / name).is_file()), None) for name in libs]
        require(all(paths), "unresolved explicit link library")
        result["library_files"] = [record(path) for path in paths]
        result["sdk_paths"] = [str(p) for p in search if "windows kits" in str(p).lower()]
    return result, objects + support


def clean_env(mask=None):
    env = os.environ.copy()
    for key in ("SIMD_DISABLE_FEATURES", "SIMD_TRACE_DISPATCH", "SIMD_TEST_HIGH_REGISTERS",
                "CL", "_CL_", "LINK", "_LINK_", "CC", "CFLAGS", "LDFLAGS", "CRYSTAL_OPTS"):
        env.pop(key, None)
    if mask:
        env["SIMD_DISABLE_FEATURES"] = mask
    return env


def build(directory, mode, instrumented, crystal, native, windows_headers=None):
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    cache = directory / "cache"
    cache.mkdir()
    env = dict(clean_env(), CRYSTAL_CACHE_DIR=str(cache))
    src = HERE / "w1a.cr"
    helpers = []
    commands = []
    if instrumented:
        for stem in ("w1a_entry", "w1a_controls", "w1a_check"):
            obj = directory / (stem + ".obj")
            helpers.append(obj)
            flags = ["--target=" + TARGET, "-fms-runtime-lib=dll", "-D_CRT_SECURE_NO_WARNINGS"]
            if not native and stem == "w1a_check":
                flags = ["--target=x86_64-w64-windows-gnu", "-isystem", str(windows_headers)]
            cmd = ["clang", *flags, "-O1", "-ffunction-sections", "-funwind-tables",
                   "-fno-stack-protector", "-mno-avx", "-c", str(HERE / (stem + ".c")), "-o", str(obj)]
            commands.append(cmd)
            subprocess.run(cmd, cwd=directory, env=env, check=True)
    exe = directory / "pilot.exe"
    map_file = directory / "pilot.map"
    flags = [*map(str, helpers), *(["bcrypt.lib"] if instrumented else []),
             "/MAP:" + str(map_file), *OPTIONS[mode]]
    cmd = [crystal, "build", str(src), "--verbose", *MODES[mode],
           *([] if native else ["--target", TARGET]), *(["-Dw1a_driver"] if instrumented else []),
           "--link-flags", subprocess.list2cmdline(flags), "-o", str(exe)]
    commands.append(cmd)
    write(directory / "commands.json", commands)
    proc = subprocess.run(cmd, cwd=directory, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = proc.stdout.decode("utf-8", errors="replace")
    (directory / "build.log").write_bytes(proc.stdout)
    if native:
        require(proc.returncode == 0, "Crystal link failed, see " + str(directory / "build.log"))
    else:
        require(proc.returncode != 0 and "Could not execute linker: `cl.exe`: File not found" in log,
                "expected macOS/Linux capture to stop at missing cl.exe, see " + str(directory / "build.log"))
    link, objects = link_manifest(log, cache, mode, helpers, exe, map_file, native)
    inputs = [record(p) for p in objects] + link["responses"] + link.get("library_files", [])
    if mode == "retention":
        emitted = directory / "pilot.obj"
        require(digest(emitted) == digest(objects[0]), "emitted and linked objects differ")
        inputs.append(record(emitted))
    if not native:
        from w1a_fixture import link_fixture
        exe, fixture = link_fixture(directory, mode, map_file, objects)
        link["fixture_command"] = fixture
        inputs.append(record(directory / "imports.lib"))
    receipt = dict(mode=mode, instrumented=instrumented, native=native, link=link,
                   inputs=inputs, image=record(exe), map=record(map_file),
                   objects=[str(p) for p in objects], commands=commands)
    verify_inputs(receipt)
    write(directory / "link.json", receipt)
    return receipt
