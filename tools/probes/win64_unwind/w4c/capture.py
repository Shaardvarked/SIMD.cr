"""Capture 14 native MSVC layouts as data. No PE is launched or qualified here."""
import os
from pathlib import Path, PureWindowsPath as Win
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent
sys.path[:0] = [str(HERE), str(HARNESS)]
from inventory import encode, require
from w1a_build import TARGET, clean_env, digest, link_manifest, record

# Keep W3's selector closed. Its decoder and measurement stack are not needed
# by inventory replay. test_capture checks this list against the W3 matrix.
MODES = {"S1": ["--release", "--no-debug"], "S2": ["--release"],
         "S3": ["--release", "--debug"], "S4": ["-O0", "--single-module", "--debug"],
         "M1": [], "M2": ["-O3"], "M3": ["-O3", "--no-debug"]}
ROLES = {"ordinary": "w1b_probe.cr", "startup": "w4b/startup.cr"}
SOURCES = ("w1c_check.c", "w1c_controls.s", "w4b/startup.c", "w4b/abi_driver.c",
           "w4b/abi_shim.s", "w4b/calibration.s")
HELPERS = ("w1a_check.obj", "w1c_controls.obj", "startup.obj", "abi_driver.obj",
           "abi_shim.obj", "calibration.obj")
# Keep both C endpoints and each assembly contribution under /OPT:REF.
# Retention of each actual symbol is a separate linked-image obligation.
PINS = ["/INCLUDE:" + symbol for symbol in
        ("w4_observe", "w4_sample", "w4_tail_clean", "w4_echo", "w1c_leaf")]


def _options(mode):
    return ["/OPT:REF", "/OPT:ICF"] if mode == "M3" else []


def commands(work, mode, role, crystal, clang, source=HARNESS, *, baseline=False):
    helpers = []
    if role == "startup":
        replacements = {"w1c_check.c":"w4c/baseline_early.c", "w4b/startup.c":"w4c/baseline_startup.c"}
        for name, target in zip(SOURCES, HELPERS, strict=True):
            if baseline:
                name = replacements.get(name,name)
            cmd = [str(clang), "--target=" + TARGET, "-c", str(source / name),
                   "-o", str(work / target)]
            if name.endswith(".c"):
                cmd.extend(["-D_CRT_SECURE_NO_WARNINGS", "-fms-runtime-lib=dll", "-O1",
                            "-fno-stack-protector", "-mno-avx"])
                # The initialization endpoint only uses image_matches from the
                # common header. The range checker belongs to the frame reader.
                if name != "w4b/startup.c":
                    cmd.append("-Wall")
                cmd.append("-Werror")
            helpers.append(cmd)
    flags = [str(work / name) for name in HELPERS] + ["bcrypt.lib", *PINS] if helpers else []
    flags.extend(["/MAP:" + str(work / "probe.map"), *_options(mode)])
    command = [str(crystal), "build", str(source / ROLES[role]), "-Dw1b_half_float", "--verbose",
               *MODES[mode], "--link-flags", subprocess.list2cmdline(flags), "-o", str(work / "probe.exe")]
    return command, helpers


def library_paths(vc, sdk, crystal_lib, startup):
    crt, um = vc / "lib/x64", sdk / "um/x64"
    libs = [crystal_lib / "gc-dynamic.lib", crt / "msvcrt.lib", um / "ntdll.lib",
            crystal_lib / "iconv-dynamic.lib", um / "advapi32.lib", crt / "vcruntime.lib",
            um / "shell32.lib", um / "ole32.lib", um / "ws2_32.lib", um / "kernel32.lib",
            crt / "legacy_stdio_definitions.lib", um / "DbgHelp.lib", sdk / "ucrt/x64/ucrt.lib"]
    if startup:
        libs.append(um / "bcrypt.lib")
    return libs


def audit(link, inputs, image, map_file, mode, role):
    """Check Crystal 1.22.3's MSVC driver contract, including otherwise opaque switches."""
    require(mode in MODES and role in ROLES, "unexpected layout")
    startup = role == "startup"
    work = Win(image["path"]).parent
    cwd = Win(link["cwd"])
    require(work.is_absolute() and cwd.parent == work / "cache"
            and Win(image["path"]) == work / "probe.exe"
            and Win(map_file["path"]) == work / "probe.map", "unexpected working paths")
    count = link["crystal_objects"]
    objects = [Win(r["path"]) for r in inputs]
    helpers = [work / name for name in HELPERS] if startup else []
    require(type(count) is int and (count > 1 if mode.startswith("M") else count == 1)
            and len(objects) == count + len(helpers) == len(set(objects))
            and all(p.parent == cwd and p.suffix == ".obj" for p in objects[:count])
            and link["helpers"] == len(helpers) and objects[count:] == helpers,
            "unexpected link inputs")
    require([Win(r["path"]) for r in link["responses"]] in ([], [cwd / "linker_args.txt"]),
            "unexpected response file")
    cl = Win(link["driver"])
    require(cl.is_absolute() and cl == Win(link["cl"]["path"])
            and cl.with_name("link.exe") == Win(link["linker"]["path"]), "compiler path drift")
    vc = cl.parents[3]
    require(cl == vc / "bin/Hostx64/x64/cl.exe", "expected x64 MSVC host")
    libraries = [Win(p) for p in link["libraries"]]
    require(libraries and all(p.is_absolute() and ".." not in p.parts for p in libraries),
            "unresolved link libraries")
    crystal_lib = libraries[0].parent
    sdk = Win(link["sdk_paths"][0]).parents[1]
    require(libraries == library_paths(vc, sdk, crystal_lib, startup)
            and libraries == [Win(r["path"]) for r in link["library_files"]],
            "link library or order drift")
    support = [*map(str, helpers), *PINS] if startup else []
    check_driver(link, mode, objects[:count], support, image, map_file)


def check_driver(link, mode, objects, support, image, map_file):
    """Compare the expanded Crystal 1.22.3 argument vector for either probe family."""
    vc = Win(link["driver"]).parents[3]
    sdk = Win(link["sdk_paths"][0]).parents[1]
    crystal_lib = Win(link["libraries"][0]).parent
    flags = ["/nologo", *(p.name for p in objects), "/Fe" + image["path"], "/link",
             *("/LIBPATH:" + str(p) for p in (vc / "atlmfc/lib/x64", vc / "lib/x64",
                                             sdk / "ucrt/x64", sdk / "um/x64"))]
    if mode not in ("S1", "M3"):
        flags.extend(["/DEBUG:FULL", "/PDBALTPATH:%_PDB%"])
    flags.extend(["/INCREMENTAL:NO", "/STACK:0x800000", "/LIBPATH:" + str(crystal_lib),
                  "/ENTRY:wmainCRTStartup"])
    flags.extend([*support, "/MAP:" + map_file["path"], *_options(mode), *link["libraries"]])
    require(link["options"] == _options(mode) and link["args"] == flags,
            "unexpected Crystal driver options or link order")


def _save(root, work, member, ref):
    # Copy only named outputs and verified project inputs. Never copy vendor
    # libraries, the whole compiler cache or developer shell state.
    src = Path(ref["path"]).resolve(strict=True)
    require(src.is_relative_to(work) and src.is_file() and src.stat().st_size > 0,
            "not a generated file")
    dst = root / member
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    require(digest(dst) == ref["sha256"], "changed build input")


def _diagnostics(root, work, role):
    """Retain generated evidence on failure, never as an ordered link receipt."""
    for member in ("build.log", "probe.exe", "probe.map"):
        path = work / member
        if path.is_file() and path.stat().st_size:
            _save(root, work, member, record(path))
    cache = work / "cache"
    objects = sorted(cache.glob("*/*.obj"))
    if role == "startup":
        objects.extend(work / name for name in HELPERS)
    paths = objects + sorted(cache.glob("*/linker_args.txt"))
    for i, path in enumerate(paths):
        if path.is_file() and path.stat().st_size:
            _save(root, work, f"unordered/{i:04d}{path.suffix}", record(path))


def _capture(root, work, mode, role, crystal, clang, runtime=None, source=HARNESS):
    cache = work / "cache"
    cache.mkdir()
    env = dict(clean_env(), CRYSTAL_CACHE_DIR=str(cache))
    command, helper_commands = commands(work, mode, role, crystal, clang, source, baseline=runtime is not None)
    helpers = [work / name for name in HELPERS] if helper_commands else []
    for cmd in helper_commands:
        subprocess.run(cmd, cwd=work, env=env, timeout=60, check=True)
    log = work / "build.log"
    with log.open("xb") as stream:
        proc = subprocess.run(command, cwd=work, env=env, stdout=stream,
                              stderr=subprocess.STDOUT, timeout=600)
    output = log.read_text(encoding="utf-8", errors="replace")
    require(proc.returncode == 0, "Crystal link failed: " + output[-1000:])
    image, mapping = work / "probe.exe", work / "probe.map"
    link, objects = link_manifest(output, cache, "M3" if mode == "M3" else "S1",
                                  helpers, image, mapping, True,
                                  debug=mode not in ("S1", "M3"), multi=mode.startswith("M"))
    inputs = [record(p) for p in objects]
    receipt = dict(schema="w4-layout-1", probe="half_float", mode=mode, role=role,
                   native=True, executed=False, command=command, helper_commands=helper_commands,
                   link=link, inputs=inputs, image=record(image), map=record(mapping), log=record(log))
    audit(link, inputs, receipt["image"], receipt["map"], mode, role)
    require(Path(link["driver"]) == Path(shutil.which("cl.exe"))
            and Path(link["sdk_paths"][0]) == Path(os.environ["WindowsSdkDir"]) / "Lib"
            / os.environ["WindowsSDKVersion"] / "ucrt/x64"
            and Path(link["libraries"][0]).parent == crystal.parent / "lib",
            "link differs from selected Windows toolchain")
    for key, member in (("image", "probe.exe"), ("map", "probe.map"), ("log", "build.log")):
        _save(root, work, member, receipt[key])
    for i, item in enumerate(inputs):
        _save(root, work, f"objects/{i:04d}.obj", item)
    for i, response in enumerate(link["responses"]):
        _save(root, work, f"responses/{i:04d}.rsp", response)
    (root / "inputs.json").write_bytes(encode(receipt))
    if runtime is not None and role == "startup":
        for name in ("gc.dll","iconv-2.dll"):
            lib = work/name
            target = runtime/name
            require(lib.is_file() and not lib.is_symlink(), "missing runtime "+name)
            if not target.exists():
                shutil.copyfile(lib,target)
            require(digest(lib)==digest(target), "runtime changed "+name)


def build(dest: Path, *, runtime=None, source=HARNESS):
    """Called only after the workflow has matched the approved stack and checkout."""
    require(sys.platform == "win32", "native layout capture requires Windows")
    dest.mkdir(parents=True, exist_ok=True)
    require(not any(dest.iterdir()), "expected empty capture directory")
    crystal, clang = (Path(shutil.which(tool)).resolve(strict=True)
                      for tool in ("crystal.exe", "clang.exe"))
    for role in ROLES:
        for mode in MODES:
            print("Capturing layout", role, mode, flush=True)
            with TemporaryDirectory(prefix="w4-") as temp:
                root, work = dest / role / mode, Path(temp).resolve()
                try:
                    _capture(root, work, mode, role, crystal, clang, runtime, source)
                except Exception:
                    _diagnostics(root, work, role)
                    raise
