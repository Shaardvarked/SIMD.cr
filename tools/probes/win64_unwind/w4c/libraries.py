"""Verify the Crystal import libraries and reconcile explicit W3/W4 link inputs.

The profiles share a Crystal installation only when its compiler digest agrees.
Import libraries belong to that installation, separately from runtime DLLs.
"""
import hashlib
import json
from pathlib import Path, PureWindowsPath as Win
import re
import shutil
import subprocess

import capture
from inventory import decode, require


IMPORTS = {"gc-dynamic.lib", "iconv-dynamic.lib"}


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def approved(pins, profile):
    compiler = pins["profiles"][profile]["stack"]["crystal_sha256"]
    imports = pins["crystal_imports"].get(compiler)
    require(isinstance(imports, dict) and imports.keys() == IMPORTS
            and all(_sha(v) for v in imports.values()), "unapproved Crystal import libraries")
    return imports


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def preflight(pins, profile):
    """Check actual inputs before W3 or any standalone observation starts."""
    tool = shutil.which("crystal.exe")
    require(tool, "missing Crystal compiler")
    exe = Path(tool).resolve(strict=True)
    require(_digest(exe) == pins["profiles"][profile]["stack"]["crystal_sha256"],
            "Crystal compiler changed before preflight")
    imports = approved(pins, profile)
    for name, expected in imports.items():
        path = exe.parent / "lib" / name
        require(path.is_file() and path.resolve() == path and _digest(path) == expected,
                "Crystal import library drift " + name)
    return imports


def _links(row, startup):
    link = row["link"]
    compiler = Win(row["command"][0])
    driver, ucrt = Win(link["driver"]), Win(link["sdk_paths"][0])
    require(all(p.is_absolute() and ".." not in p.parts for p in (compiler, driver, ucrt))
            and compiler.name.lower() == "crystal.exe" and len(driver.parents) >= 4
            and len(ucrt.parents) >= 2, "unexpected library roots")
    expected = capture.library_paths(driver.parents[3], ucrt.parents[1], compiler.parent / "lib", startup)
    args = [Win(arg) for arg in link["args"] if arg.lower().endswith(".lib")]
    records = link["library_files"]
    require(args == [Win(p) for p in link["libraries"]] == [Win(r["path"]) for r in records] == expected,
            "explicit library paths or order")
    result = {}
    for ref, path in zip(records, expected, strict=True):
        name = path.name.lower()
        require(name not in result and set(ref) == {"path", "sha256"} and _sha(ref["sha256"]),
                "invalid library record " + name)
        result[name] = ref["sha256"]
    return result


def _strict_tools(link, tools, stack):
    """Bind this link and the job inventory to the same selected MSVC binaries."""
    driver = Win(link["driver"])
    require(driver == driver.parents[3] / "bin/Hostx64/x64/cl.exe", "strict MSVC driver path")
    # Different updates can share a VCToolsVersion directory. Check both records
    # against the pinned digests even when every receipt agrees with the summary.
    for key, path, digest in (("cl", driver, stack["cl_sha256"]),
                              ("linker", driver.with_name("link.exe"), stack["link_sha256"])):
        for ref in (link.get(key), tools.get(path.name.lower())):
            require(isinstance(ref, dict) and ref.keys() == {"path", "sha256"}
                    and isinstance(ref["path"], str) and Win(ref["path"]) == path
                    and ref["sha256"] == digest, "strict MSVC tool drift " + key)
    require(link.get("linker_version") == "Microsoft (R) Incremental Linker Version " + stack["link"]
            and type(link.get("linker_help_exit")) is int
            and str(link["linker_help_exit"]) == stack["link_help_exit"], "strict LINK identity drift")


def _strict_recipe(row):
    """Reconcile W3's two observer objects with the requested and expanded S1 commands."""
    probe, link, cmd = row["probe"], row["link"], row["command"]
    work = Win(row["image"]["path"]).parent
    cwd = Win(link["cwd"])
    require(work.is_absolute() and ".." not in cwd.parts and cwd.parent == work / "cache"
            and work.parts[-2:] == ("S1", probe) and row["image"]["path"] == str(work / "probe.exe")
            and row["map"]["path"] == str(work / "probe.map"), "unexpected strict working paths")
    # link_manifest appends Windows Kits entries from ambient LIB after the
    # two actual SDK /LIBPATH switches. The job inventory pins LIB separately.
    sdk = Win(link["sdk_paths"][0]).parents[1]
    require(link["sdk_paths"][:2] == [str(sdk / "ucrt/x64"), str(sdk / "um/x64")],
            "unexpected strict SDK search")
    observer = work.with_name(probe + "-observer")
    helpers = [str(observer / name) for name in ("w1a_check.obj", "controls.obj")]
    obj = cwd / "_main.o3.obj"
    objects = [str(obj), *helpers]
    inputs = row["inputs"][:len(objects)]
    require(type(link["crystal_objects"]) is int and link["crystal_objects"] == 1
            and type(link["helpers"]) is int and link["helpers"] == len(helpers)
            and row["objects"] == [r["path"] for r in inputs] == objects
            and all(_sha(r["sha256"]) for r in inputs) and link["responses"] == [],
            "unexpected strict link inputs")
    require(row["inputs"][len(objects):] == link["library_files"], "strict library inputs")
    source = Win(cmd[2])
    flags = subprocess.list2cmdline([*helpers, "bcrypt.lib", "/MAP:" + row["map"]["path"]])
    require(source.is_absolute() and ".." not in source.parts
            and source.parts[-4:] == ("tools", "probes", "win64_unwind", "w1c_probe.cr")
            and cmd == [str(Win(cmd[0])), "build", str(source), "-Dw1b_" + probe, "--verbose",
                        *capture.MODES["S1"], "--link-flags", flags, "-o", row["image"]["path"]],
            "unexpected strict Crystal command")
    capture.check_driver(link, "S1", [obj], helpers, row["image"], row["map"])


def strict(pins, profile, strict_dir):
    """Read W3's already validated JSON, including its separate input list."""
    stack = pins["profiles"][profile]["stack"]
    imports = approved(pins, profile)
    summary = json.loads((strict_dir / "summary.json").read_bytes())
    compiler = summary["compiler"]
    require(compiler["sha256"] == stack["crystal_sha256"], "strict compiler drift")
    tools = summary.get("tools")
    require(isinstance(tools, dict), "missing strict tools")
    for name in ("clang", "llvm-objdump"):
        tool = tools.get(name)
        require(isinstance(tool, dict) and tool.get("sha256") == stack[name+"_sha256"],
                "strict LLVM tool drift " + name)
    common = None
    for probe in ("adjacent", "codegen", "distances"):
        path = strict_dir / "S1" / probe / "inputs.json"
        row = json.loads(path.read_bytes())
        require(row["native"] is True and row["probe"] == probe and row["mode"] == "S1"
                and Win(row["command"][0]) == Win(compiler["path"]), "strict link identity")
        link = row["link"]
        links = _links(row, True)
        require(Win(link["driver"]).parents[3].name == stack["msvc"]
                and Win(link["sdk_paths"][0]).parents[1].name == stack["sdk"],
                "strict MSVC or SDK drift")
        _strict_tools(link, tools, stack)
        _strict_recipe(row)
        require(all(links[name] == digest for name, digest in imports.items()),
                "strict Crystal import library drift")
        require(common is None or links == common, "conflicting strict libraries")
        common = links
    return common


def layouts(links, layouts_dir):
    """Check each producer receipt. Replay independently rebuilds the union in layout.verify."""
    ordinary = {k: v for k, v in links.items() if k != "bcrypt.lib"}
    for role in capture.ROLES:
        startup = role == "startup"
        for mode in capture.MODES:
            row = decode((layouts_dir / role / mode / "inputs.json").read_bytes())
            require(row["native"] is True and row["mode"] == mode and row["role"] == role,
                    "layout link identity")
            require(_links(row, startup) == (links if startup else ordinary),
                    "W4 library drift " + role + "/" + mode)
