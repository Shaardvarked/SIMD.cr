"""Verify the Crystal import libraries and reconcile explicit W3/W4 link inputs.

The profiles share a Crystal installation only when its compiler digest agrees.
Import libraries belong to that installation, separately from runtime DLLs.
"""
import hashlib
import json
from pathlib import Path, PureWindowsPath as Win
import re
import shutil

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


def strict(pins, profile, strict_dir):
    """Read W3's already validated JSON, including its separate input list."""
    stack = pins["profiles"][profile]["stack"]
    imports = approved(pins, profile)
    compiler = json.loads((strict_dir / "summary.json").read_bytes())["compiler"]
    require(compiler["sha256"] == stack["crystal_sha256"], "strict compiler drift")
    common = None
    for probe in ("adjacent", "codegen", "distances"):
        path = strict_dir / "S1" / probe / "inputs.json"
        row = json.loads(path.read_bytes())
        require(row["native"] is True and row["probe"] == probe and row["mode"] == "S1"
                and Win(row["command"][0]) == Win(compiler["path"]), "strict link identity")
        refs = [r for r in row["inputs"] if r["path"].lower().endswith(".lib")]
        link = row["link"]
        require(refs == link["library_files"], "strict library inputs")
        links = _links(row, True)
        require(Win(link["driver"]).parents[3].name == stack["msvc"]
                and Win(link["sdk_paths"][0]).parents[1].name == stack["sdk"],
                "strict MSVC or SDK drift")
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
