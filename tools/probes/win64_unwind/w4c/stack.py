"""Gate C Windows toolchain inventory. No build, image loading or qualification.

validate checks the wire format and fixed workflow requirements offline. The
caller must compare the complete record to a separately approved stack before
measurement. Link defaults are conditional on the actual arguments and object
directives, which still need per-image verification.
"""
import hashlib
import importlib.metadata
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


_OVERRIDES = ("CL", "_CL_", "LINK", "_LINK_", "CC", "CFLAGS", "LDFLAGS",
              "CRYSTAL_OPTS", "CRYSTAL_EXEC_PATH", "SIMD_DISABLE_FEATURES",
              "SIMD_TRACE_DISPATCH", "SIMD_TEST_HIGH_REGISTERS")
_SEARCH = ("PATH", "INCLUDE", "LIB", "LIBPATH")
_TOOLS = ("crystal", "cl", "link", "clang", "llvm-objdump")
_FIXED = {
    "crystal": "1.22.3", "iced_x86": "1.21.0", "architecture": "AMD64",
    "build_overrides": "absent",
    "link_default_no_debug": "/OPT:REF /OPT:ICF /INCREMENTAL:NO",
    "link_default_debug": "/OPT:NOREF /OPT:NOICF /INCREMENTAL",
    # Crystal 1.22.3 src/compiler/crystal/compiler.cr, linker_command.
    "crystal_link_flags": "/INCREMENTAL:NO /STACK:0x800000",
    "crystal_link_debug_flags": "/DEBUG:FULL /PDBALTPATH:%_PDB%",
}
_VERSION = r"[0-9]+\.[0-9]+\.[0-9]+"
_FIELDS = {
    "image_os": r"win25(?:-vs2026)?", "image_version": _VERSION,
    "windows": r"10\.0\.[0-9]+\.[0-9]+",
    "python": r"3\.12\.[0-9]+",
    "target": r"x86_64-pc-windows-msvc(?:[0-9]+(?:\.[0-9]+)*)?",
    "llvm": _VERSION, "clang": _VERSION, "llvm-objdump": _VERSION,
    "msvc": _VERSION, "cl": _VERSION + r"(?:\.[0-9]+)?",
    "link": _VERSION + r"(?:\.[0-9]+)?", "sdk": _VERSION + r"\.[0-9]+",
    "link_help_exit": r"0|1100",
    "stdlib_files": r"[1-9][0-9]*",
}
_HASHES = (*_TOOLS, *_SEARCH, "python", "iced_x86", "stdlib", "sdk_headers",
           "sdk_um", "sdk_ucrt", "msvc_lib", "crystal_version", "crystal_env",
           "link_help", "ntdll")
_FIELDS.update({name + "_sha256": r"[a-f0-9]{64}" for name in _HASHES})


def validate(record) -> None:
    """Reject missing or unexpected fields, invalid identities and workflow drift."""
    if type(record) is not dict or record.keys() != _FIXED.keys() | _FIELDS.keys():
        raise ValueError("wrong Windows stack fields")
    for key, value in _FIXED.items():
        if record[key] != value:
            raise ValueError("unexpected " + key)
    for key, pattern in _FIELDS.items():
        value = record[key]
        if type(value) is not str or len(value) > 100 or not re.fullmatch(pattern, value):
            raise ValueError("invalid " + key)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _text_digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _tree(root):
    # Commit to names as well as bytes. Path.walk's default ignores I/O errors.
    def fail(error):
        raise error

    files = []
    for directory, _, names in root.walk(on_error=fail):
        files.extend(directory / name for name in names)
    if not files:
        raise ValueError("empty toolchain tree")
    h = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        h.update(path.relative_to(root).as_posix().encode() + b"\0")
        h.update(bytes.fromhex(_digest(path)))
    return h.hexdigest(), str(len(files))


def _query(tool, *args):
    result = subprocess.run([tool, *args], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=30)
    output = result.stdout.decode("utf-8", errors="replace").strip()
    # VS 18 can return 1100 for LINK /? alone, as in w1a_build.linker_identity.
    link_help = tool.name.lower() == "link.exe" and args == ("/?",)
    if ((result.returncode and not (link_help and result.returncode == 1100))
            or re.search(r"(?i)\berror LNK[0-9]+", output)):
        raise ValueError("failed tool inventory query for " + tool.name)
    return output, str(result.returncode)


def _match(pattern, output):
    match = re.search(pattern, output, re.MULTILINE)
    if not match:
        raise ValueError("unexpected tool version banner")
    return match[1]


def _tool(name):
    found = shutil.which(name + ".exe")
    if not found:
        raise ValueError("missing " + name)
    return Path(found).resolve(strict=True)


def _compiler(exe):
    banner, _ = _query(exe, "--version")
    config, _ = _query(exe, "env", "CRYSTAL_EXEC_PATH", "CRYSTAL_PATH",
                       "CRYSTAL_LIBRARY_PATH")
    lines = config.splitlines()
    if len(lines) != 3 or not all(lines):
        raise ValueError("missing Crystal installation paths")
    # Crystal reports its actual executable directory, even behind a shim.
    if (Path(lines[0]) / "crystal.exe").resolve(strict=True) != exe:
        raise ValueError("ambiguous Crystal executable")
    roots = {Path(p).resolve() for p in lines[1].split(";") if p
             and (Path(p) / "prelude.cr").is_file()}
    if len(roots) != 1:
        raise ValueError("ambiguous Crystal standard library")
    digest, count = _tree(roots.pop())
    return dict(crystal=_match(r"^Crystal (\S+)", banner),
                llvm=_match(r"^LLVM: (\S+)", banner),
                target=_match(r"^Default target: (\S+)", banner),
                crystal_version_sha256=_text_digest(banner),
                crystal_env_sha256=_text_digest(config),
                stdlib_sha256=digest, stdlib_files=count)


def _microsoft(cl, link):
    vc = Path(os.environ["VCToolsInstallDir"]).resolve(strict=True)
    sdk = Path(os.environ["WindowsSdkDir"]).resolve(strict=True)
    version = os.environ["WindowsSDKVersion"].rstrip("\\/")
    if (not re.fullmatch(_FIELDS["sdk"], version)
            or vc.name != os.environ["VCToolsVersion"].rstrip("\\/")
            or cl != vc / "bin/Hostx64/x64/cl.exe" or link != cl.with_name("link.exe")):
        raise ValueError("wrong MSVC or SDK selection")
    includes = sdk / "Include" / version
    libs = sdk / "Lib" / version
    headers = {Path(p).resolve() for p in os.environ["INCLUDE"].split(";") if p}
    search = {Path(p).resolve() for p in os.environ["LIB"].split(";") if p}
    if (not {includes / "um", includes / "ucrt", vc / "include"} <= headers
            or not {libs / "um/x64", libs / "ucrt/x64", vc / "lib/x64"} <= search):
        raise ValueError("SDK and MSVC search paths disagree")
    compiler, _ = _query(cl, "/?")
    linker, code = _query(link, "/?")
    return dict(msvc=vc.name, sdk=version, link_help_exit=code,
                cl=_match(r"Compiler Version ([0-9.]+) for x64", compiler),
                link=_match(r"^Microsoft \(R\) Incremental Linker Version ([0-9.]+)", linker),
                link_help_sha256=_text_digest(linker),
                sdk_headers_sha256=_tree(includes)[0],
                sdk_um_sha256=_tree(libs / "um/x64")[0],
                sdk_ucrt_sha256=_tree(libs / "ucrt/x64")[0],
                msvc_lib_sha256=_tree(vc / "lib/x64")[0])


def _windows():
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                        r"SOFTWARE\Microsoft\Windows NT\CurrentVersion") as key:
        revision = winreg.QueryValueEx(key, "UBR")[0]
    version = ".".join(map(str, sys.getwindowsversion().platform_version))
    return f"{version}.{revision}"


def collect() -> dict[str, str]:
    """Inspect the current x64 Actions developer shell without exporting raw paths."""
    try:
        return _collect()
    except (OSError, subprocess.TimeoutExpired) as error:
        # Filesystem and timeout messages can include the user's full paths.
        raise ValueError("stack inventory failed: " + type(error).__name__) from None


def _decoder():
    # Only the native collector needs the Windows decoder wheel.
    import iced_x86._iced_x86_py as decoder
    return dict(iced_x86=importlib.metadata.version("iced-x86"),
                iced_x86_sha256=_digest(Path(decoder.__file__)))


def _collect():
    if sys.platform != "win32" or sys.maxsize != 2**63 - 1 or platform.machine() != "AMD64":
        raise ValueError("requires a native Windows x64 host")
    if any(key in os.environ for key in _OVERRIDES):
        raise ValueError("unexpected ambient build override")
    tools = {key: _tool(key) for key in _TOOLS}
    ntdll = Path(os.environ["SystemRoot"]) / "System32/ntdll.dll"
    result = dict(_FIXED, image_os=os.environ["ImageOS"], image_version=os.environ["ImageVersion"],
                  windows=_windows(), ntdll_sha256=_digest(ntdll),
                  python=platform.python_version(), python_sha256=_digest(Path(sys.executable)),
                  **_decoder())
    result.update({key + "_sha256": _text_digest(os.environ[key]) for key in _SEARCH})
    result.update({key + "_sha256": _digest(path) for key, path in tools.items()})
    result.update(_compiler(tools["crystal"]))
    result.update(_microsoft(tools["cl"], tools["link"]))
    for tool, prefix in (("clang", "clang"), ("llvm-objdump", "LLVM")):
        banner, _ = _query(tools[tool], "--version")
        result[tool] = _match(prefix + r" version (\S+)", banner)
    validate(result)
    return result
