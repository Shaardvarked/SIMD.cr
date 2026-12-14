"""Non-runnable LLD fixtures for exercising real Crystal relocations off Windows."""
import re
import subprocess

from w1a_binary import require


def link_fixture(directory, mode, map_file, objects):
    # The DLL deliberately does not exist. Preserve COFF references between
    # all Crystal/helper objects. Stand in only for external SDK/CRT imports.
    definitions, undefined = set(), set()
    for i in range(0, len(objects), 50):
        listing = subprocess.check_output(
            ["llvm-nm", "--extern-only", "--format=posix", *objects[i:i+50]], text=True)
        for line in listing.splitlines():
            fields = line.rsplit(" ", 3)
            if len(fields) == 4 and len(fields[1]) == 1:
                (undefined if fields[1] == "U" else definitions).add(fields[0])
    imports = sorted({s.removeprefix("__imp_") for s in undefined - definitions})
    require(imports and all(re.fullmatch(r'[A-Za-z0-9_?@$\.]+', s) and
                            not s.startswith(("w1a_", "probe_", ".2A.")) for s in imports),
            "unexpected missing application symbol in offline link")
    exports = 'LIBRARY W1A_OFFLINE_ONLY.dll\nEXPORTS\n' + ''.join(f'  "{s}"\n' for s in imports)
    (directory / "imports.def").write_text(exports, encoding="ascii")
    subprocess.run(["llvm-dlltool", "-m", "i386:x86-64", "-d", "imports.def", "-l", "imports.lib"],
                   cwd=directory, check=True)
    image = directory / "pilot.fixture"
    opts = ["/opt:noref", "/opt:noicf"] if mode == "retention" else ["/opt:ref", "/opt:icf"]
    cmd = ["lld-link", "/nodefaultlib", "/entry:wmain", "/machine:x64", "/subsystem:console",
           "/map:" + str(map_file), "/out:" + str(image), "/timestamp:0", *opts,
           *map(str, objects), "imports.lib"]
    subprocess.run(cmd, cwd=directory, check=True)
    return image, cmd
