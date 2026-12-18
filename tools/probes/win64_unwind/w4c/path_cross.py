"""Build path test assembly on the macOS review host. No native launch.

Use with path_rehearse.py --assembly DIR --out OUT. Single-module inputs
yield replacement test objects. In M modes the paired objects replace only
the HalfFloatDetail translation unit. Keep all other Crystal modules intact
for a later native build under a separately reviewed Windows link plan.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import MODES
from inventory import digest, require


def build(out):
    require(sys.platform=="darwin" and not shutil.which("cl.exe"), "macOS cross build only")
    source = Path(__file__).with_name("path_calls.cr").resolve()
    out.mkdir()
    for tool,args in (("crystal",["--version"]),("llc",["--version"]),("llvm-mc",["--version"])):
        version = subprocess.check_output([tool,*args],text=True)
        print(tool,version.splitlines()[0])
    print("path_calls.cr",digest(source.read_bytes()))
    for mode,flags in MODES.items():
        with TemporaryDirectory(prefix="w4-path-") as tmp:
            root = Path(tmp)
            cache = root/"cache"
            env = dict(os.environ,CRYSTAL_CACHE_DIR=str(cache))
            command = ["crystal","build",str(source),"--target","x86_64-pc-windows-msvc",
                       "-o","path.exe",*flags]
            dest = out/(mode+".s")
            if mode.startswith("M"):
                # An ordinary multi-module compilation is required. --emit asm
                # changes the module count. The missing MSVC linker on macOS is
                # expected only after all cached objects and LLVM IR exist.
                p = subprocess.run(command+["--ll"],cwd=tmp,env=env,stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT,text=True)
                require(p.returncode!=0 and "cl.exe: command not found" in p.stdout and
                        "Could not execute linker" in p.stdout and len(list(cache.rglob("*.obj")))>1,
                        f"unexpected {mode} cross-build outcome: {p.stdout[-500:]}")
                module, = cache.rglob("*H-alfF-loatD-etail*.ll")
                subprocess.run(["llc","-O3" if "-O3" in flags else "-O0",str(module),
                                "-o",str(dest)],check=True)
                print(mode,"multi-module LLVM IR, expected unavailable cl.exe")
            else:
                subprocess.run(command+["--cross-compile","--emit","asm"],cwd=tmp,env=env,
                               stdout=subprocess.DEVNULL,check=True)
                shutil.copyfile(root/"path.s",dest)
            print(mode,digest(dest.read_bytes()))


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
