"""Exercise the native-command failure contract in a real PowerShell process."""
from pathlib import Path
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as d:
    path = Path(d)/"gate.ps1"
    follow = Path(d)/"second.txt"
    path.write_text(r"""
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
& $args[0] -c "import sys; sys.exit(int(sys.argv[1]))" $args[1]
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $args[0] -c "from pathlib import Path; Path('second.txt').touch()"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
""")
    for status in (37,0):
        proc = subprocess.run(["pwsh","-NoProfile","-NonInteractive","-File",path,sys.executable,str(status)],
                              capture_output=True,text=True,cwd=d,timeout=30)
        if status:
            if not proc.returncode or follow.exists() or (proc.returncode!=37 and "37" not in proc.stderr):
                raise SystemExit("PowerShell did not stop on exit 37")
        elif proc.returncode or not follow.is_file():
            raise SystemExit("PowerShell positive control failed")
    print("PowerShell stops on exit 37 and permits the successful twin")
