$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Missing x64 MSVC' }
& "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$env:PATH = "$env:ProgramFiles\LLVM\bin;$env:PATH"
$p = 'tools/probes/win64_unwind'
Get-Command cl.exe, link.exe, llvm-objdump.exe, clang.exe
crystal --version
python -I -B "$p/w3.py" run "$env:RUNNER_TEMP/pair"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
