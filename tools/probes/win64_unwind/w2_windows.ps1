# Keep every invocation fail-fast. Each W2 host uses a fresh checkout and cache.
param([Parameter(Mandatory)][ValidateSet('frames','strict','abi','public','witness','validate')] [string]$Part)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Missing x64 MSVC' }
& "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$env:PATH = "$env:ProgramFiles\LLVM\bin;$env:PATH"
$p = 'tools/probes/win64_unwind'
$out = Join-Path $env:RUNNER_TEMP 'baseline'
switch ($Part) {
    'frames' {
        Get-Command cl.exe, link.exe, llvm-objdump.exe, clang.exe
        crystal --version
        python -I -B "$p/w1c.py" $out --native --baseline
    }
    'strict' {
        python -I -B tools/elementwise/check_win64_unwind.py "$out/strict" --native --ci-default-gate
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        python -I -B "$p/validate.py" "$out/strict" --expect strict
    }
    'abi' { python -I -B "$p/w1c_abi.py" "$out/abi" --native --baseline }
    'public' { python -I -B "$p/w1c_public.py" "$out/public" --baseline }
    'witness' { python -I -B "$p/w2_routes.py" $out }
    'validate' { python -I -B "$p/validate.py" $out --expect baseline }
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
