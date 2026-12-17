# Inventory first. The controls lane may run W3 strict and build W4 images as data.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if (!$IsWindows -or $env:RUNNER_ARCH -ne 'X64') { throw 'Windows x64 required' }
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$installations = & $vswhere -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -format json |
    ConvertFrom-Json
$vs = $installations | Where-Object { $_.isComplete -and $_.isLaunchable } |
    Sort-Object { [version]$_.installationVersion } -Descending | Select-Object -First 1
if (!$vs) { throw 'Missing x64 MSVC' }
& (Join-Path $vs.installationPath 'Common7\Tools\Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$env:PATH = "$env:ProgramFiles\LLVM\bin;$env:PATH"
foreach ($key in @('CL', '_CL_', 'LINK', '_LINK_', 'CC', 'CFLAGS', 'LDFLAGS',
        'CRYSTAL_OPTS', 'CRYSTAL_EXEC_PATH', 'SIMD_DISABLE_FEATURES',
        'SIMD_TRACE_DISPATCH', 'SIMD_TEST_HIGH_REGISTERS')) {
    if (Test-Path "Env:$key") { Remove-Item -LiteralPath "Env:$key" }
}
Write-Host "Inventory image $env:ImageOS $env:ImageVersion"
$dest = Join-Path $env:RUNNER_TEMP 'w4-inventory'
python -I -B "$PSScriptRoot/w4c/inventory.py" collect $dest
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -I -B "$PSScriptRoot/w4c/controls.py" collect (Join-Path $env:RUNNER_TEMP 'w4-controls')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
